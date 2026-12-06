"""算子优化循环的驱动器：队列 → 单实验 → 机器判定 → 落盘记账。

这不是一个「自动调优器」。候选假设仍然要人/模型来想；本脚本负责的是
**不让「我觉得快了」蒙混过关**，以及**不重复探索已经证伪的方向**。

    python3 loop.py -C <算子卡目录> status
    python3 loop.py -C <算子卡目录> queue
    python3 loop.py -C <算子卡目录> run maxn32 [--skv 32768 131072]
    python3 loop.py -C <算子卡目录> report
    python3 loop.py -C <算子卡目录> impl-broken <tag> --reason "锚点只改到一个 body，算错"
    python3 loop.py -C <算子卡目录> direction-refuted <tag> --reason "机制：合并 buffer ⇒ 生命周期重叠 ⇒ 溢出"
    python3 loop.py -C <算子卡目录> direction-refuted --direction fuse-kv-splits --reason "结构上不可能"
    python3 loop.py -C <算子卡目录> verify --tag <tag>

完成判定由**外部命令**裁决，不由模型口述：
  候选的 `done_when`（一条 shell 命令）返回 0 ⇒ `verify` 才把 status 改成 adopted；
  非 0 ⇒ 保持原状态，打印输出尾部 20 行并记 `done_when_rc`。
  `adopt` 是 `verify` 的旧名（等价），保留只为兼容脚本——它同样要跑 done_when，
  不存在「不跑命令就 adopted」的路径。

失败分两类，**不要混**（混了就等于白丢一条路）：
  impl-broken        这次实现没写成 / 没跑对（编译不过、锚点没落上、算错）。
                     留在 optimize 修；**不消耗方向预算**；连挂 3 次该实现判死。
  direction-refuted  跑通了，但结论是「这条攻击面不行」，且 why 写清了会连带杀掉哪一族。
                     回 op-constrain 重定约束；同一方向证伪 2 次 ⇒ 封方向，
                     `run` 拒绝再受理该方向的任何候选。

卡片需要提供（其余由本脚本负责）：
  candidates.yaml      方向（directions）+ 候选队列（candidates）+ 已判死清单（refuted）
                       （见 auto-iteration/SKILL.md §三 的 schema）
  bench/ab.py          卡**自带**的 A/B 适配器（可选）：同进程交替 A/B，支持 --json，输出见
                       ADAPTER_AB。卡片没提供时 `run` 明确拒绝（fail-closed），`status`/`queue` 照常
  bench/acc_probe.py   卡自带的精度适配器（可选；没有就跳过精度门）
  contract.yaml        精度容差（可选；没有就用 --tol 默认值）

状态全部落在 <卡片>/runs/loop/（已被仓库 .gitignore 的 `**/runs/` 覆盖），
所以上下文丢了不会丢进度：`status` 一跑就能接着干。
"""
import argparse
import json
import os
import re
import subprocess
import sys
import traceback
import tempfile
import time
from pathlib import Path

ADAPTER_AB = """bench/ab.py --json 必须输出：
{"shape": {...},
 "runs": [{"skv": 32768, "base_ms": 0.78, "base_mad": 0.004, "fm_ms": 0.40,
           "variants": [{"tag": "maxn32", "ms": 0.69, "mad": 0.003,
                         "delta_pct": -11.7, "maxdiff": 1.9e-3, "rel": 4e-5}]}]}
（base 必须在每轮被重测；只报 base 一次的实现会把漂移算成收益）"""

ADAPTER_ACC = """bench/acc_probe.py --json 必须输出：
{"qscale": {"1": {"ref_absmax": 3.1, "rows": [{"tag": "base", "max_abs": 1.0e-3, "nonfinite": 0},
                                             {"tag": "maxn32", "max_abs": 1.1e-3, "nonfinite": 0}]}}}
"""

MAX_IMPL_FAILS = 3          # 同一实现连挂 N 次 ⇒ 这个实现判死（方向预算不动）
MAX_DIRECTION_REFUTES = 2   # 同一方向**机制上**被证伪 N 次 ⇒ 封方向（stalled 不计）

# engine/ 下的兄弟模块（card / floor / probe / propose / ledger）。
_ENGINE_DIR = Path(__file__).resolve().parent


def _engine(name):
    """按路径加载 engine/ 下的兄弟模块；**文件不存在时返回 None**。

    loop.py 有三种被加载方式，`__package__` 三种都不是 `engine`：
      ① `python3 -I engine/loop.py`            —— __name__ == "__main__"，无包
      ② 测试 `spec_from_file_location("op_loop_under_test", ...)` —— 合成模块名
      ③ shim `runpy.run_path(..., run_name="__main__")` —— 同 ①
    而 `-I` 又保证脚本目录不在 sys.path 上，所以裸 `import card` 同样落空。
    仓库里已有三处（_load_measure_mode / _load_forge / _load_candidates_via_loop）
    各自写了一遍这个动作 —— 那是上一轮为了不改加载方式付出的代价，
    这里不再增加第四种写法：**统一成这一个函数**，改名也只改这里。

    先挂 sys.modules 再 exec 是必须的：模块之间会互相加载（floor 要用 card，
    cli 要用全部），不先挂就会把同一个文件执行两遍，模块级缓存（例如
    `_bound_map()` 的表）跟着分裂成两份。

    返回 None 而不是抛异常：仓库里确实存在**只安装 engine/loop.py 的布局**
    （见 _FallbackCard 的说明），那种布局下兄弟模块缺失是"部署形态"，
    不是程序错误 —— 但也不能静默降级，调用方必须显式处理。
    """
    key = "_ops_engine_" + name
    if key in sys.modules:
        return sys.modules[key]
    path = _ENGINE_DIR / (name + ".py")
    if not path.is_file():
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location(key, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


# ══════════════════════════════════════════════════════════════════════════
# P3.3：模块装配（loop.py 只是 CLI 门面；实现在 engine/loop_*.py）
# ══════════════════════════════════════════════════════════════════════════
# 分层/迁移顺序见 docs/design/P3-SPLIT-PLAN.md §3。每层都是**纯搬运**：函数体逐字
# 未改；输出不变由容器 char 快照（25 条）+ 本地 CLI 快照（/tmp/p3-guard/snap.py）守卫。

_OUT = _engine("loop_output")
if _OUT is None:
    # 单文件部署（只装 engine/loop.py）：--help 仍可用；子命令明确报缺模块。
    _DEGRADED = True
    _MODS = {}

    def _want_json(a):
        return bool(getattr(a, "json_out", False) or getattr(a, "json", False))

    def _json_line(obj):
        print(obj)

    def _missing_module(a):
        print("ERROR: engine/loop_output.py 不存在 —— 本命令需要 P3.3 拆分后的模块",
              file=sys.stderr)
        return 2
else:
    _DEGRADED = False
    _MODS = {"output": _OUT}
    for _mod_name in ("loop_ledger", "loop_gates", "loop_base", "loop_impl", "loop_promote", "loop_views", "loop_actions"):
        _m = _engine(_mod_name)
        if _m is None:
            sys.exit("ERROR: 缺少 engine/%s.py —— P3.3 拆分后的模块必须与 loop.py 同目录"
                     % _mod_name)
        _MODS[_mod_name.split("_", 1)[1]] = _m

    # 方向预算常量真源留在门面（test_loop_uniqueness 要求只在这里定义），
    # 由门面注入到使用它们的模块（调用时读取，注入发生在任何调用之前）。
    for _m in (_MODS["ledger"], _MODS["gates"], _MODS["base"], _MODS["views"], _MODS["actions"]):
        _m.MAX_DIRECTION_REFUTES = MAX_DIRECTION_REFUTES
        _m.MAX_IMPL_FAILS = MAX_IMPL_FAILS

    # 公共 re-export：旧入口（测试 / scripts / hooks / 其它插件按路径加载 loop.py）
    # 直接点名这些名字；搬家后它们仍是 loop.<name>。
    _REEXPORTS = {
        'output': ['REPO_ROOT', '_YAML_EDIT', '_DELIV', '_agent_cmd', '_c', '_rel_to_card', '_FallbackCard', '_CARD', '_PATHS', '_load_measure_mode', 'measure_mode', '_load_caliber', 'caliber', 'load_candidates', '_want_json', '_json_line', '_json_child_stdio', '_load_floor', '_nextstep', 'OK', 'WARN', 'artifact_dir', 'db_dir', '_yaml_scalar', '_scalar', '_render_field', '_field_span', '_section_span', '_section_item_indent', '_entry_indent', '_item_block', '_cand_block', '_write_candidates', '_drop_refuted', '_set_field', '_to_refuted', '_to_stalled', '_drop_item', '_add_direction', 'adopted_text', 'BENCH_STD_NOTE', 'ImplContractError', '_IMPL_RE', '_BACKEND_RULES', '_bench_std_note', '_shape_name_of', '_impl_rel_ok', '_same_file_sha_in_card', '_agent_impl_candidates', '_impl_from_variant_runner', '_ledger_impl_text', '_impl_locatable', '_impl_file_for', '_resolve_impl_file', '_ast_entry_ok', '_split_impl_str', '_verify_impl_contract', 'write_bench_std', 'finalize_bench_std', 'is_claimable_decision', '_keep_better', '_cand_level', '_ceiling_action_problems', '_variant_backend', '_base_us', 'OK', 'WARN', 'artifact_dir', 'db_dir'],
        'ledger': ['direction_table', 'NOISE_DIR', 'is_noise_record', 'ATLAS_CARDS', '_ATLAS_OK_DECISIONS', '_MM_MOD', '_claimable_mode', 'sync_atlas_measurement', '_COMPARISON_ROLES', '_baseline_name', '_baseline_info', '_baseline_forbidden', 'sync_atlas_comparison', '_mirror_ledger', 'append_record', 'MEMORY_WRITE', 'read_records', 'repeat_measure'],
        'gates': ['MAX_ULP', 'budget_problems', '_bound_map', '_class_of', 'bottleneck_problems', 'done_when_problems', 'stalled_parent_problems', 'load_tolerance_json', 'load_contract_tol', 'BOUND_TO_CLASS', 'BOUND_ALIASES', 'BOUND_ACTIONS', 'load_allowed_actions', 'CALIBER_KEYS', '_CALIBER_ALIASES', '_caliber_get', '_record_caliber', '_least_loaded_gpu', '_card_tol_mode', '_card_max_ulp', 'claim_gate', 'decide', 'judge', '_significant'],
        'base': ['BASE_PROVENANCE_BEST', 'BASE_PROVENANCE_OVERRIDE', 'BASE_PROVENANCE_PROMOTED', 'BASE_PROVENANCE_TASK', 'BASE_PROVENANCE_NONE', 'DECISION_VS_TASK_BASELINE', 'BaseContractError', '_read_best_known', '_known_bests', '_target_shapes', '_task_target_card_warning', '_known_variant_tags', '_synth_calibration_candidate', '_REFUTING_DECISIONS', '_bump_direction_in_text', 'FAILCLOSED_ENV', '_failclosed_warn', '_bump_direction_refutes', '_backfill_calibration_classes', '_autosynth_known_variants', '_champion_remeasure_problem', '_self_compare_problem', '_card_variant_names', '_read_promoted_base', '_base_source_identity', '_resolve_run_base', '_apply_base_to_defaults', '_base_record_fields', '_downgrade_decision', '_is_suspect_inconclusive', '_should_downgrade', '_check_base_role', '_cid_of', '_V2C', '_bn_signal', '_falsified_of', 'promote_base', '_write_back_base'],
        'impl': ['_ACTION_OF_CMD', '_REPORT_TPL', '_REPORT_MARK', '_REPORT_PH', '_report_fragments', '_report_fill', '_TOOL_EVIDENCE_NAMES', '_mcp_calls_this_round', '_EVIDENCE_WORDS', '_evidence_filled', '_shape_section', '_check_evidence_gate', '_base_health', 'write_report'],
        'promote': ['BASELINE_HISTORY', '_read_history', 'current_base', 'check_baseline_integrity', '_latest_record_for', '_five_tuple_of', '_bench_std_roots', 'can_promote', '_write_variant_promotion', '_append_history', 'cmd_promote', '_selfdev_precheck'],
        'views': ['_REFS', 'SURFACES_PATH', 'SCENARIOS_PATH', 'load_surfaces', 'load_scenarios', '_surface_json_rows', '_scenarios_json', 'cmd_enumerate', 'cmd_resume', '_enumerate_by_scenario', 'round_stats', 'next_step_hint', '_budget_line', 'cmd_next', '_ONE_SHOT_SUBCMDS', '_chain_cmd_safety', '_cmd_do', '_knowledge_lines', '_knowledge_json', '_brief_line', '_ctxmod', '_ctx_line', '_ctx_failed_line', '_budget_from_records', '_budget_left_s', '_status_records', 'cmd_status', 'cmd_queue', '_queue_json'],
        'actions': ['VERIFY_TIMEOUT_S', 'VERIFY_TAIL_LINES', '_five_tuple', '_env_fingerprint', 'PROBE_NOTE', '_probe_log', '_probe_set_opt', '_probe_drop_opt', '_probe_env', '_probe_floor', '_PROBE_SKIP_LINE_RE', '_probe_skip_notes', '_probe_hip_variants', '_probe_skipped', 'cmd_probe', 'cmd_record', 'CLAIM_CHECK_KEYS', 'CLAIM_CHECKS', 'cmd_claim', 'cmd_report', 'cmd_impl_broken', 'cmd_direction_refuted', 'cmd_stalled', 'cmd_refute', 'execute_done_when', 'E2E_TAIL_LINES', 'evaluate_e2e_gate', 'apply_e2e_decision', 'cmd_verify', 'cmd_adopt', '_cmd_toolbox'],
    }
    for _key, _names in _REEXPORTS.items():
        _mod = _MODS[_key]
        for _n in _names:
            globals()[_n] = getattr(_mod, _n)
    # 门面自身的便捷别名（旧 loop.py 里就是这些名字，测试/脚本直接引用）
    measure_mode = _OUT.measure_mode
    caliber = _OUT.caliber
    load_candidates = _OUT.load_candidates
    # deliverable 的 cid 回调：lambda 在调用时从门面全局取 _cid_of
    # （base 层剥出前后都成立：剥出前它是门面函数，剥出后是 re-export）。
    _DELIV.set_cid_of(lambda v: _cid_of(v))



def cmd_run(a):
    # ★ 状态累积（2026-12-03）：run 一进来就 bump 轮次，**agent 不需要知道**。
    # 放在入口而不是末尾：cmd_run 有 20+ 个 early return，放末尾只覆盖成功路径。
    try:
        _cm0 = _ctxmod()
        if _cm0 is not None:
            _cm0.bump_iteration(a.card)
    except Exception as e:
        print("[warn] cmd_run: 状态累积（bump_iteration）失败，不影响本次 run："
              "%s: %s" % (type(e).__name__, e), file=sys.stderr)
    card = a.card
    _wrong = _task_target_card_warning(card)
    if _wrong:
        print(_c(_wrong, WARN), flush=True)
    # `_doc`（bench_std 内容）只在「写了交付物」那条分支里赋值；记录里回填五元组
    # 却是无条件的。不给默认值的话，`run` 不带 --bench-std 会在记账前
    # UnboundLocalError 崩掉 —— 数测出来了、账本没有，等于白跑（2026-12-02 实测）。
    # 退化成空 dict = 五元组全 None，和「缺失就写 None，不假装完整」一致。
    _doc = {}
    # 纪律 5（软校验）：--analysis 走五段式模板；缺段 → WARN 并写进记录，不拦跑。
    _analysis_probs = []
    if getattr(a, "analysis", None):
        _sd_mod0 = _engine("selfdev")
        if _sd_mod0 is not None:
            _analysis_probs = _sd_mod0.template_problems(a.analysis, "analysis")
        if _analysis_probs:
            print(_c("analysis 模板缺段（软校验，已写进记录）："
                     + "；".join(_analysis_probs), WARN))
    _okb, _whyb = check_baseline_integrity(card)
    if not _okb:
        print(_c(_whyb, WARN))
        return 2
    cands = load_candidates(card)
    refuted = {r["id"]: r for r in cands["refuted"]}
    declared = {c.get("id"): c for c in cands["candidates"] if isinstance(c, dict)}
    # 老卡兜底：已存在的 calibration 候选缺 class → 运行时回填（归因门需要）
    _bf = _backfill_calibration_classes(cands, declared, a.tags)
    if _bf:
        print("[calibration] 已为老条目补 class（归因门需要）：%s" % "、".join(_bf),
              flush=True)
    forced = set()
    for tag in a.tags:
        if tag in refuted:
            kind = refuted[tag].get("kind", "impl")
            label = {"direction": "方向已证伪", "impl": "实现已判死"}.get(kind, "已判死")
            if not a.force:
                print(_c("拒绝重跑 %s：%s —— %s" % (tag, label, refuted[tag].get("reason", "")), WARN))
                print("（确实有理由就加 --force，并在记录里写清楚为什么这次不一样）")
                return 2
            # --force 是**显式否决**：这个 tag 已不在队列里，挂不上方向，就别拿方向预算
            # 去拦它；记录里 forced=true 留痕，事后能查出是谁把死马又跑了一遍
            forced.add(tag)
        elif tag not in declared:
            _added = _autosynth_known_variants(card, cands, declared, [tag], refuted)
            if _added:
                print("[calibration] %s 是卡的**已注册变体**（_common.py::VARIANTS），"
                      "但不在 candidates.yaml 队列里 → 本次已按 **calibration** 自动登记："
                      "不声称优化收益、不消耗方向预算（与 bootstrap 的 baseline-ref 同口径）。"
                      "要把它当优化候选，仍需正式写进 candidates.yaml。"
                      % "、".join(_added), flush=True)
                continue
            print(_c("拒绝跑 %s：不在 candidates.yaml 的队列里。先把它写进队列"
                     "（带 direction + expect），再跑 —— 没登记的实验记账无从谈起。" % tag, WARN))
            return 2
    # 第 3 步（定位瓶颈）没做 ⇒ 拒跑。这是 6 步循环里唯一原本零机检的一步，
    # 不拦的话 agent 可以直接列候选改代码，跳过「卡在算力还是内存」的判断。
    for prob in bottleneck_problems(cands, tags=set(a.tags), card=card):
        print(_c("拒绝跑：" + prob, WARN))
        return 2
    # 已 adopted 但没写 done_when ⇒ 它的「完成」没有任何外部裁决点，不许再跑
    for prob in done_when_problems(cands, tags=set(a.tags)):
        print(_c("拒绝跑：" + prob, WARN))
        return 2
    # 方向预算不可计 / 已封 ⇒ 这个 tag 的「2 次封方向」约束保护不到它，fail-closed
    # ★ 强制晋升门（2026-12-04）：已判走完的层不许再跑；该换语言就换语言。
    #
    # 为什么必须硬拦：真 arm 实测——引擎给 10 次 P0 指令，Claude 一次没做，
    # 自己在 P2 上调参。靠「建议」永远摸不到 P0/P4。
    #
    # ★ 2026-12-05：**只写交付物 / 只复测已 adopted 候选**不算新探索，不受层门约束。
    #   实测死锁：flash-mla 的 maxn32 被 adopt 后 P2 池空、路由升到 P3，
    #   于是连「带上 --bench-std 把五元组补进账本」这一步都被拒 ——
    #   而没有交付物 ⇒ 五元组不完整 ⇒ can_promote 永远 False ⇒ 冠军链断死。
    #   取交付物是**把已有实测记全**，不产生新结论，也不消耗任何方向预算。
    _esc = _engine("escalation")
    _deliver_only = bool(getattr(a, "bench_std", None) or getattr(a, "deliver", None))
    _adopted = {t for t in a.tags
                if str((declared.get(t) or {}).get("status") or "") == "adopted"}
    _esc_tags = (set(a.tags) - forced) - (_adopted if _deliver_only else set())
    if _esc is not None:
        for _t in _esc_tags:
            for _p in _esc.gate_problems(card, str(_t)):
                print(_c("拒绝跑：" + _p, WARN))
                return 2
    if _deliver_only and _adopted:
        print("[gate] %s 已是 adopted 且本次只取交付物（--bench-std/--deliver）"
              "⇒ 不受层门约束：补账不产生新结论" % "、".join(sorted(_adopted)),
              flush=True)
    for prob in budget_problems(cands, tags=set(a.tags) - forced):
        print(_c("拒绝跑：" + prob, WARN))
        return 2
    if forced:
        print(_c("caveat --force 重跑已判死项：%s（这次不一样的理由必须写进记录）"
                 % ", ".join(sorted(forced)), WARN))

    # 天花板约束：卡里有 roofline 判定时，候选的动作类必须落在允许集合内。
    # 这一步此前是断的——allowed_actions 只有提示语，没有读取和拦截，
    # 于是越界的改法照样能跑，薄约束在最后一步漏了。
    allowed, bound = load_allowed_actions(card)
    if allowed is not None:
        offenders, undeclared = _ceiling_action_problems(declared, a.tags, allowed)
        if offenders:
            for tag, cls in offenders:
                print(_c("拒绝跑 %s：动作类 %r 不在允许集合 %s 内"
                         % (tag, cls, sorted(allowed)), WARN))
            print("原因：本卡 roofline 判定天花板为 %r ⇒ 只有 %s 类改动可能有效。"
                  % (bound, sorted(allowed)))
            print("要越界请先改 roofline.json 的 bound（需附新的推导），"
                  "或在候选里把 action_class 改成允许集合内的值。")
            return 2
        # calibration 候选豁免 action_class（helper 内已处理）；
        # P0 换库候选同样豁免（库自带实现栈，动作类模型不适用）。
        if undeclared:
            # **拦，不是警告**。不声明 action_class 就等于绕过了天花板约束，
            # 而"绕过"和"没约束"在结果上无法区分——那条约束就等于不存在。
            # 原实现只打 caveat 然后放行（测试名也写着 warns_but_does_not_block），
            # 那是把"没填"当成"不需要填"。
            # ── P6（2026-12-05）：给可照抄的 YAML，不只是「补 action_class」──
            #
            # 实测 attempt-52：这道门拒了之后，agent 不知道 action_class 该填什么
            # 值、从哪个集合里选（消息里只有 `sorted(allowed)` 的列表，没有语义）。
            # 补三件事：① 当前 bound 允许哪些值；② 每个值大概对应什么改动；
            # ③ 可直接复制的 YAML 片段。
            _hint = {
                "reduce-flops": "减少计算量（融合消除重复计算、剪枝）",
                "reduce-bytes": "减少访存量（融合省中间张量、原地复用）",
                "improve-locality": "改善局部性（LDS 复用、swizzle、预转置）",
                "raise-concurrency": "提高并发（更多 CTA 驻留、占满 CU）",
                "raise-issue-rate": "提高发射率（减少依赖链、双缓冲）",
                "pipeline-depth": "加深流水（多 stage 预取）",
                "reuse-across-iter": "跨迭代复用（persistent kernel、workspace 缓存）",
                "precision-drop": "降精度（契约允许时）",
            }
            _opts = "\n".join(
                "      %-22s # %s" % (a, _hint.get(a, "（见 docs）"))
                for a in sorted(allowed))
            print(_c("拒绝跑 %s：未声明 action_class，天花板约束无法生效。\n"
                     "  bound=%r 允许这些值：\n%s\n"
                     "  照抄这个形状（选**一个**最贴近本候选的）：\n"
                     "    - id: %s\n"
                     "      action_class: %s\n"
                     "  不声明 = 绕过天花板约束，而「绕过」和「没约束」在结果上"
                     "无法区分 —— 那条约束就等于不存在。"
                     % (", ".join(undeclared), bound, _opts,
                        undeclared[0], sorted(allowed)[0]), WARN))
            return 2

    # ---- P0-2：基线角色校验
    # variants.yaml 里 correctness_only 的变体写着「不得用于性能对比：
    # 它是未优化的参考实现，打赢它没有工程意义」，而 loop.py 一个字不读。
    # R0 是靠 candidates.yaml 手写 --base lightop-fused 才躲过这条。
    d = dict(cands["defaults"])
    # ---- 漏洞1 修复：base 由引擎定，默认取 knowledge 当前最强 ----
    # 2026-12-02 真跑证据：agent 用题面基线 lightop（0.589 ms）当分母判 ACCEPTED
    # −68%，实际比当前最强 impl-a（0.1824 ms）慢 2.4%。**base 不能由 agent 选**：
    # 不指定时引擎从 knowledge/best_known.json 取当前最强；显式 --base-impl
    # 允许覆盖，但 provenance 记 agent-override，且 ACCEPTED 会降级。
    # 晋升链（runs/loop/base.json）仍然优先：它是引擎自己 claim PASS 后写下的
    # 当前最强，换会话也不会丢。
    try:
        _base_res = _resolve_run_base(card, d,
                                      explicit=getattr(a, "base_impl", None),
                                      promoted=_read_promoted_base(card))
    except BaseContractError as _e:
        print(_c("拒绝跑：%s" % _e, WARN))
        return 2
    _inj_ok, _inj_why = _apply_base_to_defaults(d, _base_res)
    if not _inj_ok:
        print(_c("caveat：" + _inj_why, WARN))
    if _base_res.get("provenance") == BASE_PROVENANCE_PROMOTED:
        print(_c("基线晋升：本轮以 %s 为参照（runs/loop/base.json）"
                 % _base_res.get("base"), WARN))
    elif _base_res.get("provenance") == BASE_PROVENANCE_OVERRIDE:
        print(_c("base 覆盖：--base-impl=%s（agent-override）—— base 不是当前最强时 "
                 "ACCEPTED 会降级成 %s"
                 % (_base_res.get("base"), DECISION_VS_TASK_BASELINE), WARN))
    print("base：%s（provenance=%s）—— %s"
          % (_base_res.get("base") or "未定", _base_res.get("provenance"),
             _base_res.get("reason") or ""), flush=True)
    # 自己跟自己比 = 必然 INCONCLUSIVE（真臂 attempt-13 实测）
    _selfcmp = _self_compare_problem(a.tags, _base_res.get("base"),
                                     getattr(a, "base_impl", None))
    if _selfcmp:
        print(_c("拒绝跑：" + _selfcmp, WARN))
        return 2
    # ★ champion 重测守卫（换弱 base 也不行）
    _promoted = _read_promoted_base(card) or {}
    _champ_tag = str(_promoted.get("base") or "")
    _champ_prob = _champion_remeasure_problem(
        a.tags, declared, _champ_tag, force=bool(getattr(a, "force", False)))
    if _champ_prob:
        print(_c("拒绝跑：" + _champ_prob, WARN))
        return 2
    _calib = bool(a.tags) and all(
        (declared.get(t) or {}).get("purpose") == "calibration" for t in a.tags)
    _check_base_role(card, d, calibration=_calib)

    bench = card / d.get("bench", "bench/ab.py")
    if not bench.exists():
        print(_c("拒绝跑：本卡没有 A/B 适配器 %s（卡片需自带 `bench/ab.py`，契约见本文件 ADAPTER_AB）。"
                 "改用卡片自己的 bench/opcheck 命令跑，再用 `impl-broken` / `direction-refuted` 记账。"
                 % bench, WARN))
        return 2
    # ---- 自研层纪律前置校验（吸收纪律 1/2/4 + §10.5 四字段）
    # cost_account 判负的候选在这里就被判 refuted，**不消耗实验轮次**。
    _sd_problems, _sd_derived, _sd_refuted = _selfdev_precheck(
        card, cands, list(a.tags), forced)
    if _sd_problems:
        for _p in _sd_problems:
            print(_c("拒绝跑：" + _p, WARN))
        return 2
    if _sd_refuted:
        print(_c("本批含 cost_account 判负项：已判 refuted，未跑实验。", WARN))
        return 2
    # skv 是 sparse-mla 的扫描维度，不是所有卡的必需项。
    # 没声明 sweep 的卡（rmsnorm 等）用 [None]，适配器自己输出 skv: 0 占位。
    skv = a.skv or d.get("skv") or ([] if d.get("no_sweep") else [32768]) or [None]
    ab_json = db_dir(card) / "_ab.json"
    # bench 参数必须由卡片自己声明，不能硬编码某一个卡的形状。
    # 原先这里写死了 --s/--topk/--nvalid/--heads/--skv（sparse-mla 的形状），
    # 结果 rmsnorm 的 ab.py 直接报 `ambiguous option: --s`——每张卡都被
    # 按 sparse-mla 的口径调用。loop.py 是从单卡演化来的，这层没抽象出来。
    bench_args = d.get("bench_args")
    if bench_args is None:
        # 没声明就退回旧行为（sparse-mla 兼容），但显式打印出来
        bench_args = ["--s", str(a.s or d.get("s", 128)),
                      "--topk", str(a.topk or d.get("topk", 2048)),
                      "--nvalid", str(a.nvalid or d.get("nvalid", 2000)),
                      "--heads", str(a.heads or d.get("heads", 64)),
                      "--skv", *[str(x) for x in skv]]
        print("note: candidates.yaml 未声明 bench_args，退回 sparse-mla 默认参数"
              "（其他卡应在 defaults.bench_args 里声明自己的）", flush=True)
    else:
        bench_args = [str(x) for x in bench_args]
        if a.s is not None:
            bench_args += ["--s", str(a.s)]
    # **前置检查被跳过时，这次数字不能写进 atlas。**
    # 2026-12-01 端到端实测：8 张卡 HCU 73–100%，只能 --skip-preflight 跑通管道，
    # 结果 t_actual_us 照样被写进 atlas 卡（争抢窗口的数被当成实测）。
    # 这里把它记进 record，并由 sync_atlas_measurement 拒绝；别的判定不受影响。
    _skip_pf = "--skip-preflight" in bench_args
    # tag（候选 id）≠ variant（已实现的变体名）。原先直接把 tag 当位置参数传给
    # ab.py，而 ab.py 只认 --variants。候选应声明它对应哪个变体。
    vmap = {}
    _by_variant = {}          # 变体名 → 候选 id（反查）
    for c in cands["candidates"]:
        if isinstance(c, dict) and c.get("variant"):
            vmap[c.get("id")] = str(c["variant"])
            _by_variant.setdefault(str(c["variant"]), c.get("id"))
    # ★ 2026-12-05：**变体名也当合法入口**。
    # `run hip-glm-maxn32` 传的是变体名，而 vmap 只按候选 id 建索引
    # ⇒ 报「候选 hip-glm-maxn32 没声明 variant」（实测 op-flash-mla 交付报告）。
    # 候选 id ≠ 变体名是常态，两个方向都该认。
    tags = list(a.tags)
    for _i, _t in enumerate(tags):
        if _t not in vmap and _t in _by_variant:
            tags[_i] = _by_variant[_t]
    a.tags = tags
    unmapped = [t for t in tags if t not in vmap]
    if unmapped:
        print(_c("拒绝跑：候选 %s 没声明 variant（候选 id ≠ 变体名，"
                 "在 candidates.yaml 里加 `variant: <已实现的变体名>`）"
                 % ",".join(unmapped), WARN))
        return 2
    variants_arg = ",".join(vmap[t] for t in tags)
    # 变体名 → 候选 id。**只登记本次要跑的 tag**：同一变体可能被多个候选复用
    # （fuse-residual 与 inplace-residual 都指向 fused-3pass-triton），
    # 若按整个 vmap 反查，字典后写者覆盖前者，跑 A 会记成 B 的预期收益。
    _v2c_run = {}
    for _t in tags:
        _prev = _v2c_run.get(vmap[_t])
        if _prev is not None and _prev != _t:
            print(_c("警告：变体 %s 同时被候选 %s 与 %s 指向，本次只跑 %s，"
                     "record 归因按后者，语义可疑——建议一次只跑一个共享变体的候选。"
                     % (vmap[_t], _prev, _t, _t), WARN), flush=True)
        _v2c_run[vmap[_t]] = _t
    globals()["_V2C"] = _v2c_run
    if not _DEGRADED:
        # P3.3 回归修复：_cid_of 已搬到 loop_base.py，它读的是 loop_base._V2C；
        # 只写门面 globals() 会让候选反查恒 None（记录 candidate 回落变体名、
        # deliverable cid 回调失效）。两处都写，保持旧行为。
        _MODS["base"]._V2C = _v2c_run
    # `--rounds` 只能出现一次。CLI 显式传的赢：摘掉卡里的，再把自己的放前面。
    # 都不传时才回落到 3（和原来 argparse 默认一致）。
    # probe 那条路径早就用 _probe_drop_opt 处理过（2026-11-xx），run 这条漏了。
    _explicit_rounds = a.rounds is not None
    if _explicit_rounds:
        _dropped = _probe_drop_opt(bench_args, "--rounds")
        if _dropped != bench_args:
            print(_c("note：卡的 bench_args 里也有 --rounds，已按命令行传的 %d 覆盖"
                     % a.rounds, WARN), flush=True)
        bench_args = _dropped
    cmd = [sys.executable, str(bench),
           "--json", str(ab_json), "--rounds", str(a.rounds if _explicit_rounds else 3),
           *bench_args]
    if "--variants" not in bench_args:
        cmd += ["--variants", variants_arg]
    # 选一张空闲卡：不设 HIP_VISIBLE_DEVICES 会默认落到卡 0，
    # 而卡 0 常常被别人的大任务占满（实测 "0 bytes free"）。
    # **优先级：OPS_GPU 环境变量 > 卡的 defaults.gpu > 7**。
    # 环境变量优先是刻意的：评测/多任务并行时由外层调度器分配卡
    # （实测 2026-11-27：卡里写死 gpu: 7，会把并行实验全赶到卡 7，
    #  外层怎么绑卡都没用，跨臂对照直接混进卡差）。
    _req = str(os.environ.get("OPS_GPU") or d.get("gpu") or _least_loaded_gpu())
    # 逻辑索引 → 物理卡：外层若已用 HIP_VISIBLE_DEVICES 把进程限制到一张卡，
    # 模型看到的设备号是 0。直接把 0 写回 HIP_VISIBLE_DEVICES 会选中**物理卡 0**
    # （实测 2026-11-27：C 臂自己加 OPS_GPU=0，而它的进程可见的是物理卡 1，
    #  一跑就会落到 A 臂的卡上，跨臂污染）。
    _vis = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES")
    if _vis and _req.isdigit():
        _ids = [x.strip() for x in _vis.split(",") if x.strip()]
        if int(_req) < len(_ids):
            _req = _ids[int(_req)]
    gpu = _req
    env = dict(os.environ, HIP_VISIBLE_DEVICES=gpu)
    print("$ HIP_VISIBLE_DEVICES=%s %s" % (gpu, " ".join(cmd)), flush=True)
    # ---- 同一 job 重复测量（R1）----
    # 噪声底必须是**同一次测量的重复 spread**，不是跨轮比值的 max-min：
    # 后者在出现一次大改善后会把噪声底抬到几十个百分点，真实收益被 NEUTRAL。
    reps = max(1, int(getattr(a, "repeat", 1) or 1))
    # ---- 五元组的窗口与占用（PLAN-CALIBER-STAMP §2.3）----
    from datetime import datetime as _dt
    _cal_mod = caliber
    hcu_sample = _cal_mod.hcu_sample if _cal_mod else (lambda *_: None)
    make_stamp = (_cal_mod.make_stamp if _cal_mod else
                  (lambda **kw: {'caliber': {}, 'code': {}, 'env': {},
                                 'window': {'contention': 'dirty',
                                            'reason': 'caliber.py 加载失败'},
                                 'denominator': {}}))
    _t0 = _dt.now()
    _hcu_before = [hcu_sample(gpu) for _ in range(3)]
    ab = repeat_measure(cmd, ab_json, card, reps, env)
    _t1 = _dt.now()
    _hcu = _hcu_before + [hcu_sample(gpu) for _ in range(2)]
    if ab is None:
        return 1

    # ---- 交付物落盘（--bench-std）----
    # 放在判定之前：一个变体被拒不代表这次测量无效，已测到的数仍应成为交付物。
    # 这是「引擎在主路上」的关键一环：评分只读 results/bench_std.json，
    # 而 loop.py 原先只写 runs/loop/*.jsonl，两者是两套 —— agent 自然先手搓
    # 一份能得分的，再把 loop.py 当打卡（2026-11-28 读 C 臂对话实证）。
    _deliver = getattr(a, "deliver", None)
    _bench_std = _deliver or getattr(a, "bench_std", None)
    if _deliver:
        # 交付位置：建父目录，并在测量前先声明"这个文件要由引擎写"
        _dp = Path(_deliver)
        if not _dp.is_absolute():
            _dp = Path.cwd() / _dp
        _dp.parent.mkdir(parents=True, exist_ok=True)
        print("[deliver] 引擎将把 bench_std 写到：%s" % _dp, flush=True)
        a.bench_std = str(_dp)
    if _bench_std:
        _den = None
        try:
            _roof = card / "roofline.json"
            if _roof.is_file():
                _r = json.loads(_roof.read_text())
                _pb = (_r.get("ridge") or {}).get("peak_bw") or {}
                if _pb.get("id") and _pb.get("value") is not None:
                    _den = {"peak_id": _pb["id"], "value_gbs": _pb["value"]}
        except (OSError, json.JSONDecodeError, TypeError):
            _den = None
        # rounds 是本次实际测量轮数，交给交付物当 iters；
        # 不传的话 write_bench_std 只能写 1，读的人会以为是单次测的。
        ab["rounds"] = int(getattr(a, "rounds", 0) or 1)
        _cal = (ab.get("caliber") or {})
        # 分母名：优先命令行 --base，其次卡自己声明的 defaults.base（含晋升后的值）。
        # 不能只读 a.base —— 多数卡不传 --base，分母会变成 None（V2 实测）。
        _base_name = (getattr(a, "base", None)
                      or (d.get("base") if isinstance(d, dict) else None))
        _stamp = make_stamp(
            mode=(ab.get("measure_mode") or "unknown"),
            iters=(_cal.get("iters") or _cal.get("iters_per_round") or ab["rounds"]),
            warmup=10,
            flush="outside_event_pair",
            sync="end_only",
            wrapper=str(_cal.get("wrapper") or "as-is"),
            impl_path=_impl_file_for(card, getattr(a, "impl_str", None)),
            bench_path=card / "bench" / "ab.py",
            variant=vmap.get(str(_base_name), _base_name),
            base_value_us=_base_us(ab),
            host=None, device=str(gpu), t0=_t0, t1=_t1, hcu_samples=_hcu)
        _umap = None
        if getattr(a, "bench_uuid_map", None):
            _umap = {}
            for part in str(a.bench_uuid_map).split(","):
                if "=" in part:
                    k, v = part.split("=", 1)
                    _umap[k.strip()] = v.strip()
        # ---- L2：**先发收据，再写交付物** ----
        # 顺序是硬要求：write_bench_std 里的 L3 校验要能查到本次的收据，
        # 否则一律 `receipts_missing`（实测：0.186079 ms 无收据被拒）。
        _rcpt_mod = _engine("receipts")
        if _rcpt_mod is not None:
            _mode_r = ab.get("measure_mode")
            _stdout_json = json.dumps(ab, ensure_ascii=False, sort_keys=True)
            _env_r = {**(ab.get("env") or {}), **_env_fingerprint()}
            for _run in ab.get("runs") or []:
                _shp_r = (_run.get("shape") or (ab.get("shape") or {}).get("shape")
                          or (ab.get("shape") or {}).get("_name") or "")
                for _v in _run.get("variants") or []:
                    if _v.get("tag") not in tags:
                        continue
                    _ms_r = _v.get("ms")
                    if not isinstance(_ms_r, (int, float)):
                        continue
                    try:
                        _rcpt_mod.write(card, _rcpt_mod.build(
                            issued_by="loop.py::run", card=card.name,
                            measure_mode=_mode_r,
                            base_ms=_run.get("base_ms"), cand_ms=float(_ms_r),
                            iters=(_cal.get("iters") or _cal.get("iters_per_round")
                                   or ab.get("rounds")),
                            warmup=10, shape=str(_shp_r),
                            base_variant=_base_name, cand_variant=_v["tag"],
                            env=_env_r, run_stdout=_stdout_json))
                    except Exception as _e:          # noqa: BLE001
                        print(_c("警告：收据写失败（%s: %s）—— 交付物将被 L3 拒绝"
                                 % (type(_e).__name__, _e), WARN), flush=True)
        # ---- L3：写交付物之前，自检本次每档的 ms 都有收据（fail-closed）----
        # 放在 cmd_run 而不是 write_bench_std：后者也被单测直接调用来测「impl 契约」
        # 「五元组」等别的性质，那里没有真实测量、不该要求收据。
        # **生产路径（这里）永远检查。**
        _rcpt_chk = _engine("receipts")
        if _rcpt_chk is not None:
            _mode_chk = ab.get("measure_mode")
            _bad_chk = []
            for _run_c in ab.get("runs") or []:
                for _v_c in _run_c.get("variants") or []:
                    if _v_c.get("tag") not in tags:
                        continue
                    _ms_c = _v_c.get("ms")
                    if not isinstance(_ms_c, (int, float)):
                        continue
                    _r_c = _rcpt_chk.check_number(
                        card, float(_ms_c), measure_mode=_mode_chk,
                        what="%s" % _v_c.get("tag"))
                    if not _r_c["ok"]:
                        _bad_chk.append((_v_c.get("tag"), float(_ms_c), _r_c))
            if _bad_chk:
                for _t_c, _m_c, _r_c in _bad_chk:
                    print(_c(
                        "unbacked_number: %.6g ms（%s）\n"
                        "这个数没有引擎收据（runs/receipts/ 找不到同值 ±0.50%%）。\n"
                        "  reason=%s：%s"
                        % (_m_c, _t_c, _r_c["reason"], _r_c["reason"]), WARN), flush=True)
                print(_c("[bench_std] ✗ 交付物拒写（fail-closed）：%d 个变体的数无收据"
                         % len(_bad_chk), WARN), flush=True)
                return 2
        _doc = {}
        try:
            _p = write_bench_std(a.bench_std, card, ab,
                                 {vmap[t] for t in tags}, denominator=_den,
                                 stamp=_stamp, uuid_map=_umap,
                                 impl_str=getattr(a, "impl_str", None))
        except ImplContractError as _e:
            # 漏洞2 fail-closed：impl 契约不过 → 整轮不算完成，**不写交付物、
            # 不记账**。写一份 harness 解析不了的交付物等于给下游一个假产物。
            print(_c("[bench_std] ✗ 交付物契约不满足（fail-closed，未写出）：%s"
                     % _e, WARN), flush=True)
            return 2
        if _p:
            _doc = json.loads(Path(_p).read_text())
            if _deliver:
                # 标记"这份交付物是引擎直接写出的" —— 闭环 ④（信任环）据此判 PASS：
                # 只有一份数字，不存在"agent 自量 vs 引擎"的分歧。
                _doc.setdefault("detail", {})["delivered_by"] = "loop.py run --deliver"
                Path(_p).write_text(json.dumps(_doc, ensure_ascii=False, indent=2))
            _sh = _doc.get("shapes") or []
            print("[bench_std] 交付物已生成：%s（%d 个形状档）"
                  % (_p, len(_sh)), flush=True)
            if _deliver:
                # --deliver 是交付路径：形状名不能是 default（opbench 会判形状不符）
                _bad = [s0.get("uuid") for s0 in _sh if str(s0.get("uuid")) == "default"]
                if _bad:
                    print(_c("[deliver] ✗ 有 %d 个形状档的 uuid 落成 \"default\" ——"
                             "卡的 shapes.yaml 里没有匹配 params 的形状名。"
                             "请给 shapes.yaml 补该形状，或让 ab.py 带上 shape 名。"
                             % len(_bad), WARN), flush=True)
                    return 2
                print("[deliver] ✓ 交付就位，generated_by=%s"
                      % ((_doc.get("detail") or {}).get("generated_by")), flush=True)
        else:
            print(_c("[bench_std] 没写出来：ab 结果里没有可用的实测耗时"
                     "（所有变体都被跳过？）—— 交付物缺失，本轮不算完成", WARN), flush=True)

    acc = {}
    # 精度门是**可选适配器**。它的参数同样由卡片声明（acc_args），
    # 不能把 sparse-mla 的 --qscale/--skv 写死——那张卡的 qscale 是 logit 尺度，
    # 别的算子没有这个概念。原实现让 rmsnorm 这类卡要么报参数错、要么跑到错的档位。
    acc_adapter = d.get("acc", "bench/acc_probe.py")
    if not a.no_acc and (card / acc_adapter).exists():
        acc_json = db_dir(card) / "_acc.json"
        acc_args = d.get("acc_args")
        if acc_args is None:
            acc_args = ["--qscale", *[str(x) for x in (a.qscale or d.get("acc_qscale") or [1, 10])],
                        "--skv", str(skv[0])]
            print("note: 未声明 defaults.acc_args，退回 sparse-mla 默认（--qscale/--skv）",
                  flush=True)
        else:
            acc_args = [str(x) for x in acc_args]
        # **传变体名，不传候选 id**（2026-11-25 修）。记录里 acc 的键是
        # v["tag"]（变体名），而 a.tags 是候选 id —— 两者不同（候选 id ≠ 变体名，
        # 这个区别本文件 1340 行已经写过一次）。原来这里直接传 a.tags，
        # 于是 acc_probe 报的 tag 都对不上，acc 永远为空，acc_ok 恒 False。
        # 这和「全仓 0 条 acc_ok=true」是同一个根因：不是没测，是测了没接上。
        acc_tags = [vmap.get(t, t) for t in a.tags]
        cmd = [sys.executable, str(card / acc_adapter), *acc_tags,
               "--json", str(acc_json), *acc_args]
        print("$ " + " ".join(cmd), flush=True)
        if subprocess.call(cmd, **_json_child_stdio()) == 0 and acc_json.exists():
            raw = json.loads(acc_json.read_text())
            for qs, node in (raw.get("qscale") or {}).items():
                for row in node.get("rows", []):
                    acc.setdefault(row["tag"], {})[qs] = row

    _tol_meta = load_tolerance_json(card)
    tol = a.tol or _tol_meta.get("atol") or load_contract_tol(card)
    primary = "%g" % float(a.primary_qscale or d.get("acc_primary_qscale") or 1.0)
    stress_mult = float(a.stress_mult or d.get("acc_stress_mult") or 1.5)
    # 校准记录不参与合计（否则全是 CALIBRATION_ONLY 时会显示初始值
    # ACCEPTED_BITEXACT —— 实测 2026-11-28 新卡第一条记录就是这样，误导性极强）。
    worst = None
    # 判定的"好坏"排序。ACCEPTED_NO_NUMERICS 必须排在 ACCEPTED_NUMERICS 之前
    # （没测精度 ≠ 精度合格，更不能和逐位一致同级）。
    # ACCEPTED_VS_TASK_BASELINE 排在 INCONCLUSIVE 之后、ACCEPTED_NO_NUMERICS 之前：
    # 它是「赢了，但只赢过题目基线」——比没结论好，但不是可声称的胜利。
    order = ["ERROR", "REJECTED_ACCURACY", "REJECTED_NO_GAIN", "INCONCLUSIVE",
             DECISION_VS_TASK_BASELINE,
             "ACCEPTED_NO_NUMERICS", "ACCEPTED_NUMERICS_PENDING_E2E",
             # A1（2026-12-04）：端到端已验证 —— 比 PENDING_E2E 强、比 BITEXACT 弱。
             # 必须进 order：下面 `order.index(decision)` 遇到表外值会 ValueError。
             "ACCEPTED",
             "ACCEPTED_BITEXACT"]

    print("\n%-14s %-9s %-8s %s" % ("tag", "skv", "Δ%", "判定"))
    _best_tag, _best_ms = None, None
    _recs_by_tag = {}
    for run in ab["runs"]:
        for v in run["variants"]:
            decision, why = decide(
                {"median_ms": run["base_ms"], "mad_ms": run.get("base_mad", 0.0)},
                v, acc.get("base"), acc.get(v["tag"]), tol, primary, stress_mult,
                record_mode=ab.get("measure_mode"), card=card)
            # 显著性：与 decide 内部同一判据（3×max(MAD)），只是单独取出来给主张门用
            _sig, _ratio, _why = _significant(
                {"median_ms": run["base_ms"], "mad_ms": run.get("base_mad", 0.0)},
                {"median_ms": v.get("ms"), "mad_ms": v.get("mad", 0.0)})
            sig = bool(_sig)
            # shape_key 原先写死 "s%dk%d"（sparse-mla 的 S 与 KV）。
            # 改成：优先用适配器自报的 shape_key，否则用 sweep 值，都没有就用 "default"。
            shape_key = (ab.get("shape", {}).get("shape_key")
                         or ("s%dk%d" % (ab.get("shape", {}).get("S") or a.s or 0, run.get("skv", 0))
                             if run.get("skv") is not None else "default"))
            if decision == "ACCEPTED_NUMERICS":
                decision = "ACCEPTED_NUMERICS_PENDING_E2E"
            _cal = (declared.get(_cid_of(v["tag"])) or {}).get("purpose") == "calibration"
            if _cal:
                why = ("校准口径：base=correctness_only 参考实现，不声称收益"
                       "（原判定 %s，Δ=%.1f%%）"
                       % (decision, v.get("delta_pct") or 0.0))
                decision = "CALIBRATION_ONLY"
            # ---- 漏洞1 修复：base 不是该 shape 的当前最强 ⇒ ACCEPTED 降级 ----
            # 防的是 2026-12-02 的假胜利：判 ACCEPTED −68%，实际比当前最强慢 2.4%。
            # 维度是 shape：knowledge 按档存最好成绩，pub-2048 的最强不能给
            # pub-4096 的结论背书（不在场的档一律不能声称「打赢最强」）。
            # `run.shape` 可能是 dict（部分 ab.py 直接回 dict），也可能空串。
            # 原实现 `str(run.get("shape") or ...)` 遇到空串会**短路**掉后面的
            # `_name` —— 实测 flash-mla 的 ab.py 顶层 shape 带 `_name` 但
            # runs[].shape 是 ''，于是记录里 shape 恒为空，distill 认不出形状，
            # best_known 永远「未测」⇒ promote 不可达（2026-12-05）。
            _rs = run.get("shape")
            _rs = (_rs.get("_name") or _rs.get("shape")) if isinstance(_rs, dict) else _rs
            _as = ab.get("shape")
            _as = (_as.get("_name") or _as.get("shape")) if isinstance(_as, dict) else _as
            _run_shape = str(_rs or _as or "")
            _base_meta = _base_record_fields(_base_res, _run_shape)
            # ── P0（2026-12-05）：脏分母硬阻断 ──
            #
            # 背景：`_base_health()` 早就算出「本次重测分母比历史最好慢 >3%」并写进
            # 账本，但**全仓没有任何一处读它做阻断**（审计实测：174 条账本里 4 条
            # `base_health.ok=False` 仍判 ACCEPTED，分母偏离 5%~207%）。
            # 后果是 Δ 里混着分母漂移：「-5.7% 加速」实际是分母慢了 5% 造成的。
            #
            # 铁律：分母不可信 ⇒ 本轮**不产出任何可声称的结论**。判定强制
            # INCONCLUSIVE（比 REJECTED 弱——方向没被证伪，只是这一轮测不准），
            # 且 why 里带明偏离量，让 agent 知道该重测而不是换方向。
            #
            # 刻意放在**降级之前**：降级只在「已判 ACCEPTED」时有意义；脏分母下
            # 连 ACCEPTED 都不该出现。校准轮（_cal）不受影响——它本来就不声称收益。
            _bh = _base_health(card, _run_shape, run["base_ms"])
            if not _cal and (_bh or {}).get("ok") is False:
                _dec0 = decision
                decision = "INCONCLUSIVE"
                why = ("脏分母熔断：本次 base %.5f ms 比历史最好 %s ms 慢 %s%% —— "
                       "Δ=%.1f%% 不可信，本轮不出结论（原判定 %s）。"
                       "请重测 base（窗口空闲时重跑），不要据此换方向。"
                       % (run["base_ms"], _bh.get("history_ms"),
                          _bh.get("deviation_pct"), v.get("delta_pct") or 0.0, _dec0))
                print(_c("  [脏分母熔断] %s：%s" % (v["tag"], _bh.get("reason")), WARN))
            _dec0 = decision
            if not _cal and _should_downgrade(_dec0, _base_meta, v.get("ms")):
                _known = _base_meta["base_known_best"]
                why = ("%s；base=%s（%s）不是该 shape(%s) 的当前最强%s —— 这个赢只是"
                       "相对题目基线，**不是打赢当前最强**，判定降级为 %s（原判定 %s）"
                       % (why, _base_res.get("base") or "未定",
                          _base_res.get("provenance"), _run_shape or "?",
                          ("（knowledge 当前最强=%s）" % _known["variant"]
                           if _known else "（knowledge 无该 shape 的已知最强）"),
                          DECISION_VS_TASK_BASELINE, _dec0))
                decision = _downgrade_decision(_dec0, False)
            # ── A1：端到端转正（2026-12-04）──
            #
            # 位置刻意选在**降级之后、worst 之前**：
            #   · 降级之后 —— 若 base 不是当前最强，判定已变 VS_TASK_BASELINE，
            #     不该再转正（那不是真胜利，跑 e2e 也没意义）；
            #   · worst 之前 —— worst 与 _best_tag 都必须看到**最终**判定，
            #     否则「e2e 过了」的变体仍被当成 PENDING_E2E 排除出冠军候选。
            #
            # 触发条件严格三条，缺一不转：
            #   ① 判定正是 PENDING_E2E（别的判定不需要 e2e）
            #   ② 命令行给了 --e2e（没给就保持原判，绝不自动转正）
            #   ③ 命令真的跑完且 rc=0
            _decision, _e2e_info, _e2e_suffix = apply_e2e_decision(
                decision, getattr(a, "e2e", None), card, variant=v["tag"])
            if _e2e_info is not None:
                decision = _decision
                why = why + _e2e_suffix
                if _e2e_info.get("tail"):
                    print(_c("  [e2e] rc=%s 尾部：\n%s"
                             % (_e2e_info.get("rc"), _e2e_info["tail"]), WARN))
            if not _cal and (worst is None or order.index(decision) < order.index(worst)):
                worst = decision
            # 记录本轮最好的可接受实现，跑完后晋升为下一轮基线。
            # **降级判定不晋升**：只赢题目基线的实现不能当下一轮的分母，
            # 否则链条会拿弱参照滚动（和 promote_base 的「不慢于当前基线」同一原则）。
            if (not _cal and str(decision).startswith("ACCEPTED")
                    and decision not in ("ACCEPTED_NO_NUMERICS",
                                          DECISION_VS_TASK_BASELINE)):
                if _best_ms is None or (v.get("ms") or 1e9) < _best_ms:
                    _best_tag, _best_ms = v["tag"], v.get("ms")
            _skv_disp = run.get("skv")
            print("%-14s %-9s %+8.1f %s  %s" % (v["tag"],
                  _skv_disp if _skv_disp is not None else "-", v.get("delta_pct", 0.0),
                                                decision, why))
            _rec = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card.name,
                "tag": v["tag"], "skv": run.get("skv"),
                # ★ 2026-12-05：候选 id 与被跑的变体名**不是一回事**，两者都要记。
                # `tag` 一直是变体名（历史原因，下游按它建索引）；而 `ablate`
                # 要找的是候选 id（`<冠军>-no-<方法>`）。只记变体名时，消融件
                # 跑过也认不出来（实测 op-silu-mul 的 split-2）。
                "candidate": _cid_of(v["tag"]) or v["tag"],
                "direction": (declared.get(_cid_of(v["tag"])) or {}).get("direction"),
                # 2026-12-03 修：原来写 `ab.get("shape", {})` 是整个 dict，
                # 但账本 schema 的 `shape` 是**字符串档位名**（见 4747 行的 shape_key）。
                # 后果：`_best_ms` 按 shape 建索引时拿到 dict 的 repr，
                # 与 knowledge/bench_std 的 "pub-2048" 永远对不上 → brief 按错档统计。
                "shape": _run_shape,
                "base_ms": run["base_ms"], "base_mad": run.get("base_mad", 0.0),
                # 纪律 3：基线必须**同窗口重测**。ab.py 每轮重测 base（retested）；
                # ledger 表示用了账本旧分母（此时 Δ 不许写进报告结论）。
                "base_source": "retested",
                # ★ 2026-12-04 修：retested 分母可能落在脏窗口。
                # 实测（attempt-24）：pub-4096 重测成 0.30432，而任务线 0.2880、
                # 上臂 0.2894 —— 慢了 5%，属于坏分母。对它算出的 -4.89% 无意义
                # （对 0.2880 实际是 -0.5%，只能 inconclusive）。
                # 这里记下「本次 base 相对历史最好偏离多少」，超 3% 标 suspect。
                "base_health": _base_health(card, _run_shape, run["base_ms"]),
                "fm_ms": run.get("fm_ms"), "fm_ratio": run.get("fm_ratio"),
                "cand_ms": v.get("ms"), "mad": v.get("mad"),
                "delta_pct": v.get("delta_pct"), "ratio_vs_base": v.get("ratio_vs_base"),
                "maxdiff": v.get("maxdiff"), "rel": v.get("rel"),
                "repeat_ms": v.get("repeat_ms"),
                "repeat_spread": v.get("repeat_spread"),
                "acc": acc.get(v["tag"], {}), "tolerance": tol,
                # ★ 2026-12-03 impl-j 事故：evidence_kind 是**卡级**判定
                # （judge._evidence_kind 读 variants.yaml 的 role），而 variants.yaml
                # 每次 attempt staging 可能不同 → 历史记录语义会翻转（同一份 acc
                # 数字 max_ulp 423/cos 0.99999446 一字未变，16:25 self →
                # 16:28 vendor）。等于换口径过关。
                # 这里把**判据本身**固化进记录，并打 frozen 标记：
                # 以后任何重判都不许改它（`_frozen_evidence_kind` 只读不写）。
                "evidence_kind": _tol_meta.get("evidence_kind"),
                "evidence_kind_source": _tol_meta.get("evidence_kind_source"),
                "evidence_kind_frozen": True,
                "tolerance_sha256": _tol_meta.get("sha256"),
                "decision": decision, "reason": why,
                # A1：端到端质量门的完整证据（命令原文 + rc + 耗时 + 输出尾部）。
                # None = 本轮没跑 e2e（不是「跑过且通过」）—— 消费方据此区分。
                "e2e": _e2e_info,
                # 降级前的原判定（有 ACCEPTED_* 被降级时留痕；没降级为 None）。
                "decision_original": (_dec0 if _dec0 != decision else None),
                # ---- 漏洞1 的账本留痕：这一轮到底跟谁比、为什么算/不算「当前最强」----
                **_base_meta,
                "base_role": ("correctness_only" if _cal else None),
                "forced": bool(a.force and v["tag"] in refuted),
                # 完成判定的裁决码：run 不跑 done_when（那是 verify 的事），记 None 让
                # 流水里字段恒在，消费方不必按记录类型分叉。
                "done_when_rc": None,
                # P0-1：测量模式必填。ab.py 的值原样搬运，缺失写 "unknown"。
                # 缺这个字段，结论的符号都不可信（R0 就是这么翻车的）。
                "measure_mode": str(ab.get("measure_mode") or "unknown"),
                # 前置检查被跳过 ⇒ 这数不进 atlas（见 sync_atlas_measurement）
                "preflight_skipped": bool(_skip_pf),
                # **五元组回填**：record 自己的 `caliber` 是 ab.py 报的薄口径
                # （只有 what/alloc/state/shape/device），完整五元组在 bench_std 里。
                # 不回填的话，「每轮五元组完整」按 record 判不过、按交付物判过，
                # 同一轮两种说法（2026-12-01 实测）。缺失的键就是 None，不假装完整。
                #
                # ★ 2026-12-05：**引擎自己能算的就地算，不等交付物**。
                # 原实现五项**全部**从 `_doc`（bench_std.json）取，而 `_doc` 只在
                # 「带了 --bench-std 且 cwd 有 results/」时才生成 ⇒ 普通 `run`
                # 五元组恒空 ⇒ `is_first_champion()` 判 False ⇒ `champ=None`
                # ⇒ 冠军链永久断 ⇒ 每轮都推 explore（实测 op-silu-mul 反复触发）。
                #
                # 其中三项本就不依赖交付物：
                #   · impl_sha256 —— 读卡内实现文件的 hash
                #   · sclk_mhz    —— hy-smi 当场读
                #   · contention  —— 测量期间卡占用（preflight 已判过空闲）
                # 只有 `caliber_sha256`（口径指纹）与 `denominator_variant`
                # 必须来自交付物 —— 它们是「这份数按什么口径量」的承诺，
                # 引擎没有资格替交付物作保，缺就保持 None。
                "five_tuple": _five_tuple(card, _doc, ab),
                # ---- 迭代链的 4 个字段（v4 §3）。少了它们，下一轮无法回读：
                # 不知道该方向预期多少（expected_effect）、为什么试（root_cause_signal）、
                # 按什么键检索（trigger_pattern）、算不算证伪（falsified）。
                # declared 的键是「候选 id」，而这里 v["tag"] 是「变体名」。
                # 所以先按 vmap 反查候选 id，否则 direction/expect 永远是 None
                # （第一版就是这样，字段进了 record 但全是空——比没进更糟，
                #  因为它看起来像"记录了"）。
                **({"expected_effect": (declared.get(_cid_of(v["tag"])) or {}).get("expect"),
                    "root_cause_signal": _bn_signal(card),
                    "trigger_pattern": {
                        "bound": bound,
                        "signal": _bn_signal(card),
                        "direction": (declared.get(_cid_of(v["tag"])) or {}).get("direction"),
                    }}),
                "falsified": _falsified_of(decision),
                # ---- 主张门的三项输入（run 只记录，不拒绝）
                "caliber": {
                    # adapter（bench/ab.py）的输出优先；它没写的才标 unstated。
                    # 字段名沿用 op-bench 契约：what / alloc / state / shape / device
                    "what": _caliber_get(ab.get("caliber") or {}, "what") or "unstated",
                    "alloc": _caliber_get(ab.get("caliber") or {}, "alloc"),
                    "state": _caliber_get(ab.get("caliber") or {}, "state") or "unstated",
                    "shape": shape_key,
                    "device": (ab.get("caliber") or {}).get("device") or "unstated",
                },
                "significant": bool(sig),
                # --no-acc 时 acc_ok 恒为 False：比较可以跑，主张不许下
                "acc_ok": bool(acc.get(v["tag"])) and not a.no_acc,
                # ---- B2（2026-12-04）：三个**统计维度**字段 ----
                #
                # 为什么（交接文档 §5 B2 + DATA-CONTRACT-AUDIT §二 缺失 1-2）：
                # 293 条记录里 level/backend/action 全空，于是
                #   · P0–P4 五层覆盖统计不出来（只能事后按关键词猜）
                #   · 语言选择（triton / hip / vendor-lib）无法审计
                #   · 分段 attempt 无法按 action 统计覆盖率
                # 判据原文：新记录 100% 含这三个字段。
                #
                # 取值来源（**不猜**）：
                #   level    ← 候选的 `level`（generator 写的 P0–P4）；
                #             候选没写 → "unknown"（不是编一个 P2）
                #   action   ← 本次调用的**动作**：`run` 是 ab_test，
                #             其它子命令各自对应（见 _ACTION_OF_CMD）
                #   backend  ← 变体实现的技术栈；从 impl 路径/变体名判，
                #             判不出 → "unknown"
                "level": _cand_level(declared, v["tag"]),
                "action": "ab_test",
                "backend": _variant_backend(card, v["tag"]),
                # ---- 五项审计需要的三个字段（claim 会用）----
                # 实测 2026-11-28：`claim` 一上来就判引擎自己的记录 FAIL ——
                # 缺复跑命令 / 实现定位 / 环境指纹。我们要求 agent 留痕，
                # 自己的账本先得可审计。
                #
                # ★ 2026-12-04 修：原来写死 `%s/bench/ab.py:_measure` —— 那是
                # **计时循环**，不是算子实现。全仓 293 条记录 100% 是这个值，
                # 于是 promote 没有任何办法判断「这条记录到底跑的哪个实现」
                # （交接文档 §4 问题 2：impl-b/c/d 因此被晋升成基线 → 污染）。
                # 现在按变体 runner 反解真实实现（与交付物 `impl` 同一个解析器
                # `_impl_from_variant_runner`）；反解不出来就**如实写反解失败**，
                # 不再谎报成 bench/ab.py。
                "impl": _ledger_impl_text(card, v["tag"]),
                "command": " ".join(cmd),
                # adapter 的环境指纹原样保留：claim_gate 在 caliber 缺 device 时
                # 从这里回落取 gfx/device，避免位置不同就误判口径不全。
                "env": {**(ab.get("env") or {}), **_env_fingerprint()},
            }
            _rec["base_measured_at"] = _rec["ts"]
            # §10.7 三状态（unconfirmed / not_improved / unverified_methods）
            _sd_mod = _engine("selfdev")
            _rec["candidate_state"] = (_sd_mod.candidate_state(_rec)
                                       if _sd_mod is not None else None)
            if _analysis_probs:
                _rec["analysis_problems"] = _analysis_probs
            # ★ 2026-12-04 attempt-22：写入前把五元组从 bench_std.json 补进记录。
            #
            # 实测：bench_std.json 有 code={impl_sha256:"5276da17..."}，
            # 但账本记录的 code/caliber/window/denominator 全是 None →
            # 记录不可追溯，claim 永远 FAIL:evidence。
            # _five_tuple_of 只在**读取时**补（promote 用），写入时没补。
            # 这里写前补齐：缺哪项从 bench_std.json（多根）拿。
            try:
                _ft, _ft_miss = _five_tuple_of(card, _rec)
                for _fk in ("caliber", "code", "env", "window", "denominator"):
                    if (_fk not in _ft_miss) or _ft.get(_fk):
                        if not isinstance(_rec.get(_fk), dict) or not _rec.get(_fk):
                            if _ft.get(_fk):
                                _rec[_fk] = _ft[_fk]
                if _ft_miss:
                    print("[record] 五元组仍缺：%s" % ", ".join(_ft_miss), file=sys.stderr)
            except Exception as _fe:                  # noqa: BLE001
                print("[record] 五元组合并失败：%s" % _fe, file=sys.stderr)
            # ★ 可疑 INCONCLUSIVE：标 needs_remeasure，next 会生成重测动作；
            #   记录里留痕（不伪造结论，只是把"必须加采样"写成机器可读）。
            if _is_suspect_inconclusive(decision, _rec.get("delta_pct")):
                _rec["needs_remeasure"] = True
                print(_c("噪声内可疑收益：%s Δ%+.2f%% → INCONCLUSIVE 不算结论，"
                         "需加采样重测（next 会给 remeasure 动作）"
                         % (v["tag"], float(_rec.get("delta_pct") or 0)), WARN),
                      flush=True)
            append_record(card, _rec)
            _recs_by_tag.setdefault(v["tag"], []).append(_rec)
    # ---- P1-C：交付物与最终判定对账（bench_std 写在判定前，这里按判定收回）----
    # 为什么（attempt-62 实测）：REJECTED_ACCURACY 那版（max_abs=5.13 / cos=0.783）
    # 的 0.2232/0.3837 ms 照样写进了交付物；agent 回退实现后 harness 精度门跑
    # **回退后的代码**是过的 → 「数值正确 + 数字来自错实现」的假账。脏分母的
    # INCONCLUSIVE 同理。只有 ACCEPTED* 的实测数字可 claim（见 deliverable 模块）。
    # 归属说明：本块随共享工作树被 p1-e 的 b406074 一起提交（内容未变），
    # P1-C 这里显式补归属与交接记录，见 updates/handoff/P1-C-NOTES.md。
    if getattr(a, "bench_std", None):
        _bs_fin = Path(str(a.bench_std))
        if not _bs_fin.is_absolute():
            _bs_fin = Path.cwd() / _bs_fin
        try:
            _fin = _DELIV.finalize_bench_std(
                _bs_fin, [r for _rs in (_recs_by_tag or {}).values()
                          for r in (_rs if isinstance(_rs, list) else [_rs])])
            for _d in _fin.get("dropped") or []:
                print(_c(
                    "[bench_std] ✗ %s（%.6g ms）判定 %s —— 数字不可 claim，已从"
                    "交付物撤下：%s" % (_d.get("uuid"), _d.get("median_ms") or 0.0,
                                        _d.get("decision"), _d.get("why")),
                    WARN), flush=True)
            if _fin.get("removed"):
                print(_c(
                    "[bench_std] ✗ 没有可 claim 的形状 → results/bench_std.json 已改名"
                    "为 %s（本轮无可交付数字；请先拿到 ACCEPTED 记录）"
                    % Path(_fin.get("audit_path") or "").name, WARN), flush=True)
        except Exception as _fe:                       # noqa: BLE001
            # fail-closed：对账不了就把交付物撤下（宁可没有，也不交假账）
            print(_c("[bench_std] ✗ 判定对账失败（%s: %s）—— 按 fail-closed 撤下交付物"
                     % (type(_fe).__name__, _fe), WARN), flush=True)
            try:
                if _bs_fin.is_file():
                    _bs_fin.unlink()
            except OSError:
                pass
    # ★ 2026-12-05（①）：方向证伪回写 —— 把本轮 REJECTED_* 的候选方向
    #   累加进 candidates.yaml 的 direction.refutes；达 MAX_DIRECTION_REFUTES
    #   即封方向，budget_problems 会拒跑，配合动态选层升级到其它层。
    try:
        _bk = _bump_direction_refutes(card, cands, declared, _recs_by_tag, a.tags)
        if _bk:
            print("[direction] 已回写方向证伪计数：%s"
                  % "、".join("%s refutes=%d%s" % (d, n, "（已封）" if sealed else "")
                             for d, n, sealed in _bk), flush=True)
    except Exception as _be:                             # noqa: BLE001
        print("[direction] 回写失败（不影响本轮）：%s" % _be, file=sys.stderr)
    print("\n合计判定：%s" % (worst or "CALIBRATION_ONLY（只有校准记录，没有可声称的收益）"))
    # `_recs_by_tag` 的值是**列表**（同一变体可能有多条）；`promote_base`
    # 要的是单条记录 ⇒ 取最后一条。直接传列表会让 `claim_gate` 报
    # `'list' object has no attribute 'get'`（实测 hip-glm-as-ablation）。
    _best_recs = _recs_by_tag.get(_best_tag) or []
    _best_rec = (_best_recs[-1] if isinstance(_best_recs, list) and _best_recs
                 else (_best_recs if isinstance(_best_recs, dict) else {}))
    promote_base(card, _best_tag, _best_ms, _best_rec,
                 to_card=bool(getattr(a, "promote_to_card", False)),
                 allow_worse=bool(getattr(a, "allow_promote_worse", False)))
    # ---- 报告（--report）：用最后一条记录 + 地板 + 下一步填成题面六问 ----
    if getattr(a, "report", None):
        _last = None
        try:
            _recs = [r for r in read_records(card) if "cand_ms" in r]
            _last = _recs[-1] if _recs else None
        except Exception:                       # noqa: BLE001
            _last = None
        _fl = None
        try:
            _fl = _nextstep().floor_state(card)  # 只为拿 floor 对象
        except Exception:                       # noqa: BLE001
            _fl = None
        if _last is not None:
            _plan = None
            try:
                _plan = _nextstep().plan_next(card)
            except Exception:                   # noqa: BLE001
                _plan = None
            try:
                _floor_obj = None
                try:
                    _floor_obj = _load_floor().resolve(card)
                except Exception:               # noqa: BLE001
                    _floor_obj = None
                _cmd = "python3 -I " + " ".join(
                    [p for p in sys.argv if p != "-I"])
                _p = write_report(a.report, card, _last, plan=_plan,
                                  floor=_floor_obj, cmdline=_cmd)
                # ══ B3：证据门检查（写 report 之后、写账本之前）══
                # 有 mcp 调用但 evidence 段没填 → 判 invalid:no_evidence
                _ev_ok, _ev_why = _check_evidence_gate(_p, _mcp_calls_this_round())
                if not _ev_ok:
                    _last = dict(_last or {})
                    _last["decision"] = "invalid:no_evidence"
                    _last["reason"] = _ev_why
                    print(_c("⚠️ 证据门：%s" % _ev_why, WARN))
                print("[report] 已生成 %s" % _p, flush=True)
            except Exception as _e:              # noqa: BLE001
                print(_c("[report] 写失败：%s: %s" % (type(_e).__name__, _e), WARN),
                      flush=True)
    if worst is None:
        # 全是校准记录：没有可声称的收益，下一步是补一条真实候选
        print("下一步：这只是校准。按瓶颈与方向补一条**真实候选**"
              "（期望收益 > 噪声），再 loop.py run。")
    elif worst == DECISION_VS_TASK_BASELINE:
        # 漏洞1 的提示语：这不是「赢了」，只是「相对题目基线赢了」。
        print("下一步：这个赢只相对于题目基线，**不是**打赢当前最强 —— "
              "先把 base 换到 knowledge 的当前最强（或显式 --base-impl 指定）重测，"
              "再决定要不要 claim / 晋升；knowledge 过期就先重蒸 knowledge。")
    elif worst.startswith("ACCEPTED_NUMERICS"):
        print("下一步：这个改动不是逐位一致的，必须补端到端质量门（GPQA/HumanEval 一档）才能进生产。")
    elif worst == "ACCEPTED_BITEXACT":
        print("下一步：先给候选补 done_when，再 loop.py verify --tag <tag>（rc=0 才算完成），"
              "然后把它落进生产文件并复测。")
    # S2：机器读的结论走 JSON，驱动方不再解析中文文案、也不 glob 账本目录。
    # 放在**最后一行**：前面的中文输出是给人看的，这一行是契约。
    if _want_json(a):
        _json_line(json.dumps({
            "card": card.name,
            "worst": worst,
            "ledger_dir": str(db_dir(card)),
            "records": _recs_by_tag,
        }, ensure_ascii=False))
    # ★ 状态累积（2026-12-03）：每次 run 自动产生状态，**agent 不需要知道**。
    # 设计依据：跨 115 个真臂统计 run 45% / status 44% / state 0%，
    # 所以状态必须挂在 run/status 上，不能是独立命令。
    # 包在 try/except：状态记失败绝不能影响 run 的返回值/退出码。
    try:
        _cm = _ctxmod()
        if _cm is not None:
            _cm.bump_iteration(a.card)
            _ph = _cm.derive_phase(a.card)
            # ★ 2026-12-05：**只有真的没达标才记失败**。
            # 原实现无条件记「本轮未达标」—— 成功的 run（ACCEPTED_*）也被记成失败，
            # 于是 status 报「EVALUATING 已失败 7 次（上限 3）」把一个已 adopted、
            # 且已是 knowledge 当前最强的变体标成「别再试」（实测 flash-mla maxn32：
            # 7 次里有 2 次 ACCEPTED_VS_TASK_BASELINE）。
            # 判据用最终决策的 accepted 结果，而不是「跑过一次」这个事实。
            _dec_all = [r.get("decision") for r in (_recs_by_tag or {}).values()
                        if isinstance(r, dict)]
            _ok_done = any(str(d or "").startswith(("ACCEPTED", "CALIBRATION_ONLY"))
                           for d in _dec_all if isinstance(d, str))
            if _ph.get("phase") not in ("ABLATING", "DELIVER") and not _ok_done:
                _cm.record_failure(
                    a.card, phase="EVALUATING",
                    plan=str(getattr(a, "tags", None) and a.tags[0] or "run"),
                    why="本轮未达标")
    except Exception as e:
        print("[warn] cmd_run: 状态累积/失败门槛记账失败，不影响本次 run："
              "%s: %s" % (type(e).__name__, e), file=sys.stderr)

    return 0


def _fake_card_dir_problem(card):
    """`-C` 指向"任务名当卡目录"的自建卡 → 返回问题文案；空 = 正常卡。

    真臂 attempt-50 实测：agent 在 attempt 里自建 skills/op-moe-layer-l1-opt
    （任务名），并在那里跑 run —— 卡内 candidates/force_language/性能门全绕过。
    PreToolUse 已拦；这里做**引擎侧兜底**（防直接 python 调用/其它入口绕过 hook）。
    """
    try:
        card = Path(str(card))
    except (TypeError, ValueError):
        return ""
    if card.name.endswith("-opt") and card.parent.name == "skills":
        canonical = card.parent / card.name[:-4]
        if canonical.is_dir():
            return ("卡目录不能用任务名：`%s` 不是卡（自建/复制卡）。正确卡目录是 `%s`；"
                    "在别处跑会绕过 candidates/force_language/性能门，属无效交付。"
                    % (card.name, canonical))
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-C", "--card", required=True, help="算子卡目录（含 candidates.yaml）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    st = sub.add_parser("status", help="当前最强 + 待做 + 记录数")
    st.add_argument("--json", action="store_true", dest="json_out",
                    help="末行输出结构化摘要（AUDIT-STRUCTURE S3）")
    qp = sub.add_parser("queue", help="打印候选队列与已证伪清单")
    qp.add_argument("--json", action="store_true", dest="json_out",
                    help="末行输出队列结构化 JSON（出题/编排侧取数用）")
    rp = sub.add_parser("report", help="从记录渲染交付表（默认只出 claimable）")
    rp.add_argument("--all", action="store_true", help="也显示未达主张门槛的记录")
    rp.add_argument("--json", action="store_true", dest="json_out",
                    help="末行输出交付表的结构化 JSON（三臂报告等取数用）")

    e = sub.add_parser("enumerate", help="列出攻击面（direction 只能从这挑），标出已封的")
    e.add_argument("--new", action="store_true", help="只打印可用的 candidates.yaml 片段")
    e.add_argument("--scenario", default=None, help="按场景给攻击面优先序")
    e.add_argument("--list-scenarios", action="store_true", help="列出所有场景")
    e.add_argument("--json", action="store_true", dest="json_out",
                   help="末行输出 {card, surfaces, scenarios}（出题/编排侧取数用）")

    rs = sub.add_parser("resume", help="上下文丢了以后：下一个该跑谁")
    rs.add_argument("--json", action="store_true", dest="json_out", help="机器可读输出")

    rd = sub.add_parser("record", help="把 agent 自己测的实验记进账本（带口径/命令/环境）")
    rd.add_argument("--tag", required=True)
    rd.add_argument("--impl", required=True, help="`<文件>:<入口>`")
    rd.add_argument("--ms", type=float, required=True, help="实测中位耗时（毫秒）")
    rd.add_argument("--base-ms", type=float, default=None, dest="base_ms")
    rd.add_argument("--mad", type=float, default=None)
    # ★ 2026-12-04 修：choices 缺 event_batched → `record --mode event_batched`
    # 被 argparse 直接拒（而 6086 行的校验却允许它）。CLAUDE.md 明确叫 agent
    # 用它，等于「文档说能用、命令跑不了」。
    rd.add_argument("--mode", default="event_isolated",
                    choices=["event_isolated", "event_batched",
                             "end_to_end", "back_to_back"])
    rd.add_argument("--command", required=True, help="完整复跑命令")
    rd.add_argument("--max-ulp", type=float, default=None, dest="max_ulp")
    rd.add_argument("--tol-ulp", type=float, default=2.0, dest="tol_ulp")
    rd.add_argument("--cosine", type=float, default=None)
    rd.add_argument("--shape", default=None)
    rd.add_argument("--skv", type=int, default=None)
    rd.add_argument("--direction", default=None)
    rd.add_argument("--notes", default=None)
    rd.add_argument("--json", action="store_true", dest="json_out",
                    help="末行输出 {ok,tag,path,decision}（失败时为 {ok:false,why}）")

    pr = sub.add_parser("promote", help="把更快且 claim PASS 的实现晋升为新基线")
    pr.add_argument("--tag", required=True)
    pr.add_argument("--dry-run", action="store_true", dest="dry_run")
    pr.add_argument("--json", action="store_true", dest="json_out",
                    help="机器可读输出（{ok,action,from,to,delta_pct,wrote,why}）")

    cl = sub.add_parser("claim", help="审计一条记录是否满足五项性质")
    # 不给 --tag 时也允许进入（--json 下输出 NO_RECORD 契约行）；
    # 人读路径仍会明说「没有 tag=None 的记录」。
    cl.add_argument("--tag", default=None)
    cl.add_argument("--json", action="store_true", dest="json_out",
                    help="机器可读输出（{tag,found,verdict,exit_code,checks,reasons}）")

    nx = sub.add_parser("next", help="下一步做什么（给 agent 的决策参考，不是命令）")
    nx.add_argument("--json", action="store_true", dest="json_out", help="机器可读输出")

    dop = sub.add_parser(
        "do",
        help="判定 + 执行一步（12 类 task_type 收口；默认只打印，--exec 才执行）")
    dop.add_argument("--exec", action="store_true", dest="do_exec",
                     help="真的执行判定出来的命令（默认只打印；会让 loop.py "
                          "next/do 重入的命令一律拒绝，防递归）")
    dop.add_argument("--json", action="store_true", dest="json_out",
                     help="机器可读输出（{ok,task_type,why,cmd,blocked_by,"
                          "executed,rc}）")

    r = sub.add_parser("run", help="跑一个实验并判定")
    r.add_argument("tags", nargs="+")
    r.add_argument("--skv", type=int, nargs="+")
    r.add_argument("--s", type=int)
    r.add_argument("--topk", type=int)
    r.add_argument("--nvalid", type=int)
    r.add_argument("--heads", type=int)
    r.add_argument("--qscale", type=float, nargs="+")
    # 默认 None 而不是 3：要区分"用户没传"和"用户传了 3"。
    # 卡的 bench_args 里常也写 --rounds；两份拼一起时后者静默覆盖前者
    # （2026-12-02 实测：CLI 传 8，卡里写 3，跑成 3 轮，iters=21 被下限门拒收）。
    r.add_argument("--rounds", type=int, default=None,
                   help="每变体测量轮数；不传则用卡里 bench_args 的 --rounds，"
                        "再没有就 3。传了就以这里为准（会摘掉卡里的，不重复传）")
    r.add_argument("--repeat", type=int, default=1,
                   help="同一 job 重复测量几次；噪声底取这几次的 spread（R1）")
    r.add_argument("--tol", type=float, help="对 fp32 参考的 max_abs 容差（默认读 contract.yaml）")
    r.add_argument("--primary-qscale", type=float, help="主口径 logit 尺度（默认 1；压力档只报退化倍数）")
    r.add_argument("--stress-mult", type=float, help="压力档允许的相对退化倍数（默认 1.5）")
    r.add_argument("--no-acc", action="store_true", help="跳过精度探针（只在你确定逐位一致时用）")
    r.add_argument("--report", default=None, metavar="PATH",
                   help="按题面六问生成实测报告 report.md（用实测数据填，不编）")
    r.add_argument("--bench-std", default=None, metavar="PATH",
                   help="把本次实测写成 opbench 口径的 results/bench_std.json。"
                        "**这是交付物的唯一合法来源**：手写的同形状文件不满足"
                        "「由引擎驱动」的可复现契约")
    r.add_argument("--deliver", default=None, metavar="PATH",
                   help="引擎生成的 bench_std.json **直接写到交付位置**"
                        "（= --bench-std + 建父目录 + 形状名校验）。"
                        "这是「信任环」的落点：交付的数字就是引擎测的数字，"
                        "agent 不需要也不应该另写一份（2026-11-29）。")
    r.add_argument("--force", action="store_true", help="允许重跑已证伪的变体")
    r.add_argument("--bench-uuid-map", default=None, metavar="A=B,C=D",
                   help="把卡内形状名映射成题面 uuid（如 prefill-8k=pub-8192）。"
                        "不映射时 bench_std 用的是卡内名字，**不合题面**")
    r.add_argument("--base-impl", default=None, dest="base_impl", metavar="VARIANT",
                   help="显式指定本轮 base（变体名）。默认由引擎取 "
                        "knowledge/best_known.json 的当前最强；显式覆盖会在记录里标 "
                        "`base_provenance=agent-override`，且 base≠当前最强时 "
                        "ACCEPTED 降级为 ACCEPTED_VS_TASK_BASELINE")
    r.add_argument("--e2e", default=None, metavar="CMD",
                   help="端到端质量门命令（A1）。微基准判定为 "
                        "ACCEPTED_NUMERICS_PENDING_E2E 时执行它：rc=0 → 转正为 "
                        "ACCEPTED；rc≠0 → REJECTED_ACCURACY。不传则不转正"
                        "（不会把「没测」读成「过了」）")
    r.add_argument("--impl-str", default=None, metavar="TEXT",
                   help="写进 bench_std 的 impl 字段（agent 指定自己的入口；"
                        "默认写成卡的 ab.py）")
    r.add_argument("--promote-to-card", action="store_true", dest="promote_to_card",
                   help="晋升基线时**同时回写卡片**（candidates.yaml 的 defaults.base "
                        "与 variants.yaml 的 role）。默认只写 runs/loop/base.json "
                        "（运行态），加这个开关才改用户文件")
    r.add_argument("--allow-promote-worse", action="store_true", dest="allow_promote_worse",
                   help="允许把比当前基线更慢的实现晋升（默认只晋升不慢于基线的）")
    r.add_argument("--json", action="store_true", dest="json_out",
                   help="末行输出本次记录的结构化 JSON（驱动方只读它，"
                        "不再 glob runs/loop/*.jsonl —— AUDIT-STRUCTURE S2）")
    r.add_argument("--analysis", default=None, metavar="PATH",
                   help="analysis.md（五段式模板，见 engine/templates/analysis.md）；"
                        "缺段 → WARN 并写进记录（软校验，不拦跑）")

    pb = sub.add_parser(
        "probe",
        help="探索性测量：一次 bench 出数，不进账本、不走六道门、永不可 claim")
    pb.add_argument("--variants", default=None, metavar="A,B",
                    help="逗号分隔的变体名（必填）")
    pb.add_argument("--shape", default="s0", metavar="S",
                    help="shapes.yaml 档位名（默认 s0）")
    pb.add_argument("--rounds", type=int, default=3,
                    help="每变体测量轮数（默认 3；probe 只要秒级）")
    pb.add_argument("--json", action="store_true", dest="json_out",
                    help="stdout 只输出一段 JSON（日志走 stderr）")

    i = sub.add_parser("impl-broken", help="实现级失败：修实现，不耗方向预算")
    i.add_argument("tag")
    i.add_argument("--reason", required=True)
    i.add_argument("--json", action="store_true", dest="json_out",
                   help="末行输出 {ok,action,tag,why}")

    d = sub.add_parser("direction-refuted", help="方向级失败：回 constrain 重定约束")
    d.add_argument("tag", nargs="?")
    d.add_argument("--direction", help="直接点名方向（候选已不在队列里时用）")
    d.add_argument("--reason", required=True)
    d.add_argument("--evidence", action="append", default=[], metavar="TYPE:TEXT",
                   help="证否证据，可重复；至少两条**不同口径**（kernel:/e2e:/pmc:/isa:）"
                        "或一条 cost_account: 流量账。单一口径「更慢」不足以否方向")
    d.add_argument("--json", action="store_true", dest="json_out",
                   help="末行输出 {ok,action,tag,why}")

    st = sub.add_parser("stalled",
                        help="变慢但结构变了：留作父代，不计方向预算、不封方向")
    st.add_argument("tag")
    st.add_argument("--reason", required=True, help="为什么这次更慢（机制）")
    st.add_argument("--what-changed", required=True, dest="what_changed",
                    help="结构上变了什么（父代复用要看这个）")
    st.add_argument("--ratio", help="相对 parent 的耗时比（>1 表示更慢），有就写")
    st.add_argument("--direction", help="候选已不在队列里时直接点名方向")
    st.add_argument("--json", action="store_true", dest="json_out",
                    help="末行输出 {ok,action,tag,why}")

    f = sub.add_parser("refute", help=argparse.SUPPRESS)   # 已拆分，保留只为给出迁移提示
    f.add_argument("tag", nargs="?")
    f.add_argument("--reason")
    f.add_argument("--json", action="store_true", dest="json_out",
                   help="末行输出 {ok,action,tag,why}")

    v = sub.add_parser("verify", help="跑候选的 done_when；rc=0 才允许 adopted")
    v.add_argument("--tag", required=True)
    v.add_argument("--allow-no-record", action="store_true",
                   help="允许没有 run 记录也 verify（仅用于纯构建/契约类候选）")
    v.add_argument("--json", action="store_true", dest="json_out",
                   help="末行输出 {ok,action,tag,why}")

    a2 = sub.add_parser("adopt", help="旧名，等价于 verify（完成判定由命令裁决）")
    a2.add_argument("tag")
    a2.add_argument("--json", action="store_true", dest="json_out",
                    help="末行输出 {ok,action,tag,why}")

    dg = sub.add_parser(
        "diagnose",
        help="explore/advance 之前的决策门：roofline.json 的 layer → tune/structure/补分析")
    dg.add_argument("--json", action="store_true", dest="json_out",
                    help="机器可读输出（{ok,action,diagnose}）")

    pd = sub.add_parser(
        "paired",
        help="4 轮 AB/BA 配对测量：四轮全过噪声门才算 improved（单次 3×MAD 之外的复测门）")
    pd.add_argument("--control", required=True, help="对照组 tag（候选 id 或已实现变体名）")
    pd.add_argument("--candidate", required=True, help="候选组 tag")
    pd.add_argument("--rounds", type=int, default=4,
                    help="轮数（默认 4 = hygon 配对门；少于 4 拒绝）")
    pd.add_argument("--max-regression-pct", type=float, default=5.0,
                    dest="max_regression_pct",
                    help="每 case 允许的最大退化百分比（默认 5%%）")
    pd.add_argument("--noise-pct", type=float, default=2.0, dest="noise_pct",
                    help="噪声门百分比（默认 2%%：四轮比值都要 > 1/(1-noise)）")
    pd.add_argument("--shape", default=None, help="adapter 的形状名（默认用卡的 bench_args）")
    pd.add_argument("--measure-mode", default=None, dest="measure_mode")
    pd.add_argument("--allow-busy", action="store_true", dest="allow_busy",
                    help="窗口 HCU≥20%% 时仍要跑（默认拒跑；脏窗口的数不能进结论）")
    pd.add_argument("--timeout", type=int, default=600)
    pd.add_argument("--json", action="store_true", dest="json_out",
                    help="机器可读输出（{ok,action,control,candidate,status,...}）")

    tb = sub.add_parser(
        "toolbox",
        help="引擎工具清单：按状态给出可复制的检查器命令（真源 engine/toolbox.py）")
    tb.add_argument("--stage", default=None,
                    help="按状态渲染（no_candidate / has_candidate / has_champion）")
    tb.add_argument("--all", action="store_true", help="全部工具明细（含 when）")
    # ★ 2026-12-05 修：`--show <id>` 曾不存在，导致 `scripts/mcp_toolbox_server.py`
    #   里 10 个 MCP tool 全部 rc=2（unrecognized arguments）。它们在 agent 的
    #   CLAUDE.md 工具表上排第 5–11 位，真臂实测因此 0–1 次 MCP 调用。
    #   这里补回，并用 `toolbox.by_id` 做**精确匹配**（不模糊猜 id）。
    tb.add_argument("--show", default=None, metavar="TOOL_ID",
                    help="只打印一条工具的明细与可复制命令（MCP tool 的入口）")
    tb.add_argument("--check", action="store_true",
                    help="自检：TOOLS 的 path 全存在 + STAGE_ORDER 与 TOOLS 一致")
    tb.add_argument("--selfcheck", action="store_true", dest="selfcheck",
                    help="逐条验证每条工具的脚本存在且 `--help` 可执行"
                         "（给 agent 的命令必须条条能跑；2026-12-03 路径基准事故）")

    ab = sub.add_parser(
        "ablate",
        help="冠军 top-2 归因：attribution=ms_ablated−ms_champion；缺消融件=None（unknown）")
    ab.add_argument("--champion", required=True, help="冠军 tag（要有 run 记录）")
    ab.add_argument("--changes", default=None,
                    help="逗号分隔的改动名（candidates.yaml 的 methods.id）")
    ab.add_argument("--baseline", default=None,
                    help="归因基准 tag（默认从冠军记录/方法推断）")
    ab.add_argument("--limit", type=int, default=2,
                    help="只做 top-2 改动（硬上限 2，控制成本）")
    ab.add_argument("--json", action="store_true", dest="json_out",
                    help="机器可读输出（{ok,action,champion,status,changes,...}）")

    a = ap.parse_args()
    a.card = Path(a.card).resolve()
    _fake = _fake_card_dir_problem(a.card)
    if _fake:
        print("拒绝跑：" + _fake)
        return 2
    if _DEGRADED:
        return _missing_module(a)
    # claim 的 --tag 在 --json 下可以缺省（输出 NO_RECORD 契约行）；人读路径
    # 仍按原来的必填处理（argparse 式报错、rc=2），默认行为不变。
    if a.cmd == "claim" and a.tag is None and not _want_json(a):
        ap.error("the following arguments are required: --tag")
    handler = {"status": cmd_status, "next": cmd_next, "do": _cmd_do,
               "record": cmd_record,
               "claim": cmd_claim, "promote": cmd_promote, "queue": cmd_queue, "run": cmd_run,
               "probe": cmd_probe,
               "report": cmd_report, "enumerate": cmd_enumerate,
               "resume": cmd_resume,
               "impl-broken": cmd_impl_broken,
               "direction-refuted": cmd_direction_refuted,
               "stalled": cmd_stalled,
               "refute": cmd_refute, "verify": cmd_verify,
               "adopt": cmd_adopt,
               # 自研层（判据/实现分别在 engine/selfdev.py / engine/paired.py /
               # engine/ablate.py；这里只做注册，不写第二份判据）
               "diagnose": lambda x: _engine("selfdev").cmd_diagnose(x),
               "toolbox": lambda x: _cmd_toolbox(x),
               "paired": lambda x: _engine("paired").cmd_paired(x),
               "ablate": lambda x: _engine("ablate").cmd_ablate(x)}[a.cmd]
    if not _want_json(a):
        return handler(a) or 0
    # --json 契约：日志走 stderr，stdout 只留契约行。命令自己没给契约行时，
    # 兜底给一条 `{ok,action,tag,why}`（写命令的失败路径就是这么来的）。
    real = _OUT.begin_json()
    sys.stdout = sys.stderr
    rc, why = 0, ""
    try:
        rc = handler(a) or 0
    except Exception as exc:                     # noqa: BLE001
        # 命令内部炸了也要守住契约：traceback 走 stderr，stdout 末行仍是结构化失败。
        traceback.print_exc(file=sys.stderr)
        rc, why = 1, "%s: %s" % (type(exc).__name__, exc)
    finally:
        if not _OUT.json_emitted():
            _json_line(json.dumps({"ok": rc == 0, "action": a.cmd,
                                   "tag": getattr(a, "tag", None), "reason": why},
                                  ensure_ascii=False))
        sys.stdout = real
        _OUT.end_json()
    return rc


if __name__ == "__main__":
    sys.exit(main())
