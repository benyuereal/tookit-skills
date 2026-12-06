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
    for _mod_name in ("loop_ledger", "loop_gates", "loop_base", "loop_impl", "loop_promote", "loop_views", "loop_actions",
                      "loop_run_gates", "loop_run_measure", "loop_run_eval", "loop_run_final"):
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
    """跑一个实验：门 → 测量 → 交付 → 判定/记账 → 交付对账/归因（P3.3b 拆阶段）。

    本函数**只做编排**：7 个阶段函数在 `engine/loop_run_*.py`，函数体是从旧
    cmd_run 逐段搬出的原语句（门顺序、短路语义、stdout 文案一字未改，仅把阶段
    之间的变量改成显式 `ctx` 传参、跨模块名字改成显式兄弟模块引用）。
    拆分前后对账见 `updates/handoff/P3.3b-WIP-NOTES.md`。

    阶段与旧行段对应：
      1. `precheck`      状态/模板/基线完整性/候选队列/回归拒绝/瓶颈·done_when·
                             层·预算·天花板门（旧 168–322）
      2. `resolve_base`  base 角色/自比/冠军/校准/bench 适配器/自研预检 +
                             变体映射/bench 参数/GPU 选择（旧 324–487）
      3. `measure`       HCU 采样 + repeat_measure 起 bench 子进程（旧 488–507）
      4. `deliver`       收据 + bench_std（判定前落盘）+ 精度探针/容差（旧 509–692）
      5. `evaluate`      逐变体判定 `_decide_variant` + 记账 `_record_variant`（旧 695–996）
      6. `finalize`      bench_std 判定对账/方向证伪回写/晋升/报告/JSON（旧 997–1116）
      7. `record_state`  轮次/阶段/失败门槛状态累积（旧 1117–1144）
    """
    _gates = _MODS["run_gates"]
    _measure = _MODS["run_measure"]
    _eval = _MODS["run_eval"]
    _final = _MODS["run_final"]
    ctx = {}
    # 判定的「好坏」排序。ACCEPTED_NO_NUMERICS 必须排在 ACCEPTED_NUMERICS 之前
    # （没测精度 ≠ 精度合格，更不能和逐位一致同级）。
    # ACCEPTED_VS_TASK_BASELINE 排在 INCONCLUSIVE 之后、ACCEPTED_NO_NUMERICS 之前：
    # 它是「赢了，但只赢过题目基线」——比没结论好，但不是可声称的胜利。
    # **留在 cmd_run**：test_a1_e2e_gate 直接 inspect 本函数源码检查 ACCEPTED 在表里。
    ctx["order"] = ["ERROR", "REJECTED_ACCURACY", "REJECTED_NO_GAIN", "INCONCLUSIVE",
                    DECISION_VS_TASK_BASELINE,
                    "ACCEPTED_NO_NUMERICS", "ACCEPTED_NUMERICS_PENDING_E2E",
                    # A1（2026-12-04）：端到端已验证 —— 比 PENDING_E2E 强、比 BITEXACT 弱。
                    # 必须进 order：下面 `order.index(decision)` 遇到表外值会 ValueError。
                    "ACCEPTED",
                    "ACCEPTED_BITEXACT"]
    rc = _gates.precheck(a, ctx)
    if rc is not None:
        return rc
    rc = _gates.resolve_base(a, ctx)
    if rc is not None:
        return rc
    # `_V2C`（变体→候选 id 反查表）的真源赋值仍发生在门面：旧实现是在这段门里
    # 写 `globals()["_V2C"]`，搬走后改由这里写回，loop._V2C 的可观察状态不变。
    globals()["_V2C"] = ctx["_v2c_run"]
    if not _DEGRADED:
        # P3.3 回归修复（集成分支单独 commit 合并而来）：_cid_of 在 loop_base.py，
        # 读 loop_base._V2C；只写门面 globals() 会让候选反查恒 None。
        _MODS["base"]._V2C = ctx["_v2c_run"]
    rc = _measure.measure(a, ctx)
    if rc is not None:
        return rc
    rc = _measure.deliver(a, ctx)
    if rc is not None:
        return rc
    rc = _eval.evaluate(a, ctx)
    if rc is not None:
        return rc
    rc = _final.finalize(a, ctx)
    if rc is not None:
        return rc
    rc = _final.record_state(a, ctx)
    if rc is not None:
        return rc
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


def _flush_purpose_warnings():
    """把读卡层登记的 purpose 补登提示投递到 stderr（真实运行路径唯一输出口）。

    读卡层（engine/card.py）在纯函数调用链里只登记、不打印（见
    engine/purpose_policy.py::warn_once）；CLI 进程结束前在这里统一打一次，
    保证 arm 里仍然看得见「豁免件缺 exempt_reason，已自动登记」的提示。
    `OPS_PURPOSE_WARN=0` 静音输出（不影响判据）。
    """
    mod = sys.modules.get("_ops_engine_card")
    if mod is None:                       # 本命令没读卡：没有待发提示
        return
    flush = getattr(mod, "flush_purpose_warnings", None)
    if flush is None:                     # 旧版 card：没有投递 API
        return
    try:
        flush(sys.stderr)
    except Exception:                     # noqa: BLE001
        pass                              # 诊断提示投递失败不许影响命令退出码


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
        try:
            return handler(a) or 0
        finally:
            _flush_purpose_warnings()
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
        _flush_purpose_warnings()
    return rc


if __name__ == "__main__":
    sys.exit(main())
