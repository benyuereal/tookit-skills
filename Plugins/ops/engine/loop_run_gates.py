#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""loop run 的阶段函数（门层）：precheck / run_resolve_base。P3.3b 从 cmd_run 逐段搬出，函数体未改（只加 ctx 进出）。"""

import os
import sys
from pathlib import Path
# ---- P3.3b：兄弟模块加载（复用 engine/_loader.py 的唯一实现）----
_ENGINE_DIR = Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    # `python3 -I` 下脚本目录不进 sys.path（同 deliverable.py / yaml_edit.py）
    sys.path.insert(0, str(_ENGINE_DIR))
from _loader import sibling as _loader_sibling  # noqa: E402


def _sibling(name):
    """加载 engine/ 下的兄弟模块；文件不存在返回 None（与 loop.py::_engine 同语义）。"""
    if not (_ENGINE_DIR / (name + ".py")).is_file():
        return None
    return _loader_sibling(name)


_OUTPUT = _sibling("loop_output")
_LEDGER = _sibling("loop_ledger")
_GATES = _sibling("loop_gates")
_BASE = _sibling("loop_base")
_IMPL = _sibling("loop_impl")
_PROMOTE = _sibling("loop_promote")
_VIEWS = _sibling("loop_views")
_ACTIONS = _sibling("loop_actions")
_POLICY = _sibling("purpose_policy")   # P4-B：purpose 豁免的唯一判据源
_engine = _sibling  # loop.py::_engine 的同实现（按路径加载）

# ---- 跨模块名字（纯搬运：定义仍在原模块，这里只做名字引用）----
BASE_PROVENANCE_OVERRIDE = _BASE.BASE_PROVENANCE_OVERRIDE
BASE_PROVENANCE_PROMOTED = _BASE.BASE_PROVENANCE_PROMOTED
BaseContractError = _BASE.BaseContractError
DECISION_VS_TASK_BASELINE = _BASE.DECISION_VS_TASK_BASELINE
WARN = _OUTPUT.WARN
_apply_base_to_defaults = _BASE._apply_base_to_defaults
_autosynth_known_variants = _BASE._autosynth_known_variants
_backfill_calibration_classes = _BASE._backfill_calibration_classes
_c = _OUTPUT._c
_ceiling_action_problems = _OUTPUT._ceiling_action_problems
_champion_remeasure_problem = _BASE._champion_remeasure_problem
_check_base_role = _BASE._check_base_role
_ctxmod = _VIEWS._ctxmod
_least_loaded_gpu = _GATES._least_loaded_gpu
_probe_drop_opt = _ACTIONS._probe_drop_opt
_read_promoted_base = _BASE._read_promoted_base
_resolve_run_base = _BASE._resolve_run_base
_self_compare_problem = _BASE._self_compare_problem
_selfdev_precheck = _PROMOTE._selfdev_precheck
_task_target_card_warning = _BASE._task_target_card_warning
bottleneck_problems = _GATES.bottleneck_problems
budget_problems = _GATES.budget_problems
check_baseline_integrity = _PROMOTE.check_baseline_integrity
db_dir = _OUTPUT.db_dir
done_when_problems = _GATES.done_when_problems
load_allowed_actions = _GATES.load_allowed_actions
load_candidates = _OUTPUT.load_candidates


def precheck(a, ctx):
    """门·一（状态/队列/预算/天花板）：bump 轮次、任务卡守卫、analysis 模板、基线完整性、候选载入与回归校验、已证伪拒绝、瓶颈/done_when/层/预算/天花板门。"""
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
    # ---- P4-B（2026-12-06）：purpose 豁免的**显式登记 + 交付硬拒** ----
    #
    # 背景（attempt-64）：agent 发现「消融件不受层/语言门约束」，随后把想做的
    # 实现挂到 purpose=ablation/calibration 上绕门，还让这些记录进 claim/promote
    # /冠军链。豁免只允许发生在**语言/层级**两轴；证据与主张面一个口子都没有。
    #
    # 这里做两件事（判据全部来自 engine/purpose_policy.py，不在这里重写）：
    #   ① 把 purpose/exempt_reason **强制打给 agent**（它必须知道这次记录不可主张）；
    #   ② 带交付类参数（--bench-std/--deliver/--report/--e2e/--promote-to-card）
    #      一律拒跑 —— 豁免件不进 bench_std 可 claim 列表、不写 best。
    _exempt_tags = []
    if _POLICY is not None:
        for _t in list(a.tags or ()):
            _cc = _POLICY.candidate_by_tag(cands, _t)
            if _cc is None:
                continue
            if _POLICY.is_exempt_purpose(_cc):
                _exempt_tags.append(str(_t))
                print(_POLICY.run_exempt_notice(str(_t), _cc), flush=True)
        if _exempt_tags:
            _deliv = [k for k in _POLICY.DELIVERY_ARGS
                      if getattr(a, k, None) not in (None, False, "", [])]
            _denied = _POLICY.delivery_denied(_exempt_tags, declared, _deliv)
            if _denied:
                _why = _POLICY.delivery_block_reason(_exempt_tags, declared)
                if not _why:
                    _why = ("purpose=calibration 的认证复测不允许这些交付参数："
                            "它们会写 best/主张（report/e2e/promote-to-card）；"
                            "认证数字只能走 bench_std 且会被对账成不可 claim")
                print(_c("拒绝跑：" + _why + "（本次带了 %s）"
                         % "、".join("--" + k.replace("_", "-") for k in _denied),
                         WARN))
                return 2
            if _deliv:
                _note = _POLICY.delivery_notice(_exempt_tags, declared)
                if _note:
                    print(_note, flush=True)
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
    ctx.update({
        'card': card,
        '_analysis_probs': _analysis_probs,
        '_doc': _doc,
        'cands': cands,
        'refuted': refuted,
        'declared': declared,
        'forced': forced,
        'bound': bound,
        'exempt_tags': _exempt_tags,
    })
    return None


def resolve_base(a, ctx):
    """门·二（base 角色/自测/冠军/自研预检）+ 测量计划：base 解析与注入、自比/冠军重测守卫、校准角色、bench 适配器、selfdev 预检、变体映射、bench 参数、GPU/env/命令构造。"""
    card = ctx['card']
    cands = ctx['cands']
    declared = ctx['declared']
    refuted = ctx['refuted']
    forced = ctx['forced']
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
    # ★ FIX7（2026-12-06）：冠军 e2e 转正（`run <champion> --e2e …`）不是「重测
    #   冠军声称新收益」，而是 next 给出的唯一转正路径（PENDING_E2E → ACCEPTED）。
    #   不豁免 ⇒ 引擎拒掉自己给的指令，冠军永久无法转正（attempt-66 实测）。
    _champ_prob = _champion_remeasure_problem(
        a.tags, declared, _champ_tag, force=bool(getattr(a, "force", False)),
        e2e=getattr(a, "e2e", None))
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
    # _V2C 真源赋值留在门面 cmd_run（保持 loop._V2C 可观察状态与旧实现一致）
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
    ctx.update({
        'd': d,
        '_base_res': _base_res,
        '_skip_pf': _skip_pf,
        'bench': bench,
        'skv': skv,
        'ab_json': ab_json,
        'cmd': cmd,
        'gpu': gpu,
        'env': env,
        'vmap': vmap,
        'tags': tags,
        '_v2c_run': _v2c_run,
    })
    return None
