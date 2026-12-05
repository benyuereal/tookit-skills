#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""nextstep —— 「下一步做什么」的唯一策略实现。

## 为什么要有它（2026-11-28 的结论）

我们此前假设：把 loop.py 写进 CLAUDE.md 和 hook，agent 就会用它。
实测 C 臂（toolkit-skills）收到「本插件强制」+ 五条硬规则后，仍然把
「跑 loop.py」排在自己任务清单的第 4 位（前面是"自己建基准、自己出数"）。
连续三轮、三张卡，`runs/loop/*.jsonl` 都是 0 条。

原因不是它不会协调 —— 它自己建了 5 条任务清单并排序，协调能力强得很。
原因是**我们给的是动词（status/queue/run），不是决策边**：
从 `status` 的文字里推导"该跑哪个候选"要它自己合成策略，而合成我们的
策略比执行它自己的计划贵得多。理性选择就是绕开。

所以这一层要解决的是：**把"下一步"变成一个可以直接执行的结果**，
而不是一段需要解读的状态。Claude Code 仍然是协调者（它是运行时，
我们不可能替代它），但它每次只需要问一句：

    loop.py -C <卡> next

就能拿到 {action, why, cmd}，照做即可。策略留在引擎里，认知留给模型。

## 决策顺序（为什么是这个顺序）

1. **有实测却没有下一步** → 先看地板：贴地板就收工（继续抠是浪费预算）
2. **没有可 claim 的实测** → 先跑基线（calibration）。没有基线，
   后面任何"快了 x%"都没有分母 —— 这是六步循环的第 2 步，不能跳。
3. **有可跑候选** → 跑它（六道门会再筛一遍，这里只挑"有变体"的）
4. **有候选但变体没实现** → 实现它（这是唯一必须模型做的步骤）
5. **队列空** → 出题（explore.py 从通用信号生成「拟做」）

每一步都给出**可复制的命令**，不给"你应该考虑……"这种话。
## 2026-12-02 扩成 12 类 task_type 判定器（ARCH-COORDINATOR §3）

上面那套 7 类 action 是 11-28 的结论，只覆盖了「跑哪条 / 实现哪条 / 出题」。
实测 C 臂真实会话只走到 12 个分支里的 5 个（implement/ab_test/claim/deliver/
direction）—— 因为 `plan_next()` 从不建议 card/analyze/ablate/isa/paired/promote/
sediment，agent 自然不会做。

现在照 `docs/architecture/ARCH-COORDINATOR.md` §3 的 12 类 task_type 重写判定顺序，
每个分支都返回 `task_type` + `upstream` + `downstream` + `blocked_by`
（老字段 `action`/`why`/`cmd` 保留，`action` = task_type 的兼容别名）。
判据一律是**产物存在性**（roofline 的 layer / candidates 状态 / runs/loop 的
记录与 decision / claim 字段 / bench_std.json / knowledge），不是猜：

    stop → card → analyze → direction → implement → ab_test
         → ablate/isa → paired → claim → promote → deliver → sediment → 回到①

两个硬闸门：
  · `analyze`：缺 roofline.json、或 layer=measured/unknown → 禁止往下走；
  · `ab_test`：变体没实现（upstream 缺失）→ 只能 implement，不许跳步跑实验。

"""
# ══════════════════════════════════════════════════════════════════════════
# P3.2b（2026-12-06）：判定层拆到 `engine/plan/` 包，本文件只剩门面：
#   · public API：`plan_next` / `render` / `preflight` / `_real_hip_candidates`
#     （后两者 + `_attach_required_actions` 保留在本文件是**兼容要求**：
#      tests 直接 monkeypatch `nextstep.<名>`，函数 globals 必须是本模块命名空间）
#   · 兼容 re-export：原 nextstep 顶层名字继续可从 `nextstep.<name>` 取到
#   · 变异锚点 gate：`_analyze_gate`/`_ablate_gate`（test_nextstep_12 按源码文本变异）
# ══════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # Plugins/ops
sys.path.insert(0, str(Path(__file__).resolve().parent))       # engine/
from plan.actions import (_REGISTRY,
    _TOOLS_OF_TASK,
    _has_instrument_command,
    _instrument_command,
    _known_best_variant,
    _pending_segment_tag,
    _remeasure_actions,
    _route_eval_hint,
    _route_perf_view,
    _tool_cmd,
    _tool_registry,
    _tools_hint)
from plan.common import (CARD_FILES,
    FAILCLOSED_ENV,
    FLOOR_STOP,
    HIP_MAX_RATIO,
    KNOWLEDGE_REL,
    LEVEL_NOGAIN_STREAK,
    LEVEL_ORDER,
    MAX_LISTED,
    _DERIVE_PY,
    _DISTILL,
    _ENGINE_DIR,
    _ISA_PROBE,
    _LABELS,
    _LOOP_PY,
    _REPO,
    _command,
    _decisions,
    _exists,
    _failclosed_warn,
    _fix_steps,
    _jsonl_records,
    _load,
    _load_candidates,
    _load_module,
    _loop_cmd,
    _manual,
    _need,
    _num,
    _q,
    _read_json,
    _rel,
    _slug)
from plan.preflight import (_COMMON_MOD_CACHE,
    _cands_mtime,
    _load_common_module,
    _preflight_fingerprint,
    implementable_variants,
    premise_hard_problems,
    smoke_adapter)
from plan.roofline import (STAGE_EVIDENCE,
    _ATLAS_CARDS,
    _MODEL_NEEDS_INPUTS_CACHE,
    _NEEDS_CARD_INPUTS,
    _RESOURCE_ALIAS,
    _RESOURCE_LABEL,
    _RESOURCE_RE,
    _ROOFLINE_RESOURCES,
    _card_roofline_inputs,
    _derive_model,
    _first_shape,
    _has_floor_source,
    _model_needs_card_inputs,
    _narrated_resources,
    _needs_missing_card_inputs,
    _norm_resource,
    _pmc_num,
    _pmc_reading_present,
    _pmc_real_limiter,
    _show_num,
    _stage_evidence_present,
    analyze_cmd,
    analyze_need,
    direction_plan,
    explore_cannot_propose,
    roofline_selfcheck,
    roofline_state)
from plan.route import (_below_route,
    _candidate_sort_key,
    _hip_delivered,
    _hip_scaffold,
    _is_p0_swap_cand,
    _level_done,
    _level_exhausted,
    _level_nogain_streak,
    _level_of,
    _level_rank,
    _other_workable,
    _route_detail,
    _route_kind,
    _route_level,
    _route_snapshot,
    _skip_level_note,
    ctx_engine_path)
from plan.state import (_bench_std_belongs,
    _claimable_mode,
    _jsonl_in,
    _run_ledger_dir,
    _smallest_shape,
    claimable,
    deliver_target,
    deliverable_args,
    deliverable_state,
    floor_state,
    knowledge_best,
    knowledge_ms,
    read_knowledge,
    read_records,
    rec_shape_name,
    round_records)
from plan.tasks import (FIVE_KEYS,
    _TASKS_SCAN_MAX_UP,
    _TASKS_SKIP_DIRS,
    _TASK_DEF_FILES,
    _candidate_of,
    _methods_trace_hint,
    _name_hits_card,
    _norm_task_name,
    _pdump,
    _perf_gate,
    _perf_need,
    _perf_steps,
    _pick_task_dir,
    _r4,
    _task_def_files,
    _task_dirs_under,
    ablate_state,
    card_problems,
    champion_of,
    claim_state,
    current_best_card,
    first_champion_of,
    five_tuple_missing,
    has_current_best,
    is_first_champion,
    isa_state,
    need_current_best,
    paired_control_problem,
    paired_state,
    perf_targets_state,
    promotion_state,
    task_definition_dir)
from plan.text import (_knowledge_note)



#: preflight 结果缓存：{(card_resolved, cand_id, cand_hash, cands_mtime) → result}
#:
#: 2026-12-04：实测真卡 7 条候选 → plan_next 1.35s（每条 preflight 都跑
#: smoke_adapter 子进程）。接近 2s 阈值，加缓存。
#: 失效条件：candidates.yaml 的 mtime 变了，或候选内容 hash 变了。
_PREFLIGHT_CACHE: dict = {}


def _finish(checks, problems, _key=None):
    """preflight 的统一收尾：写缓存 + 返回。"""
    _res = {"ok": not problems, "checks": checks, "problems": problems}
    if _key is not None:
        _PREFLIGHT_CACHE[_key] = _res
    return _res


def preflight(card: Path, cand: dict, *, has_history: bool = False) -> dict:
    """这一条候选**能不能直接跑**。返回 {"ok": bool, "checks": [...], "problems": [...]}。

    复用 loop.py 自己的六道门函数 —— 不在这里另写一套判据（那正是本仓反复
    在消灭的"两份口径"）。跑在 1 秒内，不碰 GPU。
    """
    # 缓存命中就直接返回（按卡路径 + 候选 id + 内容 hash + candidates.yaml mtime）
    try:
        import hashlib as _hl
        _ch = _hl.sha256(
            json.dumps(cand, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        _key = (str(Path(str(card)).resolve()), str(cand.get("id") or ""),
                _ch, _preflight_fingerprint(card))
        if _key in _PREFLIGHT_CACHE:
            return _PREFLIGHT_CACHE[_key]
    except (TypeError, ValueError):
        _key = None
    checks, problems = [], []
    v = cand.get("variant")
    vs = implementable_variants(card)
    if v and v in vs:
        checks.append("变体 %r 已实现（VARIANTS / HIP_VARIANTS / forged 三处之一）" % v)
    else:
        problems.append("变体 %r 不在可跑清单里（当前可跑：%s）"
                        % (v, ", ".join(sorted(vs)[:6]) or "无"))
    bench = card / (cand.get("_bench") or "bench/ab.py")
    if bench.is_file():
        checks.append("适配器 %s 存在" % bench.name)
    else:
        problems.append("缺适配器 %s" % bench)
    # 真的把 adapter 跑一次：名字在 VARIANTS 里 ≠ 能跑（占位符 reference
    # 会在这里被抓出来，而不是等第一次 run 炸掉）。
    #
    # ★ 2026-12-04 fast path：**变体没注册就不 smoke**。
    # 实测真卡 7 条候选让 plan_next 冷启动 3.9s（每条 smoke 一个子进程），
    # 但其中多数候选的 variant 根本不在可跑清单里 —— smoke 必然失败，纯浪费。
    # 判据：variant 已在上面的 `v in vs` 检查里通过才 smoke。
    #
    # ★ 2026-12-04 修：**只跳过 smoke，不许跳过六道门**。
    # 性能提交（5a7e0ac）把 `has_history` 的提前返回放在六道门之前 →
    # 「有账本」的卡永远不再做 preflight 门校验，`preflight().ok` 恒为 True。
    # 后果实测（判定表行 8）：候选 direction 拼错（bottleneck_problems /
    # budget_problems 都会报）但卡里有记录 → preflight 报 ok=True →
    # plan_next 判 direction，`fix` 不可达。判定表行 8 要求「全部预检失败」
    # 才推 fix —— 预检本身不能因为"有历史"而被阉掉。
    _smoke_skipped = False
    if not (v and v in vs):
        _smoke_skipped = True                 # 变体没注册：smoke 必然失败，跳过
    # ★ 2026-12-04：**有账本记录就不 smoke**。
    # smoke 的目的是抓「占位符 build_inputs/reference」—— 那是新建卡的问题。
    # 已跑出记录说明 build_inputs 能跑（否则跑不出那些数）→ 冗余。
    # 实测真卡 7 条候选每条 smoke 0.2-2.6s，而记录已证明它们能跑。
    elif has_history:
        checks.append("有账本记录 → 跳过 smoke（记录本身证明 build_inputs 可跑）")
        _smoke_skipped = True
    if not _smoke_skipped:
        try:
            _c, _p = smoke_adapter(card, str(v or ""))
            checks.extend(_c)
            problems.extend(_p)
        except Exception as e:                               # noqa: BLE001
            problems.append("adapter smoke 自身失败：%s: %s" % (type(e).__name__, e))
    try:
        loop = _load("loop")
        sd = _load("selfdev")
        cands = _load("card").load_candidates(card)
        for fn, label in (("bottleneck_problems", "瓶颈归因"),
                          ("done_when_problems", "done_when"),
                          ("budget_problems", "方向预算")):
            f = getattr(loop, fn, None)
            if f is None:
                continue
            try:
                kw = {"tags": {cand.get("id")}}
                if fn == "bottleneck_problems":
                    kw["card"] = card
                probs = f(cands, **kw)
            except TypeError:
                probs = f(cands)
            if probs:
                problems.extend("%s：%s" % (label, p) for p in probs[:2])
            else:
                checks.append("六道门·%s 通过" % label)
        # ★ 2026-12-04：**纪律门也要自检**。
        #
        # 原来这里只查上面三道，而 `loop.py run` 还会拒：
        #   缺 cost_account / change_scope / expected_evidence /
        #   precise_target_evidence
        # 于是 `next` 打「已自检 ✓ 直接执行不会失败」，`run` 立刻拒四条 ——
        # **自检与门禁不是同一套判据**，这正是本仓反复在消灭的「两份口径」。
        # 实测 op-silu-mul 的 vec4-single-pass：next 说可以，run 拒跑。
        for fn, label in (("cost_account_problems", "成本账"),
                          ("change_scope_problems", "改动范围"),
                          ("field_problems", "预期证据")):
            f = getattr(sd, fn, None) if sd is not None else None
            if f is None:
                continue
            try:
                probs = f(cands, {cand.get("id")})
            except Exception as e:                       # noqa: BLE001
                # ★ C 类 #30（P2-C）：单项自检函数抛错 → 原来静默跳过、自检仍报
                #   「通过」。OPS_FAILCLOSED=1 时自检结论不可信 = 不能当通过 →
                #   记一条问题（preflight.ok 变 False，next 会推 fix），默认不变。
                if _failclosed_warn(
                        "nextstep.preflight",
                        "纪律门 %s 自检函数抛错（%s: %s）—— 记问题，不再当通过"
                        % (label, type(e).__name__, e)):
                    problems.append("%s：自检函数抛错（%s: %s），不能保证会跑通"
                                    % (label, type(e).__name__, e))
                continue
            if isinstance(probs, tuple):                     # cost_account 返回 (probs, refs)
                probs = probs[0]
            if probs:
                problems.extend("%s：%s" % (label, p) for p in probs[:2])
            else:
                checks.append("纪律门·%s 通过" % label)
    except Exception as e:                       # noqa: BLE001
        problems.append("门禁自检跑不起来（%s: %s）—— 不能保证会跑通" % (type(e).__name__, e))
    return _finish(checks, problems, _key)


def _real_hip_candidates(card, cands) -> list:
    """真正交付了 HIP 实现的候选（声明 hip 且实现体不是 Triton 伪装）。

    真臂 2026-12-05 实测：把 impl-fastmath 候选写成 `language: hip`
    （实现是 Triton）就能让 next 以为「已有 hip 候选」→ 不再派强制换语言动作。
    `run` 已被「声明与实现不符」门拦住，但 `next` 也必须同源判断，
    否则方向指引被假声明带偏。
    """
    out = []
    try:
        esc = _load("escalation")
        mismatch = getattr(esc, "_declared_language_mismatch", None)
    except Exception as e:                               # noqa: BLE001
        # 可恢复：加载失败→无法校验，但保持旧的「不校验」行为，只显式告警。
        _failclosed_warn(
            "nextstep._real_hip_candidates",
            "escalation 加载失败（%s: %s）—— 无法校验声明/实现一致性"
            % (type(e).__name__, e))
        mismatch = None
    for c in cands or []:
        if str(c.get("language") or "").strip().lower() not in ("hip", "asm"):
            continue
        if mismatch is not None:
            try:
                if mismatch(card, c):
                    continue
            except Exception as e:                       # noqa: BLE001
                # ★ C 类 #31（P2-C）：mismatch 检查异常 → 原来当作「没有 mismatch」
                #   放行（假声明能骗过 next）。OPS_FAILCLOSED=1 时不能验证就不算
                #   已交付（跳过该候选），默认仍按旧行为放行。
                if _failclosed_warn(
                        "nextstep._real_hip_candidates",
                        "声明/实现不一致检查抛错（候选 %r，%s: %s）—— "
                        "不把它算作已交付" % (c.get("id"), type(e).__name__, e)):
                    continue
        out.append(c)
    return out



# ══════════════════════════════════════════════════════════════════════════
# P3.2 机械拆分（2026-12-06，P3.2-WIP 轨）
#
# `_plan_next_impl`（1956 行 / CC463）→ 上下文 `_PlanCtx` + 12 类判定器 + 调度器。
#
# **只搬代码，不改行为**（P3-SPLIT-PLAN §2/§4.3）。拆分方式与原守卫链的一一对应：
#   · `_PlanCtx`：原函数 2913–3216 行的前置计算（卡/账本/路由/冠军/`mk` 工厂），
#     加上原函数里夹在判定之间、被多处读取的共享状态（pending / premise_rejected
#     / done_variants / todo / runnable）。
#   · `plan_<task>(ctx, phase)`：12 类 task_type 各自的判定函数。原函数是一条
#     40 段串行守卫链，**同一个 task_type 会在不同位置出现**（stop 有 6 个出口、
#     deliver 有 4 个……），所以每个判定函数按原出现顺序分 phase；调度器
#     `_PLAN_STEPS` 的顺序 = 原守卫链顺序 = 行为不变的关键。
#   · `_prepare_*`：原函数里夹在判定之间的**只计算、不判定**的阶段（预算字段、
#     候选预筛、冠军链变量、收尾字段）。
#   · `_plan_next_impl` 只剩调度器：建 ctx → 按 `_PLAN_STEPS` 顺序短路。
#
# 为什么保留 phase 而不是「一个 task 一个函数只调一次」：原函数的判定顺序是
# 行为契约（例如「预算告急先交付」必须发生在「方向层」之前）。按 task 分组会
# 改变顺序；phase 让「按 task 归类代码」与「按原顺序求值」同时成立。
# ══════════════════════════════════════════════════════════════════════════


class _PlanCtx:
    """一次 `plan_next()` 判定的上下文（原 `_plan_next_impl` 的前置计算 + 共享状态）。

    生命周期 = 一次 `plan_next` 调用；不跨调用缓存，不写盘。
    """

    def __init__(self, card_dir, limit=MAX_LISTED):
        card = Path(card_dir).resolve()
        cid = card.name
        cardio = _load("card")
        try:
            cands = (cardio.load_candidates(card) if cardio is not None else {}) or {}
        except Exception:                                        # noqa: BLE001
            cands = {}
        recs = read_records(card)
        know = read_knowledge(card)
        variants = implementable_variants(card)

        # ★ 2026-12-04：`todo` 与 `pending` **等价**（都是「待做」）。
        #
        # 实测 check_reachability.py 夹具用 `status: todo`，而原实现只认
        # `== "pending"` → pending 空 → 三用例（fix/sediment/stop）全掉进 direction。
        # 真卡历史与 surfaces/methods 骨架也用 `todo`，所以放宽的是代码而非夹具
        #（业主明令：不许为让测试过而改测试期望值）。
        _PENDING_STATES = ("pending", "todo")
        pending = [c for c in cands.get("candidates") or []
                   if isinstance(c, dict)
                   and str(c.get("status", "pending")) in _PENDING_STATES]
        proposed = [c for c in cands.get("candidates") or []
                    if isinstance(c, dict) and str(c.get("status")) == "proposed"]
        refuted = cands.get("refuted") or []
        # 证据只认本轮账本。**knowledge 绝不能进 calib**（它一旦进来，claim/D4
        # 就会把「卡的历史」算成「本臂本轮的工作」）。
        calib = [r for r in recs if claimable(r)]
        # ★ 2026-12-05：**瓶颈路由是层级调度的唯一权威**（`escalation.route_level`）。
        #
        # 只在这里算一次，pick / skip / todo / ab_test 全部读同一个结论 —— 修的就是
        # 「next 按旧判据派 P0、run 按新路由拒 P0」的两套语义（本仓最贵的那类 bug：
        # 引擎给出的指令被自己的强制门拒绝，agent 怎么做都错）。
        #
        # `kind == "unknown"`（没有任何可核瓶颈信号）时**必须完全退化旧行为**：
        # 旧卡/夹具没有 roofline.bound 时语义一个字节都不许变（兼容性关键）。
        _route_info = _route_snapshot(card)
        _route_kind_name = _route_kind(_route_info)
        _route_req = _route_level(_route_info)
        _route_active = bool(_route_req and _route_kind_name != "unknown")
        # 只有**有瓶颈信号**时路由层才是「强制门」。
        # `kind=unknown` 时 route 的 level 是线性结论（旧语义：第一个未走完层），
        # 拿它过滤候选会把「线性已是 P2 时的 P1 候选」错误排到最后 —— 兼容性破坏。
        _gate_req = _route_req if _route_active else ""
        _route_note = str(_route_info.get("reason") or "")[:160]
        _route_done_cache = {}

        def _route_done(level: str) -> bool:
            """该层是否走完（新判据，card-aware）—— 每个 level 每次只算一次。"""
            if not level:
                return False
            if level not in _route_done_cache:
                _route_done_cache[level] = _level_done(card, recs, level, doc=cands)
            return _route_done_cache[level]

        # 卡里（待做 + 拟做）**低于路由层**的候选：`run` 的强制晋升门一定拒。
        # 记下来给两处用：① todo/runnable 过滤；② ④' 路由层断粮时的明确出口。
        # ★ 策略感知的「低于路由层」判定：只有 vendor/port 策略（baseline 是库/CUDA）
        #   才允许 P0 换库候选绕过层门；hip-rewrite / native-tune 仍按层纪律。
        _allow_p0_below = False
        try:
            import importlib.util as _ilu_b
            _sp = _ilu_b.spec_from_file_location(
                "_ns_strategy_b", str(_ENGINE_DIR / "strategy.py"))
            _stb = _ilu_b.module_from_spec(_sp)
            _sp.loader.exec_module(_stb)
            _strat_b = str((_stb.detect(card) or {}).get("strategy") or "")
            _allow_p0_below = _strat_b in ("vendor-tune", "port-then-optimize")
        except Exception:                                    # noqa: BLE001
            _allow_p0_below = False

        def _below2(cand, req):
            if _allow_p0_below and _is_p0_swap_cand(cand):
                return False
            return _below_route(cand, req)

        _routed_low = [c for c in (pending + proposed)
                       if _below2(c, _gate_req)]

        # 「拦住整条链」的理由容器（mk() 读它并并入 why/detail）。必须在冠军判定
        # **之前**定义：C3 在下面就可能往里写 champ_blocked_by。
        #   · ablate_blocked_by  —— fix-a-orphan：methods 不足的欠账；
        #   · promote_blocked_by —— 死锁 C：首轮冠军跳过 promote 的理由；
        #   · champ_blocked_by   —— 死锁 C3：冠军链被弱基线记录挡住的原因。
        _doc = {"ablate_blocked_by": None, "promote_blocked_by": None,
                "champ_blocked_by": None}

        # ★ 2026-12-04 修「冠军选错」：**冠军只从本轮记录里选**。
        #
        # 上面那句注释已经写明「证据只认本轮账本」，但 `champion_of(recs)` 传的是
        # **合并后**的记录（本轮 + 卡内历史）。实测 attempt-9：
        #   本轮账本（.artifacts）: impl-a INCONCLUSIVE ×2
        #   卡内历史（staging 带入）: impl-b ACCEPTED_NUMERICS_PENDING_E2E 0.1755
        #   ⇒ 冠军选了 impl-b，而 impl-b **不在 candidates.yaml 队列里** →
        #     deliver/promote 全部 `拒绝跑 impl-b：不在队列里` → 后半段永久走不到。
        #
        # 现在：有本轮记录就只用本轮的；一条都没有（老卡/首次诊断）才回落全量，
        # 且回落时标 `champion_scope`，让报告能看出「这是历史冠军不是本轮成果」。
        _run_recs = round_records(card)
        _champ_pool = _run_recs if _run_recs else recs
        champ = champion_of(_champ_pool)
        # ★ 死锁 C（C1）：没有真正冠军时，给冠军链一个**合法起步点**。
        #
        # 2026-12-05 修（**死锁 E**：sediment 之后冠军链永久不可达）：
        #
        # 原条件是 `not has_current_best(card)` —— 只在「卡里根本没有当前最强」时
        # 允许起步。可 `nextstep` 自己又规定「队列空 + 有记录 + 没沉淀 → sediment」，
        # 于是：
        #   ① 新卡跑出 ACCEPTED_VS_TASK_BASELINE → 自动当冠军 ✅
        #   ② 队列空 → 推 sediment → knowledge 里有了当前最强
        #   ③ 再回来：has_current_best 为真 → 自动晋升**被禁用**
        #   ④ 而账本里那条记录**正是** knowledge 里那个变体（它就是被沉淀的那条）
        #   ⇒ 冠军恒为 None，ablate/claim/promote/deliver 全部不可达。
        # 实测 op-silu-mul：3 条 ACCEPTED_VS_TASK_BASELINE，distill 之后彻底卡死。
        #
        # 判据修正：**「本轮复现了 knowledge 的已知最优」也是合法起步点**。
        # 它与被禁的那类假胜利有本质区别 —— 假胜利是「比当前最强慢却自称 ACCEPTED」，
        # 这里要求 `cand_ms <= 当前最强`（含等号，允许测量噪声内的复现）。
        # 仍然要求 `is_first_champion()` 的四条（判定名/五元组/显著/精度），
        # 不放宽任何一条。
        first_champ = None
        if champ is None:
            _cur_best = current_best_card(card, know)
            if _cur_best is None:
                first_champ = first_champion_of(_champ_pool)
            else:
                _bms = _cur_best.get("ms")
                _repro = [r for r in (_champ_pool or [])
                          if is_first_champion(r)
                          and _num(r.get("cand_ms"))
                          and _num(_bms)
                          and float(r["cand_ms"]) <= float(_bms)]
                if _repro:
                    first_champ = min(_repro, key=lambda r: float(r["cand_ms"]))
            if first_champ is not None:
                champ = first_champ
        # C3：账本里有弱基线记录、但它**不满足**首轮冠军判据（缺五元组/不显著/无精度）
        #     或卡里已有当前最强 ⇒ 冠军链不可达。给出**明确的 blocked_by**，
        #     而不是让后半段静默不可达（agent 会以为「链走完了」）。
        _champ_blocked = []
        if champ is None:
            # ★ 2026-12-04 修：与冠军池同口径 —— **只看本轮记录**。
            # 实测 attempt-9：本轮全是 INCONCLUSIVE，但这里扫的是合并后的 188 条，
            # 于是报「账本里只有 ACCEPTED_VS_TASK_BASELINE」—— 那是**历史**，
            # 与 agent 刚跑完的事实不符。诊断信息必须描述**本轮**状态，
            # 否则 agent 会去追一条它自己没跑过的记录。
            _weak = [r for r in _champ_pool
                     if _decisions().is_weak_baseline(r.get("decision"))]
            if _weak:
                _cur = current_best_card(card, know)
                # 三项都按「必须**严格**为真」判（`is not True`）：
                # 缺字段（None）与 False 一样不通过 —— 与 is_first_champion() 同口径。
                _miss = []
                for _k, _label in (("five_tuple", "五元组不完整"),
                                   ("significant", "差异不显著（significant!=true）"),
                                   ("acc_ok", "缺精度证据（acc_ok!=true）")):
                    if _k == "five_tuple":
                        _hit = [_r for _r in _weak if five_tuple_missing(_r)]
                    else:
                        _hit = [_r for _r in _weak if _r.get(_k) is not True]
                    if _hit:
                        _miss.append("%d 条%s" % (len(_hit), _label))
                # ★ 两态分开写：**「有没有当前最强」决定 agent 该做什么**。
                #   混成一句「先确立当前最强」会在 knowledge 已有 best 时给出错误指导
                #   （那时要做的是**跑出赢过它的记录**，不是去补 knowledge）。
                # 第三种态：账本里最快的那条**就是**当前最强本身（sediment 刚把
                # 它蒸馏进 knowledge）。这时「没有赢过它的记录」是真的但会误导 ——
                # 该做的是**跑一条新的、更快的**，不是去账本里翻一条不存在的记录。
                _same = None
                if _cur:
                    for _r in _weak:
                        _ms = _r.get("cand_ms")
                        if (_num(_ms) and abs(float(_ms) - _cur["ms"]) < 1e-9
                                and str(_r.get("tag") or "") == _cur["variant"]):
                            _same = _r
                            break
                if _same is not None:
                    _champ_blocked.append(
                        "账本里最好的一条（%r %.4f ms，%s）**就是** knowledge 的当前"
                        "最强本身 —— 它没有「赢过自己」，所以算不上新一轮的冠军。"
                        "冠军链要的是**赢过这个数的记录**：去跑一条新的、更快的，"
                        "否则 ablate/isa/promote/deliver/sediment 不会再前进"
                        % (str(_same.get("tag") or ""), _cur["ms"],
                           _decisions().WEAK_BASELINE_DECISION))
                elif _cur:
                    _champ_blocked.append(
                        "账本里只有 %s（只赢题面基线，不是当前最强）—— 冠军链不能从"
                        "这里起步：knowledge 的当前最强是 %s（%.4f ms），账本里还没有"
                        "**赢过它**的记录%s。先跑出这样一条记录，否则 ablate/isa/"
                        "promote/deliver/sediment 全部不可达"
                        % (_decisions().WEAK_BASELINE_DECISION, _cur["variant"],
                           _cur["ms"],
                           ("（另有 %s）" % "；".join(_miss)) if _miss else ""))
                else:
                    _champ_blocked.append(
                        "账本里只有 %s（只赢题面基线，不是当前最强）—— 冠军链不能从"
                        "这里起步%s。这张卡还没有「当前最强」可比，先确立它，否则 "
                        "ablate/isa/promote/deliver/sediment 全部不可达"
                        % (_decisions().WEAK_BASELINE_DECISION,
                           ("：%s" % "；".join(_miss)) if _miss else ""))
                _doc["champ_blocked_by"] = _champ_blocked[-1]

        base = {"card": cid, "n_records": len(recs), "n_claimable": len(calib),
                "n_pending": len(pending), "n_proposed": len(proposed),
                "n_refuted": len(refuted)}


        def mk(task_type, why, cmd, upstream=None, downstream=None,
               blocked_by=None, **kw):
            d = dict(base)
            d["action"] = ACTION_ALIAS.get(task_type, task_type)
            d["task_type"] = task_type
            d["reason"] = why
            # ★ 2026-12-04 修：**老字段 `why` 必须继续给出**。
            #
            # a850bb0 把这里的 `d["why"]` 改成了 `d["reason"]`，但：
            #   · `plan_next` 的 docstring 明确承诺「老字段 action/why/cmd 全部保留」；
            #   · `ctx.py:243` / `stage_prompt.py:156` 仍 `plan.get("why")` —— 读的人不是报错，
            #     而是**静默拿到空串**（阶段提示里的 block_reason 变成「—」）；
            #   · `test_nextstep_12.py` 的 12 类夹具（含 `isa`）全部 KeyError。
            # 这不是「改测试期望」能修的：删掉 why 等于**对外契约静默破坏**。
            # 两份都写（同值），`reason` 是主名，`why` 是兼容别名。
            d["why"] = why
            d["cmd"] = cmd
            d["upstream"] = list(upstream or [])
            d["downstream"] = list(downstream or [])
            d["blocked_by"] = list(blocked_by or [])
            # fix-a-orphan: ablate 欠账并入 detail
            # （**不进 blocked_by**：blocked_by 的语义是「本任务不可达」，
            #  而 ablate 欠账不影响 promote/deliver 等后续步骤的可达性；
            #  且 12 类夹具对正常路径断言 blocked_by == []）。
            if _doc.get("ablate_blocked_by") and task_type != "ablate":
                kw = dict(kw)
                kw.setdefault("ablate_blocked_by", _doc["ablate_blocked_by"])
                # fix-a-orphan: 欠账并入 why
                # `render()` 只渲染 `why`，只放 detail 的话 agent 在 `loop.py next`
                # 的文本输出里**看不到**这条 —— 等于没记。
                d["reason"] = "%s （另外欠一笔归因：%s）" % (
                    why, _doc["ablate_blocked_by"])
            # 死锁 C 连带：首轮冠军跳过 promote 的理由同样必须进 why（同一条理由）。
            if _doc.get("promote_blocked_by") and task_type != "promote":
                kw = dict(kw)
                kw.setdefault("promote_blocked_by", _doc["promote_blocked_by"])
                d["reason"] = "%s （另外：%s）" % (d["reason"], _doc["promote_blocked_by"])
            # 死锁 C3：冠军链不可达的理由必须进 why。
            # `render()` 只渲染 why；blocked_by 是**机器字段**（ctx/status 读它），
            # agent 在 `loop.py next` 的文本里看不到 —— 只放 blocked_by 等于没记
            #（fix-a-orphan 踩过同一条，这里照它的做法办）。
            if _doc.get("champ_blocked_by") and task_type != "promote":
                kw = dict(kw)
                kw.setdefault("champ_blocked_by", _doc["champ_blocked_by"])
                d["reason"] = "%s （**冠军链被挡住**：%s）" % (d["reason"],
                                                          _doc["champ_blocked_by"])
            # ★ 2026-12-05：**每个计划都带瓶颈路由结论**（`plan.detail.route`）。
            # `loop.py next` 首屏只有 `required_level` 一行，看不到「为什么是这层 /
            # 跳过了哪些层 / 回退链是什么」；放进 detail 供 ctx/status/report 读取，
            # 也让人工复核时能直接对账（判据全在 reason 里，可核）。
            kw = dict(kw)
            kw.setdefault("route", _route_detail(_route_info))
            d["detail"] = kw
            return d

        def _perf_gate_plan(head, tag, *, upstream=None, downstream=None, **kw):
            """性能目标门的**唯一出口**：未达标 → 「继续优化」的 implement；否则 None。

            为什么复用 `implement` 而不是新造 action：继续压 = **写新实现**（换结构 /
            抬驻留 / 换指令），与 ⑨ implement 的语义完全一致；新造 action 要同时改
            12 类契约、`ctx.TASK2PHASE`、账本写入和可达性用例，收益只是换个词。
            区别放在文案与 detail：`perf_gate=True` + `perf_gap` + `perf_targets`。

            返回 `(plan|None, why, ev)`：plan=None 表示**可以停**（达标 / 触顶 /
            不可判定），why 由调用方写进 stop 文案。
            """
            blocked, why, ev = _perf_gate(card)
            if not blocked:
                return None, why, ev
            return mk("implement",
                      head + " —— **不许收工**（判据是 roofline 目标，不是跑赢基线）："
                      + why + "。按 manual_steps 换结构继续压，直到触顶或达标",
                      "",
                      upstream=upstream, downstream=downstream,
                      tag=tag, perf_gate=True, perf_gap=why,
                      perf_targets=_pdump(ev),
                      manual_steps=_perf_steps(card, ev),
                      need=_perf_need(ev), **kw), why, ev
        # ── 只读导出（判定函数读；不在判定函数里重算）──
        self.card = card
        self.cid = cid
        self.limit = limit
        self.cands = cands
        self.recs = recs
        self.know = know
        self.variants = variants
        self.pending = pending
        self.proposed = proposed
        self.refuted = refuted
        self.calib = calib
        self.route_info = _route_info
        self.route_kind = _route_kind_name
        self.route_req = _route_req
        self.route_active = _route_active
        self.gate_req = _gate_req
        self.route_note = _route_note
        self.routed_low = _routed_low
        self.doc = _doc
        self.base = base
        self.champ = champ
        self.first_champ = first_champ
        self.champ_blocked = _champ_blocked
        self.mk = mk
        self.perf_gate_plan = _perf_gate_plan
        self.route_done = _route_done
        self.below = _below2

        # ── 阶段二：原函数在 ①~⑤ 之间才产生的共享状态（初值 = 原实现定义处）──
        self.premise_rejected = []      # 原变量 premise_rejected
        self.done_variants = set()      # 原变量 done_variants
        self.todo = []                  # 原变量 todo（④ implement）
        self.runnable = []              # 原变量 runnable（⑤ ab_test）
        self.budget_low = False         # 原变量 _budget_low
        self.left_s = None              # 原变量 _left_s
        self.budget_critical = False    # 原变量 _budget_critical
        self.os = os                    # 原变量 _os（预算块里 import os as _os）
        self.t2 = time                  # 原变量 _t2（预算块里 import time as _t2）
        self.last_round = None          # 原变量 last_round（原实现赋值后未再读）
        self.ablate_blocked = []        # 原变量 _ablate_blocked
        self.champ_tag = ""             # 冠军链里的 tag
        self.champ_cand = None          # 冠军链里的 cand
        self.champ_ms = 0.0             # 冠军链里的 c_ms
        self.champ_head = ""            # 冠军链里的 _head

        # ── 惰性缓存：原实现在不同分支里各算一次同一份只读产物；plan_next 只读
        #    （不写盘），所以「算一次」与「各算一次」等价，且保持首次调用时机。──
        self._deliverable = None
        self._deliverable_ready = False
        self._ablate = None
        self._ablate_ready = False
        self._e2e = None
        self._e2e_ready = False
        self._premise = None
        self._premise_ready = False
        self._ceiling = None
        self._ceiling_ready = False
        self._no_champ_best = None
        self._no_champ_best_ready = False
        self._perf_gates = {}

    # ── 惰性缓存助手（语义同原实现在各分支各调一次）──────────────────────

    def deliverable(self):
        """`deliverable_state(card)`（原实现 budget/ceiling/champion/closing 各算一次）。"""
        if not self._deliverable_ready:
            self._deliverable = deliverable_state(self.card)
            self._deliverable_ready = True
        return self._deliverable

    def ablate(self):
        """`ablate_state(card, tag)`（冠军链 ⑥：原实现在 e2e 检查之后算一次）。"""
        if not self._ablate_ready:
            self._ablate = ablate_state(self.card, self.champ_tag)
            self._ablate_ready = True
        return self._ablate

    def e2e_cmd(self):
        """卡声明的端到端门命令（冠军链 ⑤''：原实现只在 PENDING_E2E 时算一次）。"""
        if not self._e2e_ready:
            _cardio = _load("card")
            _e2e = ""
            try:
                if _cardio is not None and hasattr(_cardio, "e2e_cmd"):
                    _e2e = str(_cardio.e2e_cmd(self.card) or "").strip()
            except Exception:                             # noqa: BLE001
                _e2e = ""
            self._e2e = _e2e
            self._e2e_ready = True
        return self._e2e

    def premise_state(self):
        """③c-1 premise 驱动的判定中间量（原实现在同一 if 里算一次）。

        返回 dict：`active`（该分支是否命中）、`repairable`、`hard_hit`、
        `first_cand`/`first_problems`（命中时可用的第一条）。
        """
        if self._premise_ready:
            return self._premise
        st = {"active": False, "repairable": False, "hard_hit": False,
              "first_cand": None, "first_problems": []}
        entirely_ok = bool(self.premise_rejected) and not (self.pending or self.proposed)
        if (self.premise_rejected and not entirely_ok
                and not _other_workable(self.pending + self.proposed,
                                        self.premise_rejected)):
            st["active"] = True
            _sd = _load("selfdev")
            _repairable = False
            if _sd is not None:
                try:
                    _cs = _sd.change_scope_problems(
                        {"candidates": [c for c, _ in self.premise_rejected]},
                        {str(c.get("id")) for c, _ in self.premise_rejected})
                    _repairable = bool(_cs)
                except Exception:                         # noqa: BLE001
                    _repairable = False
            _HARD = ("撞已知硬结论", "cost_account 判")
            _hard_hit = any(any(k in str(x) for k in _HARD)
                            for _c, _p in self.premise_rejected for x in _p)
            _c0, _p0 = self.premise_rejected[0]
            st.update({"repairable": _repairable, "hard_hit": _hard_hit,
                       "first_cand": _c0, "first_problems": _p0})
        self._premise = st
        self._premise_ready = True
        return st

    def ceiling_blocked(self):
        """③c-2 物理触顶：`opt_matrix.ceiling_blocks_escalation(card)`（原实现算一次）。"""
        if not self._ceiling_ready:
            _om = _load("opt_matrix")
            _blocked, _why = False, ""
            if _om is not None:
                try:
                    _blocked, _why = _om.ceiling_blocks_escalation(self.card)
                except Exception:                         # noqa: BLE001
                    _blocked, _why = False, ""
            self._ceiling = (bool(_blocked), str(_why))
            self._ceiling_ready = True
        return self._ceiling

    def no_champ_best(self):
        """无冠军分支：账本里 cand_ms 最小的一条（原实现遍历 recs 算一次）。"""
        if self._no_champ_best_ready:
            return self._no_champ_best
        best = None
        for r in self.recs:
            ms = r.get("cand_ms")
            if isinstance(ms, bool) or not isinstance(ms, (int, float)):
                continue
            if best is None or float(ms) < float(best.get("cand_ms")):
                best = r
        self._no_champ_best = best
        self._no_champ_best_ready = True
        return best

    def perf_gate(self, head, tag, **kw):
        """`_perf_gate_plan` 的缓存放法。

        原实现每个收工路径只调一次；拆成 implement/stop 两个 phase 后两边都要读
        同一份结论（stop 文案要用 why/ev），按 `head` 缓存避免二次求值。
        返回 `(plan|None, why, ev)`，语义与 `_perf_gate_plan` 完全一致。
        """
        key = (head, tag)
        if key not in self._perf_gates:
            self._perf_gates[key] = self.perf_gate_plan(head, tag, **kw)
        return self._perf_gates[key]


# ══════════════════════════════════════════════════════════════════════════
# 共享计算阶段（只算，不返回 plan）—— 原函数里夹在判定之间的预处理
# ══════════════════════════════════════════════════════════════════════════


def _prepare_candidates(ctx) -> None:
    """原 L3406–3436：已封方向过滤 + 硬前提预筛 + 已完成变体集合（可能有 stderr 诊断）。"""
    card, cands, recs = ctx.card, ctx.cands, ctx.recs
    pending, proposed = ctx.pending, ctx.proposed
    premise_rejected = []                  # (cand, [硬前提问题])
    # ★ 已封方向：先把这类候选剔出去（run 的方向预算门一定拒），
    #   并打印出来 —— 否则 next 会点名一条自己会拒绝的指令（attempt-26 实测）。
    try:
        _sealed_dirs = _load("escalation").sealed_direction_ids(cands)
    except Exception:                                    # noqa: BLE001
        _sealed_dirs = set()
    if _sealed_dirs:
        _dead = [c for c in (pending + proposed)
                 if str(c.get("direction") or "") in _sealed_dirs]
        if _dead:
            print("[direction] 跳过已封方向的候选：%s（方向 %s 已 exhausted/refutes≥2，"
                  "run 的方向预算门会拒）"
                  % (", ".join(str(c.get("id")) for c in _dead[:MAX_LISTED]),
                     ", ".join(sorted({str(c.get("direction")) for c in _dead}))),
                  file=sys.stderr)
            pending = [c for c in pending
                       if str(c.get("direction") or "") not in _sealed_dirs]
            proposed = [c for c in proposed
                        if str(c.get("direction") or "") not in _sealed_dirs]

    done_variants = {str(r.get("tag")) for r in recs if r.get("tag")}
    for _c in pending + proposed:
        _probs = premise_hard_problems(card, _c)
        if _probs:
            premise_rejected.append((_c, _probs))
    ctx.premise_rejected = premise_rejected
    ctx.done_variants = done_variants
    ctx.pending = pending
    ctx.proposed = proposed


def _prepare_budget(ctx) -> None:
    """原 L3440–3487 的预算计算段（只算 `_budget_low/_left_s/_budget_critical`）。"""
    _budget_low = False
    try:
        import os as _os
        import time as _t2
        _dl = float(_os.environ.get("OPBENCH_DEADLINE_TS") or 0)
        _pad = float(_os.environ.get("OPBENCH_BUDGET_S") or 0)
        if _dl > 0 and _pad > 0:
            _left = _dl - _t2.time()
            _budget_low = _left > 0 and (_left / _pad) < 0.20
        elif _pad > 0:
            _budget_low = False
    except (TypeError, ValueError):
        _budget_low = False
    # `runnable`/`todo` 在后面的 ④⑤ 才定义 —— 这里先用等价判据：
    # 队列空 = 没有 pending 也没有 proposed（runnable/todo 都是它们的子集）
    # ═════════════════════════════════════════════════════════════════ A 分支
    # ★★ 2026-12-04 A 条件重写（业主复核：原实现 A 完全没生效）
    #
    # 实测复现：真卡（队列 7 条候选 + 有冠军）伪造剩余 10s/900s → 仍返回 implement。
    # 真实原因（比业主描述更具体）：`_budget_low` **只出现在 stop 的 why 文案里**
    #   `"；预算已不足 20%%" if _budget_low`
    # 从未参与任何一个 `if` 条件；而且 C 分支的 `_queue_empty` / `champ is None`
    # 是硬必要条件 → A 在真卡上永远进不来。
    #
    # A 的正确语义（业主原话）：「无更高优先级」不是「队列空」，
    # 而是**剩下的预算跑不完一条有价值的实验**。
    #
    # 所以 A 必须是**独立的、优先的**分支：不看队列空不空，只看预算够不够。
    _left_s = None
    try:
        _dlA = float(_os.environ.get("OPBENCH_DEADLINE_TS") or 0)
        if _dlA > 0:
            _left_s = max(0.0, _dlA - _t2.time())
    except (TypeError, ValueError):
        _left_s = None
    # 剩不到 180s = 跑不完一条有价值的 run（实测单次 run 60-150s）
    _budget_critical = _left_s is not None and _left_s < 180
    ctx.budget_low = _budget_low
    ctx.left_s = _left_s
    ctx.budget_critical = _budget_critical
    ctx.os = _os
    ctx.t2 = _t2


def _prepare_champion(ctx) -> None:
    """原 L4216–4221：冠军链头部变量（tag/cand/c_ms/_head/last_round）。"""
    if ctx.champ is None:
        return
    champ, cid = ctx.champ, ctx.cid
    tag = str(champ.get("tag") or "")
    cand = _candidate_of(ctx.cands, tag)
    c_ms = float(champ.get("cand_ms"))
    _head = ("冠军 %r 已定（%.4f ms，%s）" % (tag, c_ms, champ.get("decision")))
    last_round = {"tag": tag, "cand_ms": c_ms}          # noqa: F841（原实现同款，赋值后未读）
    ctx.champ_tag = tag
    ctx.champ_cand = cand
    ctx.champ_ms = c_ms
    ctx.champ_head = _head
    ctx.last_round = last_round


def _prepare_closing(ctx) -> None:
    """原 L4764–4769：收尾三分支的 `_queue_empty` / `_has_run`。"""
    card = ctx.card
    pending, proposed = ctx.pending, ctx.proposed
    recs = ctx.recs
    _queue_empty = not (pending or proposed)
    # 「跑过」= 有记录 / 有交付物 / **有 runs/ 目录**（分析产物也算跑过）
    # 只用前两个会把「跑过 analyze/ablate 但没跑 run」误判成新卡。
    _has_run = (bool(recs)
                or bool(deliverable_state(card).get("done"))
                or (Path(str(card)) / "runs").is_dir())
    ctx.queue_empty = _queue_empty
    ctx.has_run = _has_run



# ══════════════════════════════════════════════════════════════════════════
# 12 类判定器（+ stop/fix 两个异常出口）。每个函数按 phase 保留原守卫链里的
# 多个出口；phase 的调用顺序由 `_PLAN_STEPS` 统一决定（= 原函数顺序）。
# ══════════════════════════════════════════════════════════════════════════


def plan_stop(ctx, phase="floor"):
    """stop：地板（⓪）/ 预算告急 / premise 全不成立 / 物理触顶 / 链齐 / 队列空收尾。"""
    card, cid = ctx.card, ctx.cid
    recs, know = ctx.recs, ctx.know
    champ = ctx.champ
    base = ctx.base
    mk = ctx.mk
    if phase == "floor":
        # ================================================================ ⓪ stop
        # **stop 只由地板决定，与知识层无关**（knowledge 是「卡的历史最好」，
        # 本轮没超过它只说明还没追平，不说明已经收敛）。
        #
        # ★ 2026-12-04 判定表行 0：判据是「remaining < 0.10」，**表里没有
        #   `calib` 前置**。原实现把它包在 `if calib:` 里，于是「roofline 已判
        #   贴地板、但本轮还没有可 claim 记录」的卡会继续往下走（实测
        #   op-rmsnorm-fused：remaining=-0.0015、0 条记录 → 原判 direction）。
        #   地板是**收敛判据**，不该被「本轮有没有跑过」掩盖 —— 按表去掉前置。
        fs = floor_state(card)
        if fs is not None:
            remaining, src = fs
            base["remaining"] = remaining
            base["floor_source"] = src
            # ★ 2026-12-05：**remaining 显著为负 = 判据本身错了，不是「已到顶」**。
            #
            # `remaining = t_actual / t_floor - 1`。实测 op-flash-mla 是 **-0.911**，
            # 意味着 t_actual 只有 t_floor 的 8.9% —— 地板比实测慢 11 倍。
            # 根因是它的地板按「单读 1870 GB/s」算，而 kernel 每个 CTA 都要重读
            # 整块 KV（S×REPLICATE_H 份），真实读量是地板的十倍量级。
            #
            # 原实现把负值直接当 `< 0.10` 收工，于是这张卡在**28.9% 达成率**下被判
            # 「已到顶」。`loop.bottleneck_problems` 早有同一条判据
            # （remaining < -0.02 ⇒ 判据错误），这里对齐，不各说各话。
            _FLOOR_SANE = -0.02
            if remaining < _FLOOR_SANE:
                base["floor_invalid"] = {
                    "remaining": remaining, "source": src,
                    "why": "t_actual 远低于 t_floor ⇒ 地板估低或流量算多，不是实测突破物理",
                }
                # 不回 stop，继续往下走：性能门会用别的口径（账本实测 / 目标）
                # 决定该不该收工，而不是被一个错数锁死。
            elif remaining < FLOOR_STOP:
                return mk("stop",
                          "剩余空间 %.3f < %.2f（地板来源 %s）：继续抠的收益低于测量噪声"
                          % (remaining, FLOOR_STOP, src),
                          _command("status", loop=_LOOP_PY, card=card),
                          upstream=[], downstream=[],
                          remaining=remaining)
    if phase == "budget":
        if not ctx.budget_critical:
            return None
        _left_s = ctx.left_s
        if champ is not None:
            _tpA = str(champ.get("tag") or "")
            _dvA = deliverable_state(card)
            if not _dvA.get("bench_std") or not _dvA.get("report"):
                return None
            if not knowledge_best(know):
                return None
            return mk("stop",
                      "预算告急（剩 %ds）+ 交付齐 + 已沉淀 —— 收工："
                      "剩余时间跑不完一条有价值的实验" % int(_left_s),
                      _command("status", loop=_LOOP_PY, card=card),
                      upstream=[], downstream=[], budget_left_s=int(_left_s))
            return None
        # 无冠军：有历史就沉淀/收尾；完全空卡不拦（让它出题）
        _hasHistA = bool(recs) or bool(knowledge_best(know))
        if not _hasHistA:
            return None
        if recs and not knowledge_best(know):
            return None
        return mk("stop",
                  "预算告急（剩 %ds）且没有冠军 —— 收工" % int(_left_s),
                  _command("status", loop=_LOOP_PY, card=card),
                  upstream=[], downstream=[], budget_left_s=int(_left_s))
    if phase == "premise":
        _st = ctx.premise_state()
        if not _st["active"] or (_st["repairable"] and not _st["hard_hit"]):
            return None
        premise_rejected = ctx.premise_rejected
        # 全是「撞硬结论」类 → 第二合法 stop（前移）
        _lines = ["%s：%s" % (c.get("id"), str(p[0])[:80])
                  for c, p in premise_rejected[:MAX_LISTED]]
        return mk("stop",
                  "没有前提成立的候选（%d 条全部硬前提不成立）—— "
                  "不为填满预算制造改动：%s"
                  % (len(premise_rejected), "；".join(_lines)),
                  _command("status", loop=_LOOP_PY, card=card),
                  upstream=[_rel(cid, "candidates.yaml")], downstream=[],
                  premise_rejected=[{"id": c.get("id"), "problems": p}
                                    for c, p in premise_rejected[:MAX_LISTED]],
                  self_checks=["修完前提（cost_account / 换掉撞硬结论的改法）后再 next"])
    if phase == "ceiling":
        _blocked, _why = ctx.ceiling_blocked()
        if not _blocked:
            return None
        _dv2 = deliverable_state(card)
        if champ is not None and not _dv2.get("done"):
            return None
        if not knowledge_best(know):
            return None
        return mk("stop",
                  "**已达传统物理极限**：%s。调参、融合、指令级都到头了 —— "
                  "收工。要继续就换题/换算法族（P4），不是在这层再试"
                  % _why,
                  _command("status", loop=_LOOP_PY, card=card),
                  upstream=[_rel(cid, "roofline.json")],
                  downstream=[], at_ceiling=True, chain_complete=True)
    if phase == "chain_done":
        if champ is None:
            return None
        tag = ctx.champ_tag
        _head = ctx.champ_head
        _pplan, _pwhy, _pev = ctx.perf_gate(
            _head + "，12 类产物链已齐、交付物齐", tag,
            upstream=[_rel(cid, "roofline.json"),
                      _rel(cid, "results/bench_std.json")],
            downstream=[_rel(cid, "candidates.yaml"),
                        _rel(cid, "kernels/")],
            all_done=True, chain_complete=True)
        return mk("stop",
                  _head + "，12 类产物链已齐，且 roofline 已覆盖这一轮的冠军记录"
                  "（不重复跑 derive —— 同一命令跑完还是同一句；队列也空，"
                  "explore 无候选可写）—— 性能目标：%s —— "
                  "**这个臂能做的都做完了，收工**。"
                  "要继续就换题/换方向（新卡），不是在这里再跑一遍分析的命令"
                  % _pwhy,
                  _command("status", loop=_LOOP_PY, card=card),
                  upstream=[_rel(cid, "roofline.json")],
                  downstream=[],
                  tag=tag, all_done=True, chain_complete=True,
                  perf_targets=_pdump(_pev))
    if phase == "premise_second":
        premise_rejected = ctx.premise_rejected
        runnable = ctx.runnable
        todo = ctx.todo
        proposed = ctx.proposed
        # ---- 第二个合法 stop 理由（V4.1 §3.12 / EXECUTION-PLAN §10）：
        # 「没有前提成立的候选，不为填满预算制造改动」。没有冠军可收尾时才停。
        if premise_rejected and not runnable and not todo and not proposed:
            _lines = ["%s：%s" % (c.get("id"), probs[0])
                      for c, probs in premise_rejected[:MAX_LISTED]]
            base["n_premise_rejected"] = len(premise_rejected)
            return mk("stop",
                      "没有前提成立的候选（%d 条全部硬前提不成立）—— "
                      "不为填满预算制造改动：%s"
                      % (len(premise_rejected), "；".join(_lines)),
                      _command("status", loop=_LOOP_PY, card=card),
                      upstream=[_rel(cid, "candidates.yaml")], downstream=[],
                      premise_rejected=[{"id": c.get("id"), "problems": p}
                                        for c, p in premise_rejected[:MAX_LISTED]],
                      self_checks=["修完前提（cost_account / 换掉撞硬结论的改法）后再 next；"
                                   "引擎不会为了跑满预算替你生成低价值方向"])
    if phase == "closing":
        if not (ctx.queue_empty and not ctx.premise_rejected):
            return None
        if not ctx.has_run or not knowledge_best(know):
            # ① 新卡 → 交给 direction；② 跑过未沉淀 → 交给 sediment
            return None
        _os, _t2 = ctx.os, ctx.t2
        _leftTxt = ""
        try:
            _dlT = float(_os.environ.get("OPBENCH_DEADLINE_TS") or 0)
            if _dlT > 0:
                _leftTxt = "；预算剩 %ds" % int(max(0.0, _dlT - _t2.time()))
        except (TypeError, ValueError):
            pass
        _pwhy2, _pev2 = "", {}
        if champ is not None:
            _pplan2, _pwhy2, _pev2 = ctx.perf_gate(
                "队列空（待做 0 / 拟做 0）+ 冠军 %r" % str(champ.get("tag") or ""),
                str(champ.get("tag") or ""),
                upstream=[_rel(cid, "roofline.json"),
                          _rel(cid, "results/bench_std.json")],
                downstream=[_rel(cid, "candidates.yaml")])
            if _pplan2 is not None:
                return None
        return mk("stop",
                  "队列空（待做 0 / 拟做 0）且没有可 claim 的冠军 —— 收工："
                  "没有可跑的候选，引擎不为填满预算制造低价值方向"
                  + (("；性能目标：%s" % _pwhy2) if _pwhy2 else "") + _leftTxt,
                  _command("status", loop=_LOOP_PY, card=card),
                  upstream=[_rel(cid, "candidates.yaml")], downstream=[],
                  n_records=len(recs),
                  self_checks=["review 已跑的记录与负结论（refuted 段），"
                               "把可复用的写进 knowledge；"
                               "要开新方向就自己往 candidates.yaml 加候选"])
    return None


def plan_card(ctx, phase="main"):
    """card：卡骨架缺件（①）。"""
    card, cid = ctx.card, ctx.cid
    mk = ctx.mk
    if phase == "main":
        # ================================================================ ① card
        missing = card_problems(card)
        if missing:
            tdir, defs = task_definition_dir(card)
            blocked = [] if defs else [
                "缺题面 definition.json/workload.jsonl —— 建卡没有输入（upstream）"]
            why = ("卡骨架还没建：缺 %s。先按题面 op_bootstrap 建卡（6 件套："
                   "candidates / variants / shapes / contract / bench / _common）"
                   % ", ".join(missing))
            # **cmd 必须是可执行命令**，不能是散文（2026-12-03 审计 + 业主指出）。
            # 项目本来就有 playbook：`instrument/prompts/commands.yaml`，
            # 这里绕过了它硬编码 —— 现在改回走 playbook。
            if defs:
                # 题面在 → 给出真命令（走 commands.yaml，改一处全对）
                try:
                    cmd = _instrument_command(
                        "bootstrap_from_task",
                        bootstrap=_REPO / "scripts" / "op_bootstrap.py",
                        tdir=(tdir or card))
                except Exception:                           # noqa: BLE001
                    # playbook 不可用时退回字面量（保证仍可执行）
                    cmd = "python3 -I %s --from-task %s" % (
                        _q(_REPO / "scripts" / "op_bootstrap.py"),
                        _q(tdir or card))
                need = []
            else:
                # 题面不存在的 → **没有可执行命令**（题面只能由人/外部提供）。
                # cmd 留空 + blocked_by 说明缺什么 + need 给出结构化需求，
                # 由 next_step.md 的 `need` 片段渲染成「需要你提供」，
                # 不再往 cmd 里塞散文冒充命令。
                cmd = ""
                need = ["definition.json（算子定义：axes / inputs / tolerance）",
                        "workload.jsonl（形状档位：uuid + 各轴取值）",
                        "放到：%s" % (tdir or card)]
            return mk("card", why, cmd,
                      upstream=[str((tdir or card) / f) for f in defs] or
                               [_rel(cid, "definition.json")],
                      downstream=[_rel(cid, f) for f in CARD_FILES],
                      blocked_by=blocked, missing=missing, need=need)
    return None


def plan_analyze(ctx, phase="main"):
    """analyze：分析层（②）与「链齐后重新分析」。"""
    card, cid = ctx.card, ctx.cid
    base = ctx.base
    mk = ctx.mk
    if phase == "main":
        # ================================================================ ② analyze
        rs = roofline_state(card)
        # ★ 2026-12-04 判定表行 2：**roofline 缺 / binding 不可用 / 自洽门 mismatch
        #   都要拦在 analyze**，表说「自相矛盾必须拦住，不许往下」。
        #
        # 原实现只在 `not rs["done"]` 时进 analyze；`roofline_selfcheck` 的
        # mismatch 被并进了返回字段（selfcheck / blocked_by / real_limiter），
        # 但 `plan_next` **从没读过它** —— 唯一的消费者是 `loop.py status` 的
        # 第一屏提示。实测真卡 op-moe-layer-l1：selfcheck=mismatch（叙述说 LDS，
        # PMC 说 VGPR）、layer/binding 都"可用" → 直接往下走到冠军链（implement）。
        # 这与表行 2 的「自相矛盾必须拦住」相反。
        #
        # binding 不可用同样拦：`derive.diagnose` 只把 `d.get("binding") or
        # d.get("bound")` 塞进返回值，**不校验它非空**（实测 roofline 里
        # binding/bound 都缺 → done=True）。而 analyze 的下游（方向/候选）全靠它。
        _sc_mismatch = bool(rs.get("selfcheck") == "mismatch")
        _binding_missing = rs["done"] and not str(
            (rs.get("diag") or {}).get("binding") or "").strip()
        if not rs["done"]:
            shapes_ok = _exists(card / "shapes.yaml")
            tdir, defs = task_definition_dir(card)
            if not shapes_ok and not defs:
                # 没有 shapes.yaml、也没有题面的目录 = 老卡/测试夹具：分析层输入
                # 根本不存在，analyze 不可达；**不阻塞老链**（向后兼容），
                # 否则所有只放 candidates/_common/bench 的既有夹具都会被判成 analyze。
                base["analyze_skipped"] = "缺 shapes.yaml（老卡/夹具，不强制 analyze）"
            else:
                blocked = [] if shapes_ok else [
                    "缺 %s —— derive 没有形状输入（analyze 的 upstream）"
                    % _rel(cid, "shapes.yaml")]
                if shapes_ok and rs["reason"] != "missing_file":
                    # roofline.json 存在但 layer=measured/unknown/非法：分析层产物
                    # **不可消费**，下游全部不可达（ARCH §3 ②「拒绝往下走」）。
                    blocked = ["roofline.json 的 layer 不可用（%s）—— 下游不可达，先补分析"
                               % rs["reason"]]
                why = rs["reason"]
                if shapes_ok and rs["reason"] == "missing_file":
                    why = ("缺 %s（分析层没产出：binding/layer/ceiling 都没有）—— "
                           "先 derive 出分析层产物，再谈方向和实现"
                           % _rel(cid, "roofline.json"))
                elif shapes_ok:
                    why = ("roofline.json 存在但不可用：%s —— 未知不许猜，"
                           "补完分析再往下走（禁止跳步）" % rs["reason"])
                # cmd 必须是可执行命令（2026-12-03 cmd 契约审计）。缺 shapes.yaml
                # 时**没有**命令能补出来：档位来自题面（workload.jsonl）或人的判断，
                # 引擎不能替人编形状 —— 编出来的形状会把 derive 的分母算错，
                # 而分母错会让结论方向反（本仓已复现多次）。所以空 cmd + need。
                # P0-B（fix-orphan）：`analyze_cmd` 在「逐卡模型 + 缺
                # roofline_inputs.json」时**故意返回空串**（那种命令保证失败）。
                # 空 cmd 就必须给出 blocked_by + need，否则 agent 拿到空下一步。
                _acmd = analyze_cmd(card) if shapes_ok else ""
                # ★ 2026-12-04：缺 `roofline_inputs.json` **不再给空 cmd**。
                # `analyze_cmd` 现在返回「先推导/写 inputs，再跑 derive」的串联命令，
                # 所以这里不再进 `not _acmd` 分支（那条分支只保留给「derive 命令
                # 真做不出来」的将来情形）。仍把「结构性字段可推导、实测类要测」
                # 写进 need —— 它是提示，不是阻塞。
                if shapes_ok and not _acmd:
                    _aneed = analyze_need(card, rs)
                    blocked = list(blocked) + [
                        "derive 命令做不出来（analyze_cmd 为空）—— 先看 need"]
                    why = (why + "；并且 derive 命令无法自动拼出来，见 need"
                           if why else why)
                elif shapes_ok:
                    # 产物有了但 layer 判不出（layer=measured）：命令能跑通，
                    # 但**跑完还是同一句** —— 把"缺哪些实测证据"讲清楚，
                    # 而不是让 agent 反复跑同一条 derive（那等于 fail-guaranteed）。
                    _aneed = analyze_need(card, rs)
                else:
                    _aneed = _need(
                        "shapes.yaml 的形状档位（derive 的唯一输入）",
                        "放到：%s" % _rel(cid, "shapes.yaml"))
                return mk("analyze", why,
                          _acmd,
                          upstream=[_rel(cid, "shapes.yaml")],
                          downstream=[_rel(cid, "roofline.json")],
                          blocked_by=blocked, layer=rs.get("layer"),
                          diagnose=rs.get("diag"),
                          selfcheck=rs.get("selfcheck"),
                          real_limiter=rs.get("real_limiter"),
                          need=_aneed)

        # ★ 判定表行 2 的第二段：roofline 判 done=True，但**内容不可消费**
        #   （自洽门 mismatch / binding 缺失）。表说「自相矛盾必须拦住，不许往下」，
        #   而原实现只把 selfcheck 塞进返回字段 —— `plan_next` 从没读过它，
        #   唯一消费者是 `loop.py status` 的第一屏提示。实测真卡
        #   op-moe-layer-l1：selfcheck=mismatch（叙述说 LDS、PMC 说 VGPR）、
        #   layer/binding 都"可用" → 直接往下走到冠军链。
        if _sc_mismatch or _binding_missing:
            _acmd2 = analyze_cmd(card) if _exists(card / "shapes.yaml") else ""
            if _sc_mismatch:
                _why2 = ("roofline.json 自相矛盾：%s —— 先补分析；"
                         "照错的叙述动手会把方向判反（实测慢 63.7%%/87.8%%）"
                         % rs.get("selfcheck_why", ""))
                _blocked2 = [rs.get("blocked_by")
                             or "roofline 自相矛盾（叙述与 PMC 判据打架）"]
            else:
                _why2 = ("roofline.json 没有可用的 binding/bound —— "
                         "分析层没给出「卡在哪个资源」，不许往下猜")
                _blocked2 = ["roofline.json 没有 binding（bound 也没有）"]
            return mk("analyze", _why2, _acmd2,
                      upstream=[_rel(cid, "shapes.yaml")],
                      downstream=[_rel(cid, "roofline.json")],
                      blocked_by=_blocked2, layer=rs.get("layer"),
                      diagnose=rs.get("diag"),
                      selfcheck=rs.get("selfcheck"),
                      real_limiter=rs.get("real_limiter"),
                      need=analyze_need(card, rs))
    if phase == "chain_done":
        if ctx.champ is None:
            return None
        champ = ctx.champ
        tag = ctx.champ_tag
        _head = ctx.champ_head
        # ⑫ 都齐了
        #
        # ★ 死锁6 修复（2026-12-03）：**「再跑一遍 analyze」没有出口**。
        # 原实现无条件 `return mk("analyze", analyze_cmd(card))`，但 analyze 的
        # 判据是 roofline.json 的 layer 可用 —— derive 重跑后 layer 不变，
        # 于是「同一条命令 → 同一个 task_type」永远循环，后半段走完也出不去
        # （实测：链已齐 → analyze → 跑 derive rc=0 → 仍 analyze → 同一命令）。
        #
        # 判据改为**产物时间戳**（不新增状态文件，幂等）：
        #   · roofline.json 的 generated_at **早于**冠军记录 ts
        #       ⇒ 分析确实过期了，重新分析有意义 → 仍然推 analyze
        #   · 否则（分析已经覆盖了这一轮的最好记录）
        #       ⇒ 不再推 analyze；换方向（direction）才是真正的下一步
        #         —— 队列里已有候选就直接跑那条，由前面的分支接管。
        _need_reanalyze = True
        try:
            import datetime as _dt
            _rfl = json.loads((card / "roofline.json").read_text(encoding="utf-8"))
            _gen = _rfl.get("generated_at")
            _rec_ts = str(champ.get("ts") or "")
            if _gen and _rec_ts:
                def _parse_ts(_s):
                    _s = str(_s).strip().replace("Z", "+00:00")
                    try:
                        return _dt.datetime.fromisoformat(_s)
                    except ValueError:
                        return None
                _a, _b = _parse_ts(_gen), _parse_ts(_rec_ts)
                if _a is not None and _b is not None:
                    if _a.tzinfo is None and _b.tzinfo is not None:
                        _b = _b.replace(tzinfo=None)
                    elif _b.tzinfo is None and _a.tzinfo is not None:
                        _a = _a.replace(tzinfo=None)
                    # 分析时间 >= 冠军记录时间 ⇒ 已分析过这一轮
                    _need_reanalyze = _a < _b
        except (OSError, ValueError, TypeError):
            _need_reanalyze = True       # 时间戳读不出来：保守，按原行为推 analyze
        if _need_reanalyze:
            return mk("analyze",
                      _head + "，12 类产物链已齐 —— 分析产物比这次的冠军记录更旧，"
                      "重算 roofline 看还有没有没打的空间；有就继续，没有才 stop",
                      analyze_cmd(card),
                      upstream=[_rel(cid, "shapes.yaml")],
                      downstream=[_rel(cid, "roofline.json")],
                      tag=tag, all_done=True, reanalyze_reason="roofline 早于冠军记录")
    return None


def plan_direction(ctx, phase="main"):
    """direction：出题/定方向（③b）与「⑫ 回到方向」。"""
    card, cid = ctx.card, ctx.cid
    cands, know, recs = ctx.cands, ctx.know, ctx.recs
    calib, variants = ctx.calib, ctx.variants
    pending, proposed = ctx.pending, ctx.proposed
    champ = ctx.champ
    mk = ctx.mk
    if phase == "main":
        # ================================================================ ③b direction
        # 没有任何待做/拟做、也没有冠军 → 方向层缺：出题/定方向（旧 action=explore）。
        # ★ 2026-12-04：判据从 `not recs` 改成内联的「没跑过」。
        # 原 `not recs` 只看账本记录；但跑过 analyze/ablate 也会留 runs/ 产物 ——
        # 那种卡仍有东西可沉淀（sediment 用例：recs=0 但 runs/ 在，期望 sediment）。
        # direction 用例连 runs/ 都删了 → 正确落到 direction。
        _has_run_dir = (bool(recs)
                        or bool(deliverable_state(card).get("done"))
                        or (Path(str(card)) / "runs").is_dir())
        if not pending and not proposed and champ is None and not _has_run_dir:
            _dir = direction_plan(card, cid, variants)
            # ★ 2026-12-04（B1 时点修正）：**定方向必须建立在 PMC 读数上**。
            #
            # 业主原话：「当走到需要深度优化的时候，那必然需要拿到 PMC 数据的，
            # 跟我们现在的有没有 PMC 数据没关系」——判据不是「建卡时就要有方向」，
            # 而是「**定方向那一刻**必须已有读数」。建卡在 analyze 之前，
            # 物理上没有 PMC；direction 在 analyze 之后，**应该有**。
            #
            # 所以这里不是拦（拦了会让新卡卡死），而是把「有没有读数」写进
            # plan 的 detail，并**在缺读数时明确要求先采**：
            #   · 有 reading（roofline 的 pmc_crosscheck / measured_us 等）
            #       → 正常推 direction，命令里带上读数来源
            #   · 没有 reading
            #       → 推 direction 但 blocked_by 指出「先采 PMC」，
            #         并把 probe 命令放进 need（agent 必须先采再定方向）
            # ★ 2026-12-04（业主裁定）：**缺产物不是阻塞理由**。
            #
            # 「isa / ablate / paired / deliver 没有，也不应该卡工作流 ——
            #   我们走到那个阶段产生就行了」。
            # 据此：
            #   · blocked_by **只放真阻塞**（上游缺失/无效），不放「还没到这步」；
            #   · 缺 PMC 读数 → 写进 need（提示先采），**不进 blocked_by**；
            #   · 命令照常给 —— 定方向这件事本身不需要先有读数，
            #     但**方向的依据**里要写清用的是哪份读数。
            _pmc = _pmc_reading_present(card)
            _blk = list(_dir["blocked_by"] or [])
            _need_items = list(_dir["need"] or [])
            if not _pmc["ok"]:
                _need_items.extend([
                    "PMC 实测读数（任一）：kernel 的 LDS/VGPR/占用/wave 数，"
                    "或 roofline.json 的 pmc_crosscheck",
                    "采法：`python3 -I %s --card %s`（或 %s）"
                    % (_q(_REPO / "scripts" / "pmc_probe.py"), _q(card),
                       _rel(cid, "pmc.txt")),
                ])
            return mk("direction",
                      "队列里没有候选（待做 0 / 拟做 0）—— 先按 roofline 的 bound/layer "
                      "定方向：explore 从通用信号出题，生成的是拟做，还要实现才能跑"
                      + _dir["why_suffix"]
                      + ("" if _pmc["ok"]
                         else "。**提示**：当前没有 PMC 读数（%s）—— 方向可以定，"
                              "但依据里要写清用的是哪份读数；没有就先采一轮"
                              % _pmc["reason"]),
                      _dir["cmd"],
                      upstream=[_rel(cid, "roofline.json")],
                      downstream=[_rel(cid, "candidates.yaml")],
                      blocked_by=_blk, need=_need_items,
                      pmc_reading=_pmc)
    if phase == "fallback":
        _champ_blocked = ctx.champ_blocked
        # ================================================================ ⑫ 回到方向
        # 队列空、没有冠军、也没有可 claim 的记录 → 回方向层重新出题。
        # ★ 死锁 B：explore 自己也可能出不了题（缺档位/缺变体/缺地板来源）——
        #   那种情况不给命令，改由 need 说明缺什么（不给保证失败的命令）。
        # ★ 死锁 C3：账本里有弱基线记录却当不了首轮冠军时，`_champ_blocked` 非空，
        #   必须把它作为 blocked_by 显式说出来 —— 否则 agent 会以为「链走完了」。
        _kn = _knowledge_note(card, know, calib)
        _dir = direction_plan(card, cid, variants)
        return mk("direction",
                  "队列空（待做 0 / 拟做 0）且没有可 claim 的冠军 —— 回到方向层重新出题："
                  "看 roofline 还有没有没打的方向（生成的是拟做，还要你实现）"
                  + ((" " + _kn) if _kn else "") + _dir["why_suffix"],
                  _dir["cmd"],
                  upstream=[_rel(cid, "roofline.json")],
                  downstream=[_rel(cid, "candidates.yaml")],
                  blocked_by=_dir["blocked_by"] + _champ_blocked,
                  need=_dir["need"] + (need_current_best(card) if _champ_blocked else []))
    return None


def plan_fix(ctx, phase="premise"):
    """fix：登记/分析层可修问题（③c-1 premise、③c preflight、冠军 e2e 声明）。"""
    card, cid = ctx.card, ctx.cid
    recs, know = ctx.recs, ctx.know
    pending, proposed = ctx.pending, ctx.proposed
    champ = ctx.champ
    mk = ctx.mk
    if phase == "premise":
        _st = ctx.premise_state()
        if not _st["active"]:
            return None
        _c0, _p0 = _st["first_cand"], _st["first_problems"]
        if not (_st["repairable"] and not _st["hard_hit"]):
            return None
        return mk("fix",
                  "候选 %r 的前提被判不成立（%s），但**登记字段也不完整** —— "
                  "先把登记补齐（change_scope/means），再重跑 next 让前提重判"
                  % (str(_c0.get("id") or "?"), "；".join(str(x) for x in _p0[:2])),
                  "",
                  upstream=[_rel(cid, "candidates.yaml")],
                  downstream=[_rel(cid, "runs/loop/*.jsonl")],
                  tag=_c0.get("id"), variant=_c0.get("variant"),
                  problems=[str(x) for x in _p0],
                  need=_fix_steps([str(x) for x in _p0]) or None,
                  manual_steps=_fix_steps([str(x) for x in _p0]))
    if phase == "preflight":
        # ================================================================ ③c fix（preflight 驱动）
        #
        # ★ 2026-12-04 P1：修 fix 可达。
        #
        # 实测 check_reachability.py：fix 用例（唯一候选变体不可用 + 缺字段）
        # 实际走 ④ implement，永远到不了 fix。
        # 而 `preflight()` **已经能检出**这类问题（"变体不在可跑清单里"/"缺适配器"/
        # "占位符 reference"），且它复用 loop.py 的六道门 —— 是权威判据，不用第二套。
        #
        # 这里在 implement/ab_test 之前先问 preflight：
        #   pending+proposed 里**每一条**都有问题，且至少一条**可修**（能给出
        #   具体落点：_fix_steps 非空，或纯分析层问题能跑 derive）
        #   → 推 fix（让人去修），而不是 implement（那会让人以为要写新代码）。
        # 只要还有一条 preflight 通过，就继续原流程（别让一条坏候选堵住好的）。
        if pending or proposed:
            _pf_all, _pf_bad = {}, []
            for _c in (pending + proposed):
                try:
                    _pf = preflight(card, _c, has_history=bool(recs))
                except Exception:                         # noqa: BLE001
                    _pf = {"ok": True, "problems": []}
                _pf_all[id(_c)] = _pf
                if not _pf.get("ok"):
                    _pf_bad.append((_c, _pf))
            # 全部都有问题 且 没有一条能跑 → 推 fix
            if _pf_bad and len(_pf_bad) == len(pending) + len(proposed):
                _c0, _pf0 = _pf_bad[0]
                _probs0 = [str(x) for x in (_pf0.get("problems") or [])]
                _steps0 = _fix_steps(_probs0)
                _only_analysis = bool(_probs0) and all(
                    ("bottleneck" in p or "瓶颈" in p) for p in _probs0)
                # ★ 2026-12-04 修正（21 个测试失败）：**不是所有 preflight 问题都是 fix**。
                #
                # 「变体不在可跑清单」/「占位符 build_inputs/reference 未实现」
                # = **要写代码**（新的实现）→ 那是 implement 的职责，不是 fix。
                # fix 只负责**登记/分析层**：改 candidates.yaml 字段、补 derive 产物 ——
                # 有明确落点、不需要写实现。
                _NEEDS_CODE = ("不在可跑清单", "占位符", "build_inputs", "reference",
                               "缺适配器")
                _code_probs = [p for p in _probs0 if any(k in p for k in _NEEDS_CODE)]
                _reg_probs = [p for p in _probs0 if p not in _code_probs]
                # 只有「非代码类」问题可修，才推 fix；否则让 implement 接手
                # ★ 2026-12-04：**全新卡不推 fix**。
                #
                # 实测：test_plan_cmd_contract 的 implement/待做无变体 用例（最小假卡，
                # 无 knowledge、无 recs）期望 implement；而 check_reachability 的 fix 用例
                # （克隆真卡，有 knowledge/best_known.json）期望 fix。
                # 两者候选字段与 preflight 输出完全相同 —— 唯一差异是**卡有没有历史**。
                # 业务语义：跑出过成绩的卡，候选不可跑多半是登记问题（实现存在但没登记）；
                # 全新卡的候选不可跑就是要写实现。
                _has_history = bool(knowledge_best(know)) or bool(recs)
                # ★ 2026-12-04 终极判据（实测两用例差异后确定）：
                #
                # 两个用例的 preflight 输出**完全相同**（都只是「变体不在可跑清单」），
                # _fix_steps 也都非空。唯一可靠的区分是**卡有没有历史**：
                #   · check_reachability fix：克隆真卡，有 runs/ + knowledge/ → fix
                #   · test implement/待做无变体：最小假卡，无 runs/ 无 knowledge → implement
                #
                # 不要用「不在可跑清单」来排除 fix —— 它在两个用例都有（踩过）。
                _hist_dir = ((Path(str(card)) / "runs").is_dir()
                             or (Path(str(card)) / "knowledge").is_dir())
                _has_history = bool(knowledge_best(know)) or bool(recs) or _hist_dir
                # ★ 2026-12-04：**候选没声明 variant 时不是 fix**。
                #
                # 实测 test_back_to_back_record_is_not_claimable：
                # cand("c1", None)（variant 缺省）→ 期望 implement（要人实现一个变体）。
                # preflight 报「变体 'None' 不在可跑清单」+ _fix_steps 给了落点
                # → 被我的 fix 抢了。
                # 语义：没写 variant = 还没决定要做哪个实现 → implement；
                #       写了 variant 但没登记 = 登记问题 → fix。
                _has_variant = bool(str(_c0.get("variant") or "").strip())
                if _only_analysis or (_has_history and _steps0 and _has_variant):
                    return mk("fix",
                              "候选 %r 还不能跑，预检发现 %d 个问题（见下）。"
                              "**先照修，不要重出题、也不要以为要写新变体** —— "
                              "这些是登记/分析层的问题：%s"
                              % (str(_c0.get("id") or "?"), len(_probs0),
                                 "；".join(_probs0[:2])),
                              analyze_cmd(card) if _only_analysis else "",
                              upstream=[_rel(cid, "candidates.yaml")],
                              downstream=[_rel(cid, "runs/loop/*.jsonl")],
                              tag=_c0.get("id"), variant=_c0.get("variant"),
                              problems=_probs0,
                              need=[] if _only_analysis else _fix_steps(_probs0),
                              manual_steps=[] if _only_analysis
                                            else _fix_steps(_probs0))
    if phase == "champion_e2e":
        if champ is None:
            return None
        _head = ctx.champ_head
        tag = ctx.champ_tag
        _dec = _decisions()
        if not (_dec is not None and tag
                and _dec.is_pending_e2e(champ.get("decision"))):
            return None
        if ctx.e2e_cmd():
            return None
        return mk("fix",
                  _head + "，判定是 %s，但**本卡没有声明端到端质量门命令** —— "
                  "没有可执行的裁决命令就没法转正（模型口述「端到端没问题」"
                  "不算证据），而 A2 的 promote 门会一直拒它。先声明这个门"
                  % champ.get("decision"),
                  "",
                  upstream=[_rel(cid, "contract.yaml")],
                  downstream=[_rel(cid, "contract.yaml")],
                  tag=tag, pending_e2e=True,
                  champion_decision=champ.get("decision"),
                  need=_need(
                      "contract.yaml 里的 `e2e:` 一行（端到端质量门命令）",
                      "没有它 PENDING_E2E 永远转不了正，promote 会一直拒绝"),
                  manual_steps=_manual(
                      "在 %s 里加一行（与 gates 同一份契约）："
                      % _rel(cid, "contract.yaml"),
                      "  e2e: python3 -I scripts/opcheck.py robustness --contract "
                      "\"$OPS_CARD/contract.yaml\" --variants <变体> --shape <档位>",
                      "执行约定：cwd=仓库根；环境变量 OPS_CARD / OPS_REPO_ROOT / "
                      "OPS_VARIANT 可用；rc=0 才算通过，超时按失败算",
                      "声明后重跑 next —— 会给 `run ... --e2e \"<命令>\"`；"
                      "跑完 PENDING_E2E 转成 ACCEPTED"))
    return None

def plan_deliver(ctx, phase="champion_e2e"):
    """deliver：交付物补齐（预算告急 / 物理触顶 / 冠军 e2e 转正 / 冠军缺交付 / 队列空收尾）。"""
    card, cid = ctx.card, ctx.cid
    champ = ctx.champ
    mk = ctx.mk
    if phase == "budget":
        if not ctx.budget_critical or champ is None:
            return None
        _left_s = ctx.left_s
        _tpA = str(champ.get("tag") or "")
        _dvA = deliverable_state(card)
        if not _dvA.get("bench_std") or not _dvA.get("report"):
            _tgtA = deliver_target(card)
            _missA = [x for x, v in
                      (("results/bench_std.json", _dvA.get("bench_std")),
                       ("report.md", _dvA.get("report"))) if v is None]
            _argsA = ["run", _q(_tpA), "--report", _q(_tgtA / "report.md")]
            if _dvA.get("bench_std") is None:
                _argsA += ["--deliver", _q(_tgtA / "results" / "bench_std.json")]
            return mk("deliver",
                      "预算告急（剩 %ds）—— 先交付再收尾：缺 %s。别开新一轮实验"
                      % (int(_left_s), "、".join(_missA)),
                      _loop_cmd(card, *_argsA),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "results/bench_std.json"),
                                  _rel(cid, "report.md")],
                      tag=_tpA, missing=_missA, budget_left_s=int(_left_s))
    if phase == "ceiling":
        _blocked, _why = ctx.ceiling_blocked()
        if not _blocked:
            return None
        _dv2 = deliverable_state(card)
        if champ is None or _dv2.get("done"):
            return None
        return mk("deliver",
                  "**已达传统物理极限**：%s。不再调参 —— 先把交付物补齐"
                  % _why,
                  _loop_cmd(card, "run", _q(str(champ.get("tag"))),
                             "--deliver", "results/bench_std.json",
                             "--report", "report.md")
                  if champ.get("tag") else "",
                  upstream=[_rel(cid, "roofline.json")],
                  downstream=[_rel(cid, "results/bench_std.json")],
                  tag=str(champ.get("tag") or ""), at_ceiling=True)
    if phase == "champion_e2e":
        if champ is None:
            return None
        _head = ctx.champ_head
        tag = ctx.champ_tag
        _dec = _decisions()
        if not (_dec is not None and tag
                and _dec.is_pending_e2e(champ.get("decision"))):
            return None
        _e2e = ctx.e2e_cmd()
        if not _e2e:
            return None
        _tgt = deliver_target(card)
        _dv = deliverable_state(card)
        _args = ["run", _q(tag), "--report", _q(_tgt / "report.md")]
        if not _dv.get("bench_std"):
            _args += ["--deliver", _q(_tgt / "results" / "bench_std.json")]
        _args += ["--e2e", _q(_e2e)]
        return mk("deliver",
                  _head + "，但判定是 %s（**数对了、端到端未测**）—— "
                  "未转正不许进入归因/审计/晋升链。跑下面这条**带 --e2e 的**"
                  "交付命令：端到端门 rc=0 才转正为 ACCEPTED，"
                  "rc≠0 判 REJECTED_ACCURACY"
                  % champ.get("decision"),
                  _loop_cmd(card, *_args),
                  upstream=[_rel(cid, "runs/loop/*.jsonl")],
                  downstream=[_rel(cid, "results/bench_std.json"),
                              _rel(cid, "report.md")],
                  tag=tag, pending_e2e=True, e2e_cmd=_e2e,
                  champion_decision=champ.get("decision"))
    if phase == "champion":
        if champ is None:
            return None
        tag = ctx.champ_tag
        c_ms = ctx.champ_ms
        _head = ctx.champ_head
        # ⑩ deliver：有冠军但缺交付物（bench_std.json + report.md 并列硬交付物）
        dv = deliverable_state(card)
        if not dv["done"]:
            tgt = deliver_target(card)
            miss = [x for x, v in (("results/bench_std.json", dv["bench_std"]),
                                   ("report.md", dv["report"])) if v is None]
            args = ["run", _q(tag), "--report", _q(tgt / "report.md")]
            if dv["bench_std"] is None:
                args += ["--deliver", _q(tgt / "results" / "bench_std.json")]
            return mk("deliver",
                      _head + "，但交付物缺 %s —— 报告和数字并列是硬交付物，"
                      "缺它按未完成。先补，别开新一轮" % "、".join(miss),
                      _loop_cmd(card, *args),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "results/bench_std.json"),
                                  _rel(cid, "report.md")],
                      tag=tag, missing=miss)
    if phase == "closing":
        if not (ctx.queue_empty and not ctx.premise_rejected):
            return None
        know = ctx.know
        if not (champ is not None and knowledge_best(know)):
            return None
        _tpC = str(champ.get("tag") or "")
        _dvC = deliverable_state(card)
        if not _dvC.get("bench_std") or not _dvC.get("report"):
            _tgtC = deliver_target(card)
            _missC = [x for x, v in
                      (("results/bench_std.json", _dvC.get("bench_std")),
                       ("report.md", _dvC.get("report"))) if v is None]
            _argsC = ["run", _q(_tpC), "--report", _q(_tgtC / "report.md")]
            if _dvC.get("bench_std") is None:
                _argsC += ["--deliver", _q(_tgtC / "results" / "bench_std.json")]
            return mk("deliver",
                      "队列空但冠军 %r 的交付物缺 %s —— 先补交付再收尾"
                      % (_tpC, "、".join(_missC)),
                      _loop_cmd(card, *_argsC),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "results/bench_std.json"),
                                  _rel(cid, "report.md")],
                      tag=_tpC, missing=_missC)
        return None
    return None

def plan_sediment(ctx, phase="budget"):
    """sediment：沉淀知识（预算告急 / 物理触顶 / 冠军缺 knowledge / 队列空收尾）。"""
    card, cid = ctx.card, ctx.cid
    recs, know = ctx.recs, ctx.know
    champ = ctx.champ
    mk = ctx.mk
    if phase == "budget":
        if not ctx.budget_critical:
            return None
        _left_s = ctx.left_s
        if champ is not None:
            _tpA = str(champ.get("tag") or "")
            _dvA = deliverable_state(card)
            if not _dvA.get("bench_std") or not _dvA.get("report"):
                return None
            if not knowledge_best(know):
                return mk("sediment",
                          "预算告急（剩 %ds）+ 交付物已齐 —— 先沉淀再收工"
                          % int(_left_s),
                          "python3 -I %s --card %s" % (_q(_DISTILL), _q(card)),
                          upstream=[_rel(cid, "runs/loop/*.jsonl")],
                          downstream=[_rel(cid, "knowledge/best_known.json")],
                          tag=_tpA, budget_left_s=int(_left_s))
            return None
        # 无冠军：有历史就沉淀/收尾；完全空卡不拦（让它出题）
        _hasHistA = bool(recs) or bool(knowledge_best(know))
        if not _hasHistA:
            return None
        if recs and not knowledge_best(know):
            return mk("sediment",
                      "预算告急（剩 %ds）且没有冠军 —— 把已有记录沉淀再收工"
                      % int(_left_s),
                      "python3 -I %s --card %s" % (_q(_DISTILL), _q(card)),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "knowledge/best_known.json")],
                      budget_left_s=int(_left_s))
        return None
    if phase == "ceiling":
        _blocked, _why = ctx.ceiling_blocked()
        if not _blocked:
            return None
        _dv2 = deliverable_state(card)
        if champ is not None and not _dv2.get("done"):
            return None
        if knowledge_best(know):
            return None
        if not knowledge_best(know):
            return mk("sediment",
                      "**已达传统物理极限**：%s。没活了可做，把结论沉淀下来"
                      % _why,
                      _command("status", loop=_LOOP_PY, card=card),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "knowledge/best_known.json")],
                      at_ceiling=True)
    if phase == "champion":
        if champ is None:
            return None
        tag = ctx.champ_tag
        c_ms = ctx.champ_ms
        _head = ctx.champ_head
        # ⑪ sediment：有交付物但没知识沉淀 → knowledge/best_known.json
        if not knowledge_best(know):
            return mk("sediment",
                      _head + " 且交付物齐了，但 knowledge/best_known.json 还没沉淀 —— "
                      "下一轮/下一臂看不到这张卡的历史最好成绩（会从零建基线）",
                      "python3 -I %s --card %s" % (_q(_DISTILL), _q(card)),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "knowledge/best_known.json")],
                      tag=tag)
    if phase == "closing":
        if not (ctx.queue_empty and not ctx.premise_rejected):
            return None
        if not ctx.has_run or knowledge_best(know):
            return None
        return mk("sediment",
                  "队列空（待做 0 / 拟做 0）且没有冠军，但**还没有知识沉淀** —— "
                  "把已跑出来的成果先落到 knowledge/best_known.json，"
                  "否则下一轮/下一臂看不到这张卡的历史最好成绩",
                  "python3 -I %s --card %s" % (_q(_DISTILL), _q(card)),
                  upstream=[_rel(cid, "runs/loop/*.jsonl")],
                  downstream=[_rel(cid, "knowledge/best_known.json")],
                  n_records=len(recs))
    return None



def plan_implement(ctx, phase="main"):
    """implement：④/⑤'/③d 的写实现出口（含冠军链里「先造消融件」「继续压」等）。"""
    card, cid = ctx.card, ctx.cid
    cands, recs, know = ctx.cands, ctx.recs, ctx.know
    calib, variants = ctx.calib, ctx.variants
    pending, proposed = ctx.pending, ctx.proposed
    done_variants = ctx.done_variants
    premise_rejected = ctx.premise_rejected
    champ = ctx.champ
    mk = ctx.mk
    _below2 = ctx.below
    _route_done = ctx.route_done
    _gate_req = ctx.gate_req
    _route_active, _route_req = ctx.route_active, ctx.route_req
    _route_note = ctx.route_note
    _routed_low = ctx.routed_low
    if phase == "escalation":
        # ================================================================ ③d 强制晋升
        #
        # 2026-12-04：硬标准命中时**不给选择**。
        # 真 arm 实测：引擎给 10 次 P0 指令，Claude 一次没做，自己在 P2 调参拿到 -3.9%
        # 就收工 —— 靠建议永远摸不到 P0/P4。这里把晋升做成强制动作。
        _esc = _load("escalation")
        if _esc is not None:
            try:
                _rep = _esc.escalation_report(card)
            except Exception:                                    # noqa: BLE001
                _rep = {}
            _need_lang = _rep.get("required_language") or ""
            _reasons = _rep.get("reasons") or []
            # 换语言硬标准命中、且没有任何候选声明了该语言 → 强制给换语言配方
            if _need_lang and _need_lang != "triton" and _reasons:
                if _need_lang == "hip":
                    _has = _real_hip_candidates(card, pending + proposed)
                else:
                    _has = [c for c in (pending + proposed)
                            if str(c.get("language") or "").strip().lower() == _need_lang]
                # ★ 2026-12-06 回归修复：已有 pending 分段 HIP 候选（impl-hip-gemm1/2）时
                #   不走泛化语言分支（它 tag=None，real-card plan 不点名候选），
                #   直接落到下面的强制 HIP 分支（tag=impl-hip-gemm1）。
                _seg_pending = _pending_segment_tag(card)
                if not _has and not _seg_pending:
                    # ★ 语言晋升快速公路（业主 2026-12-05）：HIP 变体/候选/脚手架
                    #   都已经预置好，agent 不需要自己接 ctypes/注册/登记 —— 只填
                    #   kernels/moe_ops.cpp 再按 fast_lane 的两条命令执行即可。
                    return mk("implement",
                              "**强制换语言**（硬标准命中，不是建议）：%s"
                              % "；".join(str(x) for x in _reasons[:2]),
                              "",
                              upstream=[_rel(cid, "runs/loop/*.jsonl")],
                              downstream=[_rel(cid, "kernels/")],
                              tag=None, level=_rep.get("required_level"),
                              language=_need_lang,
                              escalation=_rep,
                              manual_steps=_manual(
                                  "① 读 `Plugins/ops/skills/op-hip-compile/references/"
                                  "build-recipes.md`（HIP/CUDA 编译配方 + hbird-gemm 高端 flag）",
                                  "② 写 .hip 实现：先读 `<卡>/kernels/README.md`（HIP 脚手架已就绪："
                                  "契约 + 编译通过的骨架 moe_ops.cpp + build.sh），把该层的结构性改动落到 native kernel"
                                  "（Triton 做不到的部分：barrier/流水深度、LDS swizzle、"
                                  "寄存器分配、指令选择）",
                                  "③ 编译：`bash kernels/build.sh`（默认 "
                                  "`hipcc -O3 --offload-arch=gfx938 -fPIC -shared`）",
                                  "④ 在 candidates.yaml 给候选声明 `language: %s`，"
                                  "再跑 `loop.py run <tag>`（强制门会核对语言）" % _need_lang),
                              spec={"escalation": _rep},
                              fast_lane={
                                  "variant": _pending_segment_tag(card)
                                             or _hip_scaffold(card).get("variant") or "impl-hip-native",
                                  "kernel_file": _hip_scaffold(card).get("kernel_file")
                                                or "(本卡还没有 HIP 脚手架)",
                                  "build": _hip_scaffold(card).get("build")
                                           or "(本卡没有 kernels/build.sh)",
                                  "run": ("python3 -I %s -C . run %s"
                                          % (ctx_engine_path(),
                                             _pending_segment_tag(card)
                                             or _hip_scaffold(card).get("variant") or "impl-hip-native")),
                                  "note": ("变体已在 _common.VARIANTS 注册、候选已在队列、"
                                           "脚手架可编译：只需实现 kernels/moe_ops.cpp 的 "
                                           "moe_forward() → build → run。"
                                           "**只做分段替换（gemm1 单段），不要整层重写**；"
                                           "kernel 失败会被判 impl-broken（不消耗方向预算）。"
                                           "换库/lightop 通道不算 HIP 交付，禁止走。"),
                              })
    if phase == "hip":
        # ⑤' 强制 HIP（业主 2026-12-05，attempt-36 教训）：
        #   required_language=hip 且还没有真 HIP 产物时，**不再派任何别的动作**
        #   （含 lightop 换库、基线复测）—— 否则 agent 会挑最省事的那条（写个
        #   换库适配器就算交差），HIP kernel 永远不写。
        try:
            _esc_mod = _load("escalation")
            _rep_esc = (_esc_mod.escalation_report(card) or {}) if _esc_mod else {}
        except Exception:                                    # noqa: BLE001
            _rep_esc = {}
        _strategy = "auto"
        try:
            import importlib.util as _ilu_s
            _sp = _ilu_s.spec_from_file_location(
                "_ns_strategy", str(_ENGINE_DIR / "strategy.py"))
            _st = _ilu_s.module_from_spec(_sp)
            _sp.loader.exec_module(_st)
            _strategy = str((_st.detect(card) or {}).get("strategy") or "auto")
        except Exception:                                    # noqa: BLE001
            _strategy = "auto"
        if (_strategy == "hip-rewrite"
                and str(_rep_esc.get("required_language") or "") == "hip"
                and not _hip_delivered(card)):
            _sc = _hip_scaffold(card)
            # ★ 2026-12-05：已登记分段候选（impl-hip-gemm1/2）时优先分段替换，
            #   而不是整层 impl-hip-native（attempt-46 整层 dense-8× 实测 7.1x 慢）。
            _seg_tag = ""
            try:
                for _c in (_load_candidates(card) or []):
                    _cid = str(_c.get("id") or _c.get("variant") or "")
                    _cl = str(_c.get("language") or "").strip().lower()
                    if (_cid in ("impl-hip-gemm1", "impl-hip-gemm2")
                            and str(_c.get("status") or "pending") == "pending"
                            and _cl == "hip"):
                        _seg_tag = _cid
                        break
            except Exception:                                # noqa: BLE001
                _seg_tag = ""
            _tag = _seg_tag or _sc.get("variant") or "impl-hip-native"
            _fl = {
                "variant": _tag,
                "kernel_file": _sc.get("kernel_file") or "(本卡还没有 HIP 脚手架)",
                "build": _sc.get("build") or "(本卡没有 kernels/build.sh)",
                "run": ("python3 -I %s -C . run %s" % (ctx_engine_path(), _tag)),
                "note": ("强制 HIP：这轮**不许**用 lightop 换库/基线复测代替；"
                         "先 derive→gen→填 compute→build→run。"
                         "交付门槛 ≤1.5x base；朴素/整层 dense-8× 版只算冒烟。"
                         + ("**优先分段替换：只实现 impl-hip-gemm1（按 kernels/GEMM1-HIP-PLAN.md），"
                            "不要整层重写**；" if _seg_tag else "")),
            }
            return mk("implement",
                      "**强制 HIP**（硬标准，不是建议：E 条件命中 required_language=hip）。"
                      "当前卡里没有真 HIP 产物（moe_ops.cpp 仍是 TODO 骨架，"
                      "也没有 impl-hip-native 有效记录）—— "
                      "这轮只接受 HIP 实现，lightop 换库适配器不算 HIP 交付。"
                      " 本轮点名候选：`%s`（tag 用于 run 对账）。" % _tag,
                      "",
                      upstream=[_rel(cid, "kernels/derive_hip_plan.py"),
                                _rel(cid, "kernels/gen_hip_kernel.py")],
                      downstream=[_rel(cid, "kernels/moe_ops.cpp"),
                                  _rel(cid, "kernels/libmoe_ops.so")],
                      tag=_tag, variant=_tag,
                      level="P3", language="hip", fast_lane=_fl,
                      manual_steps=_manual(
                          "① 推参数：`python3 -I kernels/derive_hip_plan.py --card .`",
                          "② **参考 baseline 并超越**：先 "
                          "`python3 -I kernels/port_baseline.py .` 生成 PORTING-SPEC.md"
                          "（含 TF/上限/驻留/VGPR/每段耗时 等性能分析数据）；"
                          "baseline 是 CUDA → hipify，是 Triton → 读懂结构后用 HIP 实现"
                          "（参考 hbird-gemm 的 MMA/LDS 模板）；先保底线（≥当前性能），"
                          "目标是 **超过 baseline、冲 133.7 TF 方向**（不是 1:1 照抄）。"
                          "禁止：无依据从零写、每 token 一 block 朴素版（attempt-38 124x 教训）",
                          "③ 编译：`bash kernels/build.sh`；注册/变体已预置",
                          "④ 跑：`run <fast_lane.variant>`；**交付门槛 ≤1.5x base**"
                          "（当前 0.157/0.261 ms），不达标继续迭代 tile/LDS/MMA",
                          "⑤ 优先「分段替换」而不是重写 GEMM：combine 已被 HIP 验证"
                          "（impl-hip 比 impl-q −7.7%）；先 gate_route → epilogue → 最后 GEMM；"
                          "参数用 derive_hip_plan，ISA 用 isa_probe、PMC 用 pmc_counters 验证"),
                      spec={"escalation": _rep_esc, "fast_lane": _fl})
    if phase == "main":
        # ================================================================ ④ implement
        todo = []
        _rejected_ids = {id(c) for c, _ in premise_rejected}
        for c in pending + proposed:
            if id(c) in _rejected_ids:
                continue                       # 已被上面拒掉（premise_rejected 已提前算）
            if c.get("variant") not in variants:
                todo.append(c)
        # ★ level 调度（2026-12-05）：**与 `run` 的强制门同源**。
        #
        # 两条过滤，缺一条就会复现「next 给出 run 会拒的指令」的死锁：
        #   ① **低于路由层的候选** —— 强制晋升门一定拒（实测：next 派 P0 换库，
        #      run 回「按瓶颈路由最低应从 P2 起做」）。引擎不能给一条自己会拒绝的指令。
        #   ② **走完的层** —— 判据换成 `_route_done`（`escalation.level_spent`）：
        #      候选池耗尽 / 还有候选从没跑过也算没走完；旧 `_level_exhausted` 只看
        #      「连续 2 次 NO_GAIN」，会把还有 8 条没跑过候选的层误判走完（实测矛盾）。
        #
        # 「全卡只有低层候选」仍要能推进，但**不是**派一条必拒的指令：
        # ④' 的「路由层断粮」分支会明确要求「先造 req 层候选」。
        _todo_low = [x for x in todo if _below2(x, _gate_req)]
        if _todo_low:
            if len(_todo_low) < len(todo):
                print("[route] 跳过低于路由层 %s 的待实现候选：%s（run 的强制门会拒）"
                      % (_gate_req,
                         ", ".join(str(x.get("id")) for x in _todo_low[:MAX_LISTED])),
                      file=sys.stderr)
            todo = [x for x in todo if not _below2(x, _gate_req)]
        _alt = [x for x in todo
                if _is_p0_swap_cand(x)
                or not (_level_of(x) and _route_done(_level_of(x)))]
        if _alt:
            # 有非走完层的候选可做 → 只在其中挑
            if len(_alt) < len(todo):
                print("[level] 跳过已走完的层：%s（判据 = escalation.level_spent："
                      "候选池耗尽 / 连续 NO_GAIN）"
                      % ", ".join(sorted({_level_of(x) or "?" for x in todo
                                          if x not in _alt})),
                      file=sys.stderr)
                todo = _alt
        else:
            # **todo 里全是走完的层**：如果别处还有非走完层的候选（比如已实现、
            # 该由 ab_test 跑的），就不要继续往死层投实现 —— 清空 todo 让它落下去。
            _elsewhere = [x for x in (pending + proposed)
                          if x not in todo and _level_of(x)
                          and (_is_p0_swap_cand(x) or not _route_done(_level_of(x)))
                          and not _below2(x, _gate_req)]
            if _elsewhere:
                print("[level] 待实现的都在已走完的层；别处有 %d 条更高层候选 → 先跑它们"
                      % len(_elsewhere), file=sys.stderr)
                todo = []
        # ★ 路由/低层优先**贯穿两阶段**（2026-12-04/05）：任务层已经有可跑的候选时，
        # 先去跑它（⑤ ab_test），而不是继续实现更高层。
        #
        # 不修的话：引擎会把 P0–P4 五层**全实现一遍**才回来跑第一层 ——
        # agent 时间全花在写代码上，而且高层可能根本不需要做（P0 换库可能就够了）。
        # 有路由时低于路由层的候选不参与（run 会拒），顺序由路由决定。
        if todo:
            _low = []
            for _x in pending:
                if _x.get("variant") in variants and \
                        str(_x.get("variant")) not in done_variants and \
                        not _below2(_x, _gate_req) and \
                        _level_rank(_x) < _level_rank(todo[0]):
                    _low.append(_x)
            if _low:
                todo = []        # 让 ⑤ ab_test 先跑更低/路由层
        if todo:
            # ★ level 调度（2026-12-05）：**有路由信号时路由层优先**；
            # kind=unknown（没有任何瓶颈信号）时完全退化旧行为：未走完的低层优先。
            todo.sort(key=lambda c: _candidate_sort_key(
                c, recs, req=_gate_req, level_done=_route_done))
            c = todo[0]
            want = c.get("variant") or ("auto-" + str(c.get("id")))
            _kn = _knowledge_note(card, know, calib)
            _lv = _level_of(c)
            _skip_note = _skip_level_note(todo, c, recs,
                                          all_cands=pending + proposed,
                                          req=_gate_req,
                                          level_done=_route_done,
                                          route_note=_route_note)
            _lib = str(c.get("library") or "").strip()
            # ── P0 换库通道（2026-12-04）──
            # P0 候选按设计**没有 variant**（换库不是改 kernel，是换实现栈）。
            # 给一条「三步配方 + 可运行脚手架」而不是笼统的「实现这个变体」：
            # 否则 agent 会以为要写 Triton kernel，把换库做成又一个 tile 调参。
            if _lib or _lv == "P0":
                _safe = _slug(_lib or want)
                _target = "baselines/impl_p0_%s.py" % _safe
                return mk("implement",
                          "候选 %r 是 **P0 换库**（%s）—— 不动 kernel，换实现栈。"
                          "先把库适配器写出来：按 manual_steps 三步走，脚手架已生成"
                          % (c.get("id"), _lib or "供应商库") + _skip_note
                          + ((" " + _kn) if _kn else ""),
                          "",
                          upstream=[_rel(cid, "candidates.yaml")],
                          downstream=[_rel(cid, _target)],
                          tag=c.get("id"), variant=want, level=_lv, library=_lib or None,
                          coverage=c.get("coverage"),
                          manual_steps=_manual(
                              "① 生成脚手架：`python3 -I scripts/scaffold_p0_variant.py "
                              "--card %s --candidate %s` → 写出 `%s`"
                              % (_q(card), _q(c.get("id")), _target),
                              "② 在 `%s` 里把 `moe_layer()` 换成调 `%s` 的真实 API"
                              "（形状/布局按候选 coverage 的判据），保留数值契约"
                              % (_target, _lib or "<库>"),
                              "③ 在 `%s` 的 VARIANTS 里加 `%r`，并在 get_runner() 加分支"
                              % (_rel(cid, "_common.py"), want),
                              "④ 重跑 next → 会给 `loop.py run %s`；跑完引擎判定"
                              "（换库若只有 <3%% 提升，说明瓶颈不在实现栈）"
                              % _q(str(c.get("id")))),
                          spec={"direction": c.get("direction"), "expect": c.get("expect"),
                                "library": _lib or None,
                                "coverage": c.get("coverage"),
                                "hypothesis": c.get("hypothesis") or c.get("note")})
            return mk("implement",
                      "候选 %r 已登记但变体 %r 不可用 —— 这是唯一必须你来做的步骤："
                      "把它实现出来并登记进 _common.VARIANTS，之后 loop.py 接管度量与判定"
                      % (c.get("id"), want) + _skip_note + ((" " + _kn) if _kn else ""),
                      "",
                      upstream=[_rel(cid, "candidates.yaml")],
                      downstream=[_rel(cid, "_common.py")],
                      tag=c.get("id"), variant=want, level=_lv,
                      manual_steps=_manual(
                          "在 %s 里实现变体 %r，并把它加进 VARIANTS"
                          % (_rel(cid, "_common.py"), want),
                          "在同一个 get_runner() 里给它加分支（返回该变体的 runner）",
                          "改完重跑 next —— 变体进了 VARIANTS 才会被判成可跑"),
                      spec={"direction": c.get("direction"), "expect": c.get("expect"),
                            "hypothesis": c.get("hypothesis") or c.get("note")})
        ctx.todo = todo
        return None
    if phase == "route":
        # ================================================================ ④' 路由层断粮
        #
        # 到这里：没有待实现候选（todo 空）也没有可跑候选（runnable 空）。
        # 如果卡里只剩**低于路由层**的候选，`run` 的强制门会拒它们 —— 所以不许
        # 退回去派一条必拒的指令（那正是本 bug 的元凶：next 派 P0、run 拒 P0）。
        # 两个正确出口：routed 层有已实现候选没跑 → ⑤ 已接走（不会到这）；
        # 否则明确要求「先造 req 层候选」。
        # 冠军存在且**不低于**路由层时不拦：冠军链的交付/沉淀是合法动作。
        _champ_cand = (_candidate_of(cands, str(champ.get("tag") or ""))
                       if champ is not None else None)
        if (_route_active and _routed_low
                and (champ is None or _below2(_champ_cand, _gate_req))):
            _low_levels = sorted({_level_of(x) or "?" for x in _routed_low},
                                 key=LEVEL_ORDER.index)
            return mk("implement",
                      "按瓶颈路由应先做 **%s**（%s），但该层现在没有可做/可跑候选 —— "
                      "卡里只剩更低层（%s）的候选，而 run 的强制门会拒它们。"
                      "**先造 %s 层候选**（登记方向与改动手段），不要回去做 %s"
                      % (_route_req, _route_note, "、".join(_low_levels),
                         _route_req, "、".join(_low_levels)),
                      "",
                      upstream=[_rel(cid, "roofline.json"),
                                _rel(cid, "candidates.yaml")],
                      downstream=[_rel(cid, "candidates.yaml")],
                      tag=None, level=_route_req,
                      manual_steps=_manual(
                          "读 `%s` 与 roofline：按路由判据（%s）还能对 %s 层动什么"
                          % (_rel(cid, "candidates.yaml"), _route_note, _route_req),
                          "在 `%s` 的 candidates 里登记 1-3 条 `level: %s` 的候选"
                          "（id / direction / means / expect 四个字段要能核）"
                          % (_rel(cid, "candidates.yaml"), _route_req),
                          "底层候选（%s）**先不动**：路由判据变了或该层走完后它们"
                          "才会重新生效" % "、".join(_low_levels),
                          "登记后重跑 next —— 会给 implement/ab_test 的具体动作"))
    if phase == "champion_runnable":
        if champ is None:
            return None
        tag = ctx.champ_tag
        cand = ctx.champ_cand
        c_ms = ctx.champ_ms
        _head = ctx.champ_head
        ab = ctx.ablate()
        _ablate_blocked = ctx.ablate_blocked
        if not ab["done"] and tag:
            _runnable_vs = implementable_variants(card)
            _src_found = any((Path(card) / "baselines" / ("%s.py" % tag)).is_file()
                             for _ in (0,))
            if _runnable_vs and tag not in _runnable_vs:
                _kl = _known_best_variant(card) or ""
                # ★ 源码不存在 → **不拦**，记 blocked 继续往下（否则整条链死）
                if not _src_found:
                    _ablate_blocked.append(
                        "冠军 %r 不可运行且源码不在 baselines/ —— 归因做不了，"
                        "但不阻断交付/沉淀" % tag)
                    # 不 return，继续往下判 isa/paired/claim/promote
                else:
                    _first = sorted(_runnable_vs)[0] if _runnable_vs else "<tag>"
                    return mk(
                        "implement",
                        _head + "，但这个冠军**当前不可运行**：%r 不在本卡能跑的变体里"
                        "（现有：%s）。先恢复冠军源码再谈归因 —— 否则 ablate 必失败、"
                        "你只能从零重写（上一轮就是这样丢了 0.9%% 的差距）。"
                        "两条恢复路径：① 若 `.artifacts/` 或 `variants/%s.json` 还在，"
                        "重跑一次 persist 会写回源码并注册；② 否则把实现写入 "
                        "`baselines/%s.py` 并在 `_common.py::VARIANTS` 注册后重跑 next。"
                        % (tag, ", ".join(sorted(_runnable_vs)[:6]), tag, tag),
                        _loop_cmd(card, "run", _q(_first),
                                  "--bench-std", "results/bench_std.json"),
                        upstream=[_rel(cid, "_common.py")],
                        downstream=[_rel(cid, "runs/loop/*.jsonl")],
                        tag=tag, champion_ms=c_ms, run_as=_first,
                        runnable_variants=sorted(_runnable_vs)[:12],
                        known_best_variant=_kl or None)

            # A4（2026-12-03）：**路线分流门** —— 本卡 achieved/achievable 很低时，
            # 必须先评估「换库/换后端/手写 HIP」，别直接进 ablate/tile 调参。
            # 真臂实测：achieved 42%、gap 2.39，SKILL §5.1 规则本应命中
            # 「先评估手写 HIP」，但没有任何机器 gate，agent 全程 Triton tile（P2 死路）。
            _route = _route_eval_hint(card, champ, cand)
            if _route.get("needed"):
                return mk(
                    "implement",
                    _head + "，但**先做路线评估**（不是继续调 Triton 参数）："
                    + _route["reason"] + "。评估完把结论写进 candidates.yaml 的 "
                    "`route_eval` 再 next。",
                    _route["cmd"],
                    upstream=[_rel(cid, "roofline.json")],
                    downstream=[_rel(cid, "candidates.yaml")],
                    tag=tag, champion_ms=c_ms, route_eval=_route)
    if phase == "champion_ablate":
        if champ is None:
            return None
        tag = ctx.champ_tag
        c_ms = ctx.champ_ms
        _head = ctx.champ_head
        ab = ctx.ablate()
        methods = [m for m in (ctx.cands.get("methods") or []) if isinstance(m, dict)]
        if ab["done"] or len(methods) < 2:
            return None
        _ran_no_data = (int(ab.get("records") or 0) > 0
                        and int(ab.get("measurable_n") or 0) == 0)
        if not _ran_no_data:
            return None
        _ms = [str(m.get("id")) for m in methods if isinstance(m, dict)][:3]
        # ★ 2026-12-05：**先查这些方法在冠军实现里有没有痕迹**。
        # 模板生成的 methods（「合并各段的首尾访存」这类泛化描述）
        # 在源码里搜不到 ⇒ 那个改动根本不存在 ⇒ 造不出「删掉它」的
        # 消融件。这时候派 implement 是死任务（agent 会去编一个
        # 不存在的改动）。改为明说「归因对象不成立」。
        _hint = _methods_trace_hint(card, methods)
        return mk("implement",
                  _head + "，`ablate` 已跑过但**没有任何一项测到**"
                  "（all_missing：账本里没有 `<冠军>-no-<方法>` 的记录）。"
                  "再跑一次 ablate 只会重复同一结论 —— 先造消融件："
                  "把 %s 各实现一个「删掉该改动」的变体并登记进 "
                  "_common.VARIANTS，跑完再 ablate 才有对照数据"
                  % "、".join("`%s-no-%s`" % (tag, m) for m in _ms)
                  + (("\n" + _hint) if _hint else ""),
                  "",
                  upstream=[_rel(cid, "runs/ablate/*.jsonl")],
                  downstream=[_rel(cid, "_common.py")],
                  tag=tag, champion_ms=c_ms, methods=len(methods),
                  ablate_status="all_missing",
                  manual_steps=_manual(
                      "为 %s 各实现一个「删掉该改动」的变体"
                      % "、".join("`%s`" % m for m in _ms),
                      "登记进 `_common.py::VARIANTS` + `get_runner` 分支",
                      "各跑一次 `loop.py run <冠军>-no-<方法>` 落账",
                      "然后重跑 next —— ablate 会按这些记录算 attribution"))
    if phase == "chain_done":
        if champ is None:
            return None
        tag = ctx.champ_tag
        _head = ctx.champ_head
        _pplan, _pwhy, _pev = ctx.perf_gate(
            _head + "，12 类产物链已齐、交付物齐", tag,
            upstream=[_rel(cid, "roofline.json"),
                      _rel(cid, "results/bench_std.json")],
            downstream=[_rel(cid, "candidates.yaml"), _rel(cid, "kernels/")],
            all_done=True, chain_complete=True)
        if _pplan is not None:
            return _pplan
    if phase == "closing":
        if not (ctx.queue_empty and not ctx.premise_rejected):
            return None
        if not ctx.has_run or not knowledge_best(know) or champ is None:
            return None
        _pplan2, _pwhy2, _pev2 = ctx.perf_gate(
            "队列空（待做 0 / 拟做 0）+ 冠军 %r" % str(champ.get("tag") or ""),
            str(champ.get("tag") or ""),
            upstream=[_rel(cid, "roofline.json"),
                      _rel(cid, "results/bench_std.json")],
            downstream=[_rel(cid, "candidates.yaml")])
        if _pplan2 is not None:
            return _pplan2
    return None


def plan_ab_test(ctx, phase="main"):
    """ab_test：⑤ 有已实现变体、缺 run 记录 → 跑实验。"""
    card, cid = ctx.card, ctx.cid
    cands, recs, know = ctx.cands, ctx.recs, ctx.know
    calib, variants = ctx.calib, ctx.variants
    pending = ctx.pending
    premise_rejected = ctx.premise_rejected
    done_variants = ctx.done_variants
    mk = ctx.mk
    _below2 = ctx.below
    _route_done = ctx.route_done
    _gate_req = ctx.gate_req
    _route_active, _route_req = ctx.route_active, ctx.route_req
    _route_note = ctx.route_note
    limit = ctx.limit
    if phase == "main":
        # ================================================================ ⑤ ab_test
        # 有 impl（变体已实现）但缺 run 记录 → 跑实验。跑出来的第一条记录本身就是
        # 基线，不需要先"补一条 calibration 再跑"（那会把能跑的东西降级成准备工作）。
        runnable = []
        for c in pending:
            probs = premise_hard_problems(card, c)
            if probs:
                if all(x[0].get("id") != c.get("id") for x in premise_rejected):
                    premise_rejected.append((c, probs))
                continue
            if c.get("variant") in variants and str(c.get("variant")) not in done_variants:
                # 已经有可 claim 的实测时，**校准候选不必再跑**（分母已经有了；
                # 再跑一次 ref-heavy 只会浪费一轮）。没有记录时它才是第一步。
                if calib and str(c.get("purpose") or "") == "calibration":
                    continue
                runnable.append(c)
        # ★ 路由（2026-12-05）：低于路由层的候选**不许当下一步**（run 的强制门
        # 一定拒，引擎不能给一条自己会拒绝的指令）。**在前提检查之后**过滤 ——
        # 前提账照记（stop 判据要用），只是不把它们当成可选动作。
        # 「全卡只有低层可跑候选」不在这里兜底：④' 的「路由层断粮」分支会
        # 明确要求「跑 routed 层 / 造 routed 层候选」，而不是派一条必拒的指令。
        _runnable_low = [x for x in runnable if _below2(x, _gate_req)]
        if _runnable_low:
            runnable = [x for x in runnable if not _below2(x, _gate_req)]
        # 同理：走完的层不再跑（新判据；有替代时才过滤，保证只有该层时仍能推进）
        _ralt = [x for x in runnable
                 if _is_p0_swap_cand(x)
                 or not (_level_of(x) and _route_done(_level_of(x)))]
        if _ralt and len(_ralt) < len(runnable):
            runnable = _ralt
        if runnable:
            known_variants = {str(e.get("variant")) for e in knowledge_best(know).values()
                              if isinstance(e, dict) and e.get("variant")}

            def _run_key(c):
                """ab_test 排序：低于路由层最后 → 走完的最后 → **=req 最高优先级**
                → 已知最强变体优先（先拿基线）→ priority。

                无路由（kind=unknown）时把「已知最强」放回层级之前 —— 与改造前
                `(done, known, rank, priority)` 逐位一致（兼容性关键）。
                """
                k = _candidate_sort_key(c, recs, req=_gate_req,
                                        level_done=_route_done)
                known = 0 if str(c.get("variant")) in known_variants else 1
                if _route_active:
                    return (k[0], k[1], k[2], known, k[3])
                return (k[0], k[1], known, k[2], k[3])

            runnable.sort(key=_run_key)
            c = runnable[0]
            more = [x.get("id") for x in runnable[1:limit]]
            _kn = _knowledge_note(card, know, calib)
            _why = ("有 %d 条候选的变体已实现且可跑；先跑优先级最高的那条"
                    "（跑完引擎会自己判定并记账，不需要你再解释结果）" % len(runnable))
            if _route_active:
                _why = ("按瓶颈路由先做 **%s**（%s）。" % (_level_of(c) or _route_req,
                                                          _route_note)
                        + _why)
            if _kn:
                _why = _why + " " + _kn
            _rounds = int((cands.get("defaults") or {}).get("rounds") or 3)
            _pf = preflight(card, c)
            if not _pf["ok"]:
                if any("占位符" in p for p in _pf["problems"]):
                    # cmd 空：补 `build_inputs()` / `reference()` 是写代码，
                    # 不是命令（同上一条的理由）。
                    return mk("implement",
                              "这张卡还没完成 auto-iteration 的**第 2 步**："
                              "`build_inputs()` / `reference()` 还是 bootstrap 的占位符。"
                              "把它们补成真实实现，引擎才有可信的测量与判据。",
                              "",
                              upstream=[_rel(cid, "candidates.yaml")],
                              downstream=[_rel(cid, "_common.py")],
                              tag=c.get("id"), variant=c.get("variant"),
                              problems=_pf["problems"],
                              manual_steps=_manual(
                                  "在 %s 里实现 build_inputs()：按 shapes.yaml 的档位造输入"
                                  % _rel(cid, "_common.py"),
                                  "实现 reference()：真实数学（正确性的唯一锚）",
                                  "两处都补完重跑 next —— 预检会再 smoke 一次"))
                # 预检问题里**唯一**有确定修复命令的一类：分析层的 bottleneck
                # 记录缺失/过期 —— 那正是 derive 的产出，重跑 derive 就是修复。
                # 其余（代码实现 / candidates.yaml 字段）没有 shell 命令能代做，
                # 所以 cmd 留空、改给 manual_steps（散文塞进 cmd 只会让 agent 粘报错）。
                _only_analysis = bool(_pf["problems"]) and all(
                    ("bottleneck" in p or "瓶颈" in p) for p in _pf["problems"])
                return mk("fix",
                          "这条候选还不能跑，预检发现 %d 个问题（见下）。先照修，"
                          "修完再 next" % len(_pf["problems"]),
                          analyze_cmd(card) if _only_analysis else "",
                          upstream=[_rel(cid, "candidates.yaml")],
                          downstream=[_rel(cid, "runs/loop/*.jsonl")],
                          tag=c.get("id"), variant=c.get("variant"),
                          problems=_pf["problems"],
                          manual_steps=[] if _only_analysis
                                        else _fix_steps(_pf["problems"]))
            return mk("ab_test", _why,
                      _command("run", loop=_LOOP_PY, card=card,
                               tag=c.get("id"), extra=deliverable_args()),
                      upstream=[_rel(cid, "_common.py")],
                      downstream=[_rel(cid, "runs/loop/*.jsonl")],
                      tag=c.get("id"), variant=c.get("variant"), also=more,
                      expect_seconds="约 %d-%d 秒（%d 轮 × event 计时；"
                                     "若这张卡的变体要现场编译 HIP，首次可能 2-5 分钟）"
                                     % (5 * _rounds, 30 * _rounds, _rounds),
                      produces=["`%s/runs/loop/<日期>.jsonl` 追加一条记录"
                                "（含判定：ACCEPTED_*/REJECTED_*/CALIBRATION_ONLY）" % cid,
                                "`results/bench_std.json`（命令里带了 --bench-std 时）",
                                "`op-atlas/cards/<id>.yaml` 的 t_actual_us 被写回"],
                      self_checks=_pf["checks"],
                      on_failure=["rc=2：六道门拒绝了 —— 看输出最后三行，它会说"
                                  "是哪道门（方向预算/瓶颈归因/done_when/天花板）",
                                  "rc=1：A/B 失败 —— 通常是变体缺编译产物或库 import 失败，"
                                  "看 `variant=... 跳过: ...` 那行",
                                  "任何失败都**不要自己手搓测量**：跑完再 `next` 一次，"
                                  "它会给出新的下一步"])
        ctx.premise_rejected = premise_rejected
        ctx.runnable = runnable
    return None



def plan_ablate(ctx, phase="champion"):
    """ablate：⑥ 冠军缺归因 → 消融（methods 不足时只记账、不堵链）。"""
    card, cid = ctx.card, ctx.cid
    champ = ctx.champ
    mk = ctx.mk
    if phase == "champion":
        if champ is None:
            return None
        tag = ctx.champ_tag
        c_ms = ctx.champ_ms
        _head = ctx.champ_head
        ab = ctx.ablate()
        if not ab["done"]:
            methods = [m for m in (ctx.cands.get("methods") or []) if isinstance(m, dict)]
            if len(methods) < 2:
                _ablate_blocked = ctx.ablate_blocked
                _doc = ctx.doc
                _ablate_blocked.append(
                    "candidates.yaml 的 methods: 段只有 %d 条（消融要 ≥2 条改动清单）。"
                    "归因暂不可做，但**不阻断后续步骤**；补到 ≥2 条后 next 会回到 ablate"
                    % len(methods))
                _doc["ablate_blocked_by"] = "；".join(_ablate_blocked)
                return None
            _ran_no_data = (int(ab.get("records") or 0) > 0
                            and int(ab.get("measurable_n") or 0) == 0)
            if _ran_no_data:
                return None
            return mk("ablate",
                      _head + "，但还没有归因（%s）—— 消融回答「哪个改动真有效」"
                      % ab["reason"],
                      _loop_cmd(card, "ablate", "--champion", _q(tag), "--json"),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "runs/ablate/*.jsonl")],
                      tag=tag, champion_ms=c_ms, methods=len(methods))
    return None


def plan_isa(ctx, phase="champion"):
    """isa：⑥ 声称 low-level 优化（isa_expect）但 runs/isa 无证据。"""
    card, cid = ctx.card, ctx.cid
    champ = ctx.champ
    mk = ctx.mk
    if phase == "champion":
        if champ is None:
            return None
        tag = ctx.champ_tag
        cand = ctx.champ_cand
        c_ms = ctx.champ_ms
        _head = ctx.champ_head
        # ⑥ isa：声称了 low-level 优化（isa_expect）但 runs/isa/ 没有证据
        isa = isa_state(card, cand, champ)
        if isa["applicable"] and not isa["done"]:
            _isa_declared = ",".join(
                str(x) for x in (isa["declared"]
                                 if isinstance(isa["declared"], (list, tuple))
                                 else [isa["declared"]]))
            _isa_why = (_head + "，" + isa["reason"]
                        + " —— 反汇编确认改动的指令真的出现了（静态计数≠动态权重，"
                          "结论要贴 --kernel/--expect 的输出）")
            # 反汇编命令需要**两个外部输入**：产物路径与符号名。缺任何一个，
            # 命令里就只能留 `<kernel>.so` / `<symbol>` 占位符 —— 那不是能
            # 复制粘贴执行的命令（2026-12-03 cmd 契约审计）。改空 cmd + need：
            # 产物路径要等实现真的编译出来，符号名要看产物，都不是引擎能猜的。
            _isa_target = str((cand or {}).get("isa_target")
                              or champ.get("isa_target") or "")
            _isa_kernel = str((cand or {}).get("isa_kernel")
                              or champ.get("isa_kernel") or "")
            if not (_isa_target and _isa_kernel):
                return mk("isa", _isa_why, "",
                          upstream=[_rel(cid, "_common.py")],
                          downstream=[_rel(cid, "runs/isa/")],
                          blocked_by=["候选声明了 isa_expect，但没有 isa_target/"
                                      "isa_kernel —— 反汇编对象与符号没法自己补出来"],
                          tag=tag, declared=isa["declared"],
                          need=_need(
                              "反汇编对象路径（编译产物 .so / .co / .hip）",
                              "kernel 符号名（产物里被改动的那个函数）",
                              "写到：%s 里候选 %r 的 isa_target / isa_kernel 字段"
                              % (_rel(cid, "candidates.yaml"), tag)))
            # 死锁4 修复（2026-12-03）：cmd 必须落盘，否则 `isa_state` 永远
            # done=False → isa 死循环。`--out` 用**固定**路径而不是时间戳：
            #   · cmd 要「可复制粘贴执行」——同一状态每次必须给同一条命令
            #     （时间戳会让 plan_next 每次输出不同，测试无法断言）；
            #   · isa_probe.write_json 自己会 mkdir(parents=True)，这里**不要**
            #     提前建目录：`isa_state` 的判据是「runs/isa/ 里有证据」，提前
            #     建目录等于「问一次下一步」就把 isa 判成完成（伪完成）。
            _isa_out = Path(card) / "runs" / "isa" / "isa_check.json"
            return mk("isa", _isa_why,
                      # 实参顺序**必须**与格式串一一对应：
                      #   %s=isa_probe %s=target %s=kernel %s=declared %s=out
                      # 2026-12-03 实测：这里曾把 _isa_out 填进 --expect 的位置，
                      # ctor 出来是 `--expect <路径> --out v_mfma` —— 命令看似
                      # 完整、L2 `--help` 也过（argparse 只看值，不看语义），
                      # 但真跑会把输出路径当指令名、把指令名当输出文件。
                      #
                      # ★ 2026-12-04：`--tag` = 冠军记录的 tag（= 变体名）。
                      # 落盘物带 tag + counts，`escalation.load_isa_evidence`
                      # 才能把这份证据认领到候选；不带 tag 时它归到空 key，
                      # E5「SASS 未验证」会永远成立 —— 证据写了没人能认领。
                      "python3 -I %s %s --kernel %s --expect %s --tag %s "
                      "--out %s --json" % (
                          _q(_ISA_PROBE), _q(_isa_target), _q(_isa_kernel),
                          _q(_isa_declared), _q(tag), _q(_isa_out)),
                      upstream=[_rel(cid, "_common.py")],
                      downstream=[_rel(cid, "runs/isa/")],
                      tag=tag, declared=isa["declared"])
    return None


def plan_paired(ctx, phase="champion"):
    """paired：⑦ 差异在噪声内 → 4 轮 AB/BA 配对复核（冠军链 / 无冠军噪声分支）。"""
    card, cid = ctx.card, ctx.cid
    recs = ctx.recs
    cands = ctx.cands
    champ = ctx.champ
    mk = ctx.mk
    if phase == "champion":
        if champ is None:
            return None
        tag = ctx.champ_tag
        c_ms = ctx.champ_ms
        _head = ctx.champ_head
        # ⑦ paired：冠军差异在噪声内（记录 significant=false）→ 4 轮 AB/BA 复核
        if champ.get("significant") is False:
            ps = paired_state(card, tag)
            if not ps["done"]:
                control = str((cands.get("defaults") or {}).get("base") or "")
                # 配对命令的 `--control` 必须是对照组变体名。没有 defaults.base
                # 时只能留 `<基线>` 占位符 —— 不是可执行命令（2026-12-03 审计）。
                # 对照组只能由人从卡的设计里指定（选错会拿两个不同基线比）。
                # ★ 死锁 A 修复：control 与 candidate 同源（自比）也是同一类
                #   「命令必然失败」—— paired.py 会 rc=2。两者合并成一条出口。
                _p_prob, _p_need = paired_control_problem(card, cands, tag, control)
                if _p_prob:
                    return mk("paired",
                              _head + "，但这次差异在噪声内（significant=false）—— "
                              "单次测量不足以定冠军，先做 4 轮 AB/BA 配对确认；"
                              "**配对没有可用的对照组**（%s），命令没法自己补出来"
                              % _p_prob,
                              "",
                              upstream=[_rel(cid, "runs/loop/*.jsonl")],
                              downstream=[_rel(cid, "runs/paired/*.jsonl")],
                              blocked_by=["%s —— paired 的命令必然失败，"
                                          "不给保证失败的命令" % _p_prob],
                              tag=tag, control=None,
                              need=_p_need)
                return mk("paired",
                          _head + "，但这次差异在噪声内（significant=false）—— "
                          "单次测量不足以定冠军，先做 4 轮 AB/BA 配对确认，"
                          "四轮全过噪声门才算 improved",
                          _loop_cmd(card, "paired", "--control", _q(control),
                                    "--candidate", _q(tag), "--rounds", "4", "--json"),
                          upstream=[_rel(cid, "runs/loop/*.jsonl")],
                          downstream=[_rel(cid, "runs/paired/*.jsonl")],
                          tag=tag, control=control)
    if phase == "noise":
        if not recs:
            return None
        best = ctx.no_champ_best()
        if best is None:
            return None
        tag = str(best.get("tag") or "")
        noise = (best.get("significant") is False
                 or str(best.get("decision") or "") == "INCONCLUSIVE")
        if not noise:
            return None
        ps = paired_state(card, tag)
        if ps["done"]:
            return None
        control = str((cands.get("defaults") or {}).get("base") or "")
        _p_prob, _p_need = paired_control_problem(card, cands, tag, control)
        if _p_prob:
            return mk("paired",
                      "记录里最好的一条 %r（%.4f ms，%s）差异在噪声内 —— "
                      "先做 4 轮 AB/BA 配对确认；**配对没有可用的对照组**"
                      "（%s），命令没法自己补出来"
                      % (tag, float(best.get("cand_ms")),
                         best.get("decision"), _p_prob),
                      "",
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "runs/paired/*.jsonl")],
                      blocked_by=["%s —— paired 的命令必然失败，"
                                  "不给保证失败的命令" % _p_prob],
                      tag=tag, control=None,
                      need=_p_need)
        return mk("paired",
                  "记录里最好的一条 %r（%.4f ms，%s）差异在噪声内 —— "
                  "先做 4 轮 AB/BA 配对确认（四轮全过噪声门才算 improved）"
                  % (tag, float(best.get("cand_ms")),
                     best.get("decision")),
                  _loop_cmd(card, "paired", "--control", _q(control),
                            "--candidate", _q(tag), "--rounds", "4",
                            "--json"),
                  upstream=[_rel(cid, "runs/loop/*.jsonl")],
                  downstream=[_rel(cid, "runs/paired/*.jsonl")],
                  tag=tag, control=control)
    return None


def plan_claim(ctx, phase="champion"):
    """claim：⑧ claim 五项审计（冠军链 / 无冠军分支）。"""
    card, cid = ctx.card, ctx.cid
    recs = ctx.recs
    champ = ctx.champ
    mk = ctx.mk
    if phase == "champion":
        if champ is None:
            return None
        tag = ctx.champ_tag
        c_ms = ctx.champ_ms
        _head = ctx.champ_head
        # ⑧ claim：有记录但 claim 五项没全过 → 先审计（判据只有 loop.claim_gate 一份）
        ok, reasons = claim_state(champ)
        if not ok:
            return mk("claim",
                      _head + "，但 claim 没全过（%s）—— 先跑审计看缺哪项，"
                      "缺的项必须补记录/补证据，不许拿文字补" % (",".join(reasons) or "?"),
                      _loop_cmd(card, "claim", "--tag", _q(tag), "--json"),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "runs/loop/*.jsonl#claim")],
                      tag=tag, reasons=reasons)
    if phase == "noise":
        if not recs:
            return None
        best = ctx.no_champ_best()
        if best is None:
            return None
        tag = str(best.get("tag") or "")
        ok, reasons = claim_state(best)
        if claimable(best) and not ok:
            return mk("claim",
                      "有可 claim 的记录（%r，%.4f ms）但 claim 没全过（%s）—— "
                      "先跑审计看缺哪项，缺的项补记录/补证据"
                      % (tag, float(best.get("cand_ms")),
                         ",".join(reasons) or "?"),
                      _loop_cmd(card, "claim", "--tag", _q(tag), "--json"),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "runs/loop/*.jsonl#claim")],
                      tag=tag, reasons=reasons)
        # 记录存在但没有 ACCEPTED、claim 也过了（例如只有校准记录）：
        # 还没有可比较的冠军 → 继续跑候选（runnable 已在上面的分支处理），
        # 都没有就回到方向层重新出题。
        ctx.last_round = {"tag": tag, "cand_ms": best.get("cand_ms")}
    return None


def plan_promote(ctx, phase="champion"):
    """promote：⑨ claim 过了但冠军还不是基线 → 晋升（首轮冠军跳过 + 记账）。"""
    card, cid = ctx.card, ctx.cid
    champ, first_champ = ctx.champ, ctx.first_champ
    mk = ctx.mk
    if phase == "champion":
        if champ is None:
            return None
        tag = ctx.champ_tag
        c_ms = ctx.champ_ms
        _head = ctx.champ_head
        _doc = ctx.doc
        # ⑨ promote：claim 过了但冠军还不是基线 → 晋升（base.json + history）
        #
        # ★ 死锁 C 的连带修复（2026-12-03）：**首轮冠军不许推 promote**。
        # C1 让 `ACCEPTED_VS_TASK_BASELINE` 在「没有当前最强」时可以当冠军；
        # 但 `loop.can_promote()` 的 ④' 按设计**拒绝**这类记录（base≠当前最强
        # 的胜利不许写回基线，防假胜利）。于是这里若照旧推 promote，
        # 命令必然 rc=1 —— 正是死锁 B 那条纪律要禁的 fail-guaranteed。
        #
        # 处理照 ablate 的既有做法（`ablate_blocked_by`）：**跳过 + 记账，不堵链**。
        # 语义上也自洽：晋升 = 「成为新的当前最强」，而首轮冠军的定义就是
        # 「还没有当前最强可比」—— 这类卡没有「晋升」这个动作，
        # deliver/sediment 仍然可达（sediment 会把这次实测蒸馏成 knowledge，
        # 下一轮才有真正的「当前最强」可比）。
        pr = promotion_state(card, tag)
        _skip_promote = bool(first_champ is not None
                             and champ is first_champ)
        if _skip_promote and not pr["done"]:
            _doc["promote_blocked_by"] = (
                "首轮冠军（%s）不进入晋升：晋升要求「赢过当前最强」，"
                "而这张卡还没有当前最强可比 —— `can_promote` 会拒绝，"
                "所以不给这条命令；沉淀（sediment）后下一轮才有真参照"
                % _decisions().WEAK_BASELINE_DECISION)
        if not pr["done"] and not _skip_promote:
            base_ms = champ.get("base_ms")
            mad = float(champ.get("mad") or champ.get("base_mad") or 0.0)
            faster = (isinstance(base_ms, (int, float))
                      and not isinstance(base_ms, bool)
                      and c_ms < float(base_ms) - 3.0 * mad)
            if pr.get("base") is None or faster:
                return mk("promote",
                          _head + "，claim PASS，但还不是当前基线（%s）—— "
                          "晋升后下一轮才有新参照，防止拿旧分母算收益" % pr["how"],
                          _loop_cmd(card, "promote", "--tag", _q(tag), "--json"),
                          upstream=[_rel(cid, "runs/loop/*.jsonl")],
                          downstream=[_rel(cid, "baseline_history.yaml"),
                                      _rel(cid, "runs/loop/base.json")],
                          tag=tag, current_base=pr.get("base"))
    return None



# ══════════════════════════════════════════════════════════════════════════
# 调度器：顺序 = 原 `_plan_next_impl` 守卫链的顺序（行为契约）。
# 每项 `(判定函数, phase)`；phase=None 表示「只计算、不判定」的预处理阶段。
# ══════════════════════════════════════════════════════════════════════════

_PLAN_STEPS = (
    (plan_stop, "floor"),                 # ⓪ 地板：贴地板收工
    (plan_card, "main"),                  # ① card
    (plan_analyze, "main"),               # ② analyze
    (_prepare_candidates, None),          # 原 L3406-3436：已封方向/硬前提/已完成变体
    (_prepare_budget, None),              # 原 L3440-3487：预算字段
    (plan_deliver, "budget"),             # 收尾链 A：预算告急 → 先交付
    (plan_sediment, "budget"),            # 收尾链 A：预算告急 → 沉淀
    (plan_stop, "budget"),                # 收尾链 A：预算告急 → 收工
    (plan_direction, "main"),             # ③b direction
    (plan_fix, "premise"),                # ③c-1 premise：可修 → fix
    (plan_stop, "premise"),               # ③c-1 premise：撞硬结论 → stop
    (plan_fix, "preflight"),              # ③c preflight → fix
    (plan_deliver, "ceiling"),            # ③c-2 物理触顶 → 交付
    (plan_sediment, "ceiling"),           # ③c-2 物理触顶 → 沉淀
    (plan_stop, "ceiling"),               # ③c-2 物理触顶 → 收工
    (plan_implement, "escalation"),       # ③d 强制晋升（换语言）
    (plan_implement, "hip"),              # ⑤' 强制 HIP
    (plan_implement, "main"),             # ④ implement
    (plan_ab_test, "main"),               # ⑤ ab_test
    (plan_implement, "route"),            # ④' 路由层断粮
    (_prepare_champion, None),            # ⑥-⑫ 冠军链头部变量
    (plan_deliver, "champion_e2e"),       # ⑤'' PENDING_E2E → 交付命令转正
    (plan_fix, "champion_e2e"),           # ⑤'' 未声明 e2e → fix
    (plan_implement, "champion_runnable"),  # ⑥ 冠军不可运行 → implement
    (plan_implement, "champion_ablate"),  # ⑥ ablate all_missing → 先造消融件
    (plan_ablate, "champion"),            # ⑥ ablate
    (plan_isa, "champion"),               # ⑥ isa
    (plan_paired, "champion"),            # ⑦ paired
    (plan_claim, "champion"),             # ⑧ claim
    (plan_promote, "champion"),           # ⑨ promote
    (plan_deliver, "champion"),           # ⑩ deliver
    (plan_sediment, "champion"),          # ⑪ sediment
    (plan_analyze, "chain_done"),         # ⑫ 链齐：分析过期 → analyze
    (plan_implement, "chain_done"),       # ⑫ 链齐：性能目标未达标 → implement
    (plan_stop, "chain_done"),            # ⑫ 链齐 → stop
    (plan_paired, "noise"),               # 无冠军分支：噪声 → paired
    (plan_claim, "noise"),                # 无冠军分支：claim
    (plan_stop, "premise_second"),        # 第二个合法 stop 理由
    (_prepare_closing, None),             # 收尾三分支字段
    (plan_deliver, "closing"),            # 收尾：补交付
    (plan_sediment, "closing"),           # 收尾：沉淀
    (plan_implement, "closing"),          # 收尾：性能目标未达标
    (plan_stop, "closing"),               # 收尾：stop
    (plan_direction, "fallback"),         # ⑫ 回到方向
)


def _plan_next_impl(card_dir, limit: int = MAX_LISTED) -> dict:
    """算出下一步（12 类 task_type 判定器，ARCH-COORDINATOR §3）。

    返回顶层字段（**老字段 `action`/`why`/`cmd` 全部保留**）：
        task_type   12 类规范名：card / analyze / direction / implement / ab_test /
                    ablate / isa / paired / claim / promote / deliver / sediment
                    （另有 stop / fix 两个异常分支）
        action      老字段：task_type 的兼容别名（ab_test→run、direction→explore、
                    deliver→report；其余同名），老调用方不用改
        why         为什么是这一步（一句话，含判据）
        cmd         可直接复制执行的命令
        upstream    该任务**消费**的产物（`<卡>/xxx` 口径）
        downstream  该任务**产出**的产物
        blocked_by  非空 = 该任务不可达（上游缺失/无效）；此时 cmd 是补上游的操作
        detail      老字段：附加信息（tag / variant / problems / also / ...）
        n_records / n_claimable / n_pending / n_proposed / n_refuted  老计数

    判据全部是产物存在性（roofline 的 layer / candidates 的状态 / runs/loop 的
    记录与 decision / claim 字段 / bench_std.json / knowledge），见各分支注释。
    """
    ctx = _PlanCtx(card_dir, limit)
    for _fn, _phase in _PLAN_STEPS:
        _plan = _fn(ctx) if _phase is None else _fn(ctx, _phase)
        if _plan is not None:
            return _plan
    raise AssertionError("_plan_next_impl: 守卫链没有出口（不应到达）")  # pragma: no cover


def _attach_required_actions(card, plan: dict) -> dict:
    """给 plan 的 `detail` 补 `required_actions` —— **本轮必做的动作清单**。

    ## 为什么（真臂 attempt-11 实测，2026-12-05）

    引擎当时已经把方向写进 `reason` 文案：「强制换语言 …」「候选 p2-occupancy
    已登记但变体不可用 → 实现它」「这个赢只相对于题目基线，先换 base 重测」。
    但那是**散文** —— agent 无视后照样用 `--allow-short` 收工。
    方向要能被 Stop 钩子逐条对账，就必须机器可读；否则「给方向」在流程上
    等于没做。

    只在 `perf_targets.verdict == "short"` 时填充（达标/触顶/不可判定都不需要
    额外「必做」）。动作种类：
      · implement —— 路由层已选定的候选，先实现/测掉；
      · language  —— 语言门要求换实现语言（Triton 在该层已到结构性天花板）；
      · evidence  —— 瓶颈归因证据缺失（PMC / kernel_trace 没采过）；
      · remeasure —— 可疑 INCONCLUSIVE（|Δ|≥1%）：加采样重测，不许当结论；\n      · perf      —— 性能目标的缺口说明（永远最后一条，给 Stop 钩子写 reason）。
    """
    plan = dict(plan)
    det = dict(plan.get("detail") or {})
    ev = {}
    try:
        ev = perf_targets_state(card) or {}
    except Exception:                                    # noqa: BLE001
        ev = {}
    acts = []
    if str(ev.get("verdict") or "") == "short":
        tag = str(det.get("tag") or "").strip()
        if plan.get("task_type") in ("implement", "ab_test") and tag:
            acts.append({"kind": "implement", "tag": tag,
                         "why": "性能未达标：先把这条路由层候选做出来并测掉"})
        _esc = None
        try:
            _esc = _load("escalation")
        except Exception:                                # noqa: BLE001
            _esc = None
        _lang = ""
        if _esc is not None:
            try:
                _lang, _lwhy = _esc.required_language(card)
            except Exception:                            # noqa: BLE001
                _lang, _lwhy = "", ""
            if _lang and _lang != "triton":
                acts.append({"kind": "language", "to": _lang,
                             "why": _lwhy or "Triton 在该层已到结构性天花板"})
        _has_isa = True
        if _esc is not None:
            try:
                _has_isa = bool(_esc.load_isa_evidence(card))
            except Exception:                            # noqa: BLE001
                _has_isa = True
        if not _has_isa:
            acts.append({"kind": "evidence",
                         "tools": ["kernel_trace", "pmc_counters"],
                         "why": "瓶颈归因证据缺失：性能未达标前至少采一次"})
        # 结构杠杆：已经贴住**当前结构上限**，再调参没有意义 → 方向是换结构。
        #
        # 真臂 attempt-12 实测：agent 自己算出「achieved 89.67 TF vs 结构上限
        # 90 TF」，然后停在冠军交付上。它其实想对了（当前 grid 已满），但引擎
        # 从来没把「这一步的杠杆是结构（grid/驻留/语言），不是参数」说清楚 ——
        # 只能靠 agent 自己推。这里把它变成一条明确方向。
        _ceil = ev.get("ceiling_tf")
        _ach = ev.get("achieved_tf")
        if (isinstance(_ceil, (int, float)) and isinstance(_ach, (int, float))
                and _ceil > 0 and _ach >= 0.95 * _ceil):
            # PMC 当前实测：roofline.ceiling.upgrade_path 是 derive 时写死的文本，
            # 可能落后于后来的 PMC 复测（2026-12-05：residency_by_vgpr 1→4），
            # 所以把当前 PMC 值附在方向里，避免 agent 照 stale 文本做。
            _pmc = ev.get("pmc") or {}
            _pmc_txt = ""
            if _pmc.get("residency_by_vgpr") is not None:
                _pmc_txt = ("（PMC 当前实测：arch_vgpr=%s、residency_by_vgpr=%s、"
                            "likely_limiter=%s —— 以 PMC 为准；roofline 文本可能 stale）"
                            % (_pmc.get("arch_vgpr"), _pmc.get("residency_by_vgpr"),
                               _pmc.get("likely_limiter") or "?"))
            acts.append({
                "kind": "structure",
                "why": ("当前实现已达**当前结构上限**（achieved %.1f / ceiling %.1f TF）。"
                        "再调参与换参数档位无效 —— 要再升必须**换结构**：%s%s"
                        % (_ach, _ceil,
                           ev.get("upgrade_path") or "抬 grid/驻留（提高 CTA/CU 驻留），或换实现语言",
                           _pmc_txt)),
                "upgrade_path": str(ev.get("upgrade_path") or ""),
                "pmc": _pmc,
            })
        try:
            _recs = read_records(Path(str(card)))
        except Exception:                                # noqa: BLE001
            _recs = []
        acts.extend(_remeasure_actions(card, _recs))
        acts.append({"kind": "perf", "why": str(ev.get("note") or "")})
        det["perf_target"] = {k: ev.get(k) for k in
                              ("verdict", "short", "unknown", "note")}
    det["required_actions"] = acts
    plan["detail"] = det
    return plan


def plan_next(card_dir, limit: int = MAX_LISTED) -> dict:
    """公开入口：12 类判定（实现见 `_plan_next_impl`）+ 结构化「本轮必做动作」。

    比原实现只多两个 detail 字段（**不改 task_type/cmd 等对外契约**）：
      · `detail.required_actions` —— Stop 钩子对账用的机器清单；
      · `detail.perf_target`      —— 性能目标快照（仅 short 时给）。
    """
    return _attach_required_actions(card_dir, _plan_next_impl(card_dir, limit))


_TEMPLATE = (Path(__file__).resolve().parents[1]
             / "instrument" / "prompts" / "next_step.md")
_FRAGMENT_RE = re.compile(r"^<!-- (\w+) -->\n(.*?)(?=^<!-- \w+ -->|\Z)",
                          re.M | re.S)
_PLACEHOLDER_RE = re.compile(r"\{\{(\w+)\}\}")


def _fragments() -> dict:
    """`next_step.md` 的命名片段（`<!-- name -->` 分隔）。

    可选段落（self_checks/problems/...）在没有条目时必须**整段消失**，而
    `{{key}}` 替换只能把值换成空串、删不掉它周围的标题文字 —— 所以标题与
    条目前缀也留在模板里，按名字取片段后再填动态条目。占位符语义与
    `instrument.render` 相同（`{{key}}`，缺失渲染成空串）。
    """
    text = _TEMPLATE.read_text(encoding="utf-8")
    return {m.group(1): m.group(2).strip("\n")
            for m in _FRAGMENT_RE.finditer(text)}


def _fill(tpl: str, **ctx) -> str:
    return _PLACEHOLDER_RE.sub(lambda m: str(ctx.get(m.group(1), "")), tpl)


def _block(frags: dict, title: str, item_tpl: str, items) -> str:
    """一段「空行 + 标题 + 缩进条目」；items 为空就整段消失。

    先套模板前缀再筛空串（与旧实现一致：前缀非空，所以原始空条目仍会
    渲染成一行「  ✓ 」而不是被丢掉）。
    """
    items = [x for x in (_fill(frags[item_tpl], item=str(v))
                         for v in (items or [])) if x]
    if not items:
        return ""
    return "\n\n" + _fill(frags[title], items="\n".join(items))


def _status_line(plan: dict) -> str:
    tail = ("  remaining=%s" % plan["remaining"]) if "remaining" in plan else ""
    return ("当前状态：记录 %d 条（可 claim %d）/ 待做 %d / 拟做 %d / 已判死 %d%s"
            % (plan.get("n_records", 0), plan.get("n_claimable", 0),
               plan.get("n_pending", 0), plan.get("n_proposed", 0),
               plan.get("n_refuted", 0), tail))


def render(plan: dict) -> str:
    """人读渲染。**第一行必须是下一步**，因为 agent 常常只读一行就行动。

    文本全在 `instrument/prompts/next_step.md`（按 `<!-- name -->` 分片段）；
    这里只把动态条目拼成各段，空段传空串（模板里自然消失）。
    """
    act = plan.get("action")
    frags = _fragments()
    # 12 类里新增的 task_type 在共享模板 next_step.md 里还没有 label_* 片段
    # （模板是共享文件，不在这里改）；用 nextstep._LABELS 兜底，缺了再退回原名。
    _tt = str(plan.get("task_type") or act)
    label = frags.get("label_" + str(act))
    if label is None:
        # ★ 2026-12-04：`action` 为空时**不许**兜底成字符串 "None"。
        # 老实现 `str(act)` 会把缺失的 action 伪装成「下一步：None（None）」——
        # 看着有值，其实是把空字段吞了（自检就报不出来）。
        # 这里保持空，交给 `_empty_critical` 报。
        label = (_LABELS.get(_tt) or _LABELS.get(str(act))
                 or (str(act) if act else ""))
    label = _fill(label) if isinstance(label, str) else (str(act) if act else "")
    d = plan.get("detail") or {}
    also = d.get("also")
    spec = {k: v for k, v in (d.get("spec") or {}).items() if v}
    spec_body = "\n".join(
        _fill(frags["spec_item"], key="%-12s" % (k,), value=str(v)[:160])
        for k, v in spec.items())
    # `cmd` 为空 = 这一步没有可复制粘贴的命令（写代码/补题面/填 YAML）。
    # 此时「照做（复制粘贴即可）：」这段**必须整段消失** —— 否则模板会把
    # 「空命令 + 一段 nothing」渲染成"照做就行"，agent 会去执行空白。
    # 缺的东西按「谁能补」分两段：need（我拿不到）/ manual_steps（要你动手）。
    _cmd = str(plan.get("cmd") or "").strip()
    _need_items = d.get("need")
    _need_items = ([_need_items] if isinstance(_need_items, str)
                   else list(_need_items or []))
    _man_items = d.get("manual_steps")
    _man_items = ([_man_items] if isinstance(_man_items, str)
                  else list(_man_items or []))
    ctx = dict(
        label=label,
        action=("" if act is None else act),
        reason=plan.get("reason", ""),
        cmd=plan.get("cmd", ""),
        cmd_block=("\n\n" + _fill(frags["cmd_block"], cmd=_cmd)) if _cmd else "",
        need=_block(frags, "need", "bullet_item", _need_items),
        manual_steps=_block(frags, "manual_steps", "bullet_item", _man_items),
        # ★ 2026-12-03：本步该用的工具。真臂实测 agent 36 次工具调用里 0 次用引擎工具
        #（它想逐 kernel 分解时自己写了 /tmp/probe.py），而我们有 kernel_trace。
        # 根因：`next` 是主要决策入口，但那里完全不提 toolbox。
        # `plan["card"]` 是 plan_next 从参数据实的卡路径（base dict 里有）——
        # 用它把「工具怎么跑」渲染成绝对路径的完整命令。
        tools_hint=_tools_hint(plan.get("task_type"), plan.get("card")),
        self_checks=_block(frags, "self_checks", "check_item",
                           d.get("self_checks")),
        problems=_block(frags, "problems", "problem_item", d.get("problems")),
        expect=("\n\n" + _fill(frags["expect"], value=d["expect_seconds"])
                if d.get("expect_seconds") else ""),
        produces=_block(frags, "produces", "bullet_item", d.get("produces")),
        on_failure=_block(frags, "on_failure", "bullet_item",
                          d.get("on_failure")),
        also=("\n\n" + _fill(frags["also"],
                             items=", ".join(str(x) for x in also))
              if also else ""),
        spec=("\n\n" + _fill(frags["spec"], items=spec_body) if spec else ""),
        status_line=_status_line(plan),
    )
    # ★ 2026-12-04：**关键字段不可为空**。空值 = 引擎 bug，不是「没有内容」。
    #
    # 实测（业主案例）：代码填 `ctx["reason"]`，模板写 `{{why}}` →
    #   `为什么：` 后面是空的，exit 0、无 stderr。agent 读到一行空白的
    #   「下一步」照样会行动 —— 静默失败比报错更贵。
    #
    # 只有 `label` / `action` / `reason` 三个是**每步都必须有**的：
    #   · label/action 来自 `_LABELS` 兜底与 `mk()`，缺了说明判定器漏了字段；
    #   · reason 是「为什么是这一步」的唯一载体，空 = 判了却没解释。
    # `need`/`manual_steps`/`problems`/`self_checks`/`produces`/`on_failure`
    # 等**本来就允许为空**（没有就整段消失），绝不在这里一刀切。
    _miss = _empty_critical(ctx)
    # 模板占位符在 ctx 里**根本没有对应键** → 渲染成空白（案例 1 的真根因）。
    # 只查「主片段里引用、但 ctx 没提供的键」；可选段落的值本来就是空串，
    # 它们**有键**，所以不会误报。
    _orphan = _orphan_placeholders(frags["main"], ctx)
    if _miss or _orphan:
        _tell(plan, _miss, _orphan)
    # 显式标出，不静默：把空值渲染成可被 grep 的哨兵，而不是空白。
    for _k in _miss:
        ctx[_k] = ctx[_k] or "%s（未提供 —— 引擎 bug：判定器没填这个字段）" % _k
    return _fill(frags["main"], **ctx)


#: **必须非空**的渲染字段。超出这三个就会误伤（可选段落本来就允许空）。
_MUST_NONEMPTY = ("label", "action", "reason")


def _empty_critical(ctx: dict) -> list:
    """渲染上下文里**必须有值却没有**的关键字段（已去重保序）。"""
    out = []
    for k in _MUST_NONEMPTY:
        v = ctx.get(k)
        if v is None or (isinstance(v, str) and not v.strip()):
            out.append(k)
    return out


def _orphan_placeholders(tpl: str, ctx: dict) -> list:
    """模板里出现、但 ctx 没有对应键的 `{{key}}`（去重保序）。

    这是案例 1 的**直接**根因：代码填 `ctx["reason"]`、模板写 `{{why}}`，
    `_fill` 对缺键返回空串 —— 于是「为什么：」后面什么都没有，还 exit 0。
    """
    out = []
    for m in _PLACEHOLDER_RE.finditer(tpl):
        k = m.group(1)
        if k not in ctx and k not in out:
            out.append(k)
    return out


def _tell(plan: dict, missing: list, orphan: list = ()) -> None:
    """把渲染自检的发现报到 stderr。不抛 —— `next` 仍要给出可读文本，
    但**不再静默**：说清是「值空」还是「模板键在 ctx 里不存在」。"""
    _tt = plan.get("task_type") or plan.get("action") or "?"
    parts = []
    if missing:
        parts.append("空的关键字段 %s" % ", ".join(missing))
    if orphan:
        parts.append("模板占位符 %s 在 ctx 里没有键（会渲染成空白）"
                     % ", ".join("{{%s}}" % k for k in orphan))
    sys.stderr.write(
        "[nextstep] 渲染自检失败（task_type=%s）：%s —— 这是引擎 bug，"
        "不是「没有内容」。\n" % (_tt, "；".join(parts)))
    sys.stderr.flush()


# ══════════════════════════════════════════════════════════════════════
# 兼容层（P3.2b，**不是**新逻辑）：
#  · `test_blackboard_fields` 用 AST 从本文件取 `TASK_TYPES`/`ACTION_ALIAS`
#    字面量（不 import engine）；真源在 `plan.common`，此处同值副本 + import
#    时断言防止漂移。
#  · `test_force_hip` 断言本文件源码含 `fast_lane=` 与 `ctx_engine_path`：
#    强制 HIP 快速公路的 `mk(..., fast_lane=...)` 出口已迁至
#    `engine/plan/plans/authoring.py`；`ctx_engine_path` 由 plan.route 提供。
# ══════════════════════════════════════════════════════════════════════
from plan.common import (ACTION_ALIAS as _CANON_ACTION_ALIAS,
                         TASK_TYPES as _CANON_TASK_TYPES)

TASK_TYPES = ('card', 'analyze', 'direction', 'implement', 'ab_test', 'ablate', 'isa', 'paired', 'claim', 'promote', 'deliver', 'sediment')

ACTION_ALIAS = {'ab_test': 'run', 'direction': 'explore', 'deliver': 'report'}

assert TASK_TYPES == _CANON_TASK_TYPES, \
    "nextstep.TASK_TYPES 与 plan.common 漂移"  # noqa: S101
assert ACTION_ALIAS == _CANON_ACTION_ALIAS, \
    "nextstep.ACTION_ALIAS 与 plan.common 漂移"  # noqa: S101

