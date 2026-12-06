# -*- coding: utf-8 -*-
"""`_PlanCtx`：一次 plan 判定的上下文（原 `_plan_next_impl` 前置计算 + 共享状态）。

P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import time

from plan.blocked import (entry as _blocked_entry,
                      merge as _blocked_merge)
from plan.common import (ACTION_ALIAS,
    MAX_LISTED,
    _ENGINE_DIR,
    _decisions,
    _load,
    _num)
from plan.preflight import (implementable_variants,
    premise_hard_problems)
from plan.route import (_below_route,
    _is_p0_swap_cand,
    _level_done,
    _other_workable,
    _route_detail,
    _route_kind,
    _route_level,
    _route_snapshot)
from plan.state import (claimable,
    deliverable_state,
    read_knowledge,
    read_records,
    round_records)
from plan.tasks import (_candidate_of,
    _pdump,
    _perf_gate,
    _perf_need,
    _perf_steps,
    ablate_state,
    champion_of,
    current_best_card,
    first_champion_of,
    five_tuple_missing,
    is_first_champion)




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

    def __init__(self, card_dir, limit=MAX_LISTED, hooks=None):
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
               blocked_by=None, blocked=None, **kw):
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
            # P4-C：结构化阻塞（五字段）。显式传的优先；`blocked_by` 的中文串
            # 由 `plan.blocked.attach()` 在唯一出口补成同结构 —— 两处都不许缺，
            # 否则 agent 只能回源码里逆向（attempt-64：10 次 grep engine/*.py）。
            d["blocked"] = _blocked_merge(blocked)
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
            _tgt = ((ev.get("targets") or {}).get("achieved_ratio")
                    if isinstance(ev, dict) else None)
            _act = ((ev.get("actual") or {}).get("achieved_ratio")
                    if isinstance(ev, dict) else None)
            _bentry = _blocked_entry(
                "perf.target_not_met",
                current=("achieved_ratio=%.1f%%（verdict=%s）"
                         % (_act * 100, ev.get("verdict") or "short")
                         if isinstance(_act, (int, float)) else why),
                threshold=("achieved_ratio >= %.1f%%（perf_targets 口径）"
                           % (_tgt * 100) if isinstance(_tgt, (int, float)) else None))
            return mk("implement",
                      head + " —— **不许收工**（判据是 roofline 目标，不是跑赢基线）："
                      + why + "。按 manual_steps 换结构继续压，直到触顶或达标",
                      "",
                      upstream=upstream, downstream=downstream,
                      tag=tag, perf_gate=True, perf_gap=why,
                      perf_targets=_pdump(ev),
                      manual_steps=_perf_steps(card, ev),
                      need=_perf_need(ev), blocked=[_bentry], **kw), why, ev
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
        self.hooks = dict(hooks or {})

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

    def preflight(self, cand, **kw):
        """`preflight` 的注入入口（函数定义留在 nextstep 门面，见门面注释）。"""
        return self.hooks["preflight"](self.card, cand, **kw)

    def real_hip_candidates(self, cands):
        """`_real_hip_candidates` 的注入入口（同上）。"""
        return self.hooks["real_hip_candidates"](self.card, cands)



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
