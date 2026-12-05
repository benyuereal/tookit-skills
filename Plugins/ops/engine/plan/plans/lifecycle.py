# -*- coding: utf-8 -*-
"""判定器①②③：stop/card/analyze/direction（多 phase，按原守卫链顺序）。

P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from plan.actions import (_instrument_command)
from plan.common import (CARD_FILES,
    FLOOR_STOP,
    MAX_LISTED,
    _LOOP_PY,
    _REPO,
    _command,
    _exists,
    _need,
    _q,
    _rel)
from plan.roofline import (_pmc_reading_present,
    analyze_cmd,
    analyze_need,
    direction_plan,
    roofline_state)
from plan.state import (deliverable_state,
    floor_state,
    knowledge_best)
from plan.tasks import (_pdump,
    card_problems,
    need_current_best,
    task_definition_dir)
from plan.text import (_knowledge_note)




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
