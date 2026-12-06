# -*- coding: utf-8 -*-
"""判定器⑥-⑫：ablate/isa/paired/claim/promote/deliver/sediment。

P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。
"""
from __future__ import annotations

from pathlib import Path

from plan.common import (_DISTILL,
    _ISA_PROBE,
    _LOOP_PY,
    _command,
    _decisions,
    _load,
    _loop_cmd,
    _need,
    _q,
    _rel)
from plan.state import (claimable,
    deliver_target,
    deliverable_state,
    knowledge_best)
from plan.tasks import (claim_state,
    isa_state,
    paired_control_problem,
    paired_state,
    promotion_state)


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
        # ★ FIX7（2026-12-06）：冠军可能**已经被晋升成当前 base**（persist 把
        #   PENDING_E2E 记录写成 baselines/base.json 后 base == champion）。
        #   此时不带对照就重跑 = 自己跟自己比 → 必判 INCONCLUSIVE，e2e 转正
        #   永远不发生（attempt-66 实测的下一步命令就有这个隐含问题）。
        #   用冠军记录自己的 base_variant 显式当对照，复现原判定后再过 e2e 门；
        #   只在「base == 冠军」这一种状态下补，正常卡命令一字不变。
        try:
            _promoted = str((_load("loop_base")._read_promoted_base(card)
                             or {}).get("base") or "")
        except Exception:                                     # noqa: BLE001
            _promoted = ""
        _champ_base = str((champ or {}).get("base_variant") or "").strip()
        if _promoted and _promoted == str(tag) and _champ_base \
                and _champ_base != str(tag):
            _args += ["--base-impl", _q(_champ_base)]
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
