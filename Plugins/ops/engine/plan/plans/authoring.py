# -*- coding: utf-8 -*-
"""判定器④⑤：fix/implement/ab_test。

P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。
"""
from __future__ import annotations

import sys
from pathlib import Path

from plan.actions import (_known_best_variant,
    _pending_segment_tag,
    _route_eval_hint)
from plan.common import (LEVEL_ORDER,
    MAX_LISTED,
    _ENGINE_DIR,
    _LOOP_PY,
    _command,
    _decisions,
    _fix_steps,
    _load,
    _load_candidates,
    _loop_cmd,
    _manual,
    _need,
    _q,
    _rel,
    _slug)
from plan.preflight import (implementable_variants,
    premise_hard_problems)
from plan.roofline import (analyze_cmd)
from plan.route import (_candidate_sort_key,
    _hip_delivered,
    _hip_scaffold,
    _is_p0_swap_cand,
    _level_of,
    _level_rank,
    _skip_level_note,
    ctx_engine_path)
from plan.state import (deliverable_args,
    knowledge_best)
from plan.tasks import (_candidate_of,
    _methods_trace_hint)
from plan.text import (_knowledge_note)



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
                    _pf = ctx.preflight(_c, has_history=bool(recs))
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
                    _has = ctx.real_hip_candidates(pending + proposed)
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
            _pf = ctx.preflight(c)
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
