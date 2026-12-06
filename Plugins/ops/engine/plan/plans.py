# -*- coding: utf-8 -*-
"""判定器（12 类 task_type + stop/fix）。

COMP-ENGINE 2026-12-06：`plan/plans/{authoring,champion,lifecycle}.py` 三文件合并为
本模块（薄模块合并；函数体逐字未改）。原 `plan/text.py` 的 `_knowledge_note` 一并并入。
"""
from __future__ import annotations

from pathlib import Path
from plan.actions import _instrument_command
from plan.blocked import (language_exit_detail as _language_exit_detail)
from plan.actions import _known_best_variant, _pending_segment_tag, _route_eval_hint
from plan.common import CARD_FILES, FLOOR_STOP, MAX_LISTED, _LOOP_PY, _REPO, _command, _exists, _need, _q, _rel
from plan.common import LEVEL_ORDER, MAX_LISTED, _ENGINE_DIR, _LOOP_PY, _command, _decisions, _fix_steps, _load, _load_candidates, _loop_cmd, _manual, _need, _q, _rel, _slug
from plan.common import _DISTILL, _ISA_PROBE, _LOOP_PY, _command, _decisions, _load, _loop_cmd, _need, _q, _rel
from plan.preflight import implementable_variants, premise_hard_problems
from plan.roofline import _pmc_reading_present, analyze_cmd, analyze_need, direction_plan, roofline_state
from plan.roofline import analyze_cmd
from plan.route import _candidate_sort_key, _hip_delivered, _hip_scaffold, _is_p0_swap_cand, _level_of, _level_rank, _skip_level_note, ctx_engine_path
from plan.state import claimable, deliver_target, deliverable_state, knowledge_best
from plan.state import knowledge_ms, rec_shape_name
from plan.state import deliverable_args, knowledge_best
from plan.state import deliverable_state, floor_state, knowledge_best
from plan.tasks import _candidate_of, _methods_trace_hint
from plan.tasks import _pdump, card_problems, need_current_best, task_definition_dir
from plan.tasks import claim_state, isa_state, paired_control_problem, paired_state, promotion_state
import json
import os
import sys
import time



# ══════════════════════════════════════════════════════════════
# authoring：implement/ab_test 等判定
# ══════════════════════════════════════════════════════════════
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
                              language_exit=_language_exit_detail(card),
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
                      spec={"escalation": _rep_esc, "fast_lane": _fl},
                      language_exit=_language_exit_detail(card))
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


# ══════════════════════════════════════════════════════════════
# champion：ablate/isa/paired/promote/claim 等判定
# ══════════════════════════════════════════════════════════════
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
            _promoted = str((_load("loop")._read_promoted_base(card)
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


# ══════════════════════════════════════════════════════════════
# lifecycle：card/analyze/direction/deliver/sediment 等判定
# ══════════════════════════════════════════════════════════════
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


# ══════════════════════════════════════════════════════════════
# 文案工具（原 plan/text.py）
# ══════════════════════════════════════════════════════════════
def _knowledge_note(card, know, calib) -> str:
    """「本轮 vs 卡内已知」的一句话。只进 why，不改变任何判定（原逻辑搬过来）。

    知识层（`knowledge/best_known.json`）只用于提示/排序，**不是证据**。
    """
    known = knowledge_best(know)
    if not known:
        return ""
    best_round = None
    for r in calib:
        _ms = r.get("cand_ms")
        if isinstance(_ms, bool) or not isinstance(_ms, (int, float)):
            continue
        if best_round is None or _ms < best_round["cand_ms"]:
            best_round = r
    if best_round is not None:
        shape = rec_shape_name(best_round)
        kms = knowledge_ms(know, shape)
        cur = best_round.get("cand_ms")
        if kms is None or not isinstance(cur, (int, float)):
            return ""
        if float(cur) <= kms:
            return ""
        e = known.get(shape) or {}
        return ("本轮最好 %.4f ms 还不如卡内已知 %.4f ms（%s）—— 别把它当成起点"
                % (float(cur), kms, e.get("variant") or "历史实现"))
    for _s, _e in known.items():
        if knowledge_ms(know, _s) is not None:
            return ("本轮还没有可 claim 的实测，但卡内已知最好 %s = %.4f ms（%s），"
                    "别从零建基线" % (_s, knowledge_ms(know, _s),
                                     _e.get("variant") or "历史实现"))
    return ""
