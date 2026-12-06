#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""loop run 的阶段函数（交付/归因层）：run_finalize / run_record_state。P3.3b 从 cmd_run 逐段搬出，函数体未改（只加 ctx 进出）。"""

import json
import sys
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
_engine = _sibling  # loop.py::_engine 的同实现（按路径加载）

# ---- 跨模块名字（纯搬运：定义仍在原模块，这里只做名字引用）----
DECISION_VS_TASK_BASELINE = _BASE.DECISION_VS_TASK_BASELINE
WARN = _OUTPUT.WARN
_DELIV = _OUTPUT._DELIV
_bump_direction_refutes = _BASE._bump_direction_refutes
_c = _OUTPUT._c
_check_evidence_gate = _IMPL._check_evidence_gate
_ctxmod = _VIEWS._ctxmod
_json_line = _OUTPUT._json_line
_load_floor = _OUTPUT._load_floor
_mcp_calls_this_round = _IMPL._mcp_calls_this_round
_nextstep = _OUTPUT._nextstep
_want_json = _OUTPUT._want_json
db_dir = _OUTPUT.db_dir
promote_base = _BASE.promote_base
read_records = _LEDGER.read_records
write_report = _IMPL.write_report


def run_finalize(a, ctx):
    """交付/归因：bench_std 判定对账、方向证伪回写、合计判定、基线晋升、报告+证据门、下一步提示、JSON 契约行。"""
    card = ctx['card']
    worst = ctx['worst']
    _best_tag = ctx['_best_tag']
    _best_ms = ctx['_best_ms']
    _recs_by_tag = ctx['_recs_by_tag']
    cands = ctx['cands']
    declared = ctx['declared']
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

def run_record_state(a, ctx):
    """状态累积：轮次/阶段/失败门槛记账（失败不影响 rc）。"""
    _recs_by_tag = ctx['_recs_by_tag']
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
