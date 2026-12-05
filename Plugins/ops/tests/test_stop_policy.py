#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`pipeline/stop_policy.py` 的判据测试（P1-A，**影子模式**）。

## 这个文件守什么

`stop_policy` 要把散在 4 处的判停逻辑收成唯一实现，但它现在**不接入**任何
现有路径。所以测试分四层，缺一层这个「单源」就是自说自话：

1. **阈值出处**：``THRESHOLDS`` 的每个值必须等于现有代码里的常量
   （perf_targets / opt_matrix / loop / escalation / ops_gate / harness），
   并且 ``THRESHOLD_SOURCES`` 里写得出文件:常量。第二套阈值一旦漂移就红。
2. **判据表**：达标 / 触顶 / 预算耗尽 / 预算门 / 全部方向封 / 停滞 /
   方向预算用尽 / 缺数据 / 继续，逐条断言 ``{stop, reasons, action}``；
   以及**动作映射不是「只 stop」**——必须产出
   ``change_route``（改路线，缺省 P0）/ ``change_language``（换语言）/
   ``change_algorithm``（换算法，P4）。
3. **输入形态**：``StopState`` / dict / P0-D ``Blackboard`` 三种入参结果一致；
   输出必须 JSON 可往返、``detail`` 单行、``action``/``reason`` 在 P0-D 词表内。
4. **影子对账**：拿真实卡 ``op-moe-layer-l1`` 的夹具，同时算
   现有 4 处判停输出（perf_targets / escalation / ops_stop / ops_gate 预算）
   与新策略结果，逐点对比并记录 diff。**必须写明「影子，不接入」**。
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
ENGINE = OPS / "engine"
HOOKS = OPS / "hooks"
REAL_CARD = OPS / "skills" / "op-moe-layer-l1"

if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))

from pipeline import blackboard as BB  # noqa: E402
from pipeline import stop_policy as SP  # noqa: E402


# ---------------------------------------------------------------------------
# 现有实现按路径加载（仓库约定；与 pipeline/contracts 的「不 import engine」分开）
# ---------------------------------------------------------------------------
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


perf_targets = _load("_t_sp_pt", ENGINE / "perf_targets.py")
opt_matrix = _load("_t_sp_om", ENGINE / "opt_matrix.py")
escalation = _load("_t_sp_esc", ENGINE / "escalation.py")
loop = _load("_t_sp_loop", ENGINE / "loop.py")
ops_gate = _load("_t_sp_gate", HOOKS / "ops_gate.py")
ops_stop = _load("_t_sp_stop", HOOKS / "ops_stop.py")


# ══════════════════════════════════════════════════════════════════
# 1. 阈值出处：值必须等于现有常量，且出处写得出来
# ══════════════════════════════════════════════════════════════════
def test_thresholds_match_existing_constants():
    """第二套阈值 = 漂移；这里逐条钉死「值来自哪里」。"""
    T = SP.THRESHOLDS
    assert T["achieved_ratio_target"] == pytest.approx(
        perf_targets.ACHIEVED_RATIO_TARGET)
    assert T["compute_util_max"] == pytest.approx(opt_matrix._COMPUTE_CEILING)
    bw_tiers = dict(opt_matrix._DEFAULT_BW_TIERS)
    assert T["bandwidth_util_max"] == pytest.approx(bw_tiers[32])
    assert T["max_direction_refutes"] == loop.MAX_DIRECTION_REFUTES
    assert T["stagnation_rounds"] == escalation.NOGAIN_STREAK
    assert T["tolerance"] == pytest.approx(perf_targets.TOL)
    assert T["budget_gate_ratio"] == pytest.approx(ops_gate.BUDGET_GATE_RATIO)
    assert T["budget_warn_ratio"] == pytest.approx(ops_gate.BUDGET_WARN_RATIO)
    assert T["budget_wall_s"] > 0


def test_threshold_sources_are_documented():
    """每个阈值都要能指到 `文件:常量`（业主口径：阈值必须引用而非重写）。"""
    for key, value in SP.THRESHOLDS.items():
        assert key in SP.THRESHOLD_SOURCES, "阈值 %s 没有出处记录" % key
        src = SP.THRESHOLD_SOURCES[key]
        assert src.get("source"), "阈值 %s 的 source 为空" % key
        assert src.get("why"), "阈值 %s 的 why 为空" % key
        # 出处要么是仓库内文件:行，要么明确写跨仓/兜底
        assert (re.search(r"\.py:\d+", src["source"])
                or "跨仓" in src["source"]
                or "fallback" in src["source"])
        assert isinstance(value, (int, float)) and value > 0


def test_budget_wall_s_parity_with_harness_default():
    """跨仓引用：harness `--budget` 默认值变了，这里要跟着红。"""
    if os.environ.get("OPBENCH_BUDGET_S"):
        pytest.skip("OPBENCH_BUDGET_S 已注入（跑批环境），预算不是默认值")
    launch = Path("/workspace/toolkit-opbench/harness/launch.py")
    if not launch.is_file():
        pytest.skip("harness 仓库不在本机：跨仓引用只能软校验")
    m = re.search(r'"--budget"\s*,\s*type=int\s*,\s*default=(\d+)',
                  launch.read_text(encoding="utf-8", errors="replace"))
    if not m:
        pytest.skip("harness launch.py 里找不到 --budget default")
    assert int(SP.THRESHOLDS["budget_wall_s"]) == int(m.group(1))


# ══════════════════════════════════════════════════════════════════
# 2. 判据表：状态 → 决策
# ══════════════════════════════════════════════════════════════════
#: 每条：id / 输入 state / 期望（只写关心的键）
SCENARIOS = [
    # ---- 停：达标 ----
    dict(id="achieved_by_ratio",
         state={"achieved_ratio": 0.72},
         stop=True, reason="achieved", action="finish", directive="finish"),
    dict(id="achieved_by_verdict",
         state={"perf_verdict": "met"},
         stop=True, reason="achieved", action="finish", directive="finish"),
    # ---- 停：物理触顶（最高优先）----
    dict(id="ceiling_hit",
         state={"ceiling_hit": True, "ceiling_why": "带宽 91%"},
         stop=True, reason="blocked", action="finish", directive="deliver"),
    dict(id="ceiling_verdict",
         state={"perf_verdict": "ceiling"},
         stop=True, reason="blocked", action="finish", directive="deliver"),
    dict(id="ceiling_static_bw",
         state={"bw_util": 0.90},
         stop=True, reason="blocked", directive="deliver",
         warnings_include="静态上限"),
    dict(id="ceiling_static_compute",
         state={"compute_util": 0.90},
         stop=True, reason="blocked", directive="deliver"),
    # ---- 停：预算耗尽 ----
    dict(id="budget_exhausted_ratio",
         state={"remain_ratio": 0.0, "records": 3},
         stop=True, reason="budget", action="finish", directive="deliver"),
    dict(id="budget_exhausted_from_seconds",
         state={"remain_s": -5.0, "budget_s": 900.0},
         stop=True, reason="budget", directive="deliver"),
    # ---- 不停：预算门 / 将尽 ----
    dict(id="budget_gate_no_records",
         state={"remain_ratio": 0.45, "records": 0},
         stop=False, action="continue", directive="run_engine_first",
         reasons_include=["budget"]),
    dict(id="budget_warn_only",
         state={"remain_ratio": 0.55, "records": 5},
         stop=False, action="continue", directive="wrap_up",
         reasons_include=["budget"]),
    # ---- 不停：全部方向封 → 换语言 / 换算法 ----
    dict(id="all_dead_required_language",
         state={"all_directions_dead": True, "language": "triton",
                "required_language": "hip",
                "languages_tried": ["triton"]},
         stop=False, action="continue", directive="change_language",
         target_language="hip",
         reasons_include=["all_directions_dead"]),
    dict(id="all_dead_next_language",
         state={"all_directions_dead": True, "language": "triton"},
         stop=False, action="continue", directive="change_language",
         target_language="tilelang"),
    dict(id="all_dead_change_algorithm",
         state={"all_directions_dead": True, "language": "hip",
                "languages_tried": ["triton", "tilelang", "hip"]},
         stop=False, action="continue", directive="change_algorithm",
         target_level="P4"),
    dict(id="all_dead_asm_when_needed",
         state={"all_directions_dead": True, "language": "hip",
                "languages_tried": ["triton", "tilelang", "hip"],
                "asm_needed": True},
         stop=False, action="continue", directive="change_language",
         target_language="asm"),
    dict(id="all_dead_truly_exhausted",
         state={"all_directions_dead": True, "language": "hip",
                "languages_tried": ["triton", "tilelang", "hip"],
                "algorithm_tried": True},
         stop=True, reason="all_directions_dead", action="finish",
         directive="sediment"),
    # ---- 不停：停滞 → 改路线（缺省 P0 兜底）----
    dict(id="stagnation_route_from_escalation",
         state={"stagnation_rounds": 2, "level": "P2", "route_level": "P3"},
         stop=False, action="continue", directive="change_route",
         target_level="P3", reasons_include=["stagnation"]),
    dict(id="stagnation_p0_fallback",
         state={"stagnation_rounds": 2, "level": "P2", "route_level": "P2"},
         stop=False, action="continue", directive="change_route",
         target_level="P0", reasons_include=["stagnation"]),
    # ---- 不停：方向预算用尽 → 换候选 ----
    dict(id="direction_refuted",
         state={"direction_refutes": 2, "alive_candidates": 3,
                "perf_verdict": "short"},
         stop=False, action="continue", directive="next_candidate"),
    # ---- 继续 / 缺数据 ----
    dict(id="continue_short",
         state={"perf_verdict": "short", "achieved_ratio": 0.42},
         stop=False, action="continue", directive="continue",
         reason="none"),
    dict(id="collect_evidence",
         state={"perf_verdict": "unknown"},
         stop=False, action="continue", directive="collect_evidence",
         warnings_include="缺达成率数据"),
    # ---- 优先级 ----
    dict(id="priority_ceiling_over_achieved",
         state={"ceiling_hit": True, "achieved_ratio": 0.95},
         stop=True, reason="blocked"),
    dict(id="priority_achieved_over_budget",
         state={"perf_verdict": "met", "remain_ratio": 0.0},
         stop=True, reason="achieved"),
    dict(id="priority_alldead_over_stagnation",
         state={"all_directions_dead": True, "language": "hip",
                "languages_tried": ["triton", "tilelang", "hip"],
                "stagnation_rounds": 9},
         stop=False, directive="change_algorithm"),
]


@pytest.mark.parametrize("case", SCENARIOS, ids=[c["id"] for c in SCENARIOS])
def test_decide_table(case):
    state = dict(case["state"])
    d = SP.decide(state)

    assert d["stop"] is case["stop"], "%s: stop" % case["id"]
    if "reason" in case:
        assert d["reason"] == case["reason"], "%s: reason" % case["id"]
    for r in case.get("reasons_include", []):
        assert r in d["reasons"], "%s: reasons 缺 %s" % (case["id"], r)
    if "action" in case:
        assert d["action"] == case["action"], "%s: action" % case["id"]
    if "directive" in case:
        assert d["directive"] == case["directive"], "%s: directive" % case["id"]
    if "target_level" in case:
        assert d["target"]["level"] == case["target_level"], case["id"]
    if "target_language" in case:
        assert d["target"]["language"] == case["target_language"], case["id"]
    if "warnings_include" in case:
        assert any(case["warnings_include"] in w for w in d["warnings"]), \
            "%s: warnings=%r" % (case["id"], d["warnings"])

    # 输出契约
    assert d["shadow"] is True, "必须是影子结果（不接入运行时）"
    assert d["policy"] == SP.POLICY_ID
    assert d["action"] in SP.STOP_ACTIONS
    assert d["reason"] in SP.STOP_REASONS
    assert d["directive"] in SP.DIRECTIVES
    assert all(x in SP.DIRECTIVES for x in d["directives"])
    assert d["detail"] and "\n" not in d["detail"]
    json.loads(json.dumps(d, ensure_ascii=False))       # JSON 往返


def test_actions_are_more_than_stop():
    """业主口径：判停不是只有 stop —— 改路线/换语言/换算法都要能映射出来。

    这条测试就是「动作映射」的守卫：把 SCENARIOS 全跑一遍，收集所有
    non-stop 的 directive，断言三件套都在。
    """
    directives = set()
    for case in SCENARIOS:
        d = SP.decide(dict(case["state"]))
        directives.add(d["directive"])
        directives.update(d["directives"])
    required = {"change_route", "change_language", "change_algorithm",
                "finish", "deliver", "continue", "next_candidate",
                "run_engine_first", "collect_evidence", "sediment"}
    assert required <= directives, "缺动作映射：%s" % (required - directives)
    # 至少 3 类「不停但要换打法」的动作（不是只有 stop）
    change_like = {x for x in directives
                   if x in ("change_route", "change_language",
                            "change_algorithm", "next_candidate")}
    assert len(change_like) >= 3


def test_stop_never_uses_continue_action():
    """P0-D 校验器要求：should_stop=true 时 action 不能是 continue。"""
    for state in ({"achieved_ratio": 0.9}, {"ceiling_hit": True},
                  {"remain_ratio": -1}, {"all_directions_dead": True,
                                         "language": "hip",
                                         "languages_tried": ["hip"],
                                         "algorithm_tried": True}):
        d = SP.decide(state)
        assert d["stop"] is True
        assert d["action"] in ("finish", "goto_route", "blocked")
        mapped = SP.to_blackboard_stop(d)
        assert mapped["should_stop"] is True
        assert mapped["action"] != "continue"
        assert BB.StopState.from_dict(mapped).validate() == []


# ══════════════════════════════════════════════════════════════════
# 3. 输入形态：StopState / dict / Blackboard 结果一致
# ══════════════════════════════════════════════════════════════════
def _minimal_blackboard(**overrides) -> BB.Blackboard:
    kwargs = dict(
        spec=BB.CardSpec(card="op-moe-layer-l1", shapes=("pub-2048",)),
        stage="s5_verify",
        iteration=3,
        roofline=BB.RooflineSnapshot(
            binding="occupancy", denominator_policy="same_shape_measured",
            achieved_tf=60.0, achievable_tf=200.0),
        candidates=[
            BB.CandidateState(id="c1", level="P2", direction="tiling",
                              status="refuted"),
            BB.CandidateState(id="c2", level="P3", direction="isa",
                              status="dead"),
        ],
        history=[BB.TrialRef(tag="t1", decision="REJECTED"),
                 BB.TrialRef(tag="t2", decision="REJECTED")],
    )
    kwargs.update(overrides)
    return BB.Blackboard(**kwargs)


def test_accepts_dict_state_dataclass_and_blackboard():
    raw = {"achieved_ratio": 0.72, "level": "P2", "language": "triton"}
    from_dict = SP.decide(raw)
    from_state = SP.decide(SP.StopState.from_dict(raw))
    assert from_dict["stop"] == from_state["stop"] is True
    assert from_dict["reason"] == from_state["reason"] == "achieved"

    bb = _minimal_blackboard()
    d = SP.decide(bb)
    assert d["state"]["all_directions_dead"] is True       # 两个候选都终结
    assert d["state"]["stagnation_rounds"] == 2            # 尾部 2 条 REJECTED
    assert d["state"]["achieved_ratio"] == pytest.approx(0.30)
    assert d["stop"] is False
    assert d["directive"] == "change_language"             # 全封 + 语言未知 → hip
    assert d["target"]["language"] == "hip"


def test_blackboard_alive_candidates_not_all_dead():
    bb = _minimal_blackboard(
        candidates=[BB.CandidateState(id="c1", level="P2", direction="tiling",
                                      status="todo")])
    d = SP.decide(bb)
    assert d["state"]["all_directions_dead"] is False
    assert d["state"]["alive_candidates"] == 1
    assert d["directive"] == "change_route"                # 停滞（2 条 REJECTED）


def test_blackboard_achieved_from_roofline():
    bb = _minimal_blackboard(
        roofline=BB.RooflineSnapshot(
            binding="compute", denominator_policy="same_shape_measured",
            achieved_tf=180.0, achievable_tf=200.0))
    d = SP.decide(bb)
    assert d["state"]["achieved_ratio"] == pytest.approx(0.90)
    assert d["stop"] is True
    assert d["reason"] == "achieved"


def test_rejects_unknown_input_kind():
    with pytest.raises(TypeError):
        SP.decide(42)


# ══════════════════════════════════════════════════════════════════
# 4. 影子对账：真实卡 fixture vs 现有 4 处判停输出
#
#  ⚠ 本节是**影子对账，不接入运行时**：只读计算 + 记录 diff，
#    不修改任何现有调用路径，也不改真实卡（全部在 tmp 副本上跑）。
# ══════════════════════════════════════════════════════════════════
SHADOW_HEADER = "影子对账（shadow，不接入运行时）"


@pytest.fixture()
def real_card_copy(tmp_path):
    """真卡元数据快照（不含 runs/ 活数据），带可解析的 engine 目录。

    目录形态与真臂一致：``<attempt>/skill/Plugins/ops/skills/<card>``，
    这样 ``ops_stop._engine_dir`` 能找到引擎（对账的 4 处判停都靠它定位卡）。
    """
    attempt = tmp_path / "attempt-1"
    ops = attempt / "skill" / "Plugins" / "ops"
    ops.mkdir(parents=True)
    os.symlink(str(ENGINE), str(ops / "engine"))
    skills = ops / "skills"
    skills.mkdir()
    card = skills / REAL_CARD.name
    shutil.copytree(
        REAL_CARD, card,
        ignore=shutil.ignore_patterns("runs", "__pycache__", "*.pyc",
                                      "*.bak-*", ".backfill-bak-*"))
    return attempt, card


def _legacy_loci(card):
    """算现有 4 处判停输出（全部只读；stop 钩子的 nextstep 罗列部分 stub 掉）。"""
    ev = perf_targets.evaluate(card)
    rep = escalation.escalation_report(card)

    # ops_stop._perf_gate_reason 的**阻断判定**直接委托 perf_targets.gate；
    # 它后面还会加载 nextstep 罗列方向（实测 ~11s）。对账只关心「阻断与否」，
    # 所以把 nextstep 的加载 stub 掉（判据本体仍是真实现）。
    orig = ops_stop._load_module_by_path

    def _stub(name, path):
        if "nextstep" in str(path) or "nextstep" in str(name):
            return None
        return orig(name, path)

    ops_stop._load_module_by_path = _stub
    try:
        stop_why = ops_stop._perf_gate_reason(card)
    finally:
        ops_stop._load_module_by_path = orig

    doc = escalation._load_candidates(card)
    recs = escalation._load_records(card)
    stats = escalation.level_stats(doc, recs)
    alive = sum(int(v.get("alive") or 0) for v in stats.values())
    dirs = [d for d in (doc.get("directions") or []) if isinstance(d, dict)]
    refutes = max([int(d.get("refutes") or 0) for d in dirs] or [0])
    return {
        "evaluate": ev,
        "escalation": rep,
        "stop_gate_blocked": bool(stop_why),
        "stop_gate_why": stop_why,
        "alive_candidates": alive,
        "direction_refutes": refutes,
        "all_directions_dead": bool(stats) and alive == 0,
    }


def _budget_locus(cwd, monkeypatch, remain_ratio):
    """现有 L4 预算门（ops_gate）的输出；同时返回给新策略的输入。"""
    budget_s = 1000.0
    monkeypatch.setenv("OPBENCH_BUDGET_S", str(budget_s))
    monkeypatch.setenv(
        "OPBENCH_DEADLINE_TS", str(time.time() + budget_s * remain_ratio))
    state = ops_gate._budget_state(str(cwd))
    rc, why = ops_gate._budget_gate({
        "tool_name": "Bash",
        "tool_input": {"command": "timeout 300 python3 probe.py"},
        "cwd": str(cwd),
    })
    return state, rc, why


def _state_from_legacy(loci, budget_state):
    rep = loci["escalation"]
    ev = loci["evaluate"]
    return {
        "achieved_ratio": ev["actual"].get("achieved_ratio"),
        "perf_verdict": ev["verdict"],
        "ceiling_hit": bool(ev["ceiling"]["hit"])
        or bool(rep["physical_ceiling"]["blocked"]),
        "ceiling_why": (rep["physical_ceiling"].get("reason")
                        or ev["ceiling"].get("why") or ""),
        "bw_util": ev["actual"].get("bw_util"),
        "compute_util": ev["actual"].get("compute_util"),
        "level": rep.get("required_level") or rep["route"].get("level") or "",
        "route_level": rep["route"].get("level") or "",
        "route_axis": rep["route"].get("axis") or "p",
        "required_language": rep.get("required_language") or "",
        "direction_refutes": loci["direction_refutes"],
        "alive_candidates": loci["alive_candidates"],
        "all_directions_dead": loci["all_directions_dead"],
        "remain_ratio": budget_state["remain_ratio"],
        "records": budget_state["ledger_lines"],
    }


def _diff_rows(loci, budget_state, budget_rc, decision):
    """逐点对比：现有 4 处的结论 ↔ 新策略对应字段。"""
    ev, rep = loci["evaluate"], loci["escalation"]
    legacy_stop_votes = [
        ev["verdict"] in ("met", "ceiling"),
        bool(rep["physical_ceiling"]["blocked"]),
        budget_state["remain_ratio"] <= 0,
    ]
    rows = [
        {
            "point": "1 perf_targets.evaluate",
            "legacy": "verdict=%s / achieved_ratio=%s"
                      % (ev["verdict"], ev["actual"].get("achieved_ratio")),
            "legacy_stop_vote": legacy_stop_votes[0],
            "new_stop": decision["stop"],
        },
        {
            "point": "2 escalation.escalation_report",
            "legacy": "ceiling.blocked=%s / route=%s/%s / required_language=%s"
                      % (rep["physical_ceiling"]["blocked"],
                         rep["route"].get("level"), rep["route"].get("axis"),
                         rep.get("required_language")),
            "legacy_stop_vote": legacy_stop_votes[1],
            "new_stop": decision["stop"],
        },
        {
            "point": "3 hooks/ops_stop._perf_gate_reason",
            "legacy": "BLOCK" if loci["stop_gate_blocked"] else "ALLOW",
            "legacy_stop_vote": None,       # 「不许收工」不是「该收工」
            "new_stop": decision["stop"],
        },
        {
            "point": "4 hooks/ops_gate._budget_state",
            "legacy": "remain_ratio=%.2f / ledger=%d / budget_gate_rc=%d"
                      % (budget_state["remain_ratio"],
                         budget_state["ledger_lines"], budget_rc),
            "legacy_stop_vote": legacy_stop_votes[2],
            "new_stop": decision["stop"],
        },
    ]
    return rows, any(legacy_stop_votes)


def test_shadow_reconciliation_real_card(real_card_copy, monkeypatch, capsys):
    """真实卡夹具：新策略 vs 现有 4 处判停，diff 必须能解释（影子，不接入）。"""
    attempt, card = real_card_copy
    loci = _legacy_loci(card)
    budget_state, budget_rc, _why = _budget_locus(attempt, monkeypatch, 0.45)

    decision = SP.decide(_state_from_legacy(loci, budget_state))
    rows, legacy_stop = _diff_rows(loci, budget_state, budget_rc, decision)

    print("\n=== %s ===" % SHADOW_HEADER)
    for row in rows:
        print("%-40s legacy=%s | new_stop=%s | 停判一致=%s"
              % (row["point"], row["legacy"], row["new_stop"],
                 row["legacy_stop_vote"] in (None, row["new_stop"])))
    print("new: stop=%s reasons=%s action=%s directive=%s directives=%s"
          % (decision["stop"], decision["reasons"], decision["action"],
             decision["directive"], decision["directives"]))
    print("detail: %s" % decision["detail"])
    out = capsys.readouterr().out
    assert SHADOW_HEADER in out

    # ① 停判与现有票一致：真卡当前是 perf=short、未触顶、预算未耗尽 ⇒ 不停
    assert decision["stop"] == legacy_stop
    assert decision["stop"] is False
    # ② 现有 4 处「不许收工」与新区间不冲突
    if loci["stop_gate_blocked"]:
        assert decision["stop"] is False
    # ③ 4 处输出都能在新决策里找到对应（对账映射，不是各说各话）
    assert decision["stop"] == (loci["evaluate"]["verdict"] in ("met", "ceiling"))
    assert decision["directives"], "不停时必须给下一步动作"
    if loci["escalation"].get("required_language") not in ("", "triton"):
        assert "change_language" in decision["directives"], \
            "escalation 要求的语言没有被动作映射接住"
        assert decision["target"]["language"] == \
            loci["escalation"]["required_language"]
    if budget_rc == ops_gate.BLOCK:
        assert "run_engine_first" in decision["directives"], \
            "L4 预算门拦长命令时，新策略要先让跑引擎，而不是直接收工"
    # ④ 影子标记
    assert decision["shadow"] is True


def test_shadow_reconciliation_budget_exhausted(real_card_copy, monkeypatch,
                                                capsys):
    """预算耗尽时新策略会判停，而现有 Stop 钩子只拦不判停 —— 记录这个已知 diff。"""
    attempt, card = real_card_copy
    loci = _legacy_loci(card)
    budget_state, budget_rc, _why = _budget_locus(attempt, monkeypatch, -0.01)
    decision = SP.decide(_state_from_legacy(loci, budget_state))

    print("\n=== %s（预算耗尽）===" % SHADOW_HEADER)
    print("legacy: perf=%s / stop_hook=%s / budget_gate_rc=%d / remain_ratio=%.2f"
          % (loci["evaluate"]["verdict"],
             "BLOCK" if loci["stop_gate_blocked"] else "ALLOW",
             budget_rc, budget_state["remain_ratio"]))
    print("new   : stop=%s reason=%s action=%s directive=%s"
          % (decision["stop"], decision["reason"], decision["action"],
             decision["directive"]))
    out = capsys.readouterr().out
    assert SHADOW_HEADER in out

    # 已知 diff（记录，不修）：现有 4 处没有「预算耗尽 ⇒ 收工」这条判据；
    # Stop 钩子还会因 perf=short 拦下收工。接入 P2 时要先让 Stop 钩子在
    # 预算耗尽（reason=budget）时放行，否则 agent 会被两条判据夹死。
    assert budget_state["remain_ratio"] <= 0
    assert decision["stop"] is True
    assert decision["reason"] == "budget"
    assert decision["directive"] == "deliver"
    known_diff = ("legacy 无预算耗尽收工判据（Stop 钩子反而拦停）；"
                  "新策略按预算耗尽收尾 ⇒ 接入时需协调 Stop 钩子")
    assert known_diff  # 记录在 P1-A-NOTES.md 与测试输出
