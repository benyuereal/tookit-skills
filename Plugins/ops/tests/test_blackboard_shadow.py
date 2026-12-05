#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1-B 验收：Blackboard 只读影子（build / render / shadow_compare）。

用**真实卡**跑（仓库里就有，不依赖 GPU/引擎运行）：

* ``op-moe-layer-l1``：binding=occupancy（不在 Blackboard 枚举里）、knowledge 与 base.json
  冠军有微差、账本 300+ 条 —— 覆盖「枚举缺口 + 多源冠军 + 历史截断」；
* ``op-flash-mla``：binding=memory、分母走旧 schema rank-3、无 ISA 证据 —— 覆盖正常路径；
* ``op-silu-mul``：roofline 没有 achieved/achievable（分母四档全缺）—— 覆盖降级路径。

锁六件事：

1. **可构建且合法**：`build_blackboard()` 出来 `validate()==[]` 且 JSON 往返不变。
2. **只读**：build/render/compare 前后卡面产物指纹不变；全程不 print。
3. **数字可回溯**：roofline 四数与 `perf_targets.roofline_view()` 逐值同源；
   history 每条都能在 `runs/loop/*.jsonl` 找到原记录；best 是三源最小值。
4. **渲染契约**：三视图都在 `VIEW_LINE_LIMITS` 内（stage ≤60）；三视图互不相同；
   stage 三种状态（no_candidate/has_candidate/has_champion）渲染不同。
5. **对账**：`shadow_compare()` 的 diff 清单里，任何不一致都带解释（unexplained=0）；
   must-match 组（roofline 同源）全 match；``ok=True``。
6. **plan 注入**：P2 由 loop.py 注入 nextstep.plan 后，next_action/stop 能合法映射；
   没有 ActionKind 的动作显式告警而不是硬塞。

注意：断言全部**相对实时数据**（view/records 现算现比），不写死 ms 数值 ——
卡是活文档，写死数字的测试只会变成"改数据就得改测试"。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))

from pipeline import blackboard as BB  # noqa: E402
from pipeline import contracts as C  # noqa: E402
from pipeline import shadow  # noqa: E402
from pipeline.blackboard import render as render_view  # noqa: E402

#: 两张真实卡（task 要求 moe + flash-mla）。
CARDS = ("op-moe-layer-l1", "op-flash-mla")

#: 只读断言用的卡面产物：agent/引擎每轮都会写 runs/，这里只钉"知识/契约"文件。
STATIC_ARTIFACTS = (
    "contract.yaml",
    "shapes.yaml",
    "candidates.yaml",
    "roofline.json",
    "roofline_inputs.json",
    "knowledge/best_known.json",
    "baselines/base.json",
)


def _card(name: str) -> Path:
    return REPO / "Plugins" / "ops" / "skills" / name


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot(card: Path) -> dict[str, str]:
    out = {}
    for rel in STATIC_ARTIFACTS:
        path = card / rel
        if path.is_file():
            out[rel] = _sha(path)
    return out


# ---------------------------------------------------------------------------
# 共享 fixture：每张卡只构建一次（模型很慢的测试没人跑）
# ---------------------------------------------------------------------------

_BUILT: dict[str, dict] = {}


def _built(card_name: str) -> dict:
    if card_name not in _BUILT:
        card = _card(card_name)
        if not (card / "roofline.json").is_file() or not (card / "candidates.yaml").is_file():
            pytest.skip("卡不完整：%s" % card)
        view = shadow.roofline_view(card)
        _BUILT[card_name] = {
            "card": card,
            "view": view,
            "bb": shadow.build_blackboard(card, roofline=view),
        }
    return _BUILT[card_name]


@pytest.fixture(scope="module", params=CARDS)
def card_name(request):
    return request.param


# ---------------------------------------------------------------------------
# 1. 构建 / 合法性 / 只读
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", CARDS)
def test_build_blackboard_is_valid_and_json_roundtrips(name):
    card = _card(name)
    before = _snapshot(card)
    bb = shadow.build_blackboard(card)
    after = _snapshot(card)

    assert before == after, "build_blackboard 改了卡面产物（违反只读契约）"
    assert bb.validate() == []
    assert bb.warnings, "真实卡必然有字段缺口，warnings 不该为空"

    payload = json.loads(json.dumps(bb.to_dict(), ensure_ascii=False))
    restored = BB.Blackboard.from_dict(payload)
    assert restored == bb, "Blackboard JSON 往返后状态变了（to_dict/from_dict 不对称）"


@pytest.mark.parametrize("name", CARDS)
def test_build_and_render_do_not_print(name, capsys):
    card = _card(name)
    bb = shadow.build_blackboard(card)
    shadow.render_brief(bb), shadow.render_status(bb), shadow.render_stage(bb)
    captured = capsys.readouterr()
    assert captured.out == "", "影子构建/渲染 print 了东西：%r" % captured.out[:200]
    assert captured.err == ""


# ---------------------------------------------------------------------------
# 2. 数字可回溯：roofline_view / ledger 同源
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", CARDS)
def test_roofline_numbers_trace_to_perf_targets_view(name):
    item = _built(name)
    card, view, bb = item["card"], item["view"], item["bb"]
    roof = bb.roofline
    assert roof is not None, "roofline.json 存在时 Blackboard 必须有 roofline"

    # ① 分子/分母/上限：逐值同源（不是"差不多"——这是 ADR-001 的硬口径）
    assert roof.achieved_tf == view.get("achieved_tf")
    assert roof.achievable_tf == view.get("achievable_tf")
    assert roof.ceiling_tf == view.get("ceiling_tf")

    # ② measured_ms 只能从 achieved.measured_us 换单位来，不许拿账本 ms 冒充
    measured_us = (view.get("achieved") or {}).get("measured_us")
    expected_ms = None if measured_us is None else measured_us / 1000.0
    assert roof.measured_ms == expected_ms

    # ③ binding：Blackboard 枚举是 perf_targets 的子集，越界一律 unknown（不静默翻译）
    raw_binding = view.get("binding")
    assert roof.binding == (raw_binding if raw_binding in BB.BINDINGS else "unknown")

    # ④ 分母 policy 只能来自共享映射表（rank→policy），且 unknown 必须配 achievable=None
    rank = (view.get("denominator") or {}).get("policy_rank")
    expected_policy = shadow.DENOMINATOR_BY_RANK.get(rank, "unknown") \
        if isinstance(rank, int) and not isinstance(rank, bool) else "unknown"
    if expected_policy != "unknown" and roof.achievable_tf is None:
        expected_policy = "unknown"
    assert roof.denominator_policy == expected_policy
    if roof.denominator_policy == "unknown":
        assert roof.achievable_tf is None

    # ⑤ 档位名来自卡自己的 shapes.yaml（view.shape 必须在其中）
    assert bb.spec.shapes and bb.spec.card == card.name
    if isinstance(view.get("shape"), str) and view["shape"]:
        assert view["shape"] in bb.spec.shapes


@pytest.mark.parametrize("name", CARDS)
def test_history_and_best_trace_to_ledger(name):
    item = _built(name)
    card, bb = item["card"], item["bb"]
    records = shadow.ledger_records(card)
    if not records:
        pytest.skip("卡没有 runs/loop 账本")

    # ① history 每条都能在账本里按 (tag, cand_ms) 找到原记录，且 decision 只做词表映射
    by_key: dict[tuple[str, float], dict] = {}
    for record in records:
        ms = record.get("cand_ms")
        if isinstance(ms, (int, float)) and not isinstance(ms, bool):
            by_key[(str(record.get("tag")), float(ms))] = record
    for trial in bb.history:
        assert trial.tag and trial.decision in BB.TRIAL_DECISIONS
        if trial.cand_ms is not None:
            match = by_key.get((trial.tag, float(trial.cand_ms)))
            assert match is not None, "history 条目在账本里找不到原记录：%r" % (trial.to_dict(),)
            raw = str(match.get("decision") or "")
            assert trial.decision == shadow._map_decision(raw)
            if isinstance(match.get("delta_pct"), (int, float)):
                assert trial.delta_ratio == pytest.approx(
                    max(-1.0, min(10.0, float(match["delta_pct"]) / 100.0)))

    # ② best 必须是三源（knowledge / base.json / 账本 ACCEPTED）里的最小值
    assert bb.best is not None
    assert bb.best.source in BB.BEST_SOURCES
    assert bb.best.shape in bb.spec.shapes
    candidates = []
    knowledge = json.loads((card / "knowledge" / "best_known.json").read_text(encoding="utf-8"))
    for shape, entry in (knowledge.get("best") or {}).items():
        if isinstance(entry, dict) and isinstance(entry.get("ms"), (int, float)):
            candidates.append(float(entry["ms"]))
    base = card / "baselines" / "base.json"
    if base.is_file():
        base_rec = json.loads(base.read_text(encoding="utf-8"))
        if isinstance(base_rec.get("ms"), (int, float)):
            candidates.append(float(base_rec["ms"]))
    ledger_best = shadow._ledger_best(records, bb.spec.shapes)
    if ledger_best:
        candidates.append(ledger_best["ms"])
    assert candidates
    assert bb.best.ms == min(candidates)


# ---------------------------------------------------------------------------
# 3. 渲染契约：行数、三视图不同、stage 三态不同
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", CARDS)
def test_render_three_views_within_limits_and_distinct(name):
    item = _built(name)
    bb = item["bb"]
    texts = {
        "brief": shadow.render_brief(bb),
        "status": shadow.render_status(bb),
        "stage": shadow.render_stage(bb),
    }
    for view, text in texts.items():
        lines = text.splitlines()
        assert lines, "%s 视图空渲染" % view
        assert len(lines) <= BB.VIEW_LINE_LIMITS[view], \
            "%s 视图 %d 行，超上限 %d" % (view, len(lines), BB.VIEW_LINE_LIMITS[view])
        assert text == render_view(bb, view), "%s 视图不是 P0-D render 的输出" % view

    # 三视图必须不同（同一个 Blackboard 的三张脸）
    assert len({texts["brief"], texts["status"], texts["stage"]}) == 3

    # 渲染是纯函数：同样输入两次逐字节相同
    assert shadow.render_brief(bb) == texts["brief"]
    assert shadow.render_status(bb) == texts["status"]
    assert shadow.render_stage(bb) == texts["stage"]

    # 关键数字真的出现在文本里（可追溯到 view/best）
    if bb.roofline is not None and bb.roofline.achieved_tf is not None:
        achieved = ("%.2f" % bb.roofline.achieved_tf).rstrip("0").rstrip(".")
        assert achieved in texts["brief"], "brief 里没有 achieved=%s" % achieved
    assert bb.spec.card in texts["brief"] and bb.spec.card in texts["status"]
    if bb.best is not None:
        ms_text = ("%.5f" % bb.best.ms).rstrip("0").rstrip(".")
        assert ms_text in texts["stage"], "stage 里没有冠军 ms=%s" % ms_text
        assert bb.best.tag in texts["stage"]


def _stage_spec(state: str) -> C.StageSpec:
    """三种 stage 状态的测试夹具（P2 由 tools/registry 生成 StageSpec）。

    prompt_template 用仓库里真实存在的模板文件（no_candidate/has_candidate/
    has_champion），门与产物是 S 阶段契约的最小形状 —— 只为验证「三态渲染不同」。
    """
    purpose = {
        "no_candidate": "还没有候选：先出题/读卡",
        "has_candidate": "有候选待实现：落地变体并登记",
        "has_champion": "已有冠军：归因、验证、守住冠军",
    }[state]
    return C.StageSpec(
        id=C.StageId.S4_IMPLEMENT,
        purpose=purpose,
        requires=(C.ArtifactKind.ROOFLINE_SNAPSHOT,),
        tools=("isa_probe", "pmc_counters"),
        produces=(C.ArtifactKind.IMPL_CODE, C.ArtifactKind.BUILD),
        gate="s4_implement_gate",
        fallback=C.Fallback(retry_max=1, goto=C.StageId.S2_ROUTE, mark_refuted=True),
        prompt_template="Plugins/ops/prompts/stages/%s.md" % state,
    )


@pytest.mark.parametrize("name", CARDS)
def test_stage_three_states_render_differently(name):
    item = _built(name)
    bb = item["bb"]
    # 三态分别对应 3 个不同阶段（S1 出题 / S4 实现 / S6 沉积）
    stages = (C.StageId.S1_PROFILE, C.StageId.S4_IMPLEMENT, C.StageId.S6_SEDIMENT)
    states = ("no_candidate", "has_candidate", "has_champion")
    texts = []
    for stage, state in zip(stages, states):
        spec = _stage_spec(state)
        assert (REPO / spec.prompt_template).is_file(), "夹具模板不存在：%s" % spec.prompt_template
        view = dataclasses.replace(bb, stage=stage)
        text = shadow.render_stage(view, spec)
        assert len(text.splitlines()) <= 60
        texts.append(text)
    assert len(set(texts)) == 3, "stage 三态渲染结果相同（`stage_prompt` 的硬验收是必须不同）"
    assert "## 1. 目标" in texts[0] and "## 4. 本 stage 必需" in texts[0]


# ---------------------------------------------------------------------------
# 4. 对账：diff 清单必须每条有解释
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", CARDS)
def test_shadow_compare_explains_every_diff(name, capsys):
    item = _built(name)
    card = item["card"]
    before = _snapshot(card)
    rep = shadow.shadow_compare(card)

    assert rep["ok"] is True, "对账有 unexplained diff：%r" % [
        diff for diff in rep["diffs"] if diff["status"] == "unexplained"]
    assert rep["counts"]["unexplained"] == 0
    assert rep["counts"]["explained"] > 0, \
        "真实卡必然有字段缺口（枚举/账本截断），diff_zero=True 反而说明对账没跑"
    assert rep["diff_zero"] is False

    for diff in rep["diffs"]:
        assert diff["status"] in ("match", "explained", "unexplained")
        assert diff["sources"], "diff 没写来源：%r" % (diff,)
        if diff["status"] != "match":
            assert diff["explain"].strip(), "不一致但没解释：%r" % (diff,)

    # must-match 组（roofline 同源）必须全 match
    must = [diff for diff in rep["diffs"] if diff["key"] in shadow._MUST_MATCH]
    assert must and all(diff["match"] for diff in must), must

    # 视图行数 / 渲染哈希：报告里的哈希必须与现渲染一致（报告不撒谎）
    for view, meta in rep["views"].items():
        assert meta["within_limit"] and meta["lines"] <= meta["limit"]
        assert meta["sha256"] == hashlib.sha256(
            render_view(item["bb"], view).encode("utf-8")).hexdigest()

    # 缺口清单：P2 接入顺序的材料，必须覆盖已知的硬缺口
    gap_ids = {gap["id"] for gap in rep["gaps"]}
    assert {"next_action", "binding_enum", "denominator_legacy", "stage_spec_source",
            "evidence_freshness"} <= gap_ids
    assert all(gap.get("p2") for gap in rep["gaps"]), "gap 必须写 P2 怎么接"

    # 对账只读：跑完卡面不变
    assert _snapshot(card) == before


# ---------------------------------------------------------------------------
# 5. plan 注入（P2 由 loop.py 注入 nextstep 的结果）
# ---------------------------------------------------------------------------


def test_plan_injection_maps_run_and_stop():
    card = _card("op-moe-layer-l1")
    run_plan = {
        "action": "ab_test",
        "reason": "有候选待跑：impl-a",
        "cmd": "python3 -I Plugins/ops/engine/loop.py -C Plugins/ops/skills/op-moe-layer-l1 run impl-a",
        "n_pending": 3,
    }
    bb = shadow.build_blackboard(card, plan=run_plan)
    assert bb.validate() == []
    assert bb.next_action is not None and bb.next_action.kind is C.ActionKind.RUN
    assert bb.next_action.command == run_plan["cmd"]
    assert bb.stop.should_stop is False and bb.stop.action == "continue"

    stop_plan = {
        "action": "stop",
        "reason": "性能目标达标：带宽 74.8% / 70%",
        "detail": {"perf_targets": {"verdict": "met"}},
    }
    bb2 = shadow.build_blackboard(card, plan=stop_plan)
    assert bb2.validate() == []
    assert bb2.stop.should_stop is True
    assert bb2.stop.reason == "achieved" and bb2.stop.action == "finish"
    assert bb2.next_action is not None and bb2.next_action.kind is C.ActionKind.FINISH

    # ActionKind 缺 implement/explore：不许硬塞，必须显式告警 + next_action=None
    implement_plan = {"action": "implement", "reason": "实现 variant", "cmd": "make"}
    bb3 = shadow.build_blackboard(card, plan=implement_plan)
    assert bb3.validate() == []
    assert bb3.next_action is None
    assert any("ActionKind" in warning for warning in bb3.warnings)


# ---------------------------------------------------------------------------
# 6. 降级：没有分母的卡也必须能构建/渲染（不编数字）
# ---------------------------------------------------------------------------


def test_card_without_denominator_renders_unknown():
    card = _card("op-silu-mul")
    if not (card / "roofline.json").is_file():
        pytest.skip("silu 卡不在仓库里")
    view = shadow.roofline_view(card)
    bb = shadow.build_blackboard(card, roofline=view)
    assert bb.validate() == []
    roof = bb.roofline
    if view.get("achievable_tf") is None:
        assert roof is not None and roof.denominator_policy == "unknown"
        assert roof.achievable_tf is None and roof.achieved_tf is None
        assert "分母=unknown" in shadow.render_brief(bb)
        assert "achieved=—" in shadow.render_status(bb)
    # 无论如何：渲染行数契约与合法 id
    assert len(shadow.render_stage(bb).splitlines()) <= 60
    assert bb.spec.shapes and all(bb.spec.shapes)


# ---------------------------------------------------------------------------
# 7. 边界：缺 base.json / 缺 knowledge 也不许炸（用真实卡的临时副本）
# ---------------------------------------------------------------------------


def test_build_tolerates_missing_optional_artifacts(tmp_path):
    import shutil

    src = _card("op-silu-mul")
    if not src.is_dir():
        pytest.skip("silu 卡不存在")
    dst = tmp_path / src.name
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("runs", "__pycache__"))
    # 去掉所有"可选知识"：只剩 roofline + candidates + contract/shapes
    for rel in ("knowledge/best_known.json", "baselines/base.json", "roofline.json"):
        path = dst / rel
        if path.exists():
            path.unlink()
    bb = shadow.build_blackboard(dst)
    assert bb.validate() == [], bb.validate()
    assert bb.roofline is None
    assert bb.best is None
    assert any("best=None" in warning or "冠军缺失" in warning for warning in bb.warnings)
    assert len(shadow.render_brief(bb).splitlines()) <= 60
