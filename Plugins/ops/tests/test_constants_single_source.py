# -*- coding: utf-8 -*-
"""P1-D：硬件/分母常量**单源** + 四消费方走 `roofline_view` 的**同源断言**。

## 守什么（P0-E 审计风险 2 + P0-A 未迁移消费方）

1. **常量只在 `engine/constants.py` 定义**：CU 数 / 带宽四档 / VGPR·LDS 预算
   在 engine/ + scripts/ 里不许再有第二份字面量（P0-E：`CU_COUNT` 散在 12 文件、
   `BW_PEAK` 1680/1730/1965/1692 混用、VGPR 196608/262144 并存）；
2. **值与权威源一致**：constants.yaml / bw-ladder.yaml / inspect_so.py，
   漂移了要红（否则「单源」只是换个地方写死）；
3. **四消费方与 summary/status 同一个数**：strategy 的 `performance.util`、
   escalation 的 `achieved_ratio`、nextstep 的 A4 `route_eval ratio`、
   status 的 stage 块 gap/可及率、persist faststart 的 `util=` ——
   全部等于 `perf_targets.roofline_view(card)["util"]`；
4. **不回落旧字段**：roofline.json 的存量 `achieved_tf`（54.73 那类）
   与 roofline_inputs 的同范围实测冲突时，所有消费方都用 view（≈89.67/213.9
   = 41.9%），没有一处再出现 25.6%。
"""
import importlib.util
import io
import json
import re
import sys
import tokenize
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
SCRIPTS = REPO / "scripts"
ENGINE_AND_SCRIPTS = [ENGINE, SCRIPTS]

if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load("_p1d_constants", ENGINE / "constants.py")
PT = _load("_p1d_perf_targets", ENGINE / "perf_targets.py")
NS = _load("_p1d_nextstep", ENGINE / "nextstep.py")
ES = _load("_p1d_escalation", ENGINE / "escalation.py")
ST = _load("_p1d_strategy", ENGINE / "strategy.py")
SP = _load("_p1d_stage_prompt", ENGINE / "stage_prompt.py")
RS = _load("_p1d_results_schema", SCRIPTS / "results_schema.py")
EF = _load("_p1d_efficiency", SCRIPTS / "efficiency.py")

#: 禁止在 engine/scripts 里再出现的**数值字面量**（tokenize 只认 NUMBER，
#: 注释/docstring 里的历史说明不算）。
#: 1730 = 带宽 2:1 档；196608 = 768-VGPR 预算 = 4 SIMD×64 lane×768。
_BANNED_NUMBERS = {"1730", "196608", "262144"}

#: 有据可查的例外：selftest 的**固定假数据**（不是生产分母）。
_BANNED_ALLOW = {
    (Path("Plugins/ops/engine/floor.py"), "1730"):
        "floor.py::_fake_ladder 的 selftest 假阶梯（固定输入，不是分母）",
}


def _walk_py():
    for root in ENGINE_AND_SCRIPTS:
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            yield path


def _rel(path: Path) -> Path:
    return path.relative_to(REPO)


# ══════════════════════════════════════════════════════════════════
# 1. 值与权威源一致（防「单源」变成另一处写死）
# ══════════════════════════════════════════════════════════════════

def test_cu_and_resource_constants_match_yaml():
    """CU 数 / wave / VGPR 文件 / LDS 预算 == op-roofline/constants.yaml。"""
    c = yaml.safe_load(
        (REPO / "Plugins/ops/skills/op-roofline/constants.yaml")
        .read_text(encoding="utf-8"))["compute"]
    assert C.CU_COUNT == c["cu_count"]["value"]
    assert C.WAVE_SIZE == c["wave_size"]["value"]
    assert C.VGPR_PER_CU == c["vgpr_per_cu"]["value"]
    assert C.LDS_BUDGET == c["lds_per_cu"]["value"] * 1024
    assert C.LDS_PER_CU == C.LDS_BUDGET


def test_bw_tiers_match_ladder():
    """四档 achievable 带宽 == op-atlas/bw-ladder.yaml（不许混用/取平均）。"""
    lad = yaml.safe_load(
        (REPO / "Plugins/ops/op-atlas/bw-ladder.yaml").read_text(encoding="utf-8"))
    layer_of = {"read_only": "2_read_only", "write_only": "2_write_only",
                "rw_1to1": "2_rw_1to1", "rw_2to1": "2_rw_2to1"}
    assert set(C.BW_PEAK_BY_MODE) == set(layer_of)
    for mode, layer in layer_of.items():
        assert C.bw_peak_gbs(mode) == lad["layers"][layer]["achievable"], mode
    # 纯读档与 constants.yaml 的 stream_read_peak 同步（2026-11-26：1965→1870）
    consts = yaml.safe_load(
        (REPO / "Plugins/ops/skills/op-roofline/constants.yaml")
        .read_text(encoding="utf-8"))["memory"]
    assert C.bw_peak_gbs("read_only") == consts["stream_read_peak"]["value"]
    # 作废值不许再当档位：1965 只作历史记录
    assert 1965 not in {float(v) for v in C.BW_PEAK_BY_MODE.values()}
    assert C.BW_PEAK_LEGACY["read_only_1965"] == 1965.0


def test_vgpr_budget_matches_calibration_tool():
    """196608 的唯一校准来源 = op-hip-compile/inspect_so.py::VGPR_BUDGET。"""
    text = (REPO / "Plugins/ops/skills/op-hip-compile/inspect_so.py").read_text(
        encoding="utf-8")
    m = re.search(r"(?m)^VGPR_BUDGET\s*=\s*(\d+)", text)
    assert m, "inspect_so.py 找不到 VGPR_BUDGET"
    assert C.VGPR_BUDGET == int(m.group(1)) == 196608
    # 非 768 模式预算 = 文件大小常数；768 模式下单线程上限 768
    assert C.VGPR_BUDGET_NON_768 == C.VGPR_PER_CU
    assert C.VGPR_PER_THREAD_768 == C.VGPR_BUDGET // (4 * 64)
    # 262144 是把 CU 数乘进寄存器堆的错误推导，不许当预算
    assert C.VGPR_BUDGET != 262144


def test_snapshot_declares_sources():
    """所有常数都带来源；两个权威源都读到了（真臂里同布局也读得到）。"""
    snap = C.snapshot()
    assert snap["available"] is True, snap["missing"]
    assert snap["missing"] == []
    assert snap["sources"]["cu_count"].startswith("yaml:")
    assert snap["sources"]["vgpr_budget"].startswith("calibrated:")
    for mode in C.BW_MODES:
        assert snap["sources"]["bw_peak_by_mode.%s" % mode].startswith("yaml:")


def test_bw_mode_selection_by_read_write_ratio():
    """读写比不同必须换档；不许拿单一下载当所有算子分母。"""
    assert C.bw_mode_for_rw(2, 1) == "rw_2to1"
    assert C.bw_mode_for_rw(1, 1) == "rw_1to1"
    assert C.bw_mode_for_rw(2, 2) == "rw_1to1"
    assert C.bw_mode_for_rw(3, 1) == "read_only"
    assert C.bw_mode_for_rw(1, 3) == "write_only"
    assert C.bw_peak_for_rw(2, 1) == 1730.0
    # ladder 原 key / 历史别名都能取
    assert C.bw_peak_gbs("2_rw_2to1") == 1730.0
    assert C.bw_peak_gbs("r_only") == 1870.0
    with pytest.raises(KeyError):
        C.bw_peak_gbs("nominal")


# ══════════════════════════════════════════════════════════════════
# 2. 不许在 engine/ + scripts/ 里再写一份
# ══════════════════════════════════════════════════════════════════

_DECL_PATTERNS = [
    re.compile(r"(?m)^\s*CU_COUNT\s*=\s*\d+"),
    re.compile(r"(?m)^\s*(?:VGPR_BUDGET|VGPR_BUDGET_NON_768|VGPR_PER_CU|"
               r"LDS_BUDGET|LDS_PER_CU|WAVE_CAP_PER_CU|WAVE_SIZE)\s*="),
    re.compile(r"(?m)^\s*(?:BW_PEAK[A-Z_]*|PEAK_BW_GBS)\s*="),
    re.compile(r"def\s+\w+\([^)]*\b(?:cu|num_cu)\s*=\s*64\b"),
    re.compile(r"def\s+\w+\([^)]*\b(?:vgpr_budget|lds_budget)\s*=\s*\d+"),
]


def test_no_constant_redeclaration_outside_single_source():
    """`CU_COUNT = 64` / `vgpr_budget=196608` 这类**定义**只允许在 constants.py。"""
    bad = []
    for path in _walk_py():
        if path == ENGINE / "constants.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in _DECL_PATTERNS:
            for m in pat.finditer(text):
                line = text[:m.start()].count("\n") + 1
                bad.append("%s:%d: %s" % (_rel(path), line,
                                          text.splitlines()[line - 1].strip()))
    assert bad == [], "发现常量重复定义（应 import engine/constants.py）：\n" + \
        "\n".join(bad)


def test_no_banned_literals_in_engine_scripts_code():
    """`1730` / `196608` / `262144` 不许作为代码字面量散落（注释/docstring 豁免）。"""
    bad = []
    for path in _walk_py():
        if path == ENGINE / "constants.py":
            continue
        try:
            toks = list(tokenize.generate_tokens(io.StringIO(
                path.read_text(encoding="utf-8", errors="ignore")).readline))
        except (tokenize.TokenError, IndentationError):   # pragma: no cover
            continue
        for tok in toks:
            if tok.type == tokenize.NUMBER and tok.string in _BANNED_NUMBERS:
                key = (_rel(path), tok.string)
                if key in _BANNED_ALLOW:
                    continue
                bad.append("%s:%d: %s" % (_rel(path), tok.start[0], tok.line.strip()))
    assert bad == [], "以下位置仍把常量当裸字面量用：\n" + "\n".join(bad)


def test_scripts_consume_single_source_defaults():
    """results_schema / efficiency 的默认参数必须就是 constants 的值。"""
    import inspect
    sig = inspect.signature(RS._derive_one)
    assert sig.parameters["cu"].default == C.CU_COUNT
    assert sig.parameters["vgpr_budget"].default == C.VGPR_BUDGET
    assert sig.parameters["lds_budget"].default == C.LDS_BUDGET
    assert sig.parameters["wave_cap"].default == C.WAVE_CAP_PER_CU
    assert RS.CU_COUNT == C.CU_COUNT
    assert RS.LDS_BUDGET == C.LDS_BUDGET
    assert RS.VGPR_MAX == C.VGPR_PER_THREAD_768

    sig2 = inspect.signature(EF.derive_occupancy)
    assert sig2.parameters["cu"].default == C.CU_COUNT
    assert sig2.parameters["vgpr_budget"].default == C.VGPR_BUDGET
    assert sig2.parameters["lds_budget"].default == C.LDS_BUDGET


# ══════════════════════════════════════════════════════════════════
# 3. 四消费方 ≡ roofline_view（同一张卡、同一个数）
# ══════════════════════════════════════════════════════════════════

#: 病情卡：roofline.json 存量 `achieved_tf=54.73`（旧口径漂移值，对应
#: 25.6%），但 roofline_inputs 声明了**同范围实测** measured_us=95.8
#: → 冻结口径 achieved=89.67 TF / achievable=213.9 TF → util=41.9%。
STALE_ROOF = {
    "shape": "pub-2048",
    "binding": "grid_quantization",
    "achieved_tf": 54.73,                 # 旧实现会拿它当分子 → 25.6%
    "achievable_tf": 90.0,                # 新 schema：结构上限
    "achievable_tf_dense_reference": 213.9,
    "flops": 8589934592,
    "gap": 2.39,
    "ceiling": {"kind": "cta_per_cu_bound", "max_tf_at_current_grid": 90.0,
                "occupancy_bound_tf": 90.0},
}
STALE_INPUTS = {
    "shapes": {"pub-2048": {"measured_us": 95.8}},
    "kwargs": {"achievable_tf": 213.9, "achievable_basis": "same_shape_measured",
               "achievable_source": "同形状 dense graph replay 实测"},
}


def _stale_card(tmp_path, name="op-moe-layer-l1"):
    card = tmp_path / name
    card.mkdir(parents=True, exist_ok=True)
    (card / "roofline.json").write_text(json.dumps(STALE_ROOF),
                                        encoding="utf-8")
    (card / "roofline_inputs.json").write_text(json.dumps(STALE_INPUTS),
                                               encoding="utf-8")
    (card / "candidates.yaml").write_text(
        yaml.safe_dump({"defaults": {}, "candidates": [], "directions": []},
                       allow_unicode=True), encoding="utf-8")
    (card / "baselines").mkdir(exist_ok=True)
    (card / "baselines" / "kernels.py").write_text(
        "import triton\n@triton.jit\n", encoding="utf-8")
    (card / "baselines" / "base.json").write_text(
        json.dumps({"base": "impl-x", "ms": 0.15}), encoding="utf-8")
    return card


def test_premise_view_ignores_stale_achieved(tmp_path):
    """前提：view 用同范围实测（41.9%），并显式告警旧值 54.73。"""
    view = PT.roofline_view(_stale_card(tmp_path))
    assert view["util"] is not None
    assert abs(view["util"] - 89.67 / 213.9) < 1e-3
    assert abs(view["util"] - 54.73 / 213.9) > 0.10
    assert any("54.73" in str(w) for w in view["warnings"])
    # 与旧字段的 25.6% 明确不同
    assert abs(view["util"] * 100 - 25.6) > 10


@pytest.fixture()
def card(tmp_path):
    return _stale_card(tmp_path)


def test_strategy_util_equals_roofline_view(card):
    """消费方①：strategy 的 performance.util（persist faststart 渲染的就是它）。"""
    view = PT.roofline_view(card)
    d = ST.detect(card)
    assert d["performance"]["util"] == round(view["util"], 3), d["performance"]
    assert d["performance"]["source"] == "perf_targets.roofline_view"
    assert abs(d["performance"]["util"] - 0.256) > 0.05   # 不是旧值 54.73/213.9


def test_escalation_achieved_ratio_equals_roofline_view(card):
    """消费方②：escalation 的 achieved_ratio（P 层路由用）。"""
    view = PT.roofline_view(card)
    bn = ES._bottleneck(card)
    assert bn["achieved_ratio"] is not None
    assert bn["achieved_ratio"] == pytest.approx(view["util"], rel=1e-9)
    assert bn["compute_util"] == pytest.approx(view["util"], rel=1e-9)


def test_nextstep_route_hint_equals_roofline_view(card):
    """消费方③：A4 路线分流门的 ratio/gap（nextstep）。"""
    view = PT.roofline_view(card)
    hint = NS._route_eval_hint(card)
    assert hint["needed"] is True, hint
    assert hint["ratio"] == round(view["util"], 4), hint
    assert hint["gap"] == view["gap"], hint
    assert hint.get("source") == "perf_targets.roofline_view"


def test_route_hint_does_not_fall_back_to_raw_fields(tmp_path):
    """view 判定不了（achieved > achievable）→ 不许回落 roofline.json 的旧字段。"""
    card = tmp_path / "broken"
    card.mkdir()
    (card / "roofline.json").write_text(json.dumps({
        "achieved_tf": 89.67, "achievable_tf": 50.0, "gap": 2.39,
    }), encoding="utf-8")
    (card / "candidates.yaml").write_text("candidates: []\n", encoding="utf-8")
    hint = NS._route_eval_hint(card)
    assert hint["needed"] is False, hint
    assert hint.get("ratio") is None, hint


def test_stage_prompt_gap_and_ratio_equal_roofline_view(card):
    """消费方④：status 的 stage 块（gap / 可及率）与 view 同源。"""
    view = PT.roofline_view(card)
    fields = SP.build_fields(card, {})
    assert float(fields["achieve_ratio"]) == pytest.approx(view["util"], rel=1e-9)
    assert float(fields["gap"]) == pytest.approx(view["gap"], rel=1e-9)


def test_status_stage_block_uses_frozen_view(card, monkeypatch):
    """`loop.py status` 渲染的 stage 块（gap / 可及率）= roofline_view。

    status 的 stage 块由 `stage_prompt.render_stage_block` 渲染；这里锁
    「status 屏上的可及率」与「性能目标/brief 的可及率」是同一个数：
    has_candidate 阶段模板里 `gap {{gap}} ｜ 可及率 {{achieve_ratio}}` 必须
    等于 view 的 gap/util（旧口径会渲染 54.73/213.9 = 0.256）。
    """
    import contextlib
    loop = _load("_p1d_loop", ENGINE / "loop.py")

    class _FakeNS:
        @staticmethod
        def plan_next(_card):
            return {"action": "implement", "task_type": "implement",
                    "detail": {}, "cmd": "true", "reason": "实现一个变体"}

        @staticmethod
        def read_records(_card):
            return []

    # P3.3：_nextstep 随视图命令搬到 engine/loop_views.py（loop.py 只做 re-export）
    monkeypatch.setattr(loop._MODS["views"], "_nextstep", lambda: _FakeNS)
    view = PT.roofline_view(card)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        loop.cmd_status(SimpleNamespace(card=card))
    out = buf.getvalue()
    m = re.search(r"gap ([0-9.]+) ｜ 可及率 ([0-9.]+)", out)
    assert m, out[:2000]
    assert float(m.group(2)) == pytest.approx(view["util"], rel=1e-9)
    assert float(m.group(1)) == pytest.approx(view["gap"], rel=1e-9)
    assert "0.255" not in m.group(2)      # 旧口径 54.73/213.9 不许出现在 status


def test_persist_faststart_util_equals_roofline_view(card):
    """persist 的 faststart 顶部 `util=` 与 view 同源（经 strategy，但不是旧算法）。"""
    persist = _load("_p1d_persist", ENGINE / "persist.py")
    txt = persist._render_faststart({"card_dir": card})
    m = re.search(r"util=([0-9.]+)", txt)
    if m is None:                     # plan_next 不可用时会提前返回，只查不崩
        assert "faststart 生成失败" in txt or "优化策略" not in txt, txt
        return
    view = PT.roofline_view(card)
    assert float(m.group(1)) == round(view["util"], 3), (m.group(1), view["util"])
