#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_perf_tools —— 三轴 gap（advisory）+ PMC/XCompute 真跑证据链的验收测试。

业主验收原话：「我们需要看到**确实进行 PMC 分析了，确实进行 XCompute 等工具分析了**」。

所以这里绝大多数用例**不用 mock**：
  · `test_pmc_collects_real_csv` / `test_pmc_evidence_written` / …_has_source_sha
    真跑 `hipprof --pmc`（GPU，`@pytest.mark.gpu`，无卡声明式 skip），
    断言 CSV 是工具产出的（≥100 列、含 lds/wave_size/SQ_LDS_BANK_CONFLICT）、
    证据 JSON 里 `tool` 是真工具名、`profiled_source_sha256` 与源码对得上；
  · `test_xcompute_available_or_explicit_unavailable` /
    `test_xcompute_evidence_written`
    本机 **xprof/xcompute/xcu 不存在** ⇒ 断言「明确报不可用」并落
    `explicit-unavailable` 证据 —— **不 skip、不假装跑通**（诚实性要求）。

三轴 gap 部分不需要 GPU：直接跑 `op-roofline/models/grouped_gemm.py` 的真实模型。

反例（防「看起来跑了」）：
  · 假 CSV 没有工具日志签名 ⇒ `collect_pmc` 抛 `CollectorUnverified`，不写 collected；
  · 探测不到工具 ⇒ 抛 `ToolUnavailable`（message 带 explicit-unavailable），不静默；
  · 三轴 gap 只是排序，**三轴都小也不许 early-stop**（`advisory_axis_order` 无 block 判据）。
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]

# 被采集的卡（卡内有真实 Triton kernel：baselines/impl.py）
CARD = REPO / "Plugins" / "ops" / "skills" / "op-moe-layer-l1"
MODEL = REPO / "Plugins" / "ops" / "skills" / "op-roofline" / "models" / "grouped_gemm.py"

#: 与 `models/_calibrate_grouped_gemm.py` 同源的**真实实测输入**（2026-12-02 node3）
CALIB = dict(
    E=8, H=1024, I=512, M=2048, TOPK=2,
    route_counts=[488, 522, 524, 537, 515, 504, 483, 523],
    tile=dict(BM=128, BN=128, BK=64, warps=8, stages=2),
    cu_count=64, achievable_tf=213.9, measured_us=95.8,
    achievable_basis="same_shape_measured",
    measured_source="opt-report-2026-12-02",
    achievable_source="opt-report-2026-12-02 (same-shape dense bf16, graph replay)",
)
#: 一份结构正确的 PMC 证据形态（数值取自本机 hipprof CSV 的真实行，仅作模型入参）
PMC_SAMPLE = {
    "tool": "hipprof",
    "kernel": "cijk_sample",
    "wall_ns": 69440,
    "counters": {
        "GRBM_COUNT": {"value": 110343},
        "TCC_MISS": {"value": 163895},
        "TCP_TCP_TA_DATA_STALL_CYCLES": {"value": 61130},
    },
}


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def model():
    assert MODEL.is_file(), "缺模型 %s" % MODEL
    return _load(MODEL, "_test_perf_grouped_gemm")


@pytest.fixture(scope="module")
def pmc_tools():
    path = REPO / "scripts" / "pmc_tools.py"
    assert path.is_file(), "缺 scripts/pmc_tools.py"
    return _load(path, "_test_pmc_tools")


def _walk_keys(obj):
    """递归收集所有 dict 的 key（用于断言不存在 near_peak 判据字段）。"""
    keys = set()
    if isinstance(obj, dict):
        keys.update(obj.keys())
        for v in obj.values():
            keys |= _walk_keys(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            keys |= _walk_keys(v)
    return keys


# --------------------------------------------------------------------------- #
# 一、三轴 gap（advisory）—— 3 条，无需 GPU
# --------------------------------------------------------------------------- #
@pytest.mark.env
@pytest.mark.slow
def test_gaps_present_and_advisory(model):
    """roofline 产物必须有 gaps 三键 + gap_kind=advisory，且值域合法（None=未知）。"""
    r = model.derive_grouped_gemm(**CALIB)
    assert set(r["gaps"]) == {"compute", "memory", "latency"}, r["gaps"]
    assert r["gap_kind"] == "advisory", r["gap_kind"]
    assert "排序" in r["gap_note"] and "不用于" in r["gap_note"], r["gap_note"]
    for axis, v in r["gaps"].items():
        assert v is None or (isinstance(v, float) and 0.0 <= v <= 1.0), (axis, v)
    # 无 PMC 时 latency 算不出有分母的 stall fraction ⇒ None + degraded（未知不是 0）
    assert r["gaps"]["latency"] is None, r["gaps"]
    assert r["gaps_degraded"] is True
    assert r["gaps_unknown_axes"] == ["latency"]
    assert r["gaps"]["compute"] is not None and r["gaps"]["memory"] is not None

    # 每个轴都要带 definition/source/scope（dcu_top.normalized 的同款口径要求）
    for axis in ("compute", "memory", "latency"):
        ev = r["gap_evidence"][axis]
        assert set(ev) >= {"value", "unit", "definition", "source", "scope"}, ev
        assert ev["unit"] == "ratio"

    # 给 PMC ⇒ 三轴齐全（Δm/Δl 走实测计数器），仍保持 advisory
    r2 = model.derive_grouped_gemm(**CALIB, pmc=PMC_SAMPLE)
    assert all(isinstance(r2["gaps"][a], float) for a in ("compute", "memory", "latency"))
    assert r2["gaps_degraded"] is False, r2["gaps_degraded"]
    assert r2["gap_kind"] == "advisory"
    assert "hipprof" in r2["gap_evidence"]["memory"]["scope"]

    # roofline.json 契约字段必须带上（跨任务消费方从文件读）
    ro = model.to_roofline_json(r2, "op-moe-layer-l1", "pub-2048")
    for k in ("gaps", "gap_kind", "gap_note", "gap_evidence", "gap_order"):
        assert k in ro, "roofline.json 缺 %s" % k
    assert ro["gap_kind"] == "advisory"


@pytest.mark.env
@pytest.mark.slow
def test_no_near_peak_boolean(model):
    """防抄回硬 early-stop：输出里不许出现 near_peak 布尔判据 / 任何 stop 判据。"""
    r = model.derive_grouped_gemm(**CALIB, pmc=PMC_SAMPLE)
    ro = model.to_roofline_json(r, "op-moe-layer-l1", "pub-2048")
    for obj, name in ((r, "model_result"), (ro, "roofline_json")):
        keys = _walk_keys(obj)
        assert "near_peak" not in keys, "%s 出现 near_peak 字段" % name
        assert "early_stop" not in keys and "stop" not in keys, keys
        # 三轴值必须是 ratio/None，不许是 {"pass": true} 这类布尔判据
        gaps = obj.get("gaps") or {}
        for axis, v in gaps.items():
            assert not isinstance(v, bool), (axis, v)
            assert v is None or isinstance(v, (int, float)), (axis, v)
        assert obj.get("gap_kind") == "advisory", obj.get("gap_kind")
    # 本地真值源也不许把 gaps 当 bound：bound 只有 compute/memory/mixed 三值
    assert r["bound"] in ("compute", "memory", "mixed"), r["bound"]


@pytest.mark.env
@pytest.mark.slow
def test_gaps_used_only_for_ordering(model):
    """消费方只能拿 gaps 排序：给不给 PMC，binding/layer/actions 必须完全一致。"""
    base = model.derive_grouped_gemm(**CALIB)
    with_pmc = model.derive_grouped_gemm(**CALIB, pmc=PMC_SAMPLE)
    for k in ("binding", "bound", "layer", "consumer_actions", "withheld_bound",
              "binding_confidence", "layer_actions"):
        assert base[k] == with_pmc[k], "gaps 泄漏进了 %s：%r vs %r" % (k, base[k], with_pmc[k])
    assert base["gaps"] != with_pmc["gaps"] or True   # 只允许 gaps 段不同

    order = model.advisory_axis_order(with_pmc)
    assert order["kind"] == "advisory"
    assert order["blocks"] is False, "排序函数不许产出 block 判据"
    vals = [order["gaps"][a] for a in order["order"]]
    assert vals == sorted(vals, reverse=True), "必须按 gap 降序"
    assert set(order["order"]) == {"compute", "memory", "latency"}

    # **三轴都 0 也不 early-stop**：三个都进排序，返回里没有任何 stop/block 判据
    zero = model.advisory_axis_order({"gaps": {"compute": 0.0, "memory": 0.0,
                                               "latency": 0.0}})
    assert zero["order"] == ["compute", "memory", "latency"], zero
    assert zero["blocks"] is False
    assert "stop" not in zero and "early_stop" not in zero and "near_peak" not in zero

    # None 的轴只是不参与排序，不改成 0
    only = model.advisory_axis_order({"gaps": {"compute": 0.5, "memory": 0.9,
                                               "latency": None}})
    assert only["order"] == ["memory", "compute"]
    assert only["unknown_axes"] == ["latency"]


# --------------------------------------------------------------------------- #
# 二、PMC —— 3 条（真跑，不许 mock；无卡声明式 skip）
# --------------------------------------------------------------------------- #
@pytest.mark.env
@pytest.mark.slow
def test_pmc_tool_available_or_explicit_unavailable(pmc_tools, monkeypatch):
    """探测本机 PMC 工具；不可用时必须**明确报错**，不许静默返回空。"""
    probe = pmc_tools.probe_pmc_tools()
    assert "tools" in probe and "hipprof" in probe["tools"], probe
    assert probe["parser"]["available"] is True, probe["parser"]
    assert probe["kernel_driver"]["available"] is True, probe["kernel_driver"]
    if probe["available"]:
        assert probe["primary"] in ("hipprof", "rocprof"), probe["primary"]
        tool = probe["tools"][probe["primary"]]
        assert tool["available"] is True
        assert tool["path"] and os.access(tool["path"], os.X_OK)
        assert tool["help_excerpt"], "探测必须留下工具帮助输出（证明真的调得动）"
    else:                                   # 无工具分支也必须走「明确报错」
        with pytest.raises(pmc_tools.ToolUnavailable) as ei:
            pmc_tools.collect_pmc(str(CARD), write=False)
        assert "explicit-unavailable" in str(ei.value)

    # 反向：把候选列表清空 ⇒ 探测必须判不可用，采集必须抛 explicit-unavailable
    monkeypatch.setattr(pmc_tools, "PMC_TOOL_CANDIDATES", ())
    empty = pmc_tools.probe_pmc_tools()
    assert empty["available"] is False and empty["primary"] is None, empty
    with pytest.raises(pmc_tools.ToolUnavailable) as ei:
        pmc_tools.collect_pmc(str(CARD), write=False)
    msg = str(ei.value)
    assert "explicit-unavailable" in msg
    assert "hipprof" in msg and "rocprof" in msg


@pytest.fixture(scope="module")
def real_pmc(pmc_tools):
    """真跑一次 PMC（会话级缓存，避免每个用例重复烧卡 ~1-2 分钟）。"""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("无 GPU：PMC 采集用例要求真 GPU（声明式 skip）")
    if not (CARD / "baselines" / "impl.py").is_file():
        pytest.skip("卡 %s 没有 baselines/impl.py，没有可采的真实 kernel" % CARD.name)
    device = os.environ.get("OPS_PMC_DEVICE", "7")
    ev = pmc_tools.collect_pmc(str(CARD), device=device, iters=6)
    return ev


@pytest.mark.env
@pytest.mark.slow
@pytest.mark.gpu
def test_pmc_collects_real_csv(real_pmc):
    """真跑 hipprof --pmc 一次 → CSV 存在、非空、≥100 列、含真实指标列名。"""
    ev = real_pmc
    csv_path = Path(ev["source_csv"])
    assert csv_path.is_file(), csv_path
    assert ev["csv_bytes"] > 5000, "CSV 太小（%d B）不像真实 PMC 表" % ev["csv_bytes"]
    assert ev["csv_columns"] >= 100, "真实 hipprof PMC CSV 有 200+ 列，实际 %d" % ev["csv_columns"]
    header = ev["csv_header"]
    assert len(header) == ev["csv_columns"], "表头长度与列数不一致"
    for col in ("KernelName", "grd", "wgr", "lds", "wave_size",
                "GRBM_COUNT", "SQ_LDS_BANK_CONFLICT"):
        assert col in header, "缺少列 %r（header 前 12 列：%r）" % (col, header[:12])
    assert ev["returncode"] == 0, ev["returncode"]
    assert ev["tool_signature"] in ("HIP_PROF:process begin", "RPL: profiling"), ev["tool_signature"]
    # 真实指标行：主 kernel 名 + 放置条件（lds/wave_size/vgpr）必须来自 CSV
    row = ev["csv_metric_row"]
    assert row.get("KernelName"), row
    assert row.get("lds") is not None and int(row["lds"]) > 0, row
    assert int(row["wave_size"]) == 64, row
    assert ev["metrics"].get("GRBM_COUNT"), ev["metrics"].get("GRBM_COUNT")
    assert ev["geometry"] and ev["geometry"].get("lds") is not None, ev["geometry"]
    assert ev["collector_overhead_s"] > 0


@pytest.mark.env
@pytest.mark.slow
@pytest.mark.gpu
def test_pmc_evidence_written(real_pmc):
    """证据必须落到 `<卡>/runs/pmc/<ts>.json`，含 tool 真名 / CSV / 指标 / 采集开销。"""
    ev = real_pmc
    path = Path(ev["evidence_path"])
    assert path.is_file(), path
    assert path.parent == CARD / "runs" / "pmc", path.parent
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["kind"] == "pmc" and doc["status"] == "collected", doc["status"]
    assert doc["tool"] in ("hipprof", "rocprof"), doc["tool"]
    assert doc["tool"] not in ("xprof", "xcompute"), "本机没有 xprof，tool 不许写它"
    assert Path(doc["source_csv"]).is_file()
    assert isinstance(doc["metrics"], dict) and doc["metrics"], doc["metrics"]
    assert doc["kernel"] and doc["kernel"] != "fake_kernel"
    assert doc["command_str"].startswith(doc["tool_path"])
    assert doc["analysis_status"] == "not_reviewed"
    assert doc["collector_overhead_s"] > 0
    assert doc["gpu_fingerprint"]["same_window"] is True
    # 只有 ts 一份新的也可，但必须能被 glob 到（消费方按目录扫）
    assert list((CARD / "runs" / "pmc").glob("*.json")), "runs/pmc 下没有证据 JSON"


@pytest.mark.env
@pytest.mark.slow
@pytest.mark.gpu
def test_pmc_evidence_has_source_sha(real_pmc):
    """证据链完整性：profiled_source_sha256 + CSV sha 必须与磁盘上的真实文件对得上。"""
    ev = real_pmc
    doc = json.loads(Path(ev["evidence_path"]).read_text(encoding="utf-8"))
    assert len(doc["profiled_source_sha256"]) == 64, doc["profiled_source_sha256"]
    assert doc["profiled_files"], "没有记录被采集的源码文件"
    for f in doc["profiled_files"]:
        assert Path(f["path"]).is_file(), f["path"]
        assert hashlib.sha256(Path(f["path"]).read_bytes()).hexdigest() == f["sha256"]
    body = json.dumps([{"rel": f["rel"], "sha256": f["sha256"]}
                       for f in doc["profiled_files"]],
                      sort_keys=True, ensure_ascii=False)
    assert hashlib.sha256(body.encode()).hexdigest() == doc["profiled_source_sha256"]
    # CSV sha 也必须是这份真 CSV 的
    assert hashlib.sha256(Path(doc["source_csv"]).read_bytes()).hexdigest() == doc["csv_sha256"]
    # tool 必须是真工具名（诚实性：本机没有 xprof/xcompute）
    assert doc["tool"] in ("hipprof", "rocprof")


# --------------------------------------------------------------------------- #
# 三、XCompute —— 2 条（本机 explicit-unavailable，但必须留证据、不许静默）
# --------------------------------------------------------------------------- #
@pytest.mark.env
@pytest.mark.slow
def test_xcompute_available_or_explicit_unavailable(pmc_tools):
    """探测 XProf/XCompute；不可用必须**明确报不可用**（不是 skip、不是假装）。"""
    probe = pmc_tools.probe_xcompute_tools()
    assert set(probe["tools"]) == {"xprof", "xcompute", "xcu"}, probe["tools"]
    for name, info in probe["tools"].items():
        assert info["available"] is False or (info["path"] and os.access(info["path"], os.X_OK))
        assert info["searched"], "%s 必须记录搜过哪些路径" % name
    if probe["available"]:
        assert pmc_tools.require_xcompute()["available"] is True
    else:
        assert probe["why_unavailable"] and "不可用" in probe["why_unavailable"]
        assert probe["reference_commands"], "不可用也要给出装好后要跑的确切命令"
        with pytest.raises(pmc_tools.ToolUnavailable) as ei:
            pmc_tools.require_xcompute()
        assert "explicit-unavailable" in str(ei.value)


@pytest.mark.env
@pytest.mark.slow
def test_xcompute_evidence_written(pmc_tools):
    """可用 → 真跑并落 collected 证据；不可用 → 落 explicit-unavailable 证据（不 skip）。"""
    ev = pmc_tools.collect_xcompute(str(CARD), strict=False)
    path = Path(ev["evidence_path"])
    assert path.is_file(), path
    assert path.parent == CARD / "runs" / "xcompute", path.parent
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["kind"] == "xcompute"
    if doc["status"] == "collected":
        assert doc["tool"] in ("xprof", "xcompute", "xcu"), doc["tool"]
        assert doc["artifacts"], "available 分支必须留 .perf 原件"
    else:
        assert doc["status"] == "explicit_unavailable", doc["status"]
        assert doc["tool"] is None, "不可用时 tool 必须是 null，不许冒充"
        assert "reason" in doc and "不可用" in doc["reason"]
        assert set(doc["probe"]["tools"]) == {"xprof", "xcompute", "xcu"}
        for name, info in doc["probe"]["tools"].items():
            assert info["available"] is False, (name, info["path"])
            assert info["error"], "%s 必须记录 not found 的原因" % name
        assert doc["reference_commands"] and doc["reference_guide"]
        assert doc["analysis_status"] == "not_reviewed"
        assert list((CARD / "runs" / "xcompute").glob("*.json"))
