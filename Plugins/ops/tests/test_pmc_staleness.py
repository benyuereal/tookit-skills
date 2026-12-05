# -*- coding: utf-8 -*-
"""P13（2026-12-05）：算子更新后 PMC 数据必须失效。

## 业主提的反例
「如果算子更新了，PMC 数据可能失效了，还需要考虑到这一点」

## 实测出来的两层缺口

**① PMC 自己的指纹不覆盖 kernel 源码**
`pmc_tools._card_source_files` 只认：
  pmc_kernel_driver.py + baselines/impl.py + baselines/kernels.py
但 `impl.py` 是 **ctypes 适配器**（内容稳定），真正跑在 GPU 上的是
`kernels/` 下的 .hip/.cpp 编出来的 .so。
实测 op-moe-layer-l1：`kernels/moe_ops.cpp`（1636B，13:23）根本不在
profiled_files 里 → `profiled_source_sha256` 一直是 02679bad 不变，
**数据可能已失效，指纹却说它有效**。

**② 台账的方向指纹看不见「同方向改实现」**
`ctx._direction_fingerprint` 只读 candidates.yaml 的 direction。
同一 direction 下调 tile / 改 swizzle / 换 LDS 布局，方向指纹不变，
但时间分布整体变。

## 修法
- 底层：`_card_source_files` 纳入 kernels/ 下 .hip/.cpp/.cu/.so
- 上层：台账在记录时刻快照 kernel 源码 hash，判定时逐文件比对
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


CTX = _load("_ctx_p13", ROOT / "Plugins/ops/engine/ctx.py")
GATE = _load("_gate_p13", ROOT / "Plugins/ops/hooks/ops_gate.py")
PMCT = _load("_pmct_p13", ROOT / "scripts/pmc_tools.py")


def _card(tmp_path):
    c = tmp_path / "card"
    for d in ("kernels", "runs/pmc"):
        (c / d).mkdir(parents=True, exist_ok=True)
    (c / "candidates.yaml").write_text(
        "candidates:\n- id: a\n  direction: native-kernel-segment\n", encoding="utf-8")
    (c / "kernels/moe_ops.cpp").write_text("// v1\n", encoding="utf-8")
    (c / "runs/pmc/t.json").write_text("{}", encoding="utf-8")
    return c


# ── 底层：PMC 指纹覆盖 kernel 源码 ──────────────────────────
def test_pmc_fingerprint_covers_kernel_source(tmp_path):
    c = _card(tmp_path)
    fs = PMCT._card_source_files(str(c))
    rels = [f["rel"] for f in fs]
    assert any("moe_ops.cpp" in r for r in rels), \
        "kernels/ 源码必须在指纹覆盖内，否则失效检测失灵：%r" % rels


def test_pmc_fingerprint_changes_when_kernel_changes(tmp_path):
    c = _card(tmp_path)
    fp1 = PMCT._profiled_source_sha256(PMCT._card_source_files(str(c)))
    (c / "kernels/moe_ops.cpp").write_text("// v2 改了 tile\n", encoding="utf-8")
    fp2 = PMCT._profiled_source_sha256(PMCT._card_source_files(str(c)))
    assert fp1 != fp2, "kernel 改了指纹必须变"


def test_pmc_fingerprint_ignores_shared_reference(tmp_path):
    """kernels/reference/ 是参考资料，不该搅动指纹。"""
    c = _card(tmp_path)
    fp1 = PMCT._profiled_source_sha256(PMCT._card_source_files(str(c)))
    (c / "kernels/reference").mkdir()
    (c / "kernels/reference/x.hip").write_text("// ref\n", encoding="utf-8")
    fp2 = PMCT._profiled_source_sha256(PMCT._card_source_files(str(c)))
    assert fp1 == fp2, "reference/ 下不该纳入"


# ── 上层：台账的源码新鲜度 ──────────────────────────────
def test_ledger_records_source_snapshot(tmp_path):
    c = _card(tmp_path)
    CTX.record_tool_use(c, tool="kernel_trace", evidence="runs/pmc/t.json")
    led = CTX.load_ctx(c)["tool_ledger"]
    assert led[-1]["source_snapshot"].get("moe_ops.cpp"), led[-1]


def test_operator_update_invalidates_ledger(tmp_path):
    """业主提的核心反例：算子更新 ⇒ PMC 数据失效。"""
    c = _card(tmp_path)
    CTX.record_tool_use(c, tool="kernel_trace", evidence="runs/pmc/t.json",
                        valid_until_iter=99)
    # 更新实现
    (c / "kernels/moe_ops.cpp").write_text("// v2 新 tile\n", encoding="utf-8")
    ok, why, _ = CTX.tool_evidence_fresh(c, "kernel_trace")
    assert ok is False, "算子更新后必须失效"
    assert "moe_ops.cpp" in why, "理由要点名变了的文件：%s" % why


def test_new_kernel_file_invalidates_ledger(tmp_path):
    """新增实现文件（执行路径变了）也要失效。"""
    c = _card(tmp_path)
    CTX.record_tool_use(c, tool="kernel_trace", evidence="runs/pmc/t.json",
                        valid_until_iter=99)
    (c / "kernels/moe_gemm1.hip").write_text("// new\n", encoding="utf-8")
    ok, _, _ = CTX.tool_evidence_fresh(c, "kernel_trace")
    assert ok is False


def test_unchanged_source_keeps_ledger_fresh(tmp_path):
    c = _card(tmp_path)
    CTX.record_tool_use(c, tool="kernel_trace", evidence="runs/pmc/t.json",
                        valid_until_iter=99)
    ok, _, _ = CTX.tool_evidence_fresh(c, "kernel_trace")
    assert ok is True


def test_so_change_alone_does_not_invalidate(tmp_path):
    """`.so` 是编译产物，单变不算（源码没变就是同一份实现）。"""
    c = _card(tmp_path)
    CTX.record_tool_use(c, tool="kernel_trace", evidence="runs/pmc/t.json",
                        valid_until_iter=99)
    (c / "kernels/libmoe.so").write_bytes(b"\x7fELF")
    ok, _, _ = CTX.tool_evidence_fresh(c, "kernel_trace")
    assert ok is True


# ── 门禁消费 ────────────────────────────────────────────
def test_gate_allows_when_ledger_is_fresh(tmp_path):
    c = _card(tmp_path)
    CTX.record_tool_use(c, tool="kernel_trace", evidence="runs/pmc/t.json",
                        valid_until_iter=99)
    assert GATE._reusable_trace_reason(str(c)), "台账有效时应给出复用理由"


def test_gate_blocks_when_operator_updated(tmp_path):
    c = _card(tmp_path)
    CTX.record_tool_use(c, tool="kernel_trace", evidence="runs/pmc/t.json",
                        valid_until_iter=99)
    (c / "kernels/moe_ops.cpp").write_text("// v2\n", encoding="utf-8")
    assert GATE._reusable_trace_reason(str(c)) == "", "算子更新后不该认可复用"


def test_gate_no_ledger_means_no_reuse(tmp_path):
    c = _card(tmp_path)
    assert GATE._reusable_trace_reason(str(c)) == ""
