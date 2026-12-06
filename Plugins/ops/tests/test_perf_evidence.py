import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m
EV = _load("_perf_evidence", ROOT / "Plugins/ops/engine/perf_evidence.py")
GATE = _load("_ops_gate_pe", ROOT / "Plugins/ops/hooks/ops_gate.py")

def _card(tmp_path, direction="native-kernel-segment"):
    c = tmp_path / "card"
    for d in ("kernels", "runs/pmc", "runs/isa", "runs/kernel-trace"):
        (c / d).mkdir(parents=True, exist_ok=True)
    (c / "kernels/moe_ops.cpp").write_text("// v1\n", encoding="utf-8")
    (c / "candidates.yaml").write_text(
        "candidates:\n- id: cand-a\n  direction: %s\n" % direction, encoding="utf-8")
    base = time.time() - 3600
    for p in c.rglob("*"):
        if p.is_file():
            os.utime(p, (base, base))
    return c

def _pmc(c, *, with_fp=True, ts="20261205T204521"):
    d = {"ts": ts, "kernel": "_gemm1_swiglu", "metrics": {"SQ_INSTS_LDS": 10}}
    if with_fp:
        src = c / "kernels/moe_ops.cpp"
        import hashlib
        d["profiled_files"] = [{"rel": "kernels/moe_ops.cpp",
                                "sha256": hashlib.sha256(src.read_bytes()).hexdigest()}]
    p = c / ("runs/pmc/%s.json" % ts)
    p.write_text(json.dumps(d), encoding="utf-8")
    os.utime(p, (time.time() - 60, time.time() - 60))
    return p

def _isa(c, name="gemm1_swiglu.ISA"):
    p = c / "runs/isa" / name
    p.write_text(".text\n v_mfma_f32_16x16x16\n ds_read_b64\n global_load_dwordx4\n"
                 " s_barrier\n s_cbranch_scc1\n v_add_f32\n", encoding="utf-8")
    os.utime(p, (time.time() - 60, time.time() - 60))
    return p

def test_isa_missing(tmp_path):
    assert EV.isa_status(_card(tmp_path))["ok"] is False

def test_isa_fresh_then_stale(tmp_path):
    c = _card(tmp_path)
    _isa(c)
    assert EV.isa_status(c)["ok"] is True
    (c / "kernels/moe_ops.cpp").write_text("// v2\n", encoding="utf-8")
    os.utime(c / "kernels/moe_ops.cpp", (time.time() + 5, time.time() + 5))
    st = EV.isa_status(c)
    assert st["ok"] is False and "ISA 早于被测源码" in st["why"]

def test_isa_sidecar_fingerprint(tmp_path):
    import hashlib
    c = _card(tmp_path)
    p = _isa(c)
    src = c / "kernels/moe_ops.cpp"
    p.with_suffix(".json").write_text(json.dumps(
        {"ts": "t", "files": [{"rel": "kernels/moe_ops.cpp",
                              "sha256": hashlib.sha256(src.read_bytes()).hexdigest()}]}),
        encoding="utf-8")
    assert EV.isa_status(c)["ok"] is True
    src.write_text("// v2\n", encoding="utf-8")
    st = EV.isa_status(c)
    assert st["ok"] is False and "moe_ops.cpp" in st["why"]

def test_check_lists_missing_kinds(tmp_path):
    c = _card(tmp_path)
    probs = EV.check(c, "native-kernel-segment")
    kinds = sorted(p["kind"] for p in probs)
    assert kinds == ["isa", "pmc"]
    msg = EV.block_message("cand-a", "native-kernel-segment", probs)
    assert "拒绝 run" in msg and "pmc_counters" in msg and "isa_probe" in msg

def test_unknown_direction_not_required(tmp_path):
    assert EV.check(_card(tmp_path), "some-new-direction") == []

def _payload(cmd, cwd):
    return {"tool_name": "Bash", "tool_input": {"command": cmd}, "cwd": str(cwd)}

def test_gate_blocks_run_without_evidence(tmp_path):
    c = _card(tmp_path)
    rc, why = GATE._perf_evidence_gate(
        _payload("python3 -I skill/Plugins/ops/engine/loop.py -C . run cand-a", c))
    assert rc == GATE.BLOCK
    assert "性能证据门" in why and "PMC" in why

def test_gate_allows_run_with_evidence(tmp_path):
    c = _card(tmp_path)
    _pmc(c)
    _isa(c)
    rc, why = GATE._perf_evidence_gate(
        _payload("python3 -I skill/Plugins/ops/engine/loop.py -C . run cand-a", c))
    assert rc == GATE.ALLOW

def test_record_isa_writes_sidecar_with_fingerprint(tmp_path):
    import hashlib
    c = _card(tmp_path)
    p = _isa(c)
    rel = EV.record_isa(c, kernel="gemm1_swiglu", text="反汇编输出")
    side = c / rel
    assert side.is_file()
    d = json.loads(side.read_text(encoding="utf-8"))
    assert d["kind"] == "isa" and d["kernel"] == "gemm1_swiglu"
    assert d["isa_file"].endswith("gemm1_swiglu.ISA")
    assert d["files"] and d["files"][0]["rel"].startswith("kernels/")
    assert EV.isa_status(c)["ok"] is True
    (c / "kernels/moe_ops.cpp").write_text("// v2 改了\n", encoding="utf-8")
    st = EV.isa_status(c)
    assert st["ok"] is False and "moe_ops.cpp" in st["why"]
