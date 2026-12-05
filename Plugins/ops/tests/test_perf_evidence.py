# -*- coding: utf-8 -*-
"""性能证据门：run 前必须有该 direction 必需的 PMC / ISA / trace（2026-12-05 业主定调）。

## 判据是产物，不是调用次数
按「调没调过工具」判会逼出假合规：空跑一次 `pmc_counters` 拿到没人看的数据就算过门。
所以门只看产物在不在、产物描述的源码变没变。

## 不限制主动采集
只要求至少一份**有效**证据；归因消融要多份对照时尽管多采。
"""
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


# ── direction 表 ─────────────────────────────────────────
def test_direction_table():
    assert EV.required_for("native-kernel-segment") == ("pmc", "isa")
    assert EV.required_for("lds-read-form") == ("isa",)
    assert EV.required_for("occupancy") == ("pmc",)
    assert EV.required_for("split-k") == ("pmc", "trace")
    # 基线/换库不是「改实现」的方向，不要求，否则第一轮就被卡死
    assert EV.required_for("baseline") == ()
    assert EV.required_for("swap-library") == ()
    assert EV.required_for("") == ()


# ── PMC ─────────────────────────────────────────────────
def test_pmc_missing(tmp_path):
    c = _card(tmp_path)
    st = EV.pmc_status(c)
    assert st["ok"] is False and "没有任何 PMC" in st["why"]


def test_pmc_fresh_by_fingerprint(tmp_path):
    c = _card(tmp_path)
    _pmc(c)
    st = EV.pmc_status(c)
    assert st["ok"] is True and "指纹一致" in st["why"]


def test_pmc_stale_when_kernel_changes(tmp_path):
    c = _card(tmp_path)
    _pmc(c)
    (c / "kernels/moe_ops.cpp").write_text("// v2 改了 tile\n", encoding="utf-8")
    st = EV.pmc_status(c)
    assert st["ok"] is False
    assert "moe_ops.cpp" in st["why"]          # 必须点名是哪个文件变了


def test_pmc_old_record_falls_back_to_mtime(tmp_path):
    c = _card(tmp_path)
    _pmc(c, with_fp=False)
    assert EV.pmc_status(c)["ok"] is True      # 记录比源码新
    (c / "kernels/moe_ops.cpp").write_text("// v2\n", encoding="utf-8")
    os.utime(c / "kernels/moe_ops.cpp", (time.time(), time.time()))
    assert EV.pmc_status(c)["ok"] is False


def test_pmc_corrupt_record(tmp_path):
    c = _card(tmp_path)
    (c / "runs/pmc/bad.json").write_text("{not json", encoding="utf-8")
    st = EV.pmc_status(c)
    assert st["ok"] is False


# ── ISA ─────────────────────────────────────────────────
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


# ── check / 多份不拦 ─────────────────────────────────────
def test_check_lists_missing_kinds(tmp_path):
    c = _card(tmp_path)
    probs = EV.check(c, "native-kernel-segment")
    kinds = sorted(p["kind"] for p in probs)
    assert kinds == ["isa", "pmc"]
    msg = EV.block_message("cand-a", "native-kernel-segment", probs)
    assert "拒绝 run" in msg and "pmc_counters" in msg and "isa_probe" in msg


def test_check_ok_when_all_fresh(tmp_path):
    c = _card(tmp_path)
    _pmc(c)
    _isa(c)
    assert EV.check(c, "native-kernel-segment") == []


def test_extra_records_do_not_block(tmp_path):
    """归因消融：多份对照随便采，门只要求至少一份有效。"""
    c = _card(tmp_path)
    _pmc(c, ts="20261205T100000")
    _pmc(c, ts="20261205T204521")
    _isa(c, "gemm1_swiglu.ISA")
    _isa(c, "gemm2.ISA")
    assert EV.check(c, "native-kernel-segment") == []


def test_unknown_direction_not_required(tmp_path):
    assert EV.check(_card(tmp_path), "some-new-direction") == []


# ── ISA 直方图（原文不进上下文）──────────────────────────
def test_isa_histogram(tmp_path):
    c = _card(tmp_path)
    p = _isa(c)
    h = EV.isa_histogram(p)
    assert h["mfma"] == 1 and h["lds_read"] == 1 and h["global_load"] == 1
    assert h["barrier"] == 1 and h["branch"] == 1
    assert h["lines"] >= 6


# ── 门本身 ──────────────────────────────────────────────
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


def test_gate_ignores_non_run(tmp_path):
    c = _card(tmp_path)
    for cmd in ("python3 -I loop.py status", "cat kernels/moe_ops.cpp",
                "python3 -I loop.py run --help"):
        rc, _ = GATE._perf_evidence_gate(_payload(cmd, c))
        assert rc == GATE.ALLOW, cmd


def test_gate_env_off(tmp_path, monkeypatch):
    c = _card(tmp_path)
    monkeypatch.setenv("OPS_GATE_PERF_EVIDENCE", "off")
    rc, _ = GATE._perf_evidence_gate(
        _payload("python3 -I loop.py -C . run cand-a", c))
    assert rc == GATE.ALLOW


def test_gate_unknown_tag_allows(tmp_path):
    """candidates.yaml 里没有这个 tag ⇒ 读不到 direction ⇒ 不误拦。"""
    c = _card(tmp_path)
    rc, _ = GATE._perf_evidence_gate(
        _payload("python3 -I loop.py -C . run not-a-candidate", c))
    assert rc == GATE.ALLOW


def test_pmc_rel_repo_root_relative(tmp_path):
    """真卡实测：profiled_files[].rel 有「相对仓库根」的口径，只按卡目录拼会误判过期。"""
    import hashlib
    card = tmp_path / "Plugins/ops/skills/op-x"
    for d in ("kernels", "runs/pmc"):
        (card / d).mkdir(parents=True, exist_ok=True)
    src = card / "kernels/moe_ops.cpp"
    src.write_text("// v1\n", encoding="utf-8")
    rel = "Plugins/ops/skills/op-x/kernels/moe_ops.cpp"
    (card / "runs/pmc/t.json").write_text(json.dumps({
        "ts": "t",
        "profiled_files": [{"rel": rel,
                            "sha256": hashlib.sha256(src.read_bytes()).hexdigest()}]}),
        encoding="utf-8")
    st = EV.pmc_status(card)
    assert st["ok"] is True, st["why"]
    src.write_text("// v2\n", encoding="utf-8")
    assert EV.pmc_status(card)["ok"] is False


def test_record_isa_writes_sidecar_with_fingerprint(tmp_path):
    """采集 ISA 时落 sidecar：源码指纹 + ISA 自身 sha256 + 时刻。"""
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
    # sidecar 在 ⇒ 按指纹判，源码改了才过期
    assert EV.isa_status(c)["ok"] is True
    (c / "kernels/moe_ops.cpp").write_text("// v2 改了\n", encoding="utf-8")
    st = EV.isa_status(c)
    assert st["ok"] is False and "moe_ops.cpp" in st["why"]


def test_sidecar_found_by_isa_file_pointer(tmp_path):
    """sidecar 名字与 ISA 不同名时，靠 isa_file 指针也能找到。"""
    c = _card(tmp_path)
    p = _isa(c)
    side = c / "runs/isa/other_name.json"
    side.write_text(json.dumps({
        "kind": "isa", "isa_file": "runs/isa/gemm1_swiglu.ISA",
        "files": [{"rel": "kernels/moe_ops.cpp",
                   "sha256": __import__("hashlib").sha256(
                       (c / "kernels/moe_ops.cpp").read_bytes()).hexdigest()}]}),
        encoding="utf-8")
    assert EV._isa_sidecar_for(c, p) == side
    assert EV.isa_status(c)["ok"] is True
