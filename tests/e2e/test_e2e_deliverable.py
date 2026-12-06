from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
ENGINE = REPO / "Plugins" / "ops" / "engine"

sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(REPO / "Plugins" / "ops"))
sys.path.insert(0, str(REPO / "scripts"))

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
loop = _load("_e2e_loop", ENGINE / "loop.py")
gates = _load("_e2e_gates", ENGINE / "loop_gates.py")
deliv = loop._DELIV
loop.MEMORY_WRITE = False

def _ab(rows, iters=50, measure_mode="event_isolated"):
    runs = [{"shape": shape, "params": {"M": 128},
             "base_ms": 1.0, "base_mad": 1e-3,
             "variants": [{"tag": "v-fuse", "ms": ms, "mad": 1e-3}]}
            for shape, ms in rows]
    return {"shape": {"shape": rows[0][0], "params": {"M": 128}},
            "measure_mode": measure_mode,
            "caliber": {"iters": iters},
            "runs": runs}

def _record(shape, cand_ms, decision):
    return {"tag": "v-fuse", "shape": shape, "cand_ms": cand_ms,
            "decision": decision}

@pytest.fixture()
def card(card_factory, monkeypatch):
    c = card_factory("runnable")
    monkeypatch.chdir(c)
    return c

def _write(card, rows, **kw):
    out = card / "results" / "bench_std.json"
    p = loop.write_bench_std(out, card, _ab(rows, **kw), {"v-fuse"})
    assert p is not None, "夹具前提：write_bench_std 应写出交付物"
    return Path(p)

def _harness_resolve(impl, cwd):
    head = str(impl or "").split("—")[0].strip()
    assert ":" in head, "impl 不是 file:entry：%r" % impl
    rel, entry = head.rsplit(":", 1)
    rel, entry = rel.strip(), entry.strip()
    ipath = rel if Path(rel).is_absolute() else str(Path(cwd) / rel)
    return ipath, entry

def test_bench_std_fields_valid(card):
    p = _write(card, [("s0", 0.90), ("s1", 0.80)])
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["task"] == card.name
    assert isinstance(doc["shapes"], list) and len(doc["shapes"]) == 2
    assert isinstance(doc["detail"], dict)
    assert "write_bench_std" in str(doc["detail"].get("generated_by")), (
        "交付物必须标可追溯的生成者（否则打分方无法判断它是引擎产出的）：%r"
        % (doc["detail"],))
    assert ":" in doc["impl"], "impl 必须是 path:entry：%r" % doc["impl"]
    ver = doc["impl_verified"]
    for key in ("path", "entry", "sha256"):
        assert key in ver and ver[key], "impl_verified 缺 %r：%r" % (key, ver)
    assert ver["entry"] == "get_runner" or ver["entry"], "entry 不能为空"
    assert ver.get("path_base") in ("attempt_root", "cwd", "absolute"), (
        "impl_verified.path_base 必须是三种合法基准之一：%r" % (ver,))
    for row in doc["shapes"]:
        for key in ("uuid", "axes", "median_ms", "min_ms", "iters", "warmup",
                    "l2_flush_bytes"):
            assert key in row, "shapes[] 缺 %r：%r" % (key, row)
        assert isinstance(row["uuid"], str) and row["uuid"]
        assert isinstance(row["axes"], dict)
        assert isinstance(row["median_ms"], (int, float)) and row["median_ms"] > 0
        assert isinstance(row["min_ms"], (int, float))
        assert isinstance(row["iters"], int) and row["iters"] >= 50, (
            "交付物的 iters 必须 ≥ 迭代下限 50：%r" % (row,))
        assert isinstance(row["warmup"], int)
        assert isinstance(row["l2_flush_bytes"], int)
        ipath, entry = _harness_resolve(doc["impl"], cwd=str(card))
        assert Path(ipath).is_file(), "harness 按 cwd 解析不到 impl 文件：%r" % ipath
        assert entry, "impl 入口为空"

def test_bench_std_iter_floor_rejects(card):
    out = card / "results" / "too-few-iters.json"
    p = loop.write_bench_std(out, card, _ab([("s0", 0.90)], iters=21),
                             {"v-fuse"})
    assert p is None, "iters=21 仍写出了交付物（迭代下限门失效）"
    assert not Path(out).is_file(), "拒绝写交付物时不应留下文件"

def test_impl_contract_fail_closed(card):
    out = card / "results" / "bad-impl.json"
    with pytest.raises(deliv.ImplContractError):
        loop.write_bench_std(out, card, _ab([("s0", 0.90)]), {"v-fuse"},
                             impl_str="baselines/missing.py:forward")
    assert not Path(out).is_file(), "impl 契约不过时不能写出交付物"
    with pytest.raises(deliv.ImplContractError):
        loop.write_bench_std(out, card, _ab([("s0", 0.90)]), {"v-fuse"},
                             impl_str="baselines/impl.py:no_such_entry")
_BASE = {"median_ms": 1.0, "mad_ms": 0.001}
_CAND = {"ms": 0.90, "mad": 0.001, "delta_pct": -10.0}
_TOL = 1e-2

def _decide(acc_cand, acc_base=None):
    return gates.decide(_BASE, _CAND, acc_base or {"1": {"rel": 1.0}},
                        acc_cand, _TOL, "1", 1.5)

def test_accuracy_gate_pass_and_fail():
    ok, why = _decide({"1": {"max_abs": 1e-3, "cosine": 0.99999}})
    assert ok == "ACCEPTED_NUMERICS", "精度达标 + 显著更快应 ACCEPTED_NUMERICS：%r" % why
    assert "max_abs" in why and "容差" in why, "判定理由应可复核：%r" % why
    bad, bad_why = _decide({"1": {"max_abs": 5e-2}})
    assert bad == "REJECTED_ACCURACY", "max_abs 超容差应 REJECTED_ACCURACY：%r" % bad_why
    assert "max_abs" in bad_why and "容差" in bad_why, "失败理由应可复核：%r" % bad_why
    bit, bit_why = gates.decide(
        _BASE, dict(_CAND, maxdiff=0.0), None, None, _TOL, "1", 1.5)
    assert bit == "ACCEPTED_BITEXACT" and "逐位一致" in bit_why

def test_claimable_chain():
    ok, _ = _decide({"1": {"max_abs": 1e-3}})
    claim_ok, why_ok = deliv.is_claimable_decision(ok)
    assert claim_ok is True and why_ok == ""
    bad, _ = _decide({"1": {"max_abs": 5e-2}})
    claim_bad, why_bad = deliv.is_claimable_decision(bad)
    assert claim_bad is False, "REJECTED_ACCURACY 不能被 claim"
    assert why_bad.strip(), "不可 claim 必须给出原因（不是只说 False）"
    assert "精度" in why_bad, "原因应点明是精度门：%r" % why_bad
    for decision in ("REJECTED_NO_GAIN", "INCONCLUSIVE", "ERROR", ""):
        ok, why = deliv.is_claimable_decision(decision)
        assert ok is False and why.strip(), "%r 不应可 claim：%r" % (decision, why)

def test_finalize_drops_rejected_shape(card):
    p = _write(card, [("s0", 0.90), ("s1", 0.80)])
    records = [
        _record("s0", 0.90, "REJECTED_ACCURACY"),   # 算错的那版：撤下
        _record("s1", 0.80, "ACCEPTED_NUMERICS"),   # 可 claim：保留
    ]
    res = deliv.finalize_bench_std(p, records)
    assert [d["uuid"] for d in res["dropped"]] == ["s0"], "应撤下 s0：%r" % (res,)
    assert res["kept"] == ["s1"], "应保留 s1：%r" % (res,)
    assert res["removed"] is False
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert [row["uuid"] for row in doc["shapes"]] == ["s1"]
    assert doc["claimable"] is False
    assert doc["detail"]["non_claimable"], "撤下的数字必须留审计（detail.non_claimable）"
    dropped = doc["detail"]["non_claimable"][0]
    assert dropped["decision"] == "REJECTED_ACCURACY" and dropped["why"].strip()

def test_finalize_all_rejected_renames_file(card):
    p = _write(card, [("s0", 0.90)])
    res = deliv.finalize_bench_std(p, [_record("s0", 0.90, "REJECTED_ACCURACY")])
    assert res["removed"] is True
    assert not p.is_file(), "全撤后 bench_std.json 必须不存在（harness 不能再读它）"
    audit = Path(res["audit_path"])
    assert audit.is_file() and audit.name == "bench_std.rejected.json"
    doc = json.loads(audit.read_text(encoding="utf-8"))
    assert doc["shapes"] == [] and doc["claimable"] is False
    assert doc["detail"]["non_claimable"]

pytestmark = pytest.mark.integration
