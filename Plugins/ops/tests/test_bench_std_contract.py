import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
LOOP_PY = ENGINE / "loop.py"

sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(REPO / "Plugins" / "ops"))
sys.path.insert(0, str(REPO / "scripts"))

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
loop = _load("_bsc_loop", LOOP_PY)
deliv = loop._DELIV
loop.MEMORY_WRITE = False

def _write(p, text):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p

def _card(root, name="op-fixture"):
    card = Path(root) / name
    _write(card / "candidates.yaml", "\n".join([
        "defaults:", "  base: impl-a", "  bench_args: []",
        "directions:", "  - id: baseline", "    statement: 夹具方向",
        "    status: open", "    refutes: 0",
        "candidates:", "  - id: c-impl", "    direction: baseline",
        "    status: pending", "    priority: 1", "    variant: v-impl",
        "refuted: []", "",
    ]))
    _write(card / "_common.py",
           'VARIANTS = ("v-impl",)\n\n\n'
           'def get_runner(name, **kw):\n'
           '    return lambda *a, **k: None\n')
    _write(card / "baselines" / "impl_arm.py",
           "def moe_layer(*args, **kwargs):\n    return None\n")
    return card

def _ab(ms=0.9, base_ms=1.0, tag="v-impl", shape="pub-2048", iters=50):
    return {
        "shape": {"shape": shape, "params": {"M": 2048}},
        "measure_mode": "event_isolated",
        "caliber": {"iters": iters},
        "runs": [{
            "shape": shape, "params": {"M": 2048},
            "base_ms": base_ms, "base_mad": 1e-3,
            "variants": [{"tag": tag, "ms": ms, "mad": 1e-3}],
        }],
    }

def _rec(shape, cand_ms, decision, tag="v-impl"):
    return {"tag": tag, "shape": shape, "cand_ms": cand_ms, "decision": decision}

def _harness_resolve(impl, cwd):
    head = str(impl or "").split("—")[0].strip()
    assert ":" in head, "impl 不是 file:entry：%r" % impl
    rel, entry = head.rsplit(":", 1)
    rel, entry = rel.strip(), entry.strip()
    ipath = rel if os.path.isabs(rel) else os.path.join(cwd, rel)
    if not os.path.isfile(ipath) and os.path.isfile(ipath + ".py"):
        ipath = ipath + ".py"      # 臂常把 impl 写成不带 .py
    return ipath, entry

def _write_deliverable(tmp_path, monkeypatch, card, ab, variants=None,
                       impl_str="baselines/impl_arm.py:moe_layer"):
    monkeypatch.setattr(deliv, "REPO_ROOT", tmp_path / "repo-no-git")
    out = tmp_path / "results" / "bench_std.json"
    p = loop.write_bench_std(out, card, ab, variants or {"v-impl"},
                             impl_str=impl_str)
    assert p is not None, "夹具前提：write_bench_std 应写出交付物"
    return Path(p)

def test_impl_path_resolves_from_attempt_root(tmp_path, monkeypatch):
    attempt = tmp_path / "attempt-99"
    skill = attempt / "skill"
    card = _card(skill / "Plugins" / "ops" / "skills")
    monkeypatch.setattr(deliv, "REPO_ROOT", skill)
    saved = os.getcwd()
    os.chdir(card)                     # 等价真臂：agent 在卡目录起跑 loop.py
    try:
        out = attempt / "results" / "bench_std.json"
        p = loop.write_bench_std(out, card, _ab(), {"v-impl"},
                                 impl_str="baselines/impl_arm.py:moe_layer")
    finally:
        os.chdir(saved)
    doc = json.loads(Path(p).read_text(encoding="utf-8"))
    iv = doc.get("impl_verified") or {}
    assert iv.get("path_base") == "attempt_root", \
        "impl 没按 attempt 根写：%r" % iv
    assert iv.get("path") == \
        "skill/Plugins/ops/skills/op-fixture/baselines/impl_arm.py", \
        "impl 相对路径不是 attempt 根相对：%r" % iv.get("path")
    ipath, entry = _harness_resolve(doc["impl"], str(attempt))
    assert Path(ipath).is_file(), "harness 从 attempt 根解析不到 impl：%r" % doc["impl"]
    assert entry == "moe_layer"
    assert not (attempt / "baselines" / "impl_arm.py").is_file(), \
        "夹具意外让旧写法也能解析，测试失去意义"
_CLAIMABLE = ["ACCEPTED", "ACCEPTED_BITEXACT", "ACCEPTED_NUMERICS_PENDING_E2E",
              "ACCEPTED_VS_TASK_BASELINE", "CALIBRATION_ONLY"]
_NON_CLAIMABLE = ["REJECTED_ACCURACY", "REJECTED_NO_GAIN", "INCONCLUSIVE",
                  "ERROR", "invalid:accuracy", ""]

@pytest.mark.parametrize("decision", _CLAIMABLE)
def test_accepted_decisions_are_claimable(decision):
    ok, why = deliv.is_claimable_decision(decision)
    assert ok, "%s 应可 claim：%r" % (decision, why)

@pytest.mark.parametrize("decision", _NON_CLAIMABLE)
def test_non_accepted_decisions_are_not_claimable(decision):
    ok, why = deliv.is_claimable_decision(decision)
    assert not ok, "%s 不应可 claim：%r" % (decision, why)

def test_rejected_accuracy_numbers_removed(tmp_path, monkeypatch):
    card = _card(tmp_path / "repo" / "Plugins" / "ops" / "skills")
    out = _write_deliverable(tmp_path, monkeypatch, card, _ab(ms=0.2232))
    assert out.is_file()
    fin = deliv.finalize_bench_std(
        out, [_rec("pub-2048", 0.2232, "REJECTED_ACCURACY")])
    assert fin["removed"] is True, "非 ACCEPTED 数字没撤下：%r" % fin
    assert not out.exists(), \
        "bench_std.json 还在（REJECTED_ACCURACY 的数字仍可 claim）"
    audit = Path(fin["audit_path"])
    assert audit.is_file(), "撤下的交付物没留审计副本"
    doc = json.loads(audit.read_text(encoding="utf-8"))
    assert doc.get("claimable") is False
    assert doc.get("shapes") == [], "被撤下的形状还留在 shapes[]：%r" % doc.get("shapes")
    nc = (doc.get("detail") or {}).get("non_claimable") or []
    assert nc and nc[0]["decision"] == "REJECTED_ACCURACY"
    assert "精度" in str(nc[0].get("why")), "原因没说清是精度门：%r" % nc

def test_finalize_missing_file_is_safe(tmp_path):
    fin = deliv.finalize_bench_std(tmp_path / "results" / "bench_std.json", [])
    assert fin["missing"] is True and fin["removed"] is False
    assert not (tmp_path / "results" / "bench_std.json").exists()

pytestmark = pytest.mark.integration
