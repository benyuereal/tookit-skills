import hashlib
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
loop = _load("_cred_loop", LOOP_PY)
loop.MEMORY_WRITE = False

def _write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p

def _card(tmp_path, *, name="op-cred-fixture", base="lightop-1000-128",
          shapes=("pub-2048",), bench_args=None, common=True):
    card = tmp_path / name
    card.mkdir(parents=True, exist_ok=True)
    if bench_args is None:
        bench_args = ["--base", base, "--shapes", ",".join(shapes)]
    lines = ["defaults:", "  base: %s" % base, "  bench_args:"]
    lines += ["  - %s" % json.dumps(str(x)) for x in bench_args]
    lines += [
        "directions:",
        "  - id: baseline",
        "    statement: 夹具方向",
        "    status: open",
        "    refutes: 0",
        "candidates:",
        "  - id: c-impl",
        "    direction: baseline",
        "    status: pending",
        "    priority: 1",
        "    variant: v-impl",
        "refuted: []",
    ]
    _write(card / "candidates.yaml", "\n".join(lines) + "\n")
    if common:
        _write(card / "_common.py",
               'VARIANTS = ("impl-a", "v-impl")\n\n\n'
               "def get_runner(name, **kw):\n"
               "    return lambda *a, **k: None\n")
    return card

def _write_knowledge(card, best):
    doc = {
        "schema": 1, "card": card.name,
        "updated": "2026-12-02T09:57:43", "source": "card-authored",
        "note": "知识不是证据（夹具）",
        "best": best,
        "refuted_directions": [],
    }
    return _write(card / "knowledge" / "best_known.json",
                  json.dumps(doc, ensure_ascii=False, indent=2))

def _best(ms=0.1824, variant="impl-a", impl_sha256=None):
    e = {"ms": ms, "variant": variant, "iters": 50,
         "sclk_mhz": 1200, "contention": "clean"}
    if impl_sha256:
        e["impl_sha256"] = impl_sha256
    return e

def _defaults(card):
    return dict(loop.load_candidates(card)["defaults"])

def test_base_override_marks_provenance(tmp_path):
    card = _card(tmp_path)
    _write_knowledge(card, {"pub-2048": _best(0.1824, "impl-a")})
    d = _defaults(card)
    res = loop._resolve_run_base(card, d, explicit="lightop-1000-128")
    loop._apply_base_to_defaults(d, res)
    assert res["base"] == "lightop-1000-128"
    assert res["provenance"] == loop.BASE_PROVENANCE_OVERRIDE
    meta = loop._base_record_fields(res, "pub-2048")
    assert meta["base_provenance"] == "agent-override", \
        "显式覆盖没写 provenance（账本分不清最强/自选）：%r" % meta
    assert meta["base_is_best"] is False, "弱基线被标成了当前最强：%r" % meta
    assert meta["base_known_best"]["variant"] == "impl-a"

def test_decision_downgraded_when_base_not_best(tmp_path):
    card = _card(tmp_path)
    _write_knowledge(card, {"pub-2048": _best(0.1824, "impl-a")})
    d = _defaults(card)
    res = loop._resolve_run_base(card, d, explicit="lightop-1000-128")
    loop._apply_base_to_defaults(d, res)
    meta = loop._base_record_fields(res, "pub-2048")
    assert meta["base_is_best"] is False
    got = loop._downgrade_decision("ACCEPTED_BITEXACT", meta["base_is_best"])
    assert "VS_TASK_BASELINE" in got, "打赢弱基线的 ACCEPTED 没降级：%r" % got
    assert got == "ACCEPTED_VS_TASK_BASELINE"
    assert loop._downgrade_decision("REJECTED_NO_GAIN", False) == "REJECTED_NO_GAIN"
    assert loop._downgrade_decision("INCONCLUSIVE", False) == "INCONCLUSIVE"

pytestmark = pytest.mark.integration
