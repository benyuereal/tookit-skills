import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
NS = REPO / "Plugins/ops/engine/nextstep.py"

def _load():
    spec = importlib.util.spec_from_file_location("_ns_test", str(NS))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_ns_test"] = mod
    spec.loader.exec_module(mod)
    return mod
ns = _load()

def _write(p: Path, text: str = "{}"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")

def make_card(tmp_path, *, variants=("ref-heavy",), candidates=(),
              records=(), hip=()):
    card = tmp_path / "op-fake"
    card.mkdir()
    src = "VARIANTS = (%s)\n" % ", ".join('"%s"' % v for v in variants)
    if hip:
        entries = ['"%s": ("%s.so", "f")' % (v, v) for v in hip]
        src += "HIP_VARIANTS = {%s}\n" % ", ".join(entries)
        (card / "kernels").mkdir(exist_ok=True)
        for v in hip:
            _write(card / "kernels" / ("%s.so" % v), "")
    src += "\ndef get_runner(name, **kw):\n    return lambda *a, **k: None\n"
    _write(card / "_common.py", src)
    _write(card / "bench" / "ab.py", "# stub\n")
    _write(card / "bench" / "acc_probe.py", "# stub\n")
    lines = []
    for c in candidates:
        if isinstance(c, dict):
            c = dict(c); c.setdefault("direction", "occupancy")
        elif isinstance(c, str) and "direction" not in c and c.rstrip().endswith("}"):
            c = c.rstrip()[:-1] + ", direction: occupancy}"
        lines.append("%s" % c)
    _write(card / "candidates.yaml",
           "bottleneck:\n  bound: memory\n  derive_evidence: fixture\n"
           "directions:\n  - {id: occupancy, statement: fixture, status: open, refutes: 0}\n"
           "candidates:\n" + ("".join("  - %s\n" % c for c in lines) or "  []\n")
           + "refuted: []\n")
    if records:
        d = card / "runs" / "loop"
        d.mkdir(parents=True)
        import json
        (d / "20260101.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8")
    return card

def rec(measure_mode="event_isolated", decision="CALIBRATION_ONLY"):
    return {"ts": "2026-01-01T00:00:00", "tag": "ref-heavy",
            "measure_mode": measure_mode, "decision": decision,
            "cand_ms": 1.0, "base_ms": 1.0}

def cand(cid, variant=None, status="pending", priority=1, **kw):
    d = {"id": cid, "status": status, "priority": priority,
         "cost_account": {"saves": "夹具：省一次访存", "adds": "夹具：无",
                          "fits": "夹具：放得下", "verdict": "net_positive",
                          "basis": "夹具构造，非实测"},
         "change_scope": "夹具：只改 %s 一处" % (variant or cid),
         "expected_evidence": "runs/loop 里该 tag 的 cand_ms 低于 base",
         "precise_target_evidence": "runs/loop/*.jsonl tag=%s 的 cand_ms 字段" % cid}
    if variant:
        d["variant"] = variant
    d.update(kw)
    return d

def test_runnable_candidate_wins_even_without_records(tmp_path):
    card = make_card(tmp_path, candidates=[cand("c1", "ref-heavy")])
    plan = ns.plan_next(card)
    assert plan["action"] == "run", plan          # 老字段向后兼容
    assert plan["task_type"] == "ab_test", plan   # 12 类规范名
    assert plan["detail"]["tag"] == "c1"
    assert "run c1" in plan["cmd"]

def test_pending_without_variant_becomes_implement(tmp_path):
    card = make_card(tmp_path, candidates=[cand("c1", None)])
    plan = ns.plan_next(card)
    assert plan["action"] == "implement", plan
    assert plan["task_type"] == "implement", plan
    assert plan["detail"]["tag"] == "c1"
    assert not (plan.get("cmd") or "").strip(), \
        "implement 编出了 shell 命令（写代码没有命令）：%r" % plan.get("cmd")
    steps = plan["detail"].get("manual_steps") or []
    assert any("VARIANTS" in s or "_common.py" in s for s in steps), \
        "implement 没告诉 agent 该动哪个文件：%r" % (steps,)

def test_empty_queue_becomes_explore(tmp_path):
    card = make_card(tmp_path)
    plan = ns.plan_next(card)
    assert plan["action"] == "explore", plan      # 老名字
    assert plan["task_type"] == "direction", plan # 12 类规范名
    if plan["cmd"]:
        assert "tools/explore.py" in plan["cmd"], plan
    else:
        assert plan["blocked_by"] or (plan.get("detail") or {}).get("need"), plan

def test_claimable_record_is_counted(tmp_path):
    card = make_card(tmp_path, candidates=[],
                     records=[rec("event_isolated", "ACCEPTED_BITEXACT")])
    plan = ns.plan_next(card)
    assert plan["n_claimable"] == 1
    assert plan["task_type"] in ("ablate", "claim"), plan
