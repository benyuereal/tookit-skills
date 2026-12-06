import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
CARD = "zz-wb-card"
CARD_REL = Path("Plugins") / "ops" / "skills" / CARD

@pytest.fixture(scope="module")
def P():
    spec = importlib.util.spec_from_file_location(
        "_persist_mod", str(REPO / "Plugins/ops/engine/persist.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    card = root / CARD_REL
    for rel in ("runs/loop", "runs/receipts", "knowledge", "baselines"):
        (card / rel).mkdir(parents=True, exist_ok=True)
    return root

@pytest.fixture
def attempt(tmp_path):
    root = tmp_path / "attempt-1"
    card = root / "skill" / CARD_REL
    for rel in ("runs/loop", "runs/receipts", "knowledge", "baselines"):
        (card / rel).mkdir(parents=True, exist_ok=True)
    _c_loop(root).mkdir(parents=True, exist_ok=True)
    return root

def _card(attempt):
    return attempt / "skill" / CARD_REL

def _repo_card(repo):
    return repo / CARD_REL

def _c_loop(attempt, cwd="attempt-1"):
    return (attempt / "skill" / ".artifacts" / "C"
            / ("%s_%s" % (CARD, cwd)) / "runs" / "loop")

def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(data, encoding="utf-8")
    return path

def _jsonl(*records):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)

def _rec(ts, tag="impl-b", cand_ms=0.18, sha=None, **extra):
    r = {"ts": ts, "tag": tag, "card": CARD, "cand_ms": cand_ms,
         "shape": {"_name": "pub-2048"}, "decision": "ACCEPTED"}
    r.update(extra)
    if sha is not None:
        r["code"] = {"impl_sha256": sha}
    return r

def _seed_ledger(attempt, records, *, filename="20261202.jsonl",
                 mirror=True, cwd="attempt-1"):
    text = _jsonl(*records)
    _write(_c_loop(attempt, cwd) / filename, text)
    if mirror:
        _write(_card(attempt) / "runs" / "loop" / filename, text)
    return text

def _receipt_doc(rid="20261202T153326-aaaaaa", **extra):
    doc = {"schema": 1, "receipt_id": rid, "issued_by": "loop.py::run",
           "card": CARD, "measure_mode": "event_batched", "shape": "pub-2048",
           "base_ms": 0.2, "cand_ms": 0.19, "iters": 50,
           "ts": "2026-12-02T15:33:26"}
    doc.update(extra)
    return doc

def _seed_receipt(attempt, rid="20261202T153326-aaaaaa", **extra):
    doc = _receipt_doc(rid, **extra)
    _write(_card(attempt) / "runs/receipts" / (rid + ".json"),
           json.dumps(doc, ensure_ascii=False))
    return doc

def _seed_knowledge(attempt, updated, best=None):
    doc = {"schema": 1, "card": CARD, "updated": updated,
           "best": best or {"pub-2048": {"ms": 0.18, "variant": "impl-b"}}}
    _write(_card(attempt) / "knowledge/best_known.json",
           json.dumps(doc, ensure_ascii=False))
    return doc

def _seed_base(attempt, *, base="impl-b", ms=0.18, ts="2026-12-02T16:00:00",
               cwd="attempt-1", **extra):
    doc = {"base": base, "ms": ms, "source_tag": base, "ts": ts,
           "prev": "impl-a", "evidence_kind": "real_bench"}
    doc.update(extra)
    _write(_c_loop(attempt, cwd) / "base.json", json.dumps(doc, ensure_ascii=False))
    return doc

def _seed_overlay(attempt, updated_at="2026-12-02T16:00:00", cid="auto-impl-b"):
    text = ('updated_at: "%s"\ncandidates:\n- id: %s\n  source: advance\n'
            % (updated_at, cid))
    _write(_card(attempt) / "runs/advance/overlay.yaml", text)
    return text

def _ledger_rows(path):
    if not path.is_file():
        return 0
    return len([ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()])

def _repo_ledger_rows(repo):
    d = _repo_card(repo) / "runs/loop"
    return sum(_ledger_rows(p) for p in sorted(d.glob("*.jsonl"))) if d.is_dir() else 0

def _history_rows(repo):
    p = _repo_card(repo) / "baselines/baseline_history.jsonl"
    return _ledger_rows(p)

def _snapshot(root, *, skip_persist=True):
    out = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = "/" + str(p.relative_to(root))
        if skip_persist and "/runs/persist/" in rel:
            continue
        out[rel] = p.read_bytes()
    return out

def test_idempotent_repeat_persist(P, attempt, repo):
    _seed_ledger(attempt, [_rec("2026-12-02T15:34:02", cand_ms=0.1854),
                           _rec("2026-12-02T15:35:10", cand_ms=0.1840)])
    _seed_receipt(attempt)
    _seed_knowledge(attempt, "2026-12-02T16:00:00")
    _seed_base(attempt)
    _seed_overlay(attempt)
    r1 = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r1["ok"] is True, r1["errors"]
    assert r1["errors"] == []
    assert r1["written"] == {"ledger": 2, "receipts": 1, "knowledge": True,
                             "base": True, "history": 1, "overlay": True}
    first = _snapshot(repo)
    r2 = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r2["ok"] is True, r2["errors"]
    second = _snapshot(repo)
    assert second == first, "同一 attempt 重复写回改动了产物内容"
    assert _repo_ledger_rows(repo) == 2
    assert len(list((_repo_card(repo) / "runs/receipts").glob("*.json"))) == 1
    assert _history_rows(repo) == 1
    assert r2["written"] == {"ledger": 0, "receipts": 0, "knowledge": False,
                             "base": False, "history": 0, "overlay": False}
    assert r2["skipped"], "重复写回没有任何 skipped 记录，看不出跳过原因"
    assert all(set(x) == {"what", "reason"} for x in r2["skipped"])
    assert len(list((_repo_card(repo) / "runs/persist").glob("readback_*.json"))) == 1

def test_failure_missing_card_is_explicit(P, attempt, repo):
    _seed_ledger(attempt, [_rec("2026-12-02T15:34:02")])
    r = P.persist_attempt(attempt, "zz-no-such-card", repo_root=repo)
    assert r["ok"] is False
    assert r["errors"], "目标卡不存在却没报错"
    assert all(set(x) == {"what", "reason"} for x in r["errors"])
    assert r["written"] == {"ledger": 0, "receipts": 0, "knowledge": False,
                            "base": False, "history": 0, "overlay": False}
    assert {"ok", "ledger_n", "base_variant", "overlay"} <= set(r["readback"])
    assert r["readback"]["ok"] is None
    assert not (repo / "Plugins/ops/skills/zz-no-such-card").exists()

def test_readback_after_persist(P, attempt, repo):
    _seed_ledger(attempt, [_rec("2026-12-02T15:34:02", cand_ms=0.1854),
                           _rec("2026-12-02T15:35:10", cand_ms=0.1840)])
    _seed_receipt(attempt)
    _seed_knowledge(attempt, "2026-12-02T16:00:00")
    _seed_base(attempt)
    _seed_overlay(attempt)
    r = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r["ok"] is True, r["errors"]
    assert r["readback"]["ok"] is True, r["readback"]
    assert r["readback"]["ledger_n"] == 2
    assert r["readback"]["base_variant"] == "impl-b"
    assert r["readback"]["overlay"] is True
    ev = Path(r["readback"]["evidence"])
    assert ev.is_file() and str(_repo_card(repo)) in str(ev)
    evidence = json.loads(ev.read_text(encoding="utf-8"))
    assert evidence["kind"] == "persist_readback"
    assert evidence["ok"] is True
    assert evidence["schema"] == 1
    rb = P.verify_readback(_repo_card(repo), expected=r["readback"]["expected"])
    assert rb["ok"] is True, (rb["missing"], rb["errors"])
    assert rb["read"]["ledger"]["records"] == 2
    assert rb["read"]["receipts"]["count"] == 1
    assert rb["read"]["base"]["base"] == "impl-b"
    assert rb["read"]["overlay"]["present"] is True
    json.dumps(r, ensure_ascii=False)

def test_verify_readback_detects_lost_record(P, attempt, repo):
    _seed_ledger(attempt, [_rec("2026-12-02T15:34:02"),
                           _rec("2026-12-02T15:35:10")])
    r = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r["ok"] is True
    expected = r["readback"]["expected"]
    for p in (_repo_card(repo) / "runs/loop").glob("*.jsonl"):
        p.unlink()
    rb = P.verify_readback(_repo_card(repo), expected=expected)
    assert rb["ok"] is False
    assert rb["missing"], "账本被删了，读回验证却没报缺失"

def test_dry_run_writes_nothing(P, attempt, repo):
    _seed_ledger(attempt, [_rec("2026-12-02T15:34:02"),
                           _rec("2026-12-02T15:35:10")])
    _seed_receipt(attempt)
    _seed_knowledge(attempt, "2026-12-02T16:00:00")
    _seed_base(attempt)
    _seed_overlay(attempt)
    before = _snapshot(repo, skip_persist=False)
    r = P.persist_attempt(attempt, CARD, repo_root=repo, dry_run=True)
    assert r["ok"] is True, r["errors"]
    assert r["dry_run"] is True
    assert r["readback"]["skipped"] == "dry_run"
    assert r["written"]["ledger"] == 2 and r["written"]["base"] is True
    assert _snapshot(repo, skip_persist=False) == before, "dry_run 居然写盘了"

pytestmark = pytest.mark.integration
