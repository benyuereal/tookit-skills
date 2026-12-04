#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""persist —— P0 写回模块的**真跑**测试（不 mock 文件系统）。

每条用例都在 `tmp_path` 里造两棵真目录树：

- 假仓库根 `<tmp>/repo/Plugins/ops/skills/<card>/`
- 假 attempt `<tmp>/attempt-1/skill/`，按 state-audit 实测布局造
  `.artifacts/C/<card>_<cwd名>/runs/loop/*.jsonl`、`<card>/runs/{loop,receipts}`、
  `<card>/knowledge/`、`<card>/runs/advance/overlay.yaml`。

然后真调 `persist_attempt(..., repo_root=<假仓库>)` 并读真文件断言。
测试从不写 `/workspace/tookit-skills` 里的真卡（repo_root 全部指向 tmp）。
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
CARD = "zz-wb-card"
CARD_REL = Path("Plugins") / "ops" / "skills" / CARD


# ════════════════════════════════════════════════════ 装载被测模块


@pytest.fixture(scope="module")
def P():
    spec = importlib.util.spec_from_file_location(
        "_persist_mod", str(REPO / "Plugins/ops/engine/persist.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ════════════════════════════════════════════════════ 两棵真目录树


@pytest.fixture
def repo(tmp_path):
    """假仓库根：只有这张卡（目录形态与真仓库一致）。"""
    root = tmp_path / "repo"
    card = root / CARD_REL
    for rel in ("runs/loop", "runs/receipts", "knowledge", "baselines"):
        (card / rel).mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture
def attempt(tmp_path):
    """假 attempt：<attempt>/skill/ 下同时有 staged 卡与 .artifacts 运行态。"""
    root = tmp_path / "attempt-1"
    card = root / "skill" / CARD_REL
    for rel in ("runs/loop", "runs/receipts", "knowledge", "baselines"):
        (card / rel).mkdir(parents=True, exist_ok=True)
    _c_loop(root).mkdir(parents=True, exist_ok=True)
    return root


# ════════════════════════════════════════════════════ 造数据的小工具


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
    """账本同时写 .artifacts 主位置与卡内镜像（模拟 engine 的两处落盘）。"""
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


def _repo_ledger_files(repo):
    d = _repo_card(repo) / "runs/loop"
    return {p.name: _ledger_rows(p) for p in sorted(d.glob("*.jsonl"))} if d.is_dir() else {}


def _history_rows(repo):
    p = _repo_card(repo) / "baselines/baseline_history.jsonl"
    return _ledger_rows(p)


def _snapshot(root, *, skip_persist=True):
    """整棵树的内容快照（默认跳过 runs/persist 的读回证据，它每次带时间戳）。"""
    out = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = "/" + str(p.relative_to(root))
        if skip_persist and "/runs/persist/" in rel:
            continue
        out[rel] = p.read_bytes()
    return out


# ════════════════════════════════════════════════════ ① 幂等


def test_idempotent_repeat_persist(P, attempt, repo):
    """同一 attempt 连写 2 次：账本行数 / receipts 张数 / history 行数都不变。"""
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
    # 幂等跳过的必须"看得见"（skipped 非空且每项有 what/why）
    assert r2["skipped"], "重复写回没有任何 skipped 记录，看不出跳过原因"
    assert all(set(x) == {"what", "reason"} for x in r2["skipped"])
    # 同一 attempt 的读回证据覆盖同一文件，不累积
    assert len(list((_repo_card(repo) / "runs/persist").glob("readback_*.json"))) == 1


# ════════════════════════════════════════════════════ ② 增量


def test_incremental_append_not_overwrite(P, attempt, repo):
    """仓库已有 1 条旧记录，attempt 有 2 条新记录 → 仓库变成 3 条（不是覆盖）。"""
    old = _rec("2026-12-01T10:00:00", tag="impl-a", cand_ms=0.2)
    _write(_repo_card(repo) / "runs/loop/20261201.jsonl", _jsonl(old))
    _seed_ledger(attempt, [_rec("2026-12-02T15:34:02", cand_ms=0.1854),
                           _rec("2026-12-02T15:35:10", cand_ms=0.1840)])

    r = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r["ok"] is True, r["errors"]
    assert r["written"]["ledger"] == 2
    assert _repo_ledger_rows(repo) == 3          # 1 旧 + 2 新
    # 卡内镜像与 .artifacts 主位置是同一批记录 → 不重复计数
    assert _repo_ledger_files(repo) == {"20261201.jsonl": 1, "20261202.jsonl": 2}

    # 旧文件原内容逐字节保留
    kept = (_repo_card(repo) / "runs/loop/20261201.jsonl").read_text(encoding="utf-8")
    assert kept == _jsonl(old)

    r2 = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r2["ok"] is True and r2["written"]["ledger"] == 0
    assert _repo_ledger_rows(repo) == 3


# ════════════════════════════════════════════════════ ⑦ 多 cwd 名（state-audit 真问题）


def test_multiple_cwd_dirs_are_all_collected(P, attempt, repo):
    """attempt 里有多个 cwd 名（attempt-1 / e2e）→ 两批账本都要收，不能只取第一个。"""
    a = [_rec("2026-12-02T15:00:00", cand_ms=0.1850),
         _rec("2026-12-02T15:01:00", cand_ms=0.1840)]
    b = [_rec("2026-12-02T16:00:00", cand_ms=0.1830),
         _rec("2026-12-02T16:01:00", cand_ms=0.1820)]
    _seed_ledger(attempt, a, cwd="attempt-1", mirror=True)
    _seed_ledger(attempt, b, cwd="e2e", mirror=False)   # 第二个 cwd 只有 .artifacts 主位置

    r = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r["ok"] is True, r["errors"]
    assert len(r["artifact_dirs"]) == 2, r["artifact_dirs"]
    assert {Path(d).name for d in r["artifact_dirs"]} == {
        CARD + "_attempt-1", CARD + "_e2e"}
    assert r["written"]["ledger"] == 4
    assert _repo_ledger_rows(repo) == 4
    assert _repo_ledger_files(repo) == {"20261202.jsonl": 4}
    # 两批记录真的都在（去重键 ts 不同 → 能区分，没有被互相顶掉）
    keys = {P.record_key(x) for x in a + b}
    assert len(keys) == 4
    r2 = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r2["ok"] is True and r2["written"]["ledger"] == 0
    assert _repo_ledger_rows(repo) == 4


# ════════════════════════════════════════════════════ ③ 显式失败


def test_failure_missing_card_is_explicit(P, attempt, repo):
    """目标卡不存在 → ok=False 且 errors 非空（不许返回 ok=True）。"""
    _seed_ledger(attempt, [_rec("2026-12-02T15:34:02")])
    r = P.persist_attempt(attempt, "zz-no-such-card", repo_root=repo)
    assert r["ok"] is False
    assert r["errors"], "目标卡不存在却没报错"
    assert all(set(x) == {"what", "reason"} for x in r["errors"])
    # 失败返回也必须带齐调用方要的键（不因失败而缺字段）
    assert r["written"] == {"ledger": 0, "receipts": 0, "knowledge": False,
                            "base": False, "history": 0, "overlay": False}
    assert {"ok", "ledger_n", "base_variant", "overlay"} <= set(r["readback"])
    assert r["readback"]["ok"] is None
    assert not (repo / "Plugins/ops/skills/zz-no-such-card").exists()


def test_failure_blocked_target_path_is_explicit(P, attempt, tmp_path):
    """目标路径被普通文件占住（写必失败）→ ok=False，错误写明哪一步。"""
    repo = tmp_path / "repo-blocked"
    card = repo / CARD_REL
    card.mkdir(parents=True)
    (card / "runs").write_text("I am a file, not a dir\n", encoding="utf-8")

    _seed_ledger(attempt, [_rec("2026-12-02T15:34:02")])
    _seed_receipt(attempt)
    r = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r["ok"] is False
    assert r["errors"]
    assert any(e["what"] == "ledger" for e in r["errors"]), r["errors"]
    assert r["detail"]["ledger"]["status"] == "error"


# ════════════════════════════════════════════════════ ④ 读回验证


def test_readback_after_persist(P, attempt, repo):
    """写回后 verify_readback 能读到新账本/base/overlay，证据 json 已落盘。"""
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

    # 用返回的 expected 再独立验一次（模拟"新 attempt 起跑时读上一轮产物"）
    rb = P.verify_readback(_repo_card(repo), expected=r["readback"]["expected"])
    assert rb["ok"] is True, (rb["missing"], rb["errors"])
    assert rb["read"]["ledger"]["records"] == 2
    assert rb["read"]["receipts"]["count"] == 1
    assert rb["read"]["base"]["base"] == "impl-b"
    assert rb["read"]["overlay"]["present"] is True
    # 报告必须 JSON 可序列化（调用方要能落盘/传参）
    json.dumps(r, ensure_ascii=False)


def test_verify_readback_detects_lost_record(P, attempt, repo):
    """读回验证不是摆设：账本被删后必须 ok=False。"""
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


# ════════════════════════════════════════════════════ ⑤ 不泄漏


def test_no_leak_of_runtime_state_or_pycache(P, attempt, repo):
    """attempt 里的 __pycache__/*.pyc/.artifacts 其它运行态，一个都不许进仓库。"""
    _seed_ledger(attempt, [_rec("2026-12-02T15:34:02")])
    # 污染源：attempt 里各种不该回收的东西
    _write(_card(attempt) / "__pycache__/x.pyc", b"\x00pyc")
    _write(attempt / "skill" / "__pycache__/y.pyc", b"\x00pyc")
    _write(_c_loop(attempt).parent / "__pycache__/z.pyc", b"\x00pyc")
    _write(attempt / "skill/.artifacts/other/state.json", '{"leak": true}')
    _write(_c_loop(attempt) / "_ab.json", '{"leak": 1}')
    _write(_card(attempt) / "runs/loop/_acc.json", '{"leak": 2}')
    _write(_card(attempt) / "results/bench_std.json", '{"leak": 3}')

    r = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r["ok"] is True, r["errors"]

    rel = ["/" + str(p.relative_to(repo)) for p in repo.rglob("*") if p.is_file()]
    assert not [x for x in rel if "__pycache__" in x], rel
    assert not [x for x in rel if x.endswith(".pyc")], rel
    assert not [x for x in rel if x.endswith("state.json")], rel
    assert not [x for x in rel if x.endswith("_ab.json")], rel
    assert not [x for x in rel if x.endswith("_acc.json")], rel
    assert not [x for x in rel if "bench_std.json" in x], rel
    # 只回写了 5 类产物 + 读回证据
    allowed = {"/" + str(CARD_REL / "runs/loop/20261202.jsonl")}
    for x in rel:
        if "/runs/persist/" in x:
            assert x.endswith(".json"), x
            continue
        assert x in allowed, "写回了清单之外的产物：%s" % x


# ════════════════════════════════════════════════════ ⑥ knowledge 门


def test_knowledge_not_written_when_attempt_is_older(P, attempt, repo):
    """attempt 的 knowledge updated 更早 → 不覆盖仓库那份。"""
    tgt = _repo_card(repo) / "knowledge/best_known.json"
    repo_doc = {"schema": 1, "card": CARD, "updated": "2026-12-02T12:00:00",
                "best": {"pub-2048": {"ms": 0.18, "variant": "impl-a"}}}
    _write(tgt, json.dumps(repo_doc, ensure_ascii=False))
    before = tgt.read_bytes()

    _seed_knowledge(attempt, "2026-12-01T09:00:00")   # 更早
    r = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r["ok"] is True, r["errors"]
    assert tgt.read_bytes() == before, "旧 knowledge 覆盖了仓库新 knowledge"
    assert r["written"]["knowledge"] is False
    assert r["detail"]["knowledge"]["status"] == "stale"
    assert any(x["what"] == "knowledge" for x in r["skipped"])


def test_knowledge_written_when_attempt_is_newer(P, attempt, repo):
    """attempt 的 knowledge updated 更晚 → 覆盖仓库那份。"""
    tgt = _repo_card(repo) / "knowledge/best_known.json"
    _write(tgt, json.dumps({"schema": 1, "card": CARD,
                            "updated": "2026-12-02T12:00:00",
                            "best": {}}, ensure_ascii=False))
    src = _seed_knowledge(attempt, "2026-12-02T18:00:00")

    r = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r["ok"] is True, r["errors"]
    assert r["written"]["knowledge"] is True
    got = json.loads(tgt.read_text(encoding="utf-8"))
    assert got["updated"] == "2026-12-02T18:00:00"
    assert got == src


# ════════════════════════════════════════════════════ receipts


def test_receipts_deduped_by_filename(P, attempt, repo):
    """receipts 按文件名去重：仓库已有同名同内容 → 只补缺的，张数不涨两遍。"""
    exist = _receipt_doc("20261202T153326-aaaaaa")
    _write(_repo_card(repo) / "runs/receipts/20261202T153326-aaaaaa.json",
           json.dumps(exist, ensure_ascii=False))
    _seed_receipt(attempt, "20261202T153326-aaaaaa")          # 同名同内容
    _seed_receipt(attempt, "20261202T153326-bbbbbb", cand_ms=0.185)

    r = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r["ok"] is True, r["errors"]
    assert r["written"]["receipts"] == 1
    assert len(list((_repo_card(repo) / "runs/receipts").glob("*.json"))) == 2
    assert r["detail"]["receipts"]["total"] == 2

    r2 = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r2["ok"] is True and r2["written"]["receipts"] == 0
    assert len(list((_repo_card(repo) / "runs/receipts").glob("*.json"))) == 2


def test_receipt_same_name_different_content_is_explicit_failure(P, attempt, repo):
    """同名收据内容不同 → 显式失败，不静默覆盖。"""
    _write(_repo_card(repo) / "runs/receipts/20261202T153326-aaaaaa.json",
           json.dumps(_receipt_doc("20261202T153326-aaaaaa", cand_ms=0.2),
                      ensure_ascii=False))
    _seed_receipt(attempt, "20261202T153326-aaaaaa", cand_ms=0.19)   # 同名不同内容

    r = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r["ok"] is False
    assert any(e["what"] == "receipts" for e in r["errors"]), r["errors"]
    # 仓库那张没被改写
    got = json.loads((_repo_card(repo) / "runs/receipts/20261202T153326-aaaaaa.json")
                     .read_text(encoding="utf-8"))
    assert got["cand_ms"] == 0.2


# ════════════════════════════════════════════════════ base + history


def test_base_writeback_and_history_dedupe(P, attempt, repo):
    """base → baselines/base.json + baseline_history.jsonl（append 去重）。"""
    _seed_base(attempt, base="impl-b", ms=0.18, ts="2026-12-02T16:00:00")
    r = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r["ok"] is True, r["errors"]
    assert r["written"]["base"] is True and r["written"]["history"] == 1
    base_p = _repo_card(repo) / "baselines/base.json"
    assert json.loads(base_p.read_text(encoding="utf-8"))["base"] == "impl-b"
    assert _history_rows(repo) == 1

    r2 = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r2["ok"] is True
    assert r2["written"]["base"] is False and r2["written"]["history"] == 0
    assert _history_rows(repo) == 1

    # attempt 里出现更新的晋升（覆盖写 attempt base.json）→ 仓库 base 前进 + 历史 +1
    _seed_base(attempt, base="impl-c", ms=0.17, ts="2026-12-02T17:00:00")
    r3 = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r3["ok"] is True, r3["errors"]
    assert r3["written"]["base"] is True and r3["written"]["history"] == 1
    assert json.loads(base_p.read_text(encoding="utf-8"))["base"] == "impl-c"
    assert _history_rows(repo) == 2


# ════════════════════════════════════════════════════ overlay


def test_overlay_keeps_newest_updated_at(P, attempt, repo):
    """overlay 整体替换，但保留 updated_at 最晚的那份。"""
    tgt = _repo_card(repo) / "runs/advance/overlay.yaml"
    repo_text = ('updated_at: "2026-12-03T00:00:00"\n'
                 'candidates:\n- id: repo-newer\n')
    _write(tgt, repo_text)

    _seed_overlay(attempt, "2026-12-02T16:00:00", cid="attempt-older")
    r = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r["ok"] is True, r["errors"]
    assert tgt.read_text(encoding="utf-8") == repo_text, "旧 overlay 覆盖了仓库更新的那份"
    assert r["written"]["overlay"] is False
    assert r["detail"]["overlay"]["status"] == "stale"

    newer_text = _seed_overlay(attempt, "2026-12-04T00:00:00", cid="attempt-newer")
    r2 = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r2["ok"] is True, r2["errors"]
    assert r2["written"]["overlay"] is True
    assert tgt.read_text(encoding="utf-8") == newer_text


# ════════════════════════════════════════════════════ 去重键语义


def test_dedup_key_uses_code_impl_sha256(P, attempt, repo):
    """有 code.impl_sha256 时去重键 = ts+tag+sha；没有时用 ts+tag+cand_ms 兜底。"""
    sha = "a" * 64
    r_a = _rec("2026-12-02T15:34:02", cand_ms=0.18, sha=sha)
    r_b = _rec("2026-12-02T15:34:02", cand_ms=0.19, sha=sha)   # 同键 → 算重复
    assert P.record_key(r_a) == P.record_key(r_b)
    r_c = _rec("2026-12-02T15:34:02", cand_ms=0.20)          # 无 code → 兜底键
    r_d = _rec("2026-12-02T15:34:02", cand_ms=0.21)
    assert P.record_key(r_c) != P.record_key(r_d)
    assert P.record_key(r_c) != P.record_key(r_a)

    _seed_ledger(attempt, [r_a, r_b, r_c, r_d])
    r = P.persist_attempt(attempt, CARD, repo_root=repo)
    assert r["ok"] is True, r["errors"]
    assert r["written"]["ledger"] == 3      # r_b 与 r_a 同键被去重
    assert _repo_ledger_rows(repo) == 3


# ════════════════════════════════════════════════════ dry-run


def test_dry_run_writes_nothing(P, attempt, repo):
    """dry_run 只算计划、不落盘、不写读回证据；报告仍能看出将写什么。"""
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


# ════════════════════════════════════════════════════ 默认仓库根


def test_default_repo_root_points_at_this_repo(P):
    """不传 repo_root 时按 .git 定位仓库根（生产调用路径）。"""
    assert P._repo_root() == REPO
    assert (P._repo_root() / "Plugins/ops/skills").is_dir()
