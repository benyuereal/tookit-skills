#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""persist：把 attempt 卡新增的 candidates / directions / refuted 合并回仓库卡。

## 为什么（真臂 attempt-25 实测，2026-12-05 07:49）

agent 在 attempt 里登记了 3 条 P3 候选（impl-bm64/impl-stg3/impl-w16）与一个新方向
`structure-residency`；persist 从不合并 candidates.yaml 的新增条目 → 下一轮从仓库卡
起跑，**登记白做**（每轮重写）。agent 写的 `refuted`（带 mechanism 的证伪）也丢了，
而证据门恰好要求「新增证伪必须写机制（机制能迁移）」。

| # | 判据 |
|---|---|
| ① | 新候选/方向/refuted 逐项追加进仓库卡，按 id 去重 |
| ② | 注释 / 既有条目 / 其它段逐字节保留，YAML 可解析 |
| ③ | 幂等；dry-run 不落盘 |
"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
PERSIST = REPO / "Plugins/ops/engine/persist.py"
CARD = "zz-merge-card"

REPO_TEXT = """\
# 这张卡的候选（注释必须保住）
bottleneck:
  bound: mixed

directions:
  - id: baseline
    class: tier
    level: P0
    status: open
    refutes: 0

candidates:
  - id: impl-a
    level: P0
    direction: baseline
    status: pending

refuted: []
"""

ATT_TEXT = """\
directions:
  - id: baseline
    class: tier
    level: P0
    status: open
    refutes: 0
  - id: structure-residency
    statement: 驻留/占空是否是结构卡点
    class: residency
    level: P3
    status: open
    refutes: 0

candidates:
  - id: impl-a
    level: P0
    direction: baseline
    status: pending
  - id: impl-w16
    level: P3
    direction: structure-residency
    status: pending
    language: triton
    expect: -5%
  - id: impl-stg3
    level: P3
    direction: barrier-width
    status: pending

refuted:
  - id: p2-grid-tail
    kind: direction
    direction: grid-tail
    reason: 实测 grid 均 %64==0
    mechanism: 尾波不存在时 grid-tail 收益恒为 0（可迁移）
    on: 2026-12-05
"""


def _load():
    spec = importlib.util.spec_from_file_location("_persist_cm_test", str(PERSIST))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


P = _load()


def _mk(tmp_path, repo_text=REPO_TEXT, att_text=ATT_TEXT):
    repo = tmp_path / "repo" / "Plugins" / "ops" / "skills" / CARD
    att = tmp_path / "attempt-1" / "skill" / "Plugins" / "ops" / "skills" / CARD
    repo.mkdir(parents=True)
    att.mkdir(parents=True)
    (repo / "candidates.yaml").write_text(repo_text, encoding="utf-8")
    (att / "candidates.yaml").write_text(att_text, encoding="utf-8")
    ctx = {"attempt_card": att, "card_dir": repo, "dry_run": False,
           "warnings": [], "skipped": [], "errors": [],
           "persist_ts": "2026-12-05T08:00:00"}
    return ctx, repo


# ── ① 三类新增都合进来 ──────────────────────────────────────────
def test_merges_new_candidates_directions_refuted(tmp_path):
    ctx, repo = _mk(tmp_path)
    r = P._step_candidates_merge(ctx)
    assert r["status"] == "written", r
    assert "impl-w16" in r["added"]["candidates"]
    assert "impl-stg3" in r["added"]["candidates"]
    assert "structure-residency" in r["added"]["directions"]
    assert "p2-grid-tail" in r["added"]["refuted"]
    doc = yaml.safe_load((repo / "candidates.yaml").read_text(encoding="utf-8"))
    cids = {c["id"] for c in doc["candidates"]}
    assert {"impl-a", "impl-w16", "impl-stg3"} <= cids, cids
    dids = {d["id"] for d in doc["directions"]}
    assert "structure-residency" in dids, dids
    assert any(str(x.get("id")) == "p2-grid-tail" for x in doc["refuted"]), doc["refuted"]
    # mechanism 必须原样保留（证据门要求）
    ref = [x for x in doc["refuted"] if x.get("id") == "p2-grid-tail"][0]
    assert ref.get("mechanism"), ref


# ── ② 注释与既有内容不动 ────────────────────────────────────────
def test_comments_and_existing_preserved(tmp_path):
    ctx, repo = _mk(tmp_path)
    P._step_candidates_merge(ctx)
    text = (repo / "candidates.yaml").read_text(encoding="utf-8")
    assert "# 这张卡的候选（注释必须保住）" in text
    doc = yaml.safe_load(text)
    assert doc["bottleneck"] == {"bound": "mixed"}
    old = [c for c in doc["candidates"] if c["id"] == "impl-a"][0]
    assert old["status"] == "pending"


# ── ③ 幂等 + dry-run ───────────────────────────────────────────
def test_idempotent(tmp_path):
    ctx, repo = _mk(tmp_path)
    P._step_candidates_merge(ctx)
    before = (repo / "candidates.yaml").read_text(encoding="utf-8")
    r2 = P._step_candidates_merge(ctx)
    assert r2["status"] == "no-op", r2
    assert (repo / "candidates.yaml").read_text(encoding="utf-8") == before


def test_dry_run_no_write(tmp_path):
    ctx, repo = _mk(tmp_path)
    ctx["dry_run"] = True
    before = (repo / "candidates.yaml").read_text(encoding="utf-8")
    r = P._step_candidates_merge(ctx)
    assert r["status"] == "would-write", r
    assert (repo / "candidates.yaml").read_text(encoding="utf-8") == before


def test_inline_empty_sections_supported(tmp_path):
    repo_text = "directions: []\ncandidates: []\nrefuted: []\n"
    ctx, repo = _mk(tmp_path, repo_text=repo_text)
    r = P._step_candidates_merge(ctx)
    assert r["status"] == "written", r
    doc = yaml.safe_load((repo / "candidates.yaml").read_text(encoding="utf-8"))
    # 仓库段为空 → attempt 里所有候选都会补进来（含 impl-a）
    assert {c["id"] for c in doc["candidates"]} == {"impl-a", "impl-w16",
                                                    "impl-stg3"}, doc["candidates"]


if __name__ == "__main__":
    unittest.main()
