#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""persist 把 attempt 卡的**方向计数**合并回仓库卡（只增不减、注释保护）。

## 为什么（2026-12-05 真臂实证）

`run` 的证伪回写发生在 **attempt 卡**的 candidates.yaml；不写回仓库卡的话，
每轮 persist 后 refutes 归零 → 「P0–P4 覆盖 / 方向预算」下一轮全丢，
P2 被证伪 9 次仍显示 refutes=0。本步骤就是这条链的最后一环。

| # | 判据 |
|---|---|
| ① | refutes 取 max(attempt, repo)；任一 exhausted → exhausted |
| ② | 只增不减：repo 已经更高时不许降 |
| ③ | 注释/其它方向/其它段落逐字节保留；写完 YAML 可解析 |
| ④ | 幂等 + dry-run 不落盘 |
"""
import importlib.util
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
PERSIST = REPO / "Plugins" / "ops" / "engine" / "persist.py"


def _load():
    spec = importlib.util.spec_from_file_location("_persist_dc_test", str(PERSIST))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


P = _load()

INLINE = """\
# 注释必须保住
directions:
  - {id: occupancy, level: P2, class: residency, status: open, refutes: %d}
  - {id: grid-tail, level: P2, class: residency, status: %s, refutes: %d}
candidates:
  - {id: p2-occupancy, level: P2, direction: occupancy, status: pending}
"""

BLOCK = """\
directions:
  - id: occupancy
    level: P2
    status: open
    refutes: 0
candidates: []
"""


def _ctx(tmp_path, repo_text, attempt_text, dry_run=False):
    repo = tmp_path / "repo-card"
    att = tmp_path / "attempt-card"
    repo.mkdir()
    att.mkdir()
    (repo / "candidates.yaml").write_text(repo_text, encoding="utf-8")
    (att / "candidates.yaml").write_text(attempt_text, encoding="utf-8")
    return {"attempt_card": att, "card_dir": repo, "dry_run": dry_run,
            "warnings": [], "skipped": [], "errors": [],
            "persist_ts": "2026-12-05T04:00:00"}


def test_merges_max_and_seals_inline(tmp_path):
    ctx = _ctx(tmp_path,
               INLINE % (0, "open", 0),
               INLINE % (2, "exhausted", 1))
    r = P._step_direction_counts(ctx)
    assert r["status"] == "written", r
    assert r["merged"]["occupancy"] == {"refutes": 2, "sealed": True}
    assert r["merged"]["grid-tail"]["refutes"] == 1
    doc = yaml.safe_load((ctx["card_dir"] / "candidates.yaml").read_text(encoding="utf-8"))
    d = {x["id"]: x for x in doc["directions"]}
    assert d["occupancy"]["refutes"] == 2 and d["occupancy"]["status"] == "exhausted"
    assert d["grid-tail"]["refutes"] == 1
    assert "# 注释必须保住" in (ctx["card_dir"] / "candidates.yaml").read_text(encoding="utf-8")


def test_never_downgrades_repo(tmp_path):
    ctx = _ctx(tmp_path,
               INLINE % (3, "exhausted", 0),
               INLINE % (1, "open", 0))
    r = P._step_direction_counts(ctx)
    # repo 的 refutes=3 高于 attempt 的 1 → 值不许降（可以补 exhausted 状态）
    doc = yaml.safe_load((ctx["card_dir"] / "candidates.yaml").read_text(encoding="utf-8"))
    d = {x["id"]: x for x in doc["directions"]}
    assert d["occupancy"]["refutes"] == 3, "repo 更高时不许降"
    assert d["occupancy"]["status"] == "exhausted"
    if r["status"] == "written":
        assert r["merged"]["occupancy"]["refutes"] == 3


def test_block_format(tmp_path):
    ctx = _ctx(tmp_path, BLOCK, BLOCK.replace("refutes: 0", "refutes: 2"))
    r = P._step_direction_counts(ctx)
    assert r["status"] == "written", r
    doc = yaml.safe_load((ctx["card_dir"] / "candidates.yaml").read_text(encoding="utf-8"))
    assert doc["directions"][0]["refutes"] == 2


def test_idempotent(tmp_path):
    ctx = _ctx(tmp_path, INLINE % (0, "open", 0), INLINE % (2, "exhausted", 1))
    P._step_direction_counts(ctx)
    before = (ctx["card_dir"] / "candidates.yaml").read_text(encoding="utf-8")
    r2 = P._step_direction_counts(ctx)
    after = (ctx["card_dir"] / "candidates.yaml").read_text(encoding="utf-8")
    assert r2["status"] == "no-op"
    assert before == after


def test_dry_run_does_not_write(tmp_path):
    ctx = _ctx(tmp_path, INLINE % (0, "open", 0), INLINE % (2, "exhausted", 1),
               dry_run=True)
    before = (ctx["card_dir"] / "candidates.yaml").read_text(encoding="utf-8")
    r = P._step_direction_counts(ctx)
    assert r["status"] == "would-write", r
    assert (ctx["card_dir"] / "candidates.yaml").read_text(encoding="utf-8") == before


def test_missing_files_absent(tmp_path):
    ctx = {"attempt_card": tmp_path / "a", "card_dir": tmp_path / "b",
           "warnings": [], "dry_run": False}
    assert P._step_direction_counts(ctx)["status"] == "absent"
