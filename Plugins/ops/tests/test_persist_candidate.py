#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""persist 回写冠军时**同时写候选条目**（D25 第二半）的守卫。

## 为什么（真臂 attempt-13 实测，2026-12-05）

persist 回写只写了 `baselines/<tag>.py` + `variants/<tag>.json` +
`_common.py` 注册 —— **没写 `candidates.yaml` 条目** → 引擎拒跑自己的冠军：
「不在 candidates.yaml 的队列里」；agent 现场补 direction/expect/action_class
才能测（约 2 分钟）。

判据：
| # | 判据 |
|---|---|
| ① | 回写后卡里多一条 `purpose=calibration` 候选（不声称收益、不吃方向预算） |
| ② | **只追加**：既有注释、其它段、已有候选逐字节不动 |
| ③ | 幂等：已有同 id 候选 → no-op，文件不变 |
| ④ | 字段合规：四项纪律字段齐（否则 run 的纪律门会拒） |
"""
import importlib.util
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
PERSIST = REPO / "Plugins" / "ops" / "engine" / "persist.py"


def _load():
    spec = importlib.util.spec_from_file_location("_persist_cand_test", str(PERSIST))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


P = _load()

CARD_YAML = """\
# 这张卡的候选队列（注释必须保住 —— safe_dump 会把它们全吃掉）
bottleneck:
  bound: mixed
  derive_evidence: 实测

directions:
  - {id: baseline, statement: 取口径, status: open, refutes: 0}
  - {id: occupancy, statement: 驻留, status: open, refutes: 0}

defaults:
  base: ref-heavy

candidates:
  - {id: baseline-ref, direction: baseline, status: pending, priority: 1}

refuted: []
"""


def _ctx(tmp_path, dry_run=False):
    return {"card_dir": Path(tmp_path), "dry_run": dry_run, "warnings": [],
            "skipped": [], "persist_ts": "2026-12-05T01:00:00", "errors": []}


def _card(tmp_path, text=CARD_YAML):
    card = Path(tmp_path) / "op-x"
    card.mkdir(parents=True)
    (card / "candidates.yaml").write_text(text, encoding="utf-8")
    return card


def test_appends_calibration_candidate(tmp_path):
    card = _card(tmp_path)
    ctx = _ctx(card)
    r = P._ensure_candidate_entry(ctx, "impl-hip", ms=0.1635)
    assert r["status"] == "written" and r["written"] is True
    doc = yaml.safe_load((card / "candidates.yaml").read_text(encoding="utf-8"))
    ids = [c["id"] for c in doc["candidates"]]
    assert "impl-hip" in ids
    cand = [c for c in doc["candidates"] if c["id"] == "impl-hip"][0]
    assert cand["purpose"] == "calibration"
    assert cand["counts_as_optimization"] is False
    assert cand["source"] == "persist:champion"
    assert cand["direction"] == "baseline"
    # 归因门要 class（direction=baseline 不在 surfaces.yaml）
    assert cand.get("class"), "calibration 候选缺 class（会被归因门拒）"
    for k in ("cost_account", "change_scope", "expected_evidence",
              "precise_target_evidence"):
        assert cand.get(k), "缺 %s（run 的纪律门会拒）" % k
    assert cand["cost_account"]["verdict"] == "neutral"


def test_comments_and_existing_rows_survive(tmp_path):
    card = _card(tmp_path)
    before = (card / "candidates.yaml").read_text(encoding="utf-8")
    P._ensure_candidate_entry(_ctx(card), "impl-hip")
    after = (card / "candidates.yaml").read_text(encoding="utf-8")
    assert "# 这张卡的候选队列" in after, "注释被吃掉了（禁止 safe_dump 往返）"
    for line in before.splitlines():
        if line.strip():
            assert line in after, "既有行被改动：%r" % line


def test_idempotent(tmp_path):
    card = _card(tmp_path)
    P._ensure_candidate_entry(_ctx(card), "impl-hip")
    text1 = (card / "candidates.yaml").read_text(encoding="utf-8")
    r2 = P._ensure_candidate_entry(_ctx(card), "impl-hip")
    text2 = (card / "candidates.yaml").read_text(encoding="utf-8")
    assert r2["status"] == "no-op"
    assert text1 == text2


def test_missing_candidates_yaml_is_absent_not_error(tmp_path):
    card = Path(tmp_path) / "op-y"
    card.mkdir()
    r = P._ensure_candidate_entry(_ctx(card), "impl-hip")
    assert r["status"] == "absent"


def test_dry_run_does_not_write(tmp_path):
    card = _card(tmp_path)
    before = (card / "candidates.yaml").read_text(encoding="utf-8")
    r = P._ensure_candidate_entry(_ctx(card, dry_run=True), "impl-hip")
    assert r["status"] == "would-write"
    assert (card / "candidates.yaml").read_text(encoding="utf-8") == before


def test_section_without_existing_items_uses_default_indent(tmp_path):
    text = "bottleneck:\n  bound: mixed\ndirections:\n  - {id: baseline}\ncandidates:\nrefuted: []\n"
    card = _card(tmp_path, text)
    P._ensure_candidate_entry(_ctx(card), "impl-hip")
    doc = yaml.safe_load((card / "candidates.yaml").read_text(encoding="utf-8"))
    assert doc["candidates"][0]["id"] == "impl-hip"
