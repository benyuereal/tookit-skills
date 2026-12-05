#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""persist：记录级审计通过的真实改进 → 晋升仓库基线（交付门另算）。

## 为什么（真臂 attempt-24 实测，2026-12-05 07:10）

`impl-kpack` 实测 0.15744（-3.7%），`claim_gate` 五项全过（口径/显著/精度/独立
证据/可定位），但 `run.promote_base` 因为**交付性能门** short（整卡达成率 41.9%）
没写 `base.json` → 下一轮仍以 impl-hip 为参照，改进无法滚动。

交付门回答「这一轮能不能交差」；晋升回答「这个实现是否已被可信地测快」。
本步骤按后者晋升：记录级审计通过 + 比当前基线更快 + 不是 VS_TASK_BASELINE。

| # | 判据 |
|---|---|
| ① | 更快且审计通过 → 写 base.json（prev 留痕）+ baseline_history 追加 |
| ② | 不更快 / 审计不过 / 只赢题目基线 → no-op |
| ③ | 幂等：晋升后同样记录不再重复写 |
"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PERSIST = REPO / "Plugins/ops/engine/persist.py"
CARD = "zz-promote-card"


def _load():
    spec = importlib.util.spec_from_file_location("_persist_prom_test", str(PERSIST))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


P = _load()


def _rec(ms, decision="ACCEPTED_NUMERICS_PENDING_E2E", **over):
    r = {"ts": "2026-12-05T06:46:15", "tag": "impl-x", "card": CARD,
         "cand_ms": ms, "decision": decision, "significant": True,
         "acc_ok": True, "evidence_kind": "vendor_library",
         "caliber": {"what": "op_call", "alloc": False, "state": "hot",
                     "shape": "pub-2048", "device": "gpu0"}}
    r.update(over)
    return r


def _mk(tmp_path, records, base_ms=0.16272):
    attempt = tmp_path / "attempt-1"
    repo = tmp_path / "repo"
    ac = attempt / "skill" / "Plugins" / "ops" / "skills" / CARD
    rc = repo / "Plugins" / "ops" / "skills" / CARD
    for c in (ac, rc):
        for rel in ("runs/loop", "baselines", "variants", "knowledge"):
            (c / rel).mkdir(parents=True, exist_ok=True)
        (c / "_common.py").write_text("VARIANTS = ()\n", encoding="utf-8")
    (rc / "baselines" / "base.json").write_text(json.dumps(
        {"base": "impl-hip", "ms": base_ms, "source_tag": "impl-hip",
         "ts": "2026-12-04T16:47:13"}), encoding="utf-8")
    ld = (attempt / "skill" / ".artifacts" / "C"
          / ("%s_attempt-1" % CARD) / "runs" / "loop")
    ld.mkdir(parents=True, exist_ok=True)
    (ac / "baselines" / "impl-x.py").write_text(
        '"""impl-x: 晋升测试用实现。"""\n\n\ndef moe_layer(*a, **k):\n    return None\n',
        encoding="utf-8")
    (ld / "20261205.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8")
    ctx = {"attempt": attempt, "skill": attempt / "skill", "card_name": CARD,
           "attempt_card": ac, "card_dir": rc, "dry_run": False,
           "repo_root": repo, "persist_ts": "2026-12-05T07:00:00",
           "skipped": [], "warnings": [], "errors": [],
           "artifact_dirs": [ld.parent.parent]}
    return ctx, rc


# ── ① 更快 + 审计通过 → 晋升 ────────────────────────────────────
def test_faster_accepted_promoted(tmp_path):
    ctx, rc = _mk(tmp_path, [_rec(0.15744)])
    r = P._step_promote_accepted(ctx)
    assert r["status"] == "written", r
    doc = json.loads((rc / "baselines" / "base.json").read_text(encoding="utf-8"))
    assert doc["base"] == "impl-x" and abs(doc["ms"] - 0.15744) < 1e-9
    assert doc["prev"] == "impl-hip"
    assert doc["source"] == "persist:promote_accepted"
    assert doc.get("shape") == "pub-2048", doc
    # 晋升后必须把**被测量实现**写回（file sha == base.record_sha）
    assert r["impl"]["status"] in ("written", "no-op"), r
    assert (rc / "baselines" / "impl-x.py").is_file()
    hist = (rc / "baselines" / "baseline_history.jsonl").read_text(encoding="utf-8")
    assert "impl-x" in hist


# ── ② 各种不晋升 ────────────────────────────────────────────────
def test_worse_than_base_not_promoted(tmp_path):
    ctx, rc = _mk(tmp_path, [_rec(0.17)])
    r = P._step_promote_accepted(ctx)
    assert r["status"] == "no-op", r
    doc = json.loads((rc / "baselines" / "base.json").read_text(encoding="utf-8"))
    assert doc["base"] == "impl-hip"


def test_vs_task_baseline_not_promoted(tmp_path):
    ctx, rc = _mk(tmp_path, [_rec(0.157, decision="ACCEPTED_VS_TASK_BASELINE")])
    r = P._step_promote_accepted(ctx)
    assert r["status"] == "no-op", r


def test_evidence_missing_not_promoted(tmp_path):
    ctx, rc = _mk(tmp_path, [_rec(0.157, evidence_kind="self-consistent-only")])
    r = P._step_promote_accepted(ctx)
    assert r["status"] == "no-op", r


def test_not_significant_not_promoted(tmp_path):
    ctx, rc = _mk(tmp_path, [_rec(0.157, significant=False)])
    r = P._step_promote_accepted(ctx)
    assert r["status"] == "no-op", r


# ── ③ 幂等 ─────────────────────────────────────────────────────
def test_idempotent(tmp_path):
    ctx, rc = _mk(tmp_path, [_rec(0.15744)])
    P._step_promote_accepted(ctx)
    before = (rc / "baselines" / "base.json").read_text(encoding="utf-8")
    r2 = P._step_promote_accepted(ctx)
    assert r2["status"] == "no-op", r2
    assert (rc / "baselines" / "base.json").read_text(encoding="utf-8") == before


if __name__ == "__main__":
    unittest.main()


# ── ④ caliber 归一：device 在 env 里也算口径齐全 ─────────────────
def test_caliber_device_from_env_promotes(tmp_path):
    """真臂实测：impl-kpack 记录 caliber.device=unstated 但 env.gfx 有值。

    与 `loop._record_caliber` 同口径归一，否则合规记录被误杀、改进晋升不了。
    """
    rec = _rec(0.15744)
    rec["caliber"] = {"what": "op_call", "alloc": False, "state": "hot",
                      "shape": "pub-2048", "device": "unstated"}
    rec["env"] = {"gfx": "gfx938", "device": "gpu0"}
    ctx, rc = _mk(tmp_path, [rec])
    r = P._step_promote_accepted(ctx)
    assert r["status"] == "written", r


def test_cross_shape_not_promoted(tmp_path):
    """pub-4096 的记录不能拿 pub-2048 的 base.ms 比较（跨形状必错）。"""
    rec = _rec(0.15)
    rec["shape"] = {"_name": "pub-4096"}
    ctx, rc = _mk(tmp_path, [rec])
    r = P._step_promote_accepted(ctx)
    assert r["status"] == "no-op", r
