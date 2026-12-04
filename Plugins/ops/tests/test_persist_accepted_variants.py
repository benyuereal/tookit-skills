#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""persist：**非冠军但 ACCEPTED** 的实现也要持久化。

## 为什么（真臂 attempt-22 实测，2026-12-05）

`impl-kpack` 实测 pub-2048 0.15712 ms（-4.1%）、精度 OK，但那个样本没被判成
冠军（先 VS_TASK_BASELINE，后又因降级 bug 被降级）→ persist 只写冠军 →
**实现丢失**，下一轮只能重写。

| # | 判据 |
|---|---|
| ① | 账本里 ACCEPTED_*（非冠军）的变体 → 源码/registry/_common 注册/候选条目都写回 |
| ② | 幂等：已注册的变体不再重复写（第二次 no-op） |
| ③ | REJECTED_* 不写回（别把失败实现偷偷收进来） |
"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PERSIST = REPO / "Plugins/ops/engine/persist.py"
CARD = "zz-accepted-card"

COMMON = '''VARIANTS = ()

def get_runner(name, **kwargs):
    p = str(name or "").strip()
    if p == "ref-heavy":
        return None
    raise KeyError(p)
'''

LEDGER = {"ts": "2026-12-05T06:19:08", "tag": "impl-x", "card": CARD,
          "cand_ms": 0.1571200042963028, "decision": "ACCEPTED_VS_TASK_BASELINE"}


def _load():
    spec = importlib.util.spec_from_file_location("_persist_acc_test", str(PERSIST))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


P = _load()


def _mk(tmp_path, records):
    attempt = tmp_path / "attempt-1"
    repo = tmp_path / "repo"
    ac = attempt / "skill" / "Plugins" / "ops" / "skills" / CARD
    rc = repo / "Plugins" / "ops" / "skills" / CARD
    for c in (ac, rc):
        for rel in ("runs/loop", "baselines", "variants", "knowledge"):
            (c / rel).mkdir(parents=True, exist_ok=True)
        (c / "_common.py").write_text(COMMON, encoding="utf-8")
        (c / "candidates.yaml").write_text(
            "directions: []\ncandidates: []\nrefuted: []\n", encoding="utf-8")
    (ac / "baselines" / "impl-x.py").write_text(
        '"""impl-x: 测试用实现。"""\n\n\ndef moe_layer(*a, **k):\n    return None\n',
        encoding="utf-8")
    ld = (attempt / "skill" / ".artifacts" / "C"
          / ("%s_attempt-1" % CARD) / "runs" / "loop")
    ld.mkdir(parents=True)
    (ld / "20261205.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8")
    ctx = {"attempt": attempt, "skill": attempt / "skill", "card_name": CARD,
           "attempt_card": ac, "card_dir": rc, "dry_run": False,
           "repo_root": repo, "persist_ts": "2026-12-05T06:40:00",
           "skipped": [], "warnings": [], "errors": [],
           "artifact_dirs": [ld.parent.parent]}
    return ctx, rc


# ── ① ACCEPTED 实现写回 ─────────────────────────────────────────
def test_accepted_variant_persisted(tmp_path):
    ctx, rc = _mk(tmp_path, [LEDGER])
    r = P._step_accepted_variants(ctx)
    assert r["status"] == "written", r
    assert "impl-x" in r["variants"], r
    assert (rc / "baselines" / "impl-x.py").is_file()
    common = (rc / "_common.py").read_text(encoding="utf-8")
    assert '"impl-x"' in common and "_load_impl_x" in common, common
    assert (rc / "variants" / "impl-x.json").is_file()
    cand = (rc / "candidates.yaml").read_text(encoding="utf-8")
    assert "impl-x" in cand, cand
    assert ('purpose: "performance"' in cand
            or "purpose: performance" in cand), (
        "ACCEPTED 实现回写后应可 claim（不是 calibration）：%r" % cand)


# ── ② 幂等 ─────────────────────────────────────────────────────
def test_second_call_is_noop(tmp_path):
    ctx, rc = _mk(tmp_path, [LEDGER])
    P._step_accepted_variants(ctx)
    common_after_first = (rc / "_common.py").read_text(encoding="utf-8")
    r2 = P._step_accepted_variants(ctx)
    assert r2["status"] == "no-op", r2
    assert (rc / "_common.py").read_text(encoding="utf-8") == common_after_first


# ── ③ 失败实现不写回 ────────────────────────────────────────────
def test_rejected_variant_not_persisted(tmp_path):
    bad = dict(LEDGER, decision="REJECTED_NO_GAIN")
    ctx, rc = _mk(tmp_path, [bad])
    r = P._step_accepted_variants(ctx)
    assert r["status"] == "no-op", r
    assert not (rc / "baselines" / "impl-x.py").exists()


if __name__ == "__main__":
    unittest.main()


# ── ④ 已注册但实现变了 → 仍要更新（attempt-24 缺口）──────────────
def test_registered_variant_with_changed_sha_is_updated(tmp_path):
    """名字已注册 ≠ 实现没变：attempt-24 里 impl-kpack 被改进过（sha 变了），
    只按「有没有注册」跳过 → 被测量的新版本丢在 attempt 里。
    """
    ctx, rc = _mk(tmp_path, [LEDGER])
    # 预置：仓库已注册 impl-x，但版本是旧的（sha 与 attempt 源码不同）
    (rc / "variants" / "impl-x.json").write_text(json.dumps(
        {"tag": "impl-x", "impl_path": "baselines/impl-x.py",
         "sha256": "0" * 64, "ms": 0.2}), encoding="utf-8")
    (rc / "baselines" / "impl-x.py").write_text(
        '"""old version"""\n\n\ndef moe_layer(*a, **k):\n    return "old"\n',
        encoding="utf-8")
    r = P._step_accepted_variants(ctx)
    assert r["status"] == "written", r
    new_src = (rc / "baselines" / "impl-x.py").read_text(encoding="utf-8")
    assert "old version" not in new_src, "实现没被更新"
    var = json.loads((rc / "variants" / "impl-x.json").read_text(encoding="utf-8"))
    import hashlib
    want = hashlib.sha256(new_src.encode("utf-8")).hexdigest()
    assert var["sha256"] == want, (var.get("sha256"), want)
