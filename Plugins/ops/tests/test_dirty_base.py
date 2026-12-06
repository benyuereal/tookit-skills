#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4-A（2026-12-06）：脏采样熔断 —— 基准 = **该 base 自己的历史** + contended 分类。

## 被修的 bug（attempt-64 真臂）

旧 `_base_health()` 拿「同 shape **全部**记录里最快的 base_ms」当 base 可信性
基准 —— 那通常是**冠军当分母**时测出的数。弱 base 不可能落在冠军 3% 以内
⇒ 每轮都熔断；而「冠军不能当 base（防重测）」又让 agent 换不回去 ⇒ 无解死锁，
弱 base 永远产不出可 claim 的校准/结论。attempt-64 thinking 原文：

    "circuit breaker compares base measurement to the CHAMPION's best,
     not the base's own best. That's a bug/mismatch"

## 锁住的新语义（P4-A）

| # | 判据 |
|---|---|
| ① | 弱但**自身稳定**的 base（历史 ~0.300 ms，本轮 0.3005 ms）→ 不熔断；校准可 claimable |
| ② | base **自身漂移** >3%（0.300 → 0.330）→ 熔断 INCONCLUSIVE_DIRTY + retry 提示 |
| ③ | contended 采样（HCU 超阈 / window.contention=dirty）→ INCONCLUSIVE_DIRTY：不计方向 refute、不写 best |
| ④ | 不撤已有 claimable bench_std 记录（脏数对不上旧档 ⇒ 旧档保留） |
| ⑤ | 无历史时用同轮重复测量方差（base_mad/median >5% → 熔断） |

跑法：`pytest Plugins/ops/tests/test_dirty_base.py -q`
"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, str(ENGINE / fname))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# 用独立模块实例加载 loop.py（与 test_loop.py 同一做法）：`_engine("loop_run_eval")`
# 拿到的是 loop.py 运行时真正使用的那一份阶段模块，不是测试另开的一份。
_loop = _load("_loop_dirty_base_test", "loop.py")
E = _loop._engine("loop_run_eval")
DELIV = _loop._DELIV


# ----------------------------------------------------------------------
# fixture：账本 / 上下文 / I/O 边界
# ----------------------------------------------------------------------
def _write_ledger(card, records):
    d = Path(str(card)) / "runs" / "loop"
    d.mkdir(parents=True, exist_ok=True)
    (d / "hist.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8")


def _hist(shape, base_variant, base_ms, ts, measure_mode="event_isolated",
          decision="ACCEPTED_BITEXACT"):
    return {"ts": ts, "tag": "impl-cand", "shape": shape,
            "base_ms": base_ms, "base_mad": round(base_ms * 0.003, 6),
            "base_variant": base_variant, "measure_mode": measure_mode,
            "base_health": {"ok": True}, "decision": decision,
            "cand_ms": round(base_ms * 0.99, 6)}


def _weak_stable_history(card, shape="pub-2048"):
    """弱 base（impl-weak，~0.300 ms）自身稳定；冠军水位（impl-champ 0.19）在账本里。

    这正是 attempt-64 的死锁场景：按「全 shape 最快 base_ms」算，冠军水位
    0.1895 会把 0.3005 的弱 base 判成「慢 58% ⇒ 脏窗口 ⇒ 熔断」。
    """
    _write_ledger(card, [
        _hist(shape, "impl-champ", 0.1900, "2026-12-04T10:00:00"),
        _hist(shape, "impl-weak", 0.3000, "2026-12-04T10:05:00"),
        _hist(shape, "impl-champ", 0.1895, "2026-12-04T10:10:00"),
        _hist(shape, "impl-weak", 0.2995, "2026-12-04T10:15:00"),
        _hist(shape, "impl-weak", 0.3010, "2026-12-04T10:20:00"),
    ])


def _run(base_ms=0.3005, base_mad=0.0012, shape="pub-2048"):
    return {"shape": shape, "base_ms": base_ms, "base_mad": base_mad, "variants": []}


def _variant(tag="impl-weak-cand", ms=0.2995, mad=0.0012, delta_pct=-0.33):
    return {"tag": tag, "ms": ms, "mad": mad, "delta_pct": delta_pct}


def _ctx(card, declared=None, order=None):
    return {
        "ab": {"shape": {"_name": "pub-2048"}, "runs": [], "measure_mode": None},
        "acc": {}, "tol": 2e-3, "primary": "1", "stress_mult": 1.5,
        "order": order or ["ERROR", "REJECTED_ACCURACY", "REJECTED_NO_GAIN",
                           "INCONCLUSIVE", "ACCEPTED_NO_NUMERICS",
                           "ACCEPTED_NUMERICS_PENDING_E2E", "ACCEPTED",
                           "ACCEPTED_BITEXACT"],
        "_base_res": {"base": "impl-weak", "provenance": "promoted",
                      "injectable": True, "known": {}, "shapes": ["pub-2048"],
                      "reason": ""},
        "declared": declared or {},
        "card": Path(str(card)),
        "_doc": {}, "_hcu": [],
        # _record_variant 需要的上下文
        "tags": ["impl-weak-cand"], "refuted": {},
        "_tol_meta": {"evidence_kind": "independent_reference",
                      "evidence_kind_source": "fixture", "sha256": "x"},
        "_skip_pf": False, "bound": "mem", "cmd": ["python", "loop.py"],
        "_analysis_probs": [],
    }


def _args(**kw):
    base = dict(e2e=None, s=0, force=False, no_acc=False)
    base.update(kw)
    return SimpleNamespace(**base)


def _state():
    return {"worst": None, "_best_tag": None, "_best_ms": None}


_CAND_YAML = """\
directions:
  - id: split-k
    status: open
    refutes: 0
candidates:
  - id: impl-weak-cand
    direction: split-k
    variant: impl-weak-cand
    level: P2
    status: pending
refuted: []
"""


# ----------------------------------------------------------------------
# ① 弱但稳定的 base → 不熔断（与冠军水位无关）
# ----------------------------------------------------------------------
def test_weak_but_stable_base_is_not_tripped(tmp_path):
    card = tmp_path / "card"
    card.mkdir()
    _weak_stable_history(card)
    run = _run()
    trust = E.base_trust(str(card), "pub-2048", "impl-weak", run,
                         ctx=_ctx(card))
    assert trust["ok"] is True, trust
    assert trust["kind"] == "clean"
    assert trust["n"] == 3, trust            # 只数该 base 自己的 3 条，不混冠军
    assert trust["median_ms"] is not None
    assert abs(trust["deviation_pct"]) < 1.0, trust
    # 旧基准（全 shape 最快 base_ms = 冠军水位 0.1895）会误判「慢 58% ⇒ 脏窗口」
    old = _loop._base_health(str(card), "pub-2048", run["base_ms"])
    assert old["ok"] is False, \
        "旧基准应当误熔断（这就是 attempt-64 的无解死锁）：%r" % old


def test_weak_stable_base_calibration_is_claimable(tmp_path, monkeypatch):
    card = tmp_path / "card"
    card.mkdir()
    _weak_stable_history(card)
    monkeypatch.setattr(E._BASE, "_V2C", {"impl-weak-cand": "impl-weak-cand"})
    declared = {"impl-weak-cand": {"purpose": "calibration", "level": "P2",
                                   "direction": "calib"}}
    ctx = _ctx(card, declared=declared)
    run = _run()
    v = _variant()
    state = _state()
    dec = E._decide_variant(_args(), ctx, run, v, state)
    assert dec["decision"] == "CALIBRATION_ONLY", dec
    assert dec["_base_trust"]["ok"] is True
    ok, why = DELIV.is_claimable_decision(dec["decision"])
    assert ok, why
    assert state["worst"] is None             # 校准不参与 worst（不声称收益）


def test_dirty_calibration_still_reports_worst(tmp_path, monkeypatch):
    """校准轮也逃不掉 contended：脏数字不可 claim；合计判定必须报脏，不能报校准。"""
    card = tmp_path / "card"
    card.mkdir()
    _weak_stable_history(card)
    monkeypatch.setattr(E._BASE, "_V2C", {"impl-weak-cand": "impl-weak-cand"})
    ctx = _ctx(card, declared={"impl-weak-cand": {"purpose": "calibration",
                                                  "level": "P2"}})
    ctx["_hcu"] = [5, 9, 88, 7, 4]
    state = _state()
    dec = E._decide_variant(_args(), ctx, _run(), _variant(), state)
    assert dec["decision"] == "INCONCLUSIVE_DIRTY", dec
    assert state["worst"] == "INCONCLUSIVE_DIRTY"


# ----------------------------------------------------------------------
# ② base 自身漂移 >3% → 熔断 + retry 提示
# ----------------------------------------------------------------------
def test_base_drift_trips_with_retry_hint(tmp_path):
    card = tmp_path / "card"
    card.mkdir()
    _weak_stable_history(card)
    run = _run(base_ms=0.3300)                # 比自身中位数 0.300 慢 10%
    trust = E.base_trust(str(card), "pub-2048", "impl-weak", run,
                         ctx=_ctx(card))
    assert trust["ok"] is False, trust
    assert trust["kind"] == E.DIRTY_BASE_DRIFT
    assert "它自己" in trust["reason"]
    assert "重测" in trust["retry_hint"]


def test_base_drift_decision_and_record_and_no_refute(tmp_path, monkeypatch):
    card = tmp_path / "card"
    card.mkdir()
    _weak_stable_history(card)
    (card / "candidates.yaml").write_text(_CAND_YAML, encoding="utf-8")
    _patch_io(monkeypatch)
    captured = []
    monkeypatch.setattr(E, "append_record",
                        lambda _card, rec: captured.append(rec))
    monkeypatch.setattr(E._BASE, "_V2C", {"impl-weak-cand": "impl-weak-cand"})

    ctx = _ctx(card)
    run = _run(base_ms=0.3300)
    v = _variant(ms=0.2995, delta_pct=-9.2)
    a = _args()
    state = _state()
    dec = E._decide_variant(a, ctx, run, v, state)
    assert dec["decision"] == "INCONCLUSIVE_DIRTY", dec
    assert dec["_base_trust"]["kind"] == E.DIRTY_BASE_DRIFT
    assert "重测" in dec["why"]
    assert state["worst"] == "INCONCLUSIVE_DIRTY"
    assert state["_best_tag"] is None          # 不写 best

    E._record_variant(a, ctx, run, v, dec, {})
    assert len(captured) == 1
    rec = captured[0]
    assert rec["decision"] == "INCONCLUSIVE_DIRTY"
    assert rec["dirty_kind"] == "base_drift"
    assert rec["needs_remeasure"] is True
    assert "重测" in (rec["retry_hint"] or "")
    assert rec["falsified"] is None             # 不计方向 refute
    assert rec["claimable"] is False
    assert rec["base_trust"]["kind"] == "base_drift"

    # 方向 refute 回写：脏判定不是证伪 ⇒ 计数不变
    before = (card / "candidates.yaml").read_text(encoding="utf-8")
    bumped = _loop._bump_direction_refutes(
        card, {}, {"impl-weak-cand": {"direction": "split-k", "level": "P2"}},
        {"impl-weak-cand": [rec]}, ["impl-weak-cand"])
    assert bumped == [], bumped
    assert (card / "candidates.yaml").read_text(encoding="utf-8") == before


# ----------------------------------------------------------------------
# ③ contended 采样 → INCONCLUSIVE_DIRTY（不计 refute、不写 best）
# ----------------------------------------------------------------------
def test_contended_hcu_samples_are_inconclusive_dirty(tmp_path):
    card = tmp_path / "card"
    card.mkdir()
    _weak_stable_history(card)
    ctx = _ctx(card)
    ctx["_hcu"] = [8, 12, 73, 9, 6]            # 测量期间另一个任务在占卡
    run = _run()
    trust = E.base_trust(str(card), "pub-2048", "impl-weak", run, ctx=ctx)
    assert trust["ok"] is False, trust
    assert trust["kind"] == E.DIRTY_CONTENDED
    assert "HCU" in trust["reason"]
    assert "安静" in trust["retry_hint"]


def test_contended_window_stamp_is_dirty(tmp_path):
    card = tmp_path / "card"
    card.mkdir()
    _weak_stable_history(card)
    ctx = _ctx(card)
    ctx["_doc"] = {"window": {"contention": "dirty", "reason": "HCU=55%"}}
    trust = E.base_trust(str(card), "pub-2048", "impl-weak", _run(), ctx=ctx)
    assert trust["kind"] == E.DIRTY_CONTENDED
    assert "bench_std.window.contention=dirty" in trust["reason"]


def test_contended_decision_not_refute_no_best(tmp_path, monkeypatch):
    card = tmp_path / "card"
    card.mkdir()
    _weak_stable_history(card)
    _patch_io(monkeypatch)
    captured = []
    monkeypatch.setattr(E, "append_record",
                        lambda _card, rec: captured.append(rec))
    monkeypatch.setattr(E._BASE, "_V2C", {"impl-weak-cand": "impl-weak-cand"})
    ctx = _ctx(card)
    ctx["_hcu"] = [8, 12, 73, 9, 6]
    run = _run()
    v = _variant(ms=0.2900, mad=0.0020, delta_pct=-3.5)   # 看着像真收益
    a = _args()
    state = _state()
    dec = E._decide_variant(a, ctx, run, v, state)
    assert dec["decision"] == "INCONCLUSIVE_DIRTY", dec
    assert dec["_base_trust"]["kind"] == "contended"
    assert state["_best_tag"] is None
    assert state["worst"] == "INCONCLUSIVE_DIRTY"
    assert E._falsified_of("INCONCLUSIVE_DIRTY") is None

    E._record_variant(a, ctx, run, v, dec, {})
    rec = captured[0]
    assert rec["dirty_kind"] == "contended"
    assert rec["falsified"] is None
    ok, _why = DELIV.is_claimable_decision(rec["decision"])
    assert not ok


# ----------------------------------------------------------------------
# ④ 不撤已有 claimable bench_std（脏数对不上旧档 ⇒ 旧档保留）
# ----------------------------------------------------------------------
def _bench_std_with_row(path, median_ms):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "task": "op-x", "impl": "x.py:fn", "claimable": True,
        "shapes": [{"uuid": "pub-2048", "axes": {"S": 2048},
                    "median_ms": median_ms, "min_ms": median_ms,
                    "iters": 100, "warmup": 10, "l2_flush_bytes": 1}]},
        ensure_ascii=False), encoding="utf-8")


def test_contended_keeps_existing_claimable_bench_std(tmp_path):
    bs = tmp_path / "results" / "bench_std.json"
    _bench_std_with_row(bs, 0.2800)            # 上一轮干净窗口的 claimable 交付物
    dirty_rec = {"cand_ms": 0.3510, "decision": "INCONCLUSIVE_DIRTY",
                 "shape": "pub-2048"}
    res = DELIV.finalize_bench_std(str(bs), [dirty_rec])
    assert res["dropped"] == [], res
    assert "pub-2048" in res["kept"], res
    doc = json.loads(bs.read_text(encoding="utf-8"))
    assert doc["claimable"] is True
    assert doc["shapes"][0]["median_ms"] == 0.2800


def test_contended_numbers_themselves_are_not_claimable(tmp_path):
    """边界：脏窗口自己测出的数（能对上本轮记录）仍然不可 claim。"""
    bs = tmp_path / "results" / "bench_std.json"
    _bench_std_with_row(bs, 0.3510)            # 本轮脏窗口写下的数
    dirty_rec = {"cand_ms": 0.3510, "decision": "INCONCLUSIVE_DIRTY",
                 "shape": "pub-2048"}
    res = DELIV.finalize_bench_std(str(bs), [dirty_rec])
    assert res["removed"] is True, res
    assert res["audit_path"] and Path(res["audit_path"]).is_file()


# ----------------------------------------------------------------------
# ⑤ 无历史 → 同轮重复测量方差
# ----------------------------------------------------------------------
def test_no_history_uses_round_repeat_variance(tmp_path):
    card = tmp_path / "card"
    (card / "runs" / "loop").mkdir(parents=True)
    ctx = _ctx(card)
    calm = E.base_trust(str(card), "pub-2048", "impl-weak",
                        _run(base_ms=0.3005, base_mad=0.0012), ctx=ctx)
    assert calm["ok"] is True and calm["source"] == "none", calm
    noisy = E.base_trust(str(card), "pub-2048", "impl-weak",
                         _run(base_ms=0.3005, base_mad=0.0300), ctx=ctx)
    assert noisy["ok"] is False, noisy
    assert noisy["kind"] == E.DIRTY_BASE_NOISY
    assert "重测" in noisy["retry_hint"]


def test_history_ignores_other_base_and_dirty_windows(tmp_path):
    """历史只数该 base 自己 + 只数干净窗口 —— 这是修复的核心过滤。"""
    card = tmp_path / "card"
    card.mkdir()
    _write_ledger(card, [
        _hist("pub-2048", "impl-champ", 0.1900, "2026-12-04T10:00:00"),
        _hist("pub-2048", "impl-weak", 0.3000, "2026-12-04T10:05:00"),
        # 脏窗口记录（base_health.ok=False）不能当基准
        dict(_hist("pub-2048", "impl-weak", 0.5000, "2026-12-04T10:10:00"),
             base_health={"ok": False, "reason": "脏窗口"}),
        # 别的 shape 不能当基准
        _hist("pub-4096", "impl-weak", 0.7000, "2026-12-04T10:15:00"),
    ])
    hist = E._base_history(str(card), "pub-2048", "impl-weak")
    assert hist["n"] == 1, hist
    assert hist["median"] == 0.3000
    assert hist["best"] == 0.3000


# ----------------------------------------------------------------------
# ⑥ 判定序：INCONCLUSIVE_DIRTY 必须在表里（loop.py 的 order 表本轮不改）
# ----------------------------------------------------------------------
def test_dirty_order_extended_before_inconclusive():
    seq = E._ensure_dirty_order(["ERROR", "INCONCLUSIVE", "ACCEPTED"])
    assert E.INCONCLUSIVE_DIRTY in seq
    assert seq.index(E.INCONCLUSIVE_DIRTY) < seq.index("INCONCLUSIVE")


# ----------------------------------------------------------------------
# I/O 边界：记录逻辑只测判定+记账，不落盘/不跑探测
# ----------------------------------------------------------------------
def _patch_io(monkeypatch):
    monkeypatch.setattr(E, "_five_tuple", lambda card, doc, ab: {})
    monkeypatch.setattr(E, "_five_tuple_of", lambda card, rec: ({}, []))
    monkeypatch.setattr(E, "_env_fingerprint", lambda: {})
    monkeypatch.setattr(E, "_ledger_impl_text", lambda card, tag: "impl/x.py:fn")
    monkeypatch.setattr(E, "_variant_backend", lambda card, tag: "triton")
    monkeypatch.setattr(E, "_engine", lambda name: None)
    monkeypatch.setattr(E, "_base_health",
                        lambda card, shape, base_ms: {"ok": True,
                                                      "deviation_pct": None,
                                                      "history_ms": None,
                                                      "reason": ""})


if __name__ == "__main__":
    unittest.main()
