#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4-B（2026-12-06）：`purpose` 豁免后门的回归 + 属性测试。

## 背景（attempt-64 实测）

agent 发现「消融件（`purpose: ablation`）不受层/语言门约束」，随后把想做的
实现挂到 `purpose: ablation` / `purpose: calibration` 上：语言门、层门、
方向预算门一律绕过，跑出来的 ACCEPTED 还被 champion_of / claim / promote
当成真胜利。

豁免的**唯一合法范围**是语言/层级两轴；证据与主张面一个口子都没有：

| purpose | 语言/层级门 | claim | promote/冠军 | 方向 refute | bench_std 可 claim |
|---|---|---|---|---|---|
| performance（缺省） | 正常拦 | ✅ | ✅ | ✅ | ✅ |
| ablation | 豁免 | ❌ | ❌ | ❌ | ❌ |
| calibration | 豁免 | ❌ | ❌ | ❌ | ❌ |

## 本文件锁 7 组判据

1. **白名单**：purpose 只允许 performance/normal/ablation/calibration；
   非法值在**加载期** fail-closed（SystemExit），不许静默放行。
2. **强制记录**：豁免候选必须有 `exempt_reason`（缺则加载期自动登记，
   不空着）；`counts_as_optimization` 强制 False；status 不能是 adopted。
3. **判定归一**（`append_record` 唯一写入口）：豁免记录的 ACCEPTED
   归一成 `ABLATION_ONLY`/`CALIBRATION_ONLY`，`falsified=None`。
4. **主张面硬拒**：claim_gate / cmd_claim / cmd_report / cmd_promote /
   cmd_verify(adopt) 对豁免 purpose 一律拒绝。
5. **交付面**：bench_std finalize 不把豁免记录留在可 claim 列表。
6. **next 一致**：豁免候选不得被推荐成 implement/claim/promote；
   gate 允许的 run（ab_test）仍允许（否则「遍历性」被破坏）。
7. **后门文案**：`OPS_GATE_PERF_EVIDENCE=off` 不再出现在 prompt/brief/
   错误文案里；hook 里该开关仅 pytest 生效，arm 内出现会落 WARN。
8. **提示投递**（FIX5，2026-12-06）：补登提示在读卡层**只登记不打印**
   （纯函数链零 I/O），真实 CLI 路径 flush 到 stderr；`OPS_PURPOSE_WARN=0`
   只静音输出，不影响自动登记。

属性化：purpose × decision 的笛卡尔积全部断言「无可主张出口」。
"""
import importlib.util
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
HOOKS = REPO / "Plugins" / "ops" / "hooks"

_PURPOSES = (None, "normal", "performance", "ablation", "calibration")
_EXEMPT = ("ablation", "calibration")
_DECISIONS = ("ACCEPTED", "ACCEPTED_BITEXACT", "ACCEPTED_VS_TASK_BASELINE",
              "CALIBRATION_ONLY", "REJECTED_NO_GAIN", "REJECTED_ACCURACY",
              "INCONCLUSIVE")

_MODS = {}


def _load(name, path):
    key = "_p4b_%s" % name
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    _MODS[name] = mod
    return mod


def _pp():
    return _load("purpose_policy", ENGINE / "purpose_policy.py")


def _card_mod():
    return _load("card", ENGINE / "card.py")


def _decisions():
    return _load("decisions", ENGINE / "decisions.py")


def _deliv():
    return _load("deliverable", ENGINE / "deliverable.py")


def _loop():
    key = "_p4b_loop"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, str(ENGINE / "loop.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def _nextstep():
    return _load("nextstep", ENGINE / "nextstep.py")


# ----------------------------------------------------------------------
# 夹具
# ----------------------------------------------------------------------
def make_card(tmp_path, candidates, *, variants="VARIANTS = ()\n", name="op-p4b-probe"):
    """造一张最小卡（只测 purpose 面，不需要能跑基准）。"""
    card = tmp_path / name
    card.mkdir(parents=True, exist_ok=True)
    doc = {
        "defaults": {"base": "v0", "bench_args": ["--shapes", "pub-2048"]},
        "directions": [{"id": "baseline", "status": "open", "refutes": 0}],
        "candidates": candidates,
    }
    (card / "candidates.yaml").write_text(
        yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (card / "_common.py").write_text(variants, encoding="utf-8")
    return card


def cand(purpose=None, **over):
    c = {"id": "c-probe", "variant": "v-probe", "status": "pending",
         "direction": "baseline", "level": "P2", "class": "residency",
         "action_class": "reduce-bytes"}
    if purpose is not None:
        c["purpose"] = purpose
    c.update(over)
    return c


_GOOD_CALIBER = {"what": "op_call", "alloc": "false", "state": "hot",
                 "shape": "pub-2048", "device": "gfx938"}


def good_rec(**over):
    """一条「如果没有 purpose 就会 claim PASS」的记录（判据同 test_claim_gate）。"""
    r = {"ts": "2026-12-06T00:00:00", "card": "op-p4b-probe", "tag": "v-probe",
         "candidate": "c-probe", "skv": 0, "base_ms": 0.30, "base_mad": 0.001,
         "cand_ms": 0.28, "mad": 0.001, "delta_pct": -6.7,
         "decision": "ACCEPTED_BITEXACT", "reason": "显著",
         "caliber": dict(_GOOD_CALIBER), "significant": True, "acc_ok": True,
         "evidence_kind": "vendor_library", "measure_mode": "event_isolated",
         "falsified": False}
    r.update(over)
    return r


def _annotation_doc(purpose):
    c = cand(purpose)
    return {"candidates": [c]}, c


# ======================================================================
# 1. 白名单 / 加载期 schema
# ======================================================================
@pytest.mark.parametrize("bad", ["improve", "bypass", "experiment", "normal-ish", "ablate"])
def test_invalid_purpose_fails_closed_at_load(tmp_path, bad):
    card = make_card(tmp_path, [cand(bad)])
    with pytest.raises(SystemExit) as ei:
        _card_mod().load_candidates(card)
    msg = str(ei.value)
    assert "purpose" in msg and "白名单" in msg, msg


def test_missing_purpose_is_normal(tmp_path):
    doc = _card_mod().load_candidates(make_card(tmp_path, [cand(None)]))
    c = doc["candidates"][0]
    assert _pp().purpose_of(c) == "performance"


@pytest.mark.parametrize("purpose", ["performance", "normal", "ablation", "calibration"])
def test_whitelist_values_load(tmp_path, purpose):
    doc = _card_mod().load_candidates(make_card(tmp_path, [cand(purpose)]))
    assert _pp().purpose_of(doc["candidates"][0]) in (
        "performance", "ablation", "calibration")


def test_exempt_reason_forced_and_counts_flag_normalized(tmp_path):
    card = make_card(tmp_path, [
        cand("ablation", counts_as_optimization=True),      # 卡里写错也要纠正
        cand("calibration", id="c2", variant="v2"),
    ])
    doc = _card_mod().load_candidates(card)
    ab, cal = doc["candidates"][0], doc["candidates"][1]
    for c in (ab, cal):
        assert c.get("exempt_reason"), "豁免候选必须记录 exempt_reason"
        assert c.get("counts_as_optimization") is False, \
            "豁免候选不能声称优化收益"
    assert "engine:auto" in ab["exempt_reason"]


@pytest.mark.parametrize("status", ["adopted", "accepted", "verified"])
def test_exempt_candidate_cannot_be_already_adopted(tmp_path, status):
    card = make_card(tmp_path, [cand("ablation", status=status)])
    with pytest.raises(SystemExit) as ei:
        _card_mod().load_candidates(card)
    assert "豁免" in str(ei.value)


# ======================================================================
# 1b. 补登提示的投递（P4-B/P5-B 顺序依赖修复，FIX5）
# ======================================================================
def _live_policy():
    """读卡层**实际使用**的 purpose_policy 实例。

    card.py 按路径加载 policy（模块名 `_ops_engine_purpose_policy`），与测试
    自己的 `_pp()`（`_p4b_purpose_policy`）不是同一个实例 —— 投递队列挂在
    card 那个实例上，断言必须看它，否则测的是空气。
    """
    return _card_mod()._purpose_policy()


def _warn_card(tmp_path, name):
    """一张含两个豁免候选（都没写 exempt_reason）的最小卡。"""
    return make_card(
        tmp_path,
        [cand("ablation", id="c-warn-a", variant="v-warn-a"),
         cand("calibration", id="c-warn-b", variant="v-warn-b")],
        name=name)


def test_first_load_hint_is_registered_not_printed(tmp_path, capsys):
    """首次加载**只登记、不打印**：纯函数链不许依赖「谁先读卡」。"""
    pp = _live_policy()
    pp.drain_warnings()
    card = _warn_card(tmp_path, "op-p4b-warn")
    capsys.readouterr()

    doc = _card_mod().load_candidates(card)
    out = capsys.readouterr()

    assert out.out == "" and out.err == "", (
        "读卡层第一次加载直接打印了：%r —— 纯函数链会因此依赖调用顺序" % (out.err,))
    assert doc["candidates"][0]["exempt_reason"], "自动登记照旧（提示沉默不影响判据）"
    pending = pp.pending_warnings()
    assert any("c-warn-a" in m for m in pending), pending


def test_hint_flushed_by_real_run_path_and_switch_off(tmp_path, capsys, monkeypatch):
    """真实运行路径显式 flush 才输出；`OPS_PURPOSE_WARN=0` 只静音输出。"""
    monkeypatch.delenv("OPS_PURPOSE_WARN", raising=False)
    pp = _live_policy()
    pp.drain_warnings()
    _card_mod().load_candidates(_warn_card(tmp_path, "op-p4b-flush"))
    capsys.readouterr()                     # 读卡期必须零输出

    n = _card_mod().flush_purpose_warnings()
    err = capsys.readouterr().err
    assert n >= 1 and "[purpose]" in err and "exempt_reason" in err, (n, err)
    assert pp.pending_warnings() == [], "投递后队列必须清空（不重复提示）"

    # 关闭提示：静音输出，但自动登记（判据）照旧发生 —— 不是静默跳过校验
    monkeypatch.setenv("OPS_PURPOSE_WARN", "0")
    card2 = _warn_card(tmp_path, "op-p4b-flush-off")
    doc = _card_mod().load_candidates(card2)
    capsys.readouterr()
    assert _card_mod().flush_purpose_warnings() == 0
    out = capsys.readouterr()
    assert out.out == "" and out.err == "", (out.out, out.err)
    assert all(c["exempt_reason"] for c in doc["candidates"])


def test_cli_flushes_hint_to_stderr_but_keeps_stdout_json(tmp_path, capsys, monkeypatch):
    """arm 可见性：真实 CLI 必须把提示打到 stderr，且不污染 --json 的 stdout。"""
    monkeypatch.delenv("OPS_PURPOSE_WARN", raising=False)
    pp = _live_policy()
    pp.drain_warnings()
    card = _warn_card(tmp_path, "op-p4b-cli")
    loop = _loop()
    capsys.readouterr()

    monkeypatch.setattr(sys, "argv", ["loop.py", "-C", str(card), "queue", "--json"])
    rc = loop.main()
    cap = capsys.readouterr()

    assert rc == 0, cap.err
    assert "[purpose]" in cap.err and "c-warn-a" in cap.err, cap.err
    last = cap.out.strip().splitlines()[-1]
    assert "candidates" in json.loads(last), last


# ======================================================================
# 2. 判定归一（append_record 是唯一写入口）
# ======================================================================
@pytest.mark.parametrize("purpose,decision", [
    ("ablation", "ACCEPTED_BITEXACT"),
    ("ablation", "REJECTED_NO_GAIN"),     # 消融件自身不追求更快，也不许计入证伪
    ("calibration", "ACCEPTED_BITEXACT"),
    ("calibration", "REJECTED_NO_GAIN"),
    ("performance", "ACCEPTED_BITEXACT"),
    (None, "ACCEPTED_BITEXACT"),
])
def test_annotate_record_normalizes_exempt_decisions(purpose, decision):
    doc, _ = _annotation_doc(purpose)
    rec = good_rec(decision=decision, falsified=True)
    _pp().annotate_record(rec, doc)
    exempt = purpose in _EXEMPT
    if purpose == "ablation":
        assert rec["decision"] == _pp().ABLATION_ONLY, rec
    elif purpose == "calibration" and decision.startswith("ACCEPTED"):
        assert rec["decision"] == _pp().CALIBRATION_ONLY, rec
    else:
        assert rec["decision"] == decision, rec
    if exempt:
        assert rec.get("exempt") is True
        assert rec.get("exempt_reason")
        assert rec.get("counts_as_optimization") is False
        assert rec.get("falsified") is None, "豁免记录不消耗方向证伪"
        assert not rec["decision"].startswith("ACCEPTED"), \
            "豁免记录不得出现 ACCEPTED*（冠军选择只认 is_accepted）"
    else:
        assert rec["decision"].startswith("ACCEPTED") is (decision.startswith("ACCEPTED"))


@pytest.mark.parametrize("purpose", _EXEMPT)
@pytest.mark.parametrize("decision", _DECISIONS)
def test_fuzz_exempt_decisions_never_claimable(purpose, decision):
    """属性：任意 purpose(豁免) × decision 组合都不得产 claimable/ACCEPTED。"""
    doc, _ = _annotation_doc(purpose)
    rec = good_rec(decision=decision)
    _pp().annotate_record(rec, doc)
    # 判定层：不是 ACCEPTED（冠军/atlas/晋升的共同判据）
    assert not _decisions().is_accepted(rec["decision"]), rec
    # 主张门：claim_gate 必须拒
    gates = _load("loop_gates", ENGINE / "loop_gates.py")
    ok, reasons = gates.claim_gate(rec)
    assert not ok and "purpose_exempt" in reasons, (ok, reasons)
    # 交付面：ablation 归一的判定名本身也不可 claim（calibration 走 finalize 的
    # purpose 对账，见 test_bench_std_finalize_drops_exempt）
    if purpose == "ablation":
        _ok_claim, _why_claim = _deliv().is_claimable_decision(rec["decision"])
        assert not _ok_claim, _why_claim


def test_fuzz_normal_purpose_still_claimable():
    """对照：正常候选同一记录必须 claim PASS（证明上面的拒绝是 purpose 造成的）。"""
    rec = good_rec()
    _pp().annotate_record(rec, {"candidates": [cand(None)]})
    gates = _load("loop_gates", ENGINE / "loop_gates.py")
    ok, reasons = gates.claim_gate(rec)
    assert ok, reasons


# ======================================================================
# 3. 账本落盘真的带 purpose（append_record 集成）
# ======================================================================
@pytest.mark.parametrize("purpose", ["performance", "ablation", "calibration"])
def test_ledger_record_carries_purpose(tmp_path, monkeypatch, purpose):
    monkeypatch.setenv("OPS_ARTIFACTS_LEGACY", "1")
    monkeypatch.setenv("OPS_NO_ATLAS_SYNC", "1")
    card = make_card(tmp_path, [cand(purpose)])
    loop = _loop()
    loop.append_record(card, good_rec())
    f = next((card / "runs" / "loop").glob("*.jsonl"))
    rows = [json.loads(ln) for ln in
            f.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rec = rows[-1]
    assert rec["purpose"] == _pp().purpose_of({"purpose": purpose})
    if purpose in _EXEMPT:
        assert rec.get("exempt_reason")
        assert rec.get("counts_as_optimization") is False
        assert not str(rec["decision"]).startswith("ACCEPTED")


# ======================================================================
# 4. 主张面硬拒：claim / report / promote / verify
# ======================================================================
@pytest.mark.parametrize("purpose", _EXEMPT)
def test_cmd_claim_hard_rejects_exempt(tmp_path, monkeypatch, capsys, purpose):
    monkeypatch.setenv("OPS_ARTIFACTS_LEGACY", "1")
    monkeypatch.setenv("OPS_NO_ATLAS_SYNC", "1")
    card = make_card(tmp_path, [cand(purpose)])
    loop = _loop()
    loop.append_record(card, good_rec())
    capsys.readouterr()
    rc = loop.cmd_claim(SimpleNamespace(card=card, tag="v-probe", json_out=True))
    out = capsys.readouterr().out
    assert rc == 1, out
    payload = json.loads([ln for ln in out.splitlines()
                          if ln.strip().startswith("{")][-1])
    assert payload["verdict"] == "FAIL", payload
    assert "purpose_exempt" in payload["reasons"], payload
    assert payload.get("purpose") in _EXEMPT, payload


@pytest.mark.parametrize("purpose", _EXEMPT)
def test_cmd_report_excludes_exempt(tmp_path, monkeypatch, capsys, purpose):
    monkeypatch.setenv("OPS_ARTIFACTS_LEGACY", "1")
    monkeypatch.setenv("OPS_NO_ATLAS_SYNC", "1")
    card = make_card(tmp_path, [cand(purpose)])
    loop = _loop()
    loop.append_record(card, good_rec())
    capsys.readouterr()
    rc = loop.cmd_report(SimpleNamespace(card=card, all=True, json_out=False))
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "豁免" in out or "排除" in out, out


@pytest.mark.parametrize("purpose", _EXEMPT)
def test_cmd_promote_hard_rejects_exempt(tmp_path, capsys, purpose):
    card = make_card(tmp_path, [cand(purpose)])
    loop = _loop()
    capsys.readouterr()
    rc = loop.cmd_promote(SimpleNamespace(card=card, tag="c-probe", json_out=True,
                                          dry_run=False))
    out = capsys.readouterr().out
    assert rc == 1, out
    payload = json.loads([ln for ln in out.splitlines()
                          if ln.strip().startswith("{")][-1])
    assert payload["ok"] is False and payload.get("purpose") == purpose, payload
    assert "promote" in payload["action"]


@pytest.mark.parametrize("purpose", _EXEMPT)
def test_verify_rejects_adopted_for_exempt(tmp_path, capsys, purpose):
    card = make_card(tmp_path, [cand(purpose, done_when="true")])
    loop = _loop()
    capsys.readouterr()
    rc = loop.cmd_verify(SimpleNamespace(card=card, tag="c-probe"))
    out = capsys.readouterr().out
    assert rc == 2, out
    assert "拒绝 adopted" in out and "豁免" in out, out


# ======================================================================
# 5. bench_std：豁免记录不进可 claim 列表
# ======================================================================
@pytest.mark.parametrize("purpose", _EXEMPT)
def test_bench_std_finalize_blocks_exempt_claim(tmp_path, purpose):
    """豁免记录进 bench_std 后必须被对账成「不可 claim 列表」。

    · ablation：判定已归一成 ABLATION_ONLY；calibration：判定可能是
      CALIBRATION_ONLY（历史口径的可 claim 名）—— 两者都靠 purpose 对账撤下。
    · 交付物文件**保留**（认证链要审计五元组），但 shapes 清空 + claimable=false；
      数字不在可 claim 列表里。其它非 claim 判定仍按 P1-C 改名。
    """
    deliv = _deliv()
    out = tmp_path / "results" / "bench_std.json"
    out.parent.mkdir(parents=True)
    out.write_text(json.dumps({
        "schema": 1, "caliber": {}, "code": {}, "env": {}, "window": {},
        "denominator": {},
        "shapes": [{"uuid": "pub-2048", "median_ms": 0.28}],
    }), encoding="utf-8")
    rec = good_rec()
    _pp().annotate_record(rec, {"candidates": [cand(purpose)]})
    fin = deliv.finalize_bench_std(out, [rec])
    assert fin.get("purpose_blocked") is True, fin
    assert fin["removed"] is False, fin
    assert out.is_file(), "认证链要的交付物被改名了（应保留审计文件）"
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["shapes"] == [], "豁免数字还在可 claim 列表里：%r" % doc["shapes"]
    assert doc["claimable"] is False
    det = doc.get("detail") or {}
    assert det.get("delivery_blocked_by_purpose") is True, det
    assert det.get("non_claimable"), det
    # 五元组块保留（认证链审计）
    for k in ("caliber", "code", "env", "window", "denominator"):
        assert k in doc


# ======================================================================
# 6. next：豁免候选不得被推荐成 implement/claim/promote
# ======================================================================
def _fake_plan(task_type, tag, variant):
    return {
        "card": "op-p4b-probe", "task_type": task_type,
        "action": {"implement": "implement", "claim": "claim",
                   "promote": "promote", "ab_test": "run"}.get(task_type, task_type),
        "reason": "fixture", "why": "fixture", "cmd": "run %s" % tag,
        "upstream": [], "downstream": [], "blocked_by": [],
        "detail": {"tag": tag, "variant": variant},
    }


@pytest.fixture(scope="module")
def real_card(tmp_path_factory):
    """真卡副本（moe 卡）：next 的重算路径需要一张产物齐全的卡。"""
    import shutil
    src = REPO / "Plugins" / "ops" / "skills" / "op-moe-layer-l1"
    dst = tmp_path_factory.mktemp("cards") / "op-moe-layer-l1"
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(
        "__pycache__", "*.pyc", "runs", ".artifacts"))
    # 往队列里塞一条豁免候选（变体不存在 → 普通流程会推 implement）
    doc = yaml.safe_load((dst / "candidates.yaml").read_text(encoding="utf-8"))
    doc["candidates"].append({
        "id": "zz-purpose-probe", "variant": "zz-purpose-probe-not-implemented",
        "status": "pending", "priority": 1, "level": "P2",
        "direction": "baseline", "class": "residency",
        "action_class": "reduce-bytes", "purpose": "ablation",
        "means": "P4-B 测试夹具：豁免候选项",
    })
    (dst / "candidates.yaml").write_text(
        yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return dst


@pytest.mark.parametrize("task_type", ["implement", "claim", "promote"])
def test_next_guard_replaces_exempt_recommendation(real_card, task_type):
    ns = _nextstep()
    plan = _fake_plan(task_type, "zz-purpose-probe",
                      "zz-purpose-probe-not-implemented")
    alt = ns._purpose_exempt_guard(str(real_card), plan, 3)
    assert alt is not plan, "引用豁免候选的计划没被替换：%r" % plan
    assert alt.get("detail", {}).get("purpose_guard"), alt.get("detail")
    skipped = alt["detail"]["purpose_guard"]["skipped"]
    assert skipped and skipped[0]["tag"] == "zz-purpose-probe", skipped
    # 动作面（cmd/detail.tag/detail.variant）不得再引用豁免候选；
    # why 里出现它是**故意的审计留痕**（告诉 agent 为什么跳过）。
    assert "zz-purpose-probe" not in str(alt.get("cmd") or ""), alt.get("cmd")
    det = alt.get("detail") or {}
    assert det.get("tag") != "zz-purpose-probe", det.get("tag")
    assert det.get("variant") != "zz-purpose-probe", det.get("variant")
    assert alt.get("task_type") in ("direction", "stop", "ab_test", "implement",
                                    "claim", "promote", "deliver", "sediment",
                                    "ablate", "isa", "paired", "fix", "card",
                                    "analyze"), alt.get("task_type")


def test_next_guard_keeps_ab_test_for_exempt(real_card):
    """gate 允许豁免件「跑」（ab_test），next 不该把它一起关掉 —— 两处判据一致。"""
    ns = _nextstep()
    plan = _fake_plan("ab_test", "zz-purpose-probe",
                      "zz-purpose-probe-not-implemented")
    alt = ns._purpose_exempt_guard(str(real_card), plan, 3)
    assert alt is plan


def test_next_guard_noop_without_exempt_refs(real_card):
    ns = _nextstep()
    plan = _fake_plan("implement", "impl-hip-gemm1", "impl-hip-gemm1")
    plan["cmd"] = ""
    assert ns._purpose_exempt_guard(str(real_card), plan, 3) is plan


def test_next_guard_cleared_queue_falls_back_to_direction(real_card):
    """卡里只剩豁免候选时：重算后不得再推出「实现它」（会落到 direction/stop）。"""
    ns = _nextstep()
    # 直接把计划换成「只剩豁免候选」的语义：用 guard 重算后检查不点名该候选
    plan = _fake_plan("implement", "zz-purpose-probe",
                      "zz-purpose-probe-not-implemented")
    alt = ns._purpose_exempt_guard(str(real_card), plan, 3)
    det = alt.get("detail") or {}
    assert "zz-purpose-probe" not in str(alt.get("cmd") or "")
    assert det.get("tag") != "zz-purpose-probe" and \
        det.get("variant") != "zz-purpose-probe-not-implemented", det


# ======================================================================
# 6b. 方向预算 / 层级门：豁免只放行语言/层级，不吃方向 refute
# ======================================================================
@pytest.mark.parametrize("purpose", _EXEMPT)
def test_gate_problems_exempt_for_language_and_level(tmp_path, purpose):
    """豁免 purpose 跳过语言/层级门（gate 侧），与 next 的放行保持一致。

    这两道门在 escalation.gate_problems；用「强制 HIP + 跳级」双链路的卡
    证明豁免真的生效（正常候选会被拒）。
    """
    esc = _load("escalation", ENGINE / "escalation.py")
    card = make_card(tmp_path, [
        cand(purpose, level="P3", language="triton"),
    ])
    # 造一个「已走完 P0–P2 且强制 hip」的卡：正常候选必被层门/语言门拒
    for lv in ("P0", "P1", "P2"):
        c = cand(None, id="p-%s-probe" % lv.lower(), variant="v-%s" % lv,
                 level=lv, language="triton", status="pending",
                 direction="baseline")
        c.pop("purpose", None)
        doc = yaml.safe_load((card / "candidates.yaml").read_text(encoding="utf-8"))
        doc["candidates"].append(c)
        (card / "candidates.yaml").write_text(
            yaml.safe_dump(doc, allow_unicode=True, sort_keys=False),
            encoding="utf-8")
    (card / "runs" / "loop").mkdir(parents=True)
    recs = []
    for lv in ("P0", "P1", "P2"):
        recs.append({"tag": "v-%s" % lv, "level": lv,
                     "decision": "REJECTED_NO_GAIN",
                     "measure_mode": "event_isolated", "cand_ms": 1.0,
                     "base_ms": 1.0, "skv": 0})
    (card / "runs" / "loop" / "20261206.jsonl").write_text(
        "\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    (card / "roofline.json").write_text(
        json.dumps({"bound": "mixed", "layer": "measured",
                    "achieved_tf": 1.0, "achievable_tf": 2.0}),
        encoding="utf-8")
    _orig = esc.required_language
    esc.required_language = lambda *a, **k: ("hip", "测试：强制 hip")
    try:
        # 豁免件：语言/层级门都放行
        assert esc.gate_problems(card, "c-probe") == [], \
            esc.gate_problems(card, "c-probe")
        # 对照：正常候选被语言轴拒（证明这道门确实会开火）
        normal = [p for p in esc.gate_problems(card, "p-p2-probe")
                  if "语言" in str(p)]
        assert normal, esc.gate_problems(card, "p-p2-probe")
    finally:
        esc.required_language = _orig


@pytest.mark.parametrize("purpose", _EXEMPT)
def test_direction_refuted_rejects_exempt_candidate(tmp_path, capsys, purpose):
    """豁免件不能消耗方向预算（cmd_direction_refuted 硬拒）。"""
    card = make_card(tmp_path, [cand(purpose)])
    loop = _loop()
    capsys.readouterr()
    rc = loop.cmd_direction_refuted(SimpleNamespace(
        card=card, tag="c-probe", direction=None, reason="测试",
        evidence=["证据一", "证据二"]))
    out = capsys.readouterr().out
    assert rc == 2, out
    assert "豁免" in out and "方向" in out, out
    yaml_now = yaml.safe_load((card / "candidates.yaml").read_text(encoding="utf-8"))
    # 方向计数没被吃：direction=baseline 仍是 0
    for d in yaml_now.get("directions") or []:
        if d.get("id") == "baseline":
            assert int(d.get("refutes") or 0) == 0, d


def test_bump_direction_refutes_skips_exempt_records(tmp_path):
    """账本里豁免 purpose 的 REJECTED 记录不回写方向证伪（loop_base 层）。"""
    base = _load("loop_base", ENGINE / "loop_base.py")
    card = make_card(tmp_path, [cand("ablation")])
    rec = {"tag": "v-probe", "candidate": "c-probe", "level": "P2",
           "decision": _pp().ABLATION_ONLY, "purpose": "ablation",
           "falsified": None}
    bumped = base._bump_direction_refutes(
        card, {"candidates": [cand("ablation")],
               "directions": [{"id": "baseline", "status": "open", "refutes": 0}]},
        {"c-probe": cand("ablation")}, {"v-probe": [rec]}, ["v-probe"])
    assert bumped == [], "豁免记录消耗了方向证伪：%r" % (bumped,)
    doc = yaml.safe_load((card / "candidates.yaml").read_text(encoding="utf-8"))
    for d in doc.get("directions") or []:
        if d.get("id") == "baseline":
            assert int(d.get("refutes") or 0) == 0, d


# ======================================================================
# 7. OPS_GATE_PERF_EVIDENCE=off 后门文案 / 开关
# ======================================================================
def test_off_hint_removed_from_prompts_and_errors():
    bad = "OPS_GATE_PERF_EVIDENCE=off"
    roots = [REPO / "Plugins" / "ops" / "prompts",
             REPO / "Plugins" / "ops" / "instrument" / "prompts",
             REPO / "Plugins" / "ops" / "skills"]
    hits = []
    for root in roots:
        for p in root.rglob("*"):
            if not p.is_file() or p.suffix not in (".md", ".txt", ".yaml", ".yml"):
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if bad in txt:
                hits.append(str(p.relative_to(REPO)))
    assert not hits, "prompt/brief 里仍有后门提示：%s" % hits
    pe = _load("perf_evidence", ENGINE / "perf_evidence.py")
    msg = pe.block_message("tag", "dir", [{"kind": "pmc", "why": "缺 PMC", "hint": ""}])
    assert bad not in msg, "错误文案仍在教 agent 用后门：%s" % msg
    assert "测试专用开关" in msg or "pytest" in msg


def test_off_switch_is_pytest_only_and_arm_gets_warn(tmp_path, monkeypatch):
    hook = _load("ops_gate", HOOKS / "ops_gate.py")
    assert hook._perf_evidence_off_allowed() is True, "pytest 内应保留测试开关"
    monkeypatch.setenv("OPS_GATE_PERF_EVIDENCE", "off")
    monkeypatch.setattr(hook, "_perf_evidence_off_allowed", lambda: False)
    payload = {"cwd": str(tmp_path), "tool_name": "Bash",
               "tool_input": {"command": "echo hi"}}
    ver, msg = hook._perf_evidence_gate(payload)
    assert ver == hook.ALLOW  # 不误锁普通命令
    marker = tmp_path / ".claude" / "ops_perf_evidence_warn"
    assert marker.is_file(), "arm 内使用测试开关必须记录 WARN"
    assert "OPS_GATE_PERF_EVIDENCE=off" in marker.read_text(encoding="utf-8")


def test_purpose_whitelist_single_source():
    """白名单/豁免集只能定义一次（engine/purpose_policy.py）。

    本仓最贵的一类 bug 是两份判据漂移：一份说「ablation 豁免」、另一份忘了
    更新。这里锁死「其它 engine 模块不许自己再定义白名单」。
    """
    hits = []
    for p in ENGINE.glob("*.py"):
        if p.name == "purpose_policy.py":
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for marker in ("PURPOSE_WHITELIST = (", "EXEMPT_PURPOSES = frozenset("):
            if marker in txt:
                hits.append("%s: %s" % (p.name, marker))
    assert not hits, "出现第二份 purpose 白名单（应统一走 purpose_policy）：%s" % hits
    # 唯一的白名单真源必须同时覆盖正常/豁免两类
    pp = _pp()
    assert set(pp.PURPOSE_WHITELIST) >= {"performance", "ablation", "calibration"}
    assert pp.EXEMPT_PURPOSES == frozenset({"ablation", "calibration"})
