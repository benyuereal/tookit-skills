#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W1 验收：`next --json` 的 v2 只读影子块（v2_shadow + loop_views 接线）。

## 这个文件守什么

`docs/design/V2-WIRING-PLAN.md` W1：main 上 `pipeline.shadow` / `pipeline.compose`
已存在但运行时零消费。本轨把它们接成 `next --json` 的 `v2` 键，**旧字段一字不改**。
本文件锁六件事（全部离线，不依赖 GPU、不跑 run/真臂）：

1. **v2 块 schema**：`ok/schema/signature(11 布尔)/decision/execution/prompt/blocked/
   notes/render_ms`；三张真实卡（moe / flash-mla / silu-mul）都能离线构建
   （卡是活文档：只锁字段形状与关键 rule_id，不写死 ms/候选数）。
2. **关键 rule_id**：moe 卡的执行契约必须带
   `executor.upstream.missing.route_decision` / `executor.upstream.missing.plan`
   （来自 P5-A TaskSpec 静态 upstream，不随卡数据漂移）。
3. **纯只读**：`shadow_next` 前后卡面静态产物指纹不变；stdout 不 print。
4. **降级不抛**：pipeline 不可用 / compose 抛错 / v2 模块缺失 → `{"ok": false, ...}`，
   旧字段与 rc 都不变。
5. **开关**：`OPS_V2=off` 不输出；`shadow`（默认）/ `next` 输出；`prompt` 属 W2
   不输出并告警；非法值回退 shadow + 告警（fail-safe）。
6. **旧字段逐字节不变**：同一份 plan 分别以 off / shadow 走 `cmd_next --json`，
   去掉 `v2` 后与 off 输出**逐字节相同**；且 `v2` 只追加在末尾（append-only）。

## 边界

- 不调 `loop.py` 子进程（`next` 的 preflight 会 import 卡 `_common.py`/torch，
  且 attempt-66 占用 GPU；这里用 loop_views 真实 `cmd_next` + 假 `nextstep` 走真序列化）。
- 不 regen char 快照：`next_json` 快照的有意变化留给安静窗口统一处理
  （见 `updates/handoff/W1-NOTES.md`）。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
ENGINE = OPS / "engine"
SKILLS = OPS / "skills"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

CARDS = ("op-moe-layer-l1", "op-flash-mla", "op-silu-mul")

#: 用于接线测试的卡（构建最快；v2 块字段与 moe 同构）。
WIRE_CARD = SKILLS / "op-flash-mla"

#: 11 个状态布尔（P5-B decision.signature 的契约；W1 原样透传，不二次解释）。
SIGNATURE_KEYS = {
    "has_spec",
    "has_baseline",
    "has_roofline",
    "has_pending_candidates",
    "has_impl",
    "has_isa",
    "has_records",
    "has_verdict",
    "has_champion",
    "blocked",
    "stopped",
}

#: 只读断言用的卡面静态产物（运行态 runs/ 不算：agent/引擎每轮会写）。
STATIC_ARTIFACTS = (
    "contract.yaml",
    "shapes.yaml",
    "candidates.yaml",
    "roofline.json",
    "roofline_inputs.json",
    "knowledge/best_known.json",
    "baselines/base.json",
    "_common.py",
)

#: `next --json` 旧契约（真实 `nextstep.plan_next` 的键 + 真实取值形态）；
#: 用于验证 loop_views 只加 `v2`、不改旧序列化。
FAKE_PLAN = {
    "card": "op-flash-mla",
    "n_records": 0,
    "n_claimable": 0,
    "n_pending": 2,
    "n_proposed": 0,
    "n_refuted": 0,
    "remaining": 0.1738,
    "floor_source": "atlas",
    "action": "run",
    "task_type": "run",
    "reason": "假计划：验证 v2 接线只增不改",
    "why": "假计划：验证 v2 接线只增不改",
    "cmd": "python3 -I Plugins/ops/engine/loop.py -C <卡> run impl-a",
    "upstream": ["op-flash-mla/candidates.yaml"],
    "downstream": ["op-flash-mla/runs/loop/*.jsonl"],
    "blocked_by": [],
}


def _load_module(key: str, path: Path):
    """按路径加载模块（先挂 sys.modules 再 exec，失败清缓存 —— 与 engine/_loader 同口径）。"""
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, str(path))
    if spec is None or spec.loader is None:
        raise ImportError("无法按路径加载：%s" % path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(key, None)
        raise
    return mod


V2 = _load_module("_w1_v2_shadow_under_test", ENGINE / "v2_shadow.py")
LV = _load_module("_w1_loop_views_under_test", ENGINE / "loop_views.py")


@pytest.fixture(autouse=True)
def _clean_v2_env(monkeypatch):
    """每个用例都从「未设 OPS_V2」开始；用例自己按需 setenv。"""
    monkeypatch.delenv(V2.V2_ENV, raising=False)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_next(monkeypatch, capsys, card, plan=None, json_out=True):
    """走 loop_views 真实 `cmd_next`（替身 nextstep，真 JSON 序列化）→ (rc, stdout, stderr)。"""
    fixed = dict(FAKE_PLAN if plan is None else plan)

    class _FakeNS:
        def plan_next(self, card_dir):
            return dict(fixed)

        def render(self, plan_dict):
            return ""

    monkeypatch.setattr(LV, "_nextstep", lambda: _FakeNS())
    args = SimpleNamespace(card=Path(card), json_out=json_out, json=False)
    rc = LV.cmd_next(args)
    captured = capsys.readouterr()
    return rc, captured.out, captured.err


# ---------------------------------------------------------------------------
# 1) shadow_next：schema / 三张真实卡
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("card_name", CARDS)
def test_shadow_next_schema_on_real_cards(card_name):
    block = V2.shadow_next(SKILLS / card_name)
    assert block["ok"] is True, block
    assert block["schema"] == V2.SCHEMA

    # 11 布尔，原样透传（不二次解释）
    assert set(block["signature"]) == SIGNATURE_KEYS
    assert all(isinstance(v, bool) for v in block["signature"].values())

    # decision：task_type 非空；blocked 是 [{rule_id, how_to_satisfy, retryable}]
    decision = block["decision"]
    assert isinstance(decision["task_type"], str) and decision["task_type"]
    for row in decision["blocked"]:
        assert row["rule_id"] and isinstance(row["rule_id"], str)
        assert isinstance(row["how_to_satisfy"], str)
        assert isinstance(row["retryable"], bool)

    # execution：kind 必在 P5-E 三档；blocked 是 rule_id 字符串列表
    execution = block["execution"]
    assert execution["kind"] in ("agent", "mcp", "auto")
    assert isinstance(execution["executable"], bool)
    assert isinstance(execution["gate"], str)
    assert isinstance(execution["blocked"], list)
    assert all(isinstance(r, str) and r for r in execution["blocked"])

    # prompt：只给摘要，不嵌正文
    prompt = block["prompt"]
    assert prompt["key"] in ("stop", "blocked", "has_champion", "has_candidate",
                             "no_candidate", "unknown")
    assert prompt["available"] is True
    assert prompt["lines"] >= 1
    assert prompt["chars"] >= prompt["lines"]
    assert len(prompt["sha256"]) == 64

    # 汇总 blocked 是 rule_id 列表；render_ms 是正数
    assert isinstance(block["blocked"], list)
    assert all(isinstance(r, str) and r for r in block["blocked"])
    assert isinstance(block["render_ms"], (int, float)) and block["render_ms"] >= 0

    # JSON 往返 + 预算（W1：≤2KB，不嵌 prompt 正文）
    assert json.loads(json.dumps(block, ensure_ascii=False)) == block
    size = len(json.dumps(block, ensure_ascii=False))
    assert size <= V2.MAX_BLOCK_BYTES, "v2 块 %d B 超出 %d B 预算" % (
        size, V2.MAX_BLOCK_BYTES)


def test_shadow_next_moe_key_rule_ids():
    """关键 rule_id：执行契约必须点名缺的 upstream（P5-A TaskSpec 静态声明）。"""
    block = V2.shadow_next(SKILLS / "op-moe-layer-l1")
    assert block["decision"]["task_type"] == "implement"
    assert block["execution"]["kind"] == "agent"
    assert block["execution"]["executable"] is False
    ids = block["execution"]["blocked"]
    assert "executor.upstream.missing.route_decision" in ids
    assert "executor.upstream.missing.plan" in ids
    # 汇总 blocked 必须包含执行契约的 rule_id（decision → execution → compose 顺序）
    for rule_id in ids:
        assert rule_id in block["blocked"]


# ---------------------------------------------------------------------------
# 2) 纯只读：不写文件、不 print
# ---------------------------------------------------------------------------
def test_shadow_next_is_read_only_and_silent(capsys):
    card = SKILLS / "op-moe-layer-l1"
    files = [card / rel for rel in STATIC_ARTIFACTS if (card / rel).is_file()]
    assert files, "卡面静态产物一个都找不到：%s" % card
    before = {str(p): _sha(p) for p in files}
    block = V2.shadow_next(card)
    after = {str(p): _sha(p) for p in files}
    assert block["ok"] is True
    assert before == after, "shadow_next 改了卡面产物：%s" % (
        [k for k, v in before.items() if after.get(k) != v],)
    captured = capsys.readouterr()
    assert captured.out == "", "shadow_next 不许 print（stdout 必须为空）：%r" % (
        captured.out,)


# ---------------------------------------------------------------------------
# 3) 降级不抛（pipeline 不可用 / compose 抛错 / build 失败）
# ---------------------------------------------------------------------------
def test_build_blackboard_returns_error_dict_on_pipeline_failure(monkeypatch):
    def _boom():
        raise ImportError("pipeline 不在裁剪部署里")

    monkeypatch.setattr(V2, "_pipeline", _boom)
    out = V2.build_blackboard(SKILLS / "op-moe-layer-l1")
    assert out["ok"] is False
    assert "ImportError" in out["error"]


def test_shadow_next_returns_error_dict_on_pipeline_failure(monkeypatch, capsys):
    def _boom():
        raise RuntimeError("pipeline boom")

    monkeypatch.setattr(V2, "_pipeline", _boom)
    out = V2.shadow_next(SKILLS / "op-moe-layer-l1")
    assert out["ok"] is False
    assert "RuntimeError: pipeline boom" in out["error"]
    assert capsys.readouterr().out == ""


def test_shadow_next_returns_error_dict_on_compose_failure(monkeypatch):
    shadow_mod, _ = V2._pipeline()

    class _BoomCompose:
        @staticmethod
        def plan_next(bb):
            raise ValueError("compose boom")

    monkeypatch.setattr(V2, "_pipeline", lambda: (shadow_mod, _BoomCompose))
    out = V2.shadow_next(SKILLS / "op-moe-layer-l1")
    assert out["ok"] is False
    assert "ValueError: compose boom" in out["error"]


def test_build_blackboard_real_card_returns_valid_blackboard():
    bb = V2.build_blackboard(SKILLS / "op-moe-layer-l1")
    assert not isinstance(bb, dict)
    assert bb.validate() == []


# ---------------------------------------------------------------------------
# 4) 开关解析 / next_block 输出门
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw,expected_mode,warn_expected",
    (
        (None, "shadow", False),
        ("", "shadow", False),
        ("shadow", "shadow", False),
        ("next", "next", False),
        ("off", "off", False),
        ("OFF", "off", False),
        ("prompt", "prompt", True),
        ("bogus", "shadow", True),
    ),
)
def test_mode_helpers(monkeypatch, raw, expected_mode, warn_expected):
    if raw is None:
        monkeypatch.delenv(V2.V2_ENV, raising=False)
    else:
        monkeypatch.setenv(V2.V2_ENV, raw)
    assert V2.mode_name() == expected_mode
    warning = V2.mode_warning()
    assert bool(warning) == warn_expected
    if warn_expected:
        assert warning.startswith("[v2]")


def test_next_block_off_never_builds(monkeypatch):
    monkeypatch.setenv(V2.V2_ENV, "off")

    def _must_not_run(card):  # pragma: no cover - 被调用即失败
        pytest.fail("OPS_V2=off 仍构建了 Blackboard")

    monkeypatch.setattr(V2, "shadow_next", _must_not_run)
    assert V2.next_block(SKILLS / "op-moe-layer-l1") == (None, "")


@pytest.mark.parametrize("mode", ("shadow", "next"))
def test_next_block_emits_with_mode(monkeypatch, mode):
    monkeypatch.setenv(V2.V2_ENV, mode)
    monkeypatch.setattr(V2, "shadow_next", lambda card: {"ok": True, "blocked": []})
    block, warning = V2.next_block("随便一张卡")
    assert warning == ""
    assert block["ok"] is True
    assert block["mode"] == mode


def test_next_block_invalid_falls_back_shadow_with_warning(monkeypatch):
    monkeypatch.setenv(V2.V2_ENV, "bogus")
    monkeypatch.setattr(V2, "shadow_next", lambda card: {"ok": True})
    block, warning = V2.next_block("卡")
    assert "invalid OPS_V2" in warning
    assert block["mode"] == "shadow"


def test_next_block_prompt_not_emitted_in_w1(monkeypatch):
    """prompt 属 W2：W1 不输出 v2 块（避免提前改 prompt 路径），但要可诊断。"""
    monkeypatch.setenv(V2.V2_ENV, "prompt")
    monkeypatch.setattr(
        V2, "shadow_next", lambda card: pytest.fail("prompt 档 W1 不该构建 Blackboard"))
    block, warning = V2.next_block("卡")
    assert block is None
    assert warning and "W2" in warning


# ---------------------------------------------------------------------------
# 5) loop_views 接线：旧字段逐字节不变 + 降级不改 rc
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ("shadow", "next"))
def test_next_json_append_only_and_old_fields_byte_identical(monkeypatch, capsys, mode):
    monkeypatch.setenv(V2.V2_ENV, "off")
    rc_off, out_off, err_off = _run_next(monkeypatch, capsys, WIRE_CARD)
    assert rc_off == 0
    assert err_off == ""
    off_plan = json.loads(out_off)
    assert "v2" not in off_plan

    monkeypatch.setenv(V2.V2_ENV, mode)
    rc_on, out_on, _ = _run_next(monkeypatch, capsys, WIRE_CARD)
    assert rc_on == rc_off == 0
    on_plan = json.loads(out_on)
    v2 = on_plan.pop("v2")
    assert v2["ok"] is True
    assert v2["mode"] == mode
    assert v2["schema"] == V2.SCHEMA
    # 除 v2 外逐字节相同（同一序列化器、同 key 顺序）
    assert json.dumps(on_plan, ensure_ascii=False) == out_off.strip()
    # v2 只追加在末尾：旧键序 + v2 重建 == 原输出
    assert out_on.strip() == json.dumps({**on_plan, "v2": v2}, ensure_ascii=False)


def test_next_json_off_has_no_v2_and_no_stderr_noise(monkeypatch, capsys):
    monkeypatch.setenv(V2.V2_ENV, "off")
    rc, out, err = _run_next(monkeypatch, capsys, WIRE_CARD)
    assert rc == 0
    assert err == ""
    assert "v2" not in json.loads(out)


def test_next_json_v2_module_missing_degrades_silently(monkeypatch, capsys):
    real_sibling = LV._sibling

    def _no_v2(name):
        if name == "v2_shadow":
            return None
        return real_sibling(name)

    monkeypatch.setattr(LV, "_sibling", _no_v2)
    rc, out, err = _run_next(monkeypatch, capsys, WIRE_CARD)
    assert rc == 0
    assert err == ""
    assert "v2" not in json.loads(out)


def test_next_json_v2_exception_degrades_and_keeps_rc(monkeypatch, capsys):
    real_sibling = LV._sibling

    def _boom(name):
        if name == "v2_shadow":
            raise RuntimeError("boom-v2")
        return real_sibling(name)

    monkeypatch.setattr(LV, "_sibling", _boom)
    monkeypatch.setenv(V2.V2_ENV, "off")
    rc_off, out_off, _ = _run_next(monkeypatch, capsys, WIRE_CARD)
    monkeypatch.delenv(V2.V2_ENV, raising=False)
    rc_err, out_err, err_err = _run_next(monkeypatch, capsys, WIRE_CARD)
    assert rc_err == rc_off == 0
    assert err_err == ""  # 异常降级本身不告警（告警只给非法开关值）
    err_plan = json.loads(out_err)
    assert err_plan["v2"]["ok"] is False
    assert "boom-v2" in err_plan["v2"]["error"]
    # 旧字段仍逐字节不变
    err_plan.pop("v2")
    assert json.dumps(err_plan, ensure_ascii=False) == out_off.strip()


@pytest.mark.parametrize("action,expected_rc", (("run", 0), ("fix", 1)))
def test_v2_failure_does_not_change_rc(monkeypatch, capsys, action, expected_rc):
    real_sibling = LV._sibling
    plan = dict(FAKE_PLAN, action=action)

    def _boom(name):
        if name == "v2_shadow":
            raise RuntimeError("boom-v2")
        return real_sibling(name)

    monkeypatch.setenv(V2.V2_ENV, "off")
    rc_off, _, _ = _run_next(monkeypatch, capsys, WIRE_CARD, plan=plan)
    assert rc_off == expected_rc
    monkeypatch.setattr(LV, "_sibling", _boom)
    monkeypatch.delenv(V2.V2_ENV, raising=False)
    rc_err, out_err, _ = _run_next(monkeypatch, capsys, WIRE_CARD, plan=plan)
    assert rc_err == expected_rc
    assert json.loads(out_err)["v2"]["ok"] is False


def test_next_json_invalid_env_warns_on_stderr(monkeypatch, capsys):
    monkeypatch.setenv(V2.V2_ENV, "bogus")
    rc, out, err = _run_next(monkeypatch, capsys, WIRE_CARD)
    assert rc == 0
    assert "invalid OPS_V2" in err
    v2 = json.loads(out)["v2"]
    assert v2["mode"] == "shadow"
