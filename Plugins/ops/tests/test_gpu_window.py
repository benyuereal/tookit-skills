#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FIX10：GPU 争用快速拒测 + retry_hint（`engine/gpu_window.py` 的回归测试）。

## 背景（attempt-66 R4，2026-12-06）

唯一一次真实 A/B（12:30:09 `run impl-hip`）撞上自家并行 track 把 8 卡吃满，
12:30:44 才被 ab.py 前置检查判 `没有干净卡（HCU0=100%）` → `A/B 失败(rc=2)，
没有记录`。agent 拿不到 rule_id、等待命令、重试间隔，只能空转。

本文件锁 FIX10 的六条语义：

1. **阈值单源**：引擎阈值 20% 与 `engine/caliber.py::CONTENTION_PCT` 同源；
   ab 前置检查阈值 10% 与 `scripts/gpu_guard.py::MAX_UTIL` 同源（不是两套数）。
2. **被占快速拒测**：`measure()` 在 `repeat_measure` **之前**返回 2 —— 不起 bench、
   不写 runs/loop/*.jsonl、不写 bench_std；文案含 `rule_id=gpu.busy` /
   `retry_hint=` / `retry_after_s=`。
3. **安静窗口自动放行**：采样 ≤ 阈值 → 正常起 bench；上次窗口脏标记被清掉。
4. **preflight dirty 快速拒测**：上次 ab 前置检查 rc=2 且采样 >10% → 下一次即使
   HCU 落在 10%~20% 也按「会再 rc=2」拒测；采样回到 ≤10% → 自动放行。
5. **不计 refute**：快速拒测不产生记录 → `evaluate/finalize`（`_bump_direction_refutes`
   的唯一入口）根本不会被调用；`cmd_run` 的 rc=2 不写账本。
6. **agent 可见**：`next --json` / `status` 的 blocked[] 与 stage 任务卡带
   `gpu.busy` +「等 GPU 窗口」（标记驱动；没标记时输出与旧版逐字节一致 —— 见
   同目录 char 快照守卫）。

## 边界

- 不依赖 GPU / 不调 hy-smi：所有采样用显式 `samples=` 或替换 `caliber.hcu_sample`。
- 不写真实卡/.artifacts：标记都写在 `tmp_path` 卡里（paths.artifact_dir 对仓外卡
  返回卡目录）。
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
SCRIPTS = REPO / "scripts"


def _load(name, path):
    """按路径加载（与全仓测试同一写法；模块自己负责 sys.path 引导）。"""
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


GW = _load("_fix10_gpu_window", ENGINE / "gpu_window.py")
LOOP = _load("_fix10_loop", ENGINE / "loop.py")
LOOP.MEMORY_WRITE = False
RM = LOOP._MODS["run_measure"]
LV = LOOP._MODS["views"]
FIVE = ("rule_id", "threshold", "current", "how_to_satisfy", "retry_hint")


# ------------------------------------------------------------------ 夹具
class _FakeCaliber:
    """替换 engine/caliber.py 的采样器（测试里不碰 hy-smi）。"""

    CONTENTION_PCT = 20

    def __init__(self, samples):
        self._samples = list(samples)

    def hcu_sample(self, device="0"):
        if self._samples:
            return self._samples.pop(0)
        return 0

    def make_stamp(self, **kw):                       # measure 只把它塞进 ctx
        return {"caliber": {}, "code": {}, "env": {},
                "window": {"contention": "clean", "reason": "test"},
                "denominator": {}}


def _measure_ctx(tmp_path, *, skip_pf=False):
    return {
        "card": tmp_path,
        "cmd": [sys.executable, "-c", "pass"],
        "ab_json": tmp_path / "_ab.json",
        "gpu": "0",
        "env": dict(os.environ),
        "_skip_pf": bool(skip_pf),
    }


def _fake_repeat(monkeypatch, *, ret=None, fail_rc=None):
    """替换 RM.repeat_measure；返回调用记录。"""
    calls = {"n": 0, "fail_hook_rc": []}

    def _fn(cmd, ab_json, card, reps, env, fail_hook=None):
        calls["n"] += 1
        if fail_rc is not None:
            if fail_hook is not None:
                fail_hook(fail_rc)
            return None
        return ret if ret is not None else {"runs": [], "shape": {}}

    monkeypatch.setattr(RM, "repeat_measure", _fn)
    return calls


def _ledger_lines(card):
    d = Path(str(card)) / "runs" / "loop"
    if not d.is_dir():
        return []
    out = []
    for f in sorted(d.glob("*.jsonl")):
        out += [ln for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return out


# ================================================================== 1. 阈值单源
def test_thresholds_are_single_source():
    cal = _load("_fix10_caliber", ENGINE / "caliber.py")
    guard = _load("_fix10_gpu_guard", SCRIPTS / "gpu_guard.py")
    assert GW.CONTENTION_PCT == cal.CONTENTION_PCT == 20
    assert int(GW.PREFLIGHT_PCT) == int(guard.MAX_UTIL) == 10
    assert int(GW.contention_pct()) == int(cal.CONTENTION_PCT)
    assert float(GW.preflight_pct()) == float(guard.MAX_UTIL)


# ================================================================== 2. judge 判定
def test_judge_busy_when_hcu_over_threshold():
    v = GW.judge(samples=[100, 99, 100])
    assert v["busy"] is True
    assert v["rule_id"] == "gpu.busy"
    assert v["known"] is True
    assert v["max_pct"] == 100
    assert isinstance(v["retry_after_s"], int) and v["retry_after_s"] >= 0
    # agent 可执行：sleep + hy-smi 复采；不要 --force/--skip-preflight
    assert "sleep" in v["retry_hint"] and "hy-smi" in v["retry_hint"]
    assert "--force" in v["retry_hint"] and "--skip-preflight" in v["retry_hint"]
    assert v["how_to_satisfy"]
    assert "hy-smi" in v["wait_command"]


def test_judge_quiet_window_auto_allows():
    v = GW.judge(samples=[0, 2, 1])
    assert v["busy"] is False
    assert v["known"] is True
    assert v["auto_allowed"] is True
    assert v["retry_hint"] == ""


def test_judge_fail_open_when_hcu_unreadable():
    """读不到 HCU 不等于被占（无 hy-smi 的容器/测试环境不许被误拦）。"""
    v = GW.judge(samples=[None, None, None])
    assert v["busy"] is False
    assert v["known"] is False


def test_judge_threshold_boundary():
    assert GW.judge(samples=[20, 20])["busy"] is False       # 20 不超
    assert GW.judge(samples=[21])["busy"] is True            # 21 超


def test_retry_after_env_override(monkeypatch):
    monkeypatch.setenv("OPS_GPU_RETRY_AFTER_S", "7")
    v = GW.judge(samples=[90])
    assert v["retry_after_s"] == 7
    assert "sleep 7" in v["retry_hint"]


# ================================================================== 3. 窗口标记
def test_mark_roundtrip_and_expiry(tmp_path):
    rec = GW.write_mark(tmp_path, kind="engine_preflight", samples=[100, 99],
                        device="0", reason="test")
    assert rec["rule_id"] == "gpu.busy"
    got = GW.read_mark(tmp_path)
    assert got["kind"] == "engine_preflight"
    fresh, left = GW.fresh_mark(tmp_path)
    assert fresh is not None and 0 < left <= GW.DEFAULT_RETRY_AFTER_S
    # 过期标记不再生效
    GW.write_mark(tmp_path, kind="engine_preflight", samples=[100],
                  retry_after=0)
    assert GW.fresh_mark(tmp_path) == (None, None)
    assert GW.clear_mark(tmp_path) is True
    assert GW.read_mark(tmp_path) is None


def test_preflight_dirty_10_to_20_fast_rejects_then_quiet_allows(tmp_path):
    """上次 ab 前置检查 rc=2（脏窗口）→ 10%~20% 也要快速拒测；≤10% 自动放行。"""
    GW.write_mark(tmp_path, kind="ab_preflight", samples=[15, 16],
                  device="0", reason="A/B rc=2 且 HCU 超前置阈值")
    v = GW.judge(card=tmp_path, device="0", samples=[15, 16, 14])
    assert v["busy"] is True, "上次窗口脏 + 当前 HCU 15% > 前置阈值 10% 应快速拒测"
    assert int(v["threshold"]) == int(GW.preflight_pct())
    assert "前置检查" in v["reason"]
    # 安静窗口：自动放行并清标记
    v2 = GW.judge(card=tmp_path, device="0", samples=[3, 2, 4])
    assert v2["busy"] is False
    assert v2["auto_allowed"] is True
    assert v2["cleared_mark"] is True
    assert GW.read_mark(tmp_path) is None


def test_stale_mark_does_not_block(tmp_path):
    GW.write_mark(tmp_path, kind="engine_preflight", samples=[100],
                  retry_after=0)
    v = GW.judge(card=tmp_path, device="0", samples=[15, 15])
    assert v["busy"] is False, "标记过期后 15% ≤ 引擎阈值 20%，应重新尝试"


# ================================================================== 4. 五字段 / 文案
def test_blocked_entry_has_five_fields():
    v = GW.judge(samples=[100])
    e = GW.blocked_entry(v)
    assert tuple(e.keys()) == FIVE
    assert e["rule_id"] == "gpu.busy"
    assert e["retry_hint"] and e["how_to_satisfy"]
    assert "20%" in e["threshold"]


def test_print_reject_tokens(capsys):
    v = GW.judge(samples=[100, 100])
    GW.print_reject(v)
    out = capsys.readouterr().out
    for token in ("rule_id=gpu.busy", "retry_hint=", "retry_after_s=",
                  "不计方向 refute", "未启动 bench", "未写账本"):
        assert token in out, "快速拒测文案缺 %r：%s" % (token, out)


# ================================================================== 5. measure 拒测/放行
def test_measure_fast_rejects_before_bench(tmp_path, monkeypatch, capsys):
    """HCU 100% → 快速拒测：repeat_measure 一次都不调、没有记录、没有 bench_std。"""
    monkeypatch.setattr(RM, "caliber", _FakeCaliber([100, 100, 99]))
    calls = _fake_repeat(monkeypatch)
    (tmp_path / "candidates.yaml").write_text(
        "directions: []\ncandidates:\n  - id: c1\n    direction: d\n"
        "    status: pending\nrefuted: []\n", encoding="utf-8")
    before = (tmp_path / "candidates.yaml").read_text(encoding="utf-8")
    rc = RM.measure(SimpleNamespace(repeat=1), _measure_ctx(tmp_path))
    out = capsys.readouterr().out
    assert rc == 2
    assert calls["n"] == 0, "被占时不许起 bench 子进程（长测量）"
    assert "rule_id=gpu.busy" in out and "retry_after_s=" in out
    assert _ledger_lines(tmp_path) == [], "快速拒测不许写脏记录"
    assert not (tmp_path / "_ab.json").exists()
    # 不动候选/方向（不计 refute、不改候选状态）
    assert (tmp_path / "candidates.yaml").read_text(encoding="utf-8") == before
    # 写出窗口标记 → next/status/任务卡可见
    mark = GW.read_mark(tmp_path)
    assert mark is not None and mark["kind"] == "engine_preflight"


def test_measure_quiet_window_runs_bench(tmp_path, monkeypatch):
    monkeypatch.setattr(RM, "caliber", _FakeCaliber([1, 0, 2, 1, 0]))
    calls = _fake_repeat(monkeypatch)
    ctx = _measure_ctx(tmp_path)
    rc = RM.measure(SimpleNamespace(repeat=1), ctx)
    assert rc is None, "安静窗口必须放行"
    assert calls["n"] == 1
    assert ctx["ab"] == {"runs": [], "shape": {}}
    assert len(ctx["_hcu"]) == 5
    assert GW.read_mark(tmp_path) is None


def test_measure_skip_preflight_explicit_override(tmp_path, monkeypatch, capsys):
    """卡显式 --skip-preflight：保持旧语义（不快速拒测，只打 caveat）。"""
    monkeypatch.setattr(RM, "caliber", _FakeCaliber([100]))
    calls = _fake_repeat(monkeypatch)
    rc = RM.measure(SimpleNamespace(repeat=1), _measure_ctx(tmp_path, skip_pf=True))
    out = capsys.readouterr().out
    assert rc is None
    assert calls["n"] == 1
    assert "跳过快速拒测" in out


def test_measure_ab_preflight_failure_marks_window(tmp_path, monkeypatch, capsys):
    """ab rc=2 且测量前后采样超 10% → 认定窗口脏：写标记 + gpu.busy 提示，无记录。"""
    monkeypatch.setattr(RM, "caliber", _FakeCaliber([2, 2, 2, 2, 15]))
    calls = _fake_repeat(monkeypatch, fail_rc=2)
    rc = RM.measure(SimpleNamespace(repeat=1), _measure_ctx(tmp_path))
    out = capsys.readouterr().out
    assert rc == 1
    assert calls["n"] == 1
    mark = GW.read_mark(tmp_path)
    assert mark is not None and mark["kind"] == "ab_preflight"
    assert "rule_id=gpu.busy" in out and "不是窗口问题" not in out
    assert _ledger_lines(tmp_path) == []


def test_measure_ab_failure_with_clean_window_says_not_gpu(tmp_path, monkeypatch,
                                                          capsys):
    """ab rc=2 但采样干净 → 明确说不是窗口问题，且不写窗口标记（不误拦）。"""
    monkeypatch.setattr(RM, "caliber", _FakeCaliber([2, 2, 2, 2, 3]))
    _fake_repeat(monkeypatch, fail_rc=2)
    rc = RM.measure(SimpleNamespace(repeat=1), _measure_ctx(tmp_path))
    out = capsys.readouterr().out
    assert rc == 1
    assert GW.read_mark(tmp_path) is None
    assert "不是窗口" in out and "gpu.busy" in out


def test_repeat_measure_fail_hook_receives_rc(tmp_path):
    """repeat_measure 的 fail_hook 只是归因通道，不改变失败返回值。"""
    bad = tmp_path / "_bad_child.py"
    bad.write_text("import sys\nsys.exit(2)\n", encoding="utf-8")
    got = []
    ab_json = tmp_path / "_ab.json"
    out = RM.repeat_measure([sys.executable, str(bad), str(ab_json)], ab_json,
                            tmp_path, 1, dict(os.environ), fail_hook=got.append)
    assert out is None
    assert got == [2]


# ================================================================== 6. 不计 refute
def test_cmd_run_fast_reject_skips_evaluate_and_finalize(tmp_path, monkeypatch):
    """`run` 被窗口拒 → rc=2，evaluate/finalize（写记录/计 refute）根本不被调用。"""
    monkeypatch.setattr(RM, "caliber", _FakeCaliber([100]))
    _fake_repeat(monkeypatch)
    rg = LOOP._MODS["run_gates"]
    rev = LOOP._MODS["run_eval"]
    rfi = LOOP._MODS["run_final"]

    def _pre(_a, ctx):
        ctx.update({"card": _a.card, "_doc": {}})
        return None

    def _resolve(_a, ctx):
        ctx.update({"cmd": [sys.executable, "-c", "pass"],
                    "ab_json": tmp_path / "_ab.json", "gpu": "0",
                    "env": dict(os.environ), "_skip_pf": False, "d": {},
                    "vmap": {}, "tags": [], "bench": tmp_path / "bench.py",
                    "skv": [], "_v2c_run": {}})
        return None

    called = {"eval": 0, "final": 0}
    monkeypatch.setattr(rg, "precheck", _pre)
    monkeypatch.setattr(rg, "resolve_base", _resolve)
    monkeypatch.setattr(rev, "evaluate",
                        lambda _a, _c: called.__setitem__("eval", called["eval"] + 1))
    monkeypatch.setattr(rfi, "finalize",
                        lambda _a, _c: called.__setitem__("final", called["final"] + 1))
    (tmp_path / "candidates.yaml").write_text(
        "directions: []\ncandidates: []\nrefuted: []\n", encoding="utf-8")
    rc = LOOP.cmd_run(SimpleNamespace(card=tmp_path, tags=[], repeat=1))
    assert rc == 2
    assert called == {"eval": 0, "final": 0}, "快速拒测后不许进判定/记账（不计 refute）"
    assert _ledger_lines(tmp_path) == []


# ================================================================== 7. next/status/任务卡
def _plan_measure():
    return {"action": "run", "task_type": "ab_test", "reason": "跑实验",
            "cmd": "python3 -I %s run impl-a" % (ENGINE / "loop.py")}


def test_needs_measurement_classification():
    assert GW.needs_measurement(_plan_measure())
    assert GW.needs_measurement({"action": "implement"})
    assert not GW.needs_measurement({"action": "report", "cmd": "loop.py report"})
    assert not GW.needs_measurement({})


def test_plan_blockers_only_after_reject_and_only_for_measure(tmp_path):
    assert GW.plan_blockers(tmp_path, _plan_measure()) == []
    GW.write_mark(tmp_path, kind="engine_preflight", samples=[100],
                  device="0", reason="HCU 100%")
    items = GW.plan_blockers(tmp_path, _plan_measure())
    assert len(items) == 1 and items[0]["rule_id"] == "gpu.busy"
    assert "20%" in items[0]["threshold"] or "10%" in items[0]["threshold"]
    # 收尾动作不需要等 GPU 窗口 → 不加噪声
    assert GW.plan_blockers(tmp_path, {"action": "report"}) == []


def test_next_json_blocked_includes_gpu_busy(tmp_path, monkeypatch, capsys):
    GW.write_mark(tmp_path, kind="engine_preflight", samples=[100],
                  device="0", reason="HCU 100%")
    monkeypatch.setenv("OPS_V2", "off")

    class _FakeNS:
        def plan_next(self, _card):
            return dict(_plan_measure())

        def render(self, _plan):
            return "下一步：跑实验"

    monkeypatch.setattr(LV, "_nextstep", lambda: _FakeNS())
    rc = LV.cmd_next(SimpleNamespace(card=tmp_path, json_out=True))
    assert rc == 0
    doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    rids = [b["rule_id"] for b in doc.get("blocked") or []]
    assert "gpu.busy" in rids, "next --json 的 blocked[] 要提示等 GPU 窗口：%r" % rids
    assert rids[0] == "gpu.busy", "窗口阻塞要排最前（人读只显示前 4 条）：%r" % rids
    hit = [b for b in doc["blocked"] if b["rule_id"] == "gpu.busy"][0]
    assert tuple(hit.keys()) == FIVE
    assert "hy-smi" in hit["retry_hint"]


def test_status_gate_blockers_includes_gpu_busy(tmp_path, monkeypatch):
    GW.write_mark(tmp_path, kind="engine_preflight", samples=[100],
                  device="0", reason="HCU 100%")
    items = LV._gate_blockers(tmp_path, _plan_measure(), [],
                              {"candidates": []})
    rids = [i.get("rule_id") for i in items]
    assert "gpu.busy" in rids
    assert rids[0] == "gpu.busy", "窗口阻塞要排最前（status 人读只显示前 4 条）：%r" % rids


def test_stage_task_card_hints_wait_gpu(tmp_path, monkeypatch):
    SP = _load("_fix10_stage_prompt", ENGINE / "stage_prompt.py")
    # 没有窗口标记：任务卡与旧输出一致（不出现 gpu.busy 噪音）
    plain = SP.render_stage_block(tmp_path, _plan_measure(), budget_left=600)
    assert "gpu.busy" not in plain
    GW.write_mark(tmp_path, kind="engine_preflight", samples=[100],
                  device="0", reason="HCU 100%")
    card = SP.render_stage_block(tmp_path, _plan_measure(), budget_left=600)
    assert "等 GPU 窗口" in card and "gpu.busy" in card
