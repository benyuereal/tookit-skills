# -*- coding: utf-8 -*-
"""FIX11 验收：v2 prompt 段接到 `next`（非 JSON 路径）—— attempt-67 的灰度回来。

## 为什么要这一个文件（attempt-67 实测）

`OPS_V2=prompt` 确实传进了 C 臂（launch 日志 `[arm-env] ... OPS_V2=prompt`、进程
env 可见），但 W2 只把 v2 段接在 `loop_views.cmd_status`。那一轮 agent 全程
**0 次 status / 7 次 next / 3 次 run** —— v2 prompt 从未进入上下文，等于没灰度。
真臂里 `next` 才是每次动手前必读的命令，注入点必须在这里。

## 本文件锁四件事

1. **默认输出逐字节不变**：未设 `OPS_V2`（或取任意非 `prompt` 值）时，`next` 的
   非 JSON 输出必须与改动前 HEAD 冻结的 golden 一致；且默认路径**不加载**
   `stage_prompt`（不该有 import 副作用）。
2. **只有显式 `OPS_V2=prompt` 才追加**：旧输出仍是逐字节前缀，`\\n\\n` 之后追加
   以 `stage_prompt._V2_HEADER` 开头的段（与 `status` 同一个抬头、同一条渲染链），
   段 ≤ `stage_prompt._V2_MAX_LINES`（100）行。
3. **异常降级旧输出、不改 rc**：`stage_prompt` 缺失 / 渲染抛异常 / 渲染结果里没有
   v2 段 → 输出与 golden 逐字节相同，rc 仍由 `plan.action` 判定。
4. **`--json` 路径不动**：`OPS_V2=prompt` 与 `OPS_V2=off` 的 `next --json` 必须
   **逐字节相同**（JSON 契约/char 快照是另一条线；v2 段是给模型读的自然语言）。

## golden 的来源

`GOLDEN_PLAIN` 是**改动前** HEAD（d41882a）上同一个 `cmd_next` 对同一张合成卡的
输出（`<REPO>`/`<CARD>` 归一化）。本文件把 `escalation` / `opt_matrix` /
`perf_targets` / `stage_prompt` 全部替换成固定替身，避免 golden 随宿主环境的
语言档可用性、roofline 数据漂移（真实卡的可复现性由 char 快照负责）。

## REPLAY-FIX15（2026-12-06）：golden 按 FIX15 首屏重新冻结

FIX15 把 `cmd_next` 的三段明细（强制晋升 / 传统矩阵 / 性能目标 notes）**有意**
收成「一行硬约束 + 一行明细指路」（首屏 47→≤35 行，attempt-67 归因：2 次 next
占 78.8s）。这里冻结的正是**新**首屏 —— 也就是 FIX15 之后「默认输出」的契约。

本文件锁的语义没有变，变的只有 golden 文本本身：

- 「默认输出逐字节不变」= 相对 **FIX15 之后** 的 HEAD 不变（含在 `stage_prompt`
  缺失 / 渲染异常 / 非 prompt 档下都退化成同一份文本）；
- 「旧输出必须是 v2 段的逐字节前缀」= 新首屏必须是前缀（`_appended()` 仍然断言
  `out.startswith(legacy)`）；
- 「明细不许丢」= 被收掉的三段仍在 `next --json` 的
  `detail.escalation` / `route` / `perf_target` 里（`test_fix15_faststart.py`
  与 char 快照 `*__next_json.txt` 锁这条）。

重冻结方式：在同一份 stub 下跑真实 `cmd_next`，`<REPO>`/`<CARD>` 归一化后替换
`GOLDEN_PLAIN` 字面量（命令见 `updates/handoff/REPLAY-FIX15-NOTES.md`）。
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
ENGINE = OPS / "engine"


def _load(name: str, path: Path):
    """按路径加载（与全仓测试同一写法；本文件不 import engine 包）。"""
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


LV = _load("_fix11_loop_views", ENGINE / "loop.py")  # COMP-ENGINE：loop_views 已合并回 loop.py


# ---------------------------------------------------------------------------
# 合成卡 / 固定 plan / 环境替身（golden 确定性）
# ---------------------------------------------------------------------------
CARD_YAML = """\
directions:
  - id: occupancy
    statement: 驻留受限
    status: open
    refutes: 0
candidates:
  - id: c1
    direction: occupancy
    status: pending
    priority: 1
refuted: []
"""

#: `nextstep.plan_next` 的最小形态（与 loop_views 渲染层读取的字段同形）。
PLAN = {
    "action": "run",
    "task_type": "run",
    "reason": "假计划：验证 v2 接线只增不改",
    "why": "假计划：验证 v2 接线只增不改",
    "cmd": "python3 -I Plugins/ops/engine/loop.py -C <card> run impl-a",
    "upstream": ["op-card/candidates.yaml"],
    "downstream": ["op-card/runs/loop/*.jsonl"],
    "blocked_by": [],
}

RENDERED = "渲染：下一步（假）"

#: FIX15 之后的逐字节输出（路径归一化成 `<REPO>` / `<CARD>`）。
#:
#: 相对 FIX11 时代的 golden，差异**只有**明细三段被收成两行（有意变更，见模块
#: docstring「REPLAY-FIX15」节）：`escalation` 三项 + `opt_matrix` 三项 +
#: `perf_targets` notes 全部仍在 `next --json` 的 detail 里，不在这份人读首屏。
GOLDEN_PLAIN = """\
渲染：下一步（假）

硬约束  最低可做层 **P1**；要求语言 **hip**（候选需声明 `language: hip`）；技术轴 **P1**；性能目标 带宽 20.0%/70%  算力 50.0%/75%  → stub 未达标
明细    `loop.py next --json`（detail.escalation/route/perf_target）；多轮编排 `python3 -I <REPO>/scripts/advance.py --card <CARD> --max-rounds 3`
"""


class _StubNS:
    """nextstep 替身：plan 固定、人读渲染固定。"""

    def plan_next(self, _card):
        return dict(PLAN)

    def render(self, _plan):
        return RENDERED


class _StubEscalation:
    @staticmethod
    def escalation_report(_card):
        return {
            "required_level": "P1",
            "required_language": "hip",
            "route": {"level_stats": {"P0": {"attempted": 0, "total": 2,
                                             "attempts": 0, "nogain": 0}}},
            "reasons": ["stub：P0 层没跑过，先关掉这层"],
        }

    @staticmethod
    def available_languages():
        return {"triton": (True, ""), "hip": (True, "")}


class _StubOptMatrix:
    @staticmethod
    def traditional_plan(_card):
        return {
            "stage": "P1",
            "reason": "stub bound",
            "skipped": ["P2.tiling"],
            "m": 2048,
            "bw_ceiling": 0.85,
            "ceiling": False,
        }


class _StubPerfTargets:
    @staticmethod
    def evaluate(_card):
        return {"verdict": "short"}

    @staticmethod
    def headline(_ev):
        return "带宽 20.0%/70%  算力 50.0%/75%  → stub 未达标"

    @staticmethod
    def notes(_ev):
        return ["note-1", "note-2"]


_STUBS = {
    "escalation": _StubEscalation,
    "opt_matrix": _StubOptMatrix,
    "perf_targets": _StubPerfTargets,
}


@pytest.fixture()
def card(tmp_path, monkeypatch):
    """合成卡 + 默认环境（未设 OPS_V2 / 无预算 deadline）。"""
    d = tmp_path / "op-demo"
    d.mkdir()
    (d / "candidates.yaml").write_text(CARD_YAML, encoding="utf-8")
    monkeypatch.delenv("OPS_V2", raising=False)
    monkeypatch.delenv("OPBENCH_DEADLINE_TS", raising=False)
    monkeypatch.setattr(LV, "_nextstep", lambda: _StubNS())
    return d


@pytest.fixture()
def stubbed_engine(monkeypatch):
    """`LV._engine` 替身：除 `stage_prompt` 外全部换固定桩（stage_prompt 用真的）。

    这样 golden 与「宿主环境有没有 hip 库、卡的 roofline 长什么样」无关。
    """
    real = LV._engine

    def _fake(name):
        if name in _STUBS:
            return _STUBS[name]
        return real(name)

    monkeypatch.setattr(LV, "_engine", _fake)
    return _fake


def _normalize(text: str, card_dir: Path) -> str:
    return text.replace(str(REPO), "<REPO>").replace(str(card_dir), "<CARD>")


def _capture(card_dir: Path, *, json_out: bool = False, v2=None):
    """跑真实 `cmd_next` → (rc, stdout 归一化, stderr)。"""
    if v2 is None:
        os.environ.pop("OPS_V2", None)
    else:
        os.environ["OPS_V2"] = v2
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = LV.cmd_next(SimpleNamespace(card=card_dir, json_out=json_out, json=False))
    return rc, _normalize(out.getvalue(), card_dir), err.getvalue()


def _appended(out: str, legacy: str) -> str:
    """取「旧输出之后」的 v2 段（`print()` 的换行是分隔符，逐字节前缀已断言）。"""
    assert out.startswith(legacy), "调用方必须先断言旧输出是逐字节前缀"
    rest = out[len(legacy):]
    assert rest.startswith("\n"), "旧输出与 v2 段之间必须是 print() 的一行空行"
    return rest[1:]


def _v2_header() -> str:
    """`loop_views` 真正用到的那个 stage_prompt 模块里的抬头（不另写一份字面量）。"""
    sp = LV._engine("stage_prompt")
    assert sp is not None, "canonical 仓库树上 stage_prompt 必须可加载"
    return sp._V2_HEADER


# ---------------------------------------------------------------------------
# 1) 默认输出逐字节不变
# ---------------------------------------------------------------------------
def test_default_plain_output_byte_identical(card, stubbed_engine):
    rc, out, err = _capture(card)
    assert rc == 0
    assert out == GOLDEN_PLAIN, "未设 OPS_V2 时 next 输出必须与改动前逐字节一致"
    assert _v2_header() not in out
    assert "v2 prompt" not in out


@pytest.mark.parametrize("value", ["", "0", "1", "shadow", "next", "off", "promptx"])
def test_non_prompt_env_values_byte_identical(card, stubbed_engine, value):
    """`OPS_V2=shadow|next|off|<垃圾>` 都不是 W2 档 → 输出与 golden 一致。"""
    _, out, err = _capture(card, v2=value)
    assert out == GOLDEN_PLAIN, "非 prompt 取值必须与旧输出逐字节一致：%r" % (value,)
    assert _v2_header() not in out


def test_default_path_does_not_touch_stage_prompt(card, monkeypatch):
    """默认路径连 `stage_prompt` 都不该加载（惰性）：返回 None 也照常输出。"""
    real = LV._engine

    def _fake(name):
        if name == "stage_prompt":
            return None
        if name in _STUBS:
            return _STUBS[name]
        return real(name)

    monkeypatch.setattr(LV, "_engine", _fake)
    _, out, _ = _capture(card)
    assert out == GOLDEN_PLAIN, "默认路径不许因为 stage_prompt 缺失而变化"


# ---------------------------------------------------------------------------
# 2) 显式 OPS_V2=prompt 才追加（段首 = 与 status 同一个 _V2_HEADER）
# ---------------------------------------------------------------------------
def test_prompt_mode_appends_v2_segment(card, stubbed_engine):
    _, legacy, _ = _capture(card)
    _, out, err = _capture(card, v2="prompt")
    assert out.startswith(legacy), "旧输出必须仍是逐字节前缀"
    appended = _appended(out, legacy)
    lines = appended.splitlines()
    assert lines[0] == _v2_header(), "段首必须是与 status 相同的 _V2_HEADER"
    text = "\n".join(lines)
    # v2 整轮 prompt 的结构（render 的抬头 + 三段正文）
    assert "# 算子优化执行 prompt（task=" in text
    assert "## 3. 本步任务" in text
    assert "## 4. 任务卡（Blackboard × TaskSpec 自动渲染）" in text
    assert err == "" or "Loading tilelang" in err, "追加路径不许额外 print 到 stderr"


def test_prompt_segment_within_line_budget(card, stubbed_engine):
    sp = LV._engine("stage_prompt")
    _, legacy, _ = _capture(card)
    _, out, _ = _capture(card, v2="prompt")
    appended = _appended(out, legacy)
    assert len(appended.splitlines()) <= int(sp._V2_MAX_LINES) <= 100


def test_prompt_mode_keeps_rc(card, stubbed_engine):
    """rc 只由 plan.action 决定：追加 v2 段不许改 rc。"""
    monkeypatch_plan = dict(PLAN)
    try:
        for action, expected in (("run", 0), ("implement", 0),
                                 ("report", 1), ("stop", 1)):
            PLAN["action"] = action
            rc_off, _, _ = _capture(card)
            rc_on, _, _ = _capture(card, v2="prompt")
            assert rc_off == rc_on == expected, action
    finally:
        PLAN.clear()
        PLAN.update(monkeypatch_plan)


def test_prompt_segment_is_last(card, stubbed_engine):
    """段必须在输出末尾：旧内容之后**只有**这一段，后面不再有其它行。"""
    _, legacy, _ = _capture(card)
    _, out, _ = _capture(card, v2="prompt")
    appended = _appended(out, legacy)
    assert out == legacy + "\n" + appended, "v2 段之后不许再追加别的内容"
    assert appended.splitlines()[-1].strip(), "段末不许留空尾巴"


# ---------------------------------------------------------------------------
# 3) 异常降级：旧输出逐字节、不改 rc、不抛
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("exc", [FileNotFoundError("states/has_candidate.md 缺失"),
                                 RuntimeError("blackboard boom")])
def test_stage_render_exception_degrades(card, stubbed_engine, monkeypatch, exc):
    sp = LV._engine("stage_prompt")

    def _boom(*_a, **_k):
        raise exc

    monkeypatch.setattr(sp, "render_stage_block", _boom)
    rc, out, _ = _capture(card, v2="prompt")  # 不许抛
    assert out == GOLDEN_PLAIN, "v2 渲染异常必须降级为旧输出"
    assert rc == 0


def test_stage_block_without_v2_header_degrades(card, stubbed_engine, monkeypatch):
    """渲染器只返回 v1 模板块（没有 v2 段）→ 不追加任何东西。"""
    sp = LV._engine("stage_prompt")
    monkeypatch.setattr(sp, "render_stage_block",
                        lambda *_a, **_k: "<role>v1 模板块</role>")
    _, out, _ = _capture(card, v2="prompt")
    assert out == GOLDEN_PLAIN


def test_stage_prompt_module_missing_degrades(card, monkeypatch):
    """单文件裁剪部署（engine/ 下没有 stage_prompt.py）→ 旧输出。"""
    real = LV._engine

    def _fake(name):
        if name == "stage_prompt":
            return None
        if name in _STUBS:
            return _STUBS[name]
        return real(name)

    monkeypatch.setattr(LV, "_engine", _fake)
    _, out, _ = _capture(card, v2="prompt")
    assert out == GOLDEN_PLAIN


# ---------------------------------------------------------------------------
# 4) `--json` 路径不动
# ---------------------------------------------------------------------------
def test_json_path_unchanged_by_prompt_mode(card, stubbed_engine):
    """`next --json` 在 prompt 档必须与 off 档逐字节相同、仍是单行 JSON、无 v2 段。"""
    rc_off, out_off, _ = _capture(card, json_out=True, v2="off")
    rc_prompt, out_prompt, err_prompt = _capture(card, json_out=True, v2="prompt")
    assert rc_off == rc_prompt == 0
    assert out_off == out_prompt, "JSON 契约不许被 v2 prompt 段改变"
    assert _v2_header() not in out_prompt
    assert "v2 prompt" not in out_prompt
    assert len(out_prompt.splitlines()) == 1, "契约行必须仍是单行"
    assert '"v2"' not in out_prompt, "prompt 档 W1 不输出 v2 键（只告警）"
    assert "[v2]" in err_prompt or "v2" in err_prompt.lower(), "未接线的 prompt 档要可诊断"
