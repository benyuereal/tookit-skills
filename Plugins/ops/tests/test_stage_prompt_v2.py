# -*- coding: utf-8 -*-
"""W2 验收：``stage_prompt`` 的 v2 附加段（灰度开关 ``OPS_V2=prompt``）。

## 守什么（task-100）

1. **默认输出逐字节不变**：未设 ``OPS_V2``（或取任意非 ``prompt`` 值）时，
   ``render_stage_block`` 的返回必须与 v1 冻结 golden 一致；且默认路径**不许碰
   v2 栈**（``pipeline.shadow.build_blackboard`` / ``pipeline.compose.plan_next``
   被换成一调用就炸时仍然正常返回），不 print。
2. **显式开启才追加**：``OPS_V2=prompt`` 时旧模板仍在前缀（逐字节），
   ``\\n\\n`` 之后追加 ``render_prompt`` 的整轮 prompt（≤100 行），且追加内容
   含 instrument / 任务卡（上游行 / 工具 / 命令 / gate）；真 blocked 时还须点名
   上游缺口与统一 rule_id（FIX4：``upstream.<谓词>``，旧
   ``executor.upstream.missing.<kind>`` 双轨命名不得回流）。
3. **异常降级**：v2 栈抛 ``FileNotFoundError`` / 任意异常 → 输出与旧输出
   逐字节相同，不抛、不 print（不改 rc —— 本函数只返回 str，没有任何 rc 出口）。
4. **长度上限**：伪渲染器返回超长 prompt → 附加段被裁到 ≤``MAX_PROMPT_LINES``
   （100）行，旧模板前缀不受影响。

golden 来源：改动前的 v1 ``render_stage_block`` 对同一合成卡的输出（路径归一化
为 ``<CARD>``），见 ``GOLDEN_V1``。改模板/字段就应当红 —— 这是「逐字节不变」的
锁；确属有意变更时重生成 golden 并在 commit message 写清原因。
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
ENGINE = OPS / "engine"
SKILLS = OPS / "skills"
FIXTURES = OPS / "tests" / "fixtures" / "live_cards"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from pipeline import blackboard as BB  # noqa: E402
from pipeline import compose as CP  # noqa: E402
from pipeline import render as R  # noqa: E402
from pipeline import shadow  # noqa: E402


def _frozen_moe_blackboard():
    """FIX4 冻结 clean 夹具的 Blackboard（不读工作树卡目录）。

    卡是活文档：工作树里 ``runs/`` 会让 shadow 派生 IMPL_CODE/RECEIPTS ⇒ 路由
    从 implement 漂到 deliver/sediment；W2 只锁「真 blocked 时怎么渲染」，
    输入用 FIX4 对账夹具（``fixtures/live_cards/clean__op-moe-layer-l1.json``）。
    """
    raw = json.loads(
        (FIXTURES / "clean__op-moe-layer-l1.json").read_text(encoding="utf-8")
    )
    bb = BB.Blackboard.from_dict(raw["blackboard"])
    assert bb.validate() == [], bb.validate()
    return bb


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


SP = _load("_w2_stage_prompt", ENGINE / "stage_prompt.py")

# ---------------------------------------------------------------------------
# 合成卡 fixture（确定性：无 runs/、无 roofline.json、无 knowledge）
# ---------------------------------------------------------------------------
CANDIDATES = """# demo card
bottleneck:
  bound: memory
  limiter: HBM
  derive_evidence: "roofline: 读 4 MB / 1730 GB/s"
candidates:
  - id: impl-a
    status: todo
    direction: vectorize
  - id: impl-b
    status: refuted
    direction: swap-library
dead_ends:
  - id: dense-8x
    why: 51.5GF @232TF = 0.216ms > 0.182ms
"""

SHAPES = """pub-2048:
  M: 2048
  N: 1024
pub-4096:
  M: 4096
  N: 1024
"""

#: ``nextstep.plan_next`` 的最小形态（与 loop_views 传给 render_stage_block 的同形）。
PLAN = {
    "action": "implement",
    "task_type": "implement",
    "reason": "候选 impl-a 已实现，等待实测",
    "cmd": "python3 -I Plugins/ops/engine/loop.py run impl-a --card <card>",
    "n_pending": 2,
    "n_refuted": 1,
    "blocked_by": [],
    "detail": {"tag": "impl-a", "champion_ms": 0.1824, "shape": "pub-2048"},
}

#: 改动前 v1 实现的逐字节输出（26 行；路径归一化成 ``<CARD>``）。
GOLDEN_V1 = "\n".join([
    "<role>",
    "算子优化执行者。任务 op-demo｜卡 <CARD>",
    "当前阶段：has_candidate —— 有候选可跑，先看清时间花在哪，再决定改哪里",
    "</role>",
    "",
    "<rules>",
    "1. 产数只用引擎口径：PMC 计数器 / rocprofv2 trace / loop.py run。"
    "用 Bash+python 自写 probe 产出的数不可 claim。",
    "2. 调过分析类工具，就必须把它的关键数字（kernel 名 + 耗时/占比）写进 report 的"
    "「## 依据（工具输出）」段。不引用等于没调。",
    "3. 命令逐字抄 `status` 给的，不要自己拼路径、不要改参数名。",
    "4. **禁止用 `purpose` 绕门**：purpose 不是门禁开关：`performance`（缺省）才参与 "
    "claim/promote/冠军；`ablation`/`calibration` 只豁免语言/层级门，记录会带 "
    "purpose+exempt_reason 落账，**不参与 claim/promote/冠军/交付**，"
    "claim/promote/report 会对它硬拒。想主张收益就把它登记成 purpose: performance 的候选。",
    "</rules>",
    "",
    "<context>",
    "候选：待做 2 / 已判死 1",
    "已知最好：impl-a 0.1824 ms（pub-2048 档）｜ gap — ｜ 可及率 —",
    "瓶颈：memory（limiter=—）（判据 roofline: 读 4 MB / 1730 GB/s）",
    "死路（已封，别再试）：dense-8x",
    "预算剩 —s ｜ 账本 — 条",
    "</context>",
    "",
    "<next>",
    "工具：—   参数：{}",
    "命令：python3 -I Plugins/ops/engine/loop.py run impl-a --card <card>",
    "做完判据：见 status 的「下一步」",
    "注：先调工具拿时间分布，再按分布挑候选；不许跳过工具直接 run。",
    "</next>",
])


def _make_card(tmp_path: Path) -> Path:
    card = tmp_path / "op-demo"
    card.mkdir()
    (card / "candidates.yaml").write_text(CANDIDATES, encoding="utf-8")
    (card / "shapes.yaml").write_text(SHAPES, encoding="utf-8")
    return card


def _legacy(card: Path, plan=None) -> str:
    """不经环境开关的旧输出（用于「前缀逐字节相等」对照）。"""
    return SP.render_stage_block(card, dict(plan if plan is not None else PLAN))


def _appended(out: str, legacy: str) -> str:
    assert out.startswith(legacy + "\n\n"), "旧模板必须仍是逐字节前缀"
    return out[len(legacy) + 2:]


# ---------------------------------------------------------------------------
# 1) 默认输出逐字节不变
# ---------------------------------------------------------------------------
def test_default_output_byte_identical(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPS_V2", raising=False)
    card = _make_card(tmp_path)
    out = SP.render_stage_block(card, dict(PLAN))
    assert out.replace(str(card), "<CARD>") == GOLDEN_V1
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == "", "默认路径不许 print"


def test_default_does_not_touch_v2_stack(tmp_path, monkeypatch, capsys):
    """默认路径连 v2 栈都不该进（惰性 import）：换成一调用就炸也必须正常返回。"""
    monkeypatch.delenv("OPS_V2", raising=False)
    card = _make_card(tmp_path)

    def _boom(*args, **kwargs):  # pragma: no cover - 被调用即是 bug
        raise AssertionError("默认路径不该调用 v2 栈")

    monkeypatch.setattr(shadow, "build_blackboard", _boom)
    monkeypatch.setattr(CP, "plan_next", _boom)
    out = SP.render_stage_block(card, dict(PLAN))
    assert out.replace(str(card), "<CARD>") == GOLDEN_V1
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


@pytest.mark.parametrize("value", ["", "0", "1", "shadow", "next", "off", "promptx"])
def test_non_prompt_env_values_do_not_append(tmp_path, monkeypatch, value):
    card = _make_card(tmp_path)
    monkeypatch.setenv("OPS_V2", value)
    out = SP.render_stage_block(card, dict(PLAN))
    assert out == _legacy(card), "非 prompt 取值必须与旧输出逐字节一致"
    assert SP._V2_HEADER not in out


# ---------------------------------------------------------------------------
# 2) 显式 OPS_V2=prompt 才追加（且内容含 instrument/上游缺口/工具/命令/gate）
# ---------------------------------------------------------------------------
def test_prompt_mode_appends_v2_segment(tmp_path, monkeypatch, capsys):
    card = _make_card(tmp_path)
    legacy = _legacy(card)
    monkeypatch.setenv("OPS_V2", "prompt")
    out = SP.render_stage_block(card, dict(PLAN))
    appended = _appended(out, legacy)
    lines = appended.splitlines()
    assert lines[0] == SP._V2_HEADER
    text = "\n".join(lines)
    # v2 整轮 prompt：抬头 + instrument（## 3）+ 自动任务卡（## 4）
    assert "# 算子优化执行 prompt（task=" in text
    assert "## 3. 本步任务" in text
    assert "## 4. 任务卡（Blackboard × TaskSpec 自动渲染）" in text
    # instrument 正文（objective/steps/acceptance/output_contract 至少出现）
    assert "objective：" in text
    # FIX4：任务卡上游行由 render 统一渲染（有候选时 render 出「上游：spec ✅」；
    # 缺口 rule_id 只在真 blocked 时出现，见 test_prompt_mode_blocked_upstream_shows_rule_id）
    assert "上游：" in text
    # 工具 / gate / 命令
    assert "工具（required）：" in text
    assert "gate：" in text
    assert "命令：" in text
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == "", "追加路径也不许 print"


def test_prompt_mode_blocked_upstream_shows_rule_id(tmp_path, monkeypatch, capsys):
    """真 blocked 时任务卡必须点名上游缺口与统一 rule_id（FIX4 P0-1）。

    W2 分支（56c18bd，base ``5190cf6``）验收时，upstream 缺口来自 executor 按
    「SPEC evidence 存在性」单独校验（R1 P1-9：与 decision 双轨），rule_id 是
    ``executor.upstream.missing.<kind>``；FIX4 后 SPEC 属 external（放行），
    缺口判据与 rule_id 统一成 ``upstream.<谓词>``。合成卡默认态（有 todo 候选、
    缺 roofline）路由 analyze 且无缺口，故这里注入 FIX4 冻结夹具的 blocked 变体
    （去待做候选 + 补一条账本记录 ⇒ 路由回 implement 且 upstream 缺口成立）。
    """
    card = _make_card(tmp_path)
    legacy = _legacy(card)
    frozen_bb = _frozen_moe_blackboard()
    blocked_bb = dataclasses.replace(
        frozen_bb,
        candidates=[
            dataclasses.replace(candidate, status="refuted")
            for candidate in frozen_bb.candidates
        ],
        # 有账本记录（但无实现）→ 路由仍是 implement（否则会退到 direction）
        ledger=dataclasses.replace(frozen_bb.ledger, total=1, other=1),
        history=[],
    )
    assert blocked_bb.validate() == []
    monkeypatch.setattr(
        shadow, "build_blackboard", lambda card_path, **kwargs: blocked_bb)
    monkeypatch.setenv("OPS_V2", "prompt")
    out = SP.render_stage_block(card, dict(PLAN))
    appended = _appended(out, legacy)
    text = "\n".join(appended.splitlines())
    # 上游缺口 + 统一 rule_id（FIX4 后不再有 executor.upstream.missing.*）
    assert "上游：" in text
    assert "rule_id=upstream.has_pending_candidates" in text
    assert "executor.upstream.missing." not in text
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == "", "追加路径也不许 print"


def test_prompt_mode_segment_within_line_budget(tmp_path, monkeypatch):
    card = _make_card(tmp_path)
    legacy = _legacy(card)
    monkeypatch.setenv("OPS_V2", "prompt")
    out = SP.render_stage_block(card, dict(PLAN))
    appended = _appended(out, legacy)
    assert len(appended.splitlines()) <= SP._V2_MAX_LINES <= 100


def test_v2_line_budget_same_source():
    """上限同源：stage_prompt 的附加段预算 ≤ render/compose 的整轮 prompt 预算。"""
    assert SP._V2_MAX_LINES <= R.MAX_PROMPT_LINES
    assert CP.MAX_PROMPT_LINES == R.MAX_PROMPT_LINES


# ---------------------------------------------------------------------------
# 3) 异常 / 缺文件 → 降级为旧输出（不抛、不 print）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("exc", [FileNotFoundError("prompt 文件缺失：states/x.md"),
                                 RuntimeError("blackboard boom")])
def test_exception_degrades_to_legacy(tmp_path, monkeypatch, capsys, exc):
    card = _make_card(tmp_path)
    legacy = _legacy(card)

    def _boom(*args, **kwargs):
        raise exc

    monkeypatch.setattr(shadow, "build_blackboard", _boom)
    monkeypatch.setenv("OPS_V2", "prompt")
    out = SP.render_stage_block(card, dict(PLAN))  # 不许抛
    assert out == legacy
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_render_prompt_missing_file_degrades(tmp_path, monkeypatch, capsys):
    """真实的「缺 prompt 文件」链路：render.render_prompt 抛 FileNotFoundError。"""
    card = _make_card(tmp_path)
    legacy = _legacy(card)

    def _missing(*args, **kwargs):
        raise FileNotFoundError("prompt 文件缺失：global.md")

    monkeypatch.setattr(R, "render_prompt", _missing)
    monkeypatch.setenv("OPS_V2", "prompt")
    out = SP.render_stage_block(card, dict(PLAN))
    assert out == legacy
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_empty_prompt_degrades(tmp_path, monkeypatch):
    card = _make_card(tmp_path)
    legacy = _legacy(card)
    monkeypatch.setattr(CP, "plan_next", lambda bb: type("R", (), {"prompt": ""})())
    monkeypatch.setenv("OPS_V2", "prompt")
    assert SP.render_stage_block(card, dict(PLAN)) == legacy


# ---------------------------------------------------------------------------
# 4) 长度上限：超长 v2 段被裁到 ≤100 行，旧模板前缀不动
# ---------------------------------------------------------------------------
def test_overlong_v2_segment_is_trimmed(tmp_path, monkeypatch):
    card = _make_card(tmp_path)
    legacy = _legacy(card)
    long_prompt = "\n".join("L%03d" % i for i in range(500))

    class _Fake:
        prompt = long_prompt

    monkeypatch.setattr(CP, "plan_next", lambda bb: _Fake())
    monkeypatch.setenv("OPS_V2", "prompt")
    out = SP.render_stage_block(card, dict(PLAN))
    appended = _appended(out, legacy)
    lines = appended.splitlines()
    assert len(lines) == SP._V2_MAX_LINES
    assert lines[0] == SP._V2_HEADER
    assert "已截断" in lines[-1]
    assert lines[1] == "L000"
