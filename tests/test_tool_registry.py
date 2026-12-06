# -*- coding: utf-8 -*-
"""ToolRegistry 单一来源 · **5 个消费点一致性**（2026-12-06 P0-B）。

设计依据：`docs/design/2026-12-06-pipeline-blackboard-design.md` §7
（"ToolRegistry（单一来源，20 工具归一）"）。

## 守什么

2026-12-06 盘点时同一批工具存在三套互不一致的清单（17 / 20 / 6 类 task）。
本文件把「五处一致」变成可执行断言 —— 以后**只改 `tools/registry.py`**，
任何一处消费点漂了都会红：

| # | 消费点 | 断言 |
|---|---|---|
| 1 | `scripts/mcp_toolbox_server.py` 的 MCP 注册 | `@_tool()` 的 20 个名字 == `registry.mcp_names()` |
| 2 | `loop.py toolbox` 列表（`engine/toolbox.py`） | `toolbox.TOOLS` 的 20 个 id == `registry.ids()`；stage 顺序同源；`--show` 20 条 rc=0 |
| 3 | `nextstep._TOOLS_OF_TASK`（按 stage 渲染） | 历史 7 类提示保留；stage 别名 analyze/profile/route/implement/verify/sediment 可查 |
| 4 | `brief` 的工具读数行 | 读数→工具映射来自 `registry.brief_readings()`，工具 id 全部存在 |
| 5 | gate 需要的 artifact 集合 | `registry.gate_artifacts()['perf_evidence']` == 门实际要求的 pmc/isa/trace |

## 归并规则（设计 §7.1）

- `measure_mode_help` / `ablate_help` 并入 `measure_mode` / `ablate`（`--show` 渲染 help）；
- `explore_surfaces` 并入 `explore`（surfaces 是子命令）；
- `toolbox_list` / `engine_status` 归 meta，不参与 stage 强制。
- 旧 MCP 名保留为**兼容 alias**（harness 侧 CLAUDE.md 写死了旧名，改名会静默
  打断在跑的臂）；canonical id 才是 toolbox/提示里的 id。
"""
from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CARD = REPO / "Plugins" / "ops" / "skills" / "op-moe-layer-l1"
LOOP = REPO / "Plugins" / "ops" / "engine" / "loop.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


REG = _load("_t_tool_registry", REPO / "Plugins/ops/tools/registry.py")
TB = _load("_t_toolbox", REPO / "Plugins/ops/engine/toolbox.py")
NS = _load("_t_nextstep", REPO / "Plugins/ops/engine/nextstep.py")
BRIEF = _load("_t_brief", REPO / "scripts/brief.py")
EV = _load("_t_perf_evidence", REPO / "Plugins/ops/engine/perf_evidence.py")


# ── 0. registry 本体 ─────────────────────────────────────────────
def test_registry_has_20_valid_specs():
    assert len(REG.SPECS) == 20, "ToolSpec 必须 20 条，当前 %d" % len(REG.SPECS)
    assert REG.validate() is True
    # 设计 §7.1 的 8 个字段全部非空（owner_gate 允许空串 = 无门消费）
    for s in REG.SPECS:
        assert s.id and isinstance(s.id, str)
        assert s.collects in REG.ARTIFACT_KINDS
        assert s.freshness in REG.FRESHNESS
        assert s.cost in REG.COSTS
        assert s.prompt
        assert isinstance(s.owner_gate, str)
        if s.stages:
            assert set(s.stages) <= set(REG.STAGES), (s.id, s.stages)
        if s.mcp_name:
            assert s.mcp_name or s.mcp_aliases, s.id


def test_merge_rules_effective():
    """归并规则：help / surfaces 不再是独立 id；meta 不参与 stage 强制。"""
    ids = set(REG.ids())
    for legacy in ("measure_mode_help", "ablate_help", "explore_surfaces"):
        assert legacy not in ids, "%s 又成了独立 id（归并失效）" % legacy
        spec = REG.by_mcp_name(legacy)
        assert spec is not None, "兼容 MCP 名丢了：%s" % legacy
    assert REG.by_mcp_name("measure_mode_help").id == "measure_mode"
    assert REG.by_mcp_name("ablate_help").id == "ablate"
    assert REG.by_mcp_name("explore_surfaces").id == "explore"
    # explore 的 surfaces 子命令仍是 explore 的说明（不是另一条 id）
    assert "surfaces" in REG.by_id("explore").prompt
    # meta：不参与任何 toolbox stage / 不参与提示
    assert set(REG.meta_ids()) == {"toolbox_list", "engine_status"}
    for mid in REG.meta_ids():
        assert REG.by_id(mid).stages == ()
        assert all(mid not in v for v in REG.TOOLBOX_STAGE_ORDER.values())
        assert all(mid not in [t for t, _ in (REG.task_tools(tt) or ())]
                   for tt in REG.TASK_STAGE)


# ── 1. 消费点：MCP 注册 ──────────────────────────────────────────
def _server_registered_names():
    src = (REPO / "scripts/mcp_toolbox_server.py").read_text(
        encoding="utf-8", errors="replace")
    return re.findall(r"@_tool\(\)\s*\n\s*def\s+([A-Za-z_][A-Za-z0-9_]*)", src)


def test_mcp_registration_generated_from_registry():
    srv = _server_registered_names()
    assert len(srv) == 20, "MCP 注册数应保持 20（当前 %d）：%s" % (len(srv), srv)
    assert len(set(srv)) == 20, "MCP 注册名有重复：%s" % srv
    assert set(srv) == set(REG.mcp_names()), (
        "MCP 注册与 registry 不一致：只在服务端 %s / 只在 registry %s"
        % (sorted(set(srv) - set(REG.mcp_names())),
           sorted(set(REG.mcp_names()) - set(srv))))
    # 每个注册名都能回指一条 ToolSpec（含兼容 alias）
    for name in srv:
        assert REG.by_mcp_name(name) is not None, name
    src = (REPO / "scripts/mcp_toolbox_server.py").read_text(encoding="utf-8")
    assert "_assert_registry_consistent()" in src, "服务端缺注册一致性断言（fail-closed）"


# ── 2. 消费点：toolbox 列表 ──────────────────────────────────────
def test_toolbox_list_generated_from_registry():
    ids = [t["id"] for t in TB.TOOLS]
    assert ids == list(REG.ids()), (
        "toolbox.TOOLS 与 registry.ids() 不一致（顺序也要同源）：\n  toolbox=%s\n  registry=%s"
        % (ids, list(REG.ids())))
    for stage in REG.TOOLBOX_STAGES:
        assert list(TB.STAGE_ORDER[stage]) == list(REG.toolbox_stage_ids(stage)), stage
    # 每条工具的三类归属（仓库脚本 / meta / 卡内脚本）都合法
    assert TB.check() is True
    # 生成后不允许再有手写清单的痕迹：TOOLS 必须来自 registry
    src = (REPO / "Plugins/ops/engine/toolbox.py").read_text(encoding="utf-8")
    assert "_REG.toolbox_tools()" in src, "toolbox.TOOLS 不是从 registry 生成的"


@pytest.mark.parametrize("tool_id", list(REG.ids()))
def test_toolbox_show_rc0_for_all_20(tool_id):
    """`loop.py toolbox --show <id>` 对 20 条都能跑（rc=0）——MCP 工具的真入口。"""
    r = subprocess.run(
        [sys.executable, "-I", str(LOOP), "-C", str(CARD),
         "toolbox", "--show", tool_id],
        cwd=str(CARD), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, (
        "toolbox --show %s rc=%d\nstdout:\n%s\nstderr:\n%s"
        % (tool_id, r.returncode, (r.stdout or "")[:800], (r.stderr or "")[:800]))
    assert tool_id in r.stdout, "输出里没有工具 id：%s" % tool_id


def test_toolbox_show_unknown_id_still_fails():
    """反证：拼错的 id 仍然 rc=2（不许为了「20 条都 rc=0」把错误吞掉）。"""
    r = subprocess.run(
        [sys.executable, "-I", str(LOOP), "-C", str(CARD),
         "toolbox", "--show", "not_a_tool_xyz"],
        cwd=str(CARD), capture_output=True, text=True, timeout=120)
    assert r.returncode == 2, (r.returncode, (r.stdout or "")[:400])


# ── 3. 消费点：nextstep 提示（按 stage） ─────────────────────────
@pytest.mark.parametrize("alias", ["analyze", "profile", "route", "implement",
                                   "verify", "sediment"])
def test_nextstep_stage_alias_renders(alias):
    items = NS._TOOLS_OF_TASK.get(alias)
    assert items, "nextstep 缺 stage 别名的工具提示：%s（keys=%s）" % (
        alias, sorted(NS._TOOLS_OF_TASK))
    for tid, why in items:
        assert REG.by_id(tid) is not None, "%s 提示了 registry 里没有的工具 %r" % (alias, tid)
        assert why, "%s / %s 缺「为什么」" % (alias, tid)
    assert NS._tools_hint(alias), "stage 别名渲染出空串：%s" % alias


def test_nextstep_hints_generated_not_handwritten():
    # P3.2：nextstep 拆成 engine/plan/ 包；marker 可能在 nextstep.py 或 plan 子模块里。
    eng = REPO / "Plugins/ops/engine"
    files = [eng / "nextstep.py"] + sorted((eng / "plan").rglob("*.py"))
    src = "\n".join(f.read_text(encoding="utf-8") for f in files if f.is_file())
    assert "_REGISTRY.task_tools(" in src, "_TOOLS_OF_TASK 不是从 registry 生成的"
    # 历史 7 类 task_type 的提示必须保留（真臂最常读到的入口）
    for tt in ("analyze", "direction", "implement", "ab_test", "ablate", "isa", "claim"):
        assert NS._TOOLS_OF_TASK.get(tt), "历史 task_type 提示丢了：%s" % tt
    # 每条提示的工具都必须在 registry 里
    for tt, items in NS._TOOLS_OF_TASK.items():
        for tid, _why in items:
            assert REG.by_id(tid) is not None, (tt, tid)
    # 每个 stage 至少有一条提示（否则那个 stage 在 next 里等于不存在）
    rendered = {tid for items in NS._TOOLS_OF_TASK.values() for tid, _ in items}
    for stage in REG.STAGES:
        stage_tools = set(REG.stage_tools(stage))
        if not stage_tools:
            continue
        assert stage_tools & rendered, (
            "stage %s 的工具 %s 一条都进不了提示" % (stage, sorted(stage_tools)))


# ── 4. 消费点：brief 工具读数行 ─────────────────────────────────
def test_brief_reading_line_from_registry():
    line = BRIEF._registry_reading_line()
    assert line, "brief 的工具读数行为空"
    for tid in REG.brief_tools():
        assert "`%s`" % tid in line, "brief 读数行漏了工具 %s：%s" % (tid, line)
    # 读数标签仍与 brief 现有渲染逐字一致（改标签=改提示词，要单独评估）
    for _tid, label in REG.brief_readings():
        assert label in line, "brief 读数标签漂了：%s" % label
    src = (REPO / "scripts/brief.py").read_text(encoding="utf-8")
    assert "brief_readings" in src, "brief 没有消费 registry.brief_readings()"


def test_brief_reading_line_only_when_digest_present(tmp_path):
    """没有工具产物时不多一行空话（沿用 test_no_artifacts_no_bullets 的纪律）。"""
    card = tmp_path / "card"
    card.mkdir()
    ctx = {
        "card": card, "records": [], "rounds": [], "reruns": [],
        "best_known": None, "best_known_lines": [],
        "roofline": None, "roofline_lines": [],
        "candidates": (0, None, None), "candidates_lines": [],
        "variants": [], "common_lines": [], "strategy_entries": [],
        "persisted_variants": [], "must_beat": None, "must_beat_src": None,
        "must_beat_pick": None, "must_beat_miss": None,
        "pmc": None, "pmc_snapshot": None, "digest": {},
    }
    out = "\n".join(BRIEF.render_summary(ctx))
    assert "工具读数来源" not in out


# ── 5. 消费点：gate 需要的 artifact 集合 ────────────────────────
def test_gate_artifacts_from_registry():
    arts = REG.gate_artifacts()
    assert arts.get("perf_evidence") == ("pmc", "isa", "trace"), (
        "证据门 artifact 集合漂了：%s" % (arts,))
    assert set(EV.COLLECT_HINT) == set(arts["perf_evidence"]), (
        "perf_evidence.COLLECT_HINT 的 artifact 种类与 registry 不一致：\n"
        "  hint=%s\n  registry=%s" % (sorted(EV.COLLECT_HINT), arts["perf_evidence"]))
    # 门要求的每种 artifact，registry 都能给出**产物生产者**，且 hint 里写的就是它
    for kind in arts["perf_evidence"]:
        spec = REG.artifact_tool(kind)
        assert spec is not None, "没有工具产出 %s 证据" % kind
        assert spec.owner_gate == "perf_evidence", (kind, spec.id)
        assert spec.id in EV.COLLECT_HINT[kind], (
            "COLLECT_HINT[%s] 让 agent 调的 %s 与 registry 的产出者 %s 不一致"
            % (kind, EV.COLLECT_HINT[kind], spec.id))
    # DIRECTION_EVIDENCE 只允许要求这三种（门语义不变）
    required = {k for kinds in EV.DIRECTION_EVIDENCE.values() for k in kinds}
    assert required <= set(arts["perf_evidence"]), (
        "门要了 registry 没有的 artifact：%s" % sorted(
            required - set(arts["perf_evidence"])))


# ── 五处汇总：同一个 registry 派出来的 id 集合必须自洽 ───────────
def test_five_consumers_same_source():
    reg_ids = set(REG.ids())
    toolbox_ids = {t["id"] for t in TB.TOOLS}
    assert toolbox_ids == reg_ids
    mcp_owned = {REG.by_mcp_name(n).id for n in REG.mcp_names()}
    assert mcp_owned <= reg_ids, "MCP 注册名指向了不存在的 spec：%s" % (
        mcp_owned - reg_ids)
    hint_ids = {tid for items in NS._TOOLS_OF_TASK.values() for tid, _ in items}
    assert hint_ids <= reg_ids, "提示引用了不存在的工具：%s" % (hint_ids - reg_ids)
    for tid in REG.brief_tools():
        assert tid in reg_ids, "brief 引用了不存在的工具：%s" % tid
    for ids in REG.gate_artifacts().values():
        for kind in ids:
            assert REG.artifact_tool(kind) is not None, kind
    # MCP 名到 id 是单值映射（旧名归并到 canonical，不是各自一套）
    for name in REG.mcp_names():
        spec = REG.by_mcp_name(name)
        assert spec is not None and spec.id in reg_ids
