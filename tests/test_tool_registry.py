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

def test_registry_specs_are_valid():
    # FIX17：20 → 21（新增 pmc_collect —— PMC 证据的唯一真生产者）。
    # 数量只用来防「误删一条」，不是目标；语义契约由 registry.validate() 守。
    assert len(REG.SPECS) == 21, "ToolSpec 必须 21 条，当前 %d" % len(REG.SPECS)
    assert REG.validate() is True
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
    ids = set(REG.ids())
    for legacy in ("measure_mode_help", "ablate_help", "explore_surfaces"):
        assert legacy not in ids, "%s 又成了独立 id（归并失效）" % legacy
        spec = REG.by_mcp_name(legacy)
        assert spec is not None, "兼容 MCP 名丢了：%s" % legacy
    assert REG.by_mcp_name("measure_mode_help").id == "measure_mode"
    assert REG.by_mcp_name("ablate_help").id == "ablate"
    assert REG.by_mcp_name("explore_surfaces").id == "explore"
    assert "surfaces" in REG.by_id("explore").prompt
    assert set(REG.meta_ids()) == {"toolbox_list", "engine_status"}
    for mid in REG.meta_ids():
        assert REG.by_id(mid).stages == ()
        assert all(mid not in v for v in REG.TOOLBOX_STAGE_ORDER.values())
        assert all(mid not in [t for t, _ in (REG.task_tools(tt) or ())]
                   for tt in REG.TASK_STAGE)

def _server_registered_names():
    src = (REPO / "scripts/mcp_toolbox_server.py").read_text(
        encoding="utf-8", errors="replace")
    return re.findall(r"@_tool\(\)\s*\n\s*def\s+([A-Za-z_][A-Za-z0-9_]*)", src)

def test_mcp_registration_generated_from_registry():
    srv = _server_registered_names()
    assert len(srv) == 21, "MCP 注册数应保持 21（当前 %d）：%s" % (len(srv), srv)
    assert len(set(srv)) == 21, "MCP 注册名有重复：%s" % srv
    assert set(srv) == set(REG.mcp_names()), (
        "MCP 注册与 registry 不一致：只在服务端 %s / 只在 registry %s"
        % (sorted(set(srv) - set(REG.mcp_names())),
           sorted(set(REG.mcp_names()) - set(srv))))
    for name in srv:
        assert REG.by_mcp_name(name) is not None, name
    src = (REPO / "scripts/mcp_toolbox_server.py").read_text(encoding="utf-8")
    assert "_assert_registry_consistent()" in src, "服务端缺注册一致性断言（fail-closed）"
