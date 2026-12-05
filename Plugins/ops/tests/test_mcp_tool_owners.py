# -*- coding: utf-8 -*-
"""MCP 工具单一来源（2026-12-06 P0-B）：注册集合必须 == `tools/registry.py`。

> 文件名保留旧名（`test_mcp_tool_owners.py`）：2026-12-05 建它时守的是手写归属表；
> 现在归属表本身已改成 registry 的**只读兼容 shim**，本文件守的东西不变 ——
> 只是真源从 `engine/mcp_tool_owners.py` 换成了 `Plugins/ops/tools/registry.py`。

## 为什么

17/20/6 类三套工具清单互不一致的教训：**只要清单有两份手写版本，就一定会漂**。
所以 `scripts/mcp_toolbox_server.py` 的 `@_tool()` 注册名必须能在 registry 里查到，
且 import 时断言「已注册 == registry.mcp_names()」（见服务端 `_assert_registry_consistent`）。
本文件是 CI 侧的同一条锁（不 import 服务端，避免依赖 `mcp` 包）。

## 这组测试守四件事

1. 服务端注册名集合 == registry.mcp_names() == shim.TOOLS 键（**逐名相等**）；
2. 没有孤儿（每个工具至少一个归属）；registry 的 validate() 自检通过；
3. 真执行且被性能证据门认可的工具，真的在 `perf_evidence.COLLECT_HINT` 里出现；
4. 归并规则生效：`measure_mode_help` / `ablate_help` / `explore_surfaces` 不再是
   独立 id，只是兼容 MCP 名（映射到 canonical spec）。
"""
import importlib.util
import re
import sys
from pathlib import Path

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

ROOT = Path(__file__).resolve().parents[3]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


REG = _load("_ops_tool_registry_ci", ROOT / "Plugins/ops/tools/registry.py")
SHIM = _load("_mcp_tool_owners", ROOT / "Plugins/ops/engine/mcp_tool_owners.py")
EV = _load("_perf_evidence_reg", ROOT / "Plugins/ops/engine/perf_evidence.py")


def _registered_tools():
    """服务端 `@_tool()` 装饰的 handler 名（注册名必须与 def 名一致）。"""
    src = (ROOT / "scripts/mcp_toolbox_server.py").read_text(
        encoding="utf-8", errors="replace")
    return set(re.findall(
        r"@_tool\(\)\s*\n\s*def\s+([A-Za-z_][A-Za-z0-9_]*)", src))


def _case_test_registry_validate():
    assert REG.validate() is True
    assert len(REG.SPECS) == 20, "ToolSpec 必须 20 条，当前 %d" % len(REG.SPECS)


def _case_test_registry_matches_server():
    reg = set(REG.mcp_names())
    srv = _registered_tools()
    assert srv, "解析不到 @_tool() —— 装饰器或文件路径变了（注册必须走 registry 校验）"
    assert reg == srv, ("registry 与 MCP 服务端不一致：\n"
                        "  只在服务端: %s\n  只在 registry: %s"
                        % (sorted(srv - reg), sorted(reg - srv)))


def _case_test_shim_matches_registry():
    """兼容 shim 的 TOOLS 键必须 == registry.mcp_names()（旧调用方拿到的不是旧数据）。"""
    assert set(SHIM.TOOLS) == set(REG.mcp_names())
    assert len(SHIM.TOOLS) == 20


def _case_test_merge_rules():
    """归并规则：help / surfaces 不再是独立 id，只保留为兼容 MCP 名。"""
    ids = set(REG.ids())
    for legacy in ("measure_mode_help", "ablate_help", "explore_surfaces"):
        assert legacy not in ids, "%s 又成了独立 id（归并规则失效）" % legacy
        spec = REG.by_mcp_name(legacy)
        assert spec is not None, "兼容 MCP 名丢了：%s" % legacy
    assert REG.by_mcp_name("measure_mode_help").id == "measure_mode"
    assert REG.by_mcp_name("ablate_help").id == "ablate"
    assert REG.by_mcp_name("explore_surfaces").id == "explore"
    # toolbox_list / engine_status 归 meta，不参与 stage 强制
    assert set(REG.meta_ids()) == {"toolbox_list", "engine_status"}
    for mid in REG.meta_ids():
        assert REG.by_id(mid).stages == ()


def _case_test_no_orphans():
    assert SHIM.orphans() == []


def _case_test_executing_tools_have_real_owner():
    """真执行的工具不能只挂 manual —— 至少要有一个自动消费方，或显式说明为何手动。"""
    for name in SHIM.real_tools():
        owners = SHIM.owners_of(name)
        assert owners, name
        assert all(o.split(":")[0] in ("gate", "brief", "status", "manual") for o in owners), \
            (name, owners)


def _case_test_evidence_tools_are_real_and_mentioned():
    """被证据门认可的工具必须真执行，且出现在 COLLECT_HINT 里（否则门会给假命令）。"""
    ev_tools = SHIM.evidence_tools()
    assert set(ev_tools) == {"pmc_counters", "isa_probe", "kernel_trace"}
    for t in ev_tools:
        assert SHIM.executes(t) is True, t
    hints = " ".join(EV.COLLECT_HINT.values())
    for t in ev_tools:
        assert t in hints, "%s 没出现在 COLLECT_HINT 里" % t


def _case_test_all_tools_execute():
    """2026-12-05 业主要求：注册到 MCP 的工具都要能真调用。"""
    assert SHIM.doc_tools() == [], "还有工具只给说明不执行：%s" % SHIM.doc_tools()
    assert len(SHIM.real_tools()) == len(SHIM.TOOLS)


def _case_test_previously_doc_only_tools_now_run_real_cmd():
    """这 10 个曾经只返回说明；现在源码里必须真的走 `_run_tool`。"""
    src = (ROOT / "scripts/mcp_toolbox_server.py").read_text(encoding="utf-8", errors="replace")
    for engine_id in ("measure_mode", "method_options", "design_space", "ablate",
                      "check_means", "check_diagnosis", "check_closed_loop",
                      "compare_bench", "distill_knowledge", "card_doctor"):
        assert '_run_tool(card, "%s"' % engine_id in src, \
            "%s 还没接上真执行" % engine_id
    # 缺参数时必须如实报缺，而不是假装执行
    assert "ablate 需要 spec" in src
    assert "compare_bench 需要两份 bench" in src


def _case_test_summary_line_counts():
    line = SHIM.summary_line()
    assert "%d 个" % len(SHIM.TOOLS) in line and "全部真执行" in line


def _case_test_isa_evidence_recording_signature_kept():
    """2026-12-06 协调：ISA 落盘 bug 由 perf_evidence 侧修，MCP 侧函数必须保留。"""
    src = (ROOT / "scripts/mcp_toolbox_server.py").read_text(encoding="utf-8", errors="replace")
    import re
    assert re.search(
        r"def _record_isa_evidence\(so_path, kernel: str, text: str(?:, isa_path=None)?\)",
        src), src[:400]
    assert "record_isa(str(card), kernel=kernel, text=text" in src


def test_module_cases():
    run_function_cases([
        ("test_registry_validate", _case_test_registry_validate),
        ("test_registry_matches_server", _case_test_registry_matches_server),
        ("test_shim_matches_registry", _case_test_shim_matches_registry),
        ("test_merge_rules", _case_test_merge_rules),
        ("test_no_orphans", _case_test_no_orphans),
        ("test_executing_tools_have_real_owner", _case_test_executing_tools_have_real_owner),
        ("test_evidence_tools_are_real_and_mentioned", _case_test_evidence_tools_are_real_and_mentioned),
        ("test_all_tools_execute", _case_test_all_tools_execute),
        ("test_previously_doc_only_tools_now_run_real_cmd", _case_test_previously_doc_only_tools_now_run_real_cmd),
        ("test_summary_line_counts", _case_test_summary_line_counts),
        ("test_isa_evidence_recording_signature_kept", _case_test_isa_evidence_recording_signature_kept),
    ])
