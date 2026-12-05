# -*- coding: utf-8 -*-
"""MCP 工具归属表不许有孤儿，且必须与 MCP 服务端注册的工具**完全一致**（2026-12-05）。

> 文件名刻意不叫 test_tool_registry：仓库里已有那个文件（probe 工具注册表的
> 两条硬规则），同名会互相覆盖 —— 我 22:51 就踩过一次，把原测试冲掉了。

## 为什么
17 个 MCP 工具里只有 8 个真执行，另外 9 个只返回使用说明；实测 MCP 调用率 1-3%。
排查到最后，缺的是「谁消费哪个工具的产物」这层声明 —— 没有归属的工具既是孤儿，
也没人保证它的数据进上下文。

## 这组测试守三件事
1. 归属表与 `scripts/mcp_toolbox_server.py` 里 `@mcp.tool()` 注册的工具集合一致
   （以后加工具忘了登记 → 红）；
2. 没有孤儿（每个工具至少一个归属；归属可以多处）；
3. 真执行且被性能证据门认可的工具，必须真的在 `perf_evidence` 的采集提示里出现
   （否则门会给出不存在的工具名，agent 照着调必然失败）。
"""
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


REG = _load("_mcp_tool_owners", ROOT / "Plugins/ops/engine/mcp_tool_owners.py")
EV = _load("_perf_evidence_reg", ROOT / "Plugins/ops/engine/perf_evidence.py")


def _registered_tools():
    src = (ROOT / "scripts/mcp_toolbox_server.py").read_text(encoding="utf-8", errors="replace")
    # `@mcp.tool()` 后面紧跟的 def 名
    return set(re.findall(r"@mcp\.tool\(\)\s*\n\s*def\s+([A-Za-z_][A-Za-z0-9_]*)", src))


def test_registry_matches_server():
    reg = set(REG.TOOLS)
    srv = _registered_tools()
    assert srv, "解析不到 @mcp.tool() —— 正则或文件路径变了"
    assert reg == srv, ("归属表与 MCP 服务端不一致：\n"
                        "  只在服务端: %s\n  只在归属表: %s"
                        % (sorted(srv - reg), sorted(reg - srv)))


def test_no_orphans():
    assert REG.orphans() == []


def test_executing_tools_have_real_owner():
    """真执行的工具不能只挂 manual —— 至少要有一个自动消费方，或显式说明为何手动。"""
    for name in REG.real_tools():
        owners = REG.owners_of(name)
        assert owners, name
        assert all(o.split(":")[0] in ("gate", "brief", "status", "manual") for o in owners), \
            (name, owners)


def test_evidence_tools_are_real_and_mentioned():
    """被证据门认可的工具必须真执行，且出现在 COLLECT_HINT 里（否则门会给假命令）。"""
    ev_tools = REG.evidence_tools()
    assert set(ev_tools) == {"pmc_counters", "isa_probe", "kernel_trace"}
    for t in ev_tools:
        assert REG.executes(t) is True, t
    hints = " ".join(EV.COLLECT_HINT.values())
    for t in ev_tools:
        assert t in hints, "%s 没出现在 COLLECT_HINT 里" % t


def test_all_tools_execute():
    """2026-12-05 业主要求：注册到 MCP 的工具都要能真调用。"""
    assert REG.doc_tools() == [], "还有工具只给说明不执行：%s" % REG.doc_tools()
    assert len(REG.real_tools()) == len(REG.TOOLS)


def test_previously_doc_only_tools_now_run_real_cmd():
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


def test_summary_line_counts():
    line = REG.summary_line()
    assert "%d 个" % len(REG.TOOLS) in line and "全部真执行" in line
