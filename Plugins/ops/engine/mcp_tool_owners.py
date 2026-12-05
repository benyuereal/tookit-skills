# -*- coding: utf-8 -*-
"""MCP 工具归属表：每个 MCP 工具都必须有「谁消费它」（2026-12-05 业主要求）。

> 命名刻意避开 `tool_registry`：仓库里已有 `data/ops/tool-registry.yaml` +
> `scripts/gen_tool_registry.py`（probe 工具注册表，业主 2026-11-24 的两条硬规则），
> 那是另一回事。这里管的是 **MCP 工具的产物被谁消费**。

## 为什么
实测 49-58 十轮，MCP 调用率 1-3%（58 是 2/121）。排查到最后发现三层原因：
  1 简报被行数上限冻结，数据到不了 agent（已修，见 `brief.auto_line_count`）；
  2 曾经有 10 个工具只是 `loop.py toolbox --show` —— 只返回使用说明，名字却叫
    distill_knowledge / card_doctor / check_*（agent 以为做完了）。
    **2026-12-05 已全部改成真执行**（`_run_tool` 读 TOOLS 表登记的 cmd），
    缺必需参数的（ablate 的 spec、compare_bench 的两份 json）如实报缺，不假装执行；
  3 没有任何地方声明「哪个工具的产物被谁消费」—— 于是工具成了孤儿：既没人保证它被用，
    也没人保证它的产物进了上下文。

这张表就是第 3 条的答案。**归属可以多处**（门禁 + 简报 + status 都可能消费同一个工具），
但不允许一个工具没有归属，也不允许「真执行」的工具只挂在 manual 上却没人负责。

## 怎么用
- `owners_of(name)` / `orphans()` / `real_tools()`：给 status、简报、测试用
- `test_tool_registry.py` 会解析 `scripts/mcp_toolbox_server.py` 里 `@mcp.tool()` 注册的
  工具名，断言与本表**完全一致** —— 以后加了工具忘了登记，测试直接红。
"""
from __future__ import annotations

#: name → {"executes": bool, "owners": (...), "note": str}
#: owners 的写法：`gate:<门名>` / `brief:<段>` / `status:<用途>` / `manual:<用途>`
TOOLS = {
    # ── 真执行（8 个）───────────────────────────────────
    "toolbox_list": {
        "executes": True,
        "owners": ("brief:工具清单", "manual:自查有哪些工具"),
        "note": "列出工具与用法；agent 不知道有什么工具时先看它",
    },
    "pmc_counters": {
        "executes": True,
        "owners": ("gate:perf_evidence", "brief:digest.pmc", "brief:digest.pmc_list"),
        "note": "PMC 计数器；产物 runs/pmc/<ts>.json，带 profiled_source_sha256",
    },
    "kernel_trace": {
        "executes": True,
        "owners": ("gate:perf_evidence", "brief:digest.trace"),
        "note": "每个 dispatch 的耗时；产物 runs/kernel-trace/trace.json（dur_ns）",
    },
    "isa_probe": {
        "executes": True,
        "owners": ("gate:perf_evidence", "brief:digest.isa"),
        "note": "反汇编；采集时自动落 runs/isa/<kernel>.json sidecar（源码指纹）",
    },
    "att_trace": {
        "executes": True,
        "owners": ("manual:归因消融（指令级时间线）",),
        "note": "ATT 时间线；做归因时手动用，暂不进简报（体积大）",
    },
    "kernel_stack": {
        "executes": True,
        "owners": ("manual:栈/占用排查",),
        "note": "kernel 栈与占用；排查异常时手动用",
    },
    "explore_surfaces": {
        "executes": True,
        "owners": ("status:方向枚举", "manual:找还没试过的方向"),
        "note": "11 条预枚举攻击面 + 已判死方向",
    },
    "check_expect": {
        "executes": True,
        "owners": ("manual:声明预期前自检", "status:isa_expect 对账"),
        "note": "2026-12-05 补声明：候选声明的 isa_expect / predicted_effect 是否自洽",
    },
    "explore": {
        "executes": True,
        "owners": ("manual:列候选方向",),
        "note": "2026-12-05 补声明：TOOLS 的 explore.py（与 explore_surfaces 的 loop enumerate 不同）",
    },
    "engine_status": {
        "executes": True,
        "owners": ("status:引擎自检",),
        "note": "引擎状态自检",
    },
    # ── 2026-12-05 起全部真执行（走 TOOLS 表登记的 cmd）────
    "measure_mode_help": {
        "executes": True,
        "owners": ("manual:查计时口径",),
        "note": "名字带 help，如实反映它只给说明",
    },
    "method_options": {
        "executes": True,
        "owners": ("manual:查可用方法",),
        "note": "已改为真执行；真执行要照它给的命令跑",
    },
    "design_space": {
        "executes": True,
        "owners": ("manual:查设计空间",),
        "note": "已改为真执行",
    },
    "ablate_help": {
        "executes": True,
        "owners": ("manual:查消融用法",),
        "note": "已改为真执行",
    },
    "check_means": {
        "executes": True,
        "owners": ("manual:查口径",),
        "note": "已改为真执行；名字像动作，容易误以为做完了",
    },
    "check_diagnosis": {
        "executes": True,
        "owners": ("manual:查诊断入口",),
        "note": "已改为真执行",
    },
    "check_closed_loop": {
        "executes": True,
        "owners": ("manual:查闭环检查入口",),
        "note": "已改为真执行",
    },
    "compare_bench": {
        "executes": True,
        "owners": ("manual:查对比入口",),
        "note": "已改为真执行",
    },
    "distill_knowledge": {
        "executes": True,
        "owners": ("manual:查沉淀入口",),
        "note": "已改为真执行。实测 56：调它想沉淀，拿到「命令怎么写」以为做完了",
    },
    "card_doctor": {
        "executes": True,
        "owners": ("manual:查卡体检入口",),
        "note": "已改为真执行",
    },
}


def owners_of(name: str):
    return tuple(TOOLS.get(str(name), {}).get("owners") or ())


def executes(name: str) -> bool:
    return bool(TOOLS.get(str(name), {}).get("executes"))


def orphans():
    """没有任何归属的工具（应该恒为空）。"""
    return sorted(n for n, v in TOOLS.items() if not (v.get("owners") or ()))


def real_tools():
    return sorted(n for n, v in TOOLS.items() if v.get("executes"))


def doc_tools():
    return sorted(n for n, v in TOOLS.items() if not v.get("executes"))


def evidence_tools():
    """产物被**性能证据门**认可的工具（PMC / ISA / trace）。"""
    return sorted(n for n, v in TOOLS.items()
                  if any(o.startswith("gate:perf_evidence") for o in (v.get("owners") or ())))


def summary_line() -> str:
    if not doc_tools():
        return "工具 %d 个：全部真执行（%s）" % (len(TOOLS), "、".join(real_tools()))
    return ("工具 %d 个：真执行 %d（%s）· 只给说明 %d（%s）"
            % (len(TOOLS), len(real_tools()), "、".join(real_tools()),
               len(doc_tools()), "、".join(doc_tools())))
