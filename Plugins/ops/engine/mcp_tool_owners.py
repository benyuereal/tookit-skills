# -*- coding: utf-8 -*-
"""MCP 工具归属表 —— **只读兼容 shim**（2026-12-06 P0-B 起）。

> **真源已迁到 `Plugins/ops/tools/registry.py`**（20 条 ToolSpec）。
> 本文件不再手写任何工具清单：`TOOLS` 从 registry 按 MCP 注册名生成，
> 保留 2026-12-05 的查询 API（`owners_of` / `orphans` / `real_tools` /
> `doc_tools` / `evidence_tools` / `summary_line`），供 status / 测试等老调用方
> 无痛过渡。新代码请直接 `import registry`（按路径加载，见 engine/toolbox.py）。

## 历史（为什么曾有这张表，保留作背景）

实测 49-58 十轮，MCP 调用率 1-3%（58 是 2/121）。排查到最后发现三层原因：
  1 简报被行数上限冻结，数据到不了 agent（已修，见 `brief.auto_line_count`）；
  2 曾经有 10 个工具只是 `loop.py toolbox --show` —— 只返回使用说明，名字却叫
    distill_knowledge / card_doctor / check_*（agent 以为做完了）。
    **2026-12-05 已全部改成真执行**（`_run_tool` 读 TOOLS 表登记的 cmd）；
  3 没有任何地方声明「哪个工具的产物被谁消费」—— 于是工具成了孤儿。

第 3 条的答案现在是 registry 的 `owners` / `owner_gate` 字段；本 shim 只是
把 registry 的声明转回旧 dict 形状（`name → {executes, owners, note}`）。

## 一致性

- MCP 服务端（`scripts/mcp_toolbox_server.py`）的注册集合 == `TOOLS` 的键 ==
  `registry.mcp_names()`（`tests/test_mcp_tool_owners.py` 断言，逐名相等）。
- **不许**再往本文件加工具 —— 加工具去 `tools/registry.py`。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_REG = None


def _registry():
    """按路径加载单一真源 `Plugins/ops/tools/registry.py`。"""
    global _REG
    if _REG is not None:
        return _REG
    p = Path(__file__).resolve().parents[1] / "tools" / "registry.py"
    if not p.is_file():
        raise RuntimeError("工具单一真源缺失：%s（2026-12-06 P0-B 起在 tools/registry.py）" % p)
    key = "_ops_tool_registry_owners"
    m = sys.modules.get(key)
    if m is None:
        spec = importlib.util.spec_from_file_location(key, str(p))
        m = importlib.util.module_from_spec(spec)
        sys.modules[key] = m
        spec.loader.exec_module(m)
    _REG = m
    return _REG


def _build():
    """registry → 旧形状（MCP 注册名作键，含兼容 alias）。"""
    out = {}
    for s in _registry().SPECS:
        if not s.mcp_name:
            continue                       # 纯脚本工具（derive_hip_plan）没 MCP 名
        names = (s.mcp_name,) + tuple(s.mcp_aliases)
        for name in names:
            out[name] = {
                # 2026-12-05 业主要求「注册到 MCP 的工具都要能真调用」——registry
                # 的 validate() 守着这条（所有 MCP 工具都有 cmd 或 handler）。
                "executes": True,
                "owner_gate": s.owner_gate,
                "owners": tuple(s.owners),
                "note": s.prompt,
            }
    return out


#: name → {"executes": bool, "owner_gate": str, "owners": (...), "note": str}
#: （旧字段 executes/owners/note 全保留；新增 owner_gate 供证据门测试用）
TOOLS = _build()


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
                  if v.get("owner_gate") == "perf_evidence"
                  or any(o.startswith("gate:perf_evidence")
                         for o in (v.get("owners") or ())))


def summary_line() -> str:
    if not doc_tools():
        return "工具 %d 个：全部真执行（%s）" % (len(TOOLS), "、".join(real_tools()))
    return ("工具 %d 个：真执行 %d（%s）· 只给说明 %d（%s）"
            % (len(TOOLS), len(real_tools()), "、".join(real_tools()),
               len(doc_tools()), "、".join(doc_tools())))
