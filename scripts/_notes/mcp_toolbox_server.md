# mcp_toolbox_server - module notes (verbatim from scripts/mcp_toolbox_server.py module docstring)

把 `Plugins/ops/tools/registry.py` 的工具**注册成真正的 MCP tools**。

> 2026-12-06 P0-B：注册集合/注册名不再在本文件手写，而是**由 registry 单源校验**：
> 每个 `@_tool()` 装饰的 handler 名字必须能在 registry 里查到（`mcp_name` 或
> 兼容 alias），模块 import 时断言「已注册集合 == registry.mcp_names()」，
> 漂一条就起不来（fail-closed）。真源与 5 个消费点的清单见
> `docs/design/2026-12-06-pipeline-blackboard-design.md` §7。

## 为什么必须这样做（2026-12-03 真臂实测）

上一轮臂 agent 调了 36 次工具，**引擎工具 0 次使用**：
  · 它想「逐 kernel 耗时分解」→ 自己写 `/tmp/probe.py`
  · 我们有 `kernel_trace` / `pmc_counters` / `att_trace` / `kernel_stack` → 全没调

复盘时业主指出根因（**这是最关键的一句**）：
> 「next 输出里面提示工具就一定执行吗？我记得 pydantic ai 我开发 agent 的时候
>   会给当前 agent 一些**工具属性**，他可以通过这些工具属性拿到相关的工具去使用」

**完全正确。** 我们之前只有三层里的「第 0 层：文字描述」：

| 层 | Pydantic AI | 我们（改前） | 我们（改后） |
|---|---|---|---|
| 0 文字 | — | `status`/`next` 输出一段 markdown | 保留（辅助） |
| **1 Tool Schema** | `@agent.tool` 自动生成 JSON Schema | ❌ 无（`TOOLS` 是 dict） | ✅ **FastMCP `@mcp.tool()`** |
| **2 注册** | `agent.tools` | ❌ `settings.json = {}` | ✅ **`--mcp-config`** |
| **3 执行回传** | 框架执行 + 结果回模型 | ❌ agent 得自己 Bash | ✅ **MCP 协议** |

**Skill 机制是通的（agent 调了 2 次），恰恰证明「注册」才是关键** ——
同样的 agent，注册了的（Skill）会用，没注册的（工具）不会。

## 设计约束

1. **不复制业务逻辑**：每个 tool 只是「调现有脚本 + 返回输出」，真源仍在 `toolbox.py`
2. **超时保护**：profiler 类工具可能跑几十秒，必须设上限（默认 180s）
3. **路径安全**：card 参数必须解析成绝对路径且存在，否则 fail-closed
4. **输出截断**：MCP 返回给模型的文本不能无限长（默认 8KB）
5. **失败可读**：rc≠0 时把 stderr 尾部带回去，让 agent 知道为什么失败
