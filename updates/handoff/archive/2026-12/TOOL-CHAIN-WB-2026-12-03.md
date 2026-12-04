# 工具链闭环状态（WB，2026-12-03 23:50）

## 一、工具调用：从 0 到「调对」，差最后一步「用上」

| 轮次 | 总调用 | MCP | 调对工具 | 参数 | 引用进报告 |
|---|---|---|---|---|---|
| attempt-13（无工具行） | 14 | 0 | — | — | — |
| attempt-15（status 加工具行） | 37 | 2 | 部分 | ✗ | ✗ |
| attempt-16（CLAUDE.md 重排前） | — | 1 | ✗ engine_status 抢位 | ✓ | ✗ |
| attempt-17（表按优先级重排） | 59 | 1 | ✓ kernel_trace | ✓ | ✗ |

结论：**"知不知道有工具""会不会调""参数对不对"三关已过；"输出进不进报告"未过。**

## 二、为什么「引用」过不去（根因）

`report.md` 由 `loop.py run` 生成，**agent 没有 Write 事件**：
- 我原先加的 Write/Edit 证据门（47101b4）抓不到 → 实测触发 0 次
- DSH 的 B 方案（引擎预留「## 依据（工具输出）」段）方向对，但只做一半会死锁：
  evidence 段填的是占位语，`_evidence_filled` 把占位当「没填」——
  而 agent 无法改写引擎生成的文件 → **每轮必判 invalid:no_evidence，且不可补救**

## 三、已补的通道（739afbe）

1. `scripts/mcp_toolbox_server.py::_run`：每次工具执行落盘
   `results/tool_evidence.jsonl`（tool / ts / text）
2. `Plugins/ops/engine/tool_evidence.py::format_evidence(attempt_root)`
   只认分析类工具；每工具取最新；失败也记；≤1400 字

待接（loop.py，2 行）：
```python
from tool_evidence import format_evidence
_ev_real = format_evidence(Path.cwd())
if _ev_real:
    _ev = _ev_real
```

## 四、stage 模板（739afbe，已就绪未接入）

`Plugins/ops/prompts/stages/{no_candidate,has_candidate,has_champion,blocked,stop}.md`
四段：role / rules / context / next；只有 rules 静态，其余由引擎数据渲染。
渲染器：`Plugins/ops/engine/stage_prompt.py::render_stage_block(card, plan, ...)`
验收：三 stage 互异 ✓ / ≤60 行 ✓ / 无残留占位符 ✓

接入点：`cmd_status` 顶部 print 一次。

## 五、工作流覆盖：8/14（未变）

已通：card·implement·ab_test·claim·deliver·isa·promote·ablate·paired 中的 8 类
未通 5 类：
- `card` 结构不可达
- `analyze` 有 roofline 产物但命令从未真跑
- `sediment` / `stop` / `fix`

## 六、基线口径（重要，别再混）

| shape | 本实现 | base | Δ |
|---|---|---|---|
| pub-2048 | 0.17520 ms | 0.18384 ms | −4.7% |
| pub-4096 | 0.28864 ms | 0.3035 ms | −4.90% |

**禁止跨档对比**。4086 那档 base 用的是题目基线 impl-a，不是当前最强 → 引擎判 ACCEPTED_VS_TASK_BASELINE（降级正确）。

## 七、下一步（明早）

1. 看 attempt-18 的 report「依据」段是否出现 kernel 数字
2. 若仍空 → 接入 §三 的两行，再跑 attempt-19
3. 接入 stage 模板，对比 status 行数与 agent 的首步行为
4. 修 `card` 不可达 / `analyze` 未真跑
