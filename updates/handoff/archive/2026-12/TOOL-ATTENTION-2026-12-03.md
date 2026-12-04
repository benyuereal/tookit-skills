# 工具注意力：engine_status 抢位置（2026-12-03 23:15）

## 实测根因（attempt-16）

agent 调了 `engine_status`，**没调 `kernel_trace`**：

```
MCP 调用明细:
  engine_status  {"card": ".../attempt-16"}
```

它拿到「下一步 跑实验 —— 有 7 条候选的变体已实现且可跑」就动手改，
**全程没看时间分布**。它在 text 里猜「combine kernel 是纯带宽」，
而实测 `_combine.kd` 只占 **2.8%**（8.8µs / 1866.6µs），
真正的大头是 `_gemm1_swiglu.kd` **52.3%**（162.7µs）。

## 根因

`engine_status` 在 CLAUDE.md 工具表里**排第 2**，语义像「看状态」——
模型从上往下挑第一个顺手的，就挑了它。而它：
- 与 `loop.py status` **功能重叠**
- **不提供任何瓶颈信息**（只说"下一步跑实验"）

## 修法（业主指示：别删，降级 + 标注）

1. 表头加原则句：「**本表按优先级排序，越靠前越该先用**」——顺序就是权重
2. 顺序重排：
   `kernel_trace`(1) → `pmc_counters`(2) → `isa_probe`(3) → `att_trace`(4) →
   `method_options`(5) → ... → `toolbox_list`(11) → **`engine_status`(末位)**
3. `engine_status` 加删除线 + 标注：
   > 「与 `loop.py status` 功能重叠，只用于对齐 stage，**不提供瓶颈信息**；
   > 要瓶颈请用 `kernel_trace` / `pmc_counters`」

## 附带：工具行 card 参数解析（已改）

`status` 的「工具」行给出**可直接粘贴的 JSON 参数**（含绝对路径 card）。

核查发现一个不是 bug 的事实：agent 会用 `cp -r skill/.../卡/. .` 把卡拷到 attempt 根，
所以 `card = attempt-16` 是**有效的**（attempt 根就是完整卡副本）。
实测该参数下工具能跑通：
```
mode=kernel-trace rc=0 ok=True
  dispatches=33 kernels=8 total=1866.6 us
  _gemm1_swiglu 162.7us 52.3% / _gemm2 62.2us 20.0% / _combine 8.8us 2.8%
```

## 对照数据

| 臂 | status 工具行 | 参数行 | MCP 调用 |
|---|---|---|---|
| attempt-13 | ❌ | ❌ | **0** |
| attempt-15（业主实测）| ✅ | ❌ | **1**（engine_status）|
| attempt-16 | ✅ | ✅ | **1**（engine_status）|

**工具行有效（MCP 0→1），但选错了工具。** 顺序调整就是针对这一点。

## 待验证（attempt-17）

只盯一条：**有没有调 `kernel_trace`，且报告里引用了它的数字**。

证据门（commit 47101b4）：写 report.md 时若本轮调过 kernel_trace/pmc
但正文没有「依据/kernel/PMC/占比」，会被拦一次并提示写法。只拦一次，重试即放行。
