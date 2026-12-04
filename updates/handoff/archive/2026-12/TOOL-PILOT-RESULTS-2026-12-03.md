# 工具试点结果 + 根因（2026-12-03 23:00）

> 只写实测。每个判定带证据。不许"看起来有改善"。

## 一、三组实验（同一工具集，唯一变量不同）

| 实验 | 唯一变量 | n_tool | 结果 |
|---|---|---|---|
| attempt-12 | 工具改名（where_time_goes / why_slow）| **0** | 改名假设判死 |
| 对照 A（prompt 明确要求）| 加 ToolSearch 白名单 | **2**（可调）| 见下 |
| 对照 B（同 prompt）| 不加 ToolSearch | **1**（可调）| ToolSearch 假设判死 |
| attempt-13 | 修 rocprof 参数 + ToolSearch | **0** | 仍不调 |

### 对照实验的原始数据

```
with_ToolSearch:
  input_tokens=33659  num_turns=4
  result: 两次调用（kernel_trace 和 where_time_goes）返回同样的失败：
          rc=2, rocprof_trace.py: error: unrecognized arguments: --card

without_ToolSearch:
  input_tokens=2308   num_turns=2
  result: 调用 kernel_trace（card=.）失败 ... 同样 unrecognized arguments: --card
```

**两条结论**：
1. **MCP 工具一直可调用**（不带 ToolSearch 也能调）→ ToolSearch 假设判死
2. **但调了必然失败**（参数 bug）→ 这是真 bug

## 二、找到并修掉的真 bug

**MCP server 传给 `rocprof_trace.py` 的参数不存在**：

```
MCP server 传:  rocprof_trace.py --mode kernel-trace --out <dir> --card <c> --iters N
工具实际支持:    rocprof_trace.py --mode kernel-trace --out <dir> -- <目标命令>
                （没有 --card，它包装的是外部命令）
```

修法：目标命令改用 `pmc_kernel_driver.py --card <c> --iters N --warmup 1`。

**修后直接测（不经 LLM）**：
```
mode=kernel-trace tool=rocprofv2 rc=0 ok=True
  dispatches=33 kernels=8 total=1480.3 us
    _gemm1_swiglu.kd     n=6  avg=105.0 us  42.5%
    _gemm2.kd            n=6  avg= 62.1 us  25.1%
    _gate_route.kd       n=6  avg= 13.8 us   5.6%
    _combine.kd          n=6  avg=  9.3 us   3.8%
  trace.json: /tmp/kt-test/trace.json
```

**这就是 agent 之前靠猜（"combine kernel is pure bandwidth"）却没验证的数据。**

## 三、attempt-13 的产物核查（诚实纠正）

`attempt-13` 里出现了 `runs/kernel-trace/` 和 `runs/pmc/` 目录，但**不是 agent 产的**：

```
attempt-13 起跑时刻: 22:49:02
kernel-trace 产物:   22:48:10   ← 比起跑早 52 秒
pmc 产物:            2026-12-02  ← 历史遗留
```

**来源**：staging 从真卡拷 `runs/`（2026-12-03 批准的「有状态」改动）。
**所以 attempt-13 的 n_tool 仍是 0**，不能当成"工具被用了"。

## 四、根因结论

| 层 | 判定 | 证据 |
|---|---|---|
| 注册 | ✅ 正常 | `tools/list` 18 个 |
| 可见 | ✅ 正常 | 探针能列全；不带 ToolSearch 也能调 |
| 可执行 | ❌ **有 bug（已修）** | `--card` 参数不存在，rc=2 |
| **任务流驱动** | ❌ **这才是根因** | 见下 |

**决定性对比**：

| prompt 内容 | n_tool |
|---|---|
| 「调用 kernel_trace 工具看当前卡有没有 kernel 耗时数据」 | **2**（with TS）/ 1（without TS）|
| task.md 题面（讲任务，不提工具）| **0**（attempt-11/12/13 三轮）|

**结论：工具本身没问题，是「题面驱动的任务流不要求它用」。**
agent 拿到的是「优化这个算子」，它会选最短路径（Bash + loop.py），
不会主动想起「我还有个 kernel_trace 工具」。

## 五、下一步（按业主原定判据）

原判据：*"两个新工具任一被调用 ≥1 且产生读数 → H2 成立，推广到其余 16 个"*

**判定**：
- 改名后真臂调用 **0 次** → **改名假设判死**（H2 不成立）
- 但对照实验证明「明确要求就会调」→ 说明**不是名字问题，是任务流没有要求**

**按原定判据的第二分支执行**：
> 仍 0 次 → 转向「工具粒度/职责」重构

**具体重构方向（下次做，本次不动）**：
把工具从「可选查询」变成**claim 前置门** —— 复用已有的 `preflight_skipped` 机制：
不跑 `where_time_goes` 的记录标 `[diag]`，不进结论。这样「不调就下不去」，
而不是「你可以调」。

## 六、本次改动清单

| 文件 | 改动 | 为什么 |
|---|---|---|
| `scripts/mcp_toolbox_server.py` | 3 处参数修正（kernel_trace/att_trace/kernel_stack）| 传了不存在的 `--card`，调了必失败 |
| `harness/launch.py`（opbench）| `ALLOWED_TOOLS` 加 `ToolSearch` | 配合官方 tool search 机制（虽判死，但保留无害）|
| `harness/arms/c.py`（opbench）| CLAUDE.md 注入段（前一轮）| 已回滚改名，保留工具清单 |

## 七、未解决

1. **真臂仍不调工具** —— 根因是任务流不要求，需改成 claim 前置门（下轮）
2. **attempt-13 未跑完** —— 22:49 起，预算 900s
3. **改名试点已回滚** —— 保持单变量
