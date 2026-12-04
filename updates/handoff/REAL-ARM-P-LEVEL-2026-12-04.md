# 真实 Claude 臂 · P 层合规性实测（2026-12-04）

> 这是**第一次用真实 Claude（harness arm-C）**在真 GLM 卡上跑 `moe-layer-l1-opt`，
> 用来验证「引擎给的 P0→P4 阶梯，Claude 会不会照做」。

**目录**

- [一、臂总账（meta.json）](#一臂总账metajson)
- [二、交付物（引擎生成，非自报）](#二交付物引擎生成非自报)
- [三、引擎判定分布（真实账本 20 条）](#三引擎判定分布真实账本-20-条)
- [四、⚠️ P 层合规性：引擎要 P0，Claude 没做](#四-p-层合规性引擎要-p0claude-没做)
- [五、附带发现（真实臂跑出来的）](#五附带发现真实臂跑出来的)
- [六、复现](#六复现)

## 一、臂总账（meta.json）

| 字段 | 值 |
|---|---|
| task | `moe-layer-l1-opt` |
| arm | `C` |
| status | `inconclusive` |
| exit_code | `0` |
| wall_time_s | `1867.8` |
| num_turns | `72` |
| tokens | input=128602, output=63934, cache_read=6878336 |
| skill git_head | `bbe0df328496` (dirty=True) |

## 二、交付物（引擎生成，非自报）

`impl: skill/Plugins/ops/skills/op-moe-layer-l1/baselines/impl_i.py:moe_layer  —  变体 impl-l（由 loop.py run 调起，同一进程内 event 计时）（由变`

| 档 | median_ms | min_ms | iters | 题面基线 | 判定 |
|---|---|---|---|---|---|
| pub-2048 | **0.1752** | 0.1752 | 50 | 0.1824 | ✅ 进展 (-3.95%) |
| pub-4096 | **0.2890** | 0.2890 | 50 | 0.2880 | ⚖️ 噪声内 (+0.36%) |

## 三、引擎判定分布（真实账本 20 条）

```
REJECTED_NO_GAIN                   9
ACCEPTED_VS_TASK_BASELINE          5
ACCEPTED_NUMERICS_PENDING_E2E      3
INCONCLUSIVE                       3
```

**关键**：`ACCEPTED_NUMERICS_PENDING_E2E` 出现 **%d 次** —— 这正是 A1 修复
（e2e 转正通道）要处理的那类记录：数对了但端到端没测。
本轮**没有一条转正**，因为 agent 没跑 `--e2e`（本卡也没声明 e2e 命令）。

## 四、⚠️ P 层合规性：引擎要 P0，Claude 没做

| 指标 | 实测 |
|---|---|
| 引擎给出 P0 指令 | **10 次**（`p0-swap-aiter-ck-moe`）|
| Claude 跑 `loop.py next` | 8 次 |
| Claude 跑 `scaffold_p0_variant.py` | **0 次** |
| Claude 实际做的 | 自己造 `impl_i/j/k/l/m/n/o/p` 变体（impl-a + CTA 数 / 去 clone = **P2 级**）|

引擎原话（Claude 收到的）：
```
下一步：实现变体（implement）
为什么：候选 'p0-swap-aiter-ck-moe' 是 **P0 换库**（aiter-ck-moe）
        —— 不动 kernel，换实现栈。先把库适配器写出来
```
Claude 的实际选择（转录）：
```
Now let me implement. I'll create a configurable variant file based on impl-a.
```

### 结论

**引擎的 P 层调度是「建议」，不是「约束」。** Claude 收到 P0 指令后，
按自己的判断走了 P2（tile/CTA/clone 层面的实现调整），并且**拿到了真实收益**
（pub-2048 0.1824 → 0.1752，-3.9%）。

这意味着：
1. P 层阶梯**机制上通**（引擎能给 P0、能给脚手架、能判定）；
2. 但**执行上不通** —— 没有任何门禁强制 agent 做 P0 再往上走；
3. 真实 Claude 的偏好是「在已知最强的实现上继续调」（task.md 也是这么写的），
   这恰好是 B3 要防的「一上来就调 Triton 参数（P2）」。

## 五、附带发现（真实臂跑出来的）

| # | 发现 |
|---|---|
| 1 | `report.md` **没生成** —— 交付物只有 `bench_std.json`，报告缺失 |
| 2 | harness 判定 `inconclusive`：pub-4096 只 +0.35%（<0.5% 噪声门）而 pub-2048 -3.9% |
| 3 | `INCONCLUSIVE` 3 条、`REJECTED_NO_GAIN` 9 条 —— 噪声门在真机上确实在工作 |
| 4 | 首轮曾检测到 GPU 0 被其他租户占满（MAD 42.9%）并主动重跑 —— 噪声自检有效 |

## 六、复现

```bash
cd /workspace/toolkit-opbench
OPBENCH_ENV=/workspace/deepseek.env OPBENCH_ROOT=/workspace/claude-session \
  python3 -u -m harness.launch --task moe-layer-l1-opt --arm C \
  --budget 2400 --max-usd 6.0
```

产物：`/workspace/claude-session/runs/arm-C/moe-layer-l1-opt/attempt-1/`
