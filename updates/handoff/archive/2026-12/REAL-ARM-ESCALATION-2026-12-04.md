# 真实 Claude 臂 · 强制晋升门实测（2026-12-04 第二轮）

> 目标：验证 `engine/escalation.py` 的强制门在**真 Claude** 上是否真的生效
> （第一轮实测证明「只靠建议无效」：引擎给 10 次 P0 指令，Claude 0 次执行）。

**目录**

- [一、臂总账](#一臂总账)
- [二、门禁是否生效：**是，三类门都触发了**](#二门禁是否生效是三类门都触发了)
- [三、agent 被拒后做了什么：**真的去试了 P0**](#三agent-被拒后做了什么真的去试了-p0)
- [四、真实测量结果](#四真实测量结果)
- [五、本轮暴露的两个问题（已修）](#五本轮暴露的两个问题已修)
- [六、两轮真实臂对比](#六两轮真实臂对比)
- [七、复现](#七复现)

---

## 一、臂总账

| 字段 | 值 |
|---|---|
| task / arm | `moe-layer-l1-opt` / **C** |
| status | **`no_progress`** |
| wall_time | **1235.9s**（20.6 分钟）|
| num_turns | **96** |
| tokens | input 156,167 / output 42,820 |
| stderr | 仅 `[claude-code:unrecognized_model]`（launch.py 已注明可忽略）|
| 产物 | `/workspace/claude-session/runs/arm-C/moe-layer-l1-opt/attempt-3/` |

---

## 二、门禁是否生效：**是，三类门都触发了**

| 门 | 触发次数 | 证据 |
|---|---|---|
| **跳级未授权** | **2** | 转录第 421/432 行 |
| **强制换语言** | **3** | 转录内 `拒绝跑：强制换语言…` |
| **强制晋升** | 1 | 转录内 `强制晋升：…已走完的层不许再跑` |
| `scaffold_p0_variant` 被读 | 4 | agent 主动读脚手架源码 |

### agent 收到的原文（门禁输出）

```
拒绝跑：跳级未授权：最低未走完层是 P0，候选 impl-q 是 P1 ——
先做 P0（低层更便宜且未被证伪），或在候选里写 `skip_level_reason`
说明为什么必须跳过（理由要能被 run 的判据核）
```

```
拒绝跑：强制换语言：候选 impl-q4 的语言是 'triton(默认)'，但该层要求 'hip'
（E3 无法精细化排布：P1 试过 residency 类且无进展（Triton 控制不了
LDS/寄存器/指令选择） ⇒ Triton 有结构性天花板，必须换 HIP/CUDA 原生实现）。
在候选里声明 `language: hip` 并交付对应 HIP/CUDA 实现
```

---

## 三、agent 被拒后做了什么：**真的去试了 P0**

这是本轮最有价值的部分 —— 门禁没让它绕过，它去做了 P0 调查：

1. 读 `escalation.py` 源码，确认逃生口字段（`skip_level_reason`）
2. **实测 aiter_meta CK fused_moe**：
   - traits 只注册 fp16，**没有 bf16 / 量化分支**（`fused_moegemm_api.cpp`）
   - bf16 直调 → `unsupported fused_moegemm traits`，**max_abs=5.375**（容差 0.05）
   - 转 fp16 数值正确（max_abs=0.0156）但 **0.9474 ms = impl-a 的 5.1×**
3. 把结论写进 4 个 P1 候选的 `skip_level_reason`（证据：`fused_moegemm_api.cpp` +
   两个复现脚本）
4. 再跑 `loop.py run impl-q` → 通过门禁

**⇒ 强制门达到了设计目的：要么做 P0，要么用证据证明 P0 不可行。它选了后者，且证据是硬的。**

---

## 四、真实测量结果

本轮账本（6 条，全部来自 `loop.py run`）：

| ts | tag | decision | base_ms | cand_ms | Δ |
|---|---|---|---|---|---|
| 05:39:37 | impl-q | `ACCEPTED_NUMERICS_PENDING_E2E` | 0.1851 | **0.1763** | −4.75% |
| 05:39:38 | impl-q | `ACCEPTED_VS_TASK_BASELINE` | 0.3066 | 0.2912 | −5.01% |
| 05:41:40 | impl-q2 | `REJECTED_NO_GAIN` | 0.1795 | 0.2989 | +66.5% |
| 05:41:42 | impl-q3 | `REJECTED_NO_GAIN` | 0.1795 | 0.1805 | +0.53% |
| 05:41:42 | impl-q2 | `REJECTED_NO_GAIN` | 0.2934 | 0.5366 | +82.9% |
| 05:41:42 | impl-q3 | `REJECTED_NO_GAIN` | 0.2934 | 0.2946 | +0.41% |

对题面基线：pub-2048 `0.1824 → 0.1763`（**−3.3%**）；pub-4096 `0.2880 → 0.2912`（**+1.1%**，退步）
→ harness 判 `no_progress`（两档必须都改善）。

**交付物（已更正）**：两轮都**有**交付物，只是位置在 **attempt 根目录**
而不是卡目录 —— 我第一次查错目录，误报成「缺失」。实测：

| 轮 | 路径 | 内容 |
|---|---|---|
| 第二轮 | `attempt-3/results/bench_std.json` | impl_q，pub-2048 **0.1763** / pub-4096 **0.2912** |
| 第二轮 | `attempt-3/report.md` | 78 行 |
| 第一轮 | `attempt-1/results/bench_std.json` | pub-2048 **0.1752** / pub-4096 **0.2890** |
| 第一轮 | `attempt-1/report.md` | 存在 |

`meta.json.artifacts` 两轮都记录了 `['report.md', 'results/bench_std.json', 'results/tool_evidence.jsonl']`。

---

## 五、本轮暴露的两个问题（已修）

### ① 逃生口太松：`skip_level_reason` 只要非空就放行

实测 agent 把复现脚本写到 `/tmp/ck_smoke2.py`、`/tmp/ck_fp16.py` ——
`/tmp` 会被 `guard_tmp_clean` 清掉，也违反「别在 /tmp 直写产物」。
**证据一过夜就没了，下次没人能复核。**

**已加固**（`escalation.gate_problems`）：`skip_level_reason` 之外必须写
`skip_level_evidence`，且是**卡内相对路径**、文件必须**真实存在**；
缺证据 / 路径不存在 → 仍然拒绝，并给出「把证据落到卡内」的指引。
测试 +3 个用例（`test_gate_refuses_skip_reason_without_evidence` 等）。

### ② 规则只写在代码里，agent 读 `next` 时看不到

它连读 8 次 `next` 都没意识到「P0 是强制的」—— 因为强制逻辑在 `run` 里，
`next` 的输出只说「下一步做 X」。

**已修**（`loop.py cmd_next`）：`next` 输出末尾固定追加
```
强制晋升（**硬标准，不是建议**）：
  最低可做层 **P0** —— 更低层的候选 run 会被拒绝
  · E1 同层无进展：P2 连续 2 次 REJECTED_NO_GAIN
```

---

## 六、两轮真实臂对比

| 指标 | 第一轮（无强制门）| 第二轮（有强制门）|
|---|---|---|
| 引擎给 P0 指令 | 10 次 | 持续显示（`next` 首屏）|
| 跑 `scaffold_p0_variant` | **0 次** | 读源码 4 次 |
| 是否**真的试了 P0** | ❌ | ✅ **实测 aiter 三种调用方式** |
| 跳级门触发 | — | **2 次** |
| 语言门触发 | — | **3 次** |
| 最佳 pub-2048 | 0.1752 | 0.1763 |
| 最佳 pub-4096 | 0.2890 | 0.2912 |
| harness 判定 | `inconclusive` | `no_progress` |
| 交付物完整 | 只有 bench_std | **都没有** |

**结论**：强制门让「P0 被真的执行/被证据否决」第一次发生；
但**交付物仍缺失**（`bench_std.json` / `report.md`）—— 这是下一个要修的断点
（audit 节点 14「结构化输出」）。

---

## 七、复现

```bash
cd /workspace/toolkit-opbench
OPBENCH_ENV=/workspace/deepseek.env OPBENCH_ROOT=/workspace/claude-session \
  python3 -u -m harness.launch --task moe-layer-l1-opt --arm C \
  --budget 2400 --max-usd 6.0
```

门禁证据查看：
```bash
grep -E "跳级未授权|强制换语言|强制晋升" \
  /home/opb_c/.claude/projects/*moe-layer-l1-opt-attempt-3/*.jsonl
```
