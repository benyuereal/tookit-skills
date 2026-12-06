# 真实 Claude 臂 · 语言晋升生效（attempt-7，2026-12-04）

> 验证目标：`escalation` 的**语言晋升门**在真实 Claude 上是否真的把它推向 HIP。

**目录**

- [一、结论先说](#一结论先说)
- [二、门禁如何把它推过去的](#二门禁如何把它推过去的)
- [三、它写的 HIP 实现](#三它写的-hip-实现)
- [四、与历史三轮对比](#四与历史三轮对比)
- [五、仍存的问题](#五仍存的问题)
- [六、复现](#六复现)

---

## 一、结论先说

| 项 | 结果 |
|---|---|
| **是否走了 HIP** | ✅ 交付物 `baselines/impl-hip.py:moe_layer` —— **手写 HIP combine kernel** |
| 候选是否声明语言 | ✅ `candidates.yaml` 第 688 行 `language: hip` |
| **pub-2048** | **0.1627 ms**（题面基线 0.1824 → **−10.79%**）|
| **pub-4096** | **0.2682 ms**（题面基线 0.2880 → **−6.89%**）|
| 臂状态 | `ok` · 76 turns · 1232s · artifacts 齐全 |
| 数值一致性 | `max_abs = 0.0`（与 impl-q **逐位一致**），精度不是新风险 |

## 二、门禁如何把它推过去的

转录里命中：**强制晋升 6 · 最低可做层 7 · 传统矩阵 2 · 物理触顶 2 ·
tilelang 8 · 跳级 2 · skip_level_evidence 3**。

关键链条：

1. **层晋升门**：`最低可做层 P0` → 强制先做 P0（换库）
   - agent 照做，实测 `aiter.ops.moe_op.ck_moe` 在 gfx938 上
     bf16×bf16→fp32 **没有解**（`unsupported fused_moegemm traits`，输出全 0，
     0.065 ms 是空转）→ **P0 被证据否决**（这是负知识，不是失败）
2. **语言门**：P1/P2 上 `E3 无法精细化排布` 触发 → 要求 `language ≥ tilelang`
   - agent 实测 tilelang 可用后，最终选择 **手写 HIP kernel**
3. **交付物带 `language: hip`** → 语言门放行 → `run` 成功 → 真实收益

## 三、它写的 HIP 实现

`baselines/impl-hip.py` = impl-q + **手写 HIP combine kernel**：

```
y[m,n] = Σ_k c3[m*TOPK+k, n]     fp32 累加 → bf16，并把路由计数器清零
```

- 只重写 combine 这一段（整层里 launch/尾段开销最明显的地方）
- 与 impl-q 逐位一致（M=256 直接对比 `max_abs=0.0`）

## 四、与历史三轮对比

| 轮 | 有无门禁 | agent 做了什么 | pub-2048 | pub-4096 | 状态 |
|---|---|---|---|---|---|
| 第一轮 | 无 | 自己在 P2 调参（impl_i..impl_p）| 0.1752 (−3.9%) | 0.2890 (+0.35%) | inconclusive |
| 第二轮 | 有（层/跳级/语言 triton→hip） | 真试了 P0、写证据走跳级逃生口 | 0.1763 (−3.3%) | 0.2912 (+1.1%) | no_progress |
| 第三轮（本轮） | 有（+tilelang 档 + 传统矩阵 + 物理触顶） | **P0 证伪 → 转 HIP 手写 kernel** | **0.1627 (−10.8%)** | **0.2682 (−6.9%)** | **ok** |

**结论**：语言晋升把「在 Triton 里继续调参」换成了「换实现栈」，
pub-2048 从 −3.9% 提升到 **−10.8%**；且数值逐位一致。

## 五、仍存的问题

| 项 | 状态 |
|---|---|
| `report.md` 里的 pub-4096 与账本口径 | 已有（100 行），但交付物与账本需再对一次（本轮两个数同源，未见冲突）|
| `ACCEPTED_NUMERICS_PENDING_E2E` | 本轮 1 条 —— 本卡未声明 e2e 命令，所以未转正（符合 A1 设计：不声明就不转正）|
| `物理触顶` 命中 2 次 | 说明止损铁律在真机上触发过；本轮最终未被它拦住（换了语言后继续推进）|

## 六、复现

```bash
cd /workspace/toolkit-opbench
OPBENCH_GUARD_FIX=1 OPBENCH_ENV=/workspace/deepseek.env \
  OPBENCH_ROOT=/workspace/claude-session \
  python3 -u -m harness.launch --task moe-layer-l1-opt --arm C \
  --budget 2400 --max-usd 6.0
```

产物：`/workspace/claude-session/runs/arm-C/moe-layer-l1-opt/attempt-7/`
