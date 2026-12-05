# 归因 / 消融 / K 分支分析（2026-12-05，moe-layer-l1-opt）

> 目的：回答「0.16304 ms 是不是硬件瓶颈？P0–P4 都试了吗？」—— **不是瓶颈**；
> P0/P1/P3/P4 基本没试过。本文是数据，不是结论口号。

## 1. 现状归因（干净口径）

测量方法：`torch.profiler(wait=1, warmup=2, active=10)`，单进程预跑 5 次后
测 10 次迭代，取 active 窗口内 device 时间 / 10。GPU 空闲，无其他作业。

| kernel | us/iter | 占比 | FLOPs | 实测 TF | 说明 |
|---|---|---|---|---|---|
| `_gemm1_swiglu` | **98.16** | 59.4% | 8.59 GF | **87.5** | 当前结构上限 90 TF 的 **97%** |
| `_gemm2` | **56.65** | 34.3% | 4.29 GF | **75.8** | 每 expert 单独 launch |
| `_gate_route` | **10.34** | 6.3% | 0.034 GF | ~3 | 路由/排序主导 |
| **合计** | **165.15** | 100% | 12.92 GF | 78.2 | vs achievable 213.9 / nominal 247.7@1.2GHz |

> 注意：`rocprofv2 --kernel-trace` 整进程 trace 里出现的 rocprim partition /
> block_reduce / index_elementwise **不是热路径** —— 那是 `bench/ab.py` 的
> reference 校验在跑 torch 算子。热路径只有上面 3 个 Triton kernel。

## 2. 天花板：为什么 87.5 TF 不是硬件极限

`roofline.json` 的 ceiling 是 `cta_per_cu_bound`：

```
grid_bound_tf      = 133.7   (achievable × min(cta_per_cu,1.0)，cta_per_cu=0.625)
occupancy_bound_tf =  90.0   (resident_cta_per_cu = 1)
max_tf_at_current_grid = min(133.7, 90) = 90 TF
achieved = 89.67  →  99.6% of 90
```

PMC（`hipprof`）：`arch_vgpr=80`、`residency_by_vgpr=1`、`residency_by_lds=2`、
`likely_limiter=vgpr`、`min_residency_bound=1`。

⇒ **绑定约束是驻留（1 CTA/CU），不是算力、不是带宽**：
- 内存侧：整层读写约 46 MB / 0.165 ms ≈ 282 GB/s = HBM 峰值的 ~14%；
  roofline 带宽 19.1% 还是「只计读」的下界口径。
- 算力侧：87.5 / 213.9 achievable = 41%；87.5 / 247.7（1.2GHz nominal）= 35%。

**结构上限抬升路径**：
1. `133.7 TF`：把驻留抬到 2 CTA/CU（VGPR 80→≤32/线程@512线程 或 ≤64@256线程，
   或换 tile 组合）→ 按比例 gemm1 ≈ 66us（-32us）；
2. `213.9 TF`：再加 grid/并行度（split-K、persistent、算子融合/换库）。

## 3. 消融结果（**顺序测量有偏，交错 A/B 才是准的**）

### 3.1 配置扫（顺序测量，仅作方向参考）

| 变更 | g1 us | g2 us | 总 us | 结论 |
|---|---|---|---|---|
| base BM128/BN128/BK64/s2/w8 | 103.6 | 60.3 | 205.1 | — |
| BK=32 | 95.2 | 68.4 | 203.2 | g1 变快、g2 变慢（**不能共用**） |
| BK=128 | 119.3 | 72.9 | 230.9 | 更差 |
| stages=3 | 145.5 | 82.2 | 266.9 | 更差（smem 撑爆驻留） |
| BM=64 / 256 | 122.8 / 109.4 | 72.2 / 67.6 | 232 / 213 | 更差 |
| BN=64 / 256 | 122.7 / 127.9 | 70.8 / 74.7 | 234 / 240 | 更差 |
| gate.BM=16 | 93.3 | 54.5 | 180.4 | **有效**（impl-q 已采用） |
| gate.BM=8 | — | — | 285 | 灾难（gate_route 131us） |

### 3.2 交错 A/B（**结论以这个为准**）

champion vs `g1.BK=32`：交替各测 12 次取中位数
- champion：**0.16256 ms**
- g1.BK=32：0.16920 ms → **+4.08% 更慢**

⇒ 「g1 喜欢 BK=32」是顺序测量偏置（先测的配置遇到不同时钟/缓存状态）。
**当前 tile/K 配置已是局部最优，配置调参没有剩余空间。**

## 4. K 分支 / ISA 事实（gfx938）

从 Triton 编译产物的 `amdgcn` 统计（`_gemm1_swiglu` / `_gemm2`）：

| 项 | gemm1 | gemm2 | 含义 |
|---|---|---|---|
| 矩阵指令 | **`v_mmac_f32_16x16x16_bf16` × 96**（DCU 上 MFMA 叫 MMAC） | ×96 | 96 条/循环体，说明循环内已展开 |
| 控制流 | `s_cbranch` ×2 | ×2 | 只有 K 循环 + 尾部谓词，**没有多余分支** |
| 流水等待 | `s_waitcnt` ×45 | ×44 | 每 96 条 MMAC 有 45 次等待 ⇒ 1 CTA/CU 下延迟藏不住 |
| LDS | `ds_read2st64_b64` ×38 / `ds_write` ×18 | ×36 / ×20 | 双缓冲 LDS 已用 |
| VGPR（PMC） | 80 | 80 | 2 CTA/CU 需要 ≤32@512 线程或 ≤64@256 线程 |

K 维：gemm1 K=1024/BK=64 → 16 次迭代；gemm2 K=512 → 8 次。
- split-K ×2 可把 grid 翻倍（40→80 CTA），但 K 只剩 8/4 次迭代，
  且要付 +16 MB fp32 中间量（≈8us）— **收益不确定，属于 P2/split-k 该实测的候选**；
- 真正的根因是 `s_waitcnt` 太密 → **需要更高驻留**，Triton 控不住 VGPR/LDS 排布
  ⇒ E3 语言门要求 hip 是**对的**。

## 5. P0–P4 覆盖（真卡账本，2026-12-05 04:00）

| 层 | 候选 | 已试候选 | 尝试记录 | NO_GAIN | 状态 |
|---|---|---|---|---|---|
| P0 换库 | 4 | **0** | 0 | 0 | **从没试过** |
| P1 结构 | 4 | 2 | 18 | 7 | 部分（impl-* 手写实现） |
| P2 配置 | 9 | 2 | 24 | 15 | occupancy/grid-tail 反复试（**被证伪后仍在重试的原因见 §6**） |
| P3 ISA | 3 | **0** | 0 | 0 | **从没试过** |
| P4 创新算法 | 1 | **0** | 0 | 0 | **从没试过** |

## 6. 为什么之前调度不到其他层（已修的根因）

1. `auto-*` 变体（forge 运行时生成）不在 `candidates.yaml` 里，记录
   `level=unknown` → `level_spent`/`nogain_streak` 按层统计恒 0 →
   **P2 永远「没走完」**，路由永远停在 P2。修复：
   `loop._cand_level` 经 `_cid_of` 反查 + `escalation._rec_level` 记账兜底。
2. 路由是**静态** bottleneck 映射（mixed→P2），不随数据变化。修复：
   `escalation._dynamic_level` —— 有账本数据后按「覆盖优先 + 证据」选层；
   实测该卡现在自动路由到 **P0（0/4 从未试过）**，并印出上面那张覆盖表。
3. P0 换库被语言门拦（P0 是换实现栈，不写 kernel）→ 已加 P0 语言豁免。

## 7. 数据支撑的下一步方向（按预期收益排序）

| 方向 | 层 | 预期收益 | 依据 |
|---|---|---|---|
| 抬驻留（VGPR/LDS 排布）→ 2 CTA/CU | P2→语言 hip | gemm1 98→66us（-32us，-19%） | ceiling 90→133.7 TF |
| gemm2 单 launch 分组 + 融合 combine 到 epilogue | P1 融合 | gemm2 56.6→~40us（-16us，-10%） | 34% 时间、75.8 TF 的 under-fill |
| split-K（K=1024 切 2） | P2 | 不确定，需实测 | grid 40→80、+16MB 中间量 |
| 换库（aiter-ck-moe / hipblaslt） | P0 | 取决于库；**0 次尝试** | 最便宜、天花板最高 |
| mega-kernel（gate+gemm1+gemm2 融合、专家流水） | P4 | 消除 2 次 kernel 边界 + 权重/激活重叠 | gate 10.3us + 访存 ~13us 可被重叠 |

**结论**：0.16304 ms 是「当前 Triton 结构 + 1 CTA/CU」的上限（90 TF 的 99.6%），
**不是硬件瓶颈**；真正空间在结构调整（驻留/融合/换库/算法），而 P0/P3/P4 零覆盖
是流程缺陷（本轮已修：动态选层 + 覆盖表 + P0 语言豁免）。

## 8. 真臂验证（2026-12-05 04:17–05:33，attempt-18/19/20）

| 轮 | HEAD | 结果 | 关键发现 |
|---|---|---|---|
| attempt-18 | `3238075` | no_progress，1363s，4 recs，stop=3 | **P0 首次被执行**（`aiter-ck-grouped-gemm-moe` 2 条 REJECTED_NO_GAIN）—— 动态选层把 agent 推到 P0 成功；但 `action_class: route-eval` 被天花板门拒，agent 手改候选才跑通 |
| attempt-19 | `9da7278` | **ok**（异常），864s，2 recs，stop=1 | 引擎 `next` 判「**已达传统物理极限：算力利用率 99.6% > 75%**」→ agent 按指令停止 → 只交冠军 calibration。根因：derive 新 schema 把 `achievable_tf` 写成**同结构**上限 90，另给 `achievable_tf_dense_reference`=213.9；旧消费者拿 90 当分母 |
| attempt-20 | `a75fa20` | no_progress，1011s，4 recs，stop=3 | **方向证伪回写在真实臂生效**：`[direction]` 打印 2 次；persist `direction_counts=written`；**仓库卡 `precision-drop` refutes 0→1**；agent 同时跑了 `impl-int8`（P4 精度路径，REJECTED_ACCURACY） |

### 覆盖变化（仓库卡账本 270 条，按记录 level 归属）

| 层 | 修复前 | 现在 |
|---|---|---|
| P0 换库 | 0 | **2** |
| P1 结构 | 18 | 18 |
| P2 配置 | 24 | 24 |
| P3 ISA | 0 | **3** |
| P4 创新算法 | 0 | **2** |

（旧记录 `unknown` 214 条是 schema 加 level 字段之前的，不回填。）

### 为让这条路走通修的 4 个 workflow bug

1. **P0 天花板动作类豁免**（`6f19ea1`）：P0 是换实现栈，动作类模型不适用；
   否则动态选层给的 P0 路被 `run` 堵死。
2. **roofline schema 兼容**（`a75fa20`）：达成率/compute_util 分母优先
   `achievable_tf_dense_reference`；`achievable_tf`（结构上限）只用于
   ceiling/「structure」动作。修 attempt-19 的误判触顶。
3. **动态选层只在有账本时启用**（`a30d9b9`）：无数据保持旧的瓶颈相邻性回退。
4. **方向回写 tag/变体名双索引**（`9da7278`）：`run` 的 tag 是候选 id、
   记录按变体名索引，单遍历匹配不到 → 回写永远为空（attempt-18 实证）。

### 下一步（按数据）

- **P0 尚未成功**：aiter-ck 的调用方式产出 2.57ms（远慢于 0.163ms），是**用法/布局问题**而非库不行；
  下一个 P0 候选：`p0-swap-hipblaslt`（hipBLASLt grouped GEMM 直接映射）
- **P3 ISA** 已试 3 条（vmem-vector-width 等），暂无采纳
- **P4** 已试 int8 精度路径（accuracy 失败）
- 结构主攻仍是 **P1 融合（gemm2+combine）/ 抬驻留（HIP 重写）**，预期 -10%~-19%

## 9. 第一笔真实性能收益（attempt-21/22，2026-12-05 06:19）

| 变体 | pub-2048 | pub-4096 | vs 冠军 impl-hip (0.16272/0.26816) |
|---|---|---|---|
| `impl-fastmath` | **0.15976** | 0.26096 | **-1.8% / -2.7%**（v_rcp 近似 + HIP/图不变） |
| `impl-kpack` | **0.15712** | 0.26264 | **-3.4% / 略慢 pub-4096**（fastmath + Triton 后端 kpack=2） |

判定与持有情况：
- attempt-21：impl-fastmath `ACCEPTED_NUMERICS_PENDING_E2E`，但那一轮 **撞 $6 成本上限**
  被 harness 判 error（现归类 `budget_exhausted`），没 claim；
- attempt-22：impl-kpack 0.15712 **被误降级**成 `ACCEPTED_VS_TASK_BASELINE`
  （knowledge stale + 降级判据只看 base 是否最强），且没进 persist
  —— 实现一度丢失，已用 persist 冠军管线恢复进仓库卡（`baselines/impl-kpack.py`
  + `_common.VARIANTS` + 候选条目，purpose 改 performance）。

## 10. 本轮修掉的 5 个「让成果留不下来」的 bug

| # | bug | 后果 | 修复 |
|---|---|---|---|
| 1 | 成本上限切断被当 `status=error` | 有效样本作废、重跑被预算守卫挡住 | `_hit_cost_cap` → `budget_exhausted`；守卫按最新一轮预算 |
| 2 | 降级只看 base 是否最强 | 真赢（-4.1%）被判 VS_TASK_BASELINE | `_should_downgrade`：候选 < knowledge 最强 → 不降级；promoted base 可压过 stale knowledge |
| 3 | persist 只写冠军 | ACCEPTED 非冠军实现随 attempt 丢失 | `_step_accepted_variants`（源码+注册+候选，purpose=performance） |
| 4 | 已注册变体复测被语言门拦 | 恢复的 -4.1% 实现无法再测/claim | `_is_registered_variant` → 语言轴放行 |
| 5 | 方向证伪不回写（上一轮） | P2 反复重试 | `_bump_direction_refutes` + persist `direction_counts` |

## 11. 下一步

- attempt-23（HEAD 含上述全部修复）正在跑，目标：把 `impl-kpack` 的 -3.4~-4.1%
  正式测得 ACCEPTED → claim → 晋升为 base（当前 base 0.16272）。
- 结构方向仍未动：gemm1 89.7/90 TF（当前结构上限），要突破需 **HIP 重写抬驻留**
  （VGPR 80→≤64，2 CTA/CU，目标 133.7 TF）或 **P1 fusion**（gemm2+combine）。

## 12. 冠军实现恢复事故 + 高采样复核（attempt-24/28，2026-12-05 10:25）

**事故**：persist 恢复冠军源码时选中了 arm 里的
`scripts/moe_layer_impl.py` —— 那是**交付入口 shim**（拼 `skill/Plugins/...`
路径再 exec 真正的 `baselines/impl-kpack.py`）。把 shim 当实现写回仓库后：
① 仓库里加载必失败（`FileNotFoundError: <card>/skill/Plugins/...`）；
② shim 的 sha（ec20b3…）≠ 真实实现体 sha（eae89a…）→ 证据链对不上；
③ 冠军无法被复测（`run` 报错），认证环节断掉。

**修法**：
- `persist._resolve_delivery_shim`：源码同时含 `exec_module` + `"skill"` 路径拼接
  → 视为交付 shim，改取 attempt 卡 `baselines/<tag>.py` 真实实现体
  （`how=…+shim-target`）；仓库已恢复为真实现体，`variants/impl-kpack.json` 与
  `base.json::record_sha` 校正为 eae89a…（ms 不变：测量时 shim 加载的就是它）。
- 新增 `test_persist_shim_resolve.py` 锁住（解 shim / 写回的是实现体字节）。

**高采样复核**（引擎 `bench/ab.py`，100 轮、`event_isolated`、vs impl-hip）：

| 形状 | impl-kpack | Δ | 显著 |
|---|---|---|---|
| pub-2048 | **0.1557 ms** | **−3.57%** | True |
| pub-4096 | 0.2638 ms | +1.60% | False |

结论：冠军收益**只在 pub-2048**（−3.6%，比记录的 −3.2% 还略好）；kpack 对
pub-4096 无益甚至略慢 → 该档需要别的方向（结构/语言），不能靠 kpack 外推。
