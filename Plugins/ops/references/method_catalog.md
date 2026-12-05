# 方法目录（method catalog）—— 按瓶颈轴组织的候选策略

> **来源**：借用自 [cuda-optimized-skill](https://github.com/yuguo-Jack/cuda-optimized-skill)
> `skills/hygon-hip-kernel-optimizer/references/optimization_catalog.md`（MIT，Copyright (c) 2026 aa24aa），
> 2026-12-02 搬运并按我们的语境改写。
> 机器可读版在 [`method_registry.json`](method_registry.json)（31 个方法 / 8 组耦合 / 5 个跳过码）。
>
> **它是什么**：按瓶颈轴（compute / memory / latency）组织的**候选方法库**，
> 每个方法带**触发指标**——从「我知道瓶颈在哪」走到「我知道该试什么」。
>
> **它不是什么**：不是兼容性清单，不是收益承诺，不是全集。
> 每条方法的 `evidence_scope` 都写着「candidate strategy; verify exact target/toolchain and workload;
> **not a compatibility or speedup promise**」。

---

## 一、怎么用（三步，别跳）

1. **先定热点**：`roofline.json` 的 `binding` + `gtep` → 知道卡在 compute / memory / latency 哪一轴
2. **查触发指标**：在 `method_registry.json` 里按 `axis` 过滤，
   看每条方法的 `trigger_metric` 和 `trigger_direction`（`low_is_bad` / `high_is_bad` / `manual`）
3. **一次只改一两个**（每轴 cap=2）：
   - 用 `candidates.yaml` 登记（带 `direction` + `expect` + `cost_account`）
   - 跑 `loop.py run`
   - 用 `isa_probe --method <id>` 验证「优化真的进指令了」
   - 用 `ablate` 归因

**四条硬纪律**（原文，照抄不改）：

> - 「标准局部调优脚本每轮 **1..3 项、每轴最多 2 项**，不为预算凑数。」
> - 「目录优先级**不要求**所有算子按顺序尝试。」
> - 「新结构无法用既有 ID 表达时**保留独立实验，不伪造方法 ID 或归因**。」
> - 「缺少证据记**未验证**。」

---

## 二、compute 轴（9 个方法）

| ID | 名称 | 触发指标 | 说明 |
|---|---|---|---|
| `compute.mmac_tensor_core` | HCU MMOP/MMAC 矩阵核利用 | `SQ_INSTS_MMOP` (low_is_bad) | 最终证明是 `v_mmac`/MMOP ISA |
| `compute.mixed_precision_fp8_bf8` | gfx938 FP8/BF8/TF32 混合精度 | `SQ_INSTS_VALU_F32` (high_is_bad) | 需容差允许 |
| `compute.launch_config_wave64` | launch 几何与目标 wave 宽度 | 手动（grid coverage + 占用率）| **累计 `SQ_WAVES` 不是驻留占用** |
| `compute.thread_coarsening` | 线程粗化 / 寄存器 tile | `SQ_BUSY_CYCLES` | 每线程多元素、固定循环展开 |
| `compute.register_pressure_control` | VGPR/SGPR 压力控制 | `VGPR\|SGPR\|OCCUPANCY` | 标量化局部数组、缩短 live range、调 `__launch_bounds__`、避免 spill |
| `compute.fast_math_intrinsics` | 快数学 / intrinsic 替换 | `SFU\|DIV\|SQRT\|TRANS` | **必须带显式容差** |
| `compute.inline_asm_builtin` | 内联汇编 / 底层逃生口 | `dccobjdump` | **只在高阶路径都失败后**，且最小目标编译探针通过 |
| `compute.ffma_density` | FFMA 密度与指令依赖 | — | 用 isolation experiment 确认瓶颈在数学 |
| `compute.reduced_precision` | 降精度 | — | 派生自 mixed_precision，需单独的容差论证 |

> **反作弊**（`unsupported_assumptions` 原文）：
> 「Do not assume AMD MFMA mnemonic names are sufficient Hygon tensorcore evidence.」
> 「Do not invent HCU builtin signatures from AMD names or spreadsheet rows without a source-backed call site.」


**补充（同为 compute 轴，来自同一注册表）**：

| ID | 名称 | 触发指标 | 说明 |
|---|---|---|---|
| `compute.shaobo_mx_low_precision` | 少伯 MX 低精度路径 | `source/ISA/resource/timeline review` (manual) | gfx946 instructions describe FP4/FP6 and scale-aware conversion/matrix |
| `compute.shaobo_wdra` | HCU producer/consumer VGPR allocation (legacy ID) | `source/ISA/resource/timeline review` (manual) | Legacy shaobo ID retained. The reviewed DCC s_set_vgpr_size declaratio |

## 三、memory 轴（12 个方法）

| ID | 名称 | 触发指标 | 说明 |
|---|---|---|---|
| `memory.coalesced_access` | 合并访存 | `TD_COALESCABLE_WAVEFRONT_sum` | 连续 wavefront lane；SoA 或热维连续布局 |
| `memory.vectorized_global_access` | 向量化 global load/store | `TCC_EA_RDREQ_sum` | 对齐 float2/float4 或打包访存 |
| `memory.aligned_layout_transform` | 对齐的布局变换 | — | 写入前做 layout 变换，避免非对齐 |
| `memory.lds_tiling` | LDS 分块 | — | **和 `memory.lds_bank_conflict` 耦合**（见下） |
| `memory.lds_bank_conflict` | LDS bank 冲突 | — | 与 `lds_tiling` 是同一处改动，别重复计数 |
| `memory.ds_read_matrix_layout` | DS 读矩阵布局 | — | **HCU MMAC 正确性依赖矩阵读/LDS 布局契约** |
| `memory.matrix_load_mls` | 矩阵加载 staging | — | **必须配正确的 `s_waitcnt`/`lgkmcnt` 调度** |
| `memory.ck_tile_named_pipeline` | CK Tile 命名流水线 | — | **CK Tile 可能已经实现了 MMAC，避免重复计数** |
| `memory.double_buffer` | 双缓冲 / 多级缓冲 | — | 打破 load→compute 串行 |
| `memory.async_copy` | cp.async / 异步拷贝 | — | **算术强度足够高时可能是净负面**，按 compute/load 比判断 |
| `memory.l2_persistence` | L2 持久化 | — | 热数据常驻 |
| `memory.smem_padding` | 共享内存 padding | — | 消 bank conflict 的常规手段 |


**补充（同为 memory 轴，来自同一注册表）**：

| ID | 名称 | 触发指标 | 说明 |
|---|---|---|---|
| `memory.global_to_lds_async` | Direct global-to-LDS / async buffer load | `VGPR|TCC_EA_RDREQ|dccobjdump` (manual) | CK Tile loader, buffer_load_* lds, or source-backed __builtin_amdgcn_r |
| `memory.cache_policy_glc_slc` | Cache policy / coherency modifiers | `CACHE|TCC|SYNC` (manual) | glc/slc flags in Hygon/AMD buffer/global memory operations when justif |
| `memory.epilogue_fusion` | Epilogue / post-op fusion | `KERNEL_LAUNCH|TCC_EA_WRREQ` (high_is_bad) | fuse bias/add/activation/quant/store transform into epilogue |
| `memory.shaobo_tls` | 少伯 Tensor Load/Store 描述符路径 | `source/ISA/resource/timeline review` (manual) | Read gfx946 tensor descriptor, im2col/layout and synchronization contr |

## 四、latency 轴（10 个方法）

| ID | 名称 | 触发指标 | 说明 |
|---|---|---|---|
| `latency.waitcnt_pipeline` | `s_waitcnt` 流水 | — | **和 `memory.matrix_load_mls` 耦合**；同一处 code delta 只计一次 |
| `latency.reduce_barrier` | 减少 barrier | — | 减少同步等待 |
| `latency.wavefront_shuffle_ds_bpermute` | wavefront shuffle / DS permute | `LDS\|BARRIER\|REDUCE` | `ds_permute_b32` / `ds_bpermute_b32` 或 HIP shuffle |
| `latency.ilp_unroll` | ILP / 循环展开 / 调度填充 | `STALL\|ISSUE\|LOOP` | 交错独立算术与地址计算 |
| `latency.persistent_scheduler` | persistent / work-queue 调度 | `SQ_WAVES` | **本卡的 MoE 已实测 +18.6% 慢，见卡内知识** |
| `latency.split_k_streamk` | Split-K / Stream-K | `SQ_WAVES\|CU_ACTIVITY` | **本卡 K=1024 太短，已三票否决** |
| `latency.salu_valu_phase_balance` | SALU/VALU 相位平衡 | `SALU\|VALU\|STALL` | 提升标量地址计算、预计算不变量、填空调度相位 |
| `latency.sqtt_stall_triage` | SQTT stall 分类 | `hipprof --sqtt` | `--sqtt-type stat_stall/stat_valu` |
| `latency.occupancy_tuning` | 占用率调优 | — | 资源限制 vs 并发不足要分开看 |
| `latency.warp_interleaving` | warp 交错 | — | 增加并发掩盖延迟 |

---


**补充（同为 latency 轴，来自同一注册表）**：

| ID | 名称 | 触发指标 | 说明 |
|---|---|---|---|
| `latency.shaobo_abarrier_ebarrier` | 少伯异步/扩展 barrier | `source/ISA/resource/timeline review` (manual) | Check arrive/wait, phase/transaction count, barrier identity and parti |
| `latency.hcu_ebarrier` | HCU Ebarrier wave-group synchronization | `source/ISA/timeline review` (manual) | Basic arrive/sync/count/slot declarations; gfx946 reduction variants a |

## 五、耦合方法（`coupled_methods`，8 组）—— **必须一起用，且只能计一次**

| 耦合组 | 为什么 |
|---|---|
| `compute.mmac_tensor_core` + `memory.ds_read_matrix_layout` | HCU MMAC 正确性依赖矩阵读/LDS 布局契约 |
| `compute.mmac_tensor_core` + `memory.matrix_load_mls` | 矩阵加载 staging 可能是同一次 feed-path 改动 |
| `compute.mmac_tensor_core` + `memory.ck_tile_named_pipeline` | CK Tile 可能已实现 MMAC，**避免重复计数** |
| `memory.matrix_load_mls` + `latency.waitcnt_pipeline` | MLS 必须配正确的 waitcnt 调度；**同一处 code delta 只计一次** |
| `memory.lds_tiling` + `memory.lds_bank_conflict` | bank-conflict 工作是 tiling 改动的一部分 |
| …（其余见 JSON） | |

**→ 这条直接防「归因重复计数」**：如果两个方法改的是同一行代码，`ablate` 不能把它们算成两份收益。

## 六、跳过原因枚举（`skip_reason_codes`）—— 为什么这轮没试某个方法

| 码 | 含义 |
|---|---|
| `already_selected` | 已选过，不重复 |
| `arch_incompatible` | 目标架构不兼容 |
| `feature_unavailable` | 所需特性不可用 |
| `skip_condition` | 方法自身的跳过条件成立 |
| `no_trigger` | 触发指标没命中（不该用） |

**→ 我们 `candidates.yaml` 的 `skipped_reason` 应该直接用这 5 个枚举**，
不要自由文本——自由文本没法统计「哪些方法在我们这儿从没被触发过」。

## 七、四条反作弊假设（`unsupported_assumptions`，原文）

1. 「**不要假定 AMD MFMA 助记符名就是 Hygon tensorcore 证据。**」
2. 「**不要在没有精确目标 wave 宽度审查的情况下套用 CUDA warp32 归约模式。**」
3. 「**不要只信 `__has_builtin` 判断 HCU builtin 支持；编译一个源码可追溯的最小调用并检查最终 ISA。**」
4. 「**不要从 AMD 名字或表格行里编造 HCU builtin 签名，除非有源码可追溯的调用点。**」

**这四条都是"看起来对但实际错"的陷阱，比方法本身值钱。**

---

## 八、我们自己的补充（不在借用范围内）

我们的卡上已经实测过的反例，写进方法说明里一起读：

| 方法 | 本卡实测 |
|---|---|
| `latency.persistent_scheduler` | **+18.6% 慢**（路线已删）|
| `latency.split_k_streamk` | **K=1024 太短，三票否决** |
| `compute.launch_config_wave64` | tile/stage/布局 6 组全负，极差 39.7% |
| `compute.register_pressure_control` | BK=32（LDS 32KB 理论可驻 2）实测反而慢 2.2% |

**→ 试之前先看这里；这四条是「已知死路」。**

---

## 九、引用

- 机器可读：[`method_registry.json`](method_registry.json)（31 方法 / 8 耦合组 / 5 跳过码 / 4 反作弊假设）
- 上游：<https://github.com/yuguo-Jack/cuda-optimized-skill>（MIT，Copyright (c) 2026 aa24aa）
- 我们的分析方法：[`../skills/op-roofline/SKILL.md`](../skills/op-roofline/SKILL.md)
- 我们的候选纪律：[`../skills/auto-iteration/references/candidates.md`](../skills/auto-iteration/references/candidates.md)
