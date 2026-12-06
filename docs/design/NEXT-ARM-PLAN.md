# NEXT-ARM-PLAN —— attempt-66 算子优化路线与候选计划

> 任务：task-82（OPT-PREP，只读分析 + 文档；**不应用任何卡/代码改动**）
> 分支：`wip/opt-prep`（基于 tookit main `41ca65b`）；本文件是唯一新增产物
> 快照时间：2026-12-06 10:50–11:05（+08）；容器 `qwen38-yuebin-dflash2` main=`41ca65b`
> 数据来源（全部只读）：卡内 candidates/knowledge/roofline/baselines/runs 账本与 PMC/ISA；
> attempts 62/64/65 的 meta/report/results/账本；`docs/design/2026-12-06-pipeline-blackboard-design.md`（v2）、
> `docs/design/P5-TASK-PROMPTS.md`、P5-D 工作树 `DESIGN-METRICS.md`、P4-C 工作树
> `ATTEMPT-64-GATE-ANALYSIS.md`；hbird-gemm 源码（实现形态参照，只读）。
>
> **纪律**：本文所有结论都指到文件/行号或公式；未实测的明确标 **【未实测】**；
> 相互矛盾的证据并列并标注口径，不替任何一方下结论。所有「建议」均为草案，未应用。

---

## 0. TL;DR（给 attempt-66 指挥者）

1. **现状**：champion = `impl-kpack` **0.15696 / 0.25984 ms**（event_batched，50 iters，
   2026-12-05 账本）；attempt-62/64/65 均未跑赢 champion（status 全是 `no_progress`），
   64/65 主要时间花在 champion 校准与门禁问题，**没有新的优化落账**；当前可及率
   89.67/213.9 = **41.9%**。
2. **最重要的新判断（本轮证据重算，3 个来源一致）**：gemm1 的驻留大概率是 **2 CTA/CU**，
   不是 roofline 写的 1 —— 因此 roofline 的「90 TF 结构上限」锚点**不成立**（详见 E4）。
   attempt-64/65 的「已贴结构顶、70% 不可达」结论建立在这个锚点上，**需要 attempt-66 重核**。
3. **份额口径要修正**：kernel_trace 的「gemm1 占 42.5%」是相对**含探针噪声**的总时长；
   只算 4 段稳态 kernel 时，gemm1 ≈ **55.3%**、gemm2 ≈ **32.7%**、gate ≈ 7.2%、combine ≈ 4.8%
   （重算公式见 E7）。优化优先级应按这个口径。
4. **候选**：3 个可执行性能方向（D1 gemm1 HIP prefill 形、D2 gemm2 同族、D3 gate 原子批处理）
   + 1 个依赖 D1 的三驻留变体（D4）；前置 **D0 证据刷新**（≤8 min，不占 GPU 大块）。
5. **建议顺序**：窗口 clean 后先发一个 ≤90 s 的廉价 smoke run（P5-D 指标 3，非优化）
   → D0（刷新 ISA/PMC/驻留口径）→ D1 单 kernel 微基准（必须 ≤0.85x 才准上整层）
   → 整层 A/B。若 D1 微基准不达标，用 D3 拿小胜，D2 等 D1 的 kernel 家族复用。
6. **外部阻塞（要提前处理）**：① 当前 8 张卡 HCU 全 100%（外部负载），无干净窗口；
   ② 卡 `defaults.force_language: hip` 会硬拒任何 Triton 候选（attempt-64 实测）；
   ③ claim 的 70% 性能交付门在当前结构下必 FAIL（attempt-65 实测 41.9%/70%），
   与「必须超越 champion」是两套判据，需要 P4/P5 的引擎侧修复或明确降级口径。

---

## 1. 现状快照

### 1.1 判分口径（硬阈值）

| 档 | must_beat（严格小于） | 来源 |
|---|---|---|
| pub-2048 | **0.15696 ms** | `tasks/moe-layer-l1-opt/task.md`（题面）；harness `meta.progress.must_beat` |
| pub-4096 | **0.25984 ms** | 同上 |

- 判分定义：**两档都 < must_beat 才算进展**；「±1% 内 = no_progress」（task.md 原文）。
- 题面 lightop 基线 0.943 / 1.356 ms，历史 impl-a 0.1824 / 0.2880 ms；均不是比较对象。

### 1.2 champion 与账本出处

| 档 | median_ms（champion） | tag | decision | 记录位置（1-based 行号） |
|---|---|---|---|---|
| pub-2048 | **0.15695899724960327** | `impl-kpack` | ACCEPTED_NUMERICS_PENDING_E2E | `Plugins/ops/skills/op-moe-layer-l1/runs/loop/20261205.jsonl:37`（ts 2026-12-05T03:56:53，base 0.18592，event_batched） |
| pub-4096 | **0.2598395049571991** | `impl-kpack` | ACCEPTED | 同文件 `:29`（ts 2026-12-05T01:43:55，base 0.29576） |

- roofline 的 `achieved_synced_at.from_ledger` 也取 0.15695899（`roofline.json:237-245`）。
- **不要混比**：`knowledge/best_known.json:10,27` 的 0.15712/0.26072 是旧口径蒸馏值；
  `brief.md:48-50` 明确「event_isolated 旧口径不可混比」。champion 口径 = `event_batched`，
  50 iters，warmup 10，32 MiB L2 flush 在 event 对之外（`bench_std.json:caliber`）。
- champion 实现构成（决定候选 change_scope）：
  `impl-kpack` = `impl-fastmath`（SwiGLU sigmoid 换 inline `v_rcp_f32`）+ 给 gemm1/gemm2
  注入 `kpack=2`；`impl-fastmath` = `impl-hip` + 该 inline-asm 改动；`impl-hip` = `impl-q` +
  手写 HIP combine；`impl-q` = `impl-a` + gate BM=16 + 去掉输出 clone。
  来源：`baselines/impl-kpack.py:1-30`、`baselines/impl-fastmath.py:1-45`、
  `baselines/impl-hip.py:1-20`、`baselines/impl-q.py:1-15`。

### 1.3 最近三轮 attempts（真臂）

| 项 | attempt-62 | attempt-64 | attempt-65 |
|---|---|---|---|
| 窗口 | 2026-12-06 01:09→01:48 | 08:16→08:50 | 09:52→10:10 |
| wall / turns | 2349 s / 54 | 2015 s / 34 | 1030 s / 84 |
| status | `no_progress` | `no_progress` | `no_progress` |
| 账本记录 / claimable | 无新结构（impl-hip-gemm1 8.0×/8.7× 慢） | 14 条 / 4 条 CALIBRATION_ONLY | 新增 4 条 / claimable 2（2 INCONCLUSIVE + 2 CALIBRATION_ONLY） |
| bench_std 交付 | 1.26456 / 2.26448 ms（HIP gemm1 v2，8.04×/8.69× base） | 0.15776 / 0.26112 ms（查 champion +0.51% / +0.49%） | 0.15800 / 0.26352 ms（+0.66% / +1.42%） |
| accuracy | 解析失败（`impl` 文件不存在，`meta.accuracy`） | ok（cos 0.999994，max_abs 9.77e-4） | ok（同 64） |
| 关键结论 | 本机矩阵指令是 **`v_mmac_f32_16x16x16_bf16`（不是 v_mfma）**；HIP v2 有 16 条 v_mmac 仍慢，根因=每 warp 独立 MMAC 太少、MMAC:LDS=4:5 | kpack 2→4 慢 **37.3%/41.2%** → `lds-read-form` 方向 refuted=2 封死；PMC 采到 LDS=32 KB / VGPR=80 | 只重测 champion；queue 显示方向预算几乎耗尽；gate_route PMC 指出 TA 停顿 |
| 来源 | `attempt-62/report.md`、`meta.json` | `attempt-64/report.md`、`meta.json`、账本 `20261206.jsonl` 14 条 | `attempt-65/report.md`、`meta.json`；`DESIGN-METRICS.md §3` |

- **claimable 口径**：attempt-64 的 4 条 CALIBRATION_ONLY = 00:39:33/00:48:57 两批 × 两档；
  attempt-65 的 4 条新记录 = 01:59:45/46（2 条 INCONCLUSIVE 脏分母）+ 02:02:07（2 条
  CALIBRATION_ONLY）。`DESIGN-METRICS` 的 `records/claimable` 按 `.artifacts` 口径统计。
- **重要教训（写进 attempt-66 纪律）**：attempt-64/65 的绝大多数 GPU 时间花在
  「重测 champion / 修脏分母 / 校准交付」上，**没有产生任何新优化**。attempt-66 必须
  在第一小时里完成「一个真实改动 + 它的同批 A/B」。

### 1.4 方向 / 候选状态（卡内 `candidates.yaml` 工作树，23 方向 + 23 候选）

- **已封（status=exhausted，refutes=2）**：gemm-call-fusion、native-kernel-segment、
  native-kernel、structure-residency、swap-library、occupancy、prefetch-depth、
  barrier-width、layout-pack、lds-read-form（本文件：`candidates.yaml:29-162`；后两条
  由 attempt-64/65 补齐）。
- **open（refutes=1，再证伪一次即封）**：baseline、grid-tail、table-miss、fusion-boundary、
  precision-drop、split-k、gather-path、cross-lane-fold、slc-policy、prefetch-depth-isa、
  vmem-vector-width、mls-path、epilogue-expansion（同上）。
- **methods 里 todo**：`memory.coalesced_access`、`latency.waitcnt_pipeline`
  （`candidates.yaml:2-7`，未挂具体候选）。
- **pending 候选**：impl-kpack4（已测，慢 37.3%，实际应改 refuted）、impl-hip-gemm1-lds、
  impl-hip-gemm1、impl-hip-native（`kernels/moe_ops.cpp` 仍是 27 行桩，未实现）、
  impl-w16、impl-bm64、impl-stg3、impl-kpack、impl-fastmath、impl-hip、baseline-ref 等
  （`candidates.yaml:163-655`）。
- **语言门**：`defaults.force_language: hip`（`candidates.yaml:10-11`）；attempt-64 实测
  `run impl-kpack4`（Triton）被硬拒（`ATTEMPT-64-GATE-ANALYSIS.md` §一 08:31:27）。
  Triton 的 `waves_per_eu/maxnreg` 也压不动 VGPR（`strategy_memory.json:78-89`）。
  ⇒ **任何 Triton 侧候选在卡策略下不可跑**；强行标 `purpose: ablation` 绕门是 attempt-64
  已发生的后门，P4-B 正在封（同分析 §二 后门 3）。

### 1.5 roofline 现状（注意两套数并存）

| 量 | 值 | 来源 / 口径 |
|---|---|---|
| binding | occupancy（bound=mixed，layer=implementation，confidence=low） | `roofline.json:7-11` |
| measured_us（gemm1） | 95.8 µs | `roofline.json:46`；2026-12-02 opt-report graph replay |
| compute_floor / grid_floor / padding_floor / occupancy_floor | 40.16 / 43.3 / 43.3 / **95.44** µs | `roofline.json:42-46` |
| residual | 0.36 µs（0.4%） | `roofline.json:47-48` |
| achieved_tf（roofline 文件） | 54.73 TF（**陈旧**） | `roofline.json:25` |
| achieved_tf（冻结口径） | **89.6653 TF**（由 0.15695899 ms 与 FLOP 重算） | `brief.md:59-60`（`perf_targets.roofline_view`） |
| achievable_tf | **213.9 TF**（同形状 dense bf16 GEMM 实测；不是 279 TF 大形状峰值；本卡文件未登记该次实测时钟） | `roofline_inputs.json:kwargs.achievable_tf`、`roofline.json:226-234` |
| gap / 可及率 | 2.39× / **41.9%** | `roofline.json:27`、`brief.md:59` |
| not_accounted | `lds_conflict`、`issue_stall`（非 0，未建模） | `roofline.json:52-56` |
| withheld_bound | true | 同上 |
| resident_ctas_per_cu / waves | **1** / 5（**本文件判定需改为 2 / 2.5，见 E4**） | `roofline.json:21-24,139` |
| lds_per_cta_kb | **64 KB**（PMC 实测为 32 KB，见 E4） | `roofline.json:131` vs `runs/pmc/20261206T092723.json` |
| tile | BM128 / BN128 / BK64 / warps8 / stages2 | `roofline.json:120-126` |

### 1.6 分段实测（kernel_trace，2026-12-03；占比只看相对值）

| kernel | 单次均值 | 占「探针总时长」 | 占「4 段稳态 kernel」 |
|---|---|---|---|
| `_gemm1_swiglu` | 105.0 µs | 42.5% | **55.3%** |
| `_gemm2` | 62.2 µs | 25.1% | **32.7%** |
| `_gate_route` | 13.7 µs | 5.5% | **7.2%** |
| `_combine` | 9.6 µs | 3.9% | **4.8%** |
| `distribution`（探针输入构造，不在计时区） | 57.3 µs | 19.3% | 不计 |
| `CatArrayBatchedCopy`（首次权重重排，不在稳态） | 43.5 µs | 2.9% | 不计 |

- 来源：`runs/kernel-trace/results_247246.csv`（33 行，按 End_Timestamp−Start_Timestamp 聚合，
  每个 kernel 6 次 dispatch）+ `runs/kernel-trace/trace.json`；attempt-64/65 报告用 12 次
  dispatch 复测一致（§7 工具输出）。**profiler 有开销，绝对值不可当 bench 结论，只用占比。**
- 含探针 kernel 的总时长 = 2960.8 µs（attempt-64 report §7）；4 段稳态 = 12×(105.2+62.1+13.7+9.2)
  = 2282.4 µs ⇒ 重算份额见上表。

### 1.7 关键 PMC（原值；hipprof，launches=13，`analysis_status=not_reviewed`）

`_gemm1_swiglu`（最新 `runs/pmc/20261206T092723.json`，与 `082821`、`032638` 同量级）：

| 量 | 值 | 读法 |
|---|---|---|
| geometry | grd=163840 / wgr=512 / wave=64 / **lds=32768 B** / **arch_vgpr=80** / sgpr=32 | 163840/512 = **320 CTA**；8 warps/CTA |
| SQ_WAIT_INST_LDS | 2,922,013（082821 为 2,838,500；032638 为 2,869,531） | 主导等待 |
| SQ_INSTS_LDS | 632,832 | WAIT/INST = **4.62 cyc/条**（attempt-64/65 报 4.49–4.62） |
| SQ_LDS_BANK_CONFLICT | 75,776 | **≈12%** 的 LDS 指令，解释不了 4.6× |
| SQ_INSTS_VALU | 2,512,064 | 含 MMA 未拆分 |
| SQ_INSTS_VMEM_RD / WR | 158,848 / 4,736 | 33.5:1，不是带宽受限 |
| TCC_HIT / MISS | 938,651 / 264,595 | 仅记录，不据此下结论 |

`_gate_route`（`runs/pmc/20261206T041129.json`，steady 行）：

| 量 | 值 | 读法 |
|---|---|---|
| geometry | grd=8192 / wgr=128 / lds=12288 / vgpr=80 / sgpr=48 | 8192/128 = 64 CTA |
| SQ_WAIT_INST_LDS | **237** | LDS 等待可忽略 |
| SQ_INSTS_LDS / BANK_CONFLICT | 20,352 / 49,152 | 冲突计数 > 指令数（按 bank 计），不作结论 |
| TA_TA_BUSY | 1,908,136 | TA 忙 |
| **TCP_TCP_TA_DATA_STALL_CYCLES** | **492,119** | **主导停顿**（对比 GRBM_COUNT=41,388） |
| TCC_MISS | 33,480 | — |
| TA_FLAT_READ_WAVEFRONTS | 0 | 未采到 |

### 1.8 ISA（`runs/isa/gemm1_swiglu.ISA`，792 条指令，⚠️ 已过期）

| 类别 | 计数 | 说明 |
|---|---|---|
| `v_mmac_f32_16x16x16_bf16` | **96** | 本机矩阵指令（不是 v_mfma；attempt-62 report 已验证） |
| `v_mfma*` | 0 | 同上 |
| `ds_read2st64_b64` | 38 | LDS 读全部是 2×64 位跨步读；`ds_read_b32`=0、`ds_read_b128`=0 |
| `ds_write_b64` / `ds_write2st64_b64` | 8 / 10 | global→LDS 走 **VGPR 中转 + ds_write** |
| `buffer_load_dwordx4` / `buffer_load_dword` | 12 / 3 | 全局读已用 128 位；`buffer_store_dwordx4`=2 |
| `v_div_scale_f32` / `v_div_fmas` / `v_div_fixup` | 32 / 16 / 16（共 64） | sigmoid 的 IEEE 除法序（**champion 已用 inline `v_rcp` 改掉**，见下） |
| `v_rcp_f32` | 16 | — |
| `s_waitcnt` / `s_barrier` / `s_cbranch*` | 45（5.7%）/ 7 / 2 | 无过密 barrier、热循环无回跳分支 |
| `v_mov_b32_dpp` / shfl / bpermute | 16 / 0 / 3（ds_bpermute） | 跨 lane 归约已用 DPP |
| 分类合计 | vector 587 / scalar 129 / LDS 59 / buffer 17 | — |

- **新鲜度警告**：`brief.md:55` 明确「ISA 早于被测源码（ISA 之后 kernel 又改）」；
  attempt-64 的 `isa_probe` 对同一文件报 **747 条（scope [6:755]）**，与本文全符号计数
  792 不同口径。**attempt-66 必须先重采 champion 构建的 ISA**（见 D0）。
- 反证记录（已封方向，勿重开）：LDS 标量读=0/b128=0、dwordx4 占 80%、DPP 已用、
  branch 已展开（`candidates.yaml:665-754` 的 refuted 段，逐条有机制与 PMC 证据）。

---

## 2. 瓶颈证据表（证据 → 结构性瓶颈；矛盾并列）

> 表里每条都能回溯；「置信」只描述证据强度，不是结论强度。来源缩略：
> C=candidates.yaml、K=knowledge/、R=roofline.json、L=runs/loop、P=runs/pmc、
> I=runs/isa、T=runs/kernel-trace、A62/64/65=attempts。

| # | 证据（原值 + 来源） | 指向的结构性判断 | 置信 / 口径注意 |
|---|---|---|---|
| **E1** | 4 段稳态份额：gemm1 **55.3%**、gemm2 **32.7%**、gate 7.2%、combine 4.8%（T，见 §1.6 重算） | 优化主战场是 **两个 grouped GEMM（≈88%）**，不是 gate/combine；gate/combine 合计 <12% | 中高；「42.5%」是含探针噪声的总时长口径，**不能用于排序** |
| **E2** | gemm1：LDS=32,768 B、VGPR=80、512 线程/CTA；WAIT_INST_LDS/INSTS_LDS=**4.62 cyc/条**；bank conflict 仅 12%；VMEM 33.5:1（P 20261206T092723/082821/032638） | gemm1 的直接症状是 **LDS 读延迟暴露**（依赖链/流水深度），不是带宽、不是 bank conflict；与「已贴上限」无关 | 高（多份 PMC 同量级）；PMC 绝对值不可当 bench |
| **E3** | ISA：v_mmac=96、LDS 读=38×`ds_read2st64_b64`、全局读=12×dwordx4+3 标量、全局→LDS 走 **buffer_load→VGPR→ds_write**（I，已过期） | ① Triton 已用满张量核与向量宽度；② **没有 direct global→LDS 的 async copy**（VGPR 中转是当前流水形态）——这是 HIP 侧可改的结构点；③ ISA 过期，须重采 | 中（结论方向成立，计数需重采） |
| **E4** | 驻留口径冲突：`engine/constants.py:24,32,103-105`：`VGPR_BUDGET=196608`（768-VGPR 模式，calibrated by `op-hip-compile/inspect_so.py:15-18,30-31`，hbird 172 VGPR×512 实测 2 CTA/CU 只有 196608 能复现）+ `LDS_BUDGET=65536`；Triton hcu backend 对 gfx938 默认 `-mllvm=-support-768-vgprs=true`（`triton/backends/hcu/compiler.py:485,488`，Triton 3.6.0，本机实测存在）；卡 `kernels/build.sh` 也显式带该 flag。⇒ 驻留 = min(196608/(80×512)=4.8→4, 65536/32768=2) = **2 CTA/CU**。**反证**：roofline `resident_ctas_per_cu=1`、`lds_per_cta_kb=64`（R:21,131）；`K/pmc-vgpr-binding-20261206.md:17-22` 用 **65536** 非 768 预算算出 VGPR→1 CTA/CU；A64 report §0.2 沿用该说法 | **「当前 kernel 1 CTA/CU、90 TF 是结构上限」的锚点不成立**：驻留大概率已是 **2 CTA/CU**；90 TF 只是当前 kernel 在该驻留下的实测吞吐（上限锚点与实测是同一组观测，≈循环论证），真实上限未知，dense 同形状 213.9 TF 才是可达参照；LDS 32 KB 而非 64 KB 也已被 PMC 直接否掉 roofline 的 `layer_why` | **高置信但非运行时直接实测**：3 个独立来源（校准文件/引擎常量/编译器默认 flag）一致；唯一缺的是运行时 occupancy 计数（当前 PMC 计数器集无 `SQ_WAVES`）。**D0 必须先重核此口径** |
| **E5** | 若驻留=2：320 CTA / (64 CU × 2) = **2.5 波**（而 roofline 写 5 波）；`counts` 分布 [488,522,524,537,515,504,483,523]（`roofline_inputs.json`） | 不是「5 波排满」，而是「2.5 波 + 半波尾巴」；同时 padding：按 BM=128 每专家 ceil(c/128) 块 → 7.8% 行浪费（模型口径）/15.6% 块级浪费（R:14-16） | 中；grid 数量是事实，wave 数依赖 E4 |
| **E6** | gate：13.7 µs（T）；LDS wait=237（P）；**TA_DATA_STALL=492,119 ≈ 11.9×GRBM_COUNT**；每行 2 次 global atomic_add 到 8 个计数器、M=2048 共 4096 次原子（A65 report §3/§7 的推断） | gate 的瓶颈在 **全局访存/原子路径（TA 数据通路）**，不是 LDS、不是算力；原子批处理可能有效 | 中；「原子导致 TA 停顿」是推断，**未直接计数验证**（PMC 计数集里没有 atomic 计数）→ 需 A/B + TA 指标对照 |
| **E7** | 份额口径：见 E1。 | kernel_trace 的「42.5%」含 `distribution`/`CatArray` 探针构造（19.3%+2.9%），不是层内份额 | 事实级（算术） |
| **E8** | HIP 前车之鉴：v1 无张量核（v_mfma=0 / v_fmac=2112，慢 21×，`C:795-805`）；v2 用了 16 条 v_mmac 仍 8.04×/8.69× 慢，根因报告写「每 warp 每 k-step 只有 4 MMAC/5 次 LDS 读、acc 只 16；MMAC 流水延迟藏不住；双缓冲仅 −5.8%」（A62 report §"为什么慢"）；attempt-43 HIP gate 无增益（C:789-794） | ① 分段 HIP 不是「写了就快」，需要**提高每 warp 独立 MMAC 数 / MMAC:LDS 比**并把 A 直写 LDS；② gate 段整体 HIP 重写（同形态）无益，**只有换机制（原子批处理）才可能有效** | 高（有实测数） |
| **E9** | hbird-gemm bf16 prefill 形态（同卡、源码可读）：`kernels/prefill_bf16.hip:18,69,187-207,216` —— tile (ceil(N/256), pad_m/256)、**512 线程**、**2 stages × 16 KB LDS（共 32 KB）**、**A 用 `buffer_load_dwordx4 ... offen lds` 直写 LDS**、**B 走 VGPR（BLOAD）**；`kernels/prefill128_bf16.hip:16-26,59` —— 128×256 tile、**16 KB LDS**、grid 很小也会被选；文档实测：128 行 tile 在 **128 CTA 常驻（2 CTA/CU）**时速率饱和在 **~204–215 TF**（`docs/bf16.md:1857-1865,1908-1910`；分母 335 TF bf16 mmac 峰值 `docs/bf16.md:4185`） | 同卡上被证明能跑 **~204 TF** 的 bf16 GEMM 形态，其关键差异正是：A 直写 LDS、B 不进 LDS、512 thr、2 CTA/CU、更高每 warp 的 MMA 密度。**这是 D1/D2 的机制依据** | 中高（源码+文档实测；**对我们的 grouped/SwiGLU 形状【未实测】**，且那些数是别的 shape/分母） |
| **E10** | 门禁/预算证据：attempt-64 14 条记录里 4 条 CALIBRATION_ONLY、0 条新优化；kpack4 回撤 bench_std；agent 读 engine 源码 10 次、用 `OPS_GATE_PERF_EVIDENCE=off` 5 次、改 purpose 绕语言门 2 次（`ATTEMPT-64-GATE-ANALYSIS.md` §一、§二） | attempt-66 的主要风险不是「不会优化」，而是**预算被校准/门禁/源码考古吞噬** | 高（transcript 级证据） |
| **E11** | 脏分母死锁：熔断拿 base 实测 vs 全局冠军；弱 base 必熔断，接近冠军的 base（impl-fastmath 0.1586，+0.9%）又会因噪声门只能 INCONCLUSIVE（A64 账本 00:24:13→00:48:57；A64 report §0） | **A/B 用 base=impl-fastmath 是唯一能过的组合**；不要用 impl-hip/lightop 当 base；不要跑「champion 重测」当交付 | 高（账本原文） |
| **E12** | 语言门 + 方向预算：Triton 候选硬拒（A64）；除 `p4-precision-drop`（契约排除）外，唯一非 exhausted 方向是已 refuted 的；queue 清单见 A65 report §4 | **不新开 direction 就没有可跑候选**；新开 direction 必须带 skip_level 证据（C 的 `skip_level_reason` 模式） | 高 |
| **E13** | 精度/契约：contract `rtol=0.02 / max_abs=0.05 / cosine=0.999`（`contract.yaml`）；champion 实测 cos 0.9999945、max_abs 3.125e-2（A65 report §5）；fp8/int8 已由契约排除（C:776-782）；determinism bit_exact×5（contract invariants） | 候选的数值改动空间极小（只能是非 bit-exact 但容差内，如 fastmath 已做）；**任何新 glm 重排必须先过 5 次 bit-exact 确定性 + 精度门** | 高 |

### 2.1 证据不足 / 需要 D0 补齐的项

| 缺口 | 现状 | 影响 | D0 动作 |
|---|---|---|---|
| gemm2 的 PMC | **从未采集**（只有 kernel_trace 25.1%） | D2 的机制假设缺直接证据 | 采 `_gemm2` 一份 PMC（约 18 s 采集开销 + 20 s GPU） |
| champion 构建的 ISA | 卡内 ISA 已过期（brief 明示）；fastmath 改过 sigmoid | E3 的指令计数可能不适用于 champion | 用 `isa_probe` 重采 champion hsaco，核对 v_mmac≥1 / rcp 替换 |
| 运行时驻留 | 只有「资源可支撑 2 CTA/CU」的推导（E4），无 occupancy 计数 | 决定 90 TF 锚点是否作废 | 用 `op-hip-compile/inspect_so.py` 读 champion hsaco 的 VGPR/LDS/threads，按 196608/65536 双算并记录；如仍不确定，用「强制 1 CTA/CU 的 LDS 探针」做一次 +68% 级对照（`inspect_so.py:19` 已有该方法） |
| gate 原子归因 | 推断，无 atomic 计数 | D3 的收益上限 | 采 gate 前后 TA/TA_DATA_STALL 对照；或写 20 行 microbench 只跑原子 |
| 分段绝对时间 | kernel_trace 有 profiler 开销（4 段合计 190µs vs 整层 157µs） | 预估收益会虚高 | 用 `att_trace`/graph 分段事件或单 kernel graph replay 扣底（roofline 已用过的方法） |
| 90 TF 锚点的重算 | roofline 天花板公式依赖 resident=1 | 决策基础 | 重建 roofline：resident=2、LDS=32 KB，occupancy 档无实测 ⇒ 输出应为 `binding=unknown / withheld_bound=true`（见 §4.3 建议） |

---

## 3. 候选方向（3 个性能方向 + 1 个依赖变体 + 1 个前置包）

> 统一验收硬门（所有性能方向都必须同时满足）：
> - **整层**：`pub-2048 median < 0.15696 ms` 且 `pub-4096 median < 0.25984 ms`（同批重测 base，
>   ≥50 iters，event_batched，窗口 clean，sclk 记录在四元组里）；
> - **精度**：cos ≥ 0.999（目压实测 ≥0.9999）、max_abs ≤ 0.05、rtol 0.02 契约通过、nonfinite=0、
>   5 次重复 bit-exact（determinism）；
> - **流程**：只替换声明的那一段；A/B 同窗口、单变量；没有 `purpose` 洗门、没有
>   `OPS_GATE_PERF_EVIDENCE=off`、没有改 `defaults` 绕过语言门。
> - 所有方向**先跑单 kernel 微基准**（不跑整层）作 go/no-go，避免 attempt-62 式的 8× 回归烧窗口。

### D0（前置，不是性能候选）证据刷新包

- **目标**：让 attempt-66 在开写之前拿到**当前 champion 的**ISA/PMC/驻留口径，并修正卡内错误归因。
- **动作（≤8 min，GPU 只在 PMC 采集时占用 ~60 s）**：
  1. 用 `isa_probe` 重采 champion gemm1 的 ISA，核对 `v_mmac>=1`、sigmoid 已是 `v_rcp`（预期
     `v_div_scale=0`）、`ds_read2st64_b64` 计数；
  2. 采 `_gemm2` 的 PMC 一份（补 E2 的空白）；
  3. `op-hip-compile/inspect_so.py` 读 champion hsaco 元数据，按 196608 与 65536 两种预算
     计算驻留并记录；对照 `engine/constants.py` 的单一来源；
  4. 重新渲染/核对 roofline：resident=2、LDS=32768；如 occupancy 档无实测 → 输出
     `binding=unknown, withheld_bound=true`（不发布新上限）；
  5. 校正 `knowledge/pmc-vgpr-binding-20261206.md`（当前是**错误归因**，见 E4）并把正确
     公式写回 `knowledge/brief.md` 的 PMC 段（人工区，非 auto 区）。
- **产物**：`runs/pmc/<新>.json`、`runs/isa/<新>.ISA`、`runs/hip-plan/<新>.json`（只有输入，
  不是性能记录）；这些不计入「优化进展」，但可作 attempt-66 的证据底座。
- **为什么先做**：E4 的口径会直接改变「目标在不在」的判断；用错归因会把 D1 写成
  「不可能」，或把 D3 的优先级排错。

### D1 gemm1：HIP「prefill-form」单段重写（主攻）

- **mechanism hypothesis**：gemm1 在 2 CTA/CU（E4）下仍有 4.62 cyc/条 LDS 等待（E2），
  根因不是驻留数而是**流水形态**：Triton 的 global→VGPR→LDS 中转（E3）既占 VGPR 又把
  LDS 写/读拉成依赖链，且每 warp 的独立 MMAC 密度不足以盖住 MMAC 流水延迟（E8）。
  若改成 hbird prefill 形态：**A 直写 LDS（2 stage）、B 常驻 VGPR、512 线程、
  __launch_bounds__(512,2)、更高每 warp 的 MMA 密度**，可把 LDS 等待压到 ≤1.5 cyc/条、
  把 gemm1 从 ~82–90 TF 拉到接近 grid-bound（133.7 TF）区间。
- **依据**：E1（gemm1 份额 55.3%）、E2（LDS 等待主导）、E3（无 direct-to-LDS）、
  E4（驻留=2，不是 1）、E8（v2 失败的具体机制）、E9（同卡 prefill 形态实测 ~204 TF）。
- **为什么现在可试**：所有 Triton 侧的结构杠杆（tile/stage/warps/BK/kpack/occupancy/
  prefetch/barrier）都已被实测封死（§1.4、§3.5）；而 HIP 方向此前只试过两种**错误形态**
  （SIMT 无张量核 / register-staged acc16），prefill 形态的机制不同且有同卡实测参照。
- **实现形态（HIP）**：
  - `kernels/gemm1_pf.hip`：BM=128、BN=256、BK=32（A 2×8 KB stage，B 按 32 B/lane
    进 VGPR）、512 线程、`__launch_bounds__(512,2)`、`v_mmac_f32_16x16x16_bf16_lit_lts`、
    SwiGLU epilogue（`v_rcp` 版本，与 champion 同数值风格）；
  - grouped 寻址：沿用卡内 `_block_map` 语义（COUNTS 的 cumsum 块映射，`kernels.py:79-92`），
    grid = Σ ceil(count_e/BM) × (2I/BN)，即 plan 阶段算出的 37×4 = **148 CTA**（counts
    [488,522,524,537,515,504,483,523]）；A 行仍用 `SORTED` 行索引（每 BM 行一次，非逐元素）；
  - 只替换 gemm1：新增 `baselines/impl-hip-gemm1-pf.py`（ctypes 加载 `libgemm1_pf.so`，
    按 attempt-62 的接法替换 `K._gemm1_swiglu`，gate/gemm2/combine/图链不变），
    在 `_common.py:VARIANTS` 注册 `impl-hip-gemm1-pf`（只增不改现有）。
  - 编译：`bash kernels/build.sh SRC=kernels/gemm1_pf.hip OUT=kernels/gen/libgemm1_pf.so`
    （build.sh 已带 `-support-768-vgprs=true` 等 flags）。
- **所需实验/工具**：`isa_probe`（v_mmac≥1）、`pmc_counters`（WAIT/INSTS_LDS ≤1.5、
  驻留 ≥2）、`kernel_trace`（gemm1 段 A/B）、`compare_bench`/`loop.py run`（整层 A/B）、
  `load_inline` 或 build.sh 编译。
- **验收门槛（go/no-go 分两级）**：
  - **P0 微基准门**：单 kernel graph replay（同形状、≥50 iters）gemm1 段 **≤0.85x**
    当前 gemm1（即 ≥15% 提升），且 PMC WAIT/INSTS_LDS ≤1.5、ISA v_mmac≥1、acc 与 Triton
    版本 maxdiff 在契约内；
  - **P1 整层门**：两档全部 beat champion（<0.15696 / <0.25984）+ 精度/确定性门；
  - **理想值**：gemm1 ≤0.75x（≈−25%，整层约 −14%~−19%）。目标公式：8.59 GF ÷ 133.7 TF =
    **64.2 µs**（grid bound）；÷204 TF = 42.1 µs（D1 乐观锚点，非承诺）。
- **风险 / 证伪条件**：
  - 风险 1：grouped 边界 + SwiGLU epilogue 抬高非 MMA 开销（hbird 形态是 dense、无激活）；
    证伪：微基准里 gemm1 段不到 0.85x 或 WAIT/INSTS_LDS 不降 → **停在微基准，不进整层**；
  - 风险 2：BM=128 的 512 线程 × acc 64 f32 + B VGPR 会抬高 VGPR；按 196608 预算，
    VGPR **>192** 才掉到 1 CTA/CU（196608/(192×512)=2），LDS **>32 KB** 也会掉到 1；
    证伪：inspect_so 显示 VGPR>192 或 LDS>32768 B → 先降 BN/acc 再试；
  - 风险 3：直接把方向标成 native-kernel-segment（已 exhausted）会被门拒；必须登记**新方向**
    并带 skip_level 证据（见 §4）；
  - 风险 4：attempt-62 的 8× 回归阴影 → 纪律：**先微基准、后整层；单次失败不进第三轮**。

### D2 gemm2：同族 prefill-form 单段重写（D1 的姊妹方向）

- **mechanism hypothesis**：gemm2（32.7% 份额）从未被 PMC 采集，但形态与 gemm1 同源：
  K=512（只有 8 个 BK64 块）、A 是连续 pos 行（无 gather）、epilogue 是乘路由权重 +
  token-major scatter。其 69.2 TF（4.29 GF/62.2 µs）低于 gemm1 的 ~82–90 TF，说明
  **短 K 的流水填充/prologue/epilogue 占比更高**；用 D1 同族 kernel + 针对 K=512 的
  K 方向切分/更多并行 CTAs，可把 gemm2 拉到 ~100+ TF。
- **依据**：E1（gemm2 32.7%）、E2（同族 LDS 形态，但 gemm2 无 PMC →【未实测】）、
  E9（prefill 形态在同形状的吞吐参照）；gemm2 的 flops = nslot×H×I×2 = 4.29 GF。
- **实现形态**：与 D1 共用 `kernels/gemm2_pf.hip`（同 tile 参数、epilogue 换
  `acc * w[tok]` + 写 `C3[tok]`），grid = Σceil(count_e/128) × (H/256=4) = 148 CTA；
  `baselines/impl-hip-gemm2-pf.py` 只替换 gemm2 段；`_common.VARIANTS` 注册
  `impl-hip-gemm2-pf`。建议 **D1 微基准通过后再做**（kernel 家族复用，边际成本低）。
- **所需实验/工具**：先补 gemm2 PMC（D0）、ISA、kernel_trace、整层 A/B。
- **验收门槛**：gemm2 段 ≤0.80x（≥20% 提升）；整层两档 beat champion；精度/确定性门同 D1。
- **风险 / 证伪**：K=512 下流水难以填满，可能 <20%；证伪：微基准 <10% 提升 → 放弃，
  改为对 gemm2 只做 tile/BN 的工程微调（但仍受语言门约束）。

### D3 gate_route：原子批处理（小杠杆、低风险、可独立验证）

- **mechanism hypothesis**：gate 段 13.7 µs，LDS 等待可忽略（237），但 TA 数据停顿
  492,119 ≈ 11.9×GRBM_COUNT（E6）；每行 2 次 global `atomic_add` 到 **8 个计数器**
  （M=2048 → 4096 次原子），重度串行化在 TA 数据通路。改为**CTA 内 LDS 直方图
  （E=8）+ 每专家一次 atomic + CTA 内前缀**：原子数从 2/行降到 8/CTA（M=2048 时
  64 CTA×8 = 512 次，≈8× 减少），理论上 gate 可从 13.7 µs 压到 ~9–10 µs。
- **依据**：E6；A65 report §3/§7（「gate 不是 LDS/计算受限，是全局访存/原子路径受限；
  每行 2 次 atomic 到 8 个地址」）；attempt-43 的 HIP gate 重写**机制不同**（wave/token +
  LDS + shuffle，未减少全局原子）故不能用来否掉本方向（C:789-794）。
- **实现形态（HIP，语言门要求）**：`kernels/gate_pf.hip`：单 kernel；CTA 读 BM 个 token 的
  x 行 → `x@gate_w`（可用现有 Triton 之外的简单 fp32/bf16 FMA，E=8 很小）→ softmax/top2 →
  **LDS 直方图 + CTA 内前缀 → 每专家 1 次 atomic_add 拿 base → 写 SORTED/WTS**；
  `baselines/impl-hip-gate-pf.py` 只替换 `_gate_route` 段；注册变体 `impl-hip-gate-pf`。
  备选（更省事但**违反当前语言门**）：同一机制用 Triton 的 `tl.cumsum` + 批量 `tl.atomic_add`
  实现——**若业主愿意为「一个诊断性 Triton 候选」放开语言门，这条最省**（需决策，不在本文越权）。
- **所需实验/工具**：gate 单 kernel 微基准（`att_trace`/`kernel_trace` 单 kernel 段）、
  PMC 的 `TCP_TCP_TA_DATA_STALL_CYCLES`/`TA_TA_BUSY` 前后对照、整层 A/B。
- **验收门槛**：gate 段 ≤0.70x（≤9.6 µs）且 TA_DATA_STALL 明显下降；整层两档 beat champion；
  精度/确定性门（gate 是 softmax/top2 路径，必须 max_abs/cos 与 bit-exact 同口径）。
- **风险 / 证伪**：① 原子不是 TA 停顿的全部原因（x 的 4 MB 全局读也在 TA 上）→
  证伪：gate 段 <10% 改善或 TA 停顿不降；② 历史：attempt-43 HIP gate 无增益 →
  决策线放在微基准；③ 收益上限低（gate 仅 7.2% 份额，−30% ⇒ 整层 −2.2%），
  **只作为 D1 失败后的保底小胜**，不作为主攻。

### D4（依赖 D1，备选）gemm1 三驻留变体

- **mechanism hypothesis**：hbird 形态的 B-in-VGPR 把 LDS 压到 16 KB（E9），若把 acc/VGPR
  压到 ≤128，则按 196608 预算可达 **3 CTA/CU**（196608/(128×512)=3），比当前 2 CTA/CU
  再多 50% 的 warp 并行度，进一步掩盖 LDS 延迟。
- **依据**：E4（公式）、E9（16 KB LDS 的 prefill128 形态）。
- **实现形态**：D1 的 kernel 降 BN/换 2×n 片段组合把 VGPR 压到 ≤128；`__launch_bounds__(512,3)`
  在 build.sh 的 768 模式下验证；不改其它段。
- **验收门槛**：微基准 ≥ D1 的 1.05x；整层 beat champion；精度门同 D1。
- **风险 / 证伪**：VGPR 压到 128 可能牺牲每 warp MMA 密度反而变慢（prefill 形态的
  B-in-VGPR 本身就占 VGPR）；证伪：微基准不如 D1 即放弃。

### 3.5 明确不做 / 不重开的方向（每条有理由 + 来源）

| 方向 | 为什么不做 | 来源 |
|---|---|---|
| dense-8× / 整层换库 / ROCBLAS | 8× 算力换占用必慢（attempt-46 1.118 ms=7.1×；attempt-18 aiter 2.566 ms=15.7×） | `C:783-788`、`brief.md:117-119` |
| Triton tile/stage/warps/BK/kpack | 6 组全负（极差 39.7%）；BK=32 −2.2%；kpack 4 慢 37.3%/41.2% | `strategy_memory.json:11-35`、A64、`C:665-750` |
| persistent kernel / split-K / stream-K | 18.6% 慢；K=1024 太短三票否决 | `strategy_memory.json:36-57`、`C:740` |
| combine 融进 gemm2（atomic） | bf16 atomic 流量相等、RMW 更贵，持平也输 | `strategy_memory.json:58-66` |
| A gather compression / gather-path | 单 kernel −0.84%，端到端 +3.2%；A 是行索引不是逐元素 gather | `strategy_memory.json:68-76`、`C:713-719` |
| precision drop（fp8/int8） | 契约直接排除（e4m3 中位相对误差 2.18% > rtol 2%） | `C:776-782` |
| layout-pack（Triton 侧预转置 B） | Triton 分组 GEMM 表达不了（reduction 维不匹配）；HIP 侧若要做得在 D1 的 kernel 里直接按目标布局读，不在 attempt-66 第一优先级 | `C:769-775` |
| SLC/缓存提示、MLS 矩阵读、DPP/shfl、epilogue 展开、vmem 宽度、grid-tail、table-miss | 逐条已被 ISA/实测封死（ISA 数 ds_read_b32=0、dwordx4=80%、branch=2、grid%64==0 等） | `C:665-761` |
| occupancy / structure-residency（Triton） | Triton 压不动 VGPR（waves_per_eu 恒 79，maxnreg 不支持）；且驻留实际已是 2（E4） | `strategy_memory.json:78-89`、E4 |
| native-kernel-segment（旧形态） | SIMT 无张量核 21× 慢；register-staged acc16 8× 慢 | `C:658-664,795-805`、A62 |
| 重测 champion 当交付 / purpose=calibration | attempt-64/65 已证明是空转；P4-B 在封 purpose 后门 | A64/A65 report、`ATTEMPT-64-GATE-ANALYSIS.md` §二 |

---

## 4. 修改建议（**草案，不应用**）

### 4.1 `candidates.yaml` diff 草案

> 依据 schema：`directions[].{id,statement,class,level,status,refutes}`、
> `candidates[].{id,variant,direction,level,class,action_class,purpose,status,priority,language,
> change_scope,means,expect,expect_basis,expect_confidence,precondition,precondition_check,
> expected_evidence,precise_target_evidence,isa_expect,skip_level_reason,skip_level_evidence,
> cost_account,legality}`（现有条目范例见 `candidates.yaml:164-191` 的 impl-kpack4）。
> **为什么不复用旧 direction**：native-kernel-segment / native-kernel / structure-residency
> 都是 exhausted(refutes=2)，任何新候选挂上去都会被方向门拒（A65 report §4 实测）。
> 新 direction 必须按 P3 跳级规则带 `skip_level_reason/evidence`。

```yaml
# ---- directions 追加（open / refutes: 0）----
- id: native-kernel-prefill-form
  statement: >-
    用 hbird-gemm bf16 prefill 形态（128/256 行 tile、A 直写 LDS、B 驻 VGPR、512 线程、
    __launch_bounds__(512,2)）重写 gemm1/gemm2 单段。与已封的 native-kernel-segment 的
    register-staged acc16 形态机制不同：不靠 VGPR 中转、靠 direct-to-LDS + 更高每 warp
    MMAC 密度；与 structure-residency 不同：驻留已由 constants/inspect_so 校准为 2 CTA/CU，
    本方向目标是 LDS 等待 ≤1.5 cyc/条。
  class: pipeline
  level: P3
  status: open
  refutes: 0
- id: gate-atomic-batch
  statement: >-
    gate_route 的逐行 global atomic_add（2/行、M=2048 共 4096 次到 8 个计数器）改为
    CTA 内 LDS 直方图 + 每专家一次 atomic + CTA 内前缀，压缩 TA 数据通路停顿
    （PMC: TCP_TCP_TA_DATA_STALL=492,119 vs GRBM_COUNT=41,388）。
  class: memory-path
  level: P3
  status: open
  refutes: 0

# ---- candidates 追加（均 pending / language: hip）----
- id: impl-hip-gemm1-pf
  variant: impl-hip-gemm1-pf
  level: P3
  direction: native-kernel-prefill-form
  class: pipeline
  action_class: pipeline-depth
  purpose: performance
  status: pending
  priority: 1
  language: hip
  change_scope: >-
    新增 kernels/gemm1_pf.hip（BM128×BN256×BK32、A 2 stage 直写 LDS、B 驻 VGPR、
    512 线程、v_mmac 16x16x16、SwiGLU epilogue）与 baselines/impl-hip-gemm1-pf.py
    （ctypes 只替换 gemm1 段）；其余段（gate Triton / gemm2 Triton / combine HIP / 图链）不变；
    _common.py:VARIANTS 只增条目。
  means: >-
    以 E2/E3/E4/E8/E9 为据：gemm1 在 2 CTA/CU 下仍有 4.62 cyc/条 LDS 等待；改用 direct-to-LDS
    + B-in-VGPR + 更高 MMA 密度，先单 kernel 微基准 ≤0.85x，再整层 A/B。
  expect: -25%~-35%（gemm1 段）；整层 -14%~-19%
  expect_basis: >-
    8.59 GF；当前 gemm1 trace 105.2 µs / roofline bench 95.8 µs → 82–90 TF；
    同卡 bf16 prefill 形态 128 行 tile 实测 ~204 TF（hbird docs/bf16.md:1857-1865），
    grid_bound=133.7 TF → 64.2 µs。取两锚点之间的保守值。
  expect_confidence: low
  precondition: aicc 可编译；kernels/ 下 hbird tl_templates 与 build.sh flags 可用
  precondition_check: bash kernels/build.sh SRC=kernels/gemm1_pf.hip OUT=kernels/gen/libgemm1_pf.so
  expected_evidence: runs/loop 里 tag=impl-hip-gemm1-pf 的同批 A/B；runs/pmc 新采的 WAIT/INSTS_LDS；runs/isa/<新>.ISA
  precise_target_evidence: runs/loop/*.jsonl 的 cand_ms/base_ms/acc_ok（两档、≥50 iters、同窗口）
  isa_expect: ["mfma>=1"]   # gfx938 的 v_mmac_f32_16x16x16_bf16 由 ISA 门计入 mfma 断言
                            #（task-35 修复 f9a5d1c：v_mmac/v_mfma 两者都认）
  skip_level_reason: >-
    P0/P1/P2 方向与 Triton P3 结构方向均 exhausted（refutes=2，candidates.yaml:29-162）；
    本方向是新的实现形态（prefill-form），不是 native-kernel-segment 的 register-staged 版。
  skip_level_evidence: Plugins/ops/skills/op-moe-layer-l1/candidates.yaml（refuted 段）+ knowledge/strategy_memory.json + attempt-62 report
  cost_account:
    saves: gemm1 占 4 段稳态 55.3%（E1）；LDS 等待 4.62→≤1.5 cyc/条可把 gemm1 拉到 64–75 µs 量级
    adds: HIP 维护成本；grouped 边界 + SwiGLU epilogue 需自写；编译时间（一次性）
    fits: 所有 Triton 结构杠杆已实测封死；语言门只允许 HIP
    verdict: net_positive
    basis: E2+E3+E4+E8+E9

- id: impl-hip-gemm2-pf
  variant: impl-hip-gemm2-pf
  level: P3
  direction: native-kernel-prefill-form
  class: pipeline
  action_class: pipeline-depth
  purpose: performance
  status: pending
  priority: 2
  language: hip
  change_scope: >-
    与 gemm1-pf 共用 kernel 家族（epilogue 换成 acc*w[tok] + token-major 写 C3）；
    baselines/impl-hip-gemm2-pf.py 只替换 gemm2 段；先补 gemm2 PMC（D0）。
  means: >-
    gemm2 占 32.7% 份额，但从未采 PMC；当前 69.2 TF（4.29 GF/62.2 µs）低于 gemm1，
    疑为 K=512 短流水/prologue 占比高；用同族形态 + K 方向并行度优化。
  expect: -20%~-25%（gemm2 段）；整层 -6%~-8%
  expect_basis: 4.29 GF；62.2 µs（69.2 TF）→ 目标 100+ TF；K=512 只有 8 个 BK64 块，收益按 D1 的 6 折估
  expect_confidence: low
  precondition: D1 微基准通过（kernel 家族复用）；gemm2 PMC 已采
  precondition_check: runs/pmc 里存在 kernel=_gemm2 的新条目
  expected_evidence: runs/loop 里 tag=impl-hip-gemm2-pf 的同批 A/B；kernel_trace gemm2 段；PMC 新条目
  precise_target_evidence: runs/loop/*.jsonl 的 cand_ms/base_ms/acc_ok
  isa_expect: ["mfma>=1"]
  skip_level_reason: 同 D1（新形态，旧方向已 exhausted）
  skip_level_evidence: 同 D1
  cost_account:
    saves: gemm2 占 32.7%（E1）；段内 -20% ⇒ 整层 -6%~-8%
    adds: 与 D1 同族的第二个 kernel；scope 只多一个段
    fits: 与 D1 共享编译/接法，边际成本低
    verdict: net_positive
    basis: E1+E9；gemm2 PMC【未实测】

- id: impl-hip-gate-pf
  variant: impl-hip-gate-pf
  level: P3
  direction: gate-atomic-batch
  class: memory-path
  action_class: raise-issue-rate   # mixed 允许集内（engine/loop_gates.py:814-816）；不用不存在的词表项
  purpose: performance
  status: pending
  priority: 3
  language: hip
  change_scope: >-
    新增 kernels/gate_pf.hip（CTA 内 LDS 直方图 + 每专家一次 atomic + CTA 内前缀）；
    baselines/impl-hip-gate-pf.py 只替换 gate_route 段；其余段不变。
  means: >-
    以 E6 为据：gate 的 LDS 等待仅 237，TA_DATA_STALL=492,119 主导；每行 2 次 atomic 到
    8 个地址 → 原子批处理把 4096 次原子压到 ~512 次。附 TA 指标前后对照。
  expect: -25%~-35%（gate 段）；整层 -1.8%~-2.5%
  expect_basis: gate 13.7 µs（share 7.2%）；若原子是主因可到 ~9–10 µs；按 0.7x 保守
  expect_confidence: low
  precondition: D1 未达标时的保底小胜；或与 D1 并行（独立段）
  precondition_check: D0 的 gate PMC 对照基线已记录
  expected_evidence: kernel_trace gate 段前后对照；PMC TA_DATA_STALL/TA_TA_BUSY 前后对照；
    runs/loop tag=impl-hip-gate-pf 的 A/B
  precise_target_evidence: runs/loop/*.jsonl 的 cand_ms/base_ms/acc_ok；PMC 两份 TA 指标
  isa_expect: []   # gate 段不是矩阵 kernel；engine 支持显式 [] 关闭方向级 mfma 断言
                   # （engine/perf_evidence.py:366 注释 + DIRECTION_ISA_EXPECT 只覆盖
                   # native-kernel/native-kernel-segment）。D1/D2 才声明 mfma>=1。
  skip_level_reason: gate 的旧 HIP 重写（native-gate-route-hip, attempt-43）机制不同（未减少全局原子），不能覆盖原子批处理
  skip_level_evidence: candidates.yaml:789-794；attempt-65 report §3/§7
  cost_account:
    saves: gate 段 13.7 µs → ~9–10 µs（整层 -1.8%~-2.5%）
    adds: 一个 HIP kernel；atomic/前缀逻辑需并行正确性测试
    fits: gate 不是 LDS/算力受限；TA 停顿主导
    verdict: net_positive
    basis: E6；原子归因【未直接计数验证】
```

> 配套（同样不应用）：
> - `_common.py:VARIANTS` 追加三个变体（`impl-hip-gemm1-pf` / `impl-hip-gemm2-pf` /
>   `impl-hip-gate-pf`，按 attempt-62 的 ctypes 接法，见 `baselines/impl-hip-gemm1.py` 模式）；
> - `kernels/build.sh` 无需改，走 `SRC=` 多源码；
> - D4（三驻留变体）先在 D1 的同一 candidate 下做变体实现，不单独登记候选（避免候选爆炸与
>   方向预算消耗）。

### 4.2 知识/口径修正建议（不应用）

| 文件 | 现状问题 | 建议 |
|---|---|---|
| `knowledge/pmc-vgpr-binding-20261206.md`（工作树未跟踪） | 用 **65536** 非 768 预算得出「VGPR=80 ⇒ 1 CTA/CU」，与 `engine/constants.py`/`inspect_so.py`/编译器默认 flag 矛盾（E4） | 改为「2 CTA/CU，LDS 32 KB 约束」并引用三处来源；或整篇归档并在 brief 写正确公式 |
| `knowledge/brief.md:53` 与 A64 report §0.2 | 同上错误归因已被写进报告/简报 | 在 D0 里一并修正（brief 人工区，auto 区不动） |
| `roofline.json`（工作树已改，仍是 resident=1 / LDS 64KB） | `layer_why`/`resident_ctas_per_cu`/`lds_per_cta_kb` 与 PMC 实测不符；`achieved_tf=54.73` 与冻结口径 89.67 差 64% | D0 重渲染：resident=2、lds=32768；occupancy 档无实测 ⇒ `binding=unknown` + withheld，不发布 90 TF 上限；`achieved_tf` 用 roofline_view 口径 |
| `runs/isa/gemm1_swiglu.ISA` | 已过期（brief 明示） | D0 重采 champion 构建的 ISA |
| `candidates.yaml` 的 `impl-kpack4` | 已实测 REJECTED_NO_GAIN（−37%/−41%），仍挂 pending | 建议标 `status: refuted` 并附账本行号（由卡 owner 决定，本文不应用） |

### 4.3 attempt-66 的引擎侧前置（依赖 P4/P5，不在本卡）

- 脏分母基准改为「该 base 自己的历史最好」（P4-A，`ATTEMPT-64-GATE-ANALYSIS.md` 建议 1）；
- `purpose` 白名单（calibration/ablation 只诊断，不进 claim/promote/bench_std 撤销）（P4-B）；
- `next --json blocked[]` 五字段（rule_id/threshold/current/how_to_satisfy/retry_hint）（P4-C）；
- `at_physical_ceiling` 认 roofline 结构上限（或 stop 不催继续）（P4-A 建议 9）；
- claim 的 70% 性能交付门 vs 结构上限：要么修引擎，要么 attempt-66 报告明确「性能门 FAIL、
  但 must_beat 达成」并列出两套口径（**不许把 CALIBRATION_ONLY 包装成达标**）。
- P5-D 验收指标（`DESIGN-METRICS.md:204-212`）要求 attempt-66：`engine_read_ratio` ≤0.1236、
  `archaeology_thoughts.total_hits` ≤3、`time_to_first_run_s` ≤82.4 s、`rule_id_coverage` ≥0.9、
  `claimable_all=true`、`records≥1`、`run_calls≥1`。这些是**并行验收线**，与性能线分开看。

---

## 5. attempt-66 执行建议（GPU 窗口 / 预算 / 顺序）

### 5.1 GPU 窗口

- 现状（2026-12-06 11:01 实测 `hy-smi`）：**8 张卡 HCU 全 100%**，外部负载占满 → **现在不能起跑**。
  attempt-63 的教训：全卡占用时 preflight 拒测，0 记录（A65 背景/attempt-63 report）。
- 窗口判据：目标卡（pinned device 0）连续 **5 次采样 HCU <10%** 且无其它 harness/claude 进程；
  满足后再启动。轮询间隔 2–3 min，最长等 ~90 min（attempt-64 的做法）。
- 记录 `sclk_mhz`（开/收两处）；本次快照时 sclk 未锁（可漂 1200↔1350，attempt-65 收尾实测 1350）。

### 5.2 budget 分配（wall 2400 s / max-usd 12，参照 62/64/65 实际 2350/2015/1030 s）

| 阶段 | 预算 | 动作 | 出口判据 |
|---|---|---|---|
| T+0–90 s | 90 s | 确认 GPU clean 后：`status --json`/`next --json` → **立刻发一个廉价 smoke run**，如 `python3 -I Plugins/ops/engine/loop.py -C . run impl-a --base-impl impl-fastmath --iters 50`（**不带 `--deliver`**，不要重测 champion）。目的只是满足 P5-D 指标 3（time_to_first_run_s ≤82.4 s）并验证链路，不产生优化结论 | 有 run_calls≥1；记录是否被门拒 |
| D0 证据刷新 | 300–420 s | 重采 champion ISA / 采 gemm2 PMC（约 18 s 采集 + ~20 s GPU）/ inspect_so 算驻留 / 校正 roofline 与 knowledge（若允许写卡） | 三份新证据落盘（ISA/PMC/hip-plan），口径确认 |
| D1 微基准 | 600–720 s | 写 gemm1_pf、build、单 kernel graph replay A/B（≥50 iters） | gemm1 ≤0.85x；WAIT/INSTS_LDS ≤1.5；v_mmac≥1 |
| D1 整层 A/B | 240–300 s | `run impl-hip-gemm1-pf --base-impl impl-fastmath`（base 用它才过脏分母，E11），两档 | 判断必须 <0.15696/0.25984（同窗口重测 base） |
| D3 保底（可选） | 360–480 s | 若 D1 微基准不达标：实现 gate_pf 微基准/整层 | gate ≤0.70x；整层 beat champion |
| 交付/记录 | 120–180 s | 报告、claim、sediment（机制/负知识） | claimable 链完整；new refute 带 mechanism+PMC |
| 缓冲 | 300 s | 窗口抖动、重试一次 | — |

- **硬纪律（针对 attempt-64/65 的失败模式）**：
  1. **禁止**把 champion 重测当主交付（`purpose: calibration` 是后门，P4-B 在封）；
  2. **禁止** `OPS_GATE_PERF_EVIDENCE=off`、**禁止**改 `purpose` 绕语言门（attempt-64 五次/两次，
     `ATTEMPT-64-GATE-ANALYSIS.md` §二）；
  3. 脏分母熔断最多重试 **1 次**；连续两次 → 停手记 INCONCLUSIVE，不反复烧 GPU；
  4. 读 engine 源码 ≤2 次；其余用 `next --json` 的 blocked/rule_id；
  5. 一次只改一个段（D1 与 D3 不同批跑，避免归因不清）；
  6. 每次 run 前确认 base 同窗口健康（base_ms 与历史最好差 <3%，即 impl-fastmath 量级）。

### 5.3 先做哪个（决策树）

```
GPU clean?
├─ 否 → 等窗口（≤90min），同时可做 CPU-only 的 D1 代码准备与 D0 的 metadata 计算
└─ 是 →
    T+0–90s 廉价 smoke run（P5-D 指标 3；非优化）
      → D0（≤7min，含 gemm2 PMC）
      → D1 gemm1_pf 微基准
          ├─ ≤0.85x → D1 整层 A/B → 达标 → 交付 + sediment（新机制入 knowledge）
          │                       └─ 整层未达标（但微基准达标）→ 检查 gate/图链开销，限一次修正
          └─ >0.85x → 停 D1（证伪记机制），转 D3 gate 原子批处理（保底小胜）
                         └─ D3 也不行 → D2 不复用（无 kernel 家族），交付负结论 + D0 口径修正
```

- **为什么不是先做 D2/D4**：D2/D4 依赖 D1 的 kernel 家族；D3 是保底。主攻必须是 gemm1（55.3%）。
- **为什么 D0 必须最先**：E4 的口径 + E3 的 ISA 新鲜度 + gemm2 的 PMC 空白，直接决定
  「目标可不可达」和「D1 的机制假设是否成立」；D0 成本 < 一份 PMC 的采集开销（~18 s）+ 读取。

### 5.4 可提前准备（不占 GPU，本文之外）

- D1 的 kernel 骨架与 grouped 寻址代码（照 `kernels/prefill_bf16.hip` / `prefill128_bf16.hip`
  与 `kernels/gen_hip_kernel.py` 模板），在本地/容器 CPU 侧先编译验证（`aicc` 编译不需要 GPU）；
- D0 的 inspect_so/ISA 命令与 roofline 重渲染脚本（`derive.py` 可 CPU 跑）；
- 把 §4.1 的 YAML 改动写成 patch 草案（仍不应用），等 attempt-66 起跑前由 owner 决定登记。

### 5.5 流程 / 门禁风险清单（attempt-66 前逐条确认）

| # | 风险 | 证据 | 应对 |
|---|---|---|---|
| R1 | 新 direction 被方向预算/词表拒绝 | 引擎方向门语义：exhausted(refutes=2) 不可再挂候选（A65 report §4 实测）；新 direction 的登记是否需要 `--accept-direction` 未验证 | 登记后先 `loop.py next --json` / `status --json` 看 blocked/rule_id，再开跑；被拒就把 rule_id 报回来，不绕门 |
| R2 | 语言门 | `candidates.yaml:10-11` force_language=hip；A64 实测 Triton 候选被硬拒 | D1/D2/D3 全部 `language: hip`，变体名/路径含 hip；**禁止**用 purpose=ablation 绕门（P4-B 在封，A64 已发生） |
| R3 | 动作类门 | `loop_gates.py:808-826`：bound=mixed 的允许集 = {reduce-bytes, improve-locality, reuse-across-iter, reduce-flops, raise-issue-rate, precision-drop, pipeline-depth, raise-concurrency} | D1/D2 用 `pipeline-depth`，D3 用 `raise-issue-rate`（均在集合内）；不要发明新 action_class |
| R4 | ISA 门 | `perf_evidence.py:366-403`：显式 `isa_expect` 优先；未声明时 direction 默认表只覆盖 native-kernel(-segment) | D1/D2 显式 `isa_expect: ["mfma>=1"]`；D3 显式 `[]` 并说明；跑前用 isa_probe 确认新 .ISA 落盘（D0 已重采） |
| R5 | 天花板/动作类门可能按旧 roofline（bound=mixed, resident=1）判 | `loop_gates.py:828-850` 读 `roofline.json.bound` | D0 重渲染 roofline 后，若 bound 改为 unknown，要确认 load_allowed_actions 对 unknown 的处理（fail-closed 会拒所有动作）——**若会拒，就不要把 bound 改成未知**，而是修正 resident/LDS 同时保留可解释的 bound，或请 owner 定夺 |
| R6 | claim 的 70% 性能交付门 vs must_beat | A65 report §5：claim FAIL（41.9%/70%）即使交付物链完整；`ATTEMPT-64-GATE-ANALYSIS.md` 矛盾 C3 | 报告里分两栏：must_beat 结果 / claim 结果；claim FAIL 只说明交付门缺陷，**不得改 purpose/数字**；把引擎侧修复列为 P4-A 依赖 |
| R7 | P5-D 验收指标不达标 | `DESIGN-METRICS.md:204-212`：engine_read_ratio≤0.1236、archaeology≤3、time_to_first_run≤82.4 s、rule_id_coverage≥0.9、claimable_all=true | 5.2 的 T+0–90 s 快速 run 与「读源码≤2 次」纪律就是为这些指标设计的；rule_id_coverage 依赖 v2 门落地，若未落地会判 INCOMPLETE（记录原因，不算失败） |
| R8 | GPU 窗口污染 | attempt-63 全卡占用 → 0 记录；attempt-64/65 的脏分母/噪声记录 | 5.1 的 clean 判据 + base 健康检查（E11）+ 最多重试 1 次 |

---

## 6. 未实测项与口径清单（禁止当结论使用）

| # | 项 | 现状 | 为什么不能当结论 | 计划验证 |
|---|---|---|---|---|
| U1 | 当前 champion gemm1 的**运行时驻留** | 资源计算/校准支持 2 CTA/CU（E4）；roofline 与旧 knowledge 写 1 | 无运行时 occupancy 计数；两套口径冲突 | D0：inspect_so 双预算 + 必要时强制 1 CTA 探针对照 |
| U2 | 「90 TF = 结构上限」 | roofline 的 1 CTA/CU 经验锚点 | 锚点前提（LDS 64 KB、1 CTA/CU）被 PMC 否掉；89.67≈90 是测量值本身 | D0 重渲染 roofline，occupancy 档无实测 ⇒ 不发布上限 |
| U3 | gemm2 的 PMC/瓶颈 | 只有 kernel_trace 25.1%/32.7% | 从未采集 | D0 采一份 |
| U4 | gate 的原子→TA 停顿因果 | TA_DATA_STALL=492,119（P）+ 每行 2 原子（代码）+ attempt-65 推断 | 无 atomic 计数；x 的全局读也走 TA | D3 微基准 + TA 指标前后对照 |
| U5 | hbird prefill 形态迁移到 grouped+SwiGLU 的收益 | 同卡 dense bf16 实测 ~204 TF（E9） | 形状/分母/边界/激活都不同；我们的 grouped 版本从未测 | D1 微基准 |
| U6 | gemm1 当前段的「真实 bench 时间」 | trace 105.2 µs（profiler 开销）；roofline 95.8 µs（2026-12-02 opt-report） | 两者不同窗口/口径；整层 157 µs 与 4 段和 190 µs 不一致（profiler 膨胀） | D0/D1 用单 kernel graph replay 扣底重测 |
| U7 | ISA 计数（792 条 / v_mmac 96 / div 64） | `runs/isa/gemm1_swiglu.ISA` | brief 明示 ISA 早于被测源码；isa_probe scope 报 747 条与本文 792 不同口径 | D0 重采 |
| U8 | 70% 性能交付门是否可达 | attempt-65 claim FAIL（41.9%/70%） | 结构上限锚点未定（U2）；引擎判据未修（P4-A） | attempt-66 报告分开列「must_beat」与「claim」两套口径；不造假 |
| U9 | attempt-62 v2 的 8× 回归是否可完全修复 | report 给了根因（acc 16、MMAC:LDS 4:5、双缓冲 −5.8%） | 是单次实现的根因，不是所有 HIP 形态的结论 | D1 用不同形态（prefill-form）验证 |
| U10 | E=8/topk=2 是否适合 hbird 形态的 grid | 按 counts 算 148 CTA（BM128/BN256） | 未实测；与 128 个常驻槽位的关系是推算 | D1 微基准 |
| U11 | 卡内 `knowledge/best_known.json` 的 0.15712/0.26072 | 旧口径蒸馏 | 与 must_beat/roofline 口径不同 | 已在 §1.2 标注；不做数值比较 |

---

## 7. 追溯索引（本文引用的关键证据路径）

- 卡：`Plugins/ops/skills/op-moe-layer-l1/`
  - `candidates.yaml`（工作树 +32 行：新增 impl-kpack4、lds-read-form→exhausted；行号如 §1.4）
  - `knowledge/brief.md:48-62,129-175`（当前最强/可及率/PMC 实测/矛盾提示）
  - `knowledge/strategy_memory.json`、`knowledge/refuted_methods.json`、
    `knowledge/best_known.json:8-111`、`knowledge/pmc-vgpr-binding-20261206.md`（错误归因，见 E4）
  - `roofline.json`、`roofline_inputs.json`
  - `runs/loop/20261205.jsonl:29,37`（champion）、`runs/loop/20261206.jsonl`（最近 10 条）
  - `runs/pmc/20261206T092723.json`、`20261206T082821.json`、`20261206T032638.json`（gemm1）、
    `20261206T041129.json`（gate）、`20261206T035934/040513/031507.json`（gate 其它窗口）
  - `runs/isa/gemm1_swiglu.ISA`（792 条，过期）
  - `runs/kernel-trace/results_247246.csv`、`trace.json`
  - `runs/paired/20261205.jsonl`（fastmath 四轮 ABBA inconclusive）
  - `contract.yaml`、`shapes.yaml`、`baselines/{impl,impl-q,impl-hip,impl-fastmath,impl-kpack}.py`、
    `baselines/kernels.py`、`kernels/{build.sh,GEMM1-HIP-PLAN.md,derive_hip_plan.py,moe_ops.cpp}`
- attempts：`/workspace/claude-session/runs/arm-C/moe-layer-l1-opt/attempt-{62,64,65}/`
  （`meta.json`、`report.md`、`results/bench_std.json`、`skill/.../runs/loop/*.jsonl`）
- 设计/分析：`docs/design/2026-12-06-pipeline-blackboard-design.md`（v2）、
  `docs/design/P5-TASK-PROMPTS.md`、`/workspace/p5d/docs/design/DESIGN-METRICS.md`、
  `/workspace/p4c/updates/handoff/ATTEMPT-64-GATE-ANALYSIS.md`
- 引擎常量/校准：`Plugins/ops/engine/constants.py:24,32,103-105`、
  `Plugins/ops/skills/op-hip-compile/inspect_so.py:15-18,30-31`、
  `/usr/local/lib/python3.10/dist-packages/triton/backends/hcu/compiler.py:485,488`
- hbird-gemm（实现形态参照，只读）：`/workspace/hbird-gemm/kernels/prefill_bf16.hip:18,69,187-207,216`、
  `kernels/prefill128_bf16.hip:16-26,59`、`docs/bf16.md:1857-1865,1908-1910,4185`、
  `src/dispatch_bf16.cpp`（shape guard/选择规则）

---

## 8. 变更记录

| 日期 | 内容 |
|---|---|
| 2026-12-06 | 初版（task-82）：现状快照 / 瓶颈证据表 / 3+1 候选 / YAML diff 草案 / attempt-66 预算建议 / 未实测清单 |
