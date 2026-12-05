# op-moe-layer-l1 工作简报

<!-- auto:begin faststart -->
## ⚡ 本轮第一件事（自动生成：照做，不要先通读其它文档）

- 任务类型：`implement` · tag=`impl-hip-gemm1`
- 为什么：候选 'impl-hip-gemm1' 已登记但变体 'impl-hip-gemm1' 不可用 —— 这是唯一必须你来做的步骤：把它实现出来并登记进 _common.VARIANTS，之后 loop.py 接管度量与判定

**硬约束**：最低可做层 `P0`；要求语言 `hip`

**已证伪·别重试**：p1-layout-pack（预转置 B 的收益真实存在但在 Triton 分组 GEMM 上不可达，已实测两条：(a) 同栈稠密 matmul，B ）；p4-precision-drop（契约直接排除，不需要跑实验：本卡 contract.yaml 的 vs_fp32_ref 是 rtol=0.02 + m）；p0-aiter-grouped-moe（attempt-18 实测：aiter ck_grouped_gemm_moe 适配后 2.566 ms vs base）；native-gate-route-hip（attempt-43 实测：把 gate_route 单独换成 HIP（wave/token + gate_w LDS ）；gemm1-hip-vgpr-staging（attempt-52 实测：gemm1 HIP 第一版用 VGPR 暂存 + 单 barrier（未用 async LD）；gemm1-hip-mixed-structural（attempt-52 第二次尝试（据 reason：整层换库/dense-N×/多趟 HBM）整层 0.2405/0.4）

**优化策略**：hip-rewrite（baseline 后端=triton，util=0.479）—— Triton 实现有结构性天花板：分段替换/重写为 HIP（先小段后 GEMM），并按 ISA/PMC 迭代

**卡目录**：`skill/Plugins/ops/skills/op-moe-layer-l1`（任务名 `moe-layer-l1-opt` **不是**卡名；不要自建 card / 不要用任务名当卡）

**实现边界**：只允许**分段替换**冠军链（combine HIP 已有 → gemm1/gemm2）；**禁止整层重写成 dense-8×/rocBLAS 版**（8 倍算力，attempt-46 实测 7.1× 慢），也禁止用默认库 GEMM 顶替现有 Triton 段。

**gemm1 怎么起步（先推导，别照抄）**：

① **先跑推导工具**，它按公式从卡内实测数据（roofline.json / constants.yaml / PMC）算出
   可行的 tile/warps/VGPR 组合与理论上限：
   ```
   python3 -I kernels/derive_hip_plan.py --card . --json
   ```
   输出里的 `residency_targets`（每线程 VGPR 上限）与 `tile_candidates`
   （满足目标 CTA/CU 的组合）是**公式推出来的**，不是谁的实现经验。
   **不要跳过这步直接写 tile** —— 跳过就等于把上一轮的答案当本轮的输入。

② **ISA 语义要自己测，别假设**。`mfma/mmac` 类指令的操作数布局（A@B 还是 A@Bᵀ、
   要不要转置、lane 到 row/col 怎么映射）**随指令与布局而变**，
   写最小 16×16×16 单测确认（约 20 行），比读一百行文档快。
   踩过的坑记进 `kernels/COMPILE-FAQ.md`，下一轮不用重试。

③ **注册变体**：`_common.py` 里 `VARIANTS["impl-hip-gemm1"]`
   （ctypes 读 `kernels/libmoe_ops.so`，只替换 gemm1 段，其余段不动）。

④ **验收线由推导给出**，不是拍脑袋：先看 `derive_hip_plan.py` 的 `expected` 字段，
   再看 PMC `SQ_WAIT_INST_LDS/SQ_INSTS_LDS`。整层目标是打赢
   `knowledge/best_known.json` 里的当前最强（status 会告诉你）。

参考 `kernels/GEMM1-HIP-PLAN.md`（推导过程与预算拆解）+ `kernels/COMPILE-FAQ.md`（编译坑）

**速查卡**：`kernels/QUICKSTART.md`（三步命令+契约+禁止项，先看这页，再决定要不要读别的）

**不许**：① 重跑已测过的基线（账本里有）；② 用 lightop 换库/基线复测代替 HIP；③ 通读 docs/judgment / 引擎源码（本简报已汇总）；④ 自己写 /tmp 脚本代替引擎工具；⑤ 用 `2>/dev/null` 吞错误。
<!-- auto:end faststart -->
<!-- auto:begin summary -->
- **当前最强（event_batched 口径）**：pub-2048 **0.1574 ms**（`impl-kpack`，比 base 快 3.7%）— runs/loop/20261204.jsonl:65
- 参考（旧口径 event_isolated，**不可混比**）：0.1824 ms（impl-a）— knowledge/best_known.json:10
- pub-4096 未测（账本里没有 pub-4096 的可采纳记录）
- 账本 307 条 / 85 轮（重跑 222）· 最近 2026-12-05T07:12:42 p3-vmem-vector-width DIRECTION_REFUTED — runs/loop/20261205.jsonl:20
- 分析层记录 binding=occupancy bound=mixed layer=implementation；实测 95.80 µs vs 地板 95.44 µs（**分析输出，非定论**）— roofline.json:7,56,55
- ⚠️ **分析数据可能不准（自己核对，别直接采信）**：① `layer_why`/`task.md` 的 LDS 叙述与 `roofline.json` 的 `pmc_crosscheck` **不一致**（模型 64 KB vs PMC 实测 32 KB）；② 里面还有 `residency_by_lds` / `residency_by_vgpr` / `likely_limiter` 几个实测数。**先把两边对一遍再定方向** — roofline.json:pmc_crosscheck
- 候选 16 条 / 默认 base lightop-1000-128 / 口径 event_batched — candidates.yaml:9,137
- 变体 12 个：impl-kpack impl-hip impl-fastmath impl-q ref-heavy impl-a lightop-1000-128 lightop-577-64 lightop-568-32 lightop-500-16 lightop-persist fused-gate — _common.py:38
<!-- auto:end summary -->

<!-- auto:begin reusable -->
| 变体 | 耗时（当前口径） | 相对基线 | 怎么用 |
|---|---|---|---|
| `impl-kpack` | 0.1571 ms | -3.9% | `loop.py run impl-kpack --bench-std results/bench_std.json` |
| `impl-hip` | 0.1627 ms | -0.4% | `loop.py run impl-hip --bench-std results/bench_std.json` |
| `impl-q` | 0.1763 ms | +7.9% | ❌无候选 |

- **已注册**：`_common.py::VARIANTS` 里有、队列里也有候选（`impl-kpack`），**不用改 `_common.py`**
- ⚠️ 上表另有 `impl-q` 无候选：**这些不能直接 run**（原因见上）
- 源码：`baselines/impl-kpack.py`（入口 `moe_layer`）
- ⚠️ **`impl-kpack` 是起点，不是终点**：你的任务是**超越它** —— pub-2048 < 0.1824、pub-4096 < 0.288（`must_beat` 硬判，见 `tasks/moe-layer-l1-opt/definition.json`）。直接交它的数字 = `no_progress`，不算完成。
- 上一轮：`p3-vmem-vector-width` ? → **DIRECTION_REFUTED**，cand - ms — runs/loop/20261205.jsonl:20
<!-- auto:end reusable -->

## 这张卡是什么（**人工维护**）

MoE 整层前向（E=8, topk=2, H=1024, I=512）：`x[M,1024] / gate_w[8,1024] / w1,w3[8,512,1024] / w2[8,1024,512]` → `y[M,1024]`，bf16。
四段流水线，一次 CUDA graph 放四个 launch（`baselines/impl.py:5-8`）：

① `gate_route` `x@gw.T`→softmax→top-2→按专家压实 ② `gemm1_swiglu` grouped `x@[w1;w3]`+融合 SwiGLU→`h` **← 最大头**
③ `gemm2` grouped `h@w2`，路由权重在 epilogue→`c3` ④ `combine` `y=c3[2m]+c3[2m+1]`
整层 185.8 µs 里 gemm1 占 **95.8 µs**（`task.md:23`）；roofline 实测 95.80 vs 地板 95.44 µs。

**起点 impl-a = 0.1824 ms（pub-2048）**，比题面 lightop 基线 0.943 ms 快 5.17×；活是在它之上继续压（`SKILL.md:18-27`）。

⚠️ **瓶颈分析有两份互相矛盾的资料，自己核对**：`task.md:24` 的说法与
`roofline.json::pmc_crosscheck` 的 PMC 实测值（`lds_bytes_model` vs `lds_bytes_pmc`、
`residency_by_lds`、`residency_by_vgpr`、`likely_limiter`）**对不上**。

**别直接采信任何一方**，先把两个数算一遍再定方向 —— 照错的那份走会白烧预算。
<!-- auto:begin tried -->
- （以下只是「试过不行」的记录：**每条只否定它自己那种改法**，不构成「瓶颈是什么」的结论）
- `compute.launch_config_wave64` **ineffective**：tile/stage/num_warps 6 组全负，极差 39.7% — knowledge/strategy_memory.json:11
- `compute.register_pressure_control` **ineffective**：BK=32 反而慢 2.2% — knowledge/strategy_memory.json:28
- `latency.persistent_scheduler` **ineffective**：慢 18.6% — knowledge/strategy_memory.json:40
- `latency.split_k_streamk` **failed**：K=1024 太短，三票否决 — knowledge/strategy_memory.json:50
- `memory.fusion_combine` **ineffective**：bf16 atomic 流量相等，RMW 更贵 → 持平也输 — knowledge/strategy_memory.json:62
- `memory.gather_compress` **ineffective**：单 kernel -0.84%，端到端 +3.2% — knowledge/strategy_memory.json:72
- …另有 2 条，见 knowledge/strategy_memory.json
<!-- auto:end tried -->

<!-- auto:begin rounds -->
- 2026-12-05T07:07:44 `p3-cross-lane-fold` ? → **DIRECTION_REFUTED**，cand - ms（口径未记）— runs/loop/20261205.jsonl:18
- 2026-12-05T07:10:31 `p3-prefetch-depth-isa` ? → **DIRECTION_REFUTED**，cand - ms（口径未记）— runs/loop/20261205.jsonl:19
- 2026-12-05T07:12:42 `p3-vmem-vector-width` ? → **DIRECTION_REFUTED**，cand - ms（口径未记）— runs/loop/20261205.jsonl:20
<!-- auto:end rounds -->

## 怎么改（**人工维护**）

**先跑通再谈快**：`loop.py -C . run <tag> --iters 50`；报数带五元组，`iters < 50` 引擎直接拒收
（`SKILL.md:36`）。一次只动一个方向，expect 必须能判真假。

**已经死了，别再试**（负知识，详见 tried 区）：扫 tile/stage/num_warps、BK=32（−2.2%）、
persistent kernel、split-K、combine 融进 gemm2、A 侧 gather 压缩 ⇒ **继续调 Triton tile
参数是死路**（`task.md:39`）。注意 BK=32 只说明**那一条改法**没用，别把它读成"某个资源就一定是瓶颈"。

**该往哪走**：`roofline.json` 的 `not_accounted` 里 `issue_stall` / `lds_conflict` 还没进模型，
别把它们当 0；`ceiling.upgrade_path` 是**方向估计、明确未实测**，不能当结论。

**口径**：`defaults.bench_args` 用 `event_batched`（`candidates.yaml:14-15`，与 opbench/harness 同协议）；
`best_known.json` 的 0.1824 是旧口径 `event_isolated`，**两者不可混比**（`strategy_memory.json:95`）。
跨轮比较必须带 `sclk_mhz`（`SKILL.md:26` 实测见过 600/1200 MHz）。

<!-- manual:2026-12-05 -->
## 2026-12-05 实测修正：roofline 的 90 TF 上限不成立

干净实测（卡 0 空闲，sclk 1200MHz，impl-a 稳态 200 iters）：

| 量 | 值 |
|---|---|
| 整层耗时 | **179.4 µs**（pub-2048） |
| 整层 FLOP | 12.88 GF（gate+up 8.59 + down 4.29） |
| 达成 | **71.8 TF = 247.7 峰值的 29%** |

**roofline 的 90 TF ceiling 作废**：它是按「1 CTA/CU 时占空比 42%」这个经验锚点推的，
而真实驻留是 **2 CTA/CU**（768-VGPR 模式：196608/(80×512)=4，与 LDS 的 2 取小），
其 `note` 自己写明「2 CTA/CU 档本形状无实测 ⇒ 不发布上限」。
连带 `upgrade_path`（降 VGPR 抬驻留）也不成立 —— 80 VGPR 离 4 CTA/CU 很远。

⇒ **本卡还有约 3 倍空间**（71.8 → 213.9 achievable），不是「已贴上限」。
下一步该重测 2 CTA/CU 档的锚点，而不是继续按 90 TF 判收工。

## 2026-12-05 PMC 实测（卡 0）：真实驻留 2 CTA/CU，等 LDS 是 4.63 周期/指令

证据 `runs/pmc/20261205T074846.json`（gemm1 稳态，iters=8）。

| 量 | 值 | 读法 |
|---|---|---|
| arch_vgpr / lds | 80 / 32768 B | 768-VGPR 模式允许 4 CTA/CU，LDS 只允许 2 |
| **真实驻留** | **2 CTA/CU** | 约束 = **LDS**，不是 VGPR |
| `SQ_INSTS_LDS` | 632,832 | LDS 指令数 |
| `SQ_WAIT_INST_LDS` | 2,927,997 | **每条 LDS 平均等 4.63 周期** |
| `SQ_LDS_BANK_CONFLICT` | 75,776 | 占 LDS 的 12% —— 解释不了 4.63x |
| VMEM 读/写 | 158,848 / 4,736 | 33.5:1，不是带宽受限 |

**结论**：gemm1 只有 achievable 的 42%，直接症状是 LDS 延迟暴露（不是 bank 冲突、
不是带宽、不是 VGPR 占用）。「降 VGPR 提驻留」这条路不存在（80 远低于上限）。

**已实测否掉的替代路径**（本轮）：把 LDS 压到能到 3 CTA/CU 需要 ≤21845 B，
对应 BK 128→32 或 16：

    BK=64  95.6 us  （基线）
    BK=32  96.8 us  +1.2%
    BK=16 123.7 us +29.3%

⇒ **降 LDS 换驻留在本 tile 上不划算**（tile 效率损失盖过占用收益）。
账本 `compute.register_pressure_control` 记的"BK=32 慢 2.2%"这个结论是对的，
但当时它的 binding 标注（occupancy=1 CTA/CU）是错档推的 —— 结论对、理由错。

下一步要做的是**减少 LDS 延迟暴露**（双缓冲/预取深度/把 LDS 读挪到 MMA 前更早），
而不是继续压 LDS 容量。
