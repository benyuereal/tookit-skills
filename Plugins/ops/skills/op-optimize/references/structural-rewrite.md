# 结构级重写层（P4）—— 从 MegaMoE / mHC 提炼的优化思想

> **机器可读版**：`Plugins/ops/op-atlas/structural-rewrites.yaml`（8 条，每条带机器可检查的
> `hard_precondition` / `refuted_evidence` / `verification`）。
> **本文件是人读版**：为什么 P3 之后还有一层、每条的硬前提、三条已证否的红线、与本卡的关系。
>
> 一句话：**P3 之后不是「再调一轮参数」，而是改 kernel 图的形状；这一层每条都必须先过硬前提
> —— 因为三条红线是花真实测量换来的，不是推演出来的。**

---

## 0. 与仓库既有 P4 的关系（先读，避免重复造层）

仓库里 P3 之后的那一层已经有名字：

| 事实 | 出处 |
|---|---|
| **P4 = 创新性算法：数据加载与计算重叠**（FlashAttention / Mega-MoE / mHC 这类）+ 精度路径 | `docs/ladder/ESCALATION.md:49` |
| 「P4 不是再调一轮参数，而是重新划定『什么需要被物化、什么不需要』」 | `docs/ladder/P4-ALGORITHMS.md:30-35` |
| 层级单点定义 `LEVEL_ORDER = ("P0","P1","P2","P3","P4")` | `Plugins/ops/engine/escalation.py:76` |
| P4 的 pattern 目录（14 条） | `Plugins/ops/skills/op-optimize/references/p4-algorithmic.yaml` |
| 业主原话「mhc / mega / mega moe / flash attn 这种用数据加载重叠计算的算法创新思想」 | `docs/ladder/ESCALATION.md:58-60` |

所以本层**不是新造第四层**，而是补 P4 缺的那一半：

- `p4-algorithmic.yaml` 回答「P4 可以做什么」（pattern 目录）；
- `structural-rewrites.yaml` 回答「**什么时候不许做、做过为什么没用、做完怎么验**」（准入层）。

两者按 pattern id 挂钩（每条 `maps_to_p4` 字段），不重复定义 pattern。

---

## 1. 为什么 P3 之后还有一层

### 1.1 P0–P3 的天花板在哪里

现有优先级阶梯（`docs/workflow/OPTIMIZATION-SOP.md:109-119`）：

| 层 | 手法 | 改的对象 |
|---|---|---|
| P0 | Roofline 定位 + 换库 | 不动 kernel，换实现栈 |
| P1 | 算子融合 | 相邻算子的冗余读写 |
| P2 | Tiling / 双缓冲 / 流水 | 单个 kernel 的执行配置 |
| P3 | Tensor Core / warp 专门化 | 单个 kernel 的 ISA 级 |

P0–P3 的对象都是**一个 kernel（或一对相邻算子）**。当单 kernel 调到顶、换库也没有解时，
剩下的问题就变成「kernel 图长什么样」——这正是 P4；而 P4 的每一步都可能踩坑，
且坑的代价比 P2 调参高一个量级（要改结构、要重测整层）。

### 1.2 两个案例把「哪里是边界」说死了

**MegaMoE 案例（`cases/002-moe-pipeline`）**：

- 分段计时（M=4096, H=2048, I=1408, E=32, K=4）：gate_up_gemm 47.8% / down_gemm 41.4% /
  combine 6.8% / swiglu 2.6% / dispatch 1.5% ⇒ **两个 GEMM 占 89.2%，非 GEMM 段只有 10.9%**
  （`README.md:19-28,41-48`；`results/stage0-4096.json`）。
- 因此「五次下发收进一个算子、消掉四趟中间落盘」的收益上限 = 非 GEMM 段 = **4–11%**
  （`README.md:50-61`）；它动不了两个 GEMM 本身。
- 融合不是越多越好：三级阶梯实测 L1 部分融合在 M/exp<64 赢，在 M/exp≥64 输
  （M/exp=64/128/256 的 L1/L0 = 1.239/2.041/3.721；`README.md:264-280`、
  `results/stage2b-ladder.json`）。

**mHC 反例（`surfaces.yaml`）**：

- 跨层 post||pre 双流实测 1.08–1.10×，但 **pre(L+1) 读的正是 post(L) 写的（RAW 依赖）**
  ⇒ 这个数是**无效数**，不能作为结论（`surfaces.yaml:46-51`）。
- Step-3 融合：post 半边最优点在 **1-token CTA**，proj 半边在 **128-token CTA**，
  融合后流碎裂，**实测比不融合慢 1.7×**（`surfaces.yaml:129-131`）。

⇒ **P4 的价值不在「融」，而在「知道什么时候不融、融合前先量什么」。**
这就是本层要固化的东西。

### 1.3 与既有「八类结构变换」的关系

`op-atlas/optimization-rules.yaml:79-95` 已有八类结构变换（fusion_boundary / persistent /
split_k / layout_pack / precision_path / pipeline_depth / tile_shape / algo_replace），
其中 `fusion_boundary` / `persistent` / `layout_pack` 与本层重叠。

区别：那八类是**候选分类**（一个改动属于哪类）；本层是**准入判据**（这类改动在当前形状上
**允不允许做**、做了没用的证据在哪）。两者不重复，本层可直接给八类变换挂 `blocked_by`。

---

## 2. 八条思想速查

| id | 来源 | 核心 | 状态 | 本卡（op-moe-layer-l1）现在能不能做 |
|---|---|---|---|---|
| `whole-layer-fusion` | MegaMoE | 整层一个 persistent kernel，消 launch + 中间 HBM | **没做**（融合侧入口不存在） | 不能：无入口 + 收益上界约 16% |
| `fused-kernel-boundary` | MegaMoE 融合边界 | 判断「从哪一级开始融」：小 M 融、大 M 不融 | **部分已测**（L0/L1 拐点有实测；L2 未测定） | 不能直接套：本卡 M_e≈512 超出实测区间 [16,256] |
| `shared-expert-concurrency` | MegaMoE 短板 | 共享专家与 routed 并发 | **做了也没用**：DCU 上 0.0% 重叠 | 不能：同属算力引擎（红线） |
| `cta-granularity-compat` | mHC 反例 | 融合前验证两半最优 CTA 粒度相容 | **做了也没用**：mHC 融合慢 1.7× | gate(32/2w) vs gemm1(128/8w) 不相容 → 融 gate 进 gemm1 被挡 |
| `raw-dependency-guard` | mHC 反例 | 有 RAW 依赖的两段禁止声称重叠收益 | **做了也没用**：1.08–1.10× 是无效数 | 四段是硬 RAW 链 → 相邻段重叠一律 block |
| `packed-layout-contract` | MegaMoE pack5 | 权重/激活打包布局契约 | **没做**（6D packed 缺 pack 函数，未测定） | N/A：本卡 bf16、N=1024 刚好能走 masked |
| `dropless-block-sparse` | MegaBlocks 式 | 不丢 token，只在非空块上算 | **没做**（无实测；break-even 未测） | 不动：padding 上界只有 7.8%/15.6% |
| `persistent-scheduler` | MegaMoE/DeepGEMM | 单 kernel 内 work-queue 调度 | **做了也没用**：本卡实测 +18.6% 慢 | 不能：launch 间隙只占 3.5% |

每条完整判据与命令见 YAML。下面只展开三条红线。

---

## 3. 三条已证否的红线（不满足就别做）

### 3.1 共享专家并发：**0.0% 重叠，做了也没用**

**思想**：MegaMoE 自己承认共享专家在融合核外、要等 routed 算完才启动；直觉解法是
「把共享专家挪到独立 stream」。

**实测**（`cases/002-moe-pipeline`，`results/stage4-shared.json`）：

| 组合 | 串行 | 双流并行 | 重叠度 |
|---|---|---|---|
| shared(GEMM) + routed(GEMM) | 0.4496 ms | 0.4674 ms | **0.0%**（并行反而更慢） |
| D2H(真 DMA) + routed(GEMM)（对照） | 1.5019 ms | 1.0742 ms | **100.0%** |

- 出处：`README.md:292-320`（0.0% 在 :303；对照 100.0% 在 :304）；`results/stage4-shared.json`。
- 同引擎旁证：两段 GEMM 并发只有 5.8%，D2D copy + GEMM 11.9%，D2H + GEMM 100.0%
  （`results/stage3-overlap.json`；`README.md:225-250`）。

**红线**：只有**跨引擎**（算力 vs DMA）才允许声称重叠。判据：并发两侧至少一侧是真 DMA
（pinned D2H/H2D），否则直接否决；同引擎历史对照已在账时，不许再花一轮重测同一组合。
另外，双 stream 测试本身「只说明竞争倾向，不算并发证据」（`references/candidates.md:90-97`）。

### 3.2 mHC 融合：**慢 1.7×，融合前先问 CTA 粒度**

**思想**：把 post 半边与 proj 半边融进一个 kernel，消掉中间残差落地与一次 launch。

**反例**：post 半边最优点在 **1-token CTA**，proj 半边最优点在 **128-token CTA**；
融合后流碎裂，**实测比不融合慢 1.7×**（`surfaces.yaml:129-131`）。
同族反例：pre_big_fuse 把独立 kernel 串成依赖链并多占 smem，慢 1.7×（`surfaces.yaml:124-128`）。

**证据链**（注意诚实标注）：
- `Plugins/ops/ingest/mhc/records.jsonl:17`（对应 RESULTS.md:154：`mhc_pp2 v2` 1.7× slower，
  `falsified=true`、`has_control=true`）；`:16`（v1 1.9× slower）；`:48`（RESULTS.md:432：
  Step-3 fusion measured 1.7× slower）。
- `ingest/mhc/verification.json:42-45` 记录 ingest 侧 `step3_fusion = not_reverified`，
  且源树 `/workspace/mhc_kernels` 于 2026-12-01 已不在本机（`records.jsonl:2` 的 stale_reason）
  ⇒ **引用以 `surfaces.yaml` 的本机复现记录为准，不冒充本轮新测数**。

**红线**：融合前必须先**实测**两半各自的最优 CTA 粒度（每半 ≥3 档 + MAD），
且两半最优 BM 相等/整除、warps 相等、融合后 LDS ≤64KB，融合版显著快于拆分版
（Δ>3×MAD）才可采纳；否则禁止融合。

### 3.3 RAW 依赖：**1.08–1.10× 是无效数**

**思想**：把相邻的 post 与 pre 两段放两个 stream 重叠。实测确实快了 1.08–1.10×。

**为什么无效**：模型里 pre(L+1) 读的正是 post(L) 写的（RAW 依赖），两段根本不能重叠。
那个「加速」来自调度/噪声/口径，不是重叠（`surfaces.yaml:46-51`）。

**红线**：先查读写依赖——相邻段 write(i) ∩ read(i+1) = ∅ 才允许谈重叠。
有 RAW 依赖时只许报「串行 A/B」与「单段变快」，claim 的归因不许写 overlap。
测量本身还必须过 A1–A4 准入（窗口比 ≥0.2、min 分母、真重叠对照 ≥50%、
≥50%/5–50%/<5% 三档判定），见 `references/overlap-admissibility.md:19-56`。
002 案例自己踩过两次窗口噪声坑（`README.md:238-244,321-328`）。

---

## 4. 「没做」与「做了没用」—— 不许混

| 条目 | 分类 | 关键数/证据 |
|---|---|---|
| shared-expert 并发 | **做了也没用** | 0.0% 重叠（`results/stage4-shared.json`） |
| persistent 调度 | **做了也没用** | +18.6% 慢（`method_catalog.md:98,158`；`registry.yaml:117,349-351`；本卡 `knowledge/refuted_methods.json:9,50-53`） |
| mHC 融合 | **做了也没用** | 1.7× 慢（`surfaces.yaml:129-131`） |
| RAW 重叠 | **做了也没用** | 1.08–1.10× 是无效数（`surfaces.yaml:46-51`） |
| 大 M 部分融合 | **做了也没用** | L1/L0=1.24/2.04/3.72 @64/128/256（`results/stage2b-ladder.json`） |
| 6D packed layout（pack5） | **没做** | 缺公开 pack 函数，`ll_path.status=unmeasured`（`README.md:143-157`；`results/stage1-gemm.json`） |
| 整层融合（M*） | **没做** | 融合侧无可用入口，`crossover.m_star=null`（`README.md:182-206`；`results/stage2-crossover.json`） |
| dropless block-sparse | **没做** | 无实测；只有 padding 上界 7.8%/15.6%（`roofline.json:14-16`） |

**规则**：写「做了也没用」必须能指到数值证据；写「没做」必须写清是缺入口、缺 pack 函数
还是没测，**不许把「没做」写成「没空间」**。

---

## 5. 与本卡（`op-moe-layer-l1`）的关系

### 5.1 本卡的分段占比（整层融合要用的第一步）

先给数（graph replay 口径，M=2048；`updates/handoff/moe-layer-l1-opt-opt/REPORT.md:137-143`）：

| 段 | 改前 | 改后 | 说明 |
|---|---|---|---|
| gate | 18.88 µs | 15.68 µs | 64 CTA、2 warps |
| gemm1 | **95.8 µs** | 95.8 | 本卡最大单项 |
| gemm2 | 57.9 µs | 57.9 | — |
| combine | 10.7 µs | 10.7 | 已 1.19 TB/s |
| `y.clone()` | 9.3 µs | 0 | 不是层内数学 |
| graph replay 空开销 | 6.2 µs | 6.2 | 1 次 graph launch 下限 |
| **端到端** | **185.8–186.4 µs** | **175.6 µs** | — |

按此算：

- **gemm1 占 51.6%（分母 185.8）～54.6%（分母 175.6）**；与 `op-optimize/SKILL.md:113`
  的「gemm1 占 55%」一致；单 kernel 实测 95.8 µs 见 `roofline.json:47`。
- gemm1+gemm2 = **82.7%**；gate+combine = **15.9%** ⇒ **整层融合的收益上界约 15–16%**
  （不含 `y.clone()` 9.3 µs 与 graph launch 6.2 µs 的单独收益——那两项是输出语义/一次 launch 的下限，
  不是「层内中间态」）。
- 口径警告：各段是**单独** capture 成 graph 再 replay 的，加和 183.3 µs 与 full graph 169.6 µs
  并不严格相等（`REPORT.md:145-146`），所以这个占比只用于排序/上界，**不许当加和账**；
  要精确占比必须在本卡形状上重跑分段计时（**未做**）。

**结论**：本卡的 P4 顺序应是「先保 GEMM（P0–P3 已压）→ 再谈 gate+combine 的边界融合 →
最后才是整层」。整层融合上限约 16%，远小于 gemm1+gemm2 的 82.7%，且入口不存在。

### 5.2 四条红线/死路在本卡的落点

| 本层条目 | 本卡现状 | 依据 |
|---|---|---|
| `whole-layer-fusion` | **blocked**：融合侧无入口（asm 被 dtype 拒；lightop 只融两段）+ 上界约 16% | `results/stage2-crossover.json`；`README.md:182-206` |
| `cta-granularity-compat` | **高危**：gate 最优点 BM=32/2 warps，gemm1 最优点 BM=128/8 warps，粒度不相容 → 「gate 融进 gemm1」必须先补相容性实测 | `baselines/impl.py:32-33`；`REPORT.md:137-143` |
| `raw-dependency-guard` | **禁止**：四段是硬 RAW 链（gate 写 counts/sorted_tok → gemm1 读；gemm1 写 h → gemm2 读；gemm2 写 c3 → combine 读）→ 相邻段重叠结论一律 block | `baselines/impl.py:95-119` |
| `persistent-scheduler` | **已判死**：+18.6% 慢，且本卡 launch 间隙只占 6.2/175.6≈3.5% | `knowledge/refuted_methods.json:50-53`；`REPORT.md:142-143`；`op-optimize/SKILL.md:72`（launch floor >0.30） |
| `packed-layout-contract` | **N/A**：本卡 bf16、N=1024 能走 masked（N 需被 256 整除）；gather 只值 0.9% 说明布局不是本卡瓶颈 | `roofline_inputs.json:26` |
| `dropless-block-sparse` | **不动**：padding 上界 7.8%/15.6%，break-even 未测；dense-8x 已算死 | `roofline.json:14-16`；`knowledge/best_known.json`（refuted_directions） |

### 5.3 两处文档冲突（只登记 todo，本轮未改文件）

1. `Plugins/ops/skills/op-moe-layer-l1/SKILL.md:48` 写「gate 段约占 30%」，
   但 `REPORT.md:137-143` 的 graph replay 分段是 gate 18.88/185.8≈**10.2%**。
   按 `REPORT.md:113-131` 的口径纪律（分段必须 graph replay，`event_isolated` 会系统性造假）
   **以 REPORT 为准**；SKILL.md 那条标 todo。
2. `registry.yaml:168-170` 仍写「1 CTA/CU 是 LDS 结构限制（64KB）」，但
   `roofline.json:10,127-137` 的 PMC crosscheck 已改成「真因 VGPR：arch_vgpr=80 →
   residency_by_vgpr=1；LDS 实测 32768 B 本可驻 2（模型估 65536 高估 2×）」。
   **以 PMC 为准**（likely_limiter=vgpr）；registry 那条标 todo，不在本任务写范围。

---

## 6. 怎么用这一层（五步）

1. P0–P3 照旧走（`docs/workflow/OPTIMIZATION-SOP.md:109-119` 的阶梯不许跳级）。
2. 候选一旦**超出**「单 kernel 调参 / 相邻算子融合 / 换库」范畴，进 YAML 查 id。
3. 跑该条 `hard_precondition` 的 `check` 命令；**FAIL 就停**，记 `blocked_by`，不许先做了再说。
4. 过前提后按 `verification` 的协议测（分段计时 / 重叠度 / CTA 粒度 / 布局契约）。
5. 命中三条红线之一 → 换方向；命中 `known_dead_routes` → 除非写 `retry_reason`（这次和当时哪不同），
   否则不重开。

---

## 7. 接线状态（诚实）

**本层目前是「证据 + 判据」层，尚未接线**：

- 没有脚本读 `structural-rewrites.yaml`；`method_options.py` 不读它；`loop.py` 不校验它。
- 建议接入点（**未做**）：
  - `op-optimize/SKILL.md` §5（候选从哪来）之后 → 「超出单 kernel 范畴先过 P4 准入」；
  - `candidates.yaml` 的 `fusion_check` 五问（`references/candidates.md:87-97`）→ 把本层的
    hard_precondition 作为融合类候选的必填前置；
  - `engine/escalation.py` 的 P4 层候选校验 → 用 `maps_to_p4` + `hard_precondition` 做门禁。
- 本次只新建两个文件（本文件 + `op-atlas/structural-rewrites.yaml`），**未改任何既有文件**。

---

## 8. 未测定清单（不许假装）

| 项 | 状态 | 依据 |
|---|---|---|
| 整层融合的 M* 与收益 | **未测定**（融合侧无可用入口） | `results/stage2-crossover.json`；`README.md:182-206` |
| deepgemm ll 路径的 6D packed layout 拐点（pack5） | **未测定**（缺公开 6D pack 函数） | `results/stage1-gemm.json`（ll_path）；`README.md:143-157` |
| dropless block-sparse 的收益与 break-even | **未测定**（无实测） | 无 runs/loop 记录；只有 `roofline.json:14-16` 的 padding 上界 |
| 本卡形状上的分段占比 | **未测定**（只有 M=2048 的图级分解，且各段加和不严格等于 full graph） | `REPORT.md:133-146` |
| 本卡 gate→gemm1 融合的相容性 | **未测定**（两半最优粒度不相等，须先补 CTA 粒度实测） | `impl.py:32-33` |

---

## 9. 引用索引（文件:行号）

| 引用 | 说明 |
|---|---|
| `Plugins/ops/skills/op-optimize/cases/002-moe-pipeline/README.md:19-28,41-48` | P 档分段占比；两个 GEMM 89.2% |
| `.../README.md:50-61` | 融合上限 = 非 GEMM 的 4–11% |
| `.../README.md:143-157` | 6D packed layout 缺失（pack5 对应物） |
| `.../README.md:161-206` | 全融合 M* 未测定（融合侧无入口） |
| `.../README.md:216-250` | 重叠判别法 / 三种情形实测 |
| `.../README.md:254-290` | 三级阶梯 L0/L1 拐点 32–64 |
| `.../README.md:292-320` | shared vs routed 0.0%；D2H 对照 100.0% |
| `.../results/stage0-4096.json` | 五段计时原始数据 |
| `.../results/stage2b-ladder.json` | 拐点与 L1/L0 比值 |
| `.../results/stage3-overlap.json` | copy/GEMM/GEMM/D2H 重叠度 |
| `.../results/stage4-shared.json` | shared 0.0% + 对照 100.0% |
| `.../results/stage2-crossover.json` | M* 未测定 + 三个融合候选不可用 |
| `.../results/stage1-gemm.json` | ll 路径 unmeasured |
| `Plugins/ops/skills/op-optimize/references/surfaces.yaml:46-51` | RAW 依赖 ⇒ 1.08–1.10× 无效数（红线） |
| `.../surfaces.yaml:122-131` | 融合边界；mHC 1-token vs 128-token CTA，慢 1.7×（红线） |
| `Plugins/ops/skills/op-optimize/references/overlap-admissibility.md:19-56` | A1 窗口比 / A2 对照 / A3 min 分母 / A4 三档 |
| `Plugins/ops/skills/op-optimize/references/candidates.md:87-97` | fusion_check 五问；双 stream 不算证据 |
| `Plugins/ops/ingest/mhc/records.jsonl:16-17,48` | mHC 1.9×/1.7× slower（falsified，有对照；源树已不在，stale） |
| `Plugins/ops/ingest/mhc/verification.json:42-45` | Step-3 融合 ingest 侧未复跑 |
| `Plugins/ops/references/method_catalog.md:98,158` | persistent +18.6% |
| `Plugins/ops/skills/op-optimize/references/implementations/registry.yaml:117,349-351` | persistent 死路记录；`:168-170` LDS 旧说法（todo）；`:386-389` pre-shuffle 契约 |
| `Plugins/ops/skills/op-moe-layer-l1/roofline.json:10,14-16,47,127-137` | gemm1 95.8µs；padding；PMC crosscheck（VGPR） |
| `Plugins/ops/skills/op-moe-layer-l1/baselines/impl.py:32-33,95-119` | 本卡 CFG 与四段 RAW 链 |
| `Plugins/ops/skills/op-moe-layer-l1/knowledge/refuted_methods.json:9,50-53` | 本卡 persistent +18.6% |
| `updates/handoff/moe-layer-l1-opt-opt/REPORT.md:113-131,133-146` | 口径纪律；四段 graph replay 分段与占比口径警告 |
| `docs/ladder/ESCALATION.md:49-63` | P4 定义与 P4 模式表 |
| `docs/ladder/P4-ALGORITHMS.md:30-58` | P4 = 重定义物化边界 |
| `Plugins/ops/skills/op-optimize/references/p4-algorithmic.yaml` | P4 pattern 目录（14 条） |
| `Plugins/ops/op-atlas/optimization-rules.yaml:79-95` | 八类结构变换（本层的候选分类上游） |
| `docs/workflow/OPTIMIZATION-SOP.md:109-119` | P0–P3 阶梯 |
