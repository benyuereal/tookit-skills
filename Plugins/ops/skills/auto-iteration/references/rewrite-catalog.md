# 重写目录：结构级 + 算法级（人读版），含重叠结论准入

> 2026-12-06 由三份同主题文档合并而来（内容一字未删，标题统一降一级）：
> `references/structural-rewrite.md`（结构级，P4 层）、
> `references/innovation-catalog.md`（算法级，P0–P3 全失效后的最后手段）、
> `references/overlap-admissibility.md`（重叠结论的准入条件）。
> 机器可读版分别在 `Plugins/ops/op-atlas/structural-rewrites.yaml` 与
> `Plugins/ops/op-atlas/algorithmic-innovations.yaml`。
>
> 读法：先看**第三部分**的准入条件（结论能不能采信），再按症状查
> 第一部分（结构/调度类）或第二部分（算法/数学类）。

## 目录

- [第一部分 · 结构级重写（P4）](#第一部分--结构级重写p4原-structural-rewritemd)
- [第二部分 · 算法级创新](#第二部分--算法级创新原-innovation-catalogmd)
- [第三部分 · 重叠结论的准入](#第三部分--重叠结论的准入原-overlap-admissibilitymd)

---

## 第一部分 · 结构级重写（P4，原 `structural-rewrite.md`）

> **机器可读版**：`Plugins/ops/op-atlas/structural-rewrites.yaml`（8 条，每条带机器可检查的
> `hard_precondition` / `refuted_evidence` / `verification`）。
> **本文件是人读版**：为什么 P3 之后还有一层、每条的硬前提、三条已证否的红线、与本卡的关系。
>
> 一句话：**P3 之后不是「再调一轮参数」，而是改 kernel 图的形状；这一层每条都必须先过硬前提
> —— 因为三条红线是花真实测量换来的，不是推演出来的。**

---

### 0. 与仓库既有 P4 的关系（先读，避免重复造层）

仓库里 P3 之后的那一层已经有名字：

| 事实 | 出处 |
|---|---|
| **P4 = 创新性算法：数据加载与计算重叠**（FlashAttention / Mega-MoE / mHC 这类）+ 精度路径 | `docs/ladder/ESCALATION.md:49` |
| 「P4 不是再调一轮参数，而是重新划定『什么需要被物化、什么不需要』」 | `docs/ladder/P4-ALGORITHMS.md:30-35` |
| 层级单点定义 `LEVEL_ORDER = ("P0","P1","P2","P3","P4")` | `Plugins/ops/engine/escalation.py:76` |
| P4 的 pattern 目录（14 条） | `Plugins/ops/skills/auto-iteration/references/p4-algorithmic.yaml` |
| 业主原话「mhc / mega / mega moe / flash attn 这种用数据加载重叠计算的算法创新思想」 | `docs/ladder/ESCALATION.md:58-60` |

所以本层**不是新造第四层**，而是补 P4 缺的那一半：

- `p4-algorithmic.yaml` 回答「P4 可以做什么」（pattern 目录）；
- `structural-rewrites.yaml` 回答「**什么时候不许做、做过为什么没用、做完怎么验**」（准入层）。

两者按 pattern id 挂钩（每条 `maps_to_p4` 字段），不重复定义 pattern。

---

### 1. 为什么 P3 之后还有一层

#### 1.1 P0–P3 的天花板在哪里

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

#### 1.2 两个案例把「哪里是边界」说死了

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

#### 1.3 与既有「八类结构变换」的关系

`op-atlas/optimization-rules.yaml:79-95` 已有八类结构变换（fusion_boundary / persistent /
split_k / layout_pack / precision_path / pipeline_depth / tile_shape / algo_replace），
其中 `fusion_boundary` / `persistent` / `layout_pack` 与本层重叠。

区别：那八类是**候选分类**（一个改动属于哪类）；本层是**准入判据**（这类改动在当前形状上
**允不允许做**、做了没用的证据在哪）。两者不重复，本层可直接给八类变换挂 `blocked_by`。

---

### 2. 八条思想速查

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

### 3. 三条已证否的红线（不满足就别做）

#### 3.1 共享专家并发：**0.0% 重叠，做了也没用**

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

#### 3.2 mHC 融合：**慢 1.7×，融合前先问 CTA 粒度**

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

#### 3.3 RAW 依赖：**1.08–1.10× 是无效数**

**思想**：把相邻的 post 与 pre 两段放两个 stream 重叠。实测确实快了 1.08–1.10×。

**为什么无效**：模型里 pre(L+1) 读的正是 post(L) 写的（RAW 依赖），两段根本不能重叠。
那个「加速」来自调度/噪声/口径，不是重叠（`surfaces.yaml:46-51`）。

**红线**：先查读写依赖——相邻段 write(i) ∩ read(i+1) = ∅ 才允许谈重叠。
有 RAW 依赖时只许报「串行 A/B」与「单段变快」，claim 的归因不许写 overlap。
测量本身还必须过 A1–A4 准入（窗口比 ≥0.2、min 分母、真重叠对照 ≥50%、
≥50%/5–50%/<5% 三档判定），见本文第三部分「准入条件（硬）」。
002 案例自己踩过两次窗口噪声坑（`README.md:238-244,321-328`）。

---

### 4. 「没做」与「做了没用」—— 不许混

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

### 5. 与本卡（`op-moe-layer-l1`）的关系

#### 5.1 本卡的分段占比（整层融合要用的第一步）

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

- **gemm1 占 51.6%（分母 185.8）～54.6%（分母 175.6）**；与 `auto-iteration/SKILL.md:113`
  的「gemm1 占 55%」一致；单 kernel 实测 95.8 µs 见 `roofline.json:47`。
- gemm1+gemm2 = **82.7%**；gate+combine = **15.9%** ⇒ **整层融合的收益上界约 15–16%**
  （不含 `y.clone()` 9.3 µs 与 graph launch 6.2 µs 的单独收益——那两项是输出语义/一次 launch 的下限，
  不是「层内中间态」）。
- 口径警告：各段是**单独** capture 成 graph 再 replay 的，加和 183.3 µs 与 full graph 169.6 µs
  并不严格相等（`REPORT.md:145-146`），所以这个占比只用于排序/上界，**不许当加和账**；
  要精确占比必须在本卡形状上重跑分段计时（**未做**）。

**结论**：本卡的 P4 顺序应是「先保 GEMM（P0–P3 已压）→ 再谈 gate+combine 的边界融合 →
最后才是整层」。整层融合上限约 16%，远小于 gemm1+gemm2 的 82.7%，且入口不存在。

#### 5.2 四条红线/死路在本卡的落点

| 本层条目 | 本卡现状 | 依据 |
|---|---|---|
| `whole-layer-fusion` | **blocked**：融合侧无入口（asm 被 dtype 拒；lightop 只融两段）+ 上界约 16% | `results/stage2-crossover.json`；`README.md:182-206` |
| `cta-granularity-compat` | **高危**：gate 最优点 BM=32/2 warps，gemm1 最优点 BM=128/8 warps，粒度不相容 → 「gate 融进 gemm1」必须先补相容性实测 | `baselines/impl.py:32-33`；`REPORT.md:137-143` |
| `raw-dependency-guard` | **禁止**：四段是硬 RAW 链（gate 写 counts/sorted_tok → gemm1 读；gemm1 写 h → gemm2 读；gemm2 写 c3 → combine 读）→ 相邻段重叠结论一律 block | `baselines/impl.py:95-119` |
| `persistent-scheduler` | **已判死**：+18.6% 慢，且本卡 launch 间隙只占 6.2/175.6≈3.5% | `knowledge/refuted_methods.json:50-53`；`REPORT.md:142-143`；`auto-iteration/SKILL.md:72`（launch floor >0.30） |
| `packed-layout-contract` | **N/A**：本卡 bf16、N=1024 能走 masked（N 需被 256 整除）；gather 只值 0.9% 说明布局不是本卡瓶颈 | `roofline_inputs.json:26` |
| `dropless-block-sparse` | **不动**：padding 上界 7.8%/15.6%，break-even 未测；dense-8x 已算死 | `roofline.json:14-16`；`knowledge/best_known.json`（refuted_directions） |

#### 5.3 两处文档冲突（只登记 todo，本轮未改文件）

1. `Plugins/ops/skills/op-moe-layer-l1/SKILL.md:48` 写「gate 段约占 30%」，
   但 `REPORT.md:137-143` 的 graph replay 分段是 gate 18.88/185.8≈**10.2%**。
   按 `REPORT.md:113-131` 的口径纪律（分段必须 graph replay，`event_isolated` 会系统性造假）
   **以 REPORT 为准**；SKILL.md 那条标 todo。
2. `registry.yaml:168-170` 仍写「1 CTA/CU 是 LDS 结构限制（64KB）」，但
   `roofline.json:10,127-137` 的 PMC crosscheck 已改成「真因 VGPR：arch_vgpr=80 →
   residency_by_vgpr=1；LDS 实测 32768 B 本可驻 2（模型估 65536 高估 2×）」。
   **以 PMC 为准**（likely_limiter=vgpr）；registry 那条标 todo，不在本任务写范围。

---

### 6. 怎么用这一层（五步）

1. P0–P3 照旧走（`docs/workflow/OPTIMIZATION-SOP.md:109-119` 的阶梯不许跳级）。
2. 候选一旦**超出**「单 kernel 调参 / 相邻算子融合 / 换库」范畴，进 YAML 查 id。
3. 跑该条 `hard_precondition` 的 `check` 命令；**FAIL 就停**，记 `blocked_by`，不许先做了再说。
4. 过前提后按 `verification` 的协议测（分段计时 / 重叠度 / CTA 粒度 / 布局契约）。
5. 命中三条红线之一 → 换方向；命中 `known_dead_routes` → 除非写 `retry_reason`（这次和当时哪不同），
   否则不重开。

---

### 7. 接线状态（诚实）

**本层目前是「证据 + 判据」层，尚未接线**：

- 没有脚本读 `structural-rewrites.yaml`；`method_options.py` 不读它；`loop.py` 不校验它。
- 建议接入点（**未做**）：
  - `auto-iteration/SKILL.md` §5（候选从哪来）之后 → 「超出单 kernel 范畴先过 P4 准入」；
  - `candidates.yaml` 的 `fusion_check` 五问（`references/candidates.md:87-97`）→ 把本层的
    hard_precondition 作为融合类候选的必填前置；
  - `engine/escalation.py` 的 P4 层候选校验 → 用 `maps_to_p4` + `hard_precondition` 做门禁。
- 本次只新建两个文件（本文件 + `op-atlas/structural-rewrites.yaml`），**未改任何既有文件**。

---

### 8. 未测定清单（不许假装）

| 项 | 状态 | 依据 |
|---|---|---|
| 整层融合的 M* 与收益 | **未测定**（融合侧无可用入口） | `results/stage2-crossover.json`；`README.md:182-206` |
| deepgemm ll 路径的 6D packed layout 拐点（pack5） | **未测定**（缺公开 6D pack 函数） | `results/stage1-gemm.json`（ll_path）；`README.md:143-157` |
| dropless block-sparse 的收益与 break-even | **未测定**（无实测） | 无 runs/loop 记录；只有 `roofline.json:14-16` 的 padding 上界 |
| 本卡形状上的分段占比 | **未测定**（只有 M=2048 的图级分解，且各段加和不严格等于 full graph） | `REPORT.md:133-146` |
| 本卡 gate→gemm1 融合的相容性 | **未测定**（两半最优粒度不相等，须先补 CTA 粒度实测） | `impl.py:32-33` |

---

### 9. 引用索引（文件:行号）

| 引用 | 说明 |
|---|---|
| `updates/archive/skills-2026-12-06/cases/002-moe-pipeline/README.md:19-28,41-48` | P 档分段占比；两个 GEMM 89.2% |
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
| `Plugins/ops/skills/auto-iteration/references/surfaces.yaml:46-51` | RAW 依赖 ⇒ 1.08–1.10× 无效数（红线） |
| `.../surfaces.yaml:122-131` | 融合边界；mHC 1-token vs 128-token CTA，慢 1.7×（红线） |
| 本文 第三部分「准入条件（硬）」 | A1 窗口比 / A2 对照 / A3 min 分母 / A4 三档 |
| `Plugins/ops/skills/auto-iteration/references/candidates.md:87-97` | fusion_check 五问；双 stream 不算证据 |
| `Plugins/ops/ingest/mhc/records.jsonl:16-17,48` | mHC 1.9×/1.7× slower（falsified，有对照；源树已不在，stale） |
| `Plugins/ops/ingest/mhc/verification.json:42-45` | Step-3 融合 ingest 侧未复跑 |
| `Plugins/ops/references/method_catalog.md:98,158` | persistent +18.6% |
| `Plugins/ops/skills/auto-iteration/references/implementations/registry.yaml:117,349-351` | persistent 死路记录；`:168-170` LDS 旧说法（todo）；`:386-389` pre-shuffle 契约 |
| `Plugins/ops/skills/op-moe-layer-l1/roofline.json:10,14-16,47,127-137` | gemm1 95.8µs；padding；PMC crosscheck（VGPR） |
| `Plugins/ops/skills/op-moe-layer-l1/baselines/impl.py:32-33,95-119` | 本卡 CFG 与四段 RAW 链 |
| `Plugins/ops/skills/op-moe-layer-l1/knowledge/refuted_methods.json:9,50-53` | 本卡 persistent +18.6% |
| `updates/handoff/moe-layer-l1-opt-opt/REPORT.md:113-131,133-146` | 口径纪律；四段 graph replay 分段与占比口径警告 |
| `docs/ladder/ESCALATION.md:49-63` | P4 定义与 P4 模式表 |
| `docs/ladder/P4-ALGORITHMS.md:30-58` | P4 = 重定义物化边界 |
| `Plugins/ops/skills/auto-iteration/references/p4-algorithmic.yaml` | P4 pattern 目录（14 条） |
| `Plugins/ops/op-atlas/optimization-rules.yaml:79-95` | 八类结构变换（本层的候选分类上游） |
| `docs/workflow/OPTIMIZATION-SOP.md:109-119` | P0–P3 阶梯 |

---

## 第二部分 · 算法级创新（原 `innovation-catalog.md`）

> **模块位置**：`Plugins/ops/op-atlas/algorithmic-innovations.yaml`（机器可读）
> **入口**：`python3 -I scripts/innovate.py --card <卡>`（候选排序 + precondition 判定）
> **一句话**：**传统优化（P0–P3）全部失效时，改「算法写出什么、读写多少」，
> 而不是继续调 tile / stage / occupancy。**
>
> **纪律**：本模块只收「数学上等价、能对 fp32 参考验」的重写。
> 写不出等价性要求与验证方法的条目，不许进表；只能靠近似换速度的，不进本模块。

---

### 一、什么时候用（P0–P3 全失效的判据）

#### 1.1 先过 gate，再谈候选

创新算法是**最后手段**，不是「第一反应」。本仓实测过最常见的失败形态：
跳过 profiler 直接改代码（`docs/workflow/OPTIMIZATION-SOP.md` 铁律 1）。
算法级重写比调参贵一个数量级，用错方向的代价也大一个数量级。

允许进入本模块，必须**每一级**都有证据否掉（不是直觉）：

| 级 | 内容 | 证据形态（本卡） | 缺少证据时的处置 |
|---|---|---|---|
| **P0** | roofline 定位 + 换库评估 | `roofline.json` 有 `binding`；route-eval 有「换库/换 HIP/换 TileLang 试过并否掉」的结论 | 不许进本模块 |
| **P1** | 算子融合 | 至少一条融合尝试被实测否掉（`memory.epilogue_fusion` 类） | 不许进本模块 |
| **P2** | tiling / 流水 / 驻留 | **≥3 条** tiling/流水类方法被否掉（tile 形状、stage、occupancy、split-K、waitcnt） | 不许进本模块 |
| **P3** | tensor-core / warp 专门化 | MMAC/MMOP 利用、wave 宽、低精度路径有「已用满」或「不可用」的证据 | 不许进本模块 |

> gate 定义在 `algorithmic-innovations.yaml` 的 `gate:` 段。
> `scripts/innovate.py` 会从卡内 `knowledge/strategy_memory.json`、
> `knowledge/refuted_methods.json`、`roofline.json` 自动推断；
> 推不出来的级显示 `?`（unknown），**unknown ≠ pass**。
> 也可以用 `--gate-evidence <json>` 显式给证据（schema 在 YAML 的 `gate.evidence_schema`）。

#### 1.2 什么时候「连最后手段也不许用」

以下任一成立，直接停，不要硬上创新算法：

1. **契约是 bitwise 逐位对齐** —— 任何重排/分块/在线化都会改末位；
2. **只能靠近似**（截断、抽样、降低分辨率、丢 token）—— 本模块的等价性要求
   是「严格等价」或「容差内」，近似必须另立门户并单独过高精度参考门；
3. **没有 fp32 参考实现** —— 验不了等价性，等于赌；
4. **参考实现已经是目标算法** —— 例：卡片的 baseline 就是 `flash_attn_func`，
   再提「io-aware 重写」只是重写参考（`flash-attention-fwd.yaml` 的
   `baseline_ref.impl` 就是它）；
5. **P0 的 roofline 自相矛盾** —— 先修定位（本仓实测：照错误叙述压 tile 慢
   63.7% / 87.8%，见 `docs/workflow/OPTIMIZATION-SOP.md` §4.1）。

#### 1.3 和「深度优化」的边界

本仓已有 `op-atlas/optimization-rules.yaml` 的八类**结构变换**
（fusion_boundary / persistent / split_k / layout_pack / precision_path /
pipeline_depth / tile_shape / algo_replace）。注意其中 `algo_replace` 只是
「换实现形态」（absorb↔full、GQA 改 stride 索引），**不等于本模块的算法级重写**：

| | 结构变换（P1–P3） | 创新算法（本模块） |
|---|---|---|
| 改什么 | 同一份计算的组织方式（切块、流流水、换布局） | 计算本身写出什么、读写多少 |
| 典型动作 | tile 128→64、加 stage、split-K、换库 | online softmax、IO-aware 重写、dropless MoE、块稀疏跳过 |
| 收益来源 | 少等、少冲突、填满 CU | **少算、少搬、不物化** |
| 失败模式 | 参数全平 / occupancy 掉档 | **快了但结果变了** |
| 验证 | 3×MAD 收益门 + 同口径 | 上述 + **等价性门（对参考容差）** |

---

### 二、八类思想逐条展开

> 每类的机器可读条目在 `algorithmic-innovations.yaml`（含 preconditions /
> math_equivalence / verification / refuted / exemplars）。
> 本节给人读：原理 → 本卡/本机可行性 → 判据 → 陷阱。

#### 2.1 `io-aware-rewrite` —— 按 HBM 流量设计算法

**原理**：把「读写多少字节」当第一性目标。对每个工作单元写字节账：
输入读几趟、输出写几趟、中间态是否落盘再读回。原型是 FlashAttention 的
IO-aware 设计（本仓 `op-atlas/families/attention.md` 提到 flash-attn 系，
库画像见 `Plugins/ops/skills/op-stack-design/references/libraries.md` §7）。

**本卡/本机可行性**：
- 收益前提是「当前实现有可消除的 HBM 往返」。本仓已反复证明：
  **少一次 launch ≠ 少一趟 HBM**（`auto-iteration/references/candidates.md`：
  gather + up-convert 融成一个 kernel，只少 launch，三遍 HBM 的本质没变）。
- 本机是 HCU/DCU（gfx938 等），**没有 CUDA 的 TMA/warp-specialization 可搬**；
  FA3 那套 Hopper 专属优化不可移植（libraries.md §7）。跨架构抄算法必踩这条。

**判据**：
1. 能写出「改写前 bytes / 改写后 bytes」两列账，差值 ≥ 收益门槛；
2. P1 的融合尝试已否掉（说明不是「少一次 launch」的问题）；
3. 参考实现不是 flash-attn / FlashMLA 这类**已经 IO-aware** 的库；
4. 容差契约允许重排（不是 bitwise）。

**陷阱**：
- 字节账少算「输入被重读」的次数 → 假收益（本仓「快 1.18×」是因为少写 1/3 的活，
  见 `optimization-rules.yaml` R2 的教训）；
- 碎片化访问（gather / 非对齐）把省下的字节又还回去；
- 把「参考已优化过」当「还有空间」——先读卡的 `baseline_ref`。

#### 2.2 `online-statistics` —— 在线统计量（running max/sum + 重缩放）

**原理**：把「先扫一遍求 max/sum，再扫一遍归一化」改成单遍在线更新：
维护 `(m, s, out_acc)`，新块到来时用 `m_new = max(m_old, x)`、
`s_new = s_old·exp(m_old−m_new) + exp(x−m_new)` 重缩放。典型是 online softmax。

**数学等价性（本模块最强调的一条）**：**严格等价，不是近似。**
online 重缩放不引入任何截断/抽样，最终结果与两遍实现同属一个数学定义。
但**数学等价 ≠ 浮点位级相同**：重缩放次数越多，与两遍参考的舍入差越大。
验证按契约容差走，但不许因为「容差内」就把它归类成近似——近似是「定义变了」，
本条没有。**写不出这条区分的人，不许做本类。**

**本卡/本机可行性**：
- 目标算子：softmax / paged decode / 需要行内 max+sum 的 norm。
- 本仓 `attention.md` 已记：causal 工作量减半但耗时只降到 0.60，
  差的 0.10 来自三角边界的半块——先确认参考的 online 路径是否已覆盖目标形状。
- 归一化类算子天花板 ≈ elementwise 峰值 × 0.75（`bottleneck-surfaces.yaml`
  family_note），online 化省的是扫描趟数与中间态，不改变这个天花板。

**判据**：
1. 语义里确实有「先求 max、再归一化」或「先求 sum、再乘回」的两遍形态；
2. 当前实现物化了中间态，或需要额外一趟 kernel；
3. 参考不是「已经 online」的实现（卡面 `math` 里若写着「分块在线 softmax」，
   先确认那是参考的行为还是只是数学定义）。

**陷阱**：
- **mask 边界**：全 mask 行的 `-inf` 参与 running max → `-inf − (-inf) = NaN`，
  必须显式处理（本模块 verification 的 boundary 第一条）；
- 空块 / 单元素块退化：重缩放公式在块大小为 0 时除零；
- 误差随序列长度单调增长：必须记「误差-长度曲线」，不能只验主形状；
- 把「数学严格等价」误读成「bitwise」，测试写错。

#### 2.3 `sram-tiling` —— 让中间结果留在片上

**原理**：按片上容量（LDS / VGPR）切块，块内中间结果在片上消费完再写回，
避免每块都走 HBM。原型是 FlashAttention / FlashMLA 的分块。

**本卡/本机可行性**：
- 本机 LDS 容量与驻留档位是**硬约束**：本仓实测 `128×128×BK64×2stage` 的
  LDS 64KB 把 resident 卡在 1 CTA/CU（`op-moe-layer-l1/roofline.json` 的
  `layer_why`），而 PMC 又说 limiter 是 VGPR——**先让 roofline 自洽再切**。
- 已踩过的反例：2-stage 双缓冲把 occupancy 16→8 waves，实测 0.65x
  （`op-atlas/families/attention.md` 结构性陷阱）；BK=32 降 LDS 的变体反而慢 2.2%。
- wave 宽按本机目标查（HCU 常见 wave64），**不要套 CUDA warp32 的归约/分块假设**，
  也不要假设所有 HCU 模式都是 wave64——`method_registry.json` 的
  `unsupported_assumptions` 第 2 条明确要求先审查实际 wave 宽。

**判据**：
1. 计算可按块分解且块间足够独立；
2. 能同时写出 HBM 流量账与 LDS/VGPR 预算表（装得下块 + 双缓冲）；
3. 重切后 occupancy 不降档，或 HBM 降幅能覆盖 occupancy 损失（写清判据）。

**陷阱**：
- tile 变大 → LDS/VGPR 爆 → occupancy 降档，净负；
- 尾块 padding 浪费吃掉落盘收益；
- 把「LDS bank 冲突率降低」当收益——本仓 mqa-logits 实测冲突可归零但墙钟仅 0.5%
  （`bottleneck-surfaces.yaml` dead_ends）；
- 只降 LDS 不动流水不够（BK=32 反例）。

#### 2.4 `recompute-for-memory` —— 重计算换显存

**原理**：不保存中间激活，反向时重算；用 FLOPs 换显存/带宽。
原型是 activation checkpointing。

**本卡/本机可行性**：
- **本仓以单 kernel 前向优化为主**（卡面 `layer: kernel`），没有反向图 ⇒
  本类在绝大多数卡上**不适用**。把它写成「可选」是防止误用，不是推荐。
- 适用场景是 `layer: engine` + 训练/多消费者图，且实测证明压力来自「保存中间态」。

**判据**：
1. 存在反向 / 可重计算的激活生命周期；
2. 实测证据表明压力来自保存中间态（不是带宽/算力本身）；
3. 重算 FLOPs 成本 < 省下的字节成本（cost_account，参照
   `candidates.md` 的 `cost_account` 格式）。

**陷阱**：
- **RNG 语义**：dropout / 随机 mask 重采样 ⇒ 数学上就不等价（最隐蔽）；
- compute-bound 时净负；
- 多消费者中间态被重算多次，成本账翻倍。

#### 2.5 `associative-reorder` —— 结合律/分配律重排

**原理**：用结合律/分配律把长归约或串行依赖拆成可并行的多段：
split-K 的部分和、tree reduction。数学等价；**浮点结合律不成立** ⇒
与参考不 bitwise，必须在容差内并记录求和顺序变化。

**本卡/本机可行性**：
- split-K 在**短 K** 上是负收益：本仓 K=1024 已三票否决
  （`method_catalog.md` §八）；persistent scheduler +18.6% 慢。
- 适用前提是 latency-bound / grid 欠填有实测证据（`SQ_WAVES` 低、`CU_ACTIVITY` 低），
  不是「看起来可以拆」。

**判据**：
1. 存在可结合的归约（K 维求和、树形归约、combine）；
2. 容差允许重排（bitwise 契约禁用）；
3. 拆开后并行度上升，且部分和物化 + 合并开销 < 收益；
4. 成本账 verdict 必须是 `net_positive`；`neutral/net_negative` 直接判 refuted，
   **不消耗实验轮次**（`candidates.md` 的纪律）。

**陷阱**：
- 短 K 上归约开销 > 并行收益（本仓实测）；
- 部分和物化多一趟 HBM → memory-bound 时净负；
- 原子累加争用 → 更慢；
- 把「数学等价」当「bitwise」，或者反过来用「容差内」掩盖「归约定义被换成近似」。

#### 2.6 `block-sparse-compute` —— 只在非空块上算（含 MoE dropless）

**原理**：把「按最大形状算、空的 padding 掉」改成「只对非空块调度」。
原型是 MegaBlocks 的 dropless MoE；attention 里对应 causal 三角块跳过与
稀疏 mask 跳块。

**本卡/本机可行性**：
- MoE 卡天然是候选：本仓 `moe-layer-l1` 的 contract 有 `E`（专家维），
  padding_waste 实测 7.8%（roofline.json）——但要先算「跳过比例 vs 索引税」。
- 本仓反例：gather 压缩单 kernel 快 0.84%，端到端反而慢 3.2%
  （`strategy_memory.json`）⇒ **端到端才是判据**。
- 稀疏 mask / causal：attention 卡已记「causal 工作量减半但耗时只降到 0.60」，
  说明半块浪费真实存在——但对齐三角边界需要块粒度配合。

**数学等价性**：**严格等价，不丢 token。** 只允许跳过数学上为空的块
（mask=0 / 无 token / 三角外）。**不许**用近似稀疏（top-k 截断、容量溢出丢 token）
换速度——那属于 `approx`，本模块不收。

**判据**：
1. 存在可跳过的工作（MoE 路由 / 稀疏 mask / causal / 高 padding 率）；
2. 跳过比例足够高（跳过的工作 > 索引/元数据开销）；
3. 负载均衡与容量因子有处理（dropless：不丢 token）。

**陷阱**：
- 丢 token（容量因子/溢出）→ 严格不等价（最危险、最难发现）；
- 索引/gather 开销吃掉稀疏收益（本仓有先例）；
- 负载不均 → 尾块主导；
- 块太细 → 调度开销；块太粗 → 跳过比例低。

#### 2.7 `precision-reorder` —— 精度重排

**原理**：在误差预算内重新分配每个环节的精度：累加器 fp32 保精度、
存储/传输 bf16/fp8 省字节、必要处升回。字节 ∝ 位宽，算力受低精度 MMAC 支持。

**本卡/本机可行性**：
- 本机低精度路径**必须 target probe**：`method_registry.json` 的
  `compute.mixed_precision_fp8_bf8` 明确 `requires_target_probe: true`，
  且 `precision_scope` 写着「不要从这条推断其它格式」；表格/源码 ≠ 可用。
- 本仓最贵的教训：**换 dtype 反而慢**——sparse_fp8 的 `BLOCK_M=16` 让每个
  M-block 各读一遍 topk KV，`h_q=64` 时 NMB=4，字节比 bf16 还多
  （`candidates.md` 反直觉清单）。先手算「行宽 × M-block 数」。

**判据**：
1. 契约容差明确（rtol/max_abs/cosine），不是 bitwise；
2. 目标机存在低精度路径（target probe 过）；
3. 误差预算逐项可证（累加/存储/传输各自上界），留安全余量。

**陷阱**：
- 字节没省反增（分块重复读）；
- 精度门过了但**选择类输出**变了（top-k 边界平局、argmax）；
- 目标机路径不存在（表格 ≠ 可用）；
- 误差预算只算主形状，边界形状炸。

#### 2.8 `math-identity` —— 数学恒等变换

**原理**：用恒等式去掉冗余计算或中间态，且**不引入任何近似**：
softmax 平移不变性 `softmax(x+c)=softmax(x)`、`(A+B)C=AC+BC` 反向使用、
log-sum-exp 合并等。数学严格等价，浮点上可能更稳。

**本卡/本机可行性**：
- attention/norm 卡上最容易落地的是 max-shift（softmax 减最大值）——
  但**先确认参考是否已经做了**（若已有，本条零收益）。
- 本仓实测「删掉一大块 VALU 只换回 1.1%」（`candidates.md`）⇒ 恒等式省下的
  运算量小的时候会被带宽/发射墙吃掉，别期待大收益。

**判据**：
1. 能写出一条减少操作数且不改变结果的恒等式；
2. 可代数证明，不依赖近似；
3. 浮点下不更差（最好更稳）。

**陷阱**：
- 恒等式在浮点下不成立（结合律）⇒ 需要额外容差论证；
- 数学上省了但被内存墙/发射限制吃掉；
- 隐藏语义变化（平移后 max 变化影响下游选择）；
- **把近似混进恒等式**（exp 多项式近似、1/√x 近似）——那是另一类，本模块不收。

---

### 三、反面教材：创新算法的常见失败

> 这些不是假想，是本仓实测教训或本模块明确要防的形态。
> 每条都对应 YAML 里某个 `refuted` 或 `verification` 字段。

#### 3.1 数值不等价（最贵的一类）

| 形态 | 机制 | 防法 |
|---|---|---|
| 把近似当等价 | top-k 截断 / 抽样 / exp 多项式近似，产物名写「等价实现」 | `math_equivalence.mode` 必须是 `approx`；本模块不收 |
| 求和顺序变了却说 bitwise | split-K / 在线重缩放 / 分块累加都会改末位 | 契约 bitwise 时禁用本模块；否则按容差验并记录顺序变化 |
| mask 边界 NaN | 全 mask 行的 `-inf` 参与 running max | boundary 用例强制包含「全 mask 行」 |
| dropout 重采样 | 重算时不复用 mask | recompute 类强制验「同 seed 两次一致」 |

#### 3.2 精度损失（容差内不代表没坏）

- **选择类输出**：top-k / argmax 在精度边界上会翻转——精度门（cosine）过了，
  下游选择却变了。`precision-reorder` 必须单独验选择类输出。
- **误差随规模爆炸**：只验主形状不够，要记误差-长度/误差-规模曲线。
- **分母漂移**：本仓最贵的一次错是「分母换了没写」
  （`libraries.md` 开头纪律）；报百分比必须同句写峰值来源与测法。

#### 3.3 边界处理错

分块 / 在线 / 稀疏算法的第一杀手是边界：

- 尾块（形状不是 tile 整数倍）漏算或重复算；
- 空块 / 单块退化（除以 0、重缩放公式失效）；
- 全 mask 行、空专家、路由全 0 行；
- 序列长度 1、batch=1、K 不能整除 split 数。

**判据**：verification 的 `boundary` 用例不是可选项。没跑边界的等价性 = 没验。

#### 3.4 假收益（账算错）

- **少算输入重读**：本仓「快 1.18×」是少干 1/3 的活（`optimization-rules.yaml` R2）；
- **只算 kernel 内字节**：gather 压缩单 kernel 快 0.84%、端到端慢 3.2%；
- **把「少一次 launch」当「少一趟 HBM」**；
- **历史数字跨会话比**：同一 kernel 两次会话差 10%（`candidates.md`）。

#### 3.5 occupancy / 资源倒退

- 2-stage 双缓冲 16→8 waves，0.65x（`attention.md`）；
- LDS 64KB 把 resident 卡在 1 CTA/CU，降 tile 反而慢 2.2%；
- roofline 自相矛盾时照叙述做，慢 63.7%/87.8%（`OPTIMIZATION-SOP.md` §4.1）。

#### 3.6 重复实现（参考已经做过）

- baseline 是 flash-attn 时再提 io-aware 重写；
- 卡面 `math` 写了「分块在线 softmax」还提 online softmax。
**判据**：动手前读卡的 `baseline_ref` / `variants` / `math`，并回答
「参考到底做没做这件事」。

#### 3.7 把算法问题当参数问题（反向也有）

- 用创新算法解决「P2 就能解决」的问题：例如只是一次 launch 开销，
  却去写 IO-aware 重写；
- 反过来，P0–P3 没做完就上算法（本模块 gate 的核心要防的形态）。

---

### 四、与现有 31 个方法的关系

`method_registry.json` 的 31 个方法解决的是「**同一份计算怎么组织得更快**」：
触发指标（PMC）、优先级、耦合组、requires_target_probe。本模块解决的是
「**这份计算本身该写成什么**」。两者不是竞品，是**上下游**：

```
roofline(binding) → method_options(31 方法，P1–P3)
                        │
                        ├── 有 ★ 命中 / 有结构空间 ⇒ 按方法做，不进本模块
                        └── 全被证伪（gate） ⇒ innovate.py(8 类算法级重写)
```

#### 4.1 映射表（YAML 里每条 `related_methods` 的出处）

| 创新算法 | 关联方法（method_registry id） | 关系 |
|---|---|---|
| `io-aware-rewrite` | `memory.epilogue_fusion` / `memory.aligned_layout_transform` | 方法在**同一次计算内**省字节；本条重写**整条数据流** |
| `online-statistics` | `latency.reduce_barrier` / `latency.wavefront_shuffle_ds_bpermute` | 方法削 barrier/shuffle 开销；本条把**两遍变一遍** |
| `sram-tiling` | `memory.lds_tiling` / `memory.lds_bank_conflict` | 方法调 LDS 布局；本条决定**中间态留在片上还是落 HBM** |
| `recompute-for-memory` | —（无对应） | 31 条里没有「重算换显存」；本条是训练/多消费者图专用 |
| `associative-reorder` | `latency.split_k_streamk` / `latency.persistent_scheduler` | 方法就是 split-K/persistent 的实现；本条是**为什么要拆、拆了等价吗** |
| `block-sparse-compute` | —（无对应） | 31 条里没有「稀疏跳过」；这是工作集变化，不是代码组织 |
| `precision-reorder` | `compute.mixed_precision_fp8_bf8` / `memory.vectorized_global_access` | 方法调精度路径；本条重排**每个环节的精度分配**并写误差预算 |
| `math-identity` | —（无对应） | 31 条里没有恒等变换；这是数学层 |

#### 4.2 什么时候「方法层结论」应该升级成创新算法

`method_options.py` 的输出里有 `blocked_by`（缺特性 / 已实测否掉）。出现下面
三种 `blocked_by` 时，才该考虑本模块：

1. **一整族方法都因同一机制被否**（例如所有 tiling 参数全平）——
   说明瓶颈不在「怎么切」，在「切了也还在搬同样的字节」；
2. **触发指标全部「未采到/不适用」** —— 说明方法注册表覆盖不到这个形态；
3. **`known_refuted` 里出现 `latency.split_k_streamk` 这类结构性方法**，
   且创新算法的 `related_methods` 命中它 —— 本模块会把它列成 `refuted_in_card`
   警告（「本卡已实测否掉关联方法 X，除非形态不同否则别重试」）。

#### 4.3 创新算法不能替代的东西

- 不能替代 `loop.py run` 的 **must_beat 收益门**与 **accuracy 门**；
- 不能替代 `candidates.yaml` 的候选登记（`change_scope` / `cost_account` /
  `expected_evidence`）；
- 不能绕过 `docs/workflow/OPTIMIZATION-SOP.md` 的八步闭环——本模块只在 ④「生成候选」
  那一步提供一个**新的候选来源**，其他步骤照走。

---

### 五、验证清单（每条创新算法必须全过）

> 机器可读版在 YAML 的 `verification:` 段。这里是人的检查顺序。

```
□ 1. 等价性类型写清了吗？ strict / tolerance / approx（本模块不收 approx）
□ 2. 对 fp32 参考对拍了吗？ 全 shapes + 边界形状，报 max 误差不是均值
□ 3. 边界用例过了吗？ 尾块 / 空块 / 单块 / 全 mask 行 / 空专家 / 极端值
□ 4. 字节账对上了吗？ 手算 bytes 两列 × PMC 实测（TCC_MISS×128B / 墙钟）
□ 5. 资源账对上了吗？ LDS / VGPR / occupancy 预算表 × inspect_so 实测
□ 6. 端到端过 must_beat 了吗？ 同口径 + 收据；单 kernel 快不算
□ 7. 归因了吗？ 改了什么、省了什么字节/运算，能单独指出来
□ 8. 有回退路径吗？ 等价性失败/精度失败时能退回原实现（不许只能前进）
```

**bitwise 的写法**：只有「同精度、同顺序、同实现」才承诺 bitwise。
其它情况一律写「不承诺 bitwise，按契约容差验」——把不确定性写出来，
比假装 bitwise 安全。

---

### 六、待核实清单（todo）

> 本模块只用仓库内资料 + 一般知识写成；以下内容**没有原文可查**，
> 标记为 `todo: 待核实`，不许当结论引用（YAML 里对应 `exemplars[].todo`）。

1. **论文归属与数字**：FlashAttention / online softmax 的原始论文标题、年份、
   作者、宣称倍数——本仓无原文，一条都没写具体数字。
2. **MegaBlocks 的块分配/容量处理细节**：本仓只有 MoE 库画像（libraries.md §5），
   没有 dropless MoE 原文。
3. **FlashMLA 在目标 gfx 上的入口与限制**：本仓 `libraries-bounds.md` 记了
   H≥64 崩的现象（根因未查明），具体可用形状必须以本机 probe 为准。
4. **目标机低精度路径（fp8/bf8/tf32）的指令形态**：`method_registry.json` 明确
   要求 target probe，且 precision_scope 不许外推。
5. **本机各形状上的实际收益**：本模块**没有跑任何基准**（GPU 忙），
   所有 `expected_gain` 都只写机制与上界，没有具体倍数。
6. **各创新的失败案例**：`online-statistics` / `math-identity` 的 `refuted`
   为空数组表示「未收集到」，不是「没有失败案例」——新增失败必须回填。

---

### 七、引用

- 机器可读：`Plugins/ops/op-atlas/algorithmic-innovations.yaml`
- CLI：`scripts/innovate.py`
- 瓶颈→手法：`Plugins/ops/op-atlas/bottleneck-surfaces.yaml`
- 31 方法：`Plugins/ops/references/method_registry.json` / `method_catalog.md`
- 结构变换八类：`Plugins/ops/op-atlas/optimization-rules.yaml`
- 库画像与边界：`Plugins/ops/skills/op-stack-design/references/libraries.md` §7 /
  `Plugins/ops/skills/auto-iteration/references/libraries-bounds.md`
- 候选纪律：`Plugins/ops/skills/auto-iteration/references/candidates.md`
- 工作流标准：`docs/workflow/OPTIMIZATION-SOP.md`

---

## 第三部分 · 重叠结论的准入（原 `overlap-admissibility.md`）

> 这一条解决的不是「怎么测重叠」，是「什么样的重叠结论才算数」。
> 它是**方法类**判据，不是实现类——写在这里，由脚本强制。

### 为什么需要它

「重叠」类结论最容易出两种错：

1. **把噪声当重叠**：两侧耗时量级差太远，小的一侧被大的一侧的抖动淹没
2. **把「两边各自变快了」当重叠**：只看总时间下降，不看是否真交错

本项目两次踩过第 1 种：阶段 3 用 1GB copy(1.6ms) 配 8192 GEMM(27.5ms)，
同机器两次跑出 92% 与 0%；阶段 4 对照组用 512MB D2H(17.4ms) 配
routed(0.31ms)，窗口占 1.8%，测出 18.4%——全是噪声。

**同一个坑两次，说明教训只写成文档是不够的，必须固化成检查。**

### 准入条件（硬）

#### A1 两侧耗时比必须落在 [0.2, 5]

```
ratio = min(t_a, t_b) / max(t_a, t_b)
ratio < 0.2  ⇒ 拒绝出结论（报 WAIVER 也不够，先调量级）
ratio ∈ [0.2, 5] ⇒ 可以出
```

**为什么是 0.2**：窗口 = min(t_a, t_b)。当 ratio=0.2 时，窗口是总量的 1/5，
而实际测量噪声通常在 1-2%，此时信噪比 ≥10，结论可信。ratio 低于 0.2 时
信噪比迅速恶化——实测 ratio=0.018 时，同一配置两次结果差 5 倍。

#### A2 必须有对照组

「A+B 不重叠」这种阴性结论，必须同时给出一个**已知能重叠**的对照
（如 D2H + GEMM），证明测量方法本身有效。

否则无法区分「真的不重叠」和「测量方法测不出重叠」。

#### A3 分母用 min，不用 (串行和 - max)

```
重叠度 = (串行和 - 并行) / min(t_a, t_b)
```

物理上「最多能隐藏多少」就是较小那一侧的全部耗时。
用 (串行和 - max) 会在串行测量因干扰偏大时算出 >100%（实测 145%），
那不是「重叠得更好」，是分母本身不稳定。

#### A4 结论要区分三种情形

| 重叠度 | 判定 | 含义 |
|---|---|---|
| ≥ 50% | 真重叠 | 小的一侧基本被隐藏 |
| 5%-50% | 部分重叠 | 有收益但不完全 |
| < 5% | 无重叠 | 两边各跑各的（同引擎争用） |

### WAIVER 的边界

确实无法让两侧等量级时（例如待测的一侧本身就是固定的 0.3 ms 小 kernel，
而唯一能重叠的 partner 是 GB 级 D2H），可以写 WAIVER，但**必须**说明：

```yaml
waiver:
  reason: "为什么量级不匹配无法避免"
  noise_argument: "为什么在这个量级差下噪声不影响结论"
  cross_check: "用什么独立证据佐证（如 PMC 计数、kernel 时间线）"
```

**没有这三项，WAIVER 不成立。** 光写「量级确实不同」不算理由。

### 脚本里的实现

`cases/002-moe-pipeline/stage3_overlap.py` 与 `stage4_shared.py` 都有
`assert_window(ta, tb)`：ratio 越界直接 `sys.exit(2)`，不产出 result.json。
要 WAIVER 必须显式传 `--waiver-reason` 等三个参数。

### 这是方法类失败，不是实现类

登记在 `references/candidates.md` 的「附：失败分类 → 方法类失败」一节。
区别：
- 实现类失败 → 改代码重试
- **方法类失败 → 先修测量方法，否则重试多少次都是噪声**
