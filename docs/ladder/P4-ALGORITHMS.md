# P4 创新性算法设计：重定义「计算的物化边界」

> 业主 2026-12-04 口径：
> 「创新性算法 比如说 mhc / mega / mega moe / flash attn 这种用数据加载重叠计算的思想」
> 「不仅仅是重叠，还有**最终结果不变** —— flash attn 不就是通过公式推导、最终结果不变吗」
> 「还有**减少中间数据落地**」
> 「注意两条线，**语言晋升** 和 **P 晋升**，这两个我们都需要有的，不冲突」
>
> 本文档把上述碎片整合成一条统一逻辑，并落成机器可读目录
> `Plugins/ops/skills/auto-iteration/references/p4-algorithmic.yaml`（v3）。

**目录**

- [0. 一句话](#0-一句话)
- [1. 统一逻辑：物化边界（materialization boundary）](#1-统一逻辑物化边界materialization-boundary)
- [2. 五层物化边界（优化对象逐级上移）](#2-五层物化边界优化对象逐级上移)
- [3. 公式推导的四种角色（关键区分，别混）](#3-公式推导的四种角色关键区分别混)
- [4. 全景表（技术 → 边界 → 机制 → 推导角色 → 关键数据）](#4-全景表技术--边界--机制--推导角色--关键数据)
- [5. 演进线索（为什么这条线是连贯的）](#5-演进线索为什么这条线是连贯的)
- [6. 落成候选：字段契约](#6-落成候选字段契约)
- [7. 怎么验（引擎侧判据，全部机器可核）](#7-怎么验引擎侧判据全部机器可核)
- [8. 反作弊（硬约束）](#8-反作弊硬约束)
- [9. 两条独立轴（重申，别耦合）](#9-两条独立轴重申别耦合)
- [10. 本仓落点（现在能做 / 不能做）](#10-本仓落点现在能做--不能做)

---

## 0. 一句话

**P4 不是「再调一轮参数」，而是重新划定「什么需要被物化、什么不需要」——
从而消除某个层级的瓶颈。**

P0–P3 是把现有实现「调到硬件顶」：换库、融合布局、执行配置、ISA。
它们的优化对象是**同一个执行形态内的参数**。
P4 优化对象是**执行形态本身**：把某个中间结果从「必须落地」改成「不必落地」。

---

## 1. 统一逻辑：物化边界（materialization boundary）

「物化」= 把中间结果写到某个可寻址的存储层级，之后还能再读它。

```
寄存器  →  LDS/共享内存  →  L2  →  HBM  →  跨 rank 网络
   ↑            ↑            ↑       ↑          ↑
 片内          片内         片间    设备内      设备间
```

每跨一级边界落地，就付四类成本之一：

| 成本 | 何时产生 |
|---|---|
| **launch 开销** | 两个 kernel 之间必须切一次 |
| **中间张量写回** | 上一步的输出要落地才能被下一步读 |
| **HBM 往返** | 中间量大到片上放不下 |
| **跨 rank 序列化等待** | 通信与计算不能重叠 |

**P4 = 把某个边界上的物化删掉 / 推迟 / 换成片上传递。**

三类典型手法与本文三条核心思想一一对应：

| 手法 | 对应思想 | 消除的成本 |
|---|---|---|
| 融合（fusion） | ③ 减少中间落地 | 中间张量写回 + launch |
| 分块流式（tiling + online） | ③ + ① 等价变换 | HBM 往返 |
| 持久 kernel / 波次交错 | ② 加载与计算重叠 | 跨 rank 序列化等待 + launch 空隙 |

---

## 2. 五层物化边界（优化对象逐级上移）

| 层 | 被重定义的边界 | 代表技术 | 消除什么 | 本仓落点 |
|---|---|---|---|---|
| **L1 kernel 内** | 同一 kernel 内多阶段之间 | **MHC / MegaMHC** | 碎片化 launch + 残差处理中间写回 | `mhc-post-l1`（`hc_post`）|
| **L2 跨 kernel / 跨设备** | kernel 之间、rank 之间 | **MegaMoE** | 跨 rank 通信的串行等待 | MoE 卡（`op-moe-*`）|
| **L3 算法级** | 算法内部的中间量 | **FlashAttention** | N×N 注意力矩阵的 HBM 往返 | `op-flash-mla` / `mla-sparse-*` |
| **L4 模型结构级** | 模型源码里的循环/算子边界 | **TALOS** | kernel 之间的结构级空转 | 编排层（`scripts/advance.py` / `nextstep`）|
| **L5 表示级** | 「进入执行形态之前」的表示 | **VHA** | KV cache 与 head 的刚性绑定 | 模型/卡设计层（超出单卡优化范围）|

> **这五层是可叠加的，不是互斥的**：MoE 卡可以同时在 L2（MegaMoE 风格流水）
> 和 L3（分块流式）上做；mHC 卡可在 L1（post+pre+RMSNorm 融合）和 L2（与相邻
> attention 出口融合）上做。**判据先问：瓶颈落在哪一层？**

---

## 3. 公式推导的四种角色（关键区分，别混）

「用公式推导」在不同技术里做的事完全不同 —— **写成候选时必须说清是哪一种**，
否则等于没论证。

| 角色 | 代表 | 推导在做什么 | 候选必须提供什么 |
|---|---|---|---|
| **定义性**（definitive）| **FlashAttention** | online softmax 的递推式**定义**了算法；用不变量归纳证明分块结果 = 全局 softmax | 递推式（m/l/O 更新）+ 归纳证明（不变量：遍历完 k 个块后累加器等于前 k 块的精确 softmax 统计量）|
| **约束性**（constraining）| **MegaMoE** | 推导给的是**调度可行性的边界**：wave 太小喂不满 SM、太大则 L1/L2 working set 超 L2；共享 pool 容量公式；token 总数对齐到 `lcm(8,16,32,64,96,128,192)=384` ⇒ 任意 BLOCK_M 下每个 expert 段起点都落 tile 边界 ⇒ 不需要额外 permute | 容量/对齐公式 + 「为什么这个对齐能让 grouped GEMM 免 permute」|
| **验证性**（verifying）| **MHC / MegaMHC** | 推导**不定义新算法**，只负责证明「融合后逐位相同」：要求表达式顺序与参考实现（AITER）一致 ⇒ bit-identical | 与参考实现的对拍（bit-identical 或给误差）|
| **指导性**（directive）| **VHA** | 线性等价变换可**折叠**：Q Premix + Linear Postmix 无非线性 ⇒ 推理时可折进已有投影层 ⇒ 等价于标准 GQA-2，复用全部 GQA 优化 | 折叠等价证明（无非线性即可折叠）+ 变换前后数值对照 |

> **一句话**：公式推导不是统一的「数学证明」，而是**与所改执行边界精确对应的
> 形式化工具**。FA 的推导让算法成立；MegaMoE 的推导让调度可行；MHC 的推导让
> 融合可信；VHA 的推导让表示变换可折叠。

---

## 4. 全景表（技术 → 边界 → 机制 → 推导角色 → 关键数据）

| 技术 | 被消除/重定义的物化边界 | 核心机制 | 推导角色 | 关键数据（**上游/文献值，只能进 expect_basis**）|
|---|---|---|---|---|
| **MHC（MegaMHC）** | kernel launch 与残差处理中间写回 | post mix + collapse + pre(RMSNorm) 融合为单 kernel（vLLM `mhc_fused_post_pre_delayed_rmsnorm` / TileLang `mhc_fused_post_pre_tilelang`）| 验证性（bit-identical）| 消除碎片化 launch；stock 实现 ~250 ops/call × 90 calls/token，38.7 ms/token（Arc B390）|
| **MegaMoE** | 跨 rank 通信的串行等待 | persistent kernel + **wave + 两相位状态机**（先发完一个 wave 的 L1 块，再切 L2）；Dispatch/Linear1/SwiGLU/Linear2/Combine 融成一个 | 约束性（wave 边界 + pool 对齐）| 单 kernel 内通信与 GEMM 重叠；上游：ROCm Primus MegaMoE / CANN `mega_moe` |
| **FlashAttention** | N×N 中间矩阵的 HBM 往返 | tiling + online softmax，N×N 从不落地 | 定义性（递推 + 归纳）| N×N 中间量占 **97%** 访存；流量 O(N²)→O(N) |
| **TALOS** | kernel 之间的结构级空转 | Agent **直接编辑 PyTorch 模型源码**，在数值等价契约下重构循环结构 | 数值等价契约 | 生产排序模型 step **−27.8%**；4 个公开模型 **2.22×–3.29×** |
| **SATLLM** | 稀疏与量化被当两个独立后处理 | 非结构化剪枝 **与** 三值权重聚类**协同**，定制 BitLinear 引擎 | 压缩比 ↔ 能力 trade-off | **9.42 TOPS/W**；vs V100 **42.41×** |
| **VHA** | KV Cache 与 head 表示的刚性绑定 | Q Premix + Linear Postmix，减半物理 head 恢复虚拟多样性；无非线性 ⇒ 推理可折叠 | 指导性（线性等价可折叠）| KV Cache **−4×**（vs GQA-8）；FLOPs **−7.9%**；0.6B–8B 一致超 GQA |
| **Tawa** | 手工 warp 编排 | `aref` IR → 自动生成 warp-specialized 代码（生产者/消费者划分 + 流水）| 数据流依赖分析 | 自动重叠 TMA 加载与 WGMMA 计算 |
| **MoonPoly** | 静态编译在动态形状下的僵化 | 离线微内核生成 + 在线聚合；成本模型选择聚合方案 | 成本模型 | vs cuBLAS **1.27×**；动态 GEMM vs Nimble **7.54×** |
| **StreamAlloc** | 默认流同步串行 | 上下文敏感数据流分析 → 自动把同步传输/launch 转异步并分配到合适的流 | 同步安全性验证 | 自动识别几乎全部 sync→async 机会 |

> ⚠️ **上表右列全是上游/文献值，只能作为 `expect_basis`，不许当本仓实测结论。**
> 本仓的结论必须来自 `runs/loop/*.jsonl` 的实测记录。

---

## 5. 演进线索（为什么这条线是连贯的）

```
L1 kernel 内融合（MHC）→ L2 跨设备通信重叠（MegaMoE）→ L3 算法级 HBM 消除（FA）
→ L4 模型结构重构（TALOS）→ L5 表示层重设计（VHA）
```

优化对象逐级上移，但每一层做的是同一件事：
**判断当前瓶颈在哪一层，然后在该层重新划定「什么需要被物化」。**

这条线索对引擎的直接含义：

| 层 | 引擎该问的问题 | 对应判据 |
|---|---|---|
| L1 | 这两个阶段能不能进同一个 kernel？ | kernel 数（GRBM_COUNT）下降、中间张量零 HBM 流量 |
| L2 | 通信/加载能不能与计算重叠？ | 计算利用率与带宽利用率**同时**上升（不是一升一降）|
| L3 | 这个中间量能不能不落地？ | HBM 字节数按理论量级下降 |
| L4 | 模型写法本身是否造成空转？ | 端到端 step 时间 vs kernel 时间之和的差值 |
| L5 | 表示能否在执行前折叠？ | 折叠后数值对照 + 执行形态不变 |

---

## 6. 落成候选：字段契约

P4 候选 **必须**带这些字段（缺一条 → 候选有效性不成立）：

```yaml
- id: p4-algo-mega-kernel
  level: P4
  direction: algo.overlap.mega-kernel
  # ── 边界：改哪一层的物化 ──
  boundary_layer: L2                 # L1|L2|L3|L4|L5
  boundary_redefined: "层内 4 个 kernel 的中间张量往返 → 片上传递（持久 kernel）"
  # ── 推导角色：必须说清是哪一种 ──
  derivation_role: constraining      # definitive|constraining|verifying|directive
  algorithm_change: "…从什么算法/结构 → 换成什么…"
  # ── 等价性论证 ──
  equivalence: bit_exact             # bit_exact|bit_exact_math|within_tolerance|statistically_equivalent
  equivalence_arg: "只改调度不改算术顺序 ⇒ 与基线逐位一致"
  # ── 收益量级依据（只能是上游/理论，不许当实测）──
  expect: "-15%"
  expect_basis: "消掉的中间往返字节数 + 消掉的 launch 数"
  # ── 怎么验 ──
  validation: ["PMC: kernel 数下降", "中间张量零 HBM 流量", "端到端 < 分段之和"]
  fallback: impl-a
  language: triton                   # 语言轴独立，可选
```

**推导角色 ↔ 等价性要求的对应**：

| derivation_role | 必须的 equivalence | 说明 |
|---|---|---|
| `definitive` | `bit_exact_math` | 给递推式 + 归纳证明 |
| `constraining` | `bit_exact` | 只改调度，逐位一致 |
| `verifying` | `bit_exact` | 与参考实现对拍逐位相同 |
| `directive` | `bit_exact_math` 或 `within_tolerance` | 折叠等价证明 / 给误差 |

> 引擎侧**不代写** `equivalence_arg` —— 等价性论证必须由候选自己给，
> 这是 P4 与「拍脑袋说更快」的分界线。

---

## 7. 怎么验（引擎侧判据，全部机器可核）

| 判据 | 数据来源 | 用来证明 |
|---|---|---|
| **kernel 数下降** | PMC `GRBM_COUNT` | L1/L2 融合生效 |
| **HBM 字节下降** | PMC 读写字节 | L3 消除中间落地 |
| **launch 数下降** | 端到端计时分解 | L1 消除 launch |
| **计算/带宽利用率同时上升** | PMC 综合 | L2 重叠（不是此消彼长）|
| **SASS 里有异步拷贝 + waitcnt 深度 > 0** | `scripts/tools/isa_probe.py` | 真的在飞 |
| **bit-identical 对拍** | `loop.py run` 的 acc 结果 | L1/L2/MHC 类融合 |
| **端到端 < 分段之和** | `loop.py run` 与分段计时 | 重叠真的发生 |

---

## 8. 反作弊（硬约束）

1. **上游/文献数据不许当本仓实测**：只能进 `expect_basis`，结论必须来自账本。
2. **推导角色必须写清**：不许只写「我推导了」；每种角色有对应的必填项（见 §6）。
3. **`equivalence_arg` 不许空泛**：`bit_exact` 要求真跑对拍；`within_tolerance` 要求给数；
   `statistically_equivalent` 要求给分布与置信。
4. **不许把「调参没试」写成「算法没空间」**。
5. **引用上游必须写 `source`**：不许把别人的算法当自己的。
6. **缺证据记「未验证」**，不许写成 ACCEPTED。

---

## 9. 两条独立轴（重申，别耦合）

| 轴 | 档位 | 谁驱动 |
|---|---|---|
| **P 轴**（本文档）| P0 → P1 → P2 → P3 → **P4** | 同层无进展（E1）/ 形态到顶（E4）→ 提层 |
| **语言轴** | triton → tilelang → hip → asm | 结构天花板（E2/E3/E5/E7）→ 提档 |

**P4 + triton 合法；P2 + hip 也合法。** 任一轴晋升都不"消耗"另一轴。

---

## 10. 本仓落点（现在能做 / 不能做）

| 层 | 本仓能做吗 | 落点 |
|---|---|---|
| L1 kernel 内融合 | ✅ 可做 | `mhc-post-l1`（把 hc_post 融进相邻 epilogue）；`op-fusion-*` 卡 |
| L2 跨设备重叠 | ⚠️ 单卡可做「加载与计算重叠」，跨 rank 需多卡编排（`harness/arms` 有 8 卡）| `op-moe-*` 卡的 expert 流水 |
| L3 算法级 HBM 消除 | ✅ 可做 | `op-flash-mla` / `mla-sparse-*`（分块流式）|
| L4 模型结构重构 | ⚠️ 超出单卡优化，属编排层（TALOS 类）| `nextstep` / `advance.py` 的循环重构 |
| L5 表示层重设计 | ❌ 超出本仓范围（改模型架构）| 只作为知识记录，不产候选 |

> **诚实边界**：L4/L5 在本仓只登记为「知识 + 判据」，不假装能产候选。
> 能真做的是 L1–L3。
