# 创新算法（算法级重写）—— 人读版

> **模块位置**：`Plugins/ops/op-atlas/algorithmic-innovations.yaml`（机器可读）
> **入口**：`python3 -I scripts/innovate.py --card <卡>`（候选排序 + precondition 判定）
> **一句话**：**传统优化（P0–P3）全部失效时，改「算法写出什么、读写多少」，
> 而不是继续调 tile / stage / occupancy。**
>
> **纪律**：本模块只收「数学上等价、能对 fp32 参考验」的重写。
> 写不出等价性要求与验证方法的条目，不许进表；只能靠近似换速度的，不进本模块。

---

## 一、什么时候用（P0–P3 全失效的判据）

### 1.1 先过 gate，再谈候选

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

### 1.2 什么时候「连最后手段也不许用」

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

### 1.3 和「深度优化」的边界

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

## 二、八类思想逐条展开

> 每类的机器可读条目在 `algorithmic-innovations.yaml`（含 preconditions /
> math_equivalence / verification / refuted / exemplars）。
> 本节给人读：原理 → 本卡/本机可行性 → 判据 → 陷阱。

### 2.1 `io-aware-rewrite` —— 按 HBM 流量设计算法

**原理**：把「读写多少字节」当第一性目标。对每个工作单元写字节账：
输入读几趟、输出写几趟、中间态是否落盘再读回。原型是 FlashAttention 的
IO-aware 设计（本仓 `op-atlas/families/attention.md` 提到 flash-attn 系，
库画像见 `Plugins/ops/skills/op-stack-design/references/libraries.md` §7）。

**本卡/本机可行性**：
- 收益前提是「当前实现有可消除的 HBM 往返」。本仓已反复证明：
  **少一次 launch ≠ 少一趟 HBM**（`op-optimize/references/candidates.md`：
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

### 2.2 `online-statistics` —— 在线统计量（running max/sum + 重缩放）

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

### 2.3 `sram-tiling` —— 让中间结果留在片上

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

### 2.4 `recompute-for-memory` —— 重计算换显存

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

### 2.5 `associative-reorder` —— 结合律/分配律重排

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

### 2.6 `block-sparse-compute` —— 只在非空块上算（含 MoE dropless）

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

### 2.7 `precision-reorder` —— 精度重排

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

### 2.8 `math-identity` —— 数学恒等变换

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

## 三、反面教材：创新算法的常见失败

> 这些不是假想，是本仓实测教训或本模块明确要防的形态。
> 每条都对应 YAML 里某个 `refuted` 或 `verification` 字段。

### 3.1 数值不等价（最贵的一类）

| 形态 | 机制 | 防法 |
|---|---|---|
| 把近似当等价 | top-k 截断 / 抽样 / exp 多项式近似，产物名写「等价实现」 | `math_equivalence.mode` 必须是 `approx`；本模块不收 |
| 求和顺序变了却说 bitwise | split-K / 在线重缩放 / 分块累加都会改末位 | 契约 bitwise 时禁用本模块；否则按容差验并记录顺序变化 |
| mask 边界 NaN | 全 mask 行的 `-inf` 参与 running max | boundary 用例强制包含「全 mask 行」 |
| dropout 重采样 | 重算时不复用 mask | recompute 类强制验「同 seed 两次一致」 |

### 3.2 精度损失（容差内不代表没坏）

- **选择类输出**：top-k / argmax 在精度边界上会翻转——精度门（cosine）过了，
  下游选择却变了。`precision-reorder` 必须单独验选择类输出。
- **误差随规模爆炸**：只验主形状不够，要记误差-长度/误差-规模曲线。
- **分母漂移**：本仓最贵的一次错是「分母换了没写」
  （`libraries.md` 开头纪律）；报百分比必须同句写峰值来源与测法。

### 3.3 边界处理错

分块 / 在线 / 稀疏算法的第一杀手是边界：

- 尾块（形状不是 tile 整数倍）漏算或重复算；
- 空块 / 单块退化（除以 0、重缩放公式失效）；
- 全 mask 行、空专家、路由全 0 行；
- 序列长度 1、batch=1、K 不能整除 split 数。

**判据**：verification 的 `boundary` 用例不是可选项。没跑边界的等价性 = 没验。

### 3.4 假收益（账算错）

- **少算输入重读**：本仓「快 1.18×」是少干 1/3 的活（`optimization-rules.yaml` R2）；
- **只算 kernel 内字节**：gather 压缩单 kernel 快 0.84%、端到端慢 3.2%；
- **把「少一次 launch」当「少一趟 HBM」**；
- **历史数字跨会话比**：同一 kernel 两次会话差 10%（`candidates.md`）。

### 3.5 occupancy / 资源倒退

- 2-stage 双缓冲 16→8 waves，0.65x（`attention.md`）；
- LDS 64KB 把 resident 卡在 1 CTA/CU，降 tile 反而慢 2.2%；
- roofline 自相矛盾时照叙述做，慢 63.7%/87.8%（`OPTIMIZATION-SOP.md` §4.1）。

### 3.6 重复实现（参考已经做过）

- baseline 是 flash-attn 时再提 io-aware 重写；
- 卡面 `math` 写了「分块在线 softmax」还提 online softmax。
**判据**：动手前读卡的 `baseline_ref` / `variants` / `math`，并回答
「参考到底做没做这件事」。

### 3.7 把算法问题当参数问题（反向也有）

- 用创新算法解决「P2 就能解决」的问题：例如只是一次 launch 开销，
  却去写 IO-aware 重写；
- 反过来，P0–P3 没做完就上算法（本模块 gate 的核心要防的形态）。

---

## 四、与现有 31 个方法的关系

`method_registry.json` 的 31 个方法解决的是「**同一份计算怎么组织得更快**」：
触发指标（PMC）、优先级、耦合组、requires_target_probe。本模块解决的是
「**这份计算本身该写成什么**」。两者不是竞品，是**上下游**：

```
roofline(binding) → method_options(31 方法，P1–P3)
                        │
                        ├── 有 ★ 命中 / 有结构空间 ⇒ 按方法做，不进本模块
                        └── 全被证伪（gate） ⇒ innovate.py(8 类算法级重写)
```

### 4.1 映射表（YAML 里每条 `related_methods` 的出处）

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

### 4.2 什么时候「方法层结论」应该升级成创新算法

`method_options.py` 的输出里有 `blocked_by`（缺特性 / 已实测否掉）。出现下面
三种 `blocked_by` 时，才该考虑本模块：

1. **一整族方法都因同一机制被否**（例如所有 tiling 参数全平）——
   说明瓶颈不在「怎么切」，在「切了也还在搬同样的字节」；
2. **触发指标全部「未采到/不适用」** —— 说明方法注册表覆盖不到这个形态；
3. **`known_refuted` 里出现 `latency.split_k_streamk` 这类结构性方法**，
   且创新算法的 `related_methods` 命中它 —— 本模块会把它列成 `refuted_in_card`
   警告（「本卡已实测否掉关联方法 X，除非形态不同否则别重试」）。

### 4.3 创新算法不能替代的东西

- 不能替代 `loop.py run` 的 **must_beat 收益门**与 **accuracy 门**；
- 不能替代 `candidates.yaml` 的候选登记（`change_scope` / `cost_account` /
  `expected_evidence`）；
- 不能绕过 `docs/workflow/OPTIMIZATION-SOP.md` 的八步闭环——本模块只在 ④「生成候选」
  那一步提供一个**新的候选来源**，其他步骤照走。

---

## 五、验证清单（每条创新算法必须全过）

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

## 六、待核实清单（todo）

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

## 七、引用

- 机器可读：`Plugins/ops/op-atlas/algorithmic-innovations.yaml`
- CLI：`scripts/innovate.py`
- 瓶颈→手法：`Plugins/ops/op-atlas/bottleneck-surfaces.yaml`
- 31 方法：`Plugins/ops/references/method_registry.json` / `method_catalog.md`
- 结构变换八类：`Plugins/ops/op-atlas/optimization-rules.yaml`
- 库画像与边界：`Plugins/ops/skills/op-stack-design/references/libraries.md` §7 /
  `Plugins/ops/skills/op-optimize/references/libraries-bounds.md`
- 候选纪律：`Plugins/ops/skills/op-optimize/references/candidates.md`
- 工作流标准：`docs/workflow/OPTIMIZATION-SOP.md`
