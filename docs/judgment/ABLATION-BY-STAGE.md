# 消融与归因 · 按算子族的运行阶段

> 用途：定义**每个算子族该切成哪几段、每段上该做哪些消融**，以及结果怎么结构化落盘。
> 与 `P0–P4`（`escalation.py`）**正交**：`P` 轴回答「下一步先试哪种手段」，
> 本文回答「时间到底花在哪一段」。两条轴互不消耗。
> 可执行版是 `Plugins/ops/engine/attribution.py`；**表以代码为准**，本文是它的人读版。

**目录**

- [0. 一句话：两条轴别混](#0-一句话两条轴别混)
- [1. 四个术语（写报告必须分清）](#1-四个术语写报告必须分清)
- [2. 六族 × 分段 × 消融轴](#2-六族--分段--消融轴)
- [3. 通用归因手段（跨算子）](#3-通用归因手段跨算子)
- [4. GEMM 的实操范例：hbird-gemm 的十一刀](#4-gemm-的实操范例hbird-gemm-的十一刀)
- [5. 结构化产出（Attribution 对象）](#5-结构化产出attribution-对象)
- [6. 链路：筛菜单 → agent 做菜 → 代码验菜](#6-链路筛菜单--agent-做菜--代码验菜)
- [7. 纪律（决定结论能不能用）](#7-纪律决定结论能不能用)
- [8. 判据](#8-判据)

---

## 0. 一句话：两条轴别混

| | `P0–P4`（`escalation.py`） | 本文（运行阶段消融） |
|---|---|---|
| 回答 | 下一步**先试哪种优化手段** | 时间**花在算子的哪一段** |
| 单位 | 手段（换库 / 融合 / 调配置 / ISA / 换算法） | 阶段（发射 / 访存 / 计算 / 同步） |
| 产出 | 「该往哪走」 | 「占比多少、哪段值得动」 |
| 何时用 | 每轮开工前 | 每轮跑完、要判断收益归属时 |

**两者都不改对方**：P 轴晋升不改变阶段归属，阶段结论也不会自动升级成 P 轴动作。

---

## 1. 四个术语（写报告必须分清）

| 术语 | 定义 | 数值性质 |
|---|---|---|
| **归因** | 把总耗时拆成各阶段构成占比 | **可加**：各项之和 ≈ 总耗时 |
| **消融** | 关掉某个可选优化，测它的边际贡献 Δ | **不可加**：各轴 Δ 之和 ≠ 总损失 |
| **中性化** | 对不可删的阶段（发射/访存/计算）用实验手段消掉其影响 | 归因的执行手段 |
| **交互项** | 组合收益 −（各单开关收益之和） | 必须显式标正负号 |

为什么不能混：归因表各项加不上就是实验被污染；消融 Δ 加起来去解释总损失，
就会把交互项算两遍。**两张表加法性质不同，禁止互相替代**。

---

## 2. 六族 × 分段 × 消融轴

> 与 `Plugins/ops/op-atlas` 的 family 对应：`linear-attn`/`kv` → attention，
> `activation`/`norm`/`quant`/`rope` → elementwise，`sampling` → reduce。

### 2.1 gemm

**分段**：`launch` 发射与排空 → `prologue` 首块装载 → `kloop`（mmac+流水）
→ `store` C 写回（含暴露尾）→ `reduction` split-K 归约 → `apack` A 预打包

| 轴 | 阶段 | 档位 | 判读 |
|---|---|---|---|
| `block-tile` | kloop | 64x64 / 128x128 / 128x256 / 256x128 | 拐点即最优；tile 变大而 L2 命中率下降 = 到顶 |
| `stage-depth` | kloop | 1 / 2 / 3 / 4 | 3→4 无增益即流水饱和 |
| `a-path` | kloop | copy-lds / global-frag / reg-direct | 拷贝形态常常已是最便宜（见 §4） |
| `b-cache-hint` | kloop | default / slc / evict-first | 落在臂自身散布内就判关 |
| `wait-depth` | kloop | vmcnt(0) / (2) / (3) / (4) | 收紧变慢 = 已最优；放松无变化 = 延迟已藏住 |
| `split-k` | reduction | 1/2/4/6/8/stream-k | 收益必须覆盖归约开销；**分档是测量值不是公式** |
| `occupancy` | launch | 1 / 2 / 3 CTA/CU | 驻留常由 LDS 定，不是 VGPR |

**坑**：ncu 对短 kernel（<10µs）失真大；split-K 结论绑定 M 档扫描；
tile × stage × 寄存器上限有交互，先小全因子再报单轴；
**删除式消融会把「填充流水」的项误判为成本**（§4 的 a1）。

### 2.2 attention

**分段**：`launch` → `qk` → `softmax` → `pv` → `kv-load` → `mask/跳块`

`softmax` **不可直接测**（不能删），只能中性化：去掉重校正 vs online 两版对比。

| 轴 | 阶段 | 档位 | 判读 |
|---|---|---|---|
| `q-tile` / `kv-tile` | qk | 64 / 128 / 256 | decode 用小 Q tile 减少冗余 KV 读 |
| `softmax-form` | softmax | two-pass / online | 两遍多一次 KV 重读 |
| `causal-skip` | mask | off / on | 收益随 seq 增长（因果占比下降） |
| `kv-layout` | kv-load | replicate / shared | 复制版显存↑会压低可用 batch 上限，**必须记** |
| `kv-precision` | kv-load | bf16 / fp8-e4m3 / fp8-e5m2 | kernel 误差 + 端到端生成质量**双层校验** |

**坑**：短 seq 时发射占比可能反超计算，先归因再优化。

### 2.3 elementwise / norm / quant / rope

**分段**：`launch` → `load` 读 → `compute` 逐元素 → `store` 写 → `reduce` 行内归约（norm）

| 轴 | 阶段 | 档位 | 判读 |
|---|---|---|---|
| `fusion-boundary` | launch | all-fused → 逐子算子拆出 | **画衰减曲线**；第一个拆出损失最大 = 融合主导 |
| `vector-width` | compute | 4B / 8B / 16B | 16B 无增益即饱和 |
| `coalesce` | load | raw / coalesced | 看 sector 请求数的惩罚倍数 |
| `cache-hint` | load | default / `__ldg` / streaming | streaming 防一次性数据污染 L2 |
| `norm-pass` | reduce | two-pass / welford | 单遍省一次读但寄存器↑ |

**判据**：有效带宽 >85% 即到顶，停止访存微调。
**坑**：融合消融的对照必须同一分配策略；小 kernel 发射开销常被漏掉，batch 变小会反转。

### 2.4 reduce / allreduce

**分段**：`launch` → `warp` shuffle → `smem` 二级 → `global` 跨 block

| 轴 | 阶段 | 档位 | 判读 |
|---|---|---|---|
| `reduction-level` | smem | warp-only / warp+smem / atomic-global | 小规模单级够；跨 block 原子大规模惩罚重 |
| `accum-precision` | warp | fp32 / bf16 | **成对报时间 + 误差** |
| `vector-width` | warp | scalar / 128b | 指令数 |
| `comm-algo` | global | ring / tree / one-shot / two-shot | 小消息 one-shot、大消息 ring |

**判据**：归约项占比 <5% 就停止消融（天花板太低）。
**坑**：原子归并顺序不定 → 抖动，固定种子加大重复。

### 2.5 moe

**分段**：`launch`（整层 N 个 kernel 的固定开销）→ `gate/route` → `align/permute`
→ `gemm1`（gate+up）→ `act`（SwiGLU）→ `gemm2`（down）→ `combine/moe_sum`

| 轴 | 阶段 | 档位 | 判读 |
|---|---|---|---|
| `expert-gemm-form` | gemm1 | grouped / loop-dense | 端到端；循环版发射次数 × 专家数 |
| `token-sort` | align | no-sort / sort | **净账可能为负**，必须端到端 |
| `capacity-factor` | align | 1.0 / 1.25 / 1.5 | 吞吐 + drop 率成对报 |
| `epilogue-fusion` | combine | none / act-fused / moe_sum-fused / both | 只改 epilogue 不碰 MMAC |
| `graph-replay` | launch | eager / graph | 大 batch 有效、小 batch 中性 |
| `expert-skew` | gemm2 | uniform / mild / real-trace | 倾斜度扫描找收益区间，尾延迟看 P99 |

**坑**：所有实验必须固定同一 token 分布 trace；净账必须端到端。

### 2.6 memory / copy

**分段**：`launch` → `read` → `write`

| 轴 | 档位 | 判读 |
|---|---|---|
| `vector-width` | 4B / 8B / 16B | 16B 饱和即停 |
| `align` | unaligned / 32B / 128B | 对齐差的惩罚倍数 |
| `grid-map` | linear / row-block / grid-tail | 小张量 grid 不足 |

### 2.7 融合与持久 Kernel 类（MegaKernel）

**特征**：切割边界本身成本极低（<0.5%），真实成本来自配置错误与资源分配；
固定成本 0.7–1.1ms 量级、随批量摊薄；**共址干扰极大**（同驻可减速数倍）。

| 轴 | 档位 | 判读 |
|---|---|---|
| `cut-count` | 1 / 2 / 4 / 8 | 边界本身很便宜；差异大说明配置错了 |
| `share-policy` | 串行 / 固定 CTA 分割 / 动态 | 小 batch 动态好、大 batch 固定好 |
| `barrier` | 有 / 无 | 移除须证明数据依赖被覆盖 |
| `batch-sweep` | 1/2/4/8/16… | 延迟与吞吐双曲线，**标出反超点** |

**最大陷阱**：单独测与共址测差异巨大，**任何结论必须标注共址条件**。
本仓的 `impl.py` 里 CUDA graph 与 `_eager()` 就是天然的 graph 轴对照。

---

## 3. 通用归因手段（跨算子）

| 手段 | 做法 | 回答什么 |
|---|---|---|
| SOL 定性 | ncu 采计算管道 vs 内存管道利用率 | 计算和访存哪边先到顶 |
| 发射归因 | empty kernel 同 grid 跑 N 次 | 发射固定开销多大 |
| 计算中性化 | 保留访存模式，乘加换 no-op | 纯访存下限时间 |
| 访存中性化 | 数据驻 L2（重复访问同一小块） | DRAM 项贡献多少 |
| 敏感性分析 | 降频 / 限带宽 / 限 CU 数 | 对哪个资源最敏感 |
| 加法对账 | 归因表各项加总 vs 实测总耗时 | 偏差 >5% = 实验污染，先排查 |

**执行顺序：归因在前，消融在后。** 先知道时间分布，再决定消哪一刀。

---

## 4. GEMM 的实操范例：hbird-gemm 的十一刀

`hbird-gemm/reports/m160_tall_tile_overhead/` 是本仓方法的直接来源，也是
「单编一刀、逐臂独立进程、两窗口互相验证」的样板。同一份源码，每次只改一处：

| 臂 | 改动 | 用时 | vs base | 性质 |
|---|---|---|---|---|
| base | — | 167.75µs | — | 正确 |
| a1 | 删 A 的 LDS fragment 读 | 151.95 | **−9.4%** | 数据陈旧 |
| a3 | 删 A 的全局→LDS 拷贝 | 142.06 | **−15.3%** | A 是垃圾 |
| a4 | a1+a2+a3：只剩 mmac 和循环 | 112.34 | **−33.0%** | 纯 mmac 地板 |
| a5 | 拷贝永远读 k-block 0（10KB 全驻 L2） | 167.19 | −0.3% | ⇒ 不是 L2 miss |
| a6 | B 加 `evict-first` | 167.12 | −0.4% | ⇒ cache 策略无效 |
| a8/a9 | body 等待放松到 vmcnt(3)/(4) | 167.87/167.74 | ±0% | ⇒ 拷贝延迟已藏住 |
| a10 | body 等待收紧到 vmcnt(0) | 172.65 | **+2.9%** | ⇒ 现有等待已最优 |
| a11 | 拷贝改成 load + 单独 LDS store | 201.37 | **+20.0%** | ⇒ 不能重构 |
| a12b | A 直接从 L2 读（保留 LDS 读） | 463.58 | **+176%** | ⇒ 结构性不可行 |

**分解**（四项之和 50.8µs，对 55.4µs 的残余 4.6µs 显式记为交互项）：

| 项 | µs | 占 base |
|---|---|---|
| A 全局→LDS 拷贝 | 25.7 | 15.3% |
| A 的 LDS fragment 读 | 15.8 | 9.4% |
| B 全局读 | 9.3 | 5.5% |
| mmac + 循环 | 112.3 | 67.0% |

**四条可迁移的教训**：

1. **删除式消融会误判**：a1 删掉 A 读反而更快，但那 15.8µs 不是「读的成本」，
   是 mmac 流**等**它的时间；单删一项时它同时删掉了依赖。
2. **空转对照排除假设**：a5 把源码钉在 10KB 区域，说明这刀与 L2 命中无关；
   a6 说明 cache 策略无效；a8/a9 说明延迟已藏住。三个「零结果」比一个正结果值钱。
3. **两窗口互验**：base 167.93/167.75、a1 152.01/151.95，间隔一小时的两窗口
   一致到 0.1% ⇒ 结论是内核属性，不是窗口噪声。
4. **对账显式记残差**：四部分和 50.8 对 55.4，残余 4.6 不摊掉、单独写成交互项。
   这正是本仓 `Attribution.reconcile()` 的 5% 容差来源。

---

## 5. 结构化产出（Attribution 对象）

实验结果不是人读表格，而是一行 JSON：`<卡>/runs/attribution/<日期>.json`。
由 `Plugins/ops/engine/attribution.py` 的 `Attribution` 定义：

```
Attribution
├ card / family / shape / workload / measured_us / caliber
├ parts[]        # 归因表：stage, us, method   —— 可加
├ ablations[]    # 消融表：axis, from→to, delta_us, ci_us, interaction_us,
│                #         verdict, numerics   —— 不可加
├ missing[]      # 没测到的项，显式记，不靠空字段表达
└ summary        # 自动算：占比 / top 阶段 / 对账 / 判据
```

`verdict` 四态：`planned` / `measured` / `inconclusive` / `failed_numerics`。

**`inconclusive` 也保留 Δ 数值**——不显著不等于不留数，审计时还要看它离阈值多远。

命令行：

```bash
# 1. 本轮该试哪几条轴（agent 的输入菜单）
python3 -I scripts/attribution.py menu --family gemm --card <卡> \
    --bound compute --surfaces occupancy,prefetch-depth --achieved-pct 59.1

# 2. 给 agent 的完整 prompt
python3 -I scripts/attribution.py prompt --family gemm --card <卡>

# 3. 写一行账本（--require-ok 让判据不过时退出码 1）
python3 -I scripts/attribution.py record --card <卡> --family gemm \
    --shape "5120x5120 M=128" --measured-us 38.46 --caliber <五元组sha> \
    --part kloop=24.6:stamp --part store=5.6:stamp --part launch=5.2:empty_kernel \
    --ablation "a-path:copy-lds->global-frag=296.0:ci=1.0:numerics=stale A" \
    --out <卡>/runs/attribution/2026-12-04.json --require-ok

# 4. 读回
python3 -I scripts/attribution.py show --path <卡>/runs/attribution/2026-12-04.json
```

---

## 6. 链路：筛菜单 → agent 做菜 → 代码验菜

> 这是本节的核心设计取舍（业主 2026-12-04 定）。

**为什么不是 agent 自己挑轴**：同一张卡两次给不同轴，结论不可复现。

**为什么不是代码直接挑**：轴要变成可跑变体，只有 agent 能写那段 kernel。

**所以分成三段，每段的职责都不可替代**：

```
select_axes()          agent                Attribution.check()
   ↓                      ↓                        ↓
按信号排序剪枝        把轴变成变体            验加总/显著性/数值
一轮最多 4 条         一次只改一条            不过就不许当结论
（代码，确定性）      （代码写不了）          （代码，确定性）
```

**选轴只做三件事**：排序（本族优先轴 + 攻击面命中 + bound 匹配）、剪枝
（有效带宽 ≥85% 时访存轴全推后；已证伪的轴降权）、限量（`MAX_AXES_PER_ROUND = 4`），
并且**每条都写清为什么选它/为什么砍它**。它不产出变体，也不判定结果。

接线：`task_split.py` 在「没有可派候选」时，按卡的 op-atlas family 分流——
族有阶段定义就出 `task/attribution`，否则退回老的 `task/ablate`（逐个删方法）。
两条路都是 `.txt` 模板 + `render.py` 严格渲染（缺键抛错，不静默变空串）。

---

## 7. 纪律（决定结论能不能用）

1. **开关化**：所有消融条件由编译宏或运行时参数实现，登记在下方登记表；
   禁止临时改代码做对照。
2. **基线冻结**：先锚定「全开」与「全关」两个极端，消融期间不动无关代码。
3. **测量**：预热 ≥3 次丢弃、正式 ≥20 次取中位数、条件随机顺序、**每变体独立进程**、
   锁频、bootstrap 置信区间。本仓的口径真源是 `scripts/tools/measure_mode.py` +
   `engine/caliber.py`（五元组缺一即不可比）。
4. **正确性门槛**：每个条件先过数值校验，性能数据才有效
   （本仓：`acc_ok`，bf16 走 bit-exact 硬闸门）。
5. **负载扫描**：任何结论必须附「在什么负载下成立」，至少小/中/大三档，
   并**标注收益反转点**。
6. **两窗口互验**：关键结论隔一小时再测一遍（§4 的 0.1% 一致性就是这么来的）。

### 开关登记表模板

| 开关 ID | 算子 | 消融轴 | 默认值 | 条件档位 | 实现方式 | 状态 |
|---|---|---|---|---|---|---|
| GEMM-TILE-001 | gemm | block-tile | 128x128 | 64/128/256 | 编译宏 | 生效 |
| GEMM-SPLITK-001 | gemm | split-k | 1 | 2/4/6/8 | 运行时参数 | 生效 |
| MOE-EPIFUSE-001 | moe | epilogue-fusion | none | act / moe_sum / both | 源码分支 | 生效 |
| ATTN-KVFP8-001 | attention | kv-precision | bf16 | e4m3 / e5m2 | 运行时参数 | 生效 |

---

## 8. 判据

`Attribution.check()` 的可执行判据（`scripts/attribution.py record --require-ok`）：

| 判据 | 失败长什么样 | 退出码 |
|---|---|---|
| 有归因表 | `problems` 含「没有归因表」 | 1 |
| 加总对账 ≤5% | 「归因表加总对不上（sum_off，偏差 X% / 允许 5%）」 | 1 |
| 消融行必须带口径指纹 | 「有消融行却缺口径指纹：跨窗口不可比」 | 1 |
| `measured` 必须有 Δ | 「标 measured 却没有 delta」 | 1 |
| `measured` 必须过数值门 | 「没有数值校验（性能数据无效）」 | 1 |
| `measured` 必须显著 | 「标 measured 但 \|Δ\|<=CI（应记 inconclusive）」 | 1 |
| `inconclusive` 必须留数 | 「标 inconclusive 却没记 Δ」 | 1 |
| 族必须有阶段定义 | `prompt` / `menu` 打印「族 X 没有阶段定义」并列出已有族 | 2 |

**机器可读的辅助判据**：`attribution.unwired(registry_ids, surface_ids)`
返回空列表，才说明每条轴都挂在真实存在的方法/surfaces 上。

**测试**：`python3 -m pytest Plugins/ops/tests/test_attribution.py -q`
