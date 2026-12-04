> 图（最新）：[`assets/WORKFLOW.png`](../assets/WORKFLOW.png) ·
> 交互版 [`arch-html/index.html`](../arch-html/index.html)
> 晋升子流程：[`assets/ESCALATION.png`](../assets/ESCALATION.png) ·
> 交互版 [`arch-html/escalation.html`](../arch-html/escalation.html)
> 实现状态（哪步做到了/哪步还缺）：[`assets/workflow-status-2026-12-04.webp`](../assets/workflow-status-2026-12-04.webp)

# 算子优化工作流

一句话：**把「凭感觉调 kernel」变成「有账本、有门禁、有止损」的闭环**——
每一步都产出可机器核查的产物，跑不动的地方由**硬判据**逼着换层或换实现栈，而不是靠人记得。

![算子优化工作流](../assets/WORKFLOW.png)

---

## 一、14 步主链

| # | 步骤 | 做什么 | 产物 / 落点 |
|---|---|---|---|
| 01 | **环境体检** | 14 项机检：卡、驱动、profiler、PMC 是否可用 | `scripts/card_doctor.py` |
| 02 | **基线 + 正确性门** | 每轮**重测** base（不信任上一轮的数）；实现输出对契约容差 | `runs/loop/<date>.jsonl` |
| — | **正确性不通过** | 直接判 `REJECTED_ACCURACY`，不进优化循环 | 账本记录 |
| 03 | **PMC Profiling** | 逐 kernel 归因，找出时间花在哪个 kernel | `runs/pmc/*.json` |
| 04 | **瓶颈归因** | 算 roofline：`binding` / 三轴 `gaps` / 该 shape 的天花板 | `<卡>/roofline.json` |
| 05 | **瓶颈分类** | 归到 compute / memory / latency 哪一轴 | 同上 `bound` 字段 |
| 06 | **方法选择** | 按瓶颈挑「允许的攻击面 class」，再过晋升门 | `analysis.md` · `opt_matrix.py` |
| 07 | **分支生成 K** | 同一方法 × K 组超参，一次生成待测变体 | `candidates.yaml` |
| 08 | **分支选优** | 编译 · 正确性 · 同口径 benchmark，选赢家 | 同口径记录 |
| 09 | **实现 + 注册** | 写实现（语言按阶梯选）· 注册 `VARIANTS` | `baselines/impl-*.py` |
| 10 | **验证收益** | `must_beat` + 精度 + 3×MAD 噪声门 | `decide()` |
| 11 | **归因 + SASS 验证** | ablation 确认是哪一步带来收益；`isa_probe` 确认指令真的进了 | `scripts/isa_probe.py` |
| 12 | **记录策略** | effective / ineffective / failed 全部落账，包括**负知识** | `runs/loop/*.jsonl` |
| — | **迭代上限？** | 没到 → 回 03；到了 → 往下 | 预算 + 止损 |
| 13 | **选最优** | 沉淀历史最好成绩，供下一轮/下一臂复用 | `knowledge/best_known.json` |
| 14 | **结构化输出** | 交付物齐套（报告 + 数字并列硬交付物）| `bench_std.json` · `report.md` |

### 两个旁挂组件

| 组件 | 作用 |
|---|---|
| **知识库** | 方法目录、已证伪的方向（refuted）、SASS 特征库 |
| **策略记忆** | 本轮 + 全局，避免重复试错 |
| **At Physical Ceiling** | 打满即停：带宽/算力/库性能到顶 → `stop · deliver · sediment` |

---

## 二、两条独立的晋升轴

**这两条轴互不消耗**：P4 + triton 合法，P2 + hip 也合法；升其中一条不需要另一条让路。

![两条晋升轴](../assets/ESCALATION.png)

### 2.1 P 层晋升（方法轴）

| 层 | 做什么 | 什么时候算走完 |
|---|---|---|
| **P0** | 换库 / 换后端（aiter · lightop · hipblaslt · marlin 布局）| 候选全部被跑过或判死 |
| **P1** | 融合 / 布局（fusion-boundary · layout-pack · table-miss）| 同上 |
| **P2** | 执行配置（tile · 常驻 · 调度）—— **海光卡近死路，快速穿越** | 同上 |
| **P3** | ISA 级（矢量宽度 · 分支特化 · 指令选择）| 同上 |
| **P4** | 创新算法（重定义物化边界：加载/计算重叠 · 等价变换 · 减少中间落地）| 没有更高层 |

**层关闭的三条判据**（任一成立）：

1. **还有从没跑过的候选 → 不算走完**（历史 NO_GAIN 不许跳过没做的活）
2. 候选池全部终结（refuted / 连挂判死 / 终态）—— 覆盖「测不出来」的负结果
3. 账本说没戏：连续 ≥2 次 `REJECTED_NO_GAIN`，或 ≥3 变体且最好进展 <0.5%

> 第 1、2 条是踩过坑才加的：真实一轮里 P0 四条候选一条没跑过，
> 只有私有脚本的判词，引擎看不见 → 层永远关不掉 → P1–P4 一次都没触发。

### 2.2 语言晋升（实现轴）

```
triton → tilelang → hip（常规终点）→ asm（仅必要时）
```

- **非串行**：门只拒「档位不够」，不拒跳档
- **高性能算子**（GEMM / MoE 含 grouped GEMM）**最低档直接 hip**，不必先走 DSL
- **普通 elementwise 不换语言**（没有结构性收益）
- 到 hip 后继续推进靠换层 / 换算法，不是换语言
- **不可用的档不会被要求**（先探测本机装没装）

---

## 三、三道强制门（`loop.py run` 硬拦）

| 门 | 判据 | 拒绝后 |
|---|---|---|
| **【P 轴】层晋升门** | 候选层 < 最低可做层 | 已判走完的层不许再调参 |
| **【P 轴·跳级】跳级门** | 层 > 最低未走完层，且低层未试 | 唯一逃生口：`skip_level_reason` + `skip_level_evidence`（卡内持久证据）|
| **【语言轴】语言门** | 候选语言 < `required_language` | 可直接跳档，不要求逐级 |

### 七条晋升硬标准（E1–E7，任一命中即触发）

| 码 | 含义 |
|---|---|
| E1 | 同层无进展（连续 ≥2 次 `REJECTED_NO_GAIN`）|
| E2 | 流水线设计问题（pipeline 类无进展 / SASS `barrier` 密集）|
| E3 | 无法精细化排布（layout/residency/isa 类无进展 / LDS 仍 32-bit）|
| E4 | 实现形态到顶（同层 ≥3 变体、最好 <0.5%）|
| E5 | SASS 未验证（声称了 `isa_expect` 但 `runs/isa/` 无证据）|
| E6 | 归因不成立（PMC limiter 与已试 class 不匹配）|
| E7 | 分支未优选（SASS 热循环仍有 `s_cbranch`）|

---

## 四、三条铁律

1. **打满即停**：带宽 > M 分档阈值 / 算力 > 75% / 库 ≥ 理论 90% → 停止调优，收尾
2. **触顶不晋级**：物理触顶后不再要求换语言或提层（再往上也是白费）
3. **缺数据不猜**：利用率算不出来标 `unknown`，不是假装达标

---

## 五、怎么判断「真做出来了」

三条**同时**成立才算（缺一条都按未完成）：

| 指标 | 在哪看 | 合格线 |
|---|---|---|
| 显著性 | `<卡>/runs/loop/*.jsonl` 的 `decision` | `ACCEPTED_*` 且 `significant=true` |
| 口径 | 同条记录的 `measure_mode` | `event_isolated` / `event_batched` / `end_to_end` |
| 精度 | 同条记录的 `acc_ok` | `true` |

「快了但精度没验」不许声称（`ACCEPTED_NO_NUMERICS`）。
孤立单跑、不同批 base 的对比数字都不算。

---

## 六、相关文档

| 想看什么 | 去哪 |
|---|---|
| 每步的完整规格与实现状态 | [`OPTIMIZATION-SOP.md`](OPTIMIZATION-SOP.md) |
| 传统优化矩阵（P0–P3 具体手法 + 止损条件）| [`../ladder/TRADITIONAL-MATRIX.md`](../ladder/TRADITIONAL-MATRIX.md) |
| 晋升判据全文（7 条硬标准 + 3 道门）| [`../ladder/ESCALATION.md`](../ladder/ESCALATION.md) |
| P4 创新算法（物化边界 / L1–L5 / 推导四角色）| [`../ladder/P4-ALGORITHMS.md`](../ladder/P4-ALGORITHMS.md) |
| 状态 → action 判定表 | [`../judgment/JUDGMENT-TABLE.md`](../judgment/JUDGMENT-TABLE.md) |

---

## 附：配色语义（与架构图一致）

## 一、为什么要重做这张图

旧的 `assets/workflow-status-2026-12-04.webp` 用颜色表达**状态**
（绿=已验证 / 黄=机制未接线 / 红=缺失）。业主指出：

> 「我们的工作流状态必须严格参考这个图片的渲染着色……渲染着色必须用这张图片的，
>  不要有任何偏差，但是我们里面的内容不需要 —— 我们严格用我们的工作流。」

所以新图做了两件事，**互不越界**：

| 维度 | 旧状态图 | 新工作流图（本文件）|
|---|---|---|
| **颜色** | 表达状态（绿/黄/红）| 表达**步骤类别**（7 类语义色，1:1 取自参考图）|
| **内容** | 我们的 14 节点 + 实现状态 | **只有我们的 14 步工作流** |
| 状态信息 | 主色 | 图末一行脚注指向状态图，**不混进颜色** |

---

## 二、参考图配色（像素采样值，**不许改**）

从 `ref-workflow.jpg` 逐框采样填充 / 边框 / 标题字色（JPEG 去噪）。
**填充在采样值基础上与边框色混合 30%（`deepen()`）** —— 业主反馈「着色太浅」，
色相不变、只降低明度；边框/文字仍用采样原值：

| 语义 | 填充 | 边框 / 文字 | 参考图里的对应框 |
|---|---|---|---|
| **灰·环境 / 配置** | `#F5F5F5` | `#000000` | Preflight Environment Check · Supports 3 Backend Types |
| **靛蓝·校验** | `#F0EDFE` | `#51499F` | Correctness Validation + Benchmark |
| **绿·测量 / 分析 / 输出** | `#DFF4ED` | `#144736` | NCU profiling · Roofline Gap · Select Best · Structured Outputs |
| **浅蓝·分类 / 选择** | `#E3EFFD` | `#2A4BAC` | Bottleneck Classification · Method Selection |
| **紫·生成 / 探索** | `#E6EFFE` | `#2F1D95` | K-Branch Generation · Branch explore |
| **红·验证 / 记录** | `#FFEDEB` | `#8F0F0E` | Ablation + SASS Validation · Record Strategy Results |
| **橙·知识 / 记忆** | `#FDEDDD` | `#9C5C39` | Knowledge Base · Strategy Memory |
| 白·判定菱形 | `#FFFFFF` | `#000000` | Pass? · Limit reached? |
| 白·拒绝框 | `#FFFFFF` | `#E03131` | Mark rejected |
| 画布 | `#FCFCFC` | — | 背景 |

**采样方法**（可复现）：
1. PIL 打开原图 → 按检测到的框 bbox 取内区
2. 填充 = 内区亮像素众数（避开文字）
3. 边框/标题字 = 内区暗且饱和像素众数
4. 菱形/拒绝框单独取白底 + 黑/红描边

---

| 语义 | 填充 | 边框/文字 |
|---|---|---|
| 灰·环境/配置 | `#F2F1EC` | `#53524E` |
| 靛蓝·校验 | `#F0EDFE` | `#130A81` |
| 绿·测量/分析/输出 | `#DFF4ED` | `#0D3C2C` |
| 浅蓝·分类/选择/实现 | `#E3EFFD` | `#15308B` |
| 紫·生成/探索/晋升 | `#EDEAFD` | `#1F187F` |
| 红·验证/归因/门禁 | `#FFEDEB` | `#8F0F0E` |
| 橙·知识/记忆 | `#FEEEDE` | `#925330` |
| 白·终止 | `#FFFFFF` | `#9C0A0A` |
| 画布 | `#FCFCFC` | — |

> 颜色**表达步骤类别**，不表达状态。实现状态见
> [`assets/workflow-status-2026-12-04.webp`](../assets/workflow-status-2026-12-04.webp)。
> 重新渲染：`python3 docs/arch-html/build.py` / `build_escalation.py`（需 CJK 字体 + 无头浏览器）。
