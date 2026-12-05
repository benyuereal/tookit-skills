# 算子优化工作流（14 步主链）

> 一句话：**把「凭感觉调 kernel」变成「有账本、有门禁、有止损」的闭环** —— 每一步都产出可机器核查的产物，
> 跑不动的地方由**硬判据**逼着换层或换实现栈，而不是靠人记得。
>
> 本文是**流程的鸟瞰与索引**：14 步主链（谁做 · 跑什么 · 落点）+ 分工铁律 + 图与配色。
> 每步的完整规格、常见误区、检查清单见 [`OPTIMIZATION-SOP.md`](OPTIMIZATION-SOP.md)；
> 晋升判据的全文（E1–E7 / 三道门）见 [`../ladder/ESCALATION.md`](../ladder/ESCALATION.md)。
>
> 图：[`assets/WORKFLOW.png`](../assets/WORKFLOW.png) · 交互版 [`arch-html/index.html`](../arch-html/index.html)
> 晋升子流程：[`assets/ESCALATION.png`](../assets/ESCALATION.png) · 交互版 [`arch-html/escalation.html`](../arch-html/escalation.html)
> 实现状态（哪步做到了 / 哪步还缺）：[`assets/workflow-status-2026-12-04.webp`](../assets/workflow-status-2026-12-04.webp)

![算子优化工作流](../assets/WORKFLOW.png)

**目录**

- [一、14 步主链：谁做 · 跑什么 · 落点](#一14-步主链谁做--跑什么--落点)
- [二、分工铁律（agent vs 引擎）](#二分工铁律agent-vs-引擎)
- [三、旁挂组件](#三旁挂组件)
- [四、两条独立晋升轴](#四两条独立晋升轴)
- [五、怎么判断「真做出来了」](#五怎么判断真做出来了)
- [六、图与配色（渲染规范）](#六图与配色渲染规范)
- [七、相关文档](#七相关文档)

## 一、14 步主链：谁做 · 跑什么 · 落点

| # | 步骤 | 谁做 | 命令 / 入口 | 产物 / 落点 |
|---|---|---|---|---|
| 01 | **环境体检** | engine | `python3 -I scripts/tools/card_doctor.py` | 14 项机检报告（卡 / 驱动 / profiler / PMC） |
| 02 | **基线 + 正确性门** | engine | `loop.py -C <卡> run <tag>`（每轮**重测** base，不信任上一轮的数） | `runs/loop/<date>.jsonl` |
| — | 正确性不通过 | engine | 自动判 | `REJECTED_ACCURACY`，**不进优化循环** |
| 03 | **PMC Profiling** | engine | `hipprof --pmc`（`scripts/pmc_probe.py`） | `runs/pmc/*.json` |
| 04 | **瓶颈归因** | engine | `op-roofline/derive.py grouped-gemm -C <卡> --shape <形状>` | `<卡>/roofline.json`（`binding` + 三轴 `gaps` + 天花板） |
| 05 | **瓶颈分类** | engine | 同上（`bound` 字段） | compute / memory / latency 三选一 |
| 06 | **方法选择** | agent + engine | `scripts/tools/method_options.py --metrics` · `engine/opt_matrix.py` | `analysis.md`；允许的攻击面 class |
| 07 | **分支生成 K** | agent | `scripts/variant_forge.py` / `scripts/forge_step.py`（或手写，标 `forge: manual`） | `candidates.yaml` 一批待测变体 |
| 08 | **分支选优** | engine | 复用 `loop.py run` 同口径（`loop.py branch` 仅在规划中） | 同口径记录，不另写计时器 |
| 09 | **实现 + 注册** | agent | 写 `baselines/impl-*.py` + 注册 `_common.VARIANTS` | 语言按阶梯选（见 §四） |
| 10 | **验证收益** | engine | `loop.py -C <卡> run <tag>` 六道门 → `bench/ab.py` → `judge.py` | `must_beat` + 精度 + 3×MAD 噪声门 |
| 11 | **归因 + SASS 验证** | engine | `scripts/tools/ablate.py` · `scripts/tools/isa_probe.py` | 收益来自哪一步；`isa_expect` 是否真进指令 |
| 12 | **记录策略** | engine | 自动 append（含**负知识**） | `runs/loop/*.jsonl`：effective / ineffective / failed |
| — | 迭代上限？ | engine | 预算 + `FLOOR_STOP` | 没到 → 回 03；到了 → 往下 |
| 13 | **选最优** | engine | `loop.py -C <卡> promote --tag <tag>` | `knowledge/best_known.json` · `baselines/base.json` · `baseline_history.jsonl` |
| 14 | **结构化输出** | engine | `run` 时带 `--bench-std results/bench_std.json` | `bench_std.json` · `report.md` · `receipts/` |

> **agent 只需要记一个命令：`loop.py -C <卡> status`。** 它给出现在什么状态、下一步做什么、
> 该用哪 3–5 个工具；其余命令都是从它的输出里抄下来的。

## 二、分工铁律（agent vs 引擎）

| | agent 做（判断类） | 引擎做（判定类，不可绕过） |
|---|---|---|
| 做什么 | 分析瓶颈、读 registry、定方向、写 hypothesis、写实现、读失败原因决定下一步 | 出下一步、六道门、同进程 A/B、精度门、记账、claim 五项、promote、交付物 |
| 为什么 | 判断类没有唯一解，交给模型 | **测量和判定必须由脚本算，不许模型说** |

`engine/guard.py` 会拦住「直接跑 `bench/ab.py`」这类绕过引擎的命令：`loop.py run` 是**唯一**会跑 bench 的地方。

## 三、旁挂组件

| 组件 | 作用 |
|---|---|
| **知识库** | 方法目录、已证伪的方向（`refuted`）、SASS 特征库 |
| **策略记忆** | 本轮 + 全局，避免重复试错 |
| **At Physical Ceiling** | 打满即停：带宽 / 算力 / 库性能到顶 → `stop · deliver · sediment` |

## 四、两条独立晋升轴

**两轴互不消耗**：P4 + triton 合法，P2 + hip 也合法；升其中一条不需要另一条让路。

| 轴 | 档位 | 一句话 |
|---|---|---|
| **方法轴** | P0 换库 → P1 融合/布局 → P2 执行配置（海光卡近死路，快速穿越）→ P3 ISA → P4 创新算法 | 层没走完不许换层 |
| **实现轴** | triton → tilelang → hip（常规终点）→ asm（仅必要时） | 门只拒「档位不够」，不拒跳档 |

`loop.py run` 用三道硬门（层晋升 / 跳级 / 语言）拒绝不合规的候选，唯一逃生口是
`skip_level_reason` + `skip_level_evidence`（卡内持久证据）。
**判据全文（7 条硬标准 E1–E7 + 三道门 + 语言配方）：[`../ladder/ESCALATION.md`](../ladder/ESCALATION.md)。**

## 五、怎么判断「真做出来了」

三条**同时**成立才算（缺一条都按未完成）：

| 指标 | 在哪看 | 合格线 |
|---|---|---|
| 显著性 | `<卡>/runs/loop/*.jsonl` 的 `decision` | `ACCEPTED_*` 且 `significant=true` |
| 口径 | 同条记录的 `measure_mode` | `event_isolated` / `event_batched` / `end_to_end` |
| 精度 | 同条记录的 `acc_ok` | `true` |

「快了但精度没验」不许声称（`ACCEPTED_NO_NUMERICS`）。孤立单跑、不同批 base 的对比数字都不算。

## 六、图与配色（渲染规范）

颜色**表达步骤类别，不表达状态**；实现状态见
[`assets/workflow-status-2026-12-04.webp`](../assets/workflow-status-2026-12-04.webp)。下表是从参考图
`ref-workflow.jpg` 逐框**像素采样**得到的值（填充在采样值上与边框色混合 30%，色相不变、只降明度），**不许改**：

| 语义 | 填充 | 边框 / 文字 | 参考图里的对应框 |
|---|---|---|---|
| 灰·环境 / 配置 | `#F2F1EC` | `#53524E` | Preflight Environment Check |
| 靛蓝·校验 | `#F0EDFE` | `#130A81` | Correctness Validation + Benchmark |
| 绿·测量 / 分析 / 输出 | `#DFF4ED` | `#0D3C2C` | NCU profiling · Roofline Gap · Select Best · Structured Outputs |
| 浅蓝·分类 / 选择 | `#E3EFFD` | `#15308B` | Bottleneck Classification · Method Selection · Implement |
| 紫·生成 / 探索 | `#EDEAFD` | `#1F187F` | K-Branch Generation · Branch explore |
| 红·验证 / 归因 / 门禁 | `#FFEDEB` | `#8F0F0E` | Validate Gain · Ablation + SASS · Record Strategy |
| 橙·知识 / 记忆 | `#FEEEDE` | `#925330` | Knowledge Base · Strategy Memory |
| 白·判定 / 终止 | `#FFFFFF` | `#9C0A0A` | Pass? · Limit reached? · Mark rejected |
| 画布 | `#FCFCFC` | — | 背景 |

**采样方法（可复现）**：PIL 打开原图 → 按框 bbox 取内区 → 填充取内区亮像素众数（避开文字）、
边框/标题字取内区暗且饱和像素众数 → 菱形与拒绝框单独取白底 + 黑/红描边。

**重新渲染**：`python3 docs/arch-html/build.py`（工作流图）/ `build_escalation.py`（晋升子流程），
需要 CJK 字体 + 无头浏览器。同一套配色也用在 `docs/INDEX.html` 与各分区 `index.html` 上。

## 七、相关文档

| 想看什么 | 去哪 |
|---|---|
| 每步的完整规格、常见误区、检查清单 | [`OPTIMIZATION-SOP.md`](OPTIMIZATION-SOP.md) |
| 传统优化矩阵（P0–P3 具体手法 + 止损条件） | [`../ladder/TRADITIONAL-MATRIX.md`](../ladder/TRADITIONAL-MATRIX.md) |
| 晋升判据全文（E1–E7 + 三道门） | [`../ladder/ESCALATION.md`](../ladder/ESCALATION.md) |
| P4 创新算法（物化边界 / L1–L5 / 推导四角色） | [`../ladder/P4-ALGORITHMS.md`](../ladder/P4-ALGORITHMS.md) |
| 状态 → action 判定表 | [`../judgment/JUDGMENT-TABLE.md`](../judgment/JUDGMENT-TABLE.md) |
| 900s 跑不完怎么分段 | [`STAGED-ATTEMPT.md`](STAGED-ATTEMPT.md) |
