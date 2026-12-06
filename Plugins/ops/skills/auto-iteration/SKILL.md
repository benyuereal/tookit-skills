---
name: auto-iteration
description: "算子优化的搜索循环：队列 → 单个实验 → 机器判定 → 落盘记账。把「猜一个改动、手搓代码、跑一次、自己看着数字说快了」换成可复现、可中断、单模型也能跑完的闭环。配套 loop.py：拒绝重跑已证伪项、判定由脚本算不由模型说、状态落盘不占上下文。触发场景：开始优化一个算子 kernel、手上有很多候选改动要排序、写 candidates.yaml 候选清单（direction/priority）怕被 loop.py 拒跑、优化做了一半被中断要接着干、要把一轮优化收口成交付件。不适用：单次量法的口径走 op-bench；四闸四档判定走 op-gate。触发场景补充：**新算子第一次做优化**（先 scripts/op_bootstrap.py 建卡，再补 reference、跑一次基线，四步缺一不可）；**不确定该用 HIP 还是 Triton**（跑 scripts/lang_select.py，它按 roofline 数字判，不要默认 Triton）；**多轮自动推进**（scripts/advance.py --forge，队列空了自己造变体）；**新卡登记漏位置**（scripts/card_sync.py 一个入口管 5 处）。完整用法见 docs/operations/HOW-TO-USE.md。"
version: 1.0.1
author: DCU Toolkit Contributors
license: MIT
kind: tool
---

# 算子优化循环（单模型可执行版）

> **入口就是本 skill。** 做算子优化时先按这里走；
> 读算子卡只用于查事实与判据，**读完卡不等于完成任务**。
> 执行层唯一入口：`python3 -I <skill根>/Plugins/ops/engine/loop.py -C <卡> run <tag>`。

## 不适用场景

- 只量一个数 / 只做四闸四档判定 / 编译移植 → 分别走 `op-bench` / `op-gate` / `hip-kernel`；只查某算子的实现/形状/档位 → 查对应的 `op-<算子名>` 卡，不启动本循环

## 一、定位

| skill | 管什么 |
|---|---|
| `op-contract` | 约定：什么叫对、容差多少 |
| `op-bench` | 怎么量：口径三问、六条判据 |
| `op-gate` | 怎么判：四闸四档（执行身份 → 正确性 → 不变量 → A-B） |
| **`auto-iteration`（本 skill）** | **怎么找下一个改动、怎么保证不重复劳动、怎么在上下文会丢的前提下继续** |

前三个是「一枪打准」，本 skill 是「连续开枪时不跑偏」。

**不知道该用哪个工具**（计时 / PMC / 天花板预测 / 消融 / 门禁 / 台账）→ 先看
[`references/loop.md`](references/loop.md) **附录 B** 的两列映射表 + 已弃用清单，再动手。为同一件事写第二套工具会重踩老坑。

## 二、为什么做成循环

一句话：「让『快了』这个判断不经过模型的嘴」。完整教训（同一 session 出过 3 个矛盾结论、把指令占比读成可省时间等）见 [`references/loop.md`](references/loop.md) §二。

## 三、循环（六步，一步一产物）

① 定口径 → ② 复现基线 → ③ 定位瓶颈 → ④ 列候选 → ⑤ 单实验 → ⑥ 记账；每步的产物/判据与**收敛条件**见 [`references/loop.md`](references/loop.md) §三。

## 四、单模型纪律（本 skill 的存在理由）

核心是把**状态 / 判定 / 记忆 / 进度 / 完成判定**外置（分工表与理由见 [`references/loop.md`](references/loop.md) §四）。

配套行为判据（原文见 references）：

0. **先交数字，再谈归因**：预算内先产出「一条能被 `loop.py` 判定的记录 + 一个可交付实现」，归因/消融/更漂亮的报告排在它后面。
1. **一次一个实验，跑完立刻记账。**
2. **每 3 个实验回写一次 ledger。**
3. **想不出下一个候选时，回 ③ 补一个区分性实验**，不是把已有候选重跑一遍等奇迹。

**开跑前先写作战宪章**：按 [`references/loop.md`](references/loop.md) **附录 A** 填六项（口径 / 预算 / 停止条件 / 升级契约 / 记录纪律 / 开场检查清单）。

## 五、候选从哪来

按可信度排序：实测证据 > 结构推理 > 外部经验；另有本项目实测的反直觉清单、隔离单变量手法、判死写法。
全部细节见 [`references/candidates.md`](references/candidates.md)；**trace 里出现 `mqa_logits_*` / `paged_mqa_logits` 或 `decode_gather_and_up_convert*` 时，先查其中的「引擎级候选」表**（配方在 [`../op-source-patch/references/engine-recipes.yaml`](../op-source-patch/references/engine-recipes.yaml)）。

### 5.1 实现路线必须先分流（不要默认从 Triton 起步）

按这个顺序排除，**不要跳步**：

| 步 | 判据 | 动作 |
|---|---|---|
| 1 | 现成库实现已达 **>90%** 地板带宽/算力 | 用它。别写 kernel |
| 2 | 未达 90%，且 roofline 显示 **>1.2×** 空间 | **先评估手写 HIP**，再考虑 Triton |
| 3 | Triton 已试且未达标 | 走 `op-hip-compile` 调编译选项 |
| 4 | 被 launch 地板支配（`launch_us / t_actual > 0.30`） | 别优化 kernel：预绑定 launcher、输出 buffer 缓存复用（`op-bench` 判据 0） |

**机器判据**：当 `utilization < 0.90` 且 `remaining > 0.20` 时，**候选列表里必须有至少一条 `action_class: improve-locality` 且 `means` 提到寄存器/向量化的条目**，否则说明路线分流漏了。

**必须排除的反例**（写了也白写）：纯 GEMM / 纯 attention（库实现已接近硬件上限）；被 launch 地板支配的小算子（瓶颈不在 kernel 内部）。

**为什么 2 排在 Triton 前面、`candidates.yaml` 机器判据样例** → [`references/loop.md`](references/loop.md) §五。

### 5.0 从「知道瓶颈在哪」到「知道该试什么」

`roofline.json` 只给轴（compute / memory / latency）。选方法看
[`../../references/method_catalog.md`](../../references/method_catalog.md)：
31 个方法，各带 `trigger_metric` + `trigger_direction`；8 组耦合（`ablate` 只计一次）；
5 个跳过码；4 条反作弊假设。**先看它 §八 的「已知死路」**（本卡实测否掉的 4 条）。

四条硬纪律：每轮 1–3 项 / 每轴 ≤2 项，不为预算凑数；不按目录顺序硬试；
新结构无法用既有 ID 表达时保留独立实验、**不伪造方法 ID**；缺证据记**未验证**。


### 5.2 没有现成库可用时：去读**别人的实现结构**

5.1 的第 1 步（"现成库已达 90%"）不成立时，**不要从零想** —— 先查
[`references/implementations/registry.yaml`](references/implementations/registry.yaml)：

- 按 `solves_binding` 找到**在本机解决过同类瓶颈**的实现
- 读它的 `structure` 六字段（work_distribution / expert_parallel / gather_position /
  lds_staging / split_k / epilogue）——**只读结构，不逐行读 kernel**
- **先看 `not_for`**：它不适用于什么场景，比它强在哪更重要
- 再看 `abandoned_routes`：哪些路线别人试过并放弃了、为什么（能省一整轮）

方法见 [`references/implementations/STUDY-METHOD.md`](references/implementations/STUDY-METHOD.md) 的五步法。

**三条硬纪律**（registry 的 `validate.py` 会校验，但你要自觉）：

1. **`not_for` 不可跳过**。例：hbird 的 grouped kernel `not_for: ["M_e > 16"]` ——
   我们 `M_e = 512`，如果照抄它的 16 行 tile 会重复读 B 32 次。
2. **`abandoned_routes` 里的路线不许重试**，除非你能说清「这次和当时哪里不同」。
3. **别的实现强 ≠ 能直接换**。换库前先查 `aiter-*-solution-probe` 那类**免运行**接口，
   确认本形状有 solution，再跑（opt 2026-12-02 实测：直接调 `gemm_a16w16_opus`
   默认参数只有 23.3 TF 且**数值错**，因为入口/布局选错了）。

> **为什么单列一节**：2026-12-02 的 MoE 实验里，agent 诊断对了瓶颈（gemm1 占 55%），
> 但**归因错了**（以为是 A gather，实测只差 0.84%），然后没有"去看别人怎么组织这条流水线"
> 这条路，只能在 Triton 里反复扫 tile（全平）。registry 就是补这条路。

## 五·三、知识索引：契约 / 口径 / 门禁 / 选型 / 源码改（不复制正文）

一轮循环里除「找改动」外的固定知识按问题查表；正文与判定逻辑仍在原 skill（P3.5 Phase A 只加索引，旧文件原位可用）：

| 要回答 | 去哪（现位置；合并目标在 P3.2） |
|---|---|
| 怎么算对（字段/容差分级/不变量/地板依据） | `op-contract/SKILL.md` + `data/ops/schema/contract.schema.json` |
| 怎么量（口径三问/六条判据/MAD/显著性/地板判定） | `op-bench/SKILL.md` + `scripts/opbench.py` |
| 能不能判通过（五道门/四档/回退留痕） | `op-gate/SKILL.md` + `scripts/opverify.py` |
| 选哪个库、流水线怎么排 | `op-stack-design/references/libraries.md` + `pipeline-laws.md` |
| 源码改（定位→取源→编译→patch→回归→留痕） | `op-source-patch/SKILL.md` + `references/engine-recipes.yaml` |
| 编译调优/移植、roofline 预测+PMC 读数+判停 | 新域 `hip-kernel/SKILL.md`、`perf-roofline/SKILL.md`（旧 `op-hip-compile`/`op-roofline`/`op-profiling` 原位保留） |

> 合并期纪律：旧 SKILL.md 是当前权威、新域只是入口；Phase C 删旧前，本表、`Plugins/ops/SKILL.md` 索引与 `test_doc_links` 的 skill 清单必须同批改。

## 六、变体怎么生成（不手改生产文件）

用**文本变换**从生产源码生成变体（锚点替换，不落盘到手改副本），不要 fork 一份手改。每条替换锚点先 `assert src.count(anchor) == N`（同一个 kernel 常有 2~4 个 body，只改到一个会静默算错）；改完打印 diff 摘要（「变体没编进去」和「变体没效果」在计时上长得一样）；锚点用 `%` 不要用 `%%`；失败的替换报错退出，不跳过（跳过会产出「看起来跑了但没改」的变体）。

**先验假设**：任何新变体跑之前，先问「它改了哪几行、为什么这几行是瓶颈」。答不出就先补这一步。

## 七、完成判定：`done_when` 由**外部命令**裁决

单模型最容易骗自己的一句话是「已经到顶了 / 这个候选做完了」——它没有参照物。
所以完成判定被外置成候选自己的一条 shell 命令（`done_when`；执行口径见
[`references/loop.md`](references/loop.md) **附录 B**）：

```yaml
candidates:
  - id: hip_glm_contract
    direction: bypass-tilelang-codegen
    status: pending
    done_when: 'python3 -I scripts/opcheck.py correctness --contract "$OPS_CARD/contract.yaml" --shape decode-glm53 --variants hip-glm'
```

`python3 loop.py -C <卡> verify --tag <id>` 跑它，`rc=0` 才 adopted：`run` 对「adopted 但没写
`done_when`」直接 rc=2；`verify` 在 rc≠0 或超时（记 124）时不改 YAML、只回显输出尾部 20 行；
事件带 `done_when_rc` 写进 `runs/loop/*.jsonl`。判的只有退出码（组合命令用 `&&`，日志里出现
"pass" 不算数）；写不出别人能复跑的命令，说明这条候选还没到「完成」那一步——参考卡片的
`maxn32` 就因此从 `adopted` 降回 `pending`。

## 八、判定口径（三层，别混）

```bash
python3 loop.py -C <卡> run <tag> [--skv ...] [--force]
```

1. **性能（硬门，MAD）**：`3 × max(MAD_base, MAD_cand)` 之内一律 INCONCLUSIVE（按噪声内处理，不写成收益）。base 每轮重测（漂移同时作用在两边）。
2. **精度主口径（硬门）**：生产 logit 尺度下对 **fp32 稠密参考**的 `max_abs ≤ contract 容差`，且 `nonfinite == 0`。
3. **精度压力档（只报警）**：更高 qscale 下判 **相对退化倍数** `cand_rel / base_rel`；**绝对容差不能用在压力档上**。

判定输出四档：

| 判定 | 含义 | 下一步 |
|---|---|---|
| `ACCEPTED_BITEXACT` | 显著更快且逐位一致 | 直接落生产并复测 |
| `ACCEPTED_NUMERICS_PENDING_E2E` | 显著更快但非逐位 | **要**补端到端质量门（GPQA/HumanEval 一档），微基准通过不算数 |
| `INCONCLUSIVE` / `REJECTED_NO_GAIN` | 噪声内 / 更慢 | 按 §九 记一笔（实现坏 / 方向死），别重跑 |
| `REJECTED_ACCURACY` | 精度或 nonfinite 不过 | 同上，并且要记下是哪个 qscale |

> **压力档报警 ≠ 否决。** 这类只有端到端能裁决，不要用微基准替它做决定。

base 每轮重测的理由、压力档的 `maxn32` 实测教训见 [`references/loop.md`](references/loop.md) §八。

## 九、失败分两类，别混

一次实验失败，归因只有两种，**命令不同、后果不同**：**实现写坏了**（`impl-broken`，方向预算不动，连挂 3 次判死该实现）与 **攻击面不成立**（`direction-refuted`，方向预算 +1，2 次封方向）。把实现的 bug 记成方向证伪，等于用一个实现错误处死一整条路。

完整判据、上限、`candidates.yaml` schema 与 `why` 写法见 [`references/candidates.md`](references/candidates.md) 的「附：失败分类」。

### 九·五、坏了先归位
**先定位，再记账**。出现「崩了 / 算错了 / 改了没效果」时，按 [`references/failure-surfaces.yaml`](references/failure-surfaces.yaml) 的 6 条按序过（每条带可跑 `minimal_repro` + 判据 + D 编号）；选库前先查 [`references/libraries-bounds.md`](references/libraries-bounds.md)，**不要凭「它应该支持」下结论**。

## 十、交付件格式

一轮优化收口时，产物是这四件：① **结论**（相对基线/对手的倍数，带口径字符串）；② **前提**（形状 / 卡 / DTK / 变体前置条件）；③ **已证伪假设**（带机制的清单，即 `candidates.yaml:refuted`）；④ **复现脚本**（一条命令重跑出结论，路径写进 skill 树而不是 `/tmp`）。

## 十一、一条命令看懂现状

```bash
python3 loop.py -C <卡> resume | enumerate | status|queue|report    # 先 resume：下一个该跑谁
python3 loop.py -C <卡> impl-broken <tag> --why "..."               # 实现写坏了
python3 loop.py -C <卡> direction-refuted <tag> --why "..."         # 攻击面不成立
python3 loop.py -C <卡> verify --tag <id>                           # 跑 done_when；rc=0 才 adopted
```

### 主张门：什么时候「快了 x%」才算数

`claim_gate` 把「跑过」和「能主张」分开——**约束面是断言面，不是动作面**：

| 门 | 判据 | 缺了会怎样 |
|---|---|---|
| 口径 | `caliber{what,alloc,state,shape,device}` 齐全 | `caliber_incomplete` |
| 显著性 | `\|Δ\| > 3×max(MAD)` | `not_significant` |
| 正确性 | 精度探针跑过且不是 `--no-acc` | `accuracy_missing` |

`run` **永不拒绝**（`--no-acc` 也能跑，用于快速筛方向），
但没过门的记录进 `held`，不能升级成交付结论：
`report` 默认不显示它们，`verify`/`adopt` 对 held 候选 rc=2。
补齐后重跑即可，`report --all` 会给出逐条补齐方法。

> 方向从哪来：不要凭空想。`references/surfaces.yaml` 预枚举了 11 条攻击面，每条挂一条 `pipeline-laws.md` 的定律。`enumerate` 会标出 `SEALED`（已证伪 2 次的方向），开跑前就能看见，不必跑一次才知道被封。

参考实现：`op-sparse-mla`（43 条判死 + 3 条待做 + 3 个方向，`candidates.yaml` 可直接抄 schema）。

### 完整链路的示范：`cases/`

[`cases/001-swiglu-fused-vs-split/`](cases/001-swiglu-fused-vs-split/) 是一次
**从场景到结论**的完整走通，建议新任务先读它：

| 环节 | 该 case 怎么做的 |
|---|---|
| 场景判定 | 按 `scenarios.yaml` 的 detect 判为 bandwidth-bound |
| 取攻击面 | `enumerate --scenario bandwidth-bound` → 第 1 优先 fusion-boundary |
| 定位 | `lightop.FuseBiasSwiGLU` + signature + 一行 smoke_test |
| 实测 | 融合 1.5696 ms vs 分拆 3.5242 ms = 2.25x，3×MAD 显著 |
| 分母 | 按访存比选口径：读 2 写 1 ⇒ copy 峰值（不是只读峰值） |
| 结论 | 达成率未到顶 ⇒ **没到顶**，下一个攻击面已列出 |

里面有一条特别值得读的**踩坑记录**：用 25MB buffer 测带宽得到 4571 GB/s，
是小 buffer 命中 L2 的假象。所有带宽数字必须用 ≥1GB buffer 实测。

### 知识层到底值不值钱：`cases/README.md` 附录

10 个 case 事后审计：知识层参与 **7/11（64%）** 的关键决定，但纯粹靠它定案的只有 4 条；主要价值是**防止方向性错误**（别直接改 kernel、别指望同引擎重叠），不是告诉你优化点在哪。它没有回答「没有知识层会不会一样好」——那需要 A/B（协议在原文文末，需独立执行者）。原文归档在 [`../../../../updates/archive/skills-2026-12-06/cases/knowledge-audit.md`](../../../../updates/archive/skills-2026-12-06/cases/knowledge-audit.md)。
