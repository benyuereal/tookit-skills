# REVIEW · 方案 vs opt 路线 vs hygon 策略

> 2026-12-02。逐条比对三份东西，找缺口。
> 输入：opt `REPORT.md`（15.9 KB 全文）、hygon `SKILL.md`（103 行全文）+ 各 references、
> 我们的 `EXECUTION-PLAN` / `DESIGN-IV` / `V4.1-ABSORPTION`。

---

## 0. 一句话结论

**工具层完整（5/5）。策略层约 60%（V4.1 补了 12 条之后）。但还有 3 个严重缺口，
其中一个是我的错：我把「Triton 扫参饱和」写成了「已知硬结论」，
而 hygon 明文禁止这个推论。**

---

## 1. 🔴 缺口 1（最严重，且是我的错）：把"扫参饱和"当成了"硬件极限"

### 我写错了什么

`EXECUTION-PLAN` §1「已知硬结论」里我写了：

> | tile/stage/权重转置 | **6 组全更慢** | opt 实测 |

并且 `RESULT-opt` 里写「**Triton 在这个 grouped GEMM 已到顶**」。

### hygon 怎么说

`SKILL.md` §4.1 明文：

> 「局部收益停滞、多个参数变体表现相近或与可信实现有无法解释的差距时，
> 结合采集结果重新检查当前架构假设，用能区分候选解释的小探针决定继续、换路或停止；
> **不能把扫参饱和直接当作硬件极限。**」

### 为什么这是硬伤

opt 的实测是**真的**：6 组 tile 全更慢。但它证明的是「**在这 6 个 tile 配置里，卡内配置最好**」，
**不是**「128×128/1CTA-CU 是硬件极限」。

而 gemmstudy 的独立分析给出了相反证据：

> 「我们的 tile 数有 128–256 个，但 kernel 只发了 **40 个 CTA**。」
> 「**grid<64 时机器被钉死在 62.5%，换 tile/stage 不改变驻留 CTA 数 → 全平是预期结果，
> 不能据此认为 tile 不是杠杆。先修 grid，再重扫。**」

**两者一致**：在 grid=40 的前提下扫 tile 当然全平——这是结构决定的，不是 tile 决定的。

### 修正

1. `EXECUTION-PLAN` 的「已知硬结论」表里，tile 那条**降级为**：
   > `tile/stage/转置：在 grid=40（1 CTA/CU 以下）前提下 6 组全负。**不能据此断言极限**——
   > 必须先修 grid（→128/256 CTA）再重扫。`

2. 新增**硬规则**（进 T-D）：
   > **禁止用「扫参饱和」宣布方向证伪或硬件极限。**
   > 宣布前必须满足：① grid 已 ≥2 CTA/CU；② 有独立的结构探针（如 grid 重排）；
   > ③ 有 PMC/分段证据说明限制项。缺任一 → 只能记 `unconfirmed`。

3. `RESULT-opt` 里那句「Triton 已到顶」→ 改成「**在 grid=40 前提下 tile 扫参饱和**」。

---

## 2. 🔴 缺口 2：`explore` 只支持"局部调参"，不支持"结构选择"

### hygon 的区分

`SKILL.md` §4.1 开头：

> 「**先判断本轮需要验证结构选择还是做局部调参。**」

§4.2：

> 「在 `itervN/branches/b1..bK/kernel.<ext>` 写局部变体，**同组方法一致、超参数不同**。
> **不同结构路线分开记录和归因**，可从保留的探索分支继续。」

**两件事是分开的：**
- 局部调参：同方法、超参不同（K 分支）
- 结构选择：不同结构路线，**分开记录和归因**

### 我们的问题

`EXECUTION-PLAN` T-C 里我写：

> 「K 个分支**必须是同方向超参扫描**，不许混不同改动」

**这条只覆盖了局部调参。** 而 gemmstudy 给出的第一号可试招是「**只改 grid 不改 tile**」——
那是结构改动，不是超参扫描。按我的规则，`explore` 做不了这件事。

### 修正

`explore` 拆成两个模式：

```bash
loop.py explore --mode tune    --direction <d> --branches 4 --sweep "BM=128,256;BK=32,64"
loop.py explore --mode structure --direction <d> --routes "grid-1d,grid-2d-expert,grid-mn"
```

| 模式 | K 分支含义 | 归因要求 |
|---|---|---|
| `tune` | 同方法、超参不同 | 冠军即结论；ablate 拆单项 |
| `structure` | **不同结构路线**，各自独立记录 | **每条路线单独归因**，不许混算；非冠军进 frontier |

`structure` 模式必须允许"只改 grid 不改 tile"这类改动。

---

## 3. 🔴 缺口 3：没有"局部调参 vs 结构选择"的决策门

现在 T-C 一上来就 `explore`，**没有一步判断该做哪个**。
而 opt 这次成功恰恰是因为它**判断对了该做局部调参**（删 clone、gate BK），
不是去改结构。反过来，现在我们若误判成结构改造，可能重写 kernel 却输给两个小改动。

### 修正：在 `explore` 前加 `diagnose` 决策门

```
binding = derive.py 输出
layer   = 分析层的分层成本模型

if layer == "implementation"  → mode=tune    （实现多做了工作，删掉即可）
if layer == "interface_split" → mode=structure（拆分/接口造成，要改结构）
if layer == "necessary_work"  → 换算法，explore 不适用
if layer == "measured"/unknown → 先补分析，不许 explore
```

**判据来自 A 路的 `layer` 字段**（我已经追给 `model-a` 了）。
这条把分析层和自研层真正接上——否则 `layer` 字段算了没人用。

---

## 4. 🟡 六个次要缺口

### 4.1 `methods.json` 六字段 vs 我们的 `candidates.yaml`

hygon `SKILL.md` §4.2.2 要求 methods 必填：
> 方法 ID、**改什么**、**为何可能有效**、**预期证据**、**精确目标证据**、**跳过理由**；
> **重试先前方法给 `retry_reason`**

我们现在只有 `direction` + `expect` + `hypothesis`。缺：

| 缺的字段 | 作用 |
|---|---|
| `expected_evidence` | 预期看到什么证据（不是预期多快）|
| `precise_target_evidence` | 精确到哪个指标/哪一行 |
| `skipped_reason`（枚举）| 为什么跳过更高优先级项 |
| `retry_reason` | 重试之前失败的方法必须说清为什么这次不一样 |

**加进 `candidates.yaml` schema（T-C）。**

### 4.2 方向预算的具体规则

hygon：**「每轴最多 2 项，跳过更高优先项写具体理由」**。
我们 `surfaces.yaml` 有方向预算概念（证伪 2 次封方向），但没有"每轴 2 项 + 跳过理由"。

### 4.3 五元组缺三项环境身份

hygon §2 要求确认：**完整 gfx 拼写、编译器、库提交、wave width**，并「AICC 与 DTK DCC/hipcc 分别记录」。

我们 `env` 只有 `host/device/sclk/torch/hip`。缺：**编译器版本、库提交、wave width**。
这些直接影响"能不能复现"。

### 4.4 「已关闭迭代不可覆盖；单 run 只允许一个写入者」

hygon §4.2 末。我们是 append-only 账本（天然不可覆盖），但**没有单写入者约束**。
三臂并行时若同一卡被两个进程写，会坏。

### 4.5 `unconfirmed` / `not_improved` / `unverified_methods` 三个正式状态

hygon：
> 「没有新鲜对照记 `unconfirmed`，重复结果落入噪声记 `not_improved`。
> 缺少消融/机制证据的方法仍记 `unverified_methods`。」

我们现在只有 `INCONCLUSIVE`。缺这三个语义区分。

### 4.6 registry 应该包含「我们自己」作对照

opt 的 §7 **自己就填了 6 字段**，第一条就是：

> 「**本卡 impl（对照，即我们最终交付的基础）**：静态 grid，`pid → (block, n-tile)`，
> block 由 device 侧 counts 的 cumsum 映射到 expert……」

**registry 不只是"别人的实现"，还要有自己的实现作对照**——否则无法判断"我们的结构输在哪"。
T-B 任务里我没让 `registry-b` 登记我们自己。

---

## 5. opt 的路线 vs 我们的方案（逐条）

| # | opt 实际做的 | 我们方案里有吗 |
|---|---|---|
| 1 | 先定义口径（event_isolated + graph replay 分段 + 环境指纹）| ✅ 但只在 T-D 口径规则，**没进 T-C 的测量流程** |
| 2 | 环境指纹每轮先测（95.4–95.8 干净）| ✅ D3 |
| 3 | **同窗口重测基线**，不信账本（0.18528 vs 0.1824）| ✅ C5.3 retest-base |
| 4 | 每个机会单独实验、一次一个改动 | ✅ C5.4 change_scope |
| 5 | **成本账先算**（combine 融 gemm2 靠流量账否掉，0 次实验）| ✅ C5.1 cost_account |
| 6 | **证否要双重证明**（gather：单 kernel −0.84% + 端到端 +3.2%）| ❌ **没要求"证否至少两条独立证据"** |
| 7 | **诚实说明数据缺陷**（round4 指纹脚本有 bug → 不进 headline）| ❌ 没要求"数据缺陷必须披露" |
| 8 | 三分类交付（正/负/未完成）| ⚠️ 提了没形式化 |
| 9 | **自己推导 ceiling**（"128×128 tile 在 1 CTA/CU 下算力上限 ~90 TF，与实测 89.7 对得上"）| ❌ **模型层没有"ceiling 推导"这一项** |
| 10 | §7 填了 4 个来源的 6 字段（含自己）| ⚠️ B 路在做，但没含"自己" |

**新增两条要补：**
- **证否需两条独立证据**（opt 的 gather 就是这么做的：单 kernel 口径 + 端到端口径）
- **数据缺陷必须披露**（opt 的 round4 bug 说明——这是诚信，也是可复现的前提）

---

## 6. hygon SKILL.md 五节 vs 我们的任务卡

| hygon 节 | 关键要求 | 我们有吗 |
|---|---|---|
| §1 定义任务与查证 | `contract.md`；优先复用已有实现；查 HCU 案例追到 **PR/MR/review/调用点/测试** | ⚠️ registry 有，但**没有"追到 PR/MR"的路径** |
| §2 建立执行环境 | `check_env` / `preflight`；**确认完整 gfx 拼写、编译器、库提交、wave width**；flat ABI 契约 | ❌ 五元组缺编译器/库/wave width |
| §3 冻结基线与回归矩阵 | **按参考质量区分四种起点**（数学 oracle / 冻结测速基线 / 当前 best / 探索中实现）；「**best 可以成为下一轮起点，不能替换 oracle 或重设容差**」；benchmark 改动也要重测基线 | ❌ **完全没有这条**——我们连 oracle 和 baseline 的角色都没分 |
| §4.1 观察与假设 | **遇到瓶颈必须用分析工具（必选步骤）**；不能只靠扫 tile/读源码/ISA grep；工具不可用时标记"诊断未完成"；roofline null 是未知、**预算只是建议不能据此宣布 bound** | ⚠️ 只有 `not_accounted`，没写"必须采集"和"预算不是结论" |
| §4.2 实现与验证 | methods 六字段；分支同组；close 串行跑四轮；**四轮全过才晋级**；unconfirmed/not_improved/unverified；**已关闭迭代不可覆盖、单写入者** | ⚠️ 部分（paired 有，其余缺）|
| §5 交付 | 报告补全"程序不能自动推出的解释"；**未跑的验证明确列出**；**收益落入噪声时总结，不无限试错**；**流程闭合 ≠ 项目验收**；经验摘要五要素 | ⚠️ 部分 |

**§3 的"四种起点"是最大的一块缺失。** 我们现在只有"卡内 baseline"和"候选"两种角色，
没有区分：
- **数学 oracle**（`reference()`，永不变）
- **冻结测速基线**（`impl-a`）
- **当前已确认 best**（可成为下一轮起点）
- **探索中的实现**（不进交付）

这四者混在一起会出大问题：比如把"当前 best"当成 oracle 去比正确性，或者用候选替换了 baseline。

---

## 7. 精修方案（P0 / P1 / P2）

### P0（必须改，否则会走错路）

| # | 修什么 | 落点 |
|---|---|---|
| P0-1 | **"tile 全平"降级**，不许据此断言极限；补硬规则「禁止用扫参饱和宣布证伪」 | `EXECUTION-PLAN` §1 + T-D |
| P0-2 | `explore` 拆 `tune` / `structure` 两模式 | T-C |
| P0-3 | 加 `diagnose` 决策门（`layer` → `tune`/`structure`/换算法/补分析） | T-C |
| P0-4 | **四种起点角色区分**（oracle / 测速基线 / 当前 best / 探索中），「best 不能替换 oracle 或重设容差」 | T-A + T-C |

### P1（影响质量）

| # | 修什么 | 落点 |
|---|---|---|
| P1-1 | candidates 补 `expected_evidence` / `precise_target_evidence` / `skipped_reason` / `retry_reason` | T-C |
| P1-2 | 五元组补**编译器版本 / 库提交 / wave width** | T-D |
| P1-3 | 三状态：`unconfirmed` / `not_improved` / `unverified_methods` | T-C |
| P1-4 | **证否需两条独立证据**（单 kernel + 端到端）| T-D 有效性门 |
| P1-5 | **数据缺陷必须披露**（如 opt 的 round4 指纹 bug）| 统一纪律 |
| P1-6 | 单写入者约束（同卡同时只一个进程写）| T-D |

### P2（锦上添花）

| # | 修什么 | 落点 |
|---|---|---|
| P2-1 | registry 加"我们自己"作对照（opt §7 已示范）| T-B 追加消息 |
| P2-2 | 模型层加 `ceiling` 推导（opt 自己推的"1 CTA/CU 下 ~90 TF"）| T-A 追加 |
| P2-3 | 「必须采集分析，不能只靠扫参/读源码」硬门 | T-D |
| P2-4 | 查证路径追到 PR/MR | T-B |
| P2-5 | 方向预算：每轴最多 2 项 + 跳过理由 | T-C |

---

## 8. 修正后的完备度

| 层 | 修正前 | 修正后 |
|---|---|---|
| 工具 | 5/5 | 5/5 |
| opt 方法论 | 7/10 | **10/10**（补证否双证据、数据缺陷披露、ceiling 推导）|
| hygon 策略 | 9/21 | **19/21**（补四种起点、采集必选、预算非结论、六字段、三状态、单写入者）|
| **最大风险** | 把扫参饱和当极限 → 直接跳过结构改造 | **已消除** |

剩 2 条明确不做：`hcu-knowledge-search`（需要外部知识库）、`assembly 直接改写对象`（超范围）。
