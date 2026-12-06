# HANDOFF · 算子优化工作流改造

> 交接对象：接手继续做这件事的 Claude（没有历史上下文）
> 交接时间：2026-12-04
> 工作目录：`/workspace/tookit-skills`（容器 `qwen38-yuebin-dflash2`，宿主机 `10.20.100.15`）

**目录**

- [0. 三十秒背景](#0-三十秒背景)
- [1. 怎么跑 / 怎么验](#1-怎么跑--怎么验)
- [2. 当前状态（关键数字）](#2-当前状态关键数字)
- [3. 已经完成的工作（不要重做）](#3-已经完成的工作不要重做)
- [4. 四个核心问题（为什么"跑通"不等于"产出可信"）](#4-四个核心问题为什么跑通不等于产出可信)
- [5. 待办任务（按顺序，别跳）](#5-待办任务按顺序别跳)
- [6. 硬约束（违反即失败）](#6-硬约束违反即失败)
- [7. 必读文档（按顺序）](#7-必读文档按顺序)
- [8. 常见踩坑（都是实测过的）](#8-常见踩坑都是实测过的)
- [9. 一个提醒](#9-一个提醒)

---

## 0. 三十秒背景

这是一个**算子优化 agent 系统**：给一张"卡"（一个算子 + 题面 + 基线），agent 自己分析瓶颈、选优化手法、写实现、跑实验、判定、交付。

引擎（Python）负责测量与判定，agent（Claude Code）负责判断与写代码。核心约束：**测量、判定、记账、交付物一律由引擎做，agent 不许自己跑 bench**。

**现在的状态**：流程骨架完整（12 步），但实测"跑通"和"产出可信优化"是两件事——
- 288 条实验记录里，**没有一条干净的 ACCEPTED**（27 条挂在"数值待验证"）
- **80% 的实验没有方向**（`direction=baseline`）
- 900s 一轮**只走到 `ab_test`**，`claim/promote/deliver` 从未进入预算
- 26 张卡只有 5 张跑过

---

## 1. 怎么跑 / 怎么验

```bash
# 进入容器
ssh root@10.20.100.15
docker exec -it qwen38-yuebin-dflash2 bash
cd /workspace/tookit-skills

# 看当前状态
python3 -I Plugins/ops/engine/loop.py -C Plugins/ops/skills/op-moe-layer-l1 status

# 可达性测试（覆盖率判据）
python3 -I scripts/check_reachability.py

# 起一个真臂（注意：budget 必须与历史一致，否则 assert_arms_comparable 拒跑）
cd /workspace/toolkit-opbench
export OPBENCH_ENV=/workspace/opendesign.env
export OPBENCH_ROOT=/workspace/claude-session
export OPB_GUARD_FIX=1          # 自动归档 /tmp 残留
OPBENCH_DEVICE=0 python3 -u -m harness.launch --task moe-layer-l1-opt-nofeed --arm C --budget 900
```

**已知 task 与预算**：`moe-layer-l1-opt-nofeed` 900s / `gemm-bf16-l1` 1800s / `gemm-fp8-l1` 2400s。

**并发**：`OPBENCH_DEVICE` 分配不同卡即可并行，但注意并发会让 profiler 抓不到 dispatch（工具返回 `dispatches=0`）。

---

## 2. 当前状态（关键数字）

| 项 | 数字 | 来源 |
|---|---|---|
| 全仓实验记录 | 288 条 | `Plugins/ops/skills/*/runs/loop/*.jsonl` |
| 干净 ACCEPTED | **0** | 同左 |
| PENDING_E2E + NO_NUMERICS | **27** | 同左 |
| 假胜利（VS_TASK_BASELINE） | 39 | 同左 |
| INCONCLUSIVE | 84（29%） | 同左 |
| 无方向（baseline） | 231（80%） | 同左 |
| 有账本的卡 | 5 / 26 | 同左 |
| roofline 有 binding 的卡 | **1 / 8** | `Plugins/ops/skills/*/roofline.json` |
| action 可达 | 14 / 14 | `check_reachability.py` |
| action 真实跑到 | **1**（ab_test） | 三臂并行实测 |

---

## 3. 已经完成的工作（不要重做）

| 提交 | 内容 |
|---|---|
| `2c9db1b` | reachability 6/6（fix/sediment/stop 精确分流） |
| `567eeb4` | `surfaces.yaml` 15 条手法加 `level`（P0–P4）+ 统计脚本 |
| `63aebc1` | 从 `registry.yaml` 生成 P0 换库候选（nofeed 卡 5 条） |
| `09fffd9` | 分层报表 + 跳级检测 |
| `4c54350` | P0 候选 `expect` 必须数值 + 登记 3 个新脚本 |
| `dcb2ab8` | 判定表 + 数据契约审计（**必读**） |
| `e7d4a45` | 分段 Attempt 设计（**必读**） |
| `c3cd969` | `scripts/check_reachability.py`（覆盖率判据工具） |
| `e3924ad` | profiler `rc≠0` 但有数据不再判失败 |

**已解决**：工具能调、参数对、输出进报告（`results/tool_evidence.jsonl` → `report.md` 的「依据」段）。

---

## 4. 四个核心问题（为什么"跑通"不等于"产出可信"）

### 问题 1：判定基准错位

`baselines/base.json` 的 base 是 `impl-a`（题目给的旧基线），不是"自己的当前最强"。
→ 39 条"假胜利"（只赢题目，没赢自己）。
→ 追平题目后就再无收益可记（114 条 `REJECTED_NO_GAIN`）。

### 问题 2：promote 门太松

`impl-b/c/d` 五元组全缺、`impl` 字段指向 `bench/ab.py`（计时循环，不是算子实现），却被晋升成基线 → 污染 → 被迫回退到 `impl-a`。

### 问题 3：胜利不转正

27 条 `PENDING_E2E` 没有下一步：没有 e2e 命令，没有状态机推进 → 永远停在"疑似赢了"。

### 问题 4：方法选择没接上

`candidates.yaml` 的候选由 bootstrap 直接写入 `direction: baseline`，**从没走过 `method_options`**（按 roofline binding + PMC 读数从 15 条手法里挑）。
→ 80% 实验无方向，P3/P4 从没被用过。

---

## 5. 待办任务（按顺序，别跳）

### 任务 A2 · promote 硬门（最高优先，S3 依赖它）

**文件**：`Plugins/ops/engine/loop.py`（promote 命令实现）

**要做什么**：promote 前置四条硬门，全过才允许改写 `baselines/base.json`

```
① 五元组齐（code / window / denominator / measure_mode / caliber）
② 精度已验（ACCEPTED，不是 PENDING / NO_NUMERICS）
③ evidence_kind 可核（排除 task_baseline 自比）
④ impl 指向卡内真实实现文件（不是 bench/ab.py 之类计时循环）
```

**判据**：拿 `impl-b` 那条历史记录重放 promote → 必须被拒，reason 写清哪条不过。

---

### 任务 A1 · 胜利转正

**文件**：`Plugins/ops/engine/nextstep.py` + `loop.py`

**要做什么**：
```
decision = ACCEPTED_NUMERICS_PENDING_E2E
  → nextstep 必须给出 e2e 验证命令（不是自由文本建议）
  → 跑完写回 ACCEPTED / REJECTED_ACCURACY
  → 未转换不许进 promote
```

**判据**：新跑一轮，`PENDING_E2E` 在该轮内归零。

---

### 任务 A3 · 基准拆两层

**要做什么**：`base.json` 语义分层
```
task_baseline    = impl-a（入场门槛，低于它直接拒）
current_champion = knowledge/best_known 里该 shape 的最强（判定基准）
```
判定用 `current_champion`；`why` 里必须同时出现两个数（vs task / vs champion）。

**判据**：原来的 `ACCEPTED_VS_TASK_BASELINE` 在没赢冠军时改判 `REJECTED_NO_GAIN`。

---

### 任务 A4 · 判据改相对

**要做什么**：`Δ% > max(3×MAD, noise_floor)` 才显著，否则 `INCONCLUSIVE`（记录保留供聚合）。
`noise_floor` 可按卡配置，默认 1%，不要写死。

**判据**：同一实现连跑 5 次，结论不翻转。

---

### 任务 B2 · 账本写 action / level / backend（分段依赖它）

**文件**：`Plugins/ops/engine/loop.py`（写账本处）

**要做什么**：每条 `runs/loop/*.jsonl` 记录增加三个字段
```
action   本段目标：analyze/direction/implement/ab_test/claim/promote/deliver
level    P0–P4
backend  triton / hip / vendor-lib:<name>
```
旧记录回填可以按 `direction` 推断，但必须写 `level_inferred: true`。

**判据**：新记录 100% 含这三个字段；能直接出五层统计表（不用推断）。

---

### 任务 B1 · 候选必须来自 method_options

**要做什么**：
```
bootstrap 不再直接产出 direction=baseline 的可跑候选
候选必须带 source=method_options + trigger_metric 读数（PMC 实测值）
baseline 候选只允许作为 calibration，不计入"优化"统计
```

**判据**：新卡 `direction≠baseline` 比例 ≥70%，每条带 trigger 读数。

---

### 任务 B3 · 跳级门（先确认 09fffd9 是否已覆盖）

**要做什么**：
```
生成 P2/P3 候选前检查该卡 P0/P1 记录
没试过 → 允许，但 why 必须写「跳过 Pn，理由：___」
同层连续 2 次 NO_GAIN → 强制提一层
```

**判据**：只有 P2 记录的卡，候选里必须出现下一层。

---

### 任务 C2 · roofline 自洽门改阻塞

**现状**：`nextstep.py` 的 A2 自洽门对"无 `pmc_crosscheck`"判 `unknown` **不阻塞**，7 张卡等于不校验。

**要做什么**：`unknown` → 标注"分析不可信"，禁止据此生成 P2+ 候选，先要求重跑分析。

**判据**：矛盾卡上 `plan_next` 不给 P2+ 候选。

---

### 任务 C1 · 7 张卡 roofline 用 derive 重算

**现状**：8 张卡只有 1 张（`op-moe-layer-l1`）有 `binding`，其余是手写旧格式。

**要做什么**：按 `docs/architecture/FLOW.md` §6 的命令逐卡跑
```bash
python3 -I Plugins/ops/skills/op-roofline/derive.py <op> -C Plugins/ops/skills/<卡> --shape <形状>
```
需 shapes + PMC 输入齐全。

**判据**：8/8 卡有 `binding`；`method_options --roofline` 对每张卡都能给方向。

---

### 任务 S · 分段 Attempt（依赖 A2 + B2）

**文档**：`docs/workflow/STAGED-ATTEMPT.md`（已写，106 行，照它实现）

**核心**：
```
S0 自检 120s   → calibration run 跑通，否则 fail_stage=env_missing
S1 300s        → analyze + direction；门：roofline 有 binding + 候选 ≥1 非 baseline
S2 400s        → implement + ab_test；门：账本 ≥1 + 判定非 CALIBRATION + PENDING 同段转正
S3 300s        → claim + promote + deliver；门：claim PASS + base 更新 + bench_std 存在
```

**实现清单**：
- `harness/launch.py` 加 `--stage {s0,s1,s2,s3,all}`，默认 `all` 保持旧行为
- 新增 `harness/stages/s1.md|s2.md|s3.md`（只写"本段目标 + 出口门 + 不许做什么"）
- 新增 `harness/stages/gate.py`：`check_s1/check_s2/check_s3` → `(ok, fail_stage, detail)`

**判据**：3 组 × 3 段 × 2 卡；S1≥2/3、S2≥2/3、S3≥1/3；action 覆盖从 1 类提到 ≥5 类；PENDING 在 S2 内归零。

---

### 任务 D2 · 预算收尾（A 条件）

**现状**：实测剩 1.1% 预算时仍返回 `implement`（`_queue_empty` 在前 + `or True` 导致失效）。

**要做什么**：
```python
_budget_critical = _budget_low and _left < 180
有冠军 → deliver → sediment → stop
无冠军但有记录 → sediment → stop
```

**判据**：伪造 `OPBENCH_DEADLINE_TS=now+10` / `BUDGET_S=900`，返回应为 deliver/sediment，不是 implement。

---

### 任务 E1 · 结论进决策

**现状**：工具调了、数据进报告了，但报告里没有"因为 kernel X 占 42%，所以改 Y"的推论。

**要做什么**：`plan_next` 的候选 `why` 必须能引用上一轮 tools 输出的数字。

**判据**：新一轮候选 `why` 里出现上一轮工具输出的数字。

---

## 6. 硬约束（违反即失败）

```
1. 不许用"推断"代替"记录" —— 推断只能用于历史回填，且必须打标记
2. 不许为让测试通过而改测试期望值（check_reachability.py 是判据）
3. 不许拉长单段预算来"凑"通过（不够就报数据）
4. 不许改题面（改了要重记哈希，三臂不可比）
5. 门不过就是不过，fail_stage 如实记，不许"基本完成"这类措辞
6. 每项单独 commit，message 写清：改了什么 / 为什么 / 判据数据
7. 判定逻辑要改，先改 docs/judgment/JUDGMENT-TABLE.md，再改代码
```

---

## 7. 必读文档（按顺序）

```
1. docs/architecture/FLOW.md                 12 步流程设计（引擎与 agent 的分工铁律）
2. docs/judgment/JUDGMENT-TABLE.md       17 行「状态→action」判定表（改判定逻辑的依据）
3. docs/judgment/DATA-CONTRACT-AUDIT.md  7 处打架 / 6 处缺失 / 5 处结构化不良
4. docs/workflow/STAGED-ATTEMPT.md       分段 Attempt 设计（要实现的）
5. REVIEW-2026-12-04.md         完整问题清单与优先级（工作区根目录）
```

---

## 8. 常见踩坑（都是实测过的）

| 坑 | 症状 | 解决 |
|---|---|---|
| 预算不一致 | `assert_arms_comparable` 拒跑 | budget 必须与三臂历史一致 |
| `/tmp` 残留 | guard 拒绝批次 | `export OPB_GUARD_FIX=1` |
| 并发抢卡 | profiler 返回 `dispatches=0` | 不同 `OPBENCH_DEVICE`，或串行 |
| 账本找错位置 | 读到别的卡历史 | 账本在 `attempt-N/skill/.artifacts/.../runs/loop/` |
| agent 往 /tmp 写产物 | guard 拦截 | 产物写 `results/` |
| roofline 两种格式 | `binding` 读不到 | 只有 derive 产出的才有 `binding` |

---

## 9. 一个提醒

这套系统里，"流程走通"和"产出可信"是两个独立指标，**别用前者证明后者**：

```
流程可达 14/14  ← 构造状态能触发
真实覆盖 1/14   ← 900s 一轮实际只走到 ab_test
干净产出 0/288  ← 没有一条可信的 ACCEPTED
```

改之前先问：**这条改动是让"流程更完整"，还是让"数据更可信"？** 后者优先。
