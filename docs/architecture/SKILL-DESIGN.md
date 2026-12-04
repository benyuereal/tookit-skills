# SKILL-DESIGN · 我们的 Skill 完整设计与测试验证方案

> 2026-12-02。参照业主给的《算子优化 Skill + 测试验证方案》落地，
> 但**不是照抄**：我们已经有 70 个脚本 + 24 个引擎模块 + 176 个测试文件，
> 所以这份文档的重点是"我们的东西怎么按三层分离重组"，而不是"从零建一个 skill"。

**目录**

- [一、设计理念：三层分离](#一设计理念三层分离)
- [二、目录结构（对照）](#二目录结构对照)
- [三、Skill 本体：编号工作流 + 产物链](#三skill-本体编号工作流--产物链)
- [四、脚本清单（对照业主方案）](#四脚本清单对照业主方案)
- [五、Hook 配置（已落地）](#五hook-配置已落地)
- [六、references 组织](#六references-组织)
- [七、⚠️ 当前最大问题：CLAUDE.md 写反了](#七-当前最大问题claudemd-写反了)
- [八、测试验证方案（L0–L3）](#八测试验证方案l0l3)
- [九、落地路线（下一步）](#九落地路线下一步)
- [十、一句话](#十一句话)

---

## 一、设计理念：三层分离

| 层 | 职责 | 我们的对应 | 状态 |
|---|---|---|---|
| **Skill** | 聪明地做：流程知识、判断规则、步骤依赖 | 26 个 `SKILL.md`（`auto-iteration` 是主入口）+ `CLAUDE.md` | ⚠️ **CLAUDE.md 写反了，见 §7** |
| **脚本** | 可信地做：输入输出确定、结果必须可信 | `engine/loop.py`（4400 行，六道门）+ 70 个 `scripts/` | ✅ 最强的一层 |
| **Hook** | 必须做：生命周期触发、100% 确定性 | `Plugins/ops/hooks/ops_gate.py`（唯一 PreToolUse；内含 G/H 两条流程规矩） | ✅ 已合并（`gate_check.py` 2026-12-02 并入后删除） |

**核心纪律**（业主原话）：**提示词是"请求，而不是保证"**。
所以「必须做」的事不能只写在 SKILL.md 里，要有 Hook 或退出码兜底。

---

## 二、目录结构（对照）

### 业主方案
```
operator-optimizer/
├── SKILL.md                  # 200–400 行，编号工作流
├── scripts/                  # measure_peak / verify / benchmark / gate_check
├── references/               # roofline-rules / optimization-patterns / anti-patterns
├── assets/report-template.md
└── tests/                    # L0 pytest / L1 hook / L2 harness
```

### 我们的实况
```
Plugins/ops/
├── hooks/
│   └── ops_gate.py               ✅ 唯一 PreToolUse（含 G/H 流程规矩）
│   └── test_ops_gate_rules.py    ✅ L0（59 用例）
│   └── test_hook_protocol.py     ✅ L1（37 用例）
│   └── test_hook_assembly.py     ✅ L2（20 用例）
├── engine/                       24 个模块（判定/地板/记账/编排）
│   ├── loop.py                   六道门 + 唯一跑 bench 的地方
│   ├── judge.py                  判定（唯一实现）
│   ├── caliber.py                五元组
│   ├── floor.py                  地板（唯一实现）
│   ├── nextstep.py               下一步策略
│   ├── selfdev.py                自研层纪律（diagnose/四角色/三状态）
│   └── paired.py                 四轮 AB/BA
├── skills/
│   ├── auto-iteration/SKILL.md      主入口：六步闭环
│   ├── op-roofline/SKILL.md      分析层
│   ├── op-moe-layer-l1/SKILL.md  本题的卡
│   └── …（26 个）
├── references/                   按 skill 分（每个 skill 自带 references/）
│   ├── implementations/          ✅ 参照实现 registry（今天新建，11 条）
│   └── …
└── tests/                        L0/L2 混合（见 docs/judgment/TESTING.md）
```

**关键差异**：
- 方案是**一个 skill 包打天下**；我们是**一个主 skill（auto-iteration）+ 26 个卡 skill**
- 方案的 references 是"分类规则 + 优化模式库"；我们的 references 是**每张卡自己的知识**
- 方案只有一个 `gate_check.py`；我们有**六道门的机械实现**（更强）+ 唯一的 `ops_gate.py`
  （2026-12-02 起 `gate_check.py` 的两条流程规矩已并入 `ops_gate.py`，原文件删除）

**不需要改造目录结构。** 需要补的是 §7 的 CLAUDE.md 和 §5 的编号+产物链。

---

## 三、Skill 本体：编号工作流 + 产物链

### 3.1 frontmatter 必须满足两条

**① `name` 必须与目录名一致**（今天实测的坑）

Claude Code 会**静默丢弃** `name` 与目录名不一致的 skill：不报错、不警告，
只是不出现在 agent 的可用 skill 列表里。

实测：25 个 `op-*` 目录里 4 个 name 不一致 → agent 只收到 21 个。
其中 `op-moe-layer-l1`（本题的卡，name 写成 `moe-layer-l1`）**从来没被 agent 看见过**。

→ 检查器：`python3 -I scripts/check_skill_names.py`（已进 CI）

**② `description` 必须写用户口语化的触发短语**

它是**唯一在会话启动时预加载**的内容（每个约 100 tokens）。Claude 完全依赖它
判断是否翻开手册。写 "operator optimization" 这类术语没用，要写：

- 「优化这个算子」「kernel 太慢了」「帮我做 roofline 分析」
- 「看看瓶颈在哪」「怎么提升吞吐」「还能不能再快一点」

### 3.2 正文：12 类 task_type + 产物链

我们的编号工作流不是 Step 1→8，而是**12 类 task_type**（见 `docs/architecture/ARCH-COORDINATOR.md`）：

| # | task_type | 上游产物（消费）| 命令 | 下游产物（产出）|
|---|---|---|---|---|
| 1 | `card` | task.md + reference.py | `op_bootstrap` | 卡骨架 |
| 2 | `analyze` | 卡 + shapes | `derive.py` | **`roofline.json`** |
| 3 | `direction` | roofline.json | `check_means` + 写 yaml | `candidates.yaml` |
| 4 | `implement` | 候选 `forge: manual` | `variant_forge` / agent | **`impl.py`** |
| 5 | `ab_test` | impl + variant 注册 | **`loop.py run`** | **`runs/loop/*.jsonl`** |
| 6 | `ablate` | 有冠军记录 | `loop.py ablate` | attribution |
| 7 | `isa` | 声称 low-level 优化 | `isa_probe` | ISA 证据 |
| 8 | `paired` | 差异在噪声内 | `loop.py paired` | 四轮确认 |
| 9 | `claim` | 有记录 | `loop.py claim` | PASS/FAIL |
| 10 | `promote` | claim PASS 且更快 | `loop.py promote` | `base.json` |
| 11 | `deliver` | 冠军已定 | `run --bench-std --report` | **bench_std + report** |
| 12 | `sediment` | 有冠军 | `distill_knowledge` | **`knowledge/`** |

**判定两条规则**（这就是产物链的机械保证）：
1. **上游产物不存在 → 该 task 不可达**（不能跳步）
2. **下游产物已存在且有效 → 该 task 已完成**（不重复做）

**两个硬闸门**：
- `stop` 在最前（省时间）
- `analyze` 在中间（`layer=unknown` 时**禁止往下走** —— hygon「roofline null 是未知」）

### 3.3 三条刚性约束（贯穿全流程）

1. **正确性先于性能** —— `acc_probe` / `opverify` 失败即终止该候选，不许计时
2. **计时必须可信** —— warmup + median/MAD + 配对裁决，不许用单次最快值
3. **一次只改一个变量** —— 多个同时改动无法归因

---

## 四、脚本清单（对照业主方案）

| 业主方案 | 我们的实现 | 强化 |
|---|---|---|
| `measure_peak.py` | `probe_stream.py`（带宽四档：纯读/纯写/1:1/2:1）+ `probe_pattern.py` + `op-roofline/constants.yaml`（带实测来源）| 读写比**分档**，不是单一峰值 |
| `verify.py` | `bench/acc_probe.py` + `scripts/opverify.py` + `judge.py`（fail-closed）| 判据**单一实现**，被 ablate 复用 |
| `benchmark.py` | `bench/ab.py`（同进程 A/B）+ `judge.py`（3×MAD）+ `engine/paired.py`（四轮 ABBA）| 同口径 + 四轮配对 |
| `ops_gate.py`（原 gate_check） | **`loop.py` 六道门**（candidates 登记 / bottleneck 归因 / done_when / 方向预算 / refuted 拒跑 / allowed_actions）+ `guard.py` + `hooks/ops_gate.py` 的 G/H 流程规矩 | 六道 + 一道 |

**→ 这一层我们比方案强，不需要改造。**
需要补的是**统一 `--json` 输出契约**（部分脚本有，没统一）。

---

## 五、Hook 配置（已落地）

### 5.1 已实现

> 2026-12-02 晚：`gate_check.py` 已合并进 `ops_gate.py` 并删除；下面这段保留为
> 当天的设计记录（协议与规矩仍然成立，只是入口只剩一个 hook）。

`Plugins/ops/hooks/gate_check.py`（7629 B，`4792e4e`）：

| 规矩 | 拦什么 | 退出码 |
|---|---|---|
| 1 | 直接调 `bench/ab.py` / `acc_probe.py` | 2 = 阻断 |
| 2 | 优化类实验前没做 roofline（`direction=baseline` 豁免）| 2 = 阻断 |
| — | 读不到事件 / JSON 非法 / hook 自己崩 | 0 = 放行（不锁死 agent）|

**协议**：stdin 收 Claude Code 事件 JSON，`exit 0` 放行 / `exit 2` 阻断。

### 5.2 装配位置

`harness/arms/c.py` 的 `stage_files()` 生成 `.claude/settings.local.json`：

```json
{
  "enabledPlugins": {"ops@dcu-toolkit-marketplace": true},
  "hooks": {"PreToolUse": [{"matcher": "Bash",
    "hooks": [{"type": "command",
               "command": "python3 ${CLAUDE_PLUGIN_ROOT}/hooks/ops_gate.py"}]}]}
}
```

### 5.3 待补（业主方案里的第二条 Hook）

方案的「候选文件写入后自动触发 verify」我们还没做。优先级低于 P0。

---

## 六、references 组织

### 业主方案
- `roofline-rules.md`：分类规则（AI > ridge → compute-bound 等）
- `optimization-patterns.md`：按瓶颈类型组织
- `anti-patterns.md`：明确禁止

### 我们的对应
| 方案 | 我们 | 状态 |
|---|---|---|
| roofline-rules | `op-roofline/references/{cards,rules,pipeline}.md` + `models/grouped_gemm.py` | ✅ 有，且**有可执行的模型** |
| optimization-patterns | `auto-iteration/references/{surfaces,bound-to-class,dominant-to-surface}.yaml` + `candidates.md` | ✅ 有，且**机器可路由** |
| **anti-patterns** | **散落在各 skill 的「不适用」段** | ⚠️ **缺一份集中的** |
| **参照实现 registry** | `auto-iteration/references/implementations/`（11 条，今天新建）| ✅ 方案里没有，是我们的增量 |

**待补**：`auto-iteration/references/anti-patterns.md` —— 把散落的"不要做什么"集中。
今天已有素材（split-K 三票否决 / persistent +18.6% / combine 融 gemm2 持平也输 /
A gather 0.84% / tile 全负），可以直接写。

---

## 七、⚠️ 当前最大问题：CLAUDE.md 写反了

### 实测证据

**实验**：C 臂 + `Skill` 加入白名单 + skill name 全部修好（列表 21→31，含 `op-moe-layer-l1`）
+ Hook 挂上，budget 900s。

**结果**：43 次工具调用，**`Skill` = 0**，全部 Bash/Read。

**但 agent 确实进了引擎**（跑了 `loop.py run impl-a`），只是靠 `cat` 读源码硬摸，
读了 `selfdev precheck`、`cost_account`、`measure_mode`……花大量调用在理解引擎。

### 根因：CLAUDE.md 的 6 处设计缺陷

| # | 问题 | 位置 | 后果 |
|---|---|---|---|
| 1 | **「第一优先级：产出 bench_std.json」「你只有一次机会」** | 第 3-10 行 | agent 注意力全在"赶紧出数"，不会花 30 秒加载 skill |
| 2 | **「用 `Skill` 工具加载 skill」只有一句，没说是哪个、没说为什么** | 第 15 行 | 说了等于没说 |
| 3 | **「允许：看 op-atlas/INDEX.md」** | 第 12 行 | 暗示用 Bash 读文件就够了 |
| 4 | **「怎么迭代你自己决定 —— 建基准、读源码、换实现都行，引擎不规定步骤」** | 第 19 行 | **等于明确鼓励绕过 skill** |
| 5 | **「卡住了就问引擎（它只是参考，不是命令）」** | 第 47 行 | 引擎被降格为"参考" |
| 6 | **没有产物链概念** | 全文 | 设计文档要求的"每步产物是下一步输入"完全没有 |

### 核心矛盾

> 设计文档说：Skill 是**按需查阅的专家操作手册，先加载**。
> 我们的 CLAUDE.md 说：**「怎么迭代你自己决定」「引擎不规定步骤」**。
>
> **两句话直接冲突。**

### 修法

CLAUDE.md 必须改成：

```
## 第 0 步（必做，约 30 秒）：加载 skill

在写任何代码、跑任何实验之前，先用 Skill 工具加载：

    Skill(skill="ops:auto-iteration")

它给出六步闭环的操作手册。本题的卡也有 skill：`ops:op-moe-layer-l1`。

为什么必须：不加载 skill，你会靠 cat 读引擎源码猜流程——实测这样花 10 分钟，
而且会漏掉引擎的五道审计门。
```

并删掉「怎么迭代你自己决定」这类话。

---

## 八、测试验证方案（L0–L3）

**详细版在 `docs/judgment/TESTING.md`**（今天新建，`dd2d7fa`）。这里只列摘要：

| 层 | 测什么 | 调模型 | 成本 | 我们的覆盖 |
|---|---|---|---|---|
| **L0** | 脚本输入输出与退出码 | 否 | 免费毫秒级 | `hooks/test_ops_gate_rules.py` 59 用例 + 现有全量用例 |
| **L1** | Hook 对给定事件阻断/放行 | 否 | 免费毫秒级 | `hooks/test_hook_protocol.py` 37 用例 |
| **L2** | Hook 是否装配进插件；产物链顺序 | 否（scripted）| 免费无 API key | `hooks/test_hook_assembly.py` 20 用例 + `tests/test_workflow_chain.py` |
| **L3** | 真实 Claude 是否按 Skill 走完流程 | 是 | 付费 | 三臂跑批（A/C/D）|

**口诀**：**如果这个问题不需要 Claude 开口就能回答，就不要让 Claude 开口。**

**变异验证已做**（`dd2d7fa`）：
- `BLOCK=2 → BLOCK=0` → 33 个测试红 → 还原 → 100 个全绿

---

## 九、落地路线（下一步）

| 顺序 | 做什么 | 为什么 |
|---|---|---|
| **1** | **改 CLAUDE.md（第 0 步加载 skill + 删"你自己决定"）** | 这是 agent 不进引擎的直接原因 |
| 2 | 重跑单臂验证：看 Skill 调用是否出现 | 只有改完才测得出来 |
| 3 | 补 `anti-patterns.md`（集中"不要做什么"）| 散落各处，agent 找不到 |
| 4 | `nextstep.py` 扩 12 类 task_type | 让 coordinator 真正能判 |
| 5 | 补第二条 Hook（写入候选后自动 verify）| 方案里有，我们没做 |
| 6 | 三臂重跑（改实验条件后必须一起跑）| Skill 可用后的首次公平对比 |

---

## 十、一句话

> **我们的脚本层和 Hook 层已经比方案强。真正的短板是 Skill 层——
> 不是 skill 写得不好（168 个里有内容），而是 CLAUDE.md 在教 agent「不用 skill，自己摸」。
>
> 改一行 CLAUDE.md，比再写 10 个 skill 有用。**
