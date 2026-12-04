# PROMPT-INVENTORY —— 算子优化仓库「手工拼提示词」盘点与模板化台账

- **日期**：2026-12-04
- **范围**：`Plugins/ops/**`（294 个 .py，其中 `engine/` 36 个）
- **方法**：AST 全量扫（每个函数统计 `.append(` / `"\n".join(` / 中文文案量）＋ 逐函数人工判形状
- **铁律**：**对外输出必须逐字节不变**。这些文本是喂给被测 agent 的提示词，改一个空格就是改 benchmark。
  守门人：`Plugins/ops/tests/test_prompt_templates.py`（14 条快照，逐字节比）。
- **本轮落地**：**7 个模板 / 3 个文件 / 12 处 `lines.append`** 改成「静态模板 + 占位符」。

---

## 0. 结论速览

| 指标 | HEAD | 现在 |
|---|---|---|
| `lines.append(` 手工拼行（`Plugins/ops` 跟踪文件） | **52** | **40**（−12） |
| 其中 `engine/` | **25** | **13** |
| `return "\n".join(...)`（返回值型文本块） | 18 | 13 |
| `.append(` / `"\n".join(` 的调用点总数 | — | 891 处 / 444 个函数 |
| 有实质中文文案的函数（≥150 汉字或含 append） | — | 725 个 |
| 本轮新增模板 | — | **7** |
| 逐字节快照 | — | **14**（100% 相同） |
| 全量回归 | — | `1685 passed, 10 skipped, 0 failed` |

**一句话**：`.append(` 在全仓遍地都是（891 处），但**真正的「提示词 append 墙」只有 52 处、
集中在 12 个函数里**；剩下 800 多处是诊断消息、数据列表、流式 CLI 输出、数值表格 ——
模板化它们只有负收益（§6 给了三个对比例子）。

本轮只动**形状最规整、风险最低**的 3 个文件；4 个正被并行改的文件（`loop.py` / `nextstep.py` /
`escalation.py` / `opt_matrix.py`）**只盘点、出方案，一行不改**（§5）。

---

## 1. 判据：什么**该**模板化，什么**不该**

一条文本值得模板化，必须同时满足 A1–A4：

| # | 判据 | 反例 |
|---|---|---|
| **A1 固定骨架** | 一段文本由固定的 N 行组成，行序和措辞是契约 | 「这次为什么失败」一句话，每次不同 |
| **A2 重复形状** | 同一组行按列表重复 N 次（`for x in xs: lines.append(...)`） | 每个分支一段不同散文的 `if/elif` 链 |
| **A3 可选段** | 某些行由条件决定出现/消失（`if t.get("x"): lines.append`） | 行内半句拼接 `"前" + ("中" if c else "") + "后"` |
| **A4 对外可见** | 输出给被测 agent 或人看 | 只写进日志/异常栈内部 |

**并且**模板化后要达到「代码只负责算值」：正文一个字都不留在 `.py` 里。

以下五类**明确不改**（§2.3 有逐条落点）：

| # | 类别 | 为什么模板化是负收益 |
|---|---|---|
| **E1** 诊断/错误消息 | 每条对应一个不同判据，措辞一次性；模板化 = 把 `if` 搬进模板文件，可读性更差 | |
| **E2** 数据列表 | `.append` 的是路径/键/记录/字典，不是文本；它本来就不该是模板 | |
| **E3** 流式 CLI 输出 | `print()` 逐行吐出，且交错着读写磁盘/子进程；模板化要重写控制流 | |
| **E4** 数值表格 | 列宽/单位对齐/`%.3f` 是计算，模板表达不了 | |
| **E5** 生成物源码 | 用 append 生成 `.sh`/`.py` 源码（代码生成），不是提示词 | |

---

## 2. 盘点清单

### 2.1 A 档：**本轮已模板化**（4 个函数 → 7 个模板）

行号是**重构前**的（重构后这些 append 全部消失）。

| 文件:行 | 函数 | 这段文本的用途 | 文本行数 | 循环/条件 | 难度 | 落到哪个模板 |
|---|---|---|---|---|---|---|
| `engine/toolbox.py:595-612` | `detail()` | `toolbox --all` 全量工具明细（人读 + agent 兜底） | 11 行/工具 | 循环 9 行；`tool`/`maps_to`/`known_issue` 三个可选行 | 易 | `toolbox/detail.txt` |
| `engine/toolbox.py:558-592` | `render()` | `status` 的「可用工具」段（按 stage 只露 3–5 条） | 2 行 | 循环 1 行；「另有 N 个」可选行 | 易 | `toolbox/list.txt` |
| `engine/tool_evidence.py:56-85` | `format_evidence()` | report 的「## 依据（工具输出）」逐条证据 | 1 行/工具 | 循环 1 行；失败的 `（失败）` 标记 | 易 | `evidence/list.txt` |
| `engine/task_split.py:159-190` | `_body()` | D2 任务块：这一轮**只做一件事** | 4–5 行 | 4 分支（register/implement/tune/ablate），无循环 | 易 | `task/{register,implement,tune,ablate}.txt` |

合计：**12 处 `lines.append`（含 4 处 `"\n".join([...])`）→ 0 处**，`engine/` 的 `lines.append` 25 → 13。

### 2.2 A 档待做（P1/P2）—— 有模板形状，但这轮没动

| 文件:行 | 函数 | 用途 | 处数 | 循环/条件 | 难度 | 结论 / 阻塞点 |
|---|---|---|---|---|---|---|
| `skills/op-roofline/models/mqa_logits.py:123` | `verdict()` | roofline 人读结论（3 个顶层 caveat + 实测对账） | 16 | 3 层 if（含嵌套） | 中 | **P1**，但被「模型文件零 import」约束挡住，见下 |
| `skills/op-roofline/models/sparse_mla.py:164` | `verdict()` | 同上（MLA 变体） | 11 | 3 层 if | 中 | **P1**，同一阻塞 |
| `skills/op-roofline/models/grouped_gemm.py:1120` | `verdict()` | 同上（grouped GEMM，行更密） | 14 | 2 层 if | 中 | **P1**，同一阻塞 |
| `engine/propose.py:319` | `_props_block()` | 「拟做 N 条」候选列表（每条例 4 行） | 4 | 循环 | 易 | **P1**，阻塞：该文件有他人 WIP，不能 add |
| `engine/propose.py:333` | `_skipped_block()` | 「没出的原因」逐条 | 1 | 循环 | 易 | 同上 |
| `engine/perf_targets.py:449` | `notes()` | 首屏补充行（缺什么/为什么） | 5 | 条件 | 中 | **P2** |
| `engine/ctx.py:236` | `derive_phase()` | 阶段推导 + 横幅文案 | 7 | 条件 | 难 | **P2**：状态派生和文案缠在一起，要先拆函数 |
| `engine/ctx.py:367` | `failed_plans_text()` | `别再试：A（原因）/ B` | 1 | **行内条件** | 易 | **P2**：需要行内条件语法，本轮渲染器刻意不支持 |
| `engine/persist.py:1170` | `_step_brief()` | brief 生成 | 5 | 循环 | 中 | **P2** |
| `hooks/ops_gate.py:670` | `decide()` | 拦截提示「怎么解：」+ `HELP[code]` | 4 | 循环 | 易 | **P2**：形状规整，但 hooks 有独立装配测试 |
| `hooks/ops_stop.py:212` | `check()` | 收工前的拒绝理由 | 2 | 条件 | 中 | **P2** |
| `engine/selfdev.py:1174` | `batch_standings()` | 本批冠军/frontier 说明 | 3 | 条件 | 中 | **P2**（返回 dict，只有 `reason` 是文案） |

**roofline 三个 `verdict()` 的阻塞点（要先定架构，再动手）**：
`op-roofline/models/*.py` 是**零 import 的纯数值模型**（可被 `derive.py` 按路径加载、可整目录复制到臂里）。
跨层去读 `Plugins/ops/instrument/prompts/` 会引入一个部署依赖。两条路可选：
1. 模板下沉到 `skills/op-roofline/prompts/`（推荐：模型与模板同层，复制即走）；
2. 复用 `instrument/prompts/`（与全仓统一，但模型不再是零依赖）。
**这是架构决定，不该由重构顺手拍**，所以本轮只登记。

### 2.3 B 档：评估后决定**不改**（按类别，给代表落点）

| 类别 | 规模（估） | 代表落点 | 结论 |
|---|---|---|---|
| **E1** 诊断/错误消息 | ~40 个函数 / ~200 处 | `selfdev.py:674 cost_account_problems`(7)、`selfdev.py:774 field_problems`(5)、`caliber.py:207 stamp_problems`(7)、`caliber.py:250 verify_artifact_identity`(4)、`persist.py:1395 verify_readback`(28)、`loop.py:477 bottleneck_problems`(9)、`escalation.py:959 gate_problems`(5)、`nextstep.py:553 preflight`(8) | 不改 |
| **E2** 数据列表 | ~600 处 | `iterate.py:169 refuted_directions`(3)、`ablate.py:61 _artifact_roots`(3)、`receipts.py:157 load_all`(4)、`persist.py:325 _step_ledger`(7)、`tests/**` 里的夹具构造 | 不改 |
| **E3** 流式 CLI 输出 | ~250 处 `print()` | `paired.py:329 cmd_paired`（逐行 print + 立即算判定）、`loop.py:2898 cmd_status` 的一部分 | 不改 |
| **E4** 数值表格 | ~150 处 | `opt_matrix.py:343 utilizations`(6)、`skills/*/bench/ab.py` 的 median/MAD 表 | 不改 |
| **E5** 生成物源码 | ~350 处 | `scripts/op_bootstrap.py`、`engine/templates/ab_generic.py`（生成 `.py` 模板源码） | 不改 |
| 测试代码里的 append | ~200 处 | `tests/**`（构造 yaml 文本、期望值） | 不改 |

> 提醒：`.append(` 的**总数**不是指标。891 处里能算「文本块」的不到 60 处 —— 这也是为什么
> 只按 `grep lines.append | wc -l` 排期会把工量估大 15 倍。

### 2.4 冻结文件（只盘点，方案见 §5）

| 文件 | 行数 | 含 append 的函数 | `lines.append` | 汉字量 | 结论 |
|---|---|---|---|---|---|
| `engine/loop.py` | 7272 | 42 | 8 | 10046 | 方案 §5.1 |
| `engine/nextstep.py` | 4048 | 23 | 2 | 7133 | 方案 §5.2 |
| `engine/escalation.py` | 982 | 10 | 0 | 1311 | 方案 §5.3 |
| `engine/opt_matrix.py` | 529 | 4 | 0 | 262 | 方案 §5.4 |

---

## 3. 模板目录与占位符

```
Plugins/ops/instrument/
  render.py                 ← 唯一渲染器：严格模式 + --check（语法/占位符/调用方三向对账）
  PROMPT-INVENTORY.md       ← 本文件
  prompts/
    README.md               ← 模板清单（用途/占位符/调用方/快照）
    toolbox/detail.txt      ← count, max_tools, loop:tools{id,what,when,stages,paths,tool,maps_to,known_issue,cmd}
    toolbox/list.txt        ← stage_label, stage_when, hidden, loop_py, loop:tools{id,what,cmd}
    evidence/list.txt       ← loop:rows{tool,mark,ts,text}
    task/register.txt       ← variant
    task/implement.txt      ← variant, means
    task/tune.txt           ← variant
    task/ablate.txt         ← champion
```

语法（详见 `render.py` 顶部）：

| 标签 | 语义 |
|---|---|
| `{{name}}` | 变量（可点号取嵌套）；**缺失 → 抛异常**，不静默变空串 |
| `{{if:k}} … {{endif}}` | 条件段：假 → 整段行消失 |
| `{{if:k}}正文{{endif}}` | 独占整行 = 可选行（条件假连行尾换行一起消失） |
| `{{loop:k}} … {{endloop}}` | 循环段：每个元素把段内行展开一遍 |
| 心智模型 | **模板 = 逐行行模板，输出 = 渲染后的行用 `\n` 连接**（空行即空行，不写 `\n`，不多尾换行） |

配色理由：占位符用**双**花括号 —— 提示词正文里满是 `{card}`、JSON 字面量、`%s`；
单花括号做占位符就得转义正文，而「逐字节不变」依赖「正文原样抄进模板」的可目视核对。

---

## 4. 逐字节一致性证明

```
$ python3 -m pytest Plugins/ops/tests/test_prompt_templates.py -q
22 passed

$ python3 -I Plugins/ops/instrument/render.py --check
✓ 模板体检通过：7 个模板，语法/占位符/调用方对账/干跑 全过

$ python3 -m pytest Plugins/ops/tests -q        # 全量
1685 passed, 10 skipped, 2 warnings in 401.36s
```

用法：**先**在重构前用 `OPS_PROMPT_SNAPSHOT=regen` 生成 14 条快照并 commit，
**再**改代码，快照必须 100% 相同（`difflib` 会打印第一处不同的行）。

覆盖的输入组合（每一条都对应真实分支）：`toolbox.detail` 全量（28×9 个字段）、
`toolbox.render` × 3 个 stage、`format_evidence` 空/单条/混合/长文本截断/总长截断、
`_body` 4 个 kind + implement 的 means 兜底。归一化只把仓库根和 `$TMPDIR` 换成 `<REPO>`/`<TMP>`。

---

## 5. 冻结文件的改造方案（给后续排期）

> 共同前置：**先建快照，再改代码**（照抄 `tests/test_prompt_templates.py` 的做法）。
> 这四个文件的输出被 ~20 个测试断言（`test_plan_cmd_contract` / `test_nextstep` /
> `test_workflow_chain` / `test_loop` / `test_broken_chains`），没有快照就是盲改。

### 5.1 `engine/loop.py`（最大，优先级 P1，建议拆 3 个 commit）

| 函数:行 | 现状 | 建议模板 | 难度 | 风险 |
|---|---|---|---|---|
| `cmd_status:2898`（span 328） | 首屏状态块，多段拼装 + 条件段 | `status/head.txt` + `status/knowledge.txt` + 复用 `toolbox/list` | 中 | **高**：被 15+ 个测试按行断言；且它已在调 `nextstep.plan_next`，改文案会连带 next 的断言 |
| `write_report:4538`（span 152） | 已走 `instrument/prompts/report.md`，只是 `_report_fill` 里还有条件段 | 把条件段搬进 `report.md`（`{{if:}}`） | 易 | 低（已有模板，增量迁移） |
| `next_step_hint:2405`（2 处 / 211 汉字） | 「没有可跑候选时」的兜底三步 | `status/next_hint.txt` | 易 | 中 |
| `_verify_impl_contract:3914`（387 汉字） | 交付物校验失败文案（多条 if） | E1，**不改** | — | — |
| `bottleneck_problems:454`（9 处） | 机检问题清单 | E1，**不改** | — | — |
| `cmd_resume:2192` / `cmd_enumerate:2082` | 一句话回答/清单 | `resume.txt` / `enumerate.txt` | 中 | 中 |

顺序建议：`write_report`（最低风险）→ `next_step_hint` → `cmd_status`。
`cmd_status` 之前的快照至少要覆盖 3 个 stage × 有无冠军 × 无卡 6–8 组。

### 5.2 `engine/nextstep.py`（P1，建议先做 2 个「重复形状」的小函数）

| 函数:行 | 现状 | 建议 | 难度 | 备注 |
|---|---|---|---|---|
| `_fix_steps:874`（8 处 / 206 汉字） | 预检问题 → 「要你动手」步骤，**每个问题一行，形状重复** | `next/fix_steps.txt`（loop） | 易 | 与 `preflight` 的问题码表同源，先抽问题码再上模板 |
| `_perf_steps:2186`（4 处） | 「继续压」的动作清单（重复形状） | `next/perf_steps.txt`（loop） | 易 | |
| `smoke_adapter:463`（5 处） | 冒烟检查逐条结论 | `next/smoke.txt` | 易 | |
| `plan_next:2384`（span 1640 / 3053 汉字） | 12 类 task_type 的 plan 文案。**注意：它内部已经有模板渲染自检**（`_empty_critical` / `_orphan_placeholders` / `_tell`），说明文案层已在迁 | 先读清它的渲染链路，再决定「谁该拥有一段文案」 | 难 | 不要单独动它：它和 `loop.py` 是同一套契约，**必须和 5.1 一起排期** |
| `_skip_level_note:775` / `explore_cannot_propose:1509` | 散文式解释 | E1/E 类，倾向不改 | — | |

### 5.3 `engine/escalation.py`（P2，最容易的一批）

`escalation_reasons:615`(4)、`sass_reasons:540`、`sass_unverified_reasons:589`、
`attribution_reasons:548` 是**同一形状**：`[{code, text}] → 逐条一行`。
一个 `escalation/reasons.txt`（loop）能覆盖四个，**收益最高、风险最低**（它们的输出只进
`next` 的 `why` 段落，不被逐行断言）。`gate_problems:959`、`pool_reasons:307` 是散文，不改。

### 5.4 `engine/opt_matrix.py`（P2）

只有 `recommend_stage:404`（4 处 / 99 汉字，动作清单）值得：`opt/recommend.txt`（loop）。
`utilizations:343` 是数值行（E4），`at_physical_ceiling:377` 是散文（E1），均不改。

---

## 6. 为什么大部分 append 不该模板化（三个对比例子）

```python
# 反例 1（E1）：selfdev.cost_account_problems —— 每个分支一句不同判据
if not isinstance(ca, dict):
    problems.append("候选 %s 缺 `cost_account`（纪律 1：先算成本账再试；"
                    "verdict=neutral/net_negative 的候选不消耗实验轮次）" % tag)
    continue
if miss:
    problems.append("候选 %s 的 cost_account 缺字段 %s（必须有 %s）" % (...))
# 模板化结果：一个只有一个 {{if:}} 的模板文件 × 6 个 = 把 if 搬进文件，正文反而更难改

# 反例 2（E2）：persist.verify_readback —— append 的是「缺什么」的数据，不是文本
missing.append("账本记录数 %d < 期望 %d" % (records, int(need)))

# 正例（本轮已做）：toolbox.detail —— 固定 9 行骨架 × 3 个可选行 × 循环
for t in TOOLS:
    lines.append(""); lines.append("%s  %s" % (t["id"], t["what"]))   # ← 骨架
    ...
    if t.get("tool"): lines.append("  底层工具  ：%s" % t["tool"])     # ← 可选行
```

判据就是 §1 的 A1–A4：**骨架固定 + 重复形状 + 可选段 + 对外可见**，四条全中才动。

---

## 7. 不在本轮范围

| 位置 | `lines.append` | 说明 |
|---|---|---|
| `Plugins/dcu-*`（6 个域） | 405 | 另外 4 个插件域（部署/vllm/容量规划/trace 分析），不属「算子优化」这条线；建议各域负责人按 §1 判据各自排期 |
| `scripts/` | 29 | 人读 CLI 输出为主（E3/E4） |
| `Plugins/ops/hooks/` | 4（本轮不动） | 2.2 列为 P2 |

---

## 8. 复现

```bash
cd /workspace/tookit-skills
python3 -I Plugins/ops/instrument/render.py --check        # 模板体检（7 个）
python3 -I Plugins/ops/instrument/render.py --list         # 模板 ↔ 调用方
python3 -m pytest Plugins/ops/tests/test_prompt_templates.py -q
python3 -m pytest Plugins/ops/tests -q                     # 全量 1685 passed
grep -rn 'lines\.append(' --include=*.py Plugins/ops | wc -l   # 40（HEAD 52）
```