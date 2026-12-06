# CODE-GOVERNANCE：if/else 与硬编码渲染治理

> 业主原话：「ops 下的代码还是很多，很多 if/else 的、用硬编码渲染的（我觉得用
> prompt 或者 playbook 渲染会比较好）」；追加：「在保持功能完全不变的前提下，
> 继续精简凝练代码、让设计更优美、目录架构更清晰」。
>
> 分支 `wip/code-gov`（base main `1f45005`）；容器 `qwen38-yuebin-dflash2` 内实测；
> 不跑真臂、不改卡数据、不改 harness。落地报告见 `updates/CODE-GOV-REPORT.md`。

---

## 0. 一句话结论

`Plugins/ops` 共 **213 个 .py / 63,786 行**，其中 **5,428 个 if + 265 个 elif**、
**5,620 个中文字符串字面量（占 5,522 行）**、**82 个 >80 行函数**。但这些数字里
**只有一小部分是「坏味道」**：真正该治理的是**同一个渲染产物被代码硬编码在 2 个
以上地方**（文案表、修法链、命令拼装）。本次按「表驱动 + 模板 + 渲染器」把其中
最集中的三块搬走（**-223 行代码，+2 个目录、3 张表、2 个模板**），并用
**23 条 char 快照 + 15 条真卡 CLI + 函数级对账**证明输出逐字节不变。

剩下的 if/else 大多是**门禁判定（A 类）**与**状态机分派**，属于「必须有分支」的
代码 —— 不是治理对象，只做「合并同类项」（见 §5 架构建议）。

---

## 1. 量化现状（容器内 AST 实测，不是估）

### 1.1 总量

| 指标 | 数值 | 口径 |
|---|---|---|
| `.py` 文件 | **213** | 排除 `__pycache__` / `.git` / `runs` |
| 代码行 | **63,786** | 物理行 |
| `if` 语句 | **5,428** | `ast.If`，扣除 elif 链的支链 |
| `elif` | **265** | 作为上级 `orelse[0]` 的 `If` |
| 三元/条件表达式 | **1,219** | `ast.IfExp` |
| 字符串字面量 | **33,641** | 全部 str 常量（含路径/key） |
| **中文字符串字面量** | **5,620**（5,522 行） | 渲染文案的主成分（B 类候选） |
| **命令样式字面量** | **456** | 含 `python3 ` / `loop.py ` / ` --` 的 ≥8 字符字面量（C 类候选） |
| **>80 行函数** | **82** | 含 `end_lineno` 计算 |
| **≥3 分支同构 if 链** | **18** | 连续 ≥3 个「同变量、同算子族」的比较分支 |
| **同 test 表达式出现 ≥3 次** | **251** 种 | 归一化 `ast.unparse(test)` 后计数 |
| **重复函数体（≥6 行、≥2 次）** | **17** 组 | 去缩进后逐字比较 |

### 1.2 热点文件（Top 12，按 if 数）

| 文件 | 行 | if | elif | ifexp | 中文字面量 | 命令字面量 |
|---|---:|---:|---:|---:|---:|---:|
| `engine/loop.py` | 7,449 | 828 | 25 | 148 | 676 | 68 |
| `op-atlas/validate.py` | 1,988 | 298 | 20 | 18 | 260 | 1 |
| `hooks/ops_gate.py` | 1,618 | 244 | 7 | 23 | 61 | 12 |
| `pipeline/blackboard.py` | 1,660 | 201 | 29 | 48 | 228 | 0 |
| `engine/escalation.py` | 1,918 | 196 | 13 | 50 | 127 | 1 |
| `engine/plan/plans.py` | 1,744 | 192 | 4 | 26 | 160 | 22 |
| `pipeline/blackboard_build.py` | 1,415 | 172 | 7 | 47 | 104 | 4 |
| `engine/perf_targets.py` | 1,439 | 154 | 16 | 64 | 119 | 1 |
| `engine/plan/blocked.py` | 745 | 31 | 0 | 0 | **258** | **62** |
| `pipeline/contracts.py` | 1,038 | 99 | 17 | 11 | 86 | 0 |
| `tools/registry.py` | 677 | 16 | 0 | 0 | 131 | 30 |
| `skills/op-roofline/models/grouped_gemm.py` | 827 | 67 | 6 | 47 | 110 | 0 |

> `engine/plan/blocked.py` 是本轮第一热点：**if 很少（31）但中文字面量 258、
> 命令字面量 62** —— 它是「纯渲染文件」，正是业主说的「硬编码渲染」的典型。

### 1.3 目录分布

| 目录 | .py | 行 | if | 说明 |
|---|---:|---:|---:|---|
| `engine/` | 61 | 30,980 | 2,954 | 引擎（CLI/账本/门/判定/持久化） |
| `pipeline/` | 16 | 8,693 | 927 | v2 组合层（契约/决策/执行/影子） |
| `skills/` | — | 8,040 | 672 | 17 张算子卡 + 9 个支撑 skill |
| `tests/` | 36 | 9,377 | 177 | 单元/契约/夹具 |
| `hooks/` | 6 | 2,397 | 303 | Claude Code hook（门禁侧） |
| `op-atlas/` | 2 | 2,111 | 306 | 算子图谱（validate 占 1,988 行） |
| `instrument/` | 3 | 776 | 61 | **已有**的 prompt 渲染层 |
| `tasks/` | 12 | 647 | 12 | 12 类 task 的机器契约 |
| `tools/` | 2 | 678 | 16 | 工具注册表 |
| `playbooks/` | 1 | 205 | 12 | **本轮新增**：渲染表读取器 |
| `prompts/` | 0 | 0 | — | 27 个 .md 模板（新增 `renders/`） |

### 1.4 重复结构（真正该治理的部分）

「251 种同 test 表达式出现 ≥3 次」听起来吓人，但按**性质**拆开后只有三类：

| 类别 | 例 | 判定 |
|---|---|---|
| **防御性检查**（该重复） | `not p.is_file()` ×52、`key in sys.modules` ×17、`not d.is_dir()` ×13 | **不是坏味道**。每个调用点独立判空/判存在，合并会引入跨模块耦合。 |
| **模块加载样板**（可合） | `_loader.load_module` 已有唯一实现，但仍有 17 处手写 `spec_from_file_location` | 可合，但**跨 5 个目录**，风险 > 收益（见 §5 建议，不在本轮做）。 |
| **同构渲染/拼装**（本轮对象） | 69 条阻塞五字段文案、11 分支修法 if/elif、distill 命令抄 4 遍 | **必须治理**：改一处忘另一处 = 真臂里文案分叉。 |

**结论**：if/else 数量本身不是指标；**「同一句话/同一条命令出现在 N 处，且没有
单一真源」**才是。本轮就按这个判据挑目标。

---

## 2. 四分类与处置

把「if/else + 硬编码」按**语义**分四类，各自处置不同：

### A 类：门禁判定逻辑 —— **留代码，可表驱动**

**是什么**：决定「过不过 / 走哪条路」的分支。例：`ops_gate.py` 的 251 个 if
（身份门、写边界门、证据门）、`pipeline/gates.py`、`engine/perf_targets.evaluate`、
`hooks/ops_stop.py`。

**为什么留**：这类分支是**业务规则**。表驱动能表达「规则清单」，但表达不了
「规则之间的顺序依赖 + 早停 + fail-closed 语义」；硬塞进表会得到一张带 `order`
字段、`breaks` 字段、`raise` 字段的伪表 —— 比 if 更难读。

**处置**：
- 已经表驱动的**保持**（`engine/plan/blocked.py::RULES` 的 rule_id 目录、
  `pipeline/rules.py::RULES`、`tools/registry.py`）。
- **只做「文案搬走」**：判据留代码，`threshold/how_to_satisfy/retry_hint`
  搬 `playbooks/*.yaml`（这就是本轮的 B①，见 §3）。
- 下一步候选：`hooks/ops_gate.py` 的 251 个 if 可抽成
  `GATES = [(id, predicate, reason_template)]` 列表 —— **本轮不做**（改门风险高，
  且必须先有 hook 级 golden 快照）。

### B 类：渲染文案 —— **迁 prompt / 模板**（本轮重点）

**是什么**：给 agent 看的**自然语言**：阻塞五字段、修复指引、`next`/`status`
的段、错误提示、`role/rules/context/next` 块。

**判别启发式**（可脚本化）：中文字符串字面量 + 被 `print` / `%` / f-string 消费
+ 不含判据逻辑。全仓 **5,620** 个，但集中在少数文件（§1.2）。

**处置**：
- **短表**（键→短文案，需机器校验键集合）→ `playbooks/<name>.yaml`
- **长文案/多行/可选行** → `prompts/renders/<name>.md`
- 已有的 `prompts/{states,stages,tasks}/*.md` 与 `instrument/prompts/*.md` 保持不动
  （它们已经是模板，属于「做对了的部分」）。

### C 类：命令模板拼装 —— **迁 playbook / YAML**（本轮重点）

**是什么**：拼「可复制粘贴执行」的命令字符串。全仓 **456** 个命令样式字面量，
`engine/loop.py` 68、`engine/plan/blocked.py` 62、`tools/registry.py` 30、
`engine/plan/plans.py` 22。

**为什么危险**：命令里**路径必须绝对**（调用者 cwd 不一定是仓库根）、**参数必须
shlex 转义**（卡名带空格/引号）。手拼 4 遍就是 4 个 bug 面。

**处置**：
- 已有 `instrument/prompts/commands.yaml` + `instrument.command()` 是**正确先例**
  （`{{k}}` 自动 shlex）。本轮把 `playbooks/commands.yaml` 做成它的**结构化后继**，
  继续用 `{{k}}`/`{{k:raw}}` 语义。
- 本轮落地：`plans.py` 里抄了 4 遍的 distill 命令 → 一张模板。

### D 类：一次性特判 —— **删或归并**

**是什么**：带 `# ★ 2026-12-03 实测` / `FIX16` / `attempt-69` 的历史补丁注释，
或只服务单一 attempt 的分支。实测：**408 处注释补丁标记 + 222 处行内标记**。

**处置**：**本轮只列清单，不删**。理由：
1. 每条都对应一次真臂实测的坑，删之前必须确认「新机制已覆盖」；
2. 有些「特判」其实是**当前唯一正确的行为**（例：`gate.perf_evidence.pmc.unavailable`
   三态拆分，来自 attempt-69 的无限重试）；
3. 没有 golden 快照就无法验证删除后行为不变 —— 而 char 快照只覆盖 3 张卡。

**清单（候选删除，按风险排序）**：见 `updates/CODE-GOV-REPORT.md` §5。

---

## 3. 方案：B/C 类统一机制

### 3.1 机制设计

三个原则：**判据与文案分离**、**短表用 YAML 长文案用 md**、**渲染器只做替换**。

```
Plugins/ops/
├── playbooks/                  # 结构化渲染表（新增）
│   ├── __init__.py             # 唯一读取器：table()/command()/text()/block()
│   ├── blocked_rules.yaml      # B①：69 条阻塞五字段文案
│   ├── fix_steps.yaml          # B②：11 条 problems→修法（原 if/elif 链）
│   └── commands.yaml           # C ：命令模板（{{k}} 自动 shlex）
└── prompts/renders/            # 长文案模板（新增）
    ├── blocked_item.md         # 一条阻塞 3–4 行的排版（{{?key}} 行级开关）
    └── blocked_more.md         # 「另有 N 条」尾行
```

**渲染器只有 4 条语法**（够用就不发明更多）：

| 语法 | 语义 | 用在哪 |
|---|---|---|
| `{{key}}` | 变量；`command()` 里 shlex 转义，`text()` 里原样 | 全部 |
| `{{key:raw}}` | 原样插入 | 命令里嵌 `&&` / `\|` |
| `{{?key}}` | **行级开关**：key 假值 → 整行（含换行）消失 | 可选行（阈值/当前/重试） |
| （无循环、无 else） | 循环留代码 | — |

`{{?key}}` 是唯一「聪明」的地方，值得解释：没有它，可选行要么写死（空字段会渲染
成「阈值：」这种残句，改字节），要么在代码里 `if x: lines.append(...)` —— 又回到
硬编码渲染。加了行级开关后，**可选行的存在性也由模板决定**，代码只提供值。

**两条纪律**：
1. **缺表/缺键 → 抛 `PlaybookError`**，绝不静默变空串。静默空串会让「模板与
   代码漂移」在真臂里表现为「agent 少看到一行提示」，成本极高且无人察觉。
2. `OPS_PLAYBOOKS_ROOT` 可重定位 —— 测试靠它做**变异验证**（改表→输出必变、
   删表→必炸）。

### 3.2 与既有渲染层的关系（不重复发明）

仓库里已有 4 套渲染设施，本轮**不推翻**、只补缺口：

| 已有 | 职责 | 本轮处置 |
|---|---|---|
| `instrument/render.py` | 严格渲染 `instrument/prompts/*.txt`（带 CONTRIBUTING 契约检查） | **不动**。它是「生成物源码」模板，语法更重（scope/循环）。 |
| `instrument/__init__.py::render` | 宽松渲染 `instrument/prompts/*.md` | **不动**（`prompt.py`/`propose.py` 在用）。 |
| `engine/nextstep.py` 的 `_fragments/_fill` | 渲染 `instrument/prompts/next_step.md` 的分片 | **不动**（片段机制比行级开关更强）。 |
| `pipeline/render.py` | v2 组合层的 prompt 渲染（`render_prompt`/`render_task_card`） | **不动**（P5 影子链路）。 |
| **`playbooks/`（本轮）** | **YAML 表 + 行级开关 + 命令转义**，补「结构化小表」这个缺口 | 新增 |

**为什么不合并成一个渲染器**：四者的**失败模式**不同 —— `instrument/render.py`
要求模板与 CONTRIBUTING 一一对应（生成物契约），`pipeline/render.py` 有 60/100 行
预算裁剪，而 `playbooks` 要求「缺键必炸」。合并后要么丢失契约检查，要么让
「渲染一条阻塞」也背上预算裁剪逻辑。**共用同一个渲染器不是美德，共享同一套
模板目录才是**（见 §5.2 建议：`prompts/` 统一收拢）。

### 3.3 迁移顺序（按「风险 × 收益」排，不做大爆炸）

| 批 | 目标 | 风险 | 收益 | 状态 |
|---|---|---|---|---|
| **P1** | `blocked.py` 的 69 条五字段文案 → YAML | 极低（纯数据搬迁，无控制流变化） | 258 中文字面量 + 62 命令字面量离开 .py；改文案不用改代码 | ✅ 本轮 |
| **P2** | `common._fix_steps` 的 11 分支 if/elif → 表 | 低（语义=首个命中即停+去重保序，可逐字节对账） | 删 52 行控制流；加修法=加一行 YAML | ✅ 本轮 |
| **P3** | `plans.py` 4 处 distill 命令 → commands.yaml | 极低（同一模板串，参数已 shlex） | 消除「改一处忘三处」分叉面 | ✅ 本轮 |
| **P4** | `blocked.render_lines` 排版 → md 模板 | 低（有 32 组字段组合的 golden） | 可选行的存在性从代码移到模板 | ✅ 本轮 |
| P5 | `engine/plan/roofline.py` 的 6 条命令拼装 → commands.yaml | 中（每条命令有分支前缀） | ~60 行 | 下一批 |
| P6 | `tools/registry.py` 的 30 条 `cmd` → 全部走 template | 中（MCP 工具契约） | 单一真源 | 下一批 |
| P7 | `hooks/ops_gate.py` 251 个 if → 规则表 | **高**（改门行为会直接改真臂） | 结构性 | **需先有 hook golden 快照** |
| P8 | `loop.py` 676 中文字面量 → 分主题搬 prompts | **高**（loop 是 7,449 行核心） | 最大 | **需先拆 loop（P3 轨道）** |

**纪律**：每批必须满足「**char 23 逐字节 + 真卡 CLI 逐字节 + 函数级对账**」才算完；
不满足就回滚该批，不做「顺手改」。

### 3.4 风险清单

| 风险 | 表现 | 缓解 |
|---|---|---|
| **文案分叉**（最危险） | YAML 与旧字面量不同 → char 快照红 | 生成 side 用**旧代码 dump**（不是手抄），并用 sha256 头部注释双向锁 |
| **渲染差异**（空白/None/换行） | `None` 渲染成 "" vs "None"；行级开关吃掉末行换行 | 对账用 **32 组字段组合**（含全空/部分空/超上限/空 indent）；渲染器对 None 显式 `str()` |
| **部署裁剪** | 生产副本没有 `playbooks/` → 崩 | `blocked._playbooks()` 按路径加载 + 明确抛错；`OPS_PLAYBOOKS_ROOT` 可重定位（也用于测试变异） |
| **性能** | 每进程多读 3 个 YAML | `lru_cache` 进程内缓存；实测 import 开销 < 2ms（真臂一轮一进程，可忽略） |
| **测试脱离真源** | 测试只比输出，模板可变成死数据 | `test_render_templates.py` 的**变异验证**：改表→输出必变、删表→必炸、源码里不许再有旧文案 |

---

## 4. 设计优美度评估（治理前 / 后）

### 4.1 可读性指标（同口径实测）

| 指标 | 治理前 | 治理后 | 变化 | 解读 |
|---|---:|---:|---|---|
| 总行数（同口径 213 文件） | 63,786 | **63,433** | **-353**（-0.55%） | 新增的读取器/测试不计入 |
| if/elif（含 elif） | 5,693 | 5,682 | -11 | 表驱动只吃掉一条 11 分支链的**分支数**，行数才是主收益 |
| 中文字面量 | 5,620 | **5,396** | **-224**（-4.0%） | B 类搬走的文案 |
| 命令样式字面量 | 456 | **393** | **-63**（-13.8%） | C 类搬走的命令 |
| >80 行函数 | 82 | 82 | 0 | **本轮不为拆而拆**（见 §4.3） |
| ≥3 分支同构 if 链 | 18 | **17** | -1 | `_fix_steps` 的 11 分支链消失 |
| 涉及文件 | 213 | 213 | 0 | 新增 3 文件（读取器 + 2 测试）不计入本表 |
| `blocked.py` 行数 | 745 | **384** | **-361（-48%）** | 纯渲染文件里文案搬走后剩判据+契约 |
| `common.py::_fix_steps` | 52 行 / 11 分支 | **23 行 / 0 分支** | **-56%** | 表驱动 |
| `plans.py` distill 拼装 | 4 处重复 | **1 处**（模板 + 帮助函数） | -3 重复点 | 单一真源 |
| `loop.py` action→stage 映射 | 3 份 | **1 份**（`_stage_of_action`） | -2 重复点 | 单一真源 |

### 4.2 架构指标

| 指标 | 前 | 后 | 说明 |
|---|---:|---:|---|
| `Plugins/ops` 顶层目录 | 11 | **12** | +`playbooks/`（渲染表的家） |
| 目录最大深度 | 3（`engine/plan/*`、`skills/*/*`） | 3 | 未加深 |
| 平均文件行数 | 299 | 297 | — |
| 最大文件 | `engine/loop.py` 7,449 | 同 | **未动**（P3 拆 loop 轨道负责） |
| 「文案与代码分离」覆盖率 | 4 处模板目录 / 5,620 文案 | **+3 张表 / +2 模板** | 见 §3.2 |

### 4.3 为什么**没有**拆 82 个长函数

业主追加要求里有「>80 行函数 → 拆成有名字的小步」。本轮**刻意不做**，理由：

1. **拆函数是重构，不是治理** —— 它不改任何一行输出，却会改栈帧/日志/异常
   上下文。在没有 char 快照覆盖的地方（如 `op-atlas/validate.py`）拆完无法验证。
2. **长函数里有一半是「数据」不是「逻辑」**：`plan_implement`（450 行）主要在
   拼 5 条分支的 plan dict；拆成 5 个 `_plan_implement_<phase>` 只是把 450 行切成
   5 个 90 行 —— 分支数不变、可读性提升有限、diff 风险高。
3. **正确的拆法要先有测试网**：仓库正在做 P3 拆分（`docs/design/P3-SPLIT-PLAN.md`），
   char 快照就是那个测试网。本轮先把「渲染」这条**可逐字节验证**的线做干净，
   给后续拆函数留下样板 —— 而不是同时动两把刀。

**列清单、不动手**（下一批候选，按「是否有 golden 可验」排）：

| 函数 | 行 | 可验性 | 建议 |
|---|---:|---|---|
| `engine/plan/plans.py::plan_implement` | 450 | char `next_json` 覆盖 | 可按 phase 拆 4 段 |
| `engine/loop.py::_cmd_status_impl` | 342 | char `status_plain/json` 覆盖 | 可按「下一步/阻塞/stage/工具/JSON」拆 |
| `engine/perf_targets.py::evaluate` | 224 | 单测覆盖 | 可按「compute/memory/latency/tail」拆 |
| `op-atlas/validate.py` 全体 | — | **无 golden** | **先建快照再拆** |
| `engine/loop.py::main` | 331 | 无 | 不动（argparse 装配） |

### 4.4 还剩哪些结构性问题（**没解决**的）

1. **`loop.py` 7,449 行是单点**：676 个中文字面量、828 个 if 都在一个文件里。
   它同时是 CLI、编排、门、账本、视图 —— 任何治理都绕不开它，但动它的风险最高。
   **归属**：P3 拆分轨道，不在本轨。
2. **`pipeline/` 与 `engine/plan/` 职责重叠**：两套 12 类 task 定义
   （`pipeline/decision.py::DEFAULT_TASKS` 与 `tasks/*/task.py` +
   `pipeline/task_registry.py`），两套 rule 目录
   （`pipeline/rules.py::RULES` 与 `engine/plan/blocked.py::RULES`）。
   前者是 v2 影子链路、后者是运行时 —— **目前靠「v2 不接管」隔离**，
   但一旦 v2 接管就会分叉。见 §5.1 建议。
3. **四套渲染器并存**（§3.2）：语法/失败模式各不同。短期正确（各自失败模式不同），
   长期应收拢目录（`prompts/` 下按用途分层），渲染器保持独立。
4. **`op-atlas/validate.py` 1,988 行是个孤立热点**：306 个 if、260 个中文字面量，
   没有任何 char 快照。它是「数据校验器」，最该做**表驱动**（每条规则一张表），
   但必须先建 golden。
5. **D 类 408 处补丁标记无清理机制**：注释里写着 attempt 编号，但没有「这个特判
   何时可删」的判据。建议加一条 CI：`attempt-N` 注释超过 3 轮未更新的，
   在报告里列出来（不自动删）。

---

## 5. 目录架构评估与建议

### 5.1 现状评估

**合理的部分**（不建议动）：

| 目录 | 为什么合理 |
|---|---|
| `engine/` + `engine/plan/` + `engine/persist/` | 「引擎核心 / 判定层 / 持久化」三分，`plan/` 是按 task_type 拆的纯函数层 —— 边界清楚 |
| `tasks/` | 12 类 task 的**机器契约**（只有 `task.py`，无 prompt）—— 单职责，且 `test_task_registry.py` 守着「不许写 instrument」 |
| `prompts/{tasks,stages,states}/` | 三类 prompt 按**消费方**分目录，与 `tasks/` 的机器契约一一对应 —— 这是仓库里最健康的设计 |
| `skills/<card>/` | 卡 = 数据 + 实现，17 张卡同构 —— 卡间独立是正确的 |
| `hooks/` | Claude Code hook 是**外部契约**，独立目录正确 |

**有问题的部分**：

| 问题 | 证据 | 建议 | 风险 |
|---|---|---|---|
| **`pipeline/` 与 `engine/` 职责重叠** | 两套 12 类 task（`pipeline/decision.py:40` vs `tasks/*`）、两套 RULES（`pipeline/rules.py` vs `engine/plan/blocked.py`） | **保留双轨**，但在 `pipeline/__init__.py` 顶部写死「v2 是影子，不接管运行时」，并加测试断言 `engine/` 不 import `pipeline/`（除 `stage_prompt` 的显式开关） | 低（只加断言） |
| **`instrument/` 与 `prompts/` 与 `playbooks/` 三个「模板家」** | `instrument/prompts/` 13 个 md、`prompts/` 27 个 md、`playbooks/` 3 个 yaml + `prompts/renders/` 2 个 md | **不合并目录**（三者消费方不同），但在 `docs/` 加一张「模板地图」说明谁读哪个 | 无（纯文档） |
| **`op-atlas/` 2 个 .py 就 2,111 行** | `validate.py` 1,988 行 | 拆 `validate.py` 为 `rules.py`（表）+ `validate.py`（执行器），**先建 golden** | 中 |
| **`engine/` 61 个文件平铺** | `engine/` 下 61 个 .py 无子目录（除 `plan/`、`persist/`） | 按「CLI 入口 / 账本 / 门禁 / 视图 / 分析」分 4 个子包 | **高**（import 路径全变，且 `loop.py` 按路径加载兄弟模块） |
| **命名不一致**：同一概念多个名 | 「卡」= card / skill / card_dir；「门」= gate / hook / check；「账本」= runs / ledger / records；「task」= task_type / action / phase | **本轮只统一新增代码**；存量改名风险高（`rule_id`/`action` 是外部契约），**列清单给下一批** | 中 |

### 5.2 低风险落地（本轮只做这些）

1. **`playbooks/` 独立成目录**（而不是塞 `engine/plan/`）：渲染表是**数据**，
   与代码同目录会让「改文案」看起来像「改代码」。
2. **`prompts/renders/` 与 `prompts/{tasks,stages,states}/` 同级**：都是喂给 agent
   的文本，按消费方分目录，不混在 `instrument/` 里。
3. **`blocked.py` 的 `_playbooks()` 按路径加载**：它会被 hook 与测试
   `spec_from_file_location` 加载，那时 `Plugins/ops` 未必在 `sys.path` 上 ——
   自己补路径 + 缓存，与 `engine/_loader.py` 同一套路（**复用既有约定，不发明**）。
4. **不动任何存量目录名/文件名**：本轮 0 迁移风险来自「只加不改」。

### 5.3 建议但本轮不做的迁移（给下一轨）

按「收益 / 风险」排序，前两条建议单独开轨：

1. **拆 `loop.py`**（7,449 行）→ 按 P3 轨道计划走（已有 char 快照）。
2. **`op-atlas/validate.py` 表驱动** → 先 `OPS_ATLAS_GOLDEN=1` 建快照。
3. **`hooks/ops_gate.py` 251 if → 规则表** → 先建 hook 级 golden（char 不覆盖 hook）。
4. **`engine/` 分子包** → 最后一刀，等前三条把 import 面稳定下来。

---

## 6. 怎么验（claude 真臂 / CI）

本轮的验收分四层，**每层都能独立跑**：

```bash
# ① 默认单测（快，<30s）—— 含新增的「来源是模板」测试
cd <repo> && python3 -m pytest Plugins/ops/tests Plugins/ops/hooks -q

# ② 逐字节对账（char 23 + 真卡 CLI 15 + 函数级 4）—— 见 updates/CODE-GOV-REPORT.md §3
python3 /tmp/codegov/verify2.py <before_tree> <after_tree> <before_dir> <after_dir>

# ③ char 特征快照（GPU 容器内，默认不跑）
python3 -m pytest Plugins/ops/tests/test_characterization.py -q -m char

# ④ 真臂（harness）：起一轮 attempt，看 agent 是否照常拿到
#    next/status 的 blocked 五字段、是否照常走 sediment 的 distill 命令
```

**真臂要验的三件事**（因为本轮改的是喂给 agent 的文本）：
1. `loop.py next` / `status` 输出的 `blocked[]` 五字段**逐字节不变**
   → 已由 char 快照 `*_next_json/*_status_json/*_status_plain` 覆盖；
2. `sediment` 分支给的可复制命令与旧版**逐字节相同**
   → 已由 `fn_distill_cmd` 对账覆盖（含空格/引号/中文卡名）；
3. agent 不会因为模板缺失而**崩**（部署裁剪场景）
   → `blocked._playbooks()` 明确抛错而非静默空文案；`OPS_PLAYBOOKS_ROOT`
   可重定位（测试里用它做变异）。

**没有做的**：本轮不跑真臂（硬约束「不跑真臂」），也不改 harness。
