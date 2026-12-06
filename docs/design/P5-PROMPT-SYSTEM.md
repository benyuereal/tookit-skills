# P5 Prompt 体系（global + 5 状态模板 + 自动任务卡）

> 实现：`Plugins/ops/pipeline/render.py`、`Plugins/ops/prompts/global.md`、
> `Plugins/ops/prompts/states/{no_candidate,has_candidate,has_champion,blocked,stop}.md`
> 依赖：P5-A `pipeline/task_registry.py`（TaskSpec/Instrument loader）+ `prompts/tasks/<task>.md`
> 设计真源：`docs/design/2026-12-06-pipeline-blackboard-design.md` §5.1、
> `docs/design/P5-TASK-PROMPTS.md` §0/§4；分支：`wip/p5-prompts`（P5-C）

## 0. 一句话

每轮 prompt = **全局硬规则（≤20 行）** + **5 份状态模板之一（≤40 行）** +
**当前 task 的 instrument（loader 注入）** + **自动任务卡（≤40 行）**，总长 **≤100 行**。
12 个 task 只写 instrument，不再出现 `12 task × 5 状态 = 60` 份手抄模板。

## 1. 目录布局

```
Plugins/ops/prompts/
├── global.md                       # 全局硬规则（≤20 行；跨轮次不变）
├── states/                         # 生命周期模板 = prompt_key（5 份，各 ≤40 行）
│   ├── no_candidate.md             # 没有候选：先 profile→route 再登记
│   ├── has_candidate.md            # 有 pending 候选：一次一个 change_scope 做证据链
│   ├── has_champion.md             # 已有冠军：走 claim→promote→deliver→sediment，目标是超越
│   ├── blocked.md                  # 被门挡：只解 rule_id，不换方向
│   └── stop.md                     # 判停：交付最好 + 写明未达标原因
└── tasks/<task>.md                 # P5-A 拥有：front-matter = Instrument，正文 = 动作指南
                                    # 本轨只读：loader 解析，render 不重复解析
```

`pipeline/render.py` 只读上述 md；不写文件、不 print、不 import engine。

> `prompts/stages/*.md` 是 v1 遗留模板（P5-A 的 `test_task_registry.py` 仍读它做
> key 对齐），本轨**不删不动**；P5 收尾时统一归档，`states/` 与它互不影响。

## 2. 组装顺序与行数预算

| 段 | 内容 | 来源 | 行数上限 | 生成方式 |
|---|---|---|---|---|
| 0 | 标题（task/phase/prompt_key） | Blackboard + TaskSpec | 1 | `render_prompt` 生成 |
| 1 | 全局硬规则 | `prompts/global.md` | 20 | 读文件（`global_path` 可覆盖） |
| 2 | 状态模板 | `prompts/states/<prompt_key>.md` | 40 | 读文件 |
| 3 | 本步任务 instrument | `TaskSpec.instrument`（P5-A loader 从 `prompts/tasks/<task>.md` 的 front-matter 解析注入） | 12 | 由 instrument 5 字段压成单行项 |
| 4 | 任务卡 | Blackboard × TaskSpec | 40 | `render_task_card(bb, task_spec)` |
| — | **合计** | — | **100** | `render_prompt` 组装 + 预算裁剪 |

预算规则（实现见 `render._assemble`）：

- 各段之间用 1 行空行分隔；超 100 行时**先裁状态模板**（设计 v2 §5.1
  「先删状态模板的重复纪律」），再裁 instrument 尾部；裁过就留
  `…（按 ≤100 行预算截断）` 标记，不静默。
- 全局硬规则与任务卡**永不裁**（前者是纪律，后者是本轮唯一必读信息）。
- 文件本身超上限（global >20 / state >40）由 `_load_prompt_file` 截断并留标记；
  单段超限本身是写作债，测试会盯文件行数。

实测（mock Blackboard、12 task 全量）：整轮 prompt **54–58 行**，任务卡 **9–11 行**，
状态模板 18–19 行，global 10 行 —— 全部在预算内，且离上限有 ~40 行余量，
P5-B 后续补 instrument 文本不会顶爆。

## 3. prompt_key 派生（不建 CardState）

`render.prompt_key(bb)` = `task_registry.prompt_key(bb)`（**单一真源**；render 只做
`Mapping → 对象` 归一后委托，不复制优先级表）。优先级（高 → 低，业主 2026-12-06 裁决）：

```
stop > blocked > has_champion > has_candidate > no_candidate
```

| key | 事实来源（Blackboard 现有字段，不新增状态） |
|---|---|
| `stop` | `bb.stop.should_stop`，或 `stop.action == "finish"` |
| `blocked` | `bb.next_action.blocked` 非空 / `stop.action|reason == "blocked"` / `next_action.kind == ActionKind.BLOCKED` |
| `has_champion` | `bb.best is not None` |
| `has_candidate` | 存在 `status ∈ {todo, doing}` 的候选 |
| `no_candidate` | 其余 |

`prompt_key` 只是「选哪份模板」的 key；**没有** CardState 枚举，也不参与任何门禁。

## 4. 自动任务卡：字段 × 变量来源

`render_task_card(bb, task_spec)` 固定 8 个字段（设计 v2 §5.1），≤40 行：

| 任务卡行 | 来源 | 缺省行为 |
|---|---|---|
| `### 本步任务：<task>（phase=<phase>）` | `TaskSpec.task_type` / `phase` | 必渲染 |
| `目标：` | `TaskSpec.purpose` | 空则整行省略 |
| `上游：` + `上游缺口：…` | `TaskSpec.upstream` × `Blackboard.evidence` | 缺口逐条给 `rule_id=upstream.<kind>.missing` + `how_to_satisfy`（用 `TaskSpec.tools` 里 `collects` 对齐的工具） |
| `下游（完成判据）：` | `TaskSpec.downstream` | 空则整行省略 |
| `工具（required/optional）：` | `TaskSpec.tools[*].tool` + `required` | required 全渲染，optional 追加 |
| `gate：` | `TaskSpec.gate` + `hook_gates` | gate 缺失写「（未声明）」 |
| `gate 阈值：` | 有 `Decision.blocked` 时逐条 `rule_id / threshold / current / how_to_satisfy`；否则指向 `loop.py next --json` | 只展示前 3 条，其余折叠成指针；**不发明阈值** |
| `命令：` | `TaskSpec.command`（唯一真源） | 空则提示用 `next --json` 取命令 |
| `重试：` | `Decision.retry_hint` 优先；否则 `TaskSpec.retryable` + `fallback.retry_max/mark_refuted/stop` | 空则只保留「可重试/不可重试 + 被拒先解 rule_id」 |

附加约束：任务卡超过 40 行时截断并留标记；`Decision.blocked` 是本轮唯一的
`rule_id` 权威来源（P4-C 接线后由 `next --json` 提供），render 不读门实现。

## 5. 命令与占位符

- 命令**只来自** `TaskSpec.command`；render 不拼命令、不补默认参数。
- 模板变量：`{card}`/`{shape}`/`{tag}`/`{task}`/`{phase}` 从 Blackboard 已知字段填；
  `TaskSpec.command` 里已知的 `<card>`/`<shape>`/`<tag>` 也替换（如 `-C <card>` →
  `-C op-moe-layer-l1`）。**未知变量原样保留**（不猜、不删），由 agent 按
  `next --json` 补齐。
- 命令规范（global.md 第 5 条）：`python3 -I ... -C <card>`；逐字抄 `next` 给的；
  禁止丢弃 stderr、禁止拼接未授权路径。

## 6. 禁止词（教 agent 绕门 / 造假）

`render.FORBIDDEN_TOKENS` 与测试双向锁定，出现在 **global/states 文件**或**渲染结果**
即失败：

```
2>/dev/null        # 把 stderr 丢掉 = 隐藏失败
OPS_GATE_PERF_EVIDENCE=off   # 关证据门的环境变量
绕门 / 绕过门 / 绕过 gate / 跳过 gate / 忽略门禁
```

写作替代：用「门禁不可规避」「报告 rule_id / how_to_satisfy」「不得跳过 gate 判据」
等正向措辞；`prohibited` 段自然覆盖绕门语义（P5-A 的 prompt 已锁同一条）。

## 7. 与 TaskSpec 字段的映射（P5-A ↔ P5-C）

| TaskSpec 字段 | 渲染位置 | 备注 |
|---|---|---|
| `task_type` / `phase` | 标题 + 任务卡首行 | phase 仅展示，不参与路由 |
| `purpose` | 任务卡 `目标：` | 一句话可判定 |
| `upstream` | 任务卡 `上游：` + 缺口 rule_id | 与 `Blackboard.evidence` 对账 |
| `downstream` | 任务卡 `下游（完成判据）：` | = gate 的通过条件 |
| `tools`（`tool` / `collects` / `required`） | 任务卡 `工具（required/optional）：`；缺口 `how_to_satisfy` 的产出工具 | `collects` 用于把缺失 artifact 映射到工具 |
| `gate` / `hook_gates` | 任务卡 `gate：` | gate 阈值不在此硬编码 |
| `command` | 任务卡 `命令：` | 唯一命令真源 |
| `fallback` / `retryable` | 任务卡 `重试：` | 优先 `Decision.retry_hint` |
| `instrument`（objective/steps/acceptance/prohibited/output_contract） | 第 3 段（≤12 行） | loader 从 `prompts/tasks/<task>.md` front-matter 解析注入 |
| `prompt_addendum` | 不重复读取；instrument 缺失时作为 fallback 提示 | 文件正文是给 agent 的动作指南，不塞进 ≤100 行预算 |

## 8. 测试（`Plugins/ops/tests/test_render_task_card.py`，73 条）

| 锁什么 | 用例 |
|---|---|
| 文件齐全 + 行数预算 + 模板结构 | `test_global_and_state_files_cover_five_keys`、`test_prompt_file_line_budgets` |
| prompt_key 5 状态 / 优先级 / mapping / 与注册表同源 | `test_prompt_key_*` |
| 5 状态 × 12 task 全量渲染（段序、≤100 行、字段、幂等） | `test_five_states_x_twelve_tasks`（60 参数化） |
| 任务卡字段 + upstream 缺口 rule_id + blocked 透传 + 命令变量 | `test_task_card_*` |
| 禁止词（文件 + 渲染结果双查） | `test_forbidden_tokens_absent_from_files_and_renders` |
| 渲染结构快照（5 状态 × 3 抽样 task） | `test_render_snapshot_sampled` |
| 超预算裁状态模板 | `test_assemble_trims_state_template_to_budget` |
| 只读 / 无 engine / 无 print / `global_path` 覆盖 / instrument 开关 | `test_render_module_is_pure_and_engine_free`、`test_global_path_override_and_instrument_toggle` |

容器内运行：`python3 -m pytest Plugins/ops/tests/test_render_task_card.py -q`
（实测 73 passed / 0.3s）。

## 9. 集成与合并顺序（重要）

1. **基线**：本分支 `wip/p5-prompts` 基于 P5-A head `80321b4`（= main `41ca65b` +
   P5-A）。原因：第 3 层 instrument 由 P5-A loader 注入，P5-A 未合入 main 前
   `prompts/tasks/` 不存在，端到端渲染不可验证。
2. **合并顺序**：先合 `wip/p5-task-model`（P5-A），再合 `wip/p5-prompts`（本轨）。
   P5-A 的所有文件在两条分支上**逐字节相同**（本轨零改动），不会冲突。
3. **运行时接线（不在本轨）**：P5-B `decision.py::next_task` 产出 `Decision` 后，
   executor 调 `render_prompt(bb, spec)` 拿 prompt；`next --json` 提供
   `blocked[].rule_id/threshold/current/how_to_satisfy` 供任务卡透出。
4. **单一真源收口**：`prompt_key` 判定只在 `task_registry`；若合并后发现重复，
   **删 render 侧委托逻辑以外的东西**，保持 `task_registry.prompt_key` 唯一。
5. **不接运行时**：本轨不改 loop/nextstep/persist/hooks/stage_registry/scheduler，
   不注册到 CLI；任何 runner 均可 `from pipeline.render import render_prompt` 复用。

## 10. 边界 / 不做

- 不读卡面/账本/证据文件：渲染只吃 `Blackboard` 与 `TaskSpec` 两个入参（纯函数）。
- 不解析 `prompts/tasks/*.md`（P5-A loader 的职责），也不修改该目录任何文件。
- 不发明阈值、命令、rule_id：拿不到就留指针（`next --json`）或省略该行。
- 不 print、不写文件、不 import engine（测试用 AST 锁死）。
