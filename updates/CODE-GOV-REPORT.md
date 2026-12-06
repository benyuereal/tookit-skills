# CODE-GOV 报告：if/else 与硬编码渲染治理（首批落地）

> 分支 `wip/code-gov`（base main `1f45005`）· 容器 `qwen38-yuebin-dflash2` 内实测
> · 不跑真臂 / 不改卡数据 / 不改 harness。
> 设计与量化全文见 [`docs/design/CODE-GOVERNANCE.md`](../docs/design/CODE-GOVERNANCE.md)。

---

## 1. 做了什么（一句话）

把 `Plugins/ops` 里**三类「同一渲染产物被硬编码在多处」**的东西，搬到
`playbooks/*.yaml` + `prompts/renders/*.md` + 一个**只有 4 条语法**的读取器：

| # | 类 | 改什么 | 从 | 到 |
|---|---|---|---|---|
| B① | 渲染文案 | 69 条阻塞五字段文案（`threshold/how_to_satisfy/retry_hint`） | `engine/plan/blocked.py` 280 行 dict 字面量 | `playbooks/blocked_rules.yaml` |
| B② | 渲染文案 + 表驱动 | `_fix_steps` 的 **11 分支 if/elif 链** | `engine/plan/common.py` 52 行 / 11 分支 | `playbooks/fix_steps.yaml` + 23 行遍历 |
| B③ | 渲染排版 | 阻塞的「一条 3–4 行」排版（可选行存在性） | `render_lines` 里 3 个 `if item.get(k)` | `prompts/renders/blocked_item.md`（`{{?key}}` 行级开关） |
| C | 命令模板 | distill 命令（**同一串抄 4 遍**） | `engine/plan/plans.py` ×4 | `playbooks/commands.yaml::distill_card` + 1 个帮助函数 |
| 精简 | 单一真源 | `action → stage` 映射（**同 3 份三元表达式**） | `engine/loop.py` ×3 | `_stage_of_action()` 1 份 |

新增文件 614 行（含 394 行测试与 205 行读取器），**删除 471 行**已治理代码。

---

## 2. 量化前后（同口径，容器内 AST 实测）

### 2.1 `Plugins/ops`（同口径：**只用治理前就存在的 213 个 .py**，不含本轮新增的读取器与测试）

| 指标 | 前 | 后 | Δ |
|---|---:|---:|---:|
| `.py` 文件 | 213 | 213 | 0（新增的 3 个不参与本表） |
| 代码行 | 63,786 | **63,433** | **−353（−0.55%）** |
| 中文字符串字面量 | 5,620 | **5,396** | **−224（−4.0%）** |
| 命令样式字面量 | 456 | **393** | **−63（−13.8%）** |
| `elif` | 263 | **254** | −9 |
| `if` | 5,430 | 5,428 | −2 |
| >80 行函数 | 82 | 82 | 0（刻意不动，见 §5） |
| 新增文件（不计入上表） | — | +3 文件 / +599 行 | 读取器 205 + 测试 394 |

> **口径说明**：新增的 `playbooks/__init__.py`（205 行）与两个测试文件（394 行）
> 是**一次性基础设施成本**，算进总量会让「中文字面量变化」失真（测试里有大量中文
> 断言）。上表只比「治理前就存在、且被改动或未改动的 213 个文件」。含新增文件的
> 全量口径：**216 文件 / 64,032 行 / 中文字面量 5,462 / 命令字面量 402**。

### 2.2 被治理文件逐个

| 文件 | 前 | 后 | Δ | 说明 |
|---|---:|---:|---:|---|
| `engine/plan/blocked.py` | 745 | **384** | **−361（−48%）** | 文案搬走后只剩判据 + 契约 + 渲染入口 |
| `engine/plan/common.py` | 248 | **233** | −15 | 11 分支 if/elif → 23 行遍历（净减受新增表加载代码影响） |
| `engine/plan/plans.py` | 1,744 | 1,756 | +12 | 4 处拼装 → 1 个帮助函数（净增因注释更详细） |
| `engine/loop.py` | 7,449 | 7,460 | +11 | 3 份三元 → 1 个函数（净增因 docstring） |
| **合计** | **10,186** | **9,833** | **−353** | |

### 2.3 重复度（真问题，不是 if 数量）

| 指标 | 前 | 后 |
|---|---:|---:|
| 同 test 表达式 ≥3 次 | 251 种 | 251 种（**不是本轮目标**，见 §5） |
| 重复函数体（≥6 行 ×2） | 17 组 | 17 组（同上） |
| **「同一产物多处硬编码」** | 3 类 | **0 类**（已治理的三类） |

---

## 3. 证据：0 行为变化（逐字节）

**方法**：用 `git clone` 拿一份 pristine `1f45005`，复制两份 **完全相同的卡数据**
（`diff -rq` 确认 cards identical），一份叠本分支改动、一份不叠；两棵树的目录名
等长（`cgB`/`cgA`），避免路径长度渗进 prompt 的 chars 计数。分别抓输出后逐字节
`diff`。

### 3.1 抓取口径（41 项）

| 组 | 项数 | 内容 |
|---|---:|---|
| char 特征快照 | 23 | 3 张真卡 ×（`status --json` / `next --json` / `queue` / `toolbox --all` / `status`）+ brief 关键行 + 带账本历史的 5 条 |
| 真卡 raw CLI | 15 | 3 张卡 × 5 条子命令的 `rc + stdout + stderr`（**不归一化**，含中文化与路径） |
| 函数级 | 3 | `RULES/_GENERIC` 全量 JSON、`_fix_steps` 25 条语料、distill 命令 6 组参数（含空格/引号/中文/空串） |

### 3.2 结果

```
==== 逐字节对账：41 文件，0 项不同 ====
```

补充：`render_lines` 排版另有 **39 组用例**（32 种字段组合 × 全空/部分空 + 7 个边界：
容量上限、空缩进、`current` 为纯空白、`rule_id`/`how_to_satisfy` 为空、超上限 7 条）：

```
render_lines: 39 组用例逐字节一致（32 字段组合 + 7 边界）
```

### 3.3 三个最容易改字节的地方，逐项验过

| 陷阱 | 表现 | 验法 |
|---|---|---|
| **`None` 渲染** | 旧代码 `"%s" % None` → `"None"`；若新渲染器把 None 当 `""` 就改字节 | 渲染器显式 `str(ctx[key])`；39 组用例含全字段 `None`/空串 |
| **`{{?key}}` 吃掉末行换行** | 若用 `str.strip()` 判空，纯空白值会从「出这一行」变成「不出」 | 判空用 **Python 真值**（与旧 `if item.get(k):` 逐字对齐）；用例含 `current="  "` |
| **路径长度渗进 chars 计数** | `next --json` 里 `prompt.chars` 包含卡绝对路径 → 树名不同就 diff | 两棵树目录名等长 + 比对前把树根归一成 `<TREE>` |

---

## 4. 测试

### 4.1 新增两个测试文件，共 40 条

**`tests/test_render_templates.py`（17 条）—— 锁「渲染来源是模板」**

搬走硬编码最容易的退化是「模板只是摆设」：代码里留一份 fallback 字面量，
或读表失败静默退回硬编码 —— 测试照样绿，治理等于没做。所以不只比输出，
还**证明数据流向**：

| 组 | 断言 |
|---|---|
| 表冻结 | 3 张表的 schema / 条数（69 / 10 / 1）/ 键集合；sha256 与 YAML 头部 `# sha256:` 双向一致 |
| **变异：改表 → 输出必变** | 改 `generic`/`gate.language` 的文案 → `entry()` 与 `RULES` 必须跟着变；改 `cost_account` 的 step → `_fix_steps` 必须跟着变；改命令模板 → `command()` 必须跟着变 |
| **变异：删表 → 必炸** | 3 张表逐个删，`table()` 必须抛 `PlaybookError`（不许静默空表） |
| 缺键 → 必炸 | `command("distill_card", distill=...)` 少 `card` → 抛错（不静默变空串） |
| **静态守卫** | `blocked.py` 里 4 条代表性文案必须**不存在**；`common.py` 的 `_fix_steps` 体内不许有 `elif` 且有 `for rule in`；`plans.py` 里 distill 字面量计数必须为 0 |
| 渲染器语法 | `{{?key}}` 行级开关（空 → 整行消失、非空 → 保留、不许吃末行换行）；`command()` 走 shlex、`text()` 不转义 |

**`tests/test_code_gov_single_source.py`（23 条）—— 锁「同一决定只有一份」**

| 组 | 断言 |
|---|---|
| 语义等价 | `_stage_of_action()` 与旧三份三元的**等价表**逐项相等（19 个 action，含 `""`/`None`/未知） |
| 全函数 | 任何输入（含 `None`/`0`/`[]`/`{}`）都落在 3 个合法 stage 之一，不许 KeyError |
| 单一真源 | `loop.py` 源码里**不许**再出现那三行三元（正则守卫）；表与函数互相一致 |
| 命令单源 | `plans.py` 里 distill 字面量 0 处、`_distill_cmd(` ≥5 处 |
| 排版单源 | `render_lines` 体内不许有 `if item.get("threshold"/"current"/"retry_hint")` |

### 4.2 全量套件（容器内，默认快单元道）

```bash
cd /workspace/codegov && python3 -m pytest Plugins/ops/tests Plugins/ops/hooks -q
# 536 passed, 1 failed, 110 deselected
```

**0 NEW**：那 1 条 failed 是 `test_gates.py::test_gate_s1_scenarios`，在
**pristine `1f45005` 上同样红**（同一命令在 `/workspace/codegov_base`：
`1 failed, 496 passed`），属于治理前既有红灯（S1 门要求 PMC/ISA 证据，夹具没造），
与本次改动无关。新增 40 条（496 → 536）全部通过。

### 4.3 char / E2E

- char 23 条：见 §3.2，**逐字节一致**（其中 5 条在 pristine 上就是红的，
  红的内容也逐字节未变）。
- E2E 26 条：属 `integration` 标记，默认不跑；本轮未触碰 E2E 链路上的任何代码
  （渲染层与 E2E 无交集），且 harness 未改。
- **claude 真臂怎么验**：见 §6。

---

## 5. 设计优美度评估

### 5.1 可读性

| 指标 | 前 | 后 | 说明 |
|---|---:|---:|---|
| 被治理文件总行 | 10,186 | **9,833** | −3.5% |
| 全仓同口径总行 | 63,786 | **63,433** | −0.55% |
| `blocked.py` | 745 | **384** | −48%，纯渲染文件回归「判据 + 契约 + 入口」 |
| `_fix_steps` | 52 行 / 11 分支 | **23 行 / 0 分支** | 表驱动；加修法 = 加一行 YAML |
| distill 拼装点 | 4 | **1** | 分叉面归零 |
| `action→stage` 映射 | 3 份 | **1 份** | 分叉面归零 |
| 阻塞可选行判断 | 3 个 if | **0 个**（模板 `{{?key}}`） | 排版改动不用动代码 |

### 5.2 为什么**没有**拆 82 个 >80 行函数

业主追加要求里有「超长函数 → 拆成有名字的小步」。本轮**刻意不做**：

1. **拆函数是重构，不是治理** —— 不改一行输出，却改栈帧/日志/异常上下文；
   在 char 快照没覆盖的地方（`op-atlas/validate.py`）拆完无法验证等价。
2. **长函数里一半是数据**：`plan_implement`（450 行）主要在拼 5 条分支的 plan
   dict，拆成 5 个 90 行函数 —— 分支数不变、可读性提升有限、diff 风险高。
3. **正确顺序是先有测试网**：仓库正在做 P3 拆分（`docs/design/P3-SPLIT-PLAN.md`），
   char 快照是那个网。本轮先把「渲染」这条**可逐字节验证**的线做干净做样板。

**列清单、不动手**（下一批，按可验性排）：
`plan_implement`（450 行，char 覆盖）、`_cmd_status_impl`（342，char 覆盖）、
`perf_targets.evaluate`（224，单测覆盖）、`op-atlas/validate.py`（**需先建 golden**）、
`loop.main`（331，argparse 装配，**不建议拆**）。

### 5.3 目录架构评估（只给建议 + 本轮的低风险落地）

**结论：`Plugins/ops/` 现有 11 个顶层目录的划分基本合理，不建议大迁移。**

| 目录 | 评价 | 建议 |
|---|---|---|
| `engine/` + `plan/` + `persist/` | ✅ 引擎/判定/持久化三分清楚 | 保持 |
| `tasks/` | ✅ 12 类 task 的**机器契约**（只有 `task.py`，`test_task_registry.py` 守着「不许写 prompt」） | 保持 —— 这是仓库里最健康的设计 |
| `prompts/{tasks,stages,states}/` | ✅ 按**消费方**分目录，与 `tasks/` 一一对应 | 保持；新增 `prompts/renders/` 同级 |
| `skills/<card>/` | ✅ 17 张卡同构、卡间独立 | 保持 |
| `hooks/` | ✅ 外部（Claude Code）契约 | 保持 |
| `pipeline/` | ⚠️ 与 `engine/plan/` **职责重叠**（两套 12 类 task、两套 RULES） | 保留双轨，但加断言「v2 不接管运行时」 |
| `op-atlas/` | ⚠️ 2 个 .py 就 2,111 行（`validate.py` 1,988） | 拆表 + 执行器，**先建 golden** |
| `engine/` 平铺 61 个 .py | ⚠️ 除 `plan/`/`persist/` 外无子目录 | 按 CLI/账本/门禁/视图分 4 子包（**风险高，最后做**） |
| `instrument/` + `prompts/` + `playbooks/` | ⚠️ 三个「模板家」 | **不合并**（失败模式不同），加一张「模板地图」文档 |

**本轮的低风险落地（只加不改，0 迁移风险）**：
1. `playbooks/` 独立成目录（不塞 `engine/plan/`）—— 渲染表是**数据**，与代码同目录
   会让「改文案」看起来像「改代码」；
2. `prompts/renders/` 与 `prompts/{tasks,stages,states}/` 同级 —— 都是喂 agent 的
   文本，按消费方分，不混进 `instrument/`；
3. `blocked._playbooks()` **按路径加载**（复用 `engine/_loader.py` 既有约定）——
   它会被 hook 与测试 `spec_from_file_location` 加载，那时 `Plugins/ops` 未必在
   `sys.path` 上；
4. **不动任何存量目录名/文件名**。

### 5.4 还剩哪些结构性问题（诚实列）

1. **`loop.py` 7,449 行是单点**（676 中文字面量、828 个 if）—— 归属 P3 拆分轨道。
2. **`pipeline/` vs `engine/plan/` 双轨**：v2 影子链路一旦接管就会分叉；
   目前靠「v2 不接管」隔离（已加断言建议）。
3. **四套渲染器并存**（`instrument/render.py` 严格模式、`instrument.render` 宽松、
   `nextstep._fill` 分片、`pipeline/render.py` 预算裁剪）—— 各自的**失败模式不同**，
   合并会丢契约检查；长期应收拢**目录**而非合并渲染器。
4. **`op-atlas/validate.py` 1,988 行**（306 if / 260 中文字面量）**无任何 golden** ——
   最该表驱动，但先要快照。
5. **408 处补丁标记**（`★ 2026-12-03` / `FIX16` / `attempt-N`）无清理判据。
   建议 CI 列「超过 3 轮未更新」的补丁注释（不自动删）。

---

## 6. 怎么验（真臂 / CI）

```bash
# ① 默认单测（快，<25s）—— 含本轮新增 40 条
cd <repo> && python3 -m pytest Plugins/ops/tests Plugins/ops/hooks -q
#   本分支：536 passed / 1 failed（test_gate_s1_scenarios）
#   baseline：496 passed / 1 failed（同一红灯）→ 新增 40 条全绿，0 NEW

# ② 逐字节对账（本轮 41 项 + render_lines 39 组）
python3 /tmp/codegov/verify2.py <before_tree> <after_tree> <before_dir> <after_dir>
python3 /tmp/cmp_rl.py

# ③ char 特征快照（GPU 容器，默认不跑）
python3 -m pytest Plugins/ops/tests/test_characterization.py -q -m char

# ④ 真臂（harness）：起一轮 attempt，验三件事
#   a) next/status 的 blocked[] 五字段逐字节不变
#   b) sediment 给的 distill 命令逐字节不变（含引号转义）
#   c) 模板缺失时明确报错而非静默空文案
```

**真臂要盯的指标**（本轮改的是喂给 agent 的文本）：
- `next`/`status` 首屏行数不变（FIX15 的 60 行上限依赖 `render_lines` 的 3–4 行/条）；
- agent 看到的 `blocked[]` 里 `how_to_satisfy` 文案与旧版一致（否则可能改变决策）；
- sediment 分支的 `distill` 命令可复制执行（含带空格卡名）。

**没做的**：不跑真臂（硬约束）、不改 harness、不改卡数据。

---

## 7. 下一步（按风险/收益排，不做大爆炸）

| 批 | 目标 | 前提 | 预估收益 |
|---|---|---|---|
| P5 | `engine/plan/roofline.py` 6 条命令 → `commands.yaml` | 无 | ~60 行，消除手拼命令 |
| P6 | `tools/registry.py` 30 条 `cmd` → 全部走 `template` | MCP 工具契约快照 | 单一真源 |
| P7 | `hooks/ops_gate.py` 251 if → 规则表 | **先建 hook golden 快照** | 结构性 |
| P8 | `loop.py` 676 中文字面量 → 分主题搬 `prompts/renders/` | 先拆 loop（P3 轨道） | 最大 |
| P9 | `op-atlas/validate.py` 表驱动 | **先建 atlas golden** | 1,988 行里 ~40% 是规则 |
| P10 | 82 个长函数按可验性逐个拆 | char 快照覆盖到位 | 可读性 |

**建议先做 P7/P9 的 golden 快照**（这两处是「没网不能动」的最大两块）。

---

## 8. 提交

见分支 `wip/code-gov` 的 commit 列表（本报告随首个 commit 落地）。
