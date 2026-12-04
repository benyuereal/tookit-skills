# ARCHITECTURE-COORDINATOR · 主干、协调者、上下游契约

> 2026-12-02。回答业主三个问题：
> ① 主干是不是 roofline → 选方向 → 优化 → 闭环？
> ② 要不要一个 coordinator 判定任务类型（AB / 消融 / ISA / 报告）？
> ③ coordinator 交给脚本，还是交给 Claude 判断？

**目录**

- [0. 三个回答](#0-三个回答)
- [1. 主干：你说的是对的，而且它已经存在](#1-主干你说的是对的而且它已经存在)
- [2. coordinator 必须是脚本，不能交给 Claude](#2-coordinator-必须是脚本不能交给-claude)
- [3. coordinator 的设计：artifact 驱动的状态机](#3-coordinator-的设计artifact-驱动的状态机)
- [4. 现状 vs 目标](#4-现状-vs-目标)
- [5. 落地状态（**第 1、3 步已完成**；2026-12-02 18:40）](#5-落地状态第-13-步已完成2026-12-02-1840)
- [6. 回答你的两个理解](#6-回答你的两个理解)
- [7. 一句话](#7-一句话)
- [8. 实测记录（2026-12-02 18:40，真跑）](#8-实测记录2026-12-02-1840真跑)

---

## 0. 三个回答

| 问题 | 回答 |
|---|---|
| ① 主干理解对不对 | **完全对**。主干是 `roofline 分析 → 选方向 → 优化 → 测量 → 判定 → 归因 → 闭环`，在**引擎里** |
| ② 要不要 coordinator | **要**。但**不是新建文件**——它就是 `nextstep.py` 的扩展（**2026-12-02 18:40 已落地：7 类 → 12 类**，见 §3/§5）|
| ③ 交给脚本还是 Claude | **必须交给脚本。这条有硬证据，见 §2** |

---

## 1. 主干：你说的是对的，而且它已经存在

```
┌─────────────────── 主干（引擎内，agent 不能绕过）───────────────────┐
│                                                                      │
│  ① 分析         ② 选方向        ③ 优化          ④ 测量        ⑤ 闭环 │
│  derive.py  →  candidates  →  实现变体   →  loop.py run  →  判定    │
│  roofline.json   direction     impl/variant   runs/loop      ↓      │
│       ↑                                                      │      │
│       └────────── 还有空间 → 回到 ①/② ──────────────────────┘      │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
                              │
                    agent 只在 ③ 是主体（写实现）
                    ①②④⑤ 都是引擎给判据/给命令/做判定
```

**主干已经是这样了。** 缺的不是主干，是**在每个岔路口告诉 agent 走哪条**——那就是 coordinator。

---

## 2. coordinator 必须是脚本，不能交给 Claude

### 硬证据（引擎自己的代码里就写着）

`scripts/coordinate.py` 的 docstring，2026-11-28 写的：

> 「我们一直假设『把 loop.py 写进 CLAUDE.md + 加一条 hook，agent 就会用』。
> 实测相反：C 臂收到的是『本插件强制』+ 五条硬规则，它照做的是——
> #2 Build GPU-event benchmark with L2 flush
> #3 Run measurement and write bench_std.json ← **自己出数**
> #4 Run loop.py on the card ← **引擎在最后，打卡**
> 也就是说 **agent 自己当了协调者**：它建任务清单、自己排序、把引擎排到第四位。」
>
> 「结论：**协调者必须在 agent 外面。**」

### 今天的证据（4 天后，同一件事）

C 臂 12-02 会话：跑 `status` → 看到「待做 7 / 共记录 0」→ 自己写 bench → 自己出数 → 引擎没跑过一次。
opt 子 agent：手写 7 个脚本、跑十几组实验、**引擎参与度 0**。

### 为什么不能交给 Claude

| 交给 Claude 会怎样 | 交给脚本会怎样 |
|---|---|
| 它自己排序，把引擎排后面 | 顺序是代码定死的 |
| 它判断"这一步不需要"，跳过 | 前提门不满足就进不去 |
| 换个模型/换一天行为会变 | 可复现 |
| 事后无法审计它为什么这么选 | `{action, why, cmd}` 全落盘 |

**→ 把 coordinator 交给 Claude，等于把今天踩的坑制度化。**

---

## 3. coordinator 的设计：artifact 驱动的状态机

### 核心思想（这就是你说的"上下游关联"）

> **每个 task_type 声明三件事：消费哪个产物 / 跑什么命令 / 产出哪个产物。**
>
> 判定规则只有两条：
> 1. **上游产物不存在 → 该 task 不可达**（不能跳步）
> 2. **下游产物已存在且有效 → 该 task 已完成**（不重复做）

**这样"每个脚本要有上下游关联"就变成可机检的了**——不是文档约定，是代码断言。

### 完整 task_type 表（12 类，**已实现**）

> 实现位置：`Plugins/ops/engine/nextstep.py::plan_next()`（判定）+ `TASK_TYPES` /
> `CARD_FILES` / `ACTION_ALIAS` 常量；`loop.py do` 是它的收口入口。
> **每一类的判据都是产物存在性**（文件 / 字段 / 账本记录），不是 agent 自述，
> 也不是猜。最后一列写的就是代码里实际读的那个产物。

| # | task_type | 上游产物（消费）| 命令 | 下游产物（产出）| 实际判据（产物存在性）|
|---|---|---|---|---|---|
| 1 | `card` | `task.md` + `reference.py`（题面；引擎实际读 `definition.json` + `workload.jsonl`）| `op_bootstrap.py --from-task` | 卡骨架（6 件套）| 卡里缺 `candidates.yaml`/`_common.py`/`bench/ab.py` 任一；上游 = 题面目录里的 `definition.json`/`workload.jsonl` |
| 2 | `analyze` | 卡 + `shapes.yaml` | `derive.py` | **`roofline.json`**（binding/layer/ceiling）| `roofline.json` 缺失/坏 JSON/`layer` 不可用；判据复用 `engine/selfdev.py::diagnose()`（layer 枚举 = `selfdev.LAYERS`），`layer=measured/unknown` 时 `blocked_by` 非空（禁止往下走）|
| 3 | `direction` | `roofline.json` | `check_means` + `explore.py --apply` 写 `candidates.yaml` | `candidates.yaml` 里一条 direction | `candidates.yaml` 的 `candidates:` 段为空（且没有冠军/没有账本记录）|
| 4 | `implement` | `candidates.yaml` 里 `forge: manual` 的候选 | `variant_forge`（Triton）/ agent 手写（HIP）| **`impl.py`** / variant | 候选的 `variant` 不在 `_common.VARIANTS` / `HIP_VARIANTS` / `runs/forged/*.py`（`implementable_variants()`）|
| 5 | `ab_test` | `impl.py` + variant 已注册 | **`loop.py run`** | **`runs/loop/*.jsonl`** | 变体已实现、且账本里没有该 variant/tag 的记录（已有可 claim 记录时跳过 `purpose: calibration` 候选）|
| 6 | `ablate` | 有冠军记录（ACCEPTED）| `loop.py ablate` | **`runs/ablate/*.jsonl`**（哪个改动真有效）| 冠军 = 账本里最快的一条 `ACCEPTED*` 记录（`cand_ms` 最小）；`runs/ablate/*.jsonl` 里没有该冠军的记录 |
| 7 | `isa` | 声称了 low-level 优化 | `isa_probe.py` | ISA 证据（优化真进指令了吗）| 冠军候选/记录声明了 `isa_expect`（没声明 = 不适用，不猜）；`<卡>/runs/isa/` 目录不存在 |
| 8 | `paired` | 冠军与上代差异在噪声内 | `loop.py paired` | 四轮确认记录 | 记录 `significant=false`（或 `decision=INCONCLUSIVE`）且 `<卡>/runs/paired/*.jsonl` 里没有该候选 |
| 9 | `claim` | `runs/loop` 记录 | `loop.py claim` | PASS / FAIL（五项）| 冠军记录没有 `claim: PASS` 字段，且 `loop.claim_gate(rec)`（claim 判据唯一实现）不过 |
| 10 | `promote` | claim PASS 且更快 | `loop.py promote` | **`base.json` + `baseline_history`** | `candidates.yaml defaults.base`、`baseline_history.yaml` 最后一条 `to.variant`、`runs/loop/base.json` 三处都不等于冠军 tag |
| 11 | `deliver` | 冠军已定 | `loop.py run --report … --deliver …` | **`bench_std.json` + `report.md`** | 卡目录（或题目工作目录）里没有**属于本卡**的 `results/bench_std.json`（按 `detail.card`/`task` 校验）或没有 `report.md` |
| 12 | `sediment` | 有冠军 | `distill_knowledge.py` | **`knowledge/best_known.json`** | `read_knowledge(card)` 读不出 `best` 字典（文件缺失 / schema 不认识 / 无数据）|
| — | `stop` | 贴地板 / 无候选 / 预算尽 | — | — | `floor_state().remaining < 0.10`；或所有候选的前提机器判定不成立（不为填满预算制造改动）|

**`action` 字段向后兼容**：`task_type` 是新的规范名，`action` 保留老名字
（`ab_test→run`、`direction→explore`、`deliver→report`；其余同名），
`loop.py cmd_next` 的退出码 / `cmd_status` 的标签 / 报告模板不用改。

**`blocked_by` 语义**：非空 = 这一类的上游产物缺失/无效（**不可达**），命令变成
「补上游」的操作；空 = 现在就能执行。现在可被阻塞的典型：`card`（缺题面）、
`analyze`（缺 `shapes.yaml`，或 `layer=measured/unknown`）。

### 判定顺序（不可乱）

```
stop 检查 ──► card 检查 ──► analyze 检查 ──► （下面按产物缺失顺序走）
  ① 缺 roofline.json        → analyze
  ② roofline 有但 layer=measured/unknown → 回去补分析（禁止往下走）
  ③ 缺 direction           → direction
  ④ 有 direction 但缺 impl  → implement
  ⑤ 有 impl 但缺 run 记录   → ab_test
  ⑥ 有冠军但缺归因          → ablate / isa
  ⑦ 冠军差异在噪声内        → paired
  ⑧ 有记录但 claim 没过     → claim
  ⑨ claim 过但没晋升        → promote
  ⑩ 有冠军但缺交付物        → deliver
  ⑪ 有交付物但缺 knowledge  → sediment
  ⑫ 都齐了                  → 回到 ①（看看还有没有空间）
```

**关键**：`stop` 和 `analyze` 是两个硬闸门——
- `stop` 在最前面（省时间）
- `analyze` 在中间（`layer=unknown/measured` 时**禁止往下走**，这是 hygon
  「roofline null 是未知、预算不是结论」那条）

**实现映射（2026-12-02 已落地）**：① analyze 检查 = `roofline_state()`（复用
`selfdev.diagnose`，`layer` 必须是 `selfdev.LAYERS` 里能往下走的值）；③ direction =
`candidates:` 段为空；④ implement = `implementable_variants()` 里缺变体；⑤ ab_test =
变体已实现且账本无记录；⑥ ablate/isa = `runs/ablate` / `runs/isa` 产物缺失；
⑦ paired = 记录 `significant=false` 且 `runs/paired` 缺失；⑧ claim = `claim` 字段
/`loop.claim_gate`；⑨ promote = `defaults.base` / `baseline_history` / `base.json`
三处都不等于冠军；⑩ deliver = 本卡的 `results/bench_std.json` + `report.md`；
⑪ sediment = `knowledge/best_known.json`；⑫ 都齐了 → 回到 ① 重新分析。

**旧实现的两个错判已修**（8 个既有失败的根因）：
1. 旧代码把「硬交付物检查」写死成 `Path.cwd()/results/bench_std.json` —— pytest 在
   仓库根跑就读到**别的卡**的交付物，所有卡都被判成 `report`。现在交付物按
   `detail.card`/`task` 校验归属，且仓库根的 `results/` 不参与。
2. 旧代码只判 7 类 action，`analyze` 这个主干第一环**完全没进** nextstep —— 现在
   `layer` 不可用会硬拦，不会放行到 `run`。

---

## 4. 现状 vs 目标

### 现在 `nextstep.py` 能判 7 类

```
report / run / implement / explore / baseline / stop / fix
```

映射到 12 类表：

| 已有 action | 对应 task_type | 缺什么 |
|---|---|---|
| `run` | ab_test ✅ | — |
| `implement` | implement ✅ | — |
| `explore` | direction（部分）| 它只在队列空时触发，不读 roofline |
| `baseline` | ab_test（首轮）| — |
| `report` | deliver（部分）| 只催 report.md，不管 bench_std |
| `stop` | stop ✅ | — |
| `fix` | （异常分支）| — |
| — | **`card`** | ❌ 缺 |
| — | **`analyze`** | ❌ 缺（最上游的一环！）|
| — | **`ablate`** | ❌ 缺 |
| — | **`isa`** | ❌ 缺 |
| — | **`paired`** | ❌ 缺 |
| — | **`claim`** | ❌ 缺 |
| — | **`promote`** | ❌ 缺 |
| — | **`sediment`** | ❌ 缺 |

**→ 缺 8 类，其中 `analyze` 是主干第一环，目前完全没进 nextstep。**

### 为什么现在会"乱"

因为 `nextstep.py` 只判 7 类，剩下的 5 类（ablate/isa/paired/claim/promote/sediment）
**没有协调者，只能靠 agent 自己想起来**。而 agent 想不起来——所以：
- opt 跑了实验但没做 ablate（不知道有）
- opt 拿到了 −4.52% 但没 claim/promote（账本里 0 条）
- C 臂根本没进 analyze 这一环（自己啃源码）

---

## 5. 落地状态（**第 1、3 步已完成**；2026-12-02 18:40）

### 第 1 步：`nextstep.py` 扩成 12 类判定器 —— ✅ 已实现

- 入口不变：`loop.py -C <卡> next [--json]`；`plan_next()` 内部按 §3 顺序判 12 类。
- 返回结构（向后兼容：老字段 `action`/`why`/`cmd`/`detail` 全部保留）：

```python
{
  "task_type": "ablate",        # 新字段：12 类规范名
  "action": "ablate",           # 老字段：兼容别名（ab_test→run 等）
  "why": "冠军 'impl-a' 已定（0.1864 ms，ACCEPTED_…），但还没有归因…",
  "cmd": "python3 -I …/loop.py -C <卡> ablate --champion impl-a --json",
  "upstream": ["op-moe-layer-l1/runs/loop/*.jsonl"],
  "downstream": ["op-moe-layer-l1/runs/ablate/*.jsonl"],
  "blocked_by": [],             # 非空 = 上游缺失，不可达
  "detail": {...},              # 老字段
}
```

- **验收（真跑）**：对真卡 `op-moe-layer-l1` 跑 `next --json`，输出
  `task_type=ablate`（冠军 impl-a 已定、`runs/ablate` 为空 —— 不再笼统给 `run`）。
- 测试：`Plugins/ops/tests/test_nextstep.py`（9 条，既有欠账已修）+
  `Plugins/ops/tests/test_nextstep_12.py`（12 类各一条 + blocked_by + cmd 可执行 +
  `do` 防递归 + **变异验证**：删掉 ablate/analyze 分支 → 断言必须红）。

### 第 2 步：上下游断言进 `run` —— 部分已有，未在本轮扩大

- `run` 已有的前置门：六道门（登记 / 瓶颈归因 / done_when / 方向预算 / 已证伪 /
  天花板）+ `selfdev.precheck_run`（cost_account / fusion_check / change_scope）。
- 本轮的上下游断言落在**协调器层**（`plan_next` 的 `blocked_by` + `upstream`），
  `run` 内部没有逐条重写「该走哪一步」——避免两套口径。

### 第 3 步：`loop.py do` 一条命令 —— ✅ 已实现

```bash
loop.py -C <卡> do             # 判定 + 打印命令（不执行）
loop.py -C <卡> do --exec      # 判定 + 执行
loop.py -C <卡> do --json      # 机器可读
```

- 内部就是 `plan_next()` → 拿 `cmd` → `subprocess` 执行（`--json` 时子进程日志走 stderr）。
- **防递归（已实现，不是约定）**：
  · 命令里调 `loop.py next` / `loop.py do` → **拒绝执行**（只打印，rc=2）：
    协调器调协调器会成环；识别时跳过 `-C <卡>` 等选项再找子命令；
  · `do --exec` 给子进程注入 `TOOKIT_LOOP_DO_DEPTH=n+1`，`do` 看到该变量就拒绝
    `--exec` —— 任何层级重入都不会真执行；
  · `implement` 的「编辑 `_common.py`」不是 shell 命令 → `--exec` 只打印，不代跑。
- `--exec` 退出码 = 被执行的子命令退出码；不加 `--exec` = 0；被拒绝 = 2。

**这就是「彻底收口」**：agent 只需要记 `loop.py do`，连 `run`/`claim`/`ablate`
都不用记。`do` 的 human 输出第一行永远先给「下一步 + 任务类型」。

## 6. 回答你的两个理解

### 「主干在引擎里，roofline→选方向→优化→闭环」——**对，而且已经是这样**

### 「每个文件脚本都需要有上下游关联」——**对，而且这是本轮最该补的**

现在的问题不是"没有上下游"，是**上下游只存在于人的脑子里和零散文档里**，
没有一处代码断言它。

**`nextstep.py` 扩成 12 类 + 每类声明 upstream/downstream，就把这个关联变成机器可检的。**

---

## 7. 一句话

> **主干你是对的。coordinator 要，但它不是新文件——是 `nextstep.py` 从 7 类扩到 12 类，
> 并给每类声明「消费什么产物 / 产出什么产物」。**
>
> **coordinator 绝不能交给 Claude**：引擎自己的代码里就写着
> 「协调者必须在 agent 外面」，而今天 C 臂和 opt 又用行为证明了一遍。

---

## 8. 实测记录（2026-12-02 18:40，真跑）

### 8.1 真卡 `op-moe-layer-l1`：`loop.py -C <卡> next --json`

```json
{"card": "op-moe-layer-l1", "n_records": 38, "n_claimable": 12, "n_pending": 7,
 "n_proposed": 0, "n_refuted": 0, "action": "ablate", "task_type": "ablate",
 "why": "冠军 'impl-a' 已定（0.1864 ms，ACCEPTED_NUMERICS_PENDING_E2E），但还没有归因
         （runs/ablate 为空）—— 消融回答「哪个改动真有效」；注意 candidates.yaml 的
         `methods:` 段只有 0 条，消融至少要能删两项，先补到 ≥2 条改动清单",
 "cmd": "python3 -I …/Plugins/ops/engine/loop.py -C …/op-moe-layer-l1 ablate
         --champion impl-a --json",
 "upstream": ["op-moe-layer-l1/runs/loop/*.jsonl"],
 "downstream": ["op-moe-layer-l1/runs/ablate/*.jsonl"],
 "blocked_by": [], "detail": {"tag": "impl-a", "champion_ms": 0.1864, "methods": 0}}
```

**判读**：不再是笼统的 `run`/`report`；分析层已就绪（roofline 的 layer=implementation），
账本里冠军已定，缺的正是 §3 表里的第 6 类 **ablate**（归因）。

### 8.2 `loop.py do --json`

```json
{"ok": true, "action": "do", "task_type": "ablate", "next_action": "ablate",
 "why": "…", "cmd": "… ablate --champion impl-a --json",
 "upstream": ["op-moe-layer-l1/runs/loop/*.jsonl"],
 "downstream": ["op-moe-layer-l1/runs/ablate/*.jsonl"],
 "blocked_by": [], "executed": false, "rc": null, "refused": null}
```

### 8.3 测试

```
python3 -m pytest Plugins/ops/tests/test_nextstep.py Plugins/ops/tests/test_nextstep_12.py -q
47 passed
```

变异验证（`test_nextstep_12.py` 里内置，不是一次性手工验证）：
删掉 `plan_next` 的 ablate 分支 → `test_mutation_delete_ablate_branch_turns_red` 通过
（说明 `test_each_task_type[ablate]` 会红）；删掉 analyze 闸门 → 同理。

### 8.4 已知边界

- `isa` 只在候选/记录显式声明 `isa_expect` 时才判（没声明 = 不适用，不猜）。
- `ablate` 需要 `candidates.yaml` 有 `methods:` 段（≥2 项）；真卡现在没有 → 输出里
  会明确提示先补改动清单，这是**内容缺失**，不是判据猜的。
- 冠军从账本 `ACCEPTED*` 记录取 `cand_ms` 最小者；`knowledge` 只进 why/排序，
  **绝不进证据链**（claim/D4 仍只认 `runs/loop`）。
