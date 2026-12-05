# ARCHITECTURE —— 算子优化引擎的实际形状

> 文档索引见 [`README.md`](../README.md)。本文是**唯一架构入口**：静态结构、组件、数据流、约束。

> 配套的可视化版本：[`architecture.html`](../arch-html/architecture.html)（单文件、内联 SVG）。
>
> 本文只写**在仓库里核实过**的事实：文件存在、函数存在、调用关系存在。
> 架构边界与禁令的完整论证见 [`ENGINE.md`](ENGINE.md)；按任务找文件的清单见
> [`CODE_MAP.md`](../CODE_MAP.md)；给人用的操作说明见 [`HOW-TO-USE.md`](../operations/HOW-TO-USE.md)。

**目录**

- [〇、三层分离：本文的骨架](#〇三层分离本文的骨架)
- [一、一句话定位](#一一句话定位)
- [二、三个使用入口](#二三个使用入口)
- [三、组件图](#三组件图)
- [四、一轮迭代的时序](#四一轮迭代的时序)
- [五、数据流：一张卡的产物怎么走](#五数据流一张卡的产物怎么走)
- [六、目录树](#六目录树)
- [七、关键约束清单](#七关键约束清单)
- [八、扩展阅读](#八扩展阅读)

---

## 〇、三层分离：本文的骨架

> 整合自原 `ARCH-SUMMARY.md`（已归档）。这是理解全文的钥匙。

| 层 | 职责 | 我们对应什么 | 不变量 |
|---|---|---|---|
| **Skill**（聪明地做）| 流程知识、判断规则、步骤依赖 | 169 个 `SKILL.md`（`auto-iteration` 主入口）+ `CLAUDE.md` | `name` 必须 == 目录名；`description` 写用户口语 |
| **脚本**（可信地做）| 输入输出确定、结果必须可信 | `engine/loop.py`（六道门）+ 88 个 `scripts/` | 测量只能走 `loop.py run`；判定只有一份实现 |
| **Hook**（必须做）| 生命周期触发，100% 确定性 | `Plugins/ops/hooks/`（SessionStart + PreToolUse）| 提示词是请求，Hook 才是保证 |

**三条铁律**：
1. **正确性先于性能** —— 精度不过的候选不许计时
2. **计时必须可信** —— 五元组 + 同进程 A/B + 配对裁决，不许用单次最快值
3. **一次只改一个变量** —— 多个同时改无法归因

**同一件事的三种问法**：
- 「系统长什么样」→ 本文
- 「一个需求进来怎么走」→ [`../workflow/WORKFLOW.md`](../workflow/WORKFLOW.md)（14 步主链）
- 「下一步该干什么」→ [`ARCH-COORDINATOR.md`](ARCH-COORDINATOR.md)

---

## 一、一句话定位

**把「猜一个改动 → 手工跑 → 自己看数字说快了」换成一条可复现、可判定、可记账的单卡实验闭环**：
候选由人或模型提出，测量、显著性、精度、口径和记账由引擎裁决，结论只能从
`runs/loop/*.jsonl` 的机器记录里长出来。

---

## 二、三个使用入口

| 入口 | 谁用 | 怎么进 | 它负责什么 |
|---|---|---|---|
| **`auto-iteration`** | 人 / Agent | `Plugins/ops/skills/auto-iteration/SKILL.md`（`CLAUDE.md` 指定的唯一入口） | 六步循环：定口径 → 复现基线 → 定位瓶颈 → 列候选 → 单实验 → 记账 |
| **opbench 三臂** | 评测方 | `toolkit-opbench/harness/arms/{a,c,skillhub}.py`（评测仓，与本仓同级） | 在题面逐字相同的前提下，比较 A 裸 CC / C toolkit-skills / D SkillHub 的增益 |
| **引擎 CLI** | 人 / 脚本 / CI | `Plugins/ops/engine/loop.py`、`iterate.py`、`scripts/advance.py` | 真正跑实验、判显著、落账、晋升基线与评分 |

> **当前跑批的 opbench 三臂是 A / C / D，不是 A / B / C。**
> `harness/arms/a.py` = 裸 Claude Code（`ARM="A"`, `USER="opb_a"`）；
> `harness/arms/c.py` = 挂 toolkit-skills 插件（`ARM="C"`, `USER="opb_c"`）；
> `harness/arms/skillhub.py` = 挂 SkillHub 插件（`ARM="D"`, `USER="opb_d"`）。
> `harness/arms/b.py`（库清单臂）仍存在，但当前跑批不用。
> 并行起臂用 `harness/launch_arms.sh`，默认 `--arms A,C,D`，按 `hy-smi` 挑 HCU<20% 的空闲卡。

三个入口不是三条并行的产品线：opbench 通过被测 Agent 间接调用 skill，
skill 最终落到 `loop.py run`；引擎 CLI 是同一套门禁的脚本化入口。

```bash
# 看一张卡现在什么状态（只读，不占卡）
python3 -I Plugins/ops/engine/loop.py -C Plugins/ops/skills/op-silu-mul status

# 只出计划不跑（--dry-run 不调 agent、不写文件）
python3 -I scripts/advance.py --card Plugins/ops/skills/op-silu-mul --max-rounds 1 --dry-run

# 校验图谱、检查 5 个登记位置
python3 -I Plugins/ops/op-atlas/validate.py --atlas Plugins/ops/op-atlas
python3 -I scripts/card_sync.py --check
```

---

## 三、组件图

节点数 26，按「入口 / 引擎 / 资产 / 产物」四层组织；箭头只画主干调用与读写。

```mermaid
flowchart TB
  subgraph ENTRY["使用入口"]
    OP["auto-iteration / SKILL.md<br/>唯一入口：六步循环"]
    OB["opbench 三臂 A / C / D<br/>A 裸 CC · C toolkit-skills<br/>D SkillHub（opb_d）"]
    LAUNCH["harness/launch_arms.sh<br/>并行起臂 · 挑空闲卡<br/>默认 --arms A,C,D"]
    CLI["引擎 CLI<br/>loop.py · iterate.py"]
  end

  subgraph ENGINE["Plugins/ops/engine/ —— 引擎（不含算子知识）"]
    LOOP["loop.py<br/>单卡实验循环 · 六道门 · 判定 · 落账"]
    ITER["iterate.py<br/>工作流反转：agent 只交实现"]
    ORCH["orchestrator.py<br/>迭代控制流 + CLI（循环拥有者）"]
    BACK["backends.py<br/>Fake / WorkspaceGit / ClaudeAgent / EngineEvaluator"]
    CONTRACT["contract.py<br/>IterationRecord · Backend · decide_verdict"]
    JUDGE["judge.py<br/>生成 judge · GPU 校准 · 冻结容差"]
    CAL["caliber.py<br/>五元组指纹（缺字段即不可比）"]
    LEDGER["ledger.py<br/>候选计划 · 判死/stalled · overlay · replan"]
    NEXT["nextstep.py<br/>“下一步”的唯一策略实现"]
    GUARD["guard.py<br/>命令级守卫：禁止直跑 bench"]
    MEASURE["scripts/tools/measure_mode.py<br/>测量模式单一真源（按路径加载）"]
  end

  subgraph ASSETS["资产、工具链与门禁"]
    INST["instrument/<br/>render + prompts（任务/报告/judge）"]
    SKILLS["skills/op-*<br/>卡：SKILL.md · candidates · variants · contract"]
    AB["bench/ab.py<br/>卡内 A/B 适配器（每卡自带）"]
    ATLAS["op-atlas/<br/>cards · families · validate.py"]
    SCRIPTS["scripts/<br/>bootstrap · advance · scorecard · compare_bench …"]
    DATA["data/ops/<br/>registry.json · libraries-registry.yaml · baseline_history.jsonl"]
    CI[".github/workflows/ci.yml<br/>sanitize + evals + pytest + atlas + smoke"]
  end

  subgraph OUTPUT["运行态产物"]
    RESULTS["results/bench_std.json<br/>引擎写的交付物（含五元组）"]
    RUNS["runs/loop/*.jsonl<br/>单卡权威流水"]
    MEM["memory/ledger.jsonl<br/>跨卡检索索引"]
    SCORE["scripts/scorecard.py<br/>D/C/Q 三维可机检评分"]
  end

  OP --> LOOP
  LAUNCH -->|"并行起臂"| OB
  OB -.->|"被测 Agent 落到 CLI"| CLI
  CLI --> LOOP
  ITER -->|"loop.py run / claim"| LOOP
  ORCH --> BACK
  BACK -->|"调 loop.py run/claim"| LOOP
  CONTRACT --- ORCH
  LOOP -->|"精度门容差"| JUDGE
  LOOP -->|"caliber stamp"| CAL
  LOOP -->|"append_record"| LEDGER
  LEDGER --> NEXT
  GUARD -->|"拦直跑 ab.py / acc_probe.py"| BACK
  LOOP -->|"按路径加载"| MEASURE
  JUDGE -->|"render judge_runner"| INST
  LOOP -->|"读 candidates / contract"| SKILLS
  LOOP -->|"调 bench/ab.py"| AB
  SKILLS --- AB
  LOOP -->|"sync last_verdict.comparison"| ATLAS
  SCRIPTS -->|"advance / smoke_e2e 调 CLI"| LOOP
  DATA -.->|"只读"| SCRIPTS
  LOOP -->|"write_bench_std"| RESULTS
  LOOP -->|"写流水"| RUNS
  LEDGER -->|"镜像一条索引"| MEM
  RUNS --> SCORE
  ATLAS --> SCORE
  CI -->|"validate / pytest"| ATLAS
  CI -->|"smoke_e2e（DCU runner）"| SCRIPTS
```

### 3.1 引擎模块一句话职责

| 模块 | 职责（已核实） |
|---|---|
| `engine/loop.py` | 队列 → 单实验 → 机器判定 → 落盘记账；**唯一会跑 bench 的地方**，六道门都在这里 |
| `engine/iterate.py` | 工作流反转：agent 只交实现，测量/判定/记账由引擎做；每轮写一条 `IterationRecord` |
| `engine/orchestrator.py` | 迭代控制流 + CLI；决定「什么时候调谁、下一轮喂什么」 |
| `engine/backends.py` | 四种 backend：`FakeBackend` / `WorkspaceGit` / `ClaudeAgent` / `EngineEvaluator`，以及组合门面 `RealBackend` |
| `engine/contract.py` | `IterationRecord`、`Backend` 协议、`decide_verdict`、噪声策略（`NOISE_FLOOR=1.5%`） |
| `engine/judge.py` | 从卡片生成可执行 judge、GPU 校准并冻结容差；生成不出 → `rc=2`（fail-closed） |
| `engine/caliber.py` | 数字五元组指纹：`mode/iters/warmup/flush/sync/wrapper/time_source`；缺字段 = 不可比 |
| `engine/ledger.py` | 候选计划、判死/停滞流水、overlay、进度文件、replan；**只读判定，不产生判定** |
| `engine/nextstep.py` | 「下一步做什么」的唯一策略实现，输出可直接执行的 `{action, why, cmd}` |
| `engine/guard.py` | 命令级守卫：测量只能走 `loop.py run`，只读查看放行 |
| `scripts/tools/measure_mode.py` | 测量模式单一真源；`loop.py` 用 importlib 按路径加载它，而不是复制一份 |

---

## 四、一轮迭代的时序

```mermaid
sequenceDiagram
    autonumber
    participant A as Agent
    participant I as iterate.py
    participant L as loop.py
    participant B as bench/ab.py
    participant J as judge / caliber
    participant G as runs + ledger
    participant S as scorecard

    A->>I: 提交实现 / 改动（只交代码）
    I->>L: loop.py run <tag> --bench-std
    L->>L: 六道门（登记/归因/完成判定/方向预算/已证伪/天花板）
    L->>B: 同进程交替 A/B（base 每轮重测）
    B-->>L: JSON：base/cand、MAD、maxdiff、measure_mode
    L->>J: 精度主口径 + 3×MAD 显著性 + measure_mode 前置门
    J-->>L: ACCEPTED_* / REJECTED_* / INCONCLUSIVE
    L->>G: append runs/loop/*.jsonl（并镜像 memory/ledger.jsonl）
    I->>L: claim --tag（五项审计）
    L-->>I: PASS / FAIL + 机器 key（caliber/reproducible/impl/env/evidence）
    Note over L,G: 晋升由 loop.py promote 单独触发：<br/>can_promote 四道验证 → base.json + baseline_history.jsonl
    G->>S: 记录、atlas、卡片 → D/C/Q 三维评分
```

**读图要点**

- `run` **永不拒绝**：没精度数据、没口径也能跑（用于筛方向）；拦人的是
  `claim`（五项）和 `promote`（四道验证）。
- 判定分层：`measure_mode` 是独立前置门，不能折进显著性；
  精度主口径是硬门，压力档只报警（`engine/loop.py::decide`）。
- `iterate.py` 只从 `loop.py` 的 `--json` 末行读机器契约，不解析中文文案
  （`docs/architecture/ENGINE.md` §十一）。

---

## 五、数据流：一张卡的产物怎么走

```mermaid
flowchart LR
  N1["runs/loop/*.jsonl<br/>实验记录（权威）"]
  N2["loop.py::write_bench_std<br/>+ caliber stamp"]
  N3["results/bench_std.json<br/>caliber / code / env / window / denominator"]
  N4["scripts/tools/compare_bench.py<br/>任一不符 → NOT_COMPARABLE"]
  N5["op-atlas/cards/*.yaml<br/>last_verdict.comparison"]
  N6["scripts/scorecard.py<br/>D/C/Q 三维"]
  N7["scripts/opbench_progress.py<br/>三臂进度（只读）"]
  N8["scripts/tools/card_doctor.py<br/>卡片可复核性体检"]
  N9["scripts/caliber_stamp.py<br/>旧文件标 comparable=false（不改数）"]

  N1 -->|"读记录 + 取五元组"| N2
  N2 -->|"引擎写，非 agent 手搓"| N3
  N3 -->|"只认五元组"| N4
  N4 -->|"可比的 comparison"| N5
  N3 --> N7
  N3 --> N8
  N9 -.->|"缺字段就是不可比"| N3
  N5 --> N6
  N1 --> N6
```

关键点：

- `runs/loop/*.jsonl` 是**单卡权威流水**，跟着卡走；`memory/ledger.jsonl` 只是
  同一动作顺手写的**跨卡索引**（`docs/architecture/ENGINE.md` §二）。
- `results/bench_std.json` 由 `loop.py::write_bench_std` 生成，不是 Agent 拼的；
  顶层五元组是 `caliber/code/env/window/denominator`。
- `compare_bench.py` 只认五元组：口径指纹、代码 md5、sclk（≤5%）、干净窗口、
  分母任一不符就拒收，非零退出。
- `scorecard.py` 的每个检查点从仓库事实算，不接受人工填报字段。

---

## 六、目录树

```text
tookit-skills/
├── CLAUDE.md                  # 唯一入口 + 三条硬规矩 + 判定表
├── SKILL.md                   # 包级总入口（146 个 skill 的路由表）
├── Plugins/ops/
│   ├── engine/                # 引擎：loop / iterate / orchestrator / backends / contract / ledger / judge / caliber …
│   ├── instrument/            # prompt 模板 + render / command（任务、报告、judge）
│   ├── skills/op-*            # 24 个 op-* 目录：卡数据 + 该卡的 bench 适配器
│   └── op-atlas/              # 57 张图谱卡 + families/ + validate.py
├── scripts/                   # CLI / 一次性工具：op_bootstrap / advance / smoke_e2e / scorecard / compare_bench …
├── data/ops/                  # 纯 YAML/JSON 知识：registry / libraries-registry / baseline_history
├── memory/                    # 跨卡检索索引（只由引擎写）
├── results/                   # bench_std.json 等交付物
├── .github/workflows/ci.yml   # sanitize + evals + pytest + atlas + smoke-e2e
└── docs/                      # 本文 + ENGINE / CODE_MAP / HOW-TO-USE / OPBENCH-USAGE …
```

---

## 七、关键约束清单

| # | 约束 | 机器怎么保证 | 出处 |
|---|---|---|---|
| 1 | 实验只经 `loop.py run`，不直接调 `bench/ab.py` | `engine/guard.py::guard_no_bench` 拦截；`loop.py` 是唯一跑 bench 的地方 | `CLAUDE.md`；`docs/operations/HOW-TO-USE.md` §8.3 |
| 2 | 任何「快了多少」必须同批 base + 可 claim 的 `measure_mode`（`CLAUDE.md` 默认写 `event_isolated`；代码另接受与 opbench 同协议的 `event_batched`） | `caliber.py` 记 mode；`measure_mode.claimable` 拒绝 `back_to_back` | `CLAUDE.md`；`scripts/tools/measure_mode.py` |
| 3 | 新卡登记用 `scripts/card_sync.py`，不许手工补 5 处 | `--check` + CI；5 处 = 卡片 / registry.json / INDEX.md / ops/SKILL.md / gaps.md | `CLAUDE.md`；`scripts/card_sync.py` 文件头 |
| 4 | 「做出东西」需三条同时成立：显著 + 口径 + 精度；相对基线 `ratio < 0.95` | `loop.py` 记录 `significant/measure_mode/acc_ok`；卡片 `last_verdict.comparison.ratio` | `CLAUDE.md` 判定表；`docs/operations/OPBENCH-USAGE.md` §三 |
| 5 | `runs/loop/*.jsonl` 权威，`memory/ledger.jsonl` 只是索引 | `loop.py::append_record` 写流水，顺手镜像一条索引 | `docs/architecture/ENGINE.md` §二 |
| 6 | 引擎不含算子知识；`data/` 不含代码；`skill/` 不 import engine | 契约测试 + 目录规则 | `docs/architecture/ENGINE.md` §一 |
| 7 | `measure_mode` 是独立前置门，不能折进显著性检验 | `judge()` 只判噪声（MAD），判不了偏差；`measure_mode` 单独拦 | `scripts/tools/measure_mode.py` 文件头 |
| 8 | 缺五元组 = 不可比较 = 拒收 | `caliber.py` 只认指纹；`compare_bench.py` 非零退出 | `engine/caliber.py`；`scripts/tools/compare_bench.py` |
| 9 | `claim` 五项：口径可 claim / 可复现 / 实现可定位 / 环境已冻结 / 有精度证据 | `loop.py::CLAIM_CHECKS`，任一项 FAIL 即 FAIL | `engine/loop.py` §claim |
| 10 | 完成判定由外部命令裁决，不由模型口述 | `done_when` 返回 0 才允许 `adopted`；否则 rc=2 | `Plugins/ops/skills/auto-iteration/SKILL.md` §七；`loop.py::cmd_verify` |
| 11 | judge 生成/校准失败必须 fail-closed | `judge.py` 生成不出 → `rc=2`，且不写 `tolerance.json` | `engine/judge.py` 文件头；`engine/JUDGE-CONTRACT.md` |
| 12 | `run` 永不拒绝，`claim` 才拦 | 约束面是断言面：探索实验可跑，但没过的记录不能升级成结论 | `loop.py::claim_gate` 注释 |
| 13 | 索引必须与真相源一致 | `op-atlas/validate.py` E1–E8；CI 里 `sync_index.py --check` + `gen_gaps.py --check` | `docs/architecture/ENGINE.md`；`.github/workflows/ci.yml` |
| 14 | 端到端链路必须串跑，不能只验单层 | `scripts/smoke_e2e.py` 六步：候选 → 出数 → 主仓 ledger → 证据 → claim → 计分器；CI 的 DCU runner 跑它 | `scripts/smoke_e2e.py` 文件头；`.github/workflows/ci.yml` |

---

## 八、扩展阅读

| 想知道 | 去哪 |
|---|---|
| 哪些代码属于引擎、谁可以依赖谁 | `docs/architecture/ENGINE.md` |
| 按「我要干什么」找文件 | `docs/CODE_MAP.md` |
| 完整用法、三种驱动方式、常见坑 | `docs/operations/HOW-TO-USE.md` |
| 交给评测方怎么测 | `docs/operations/OPBENCH-USAGE.md` |
| 技术债 D1–D11 | `docs/judgment/DEBT.md` |
| 历史决策 | `updates/engineering-iteration/roadmap-history/` |


---

# 附录 A · 2026-12-02 更新：完整资产清单、暴露面、与 hygon 流程对照

> 本节由 2026-12-02 的代码盘点加入。**数据全部来自逐文件读 docstring**，
> 不是从设计文档推的（当天因此误判过 6 次）。
>
> 前三节（§一~§八）保持原样，它们描述的是**设计意图与主链**；
> 本节补的是**实际资产规模**和**一个此前没人量化的问题：暴露面**。

---

> **附录（模块/脚本全清单、架构债、流程对照、可信性契约）**
> 见 [`ARCHITECTURE-APPENDIX.md`](ARCHITECTURE-APPENDIX.md)。
