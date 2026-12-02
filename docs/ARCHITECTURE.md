# ARCHITECTURE —— 算子优化引擎的实际形状

> 文档索引见 [`README.md`](README.md)。本文是**唯一架构入口**：静态结构、组件、数据流、约束。

> 配套的可视化版本：[`architecture.html`](./architecture.html)（单文件、内联 SVG）。
>
> 本文只写**在仓库里核实过**的事实：文件存在、函数存在、调用关系存在。
> 架构边界与禁令的完整论证见 [`ENGINE.md`](./ENGINE.md)；按任务找文件的清单见
> [`CODE_MAP.md`](./CODE_MAP.md)；给人用的操作说明见 [`HOW-TO-USE.md`](./HOW-TO-USE.md)。

---

## 〇、三层分离：本文的骨架

> 整合自原 `ARCH-SUMMARY.md`（已归档）。这是理解全文的钥匙。

| 层 | 职责 | 我们对应什么 | 不变量 |
|---|---|---|---|
| **Skill**（聪明地做）| 流程知识、判断规则、步骤依赖 | 169 个 `SKILL.md`（`op-optimize` 主入口）+ `CLAUDE.md` | `name` 必须 == 目录名；`description` 写用户口语 |
| **脚本**（可信地做）| 输入输出确定、结果必须可信 | `engine/loop.py`（六道门）+ 88 个 `scripts/` | 测量只能走 `loop.py run`；判定只有一份实现 |
| **Hook**（必须做）| 生命周期触发，100% 确定性 | `Plugins/ops/hooks/`（SessionStart + PreToolUse）| 提示词是请求，Hook 才是保证 |

**三条铁律**：
1. **正确性先于性能** —— 精度不过的候选不许计时
2. **计时必须可信** —— 五元组 + 同进程 A/B + 配对裁决，不许用单次最快值
3. **一次只改一个变量** —— 多个同时改无法归因

**同一件事的三种问法**：
- 「系统长什么样」→ 本文
- 「一个需求进来怎么走」→ [`FLOW.md`](FLOW.md)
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
| **`op-optimize`** | 人 / Agent | `Plugins/ops/skills/op-optimize/SKILL.md`（`CLAUDE.md` 指定的唯一入口） | 六步循环：定口径 → 复现基线 → 定位瓶颈 → 列候选 → 单实验 → 记账 |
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
    OP["op-optimize / SKILL.md<br/>唯一入口：六步循环"]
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
    MEASURE["scripts/measure_mode.py<br/>测量模式单一真源（按路径加载）"]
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
| `scripts/measure_mode.py` | 测量模式单一真源；`loop.py` 用 importlib 按路径加载它，而不是复制一份 |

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
  （`docs/ENGINE.md` §十一）。

---

## 五、数据流：一张卡的产物怎么走

```mermaid
flowchart LR
  N1["runs/loop/*.jsonl<br/>实验记录（权威）"]
  N2["loop.py::write_bench_std<br/>+ caliber stamp"]
  N3["results/bench_std.json<br/>caliber / code / env / window / denominator"]
  N4["scripts/compare_bench.py<br/>任一不符 → NOT_COMPARABLE"]
  N5["op-atlas/cards/*.yaml<br/>last_verdict.comparison"]
  N6["scripts/scorecard.py<br/>D/C/Q 三维"]
  N7["scripts/opbench_progress.py<br/>三臂进度（只读）"]
  N8["scripts/card_doctor.py<br/>卡片可复核性体检"]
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
  同一动作顺手写的**跨卡索引**（`docs/ENGINE.md` §二）。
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
| 1 | 实验只经 `loop.py run`，不直接调 `bench/ab.py` | `engine/guard.py::guard_no_bench` 拦截；`loop.py` 是唯一跑 bench 的地方 | `CLAUDE.md`；`docs/HOW-TO-USE.md` §8.3 |
| 2 | 任何「快了多少」必须同批 base + 可 claim 的 `measure_mode`（`CLAUDE.md` 默认写 `event_isolated`；代码另接受与 opbench 同协议的 `event_batched`） | `caliber.py` 记 mode；`measure_mode.claimable` 拒绝 `back_to_back` | `CLAUDE.md`；`scripts/measure_mode.py` |
| 3 | 新卡登记用 `scripts/card_sync.py`，不许手工补 5 处 | `--check` + CI；5 处 = 卡片 / registry.json / INDEX.md / ops/SKILL.md / gaps.md | `CLAUDE.md`；`scripts/card_sync.py` 文件头 |
| 4 | 「做出东西」需三条同时成立：显著 + 口径 + 精度；相对基线 `ratio < 0.95` | `loop.py` 记录 `significant/measure_mode/acc_ok`；卡片 `last_verdict.comparison.ratio` | `CLAUDE.md` 判定表；`docs/OPBENCH-USAGE.md` §三 |
| 5 | `runs/loop/*.jsonl` 权威，`memory/ledger.jsonl` 只是索引 | `loop.py::append_record` 写流水，顺手镜像一条索引 | `docs/ENGINE.md` §二 |
| 6 | 引擎不含算子知识；`data/` 不含代码；`skill/` 不 import engine | 契约测试 + 目录规则 | `docs/ENGINE.md` §一 |
| 7 | `measure_mode` 是独立前置门，不能折进显著性检验 | `judge()` 只判噪声（MAD），判不了偏差；`measure_mode` 单独拦 | `scripts/measure_mode.py` 文件头 |
| 8 | 缺五元组 = 不可比较 = 拒收 | `caliber.py` 只认指纹；`compare_bench.py` 非零退出 | `engine/caliber.py`；`scripts/compare_bench.py` |
| 9 | `claim` 五项：口径可 claim / 可复现 / 实现可定位 / 环境已冻结 / 有精度证据 | `loop.py::CLAIM_CHECKS`，任一项 FAIL 即 FAIL | `engine/loop.py` §claim |
| 10 | 完成判定由外部命令裁决，不由模型口述 | `done_when` 返回 0 才允许 `adopted`；否则 rc=2 | `Plugins/ops/skills/op-optimize/SKILL.md` §七；`loop.py::cmd_verify` |
| 11 | judge 生成/校准失败必须 fail-closed | `judge.py` 生成不出 → `rc=2`，且不写 `tolerance.json` | `engine/judge.py` 文件头；`engine/JUDGE-CONTRACT.md` |
| 12 | `run` 永不拒绝，`claim` 才拦 | 约束面是断言面：探索实验可跑，但没过的记录不能升级成结论 | `loop.py::claim_gate` 注释 |
| 13 | 索引必须与真相源一致 | `op-atlas/validate.py` E1–E8；CI 里 `sync_index.py --check` + `gen_gaps.py --check` | `docs/ENGINE.md`；`.github/workflows/ci.yml` |
| 14 | 端到端链路必须串跑，不能只验单层 | `scripts/smoke_e2e.py` 六步：候选 → 出数 → 主仓 ledger → 证据 → claim → 计分器；CI 的 DCU runner 跑它 | `scripts/smoke_e2e.py` 文件头；`.github/workflows/ci.yml` |

---

## 八、扩展阅读

| 想知道 | 去哪 |
|---|---|
| 哪些代码属于引擎、谁可以依赖谁 | `docs/ENGINE.md` |
| 按「我要干什么」找文件 | `docs/CODE_MAP.md` |
| 完整用法、三种驱动方式、常见坑 | `docs/HOW-TO-USE.md` |
| 交给评测方怎么测 | `docs/OPBENCH-USAGE.md` |
| 技术债 D1–D11 | `docs/DEBT.md` |
| 历史决策 | `updates/engineering-iteration/roadmap-history/` |


---

# 附录 A · 2026-12-02 更新：完整资产清单、暴露面、与 hygon 流程对照

> 本节由 2026-12-02 的代码盘点加入。**数据全部来自逐文件读 docstring**，
> 不是从设计文档推的（当天因此误判过 6 次）。
>
> 前三节（§一~§八）保持原样，它们描述的是**设计意图与主链**；
> 本节补的是**实际资产规模**和**一个此前没人量化的问题：暴露面**。

## A.1 引擎模块全清单（24 个，§3.1 只列了 11 个）

| 模块 | 职责 | §3.1 有吗 |
|---|---|---|
| `loop.py` | 队列 → 单实验 → 机器判定 → 落盘；唯一跑 bench 的地方 | ✅ |
| `caliber.py` | 五元组指纹 | ✅ |
| `judge.py` | 可执行判据 + 冻结容差 | ✅ |
| `contract.py` | IterationRecord / Backend 协议 / 噪声策略 | ✅ |
| `ledger.py` | 候选计划、判死/停滞流水、overlay、replan | ✅ |
| `nextstep.py` | 「下一步」唯一策略实现 | ✅ |
| `backends.py` | 四类 backend + RealBackend 门面 | ✅ |
| `orchestrator.py` | 迭代控制流 + CLI | ✅ |
| `iterate.py` | 工作流反转 driver | ✅ |
| `guard.py` | 命令级守卫：测量只能走 loop.py run | ✅ |
| `driver.py` | 兼容 shim（已迁到 orchestrator） | ✅ |
| **`ablate.py`** | **消融流水线（只编排不判定）** | ❌ 漏 |
| **`card.py`** | **读卡的唯一入口（格式归一化）** | ❌ 漏 |
| **`floor.py`** | **地板：能优化多少只由这一处算** | ❌ 漏 |
| **`propose.py`** | **信号 → 候选（拟做）** | ❌ 漏 |
| **`signals.py`** | **采信号（判断需要哪些事实）** | ❌ 漏 |
| **`task_split.py`** | **把候选拆成 20 分钟能做完的事** | ❌ 漏 |
| **`prompt.py`** | **给 agent 的 prompt 填上下文** | ❌ 漏 |
| **`cli.py`** | **explore / floor 的薄 CLI** | ❌ 漏 |
| **`_loader.py`** | **按路径加载模块的唯一实现** | ❌ 漏 |
| `__init__.py` | 包说明 | — |

**漏了 13 个。** 其中 `floor.py` / `propose.py` / `signals.py` / `task_split.py`
恰恰是「分析→方向」那条链的核心，之前没进架构图。

## A.2 脚本全清单（70 个，按七族）

| 族 | 脚本（数量） |
|---|---|
| **① 测量**（12） | `measure_mode` `opbench` `segment_profile` `efficiency` `geomean` `compare_bench` `results_schema` `probe_stream` `probe_pattern` `pmc` `pmc_probe` `caliber_stamp` |
| **② 模型预测**（7） | `design_space` `lang_select` `kernel_scaffold` `variant_forge` `forge_step` `floor` `derive`(in op-roofline) |
| **③ 归因诊断**（5） | `isa_probe` `minimal_repro` `recall` `distill_knowledge` `ablate` |
| **④ 评估评分**（8） | `depth` `scorecard` `evalrate` `skill_eval` `run_evals` `rank_impls` `self_iteration` `opbench_progress` |
| **⑤ 门禁守卫**（17） | `check_means` `check_expect` `check_diagnosis` `check_closed_loop` `check_semantics` `check_transform` `check_curriculum` `check_s_direction` `check_schema_fields` `check_card_semantics` `opverify` `opcheck` `opmanifest` `opgate_checks` `gpu_guard` `par_check` `guard` |
| **⑥ 卡与吸纳**（10） | `op_bootstrap` `card_sync` `card_spec_check` `gen_card_index` `gen_gaps` `gen_code_map` `inbox` `ingest` `ingest_check` `review_apply` |
| **⑦ 探针/杂**（10） | `tool_probe` `env_probe` `gen_tool_registry` `json_schema_mini` `template_render` `doc_cmd_check` `send_report` `state` `smoke_e2e` `fmla_patch` |
| **编排器**（6，见 A.4） | `advance` `coordinate` `self_evolve` + `engine/orchestrator` `engine/iterate` `engine/driver` |

## A.3 ★ 暴露面：70 个脚本，被测 agent 只被告知 2 个

`toolkit-opbench/harness/arms/c.py` 是 C 臂（挂本插件）的 `.claude` + `CLAUDE.md` 生成器。
在它里面 grep `scripts/*.py`，只命中两个：

```
scripts/advance.py       ← 出现 1 次，位置在「队列空了怎么办」那一段
scripts/op_bootstrap.py  ← 出现 1 次
```

**其余 68 个脚本 0 次提及**，包括：

| 未暴露 | 它本该解决什么 |
|---|---|
| `coordinate.py` | **专治「agent 自己当协调者」**（见 A.5）|
| `self_iteration.py` | 六步链路（定位→天花板→归因→选刀→实验→收敛）评分 |
| `self_evolve.py` | 赢家封存为下一代基线 |
| `design_space.py` | 枚举 tile 配置并预测哪个好 |
| `variant_forge.py` / `forge_step.py` | 把候选变成可测的源码 |
| `ablate.py` | 消融归因 |
| `check_means.py` | 手工候选必须先写清成本账 |
| `isa_probe.py` | 让 agent 自己看汇编 |
| `segment_profile.py` | 按 kernel 拆段 + 量段间空隙 |

**→ 这是本次盘点最重要的数字：暴露率 2/83 = 2.4%。**

> **2026-12-02 18:29 更新**：`scripts/` 实测已 83 个（原写 70）。
> 且 A-1/A-2 的「0 处提及」**已部分过期** —— `loop.py:1987`（cmd_next）与
> `2064/2070`（cmd_status）已在打印 `advance.py` 命令（`4bde7ac`，12-02 16:31）。
> 见下表 A-1 的「现状」列。

### 后果（实测）

- C 臂跑完 `loop.py status`（看到「待做 7 / 共记录 0」）就走了，转头自己写 bench
- opt 子 agent 手写 7 个脚本、跑十几组实验，全程没用引擎
- 两者都没有产出可 claim 的记录

## A.4 架构债：6 个编排器并存

| 编排器 | 定位 |
|---|---|
| `scripts/advance.py`（879 行）| 「多轮编排的**唯一入口**」plan→gate→批量run→replan→stop |
| `scripts/coordinate.py` | 「运行时协调者：由它决定跑什么，agent 只负责实现」|
| `scripts/self_evolve.py` | 「把赢家封存成下一代基线，再打一轮」|
| `engine/orchestrator.py` | 「迭代 driver：控制流 + CLI」|
| `engine/iterate.py` | 「工作流反转 driver」|
| `engine/driver.py` | 兼容 shim |

**六个都在做「编排」这件事，没有一个被明确指定为唯一主入口并被暴露。**
这是 C 臂「自己当协调者」的结构性原因之一——**连引擎自己都没定谁说了算**。

## A.5 一个历史证据：同一个问题 4 天前就被诊断过

`scripts/coordinate.py` 的 docstring（2026-11-28）：

> 「我们一直假设『把 loop.py 写进 CLAUDE.md + 加一条 hook，agent 就会用』。
> 实测相反：C 臂收到的是『本插件强制』+ 五条硬规则，它照做的是——
> #2 Build GPU-event benchmark with L2 flush
> #3 Run measurement and write bench_std.json ← **自己出数**
> #4 Run loop.py on the card ← **引擎在最后，打卡**
> 也就是说 **agent 自己当了协调者**：它建任务清单、自己排序、把引擎排到第四位。」

**2026-12-02 的 C 臂做的一模一样。**

**差别是：11-28 写了 `coordinate.py` 来修，但它没被暴露给 arm（0 次提及）。**

→ **问题不在"没想到"，在"想到了但没接上"。**

## A.6 与 hygon-hip-kernel-optimizer 的流程对照

### hygon 的流程（`README.hygon-hip-kernel-optimizer.md` §工作原理，Mermaid 源图简写）

```
需求+真实调用链
   ↓
读取历史经验（核对适用条件与原件）
   ↓
有可运行基线及 HCU 环境? ──缺基线──► 建保守 HIP 基线 ──┐
   │                                 环境不可用 ──► 静态准备+记录阻塞（不声称硬件验证）
   ▼ 具备条件
冻结 reference / baseline / benchmark / 矩阵，跑基线正确性+稳定计时
   ↓ 通过
核对热点 + 采集（遇瓶颈必须采集 XProf/hipprof）
   ↓
按难度/复杂度/收益空间选择分析：上限评估 / 融合分析 / 汇编流水（可单项或联动）
   ↓
汇成可证伪假设与下一项实验
   ↓
按证据选实现层次：局部调参(1-3 方法) / 结构实验 / 汇编实现
   ↓
串行测试候选（正确性、多规模回退、稳定计时）
   ↓ 有合格候选
选 champion → 与当前 best 做**四轮交替独立确认**
   ↓
采集 champion + 对比前后原件 + ISA/消融/机制复核
   ↓ 正确且配对确认通过?
晋级 best → 报告 + 经验留存（实测事实/条件/反例/未决路线）
```

### 逐阶段对照

| 阶段 | hygon | 我们 | 差距 |
|---|---|---|---|
| 环境门 | `hardware_gate`（建 ctx + 找 ncu，3 次失败即停）| `env_probe` / `gpu_guard` | ✅ 有 |
| 经验复用 | `experience.md` 四问（测到什么 / 什么条件 / 怎么复查 / 下次怎么用）| `knowledge/best_known.json` 只有 ms | **缺四问** |
| 基线冻结 | "冻结 reference/baseline/benchmark/矩阵；**benchmark 改动也要重测基线**" | `retest-base`（12-02 刚做）| ⚠️ 半有 |
| **分析前必须先测量** | **ncu_gate 通过后才 `makedirs(itervN)`** | 无 | **缺** |
| 采集是必选 | "**遇到瓶颈时用性能分析工具是必选步骤**，不能只靠扫 tile/读源码/ISA grep" | `pmc_probe` 有，未接成门 | **缺接线** |
| **不许扫参饱和当极限** | 明文"**不能把扫参饱和直接当作硬件极限**" | 我们 12-02 差点犯这个错 | **缺硬规则** |
| 分析结构化 | `analysis.md` 五段式（输入+kernel → 观察及原件 → **候选修改** → 预期变化 → **推翻假设的结果**）| `check_diagnosis` 有四字段 | ⚠️ 半有，未接 |
| 方法结构化 | `methods.json`（ID/改什么/为何有效/预期证据/精确目标证据/跳过理由 + retry_reason）| `candidates.yaml` 有 `methods:` schema，**0 张卡用** | **缺数据** |
| 空槽预建 | `branches/b1..bK` 先建好 | 无 | **缺** |
| **K 分支选冠军** | `branch_explore.py` 串行跑 + 选 champion + 非冠军进 frontier | **`advance.py` 已实现**（批量 top-K + base 只测一次）| ✅ **有** |
| **四轮 ABBA 配对** | `paired_measurement.py`，四轮全过才 improved | 只有 `_significant` 3×MAD 单次 | **缺** |
| 消融归因 | `ablate.py` | `scripts/ablate.py` + `engine/ablate.py` | ✅ 有 |
| ISA 验证 | `sass_check.py`（**符号唯一匹配，匹配不到不许扫整文件**）| `isa_probe.py`（整文件扫）| ⚠️ 缺符号作用域 |
| 三方法分类 | `effective` / `ineffective` / `implementation_failed`（SASS ✓/✗ + attribution >/≤ noise）| 只有 `INCONCLUSIVE` | **缺** |
| 终止语义 | 缺产物 → 终止整个 run（**这条我们不抄**）| 记 blocked 继续 | ✅ **我们更好** |
| 交付前诚实 | "未跑项目测试/race/硬件验证明确列出"；"流程闭合 ≠ 项目验收" | 无强制 | **缺** |

## A.7 欠缺清单（按性质分三类）

### A 类 · 能力有但**不可见**（最高 ROI，改文案即可）

| # | 能力 | 现状 | 修法 |
|---|---|---|---|
| A-1 | 多轮编排 `advance.py` | ✅ **已暴露（文案层）**：`cmd_next`/`cmd_status` 已在打印命令（`4bde7ac`）| 剩「代码级入口未接」→ 接成 `loop.py advance` 子命令 |
| A-2 | 协调者 `coordinate.py` | **0 处提及**；**设计已由 `nextstep.py` 扩 12 类取代**（见 `ARCH-COORDINATOR.md`）| 不暴露独立 CLI，标 deprecated |
| A-3 | 17 门禁 + 12 测量 + 8 评分器 | 0 处提及 | `engine/toolbox.py` 按状态暴露 3-5 条 |

### B 类 · 能力**真缺**

| # | 缺什么 | 为什么重要 |
|---|---|---|
| B-1 | **四轮 ABBA 配对测量** | 只有单次 3×MAD；12-02 已证明单次口径会被 host 间隙骗（4MB clone 量成 35.2µs，真实 9.3µs）|
| B-2 | **`layer` / `ceiling` 字段** | 无法量化"为什么只能跑 89.7 TF"（opt 自己手推了 "1 CTA/CU 下 ~90 TF" 却没进模型）|
| B-3 | **implementations registry** | 不知道去哪学结构（hbird/DeepGEMM/lightop 的六字段无人登记）|
| B-4 | **ISA 符号作用域** | `isa_probe` 整文件扫，会把别的 kernel 指令算进来 |
| B-5 | **experience 四问** | `best_known.json` 只有 ms，没有"什么条件下有效/失效/重开条件" |
| B-6 | **分析前必须先测量的门** | 我们可以先写分析后测量，hygon 强制反过来 |
| B-7 | **三方法分类** | 只有 `INCONCLUSIVE`，无法区分"没效果"和"实现失败" |

### C 类 · 架构债

| # | 债 | 表现 |
|---|---|---|
| C-1 | **6 个编排器并存** | 连引擎自己都没定谁说了算 |
| C-2 | **两个入口视角不一致** | `loop.py status` 单轮视角 / `advance.py` 多轮视角，互不提及 |
| C-3 | **`methods` schema 有但 0 卡用** | 写了没人用，等于没有 |

## A.8 优化点（按 ROI 排序）

| 优先级 | 做什么 | 预期效果 |
|---|---|---|
| **P0** | `status` 第一屏暴露 `advance.py` + `engine/toolbox.py` | 暴露率 2/83 → 12/83（`c58ec5b` 已部分兑现：toolbox 12 条）|
| **P0** | `engine/paired.py`（四轮 ABBA）| 测准能力从"单次"到"配对" |
| **P0** | 口径硬规则（小 kernel 禁 `event_isolated` / JIT artifact 检测）| 12-02 已证明口径会骗出错误结论 |
| P1 | `layer`/`ceiling`（模型层）+ registry（参照层）| 分析与参照补上 |
| P1 | ISA 符号作用域 + experience 四问 | 质量 |
| P1 | 分析前必须先测量的门 | 对齐 hygon |
| P2 | 编排器收敛 6 → 1 主 + 5 标注 deprecated | 消除架构歧义 |
| P2 | moe 卡补一份 `methods:` 段作样例 | 让 schema 活起来 |

## A.9 一句话

> 我们不是缺引擎。引擎有 **24 个模块 + 83 个脚本 + 20+ 检查器**，
> 但把说明书只交给了使用者的 **2.4%**（`c58ec5b` 后升到约 14%）。
>
> 而 4 天前就有人（`coordinate.py` 的作者）诊断出同一件事并写了修法，
> 修法没接上，于是 12-02 又踩一遍。
>
> **本轮的真正任务不是"建能力"，是"把已有能力接到唯一的那个入口上"。**

## A.10 引擎可信性契约：base 由引擎定、交付物 impl fail-closed（2026-12-02 修）

> 起因：`updates/handoff/ASSESSMENT-AUTONOMOUS-OPT-2026-12-02.md` 记的两个真跑漏洞
> ——① base 由 agent 选造成「假胜利」；② 交付物 `impl` 字段不校验造成 harness
> 判 `impl 文件不存在`、整轮交付物作废。它们决定「引擎说的话可不可信」。

### A.10.1 `loop.py run` 的 base 怎么定

| 优先级 | 来源 | `base_provenance` | 判定 |
|---|---|---|---|
| 1 | `--base-impl <变体>`（agent **显式**覆盖）| `agent-override` | base 不是该 shape 的当前最强 → `ACCEPTED_VS_TASK_BASELINE` |
| 2 | `runs/loop/base.json`（引擎上一轮 claim PASS 后晋升）| `promoted-base` | 按引擎记录的当前最强处理 |
| 3 | `<卡>/knowledge/best_known.json` 的 `best[<shape>].variant` | `best-known` | 正常 `ACCEPTED_*` |
| 4 | 卡声明的 `defaults.base`（题目基线）| `task-baseline` | `ACCEPTED_*` 一律降级 |

- **按 shape 精确匹配**：本轮测哪些档从卡 `bench_args` 的 `--shapes`/`--shape` 读；
  只认 `best[<同一 shape>]`，绝不拿 pub-2048 的数当 pub-4096 的分母
  （hygon：Shapes are never silently resized）。knowledge 有可采纳最好成绩、但本轮
  档位一个都对不上 → `BaseContractError` 拒绝跑，不静默换形状。
- 某档 `ms: null`（未测）或多档最强不是同一实现 → 该档不能声称「打赢当前最强」：
  记录 `base_is_best=false`，判定降级、**不晋升**。
- 账本每轮留痕：`base_variant / base_provenance / base_is_best / base_known_best /
  base_provenance_source / base_source_sha256 / base_source_frozen`。
- knowledge 记了 `impl_sha256` 时核对卡内实现文件；不一致 → `base_source_frozen=false`
  + 「start a new run and remeasure baseline」（借鉴 hygon 的 setup 时冻结）。

真跑证据（2026-12-02，真卡 `op-moe-layer-l1`，GPU6）：

- 不传 `--base-impl`：`base：impl-a（provenance=best-known）`，实际调用被改成
  `--base impl-a`，实测 `base_ms=0.18376`（knowledge 记 0.1824），
  `base_known_best={variant: impl-a, ms: 0.1824}`、`base_source_frozen=true`。
- 传 `--base-impl lightop-1000-128`：候选 impl-a 快 68.2%，原判
  `ACCEPTED_NO_NUMERICS` → 降级 `ACCEPTED_VS_TASK_BASELINE`（`decision_original`
  留痕），且**不写 base.json**（降级判定不晋升）。

### A.10.2 交付物 `impl` 契约（`write_bench_std`，fail-closed）

格式 `<路径>.py:<入口>`（可带 `— 一句话说明`，与 opbench harness 的
`.split("—")[0]` 同口径）。写盘前过三关，任一不过 → `ImplContractError`，
**不写交付物**（已存在的旧文件也不覆盖）：

1. **格式**：`path.py:entry`（entry 允许 `Class.method` 点分属性）；
2. **路径真实存在**：绝对路径 / cwd / 卡根 / 仓库根依次解析到真实 `.py`；
3. **入口真实存在**：ast 解析该文件的顶层函数 / 类属性（不 import ——
   校验发生在测量后，import 带 CUDA/Triton 顶层代码的实现会真的初始化设备）。

`bench_std.json` 额外写 `impl_verified: {path, entry, sha256}` 供追溯。
不传 `--impl-str` 时回落到卡声明的 `defaults.impl` 或 `_common.py:get_runner`，
**同样过三关** —— 引擎自己编的默认值也必须可解析。

真跑证据：旧默认值
`op-moe-layer-l1/bench/ab.py:_measure  —  变体 impl-b（...）`（路径前缀是卡名）
从任何位置都解析不到 → harness 判 `accuracy.ok=false / impl 文件不存在`。
新实现下同类输入直接抛错、不落盘；变异验证（删掉校验）→ 6 条测试红、还原后 12 条绿。
