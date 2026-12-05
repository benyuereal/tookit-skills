# P3-B · skills 目录收敛方案（26 → 3 知识域 + 卡数据化）

> **轨道**：P3-B（设计文档 + 安全去重；不搬被引用文件、不删卡数据）
> **仓库基线**：`227e397`（2026-12-06 04:17，`docs(design): P2 验收报告…`）；工作树干净
> **取数口径**：`git ls-tree` / `git grep` / `wc -l` 静态统计；不含未跟踪的 `runs/`（`.gitignore` 第 5 行 `**/runs/`）
> **证据自证**：本轮只新增本文件 + `updates/handoff/P3-B-NOTES.md`，无删改（见 NOTES §4 的 `git status`）
> **关联设计**：`docs/design/2026-12-06-pipeline-blackboard-design.md` §9/§10/§11（3 知识域、卡不再有 SKILL.md、md ≤40 / ≤4k 行）
> **前置文档**：`updates/handoff/archive/2026-12/CLEANUP-INVENTORY-2026-12-02.md`（去重/死代码盘点，本轮不推翻它的结论）

---

## 0. 结论先行（TL;DR）

1. **26 个目录 = 17 张算子卡 + 9 个支撑 skill**，共 **425 个 tracked 文件 / 2,435.6 KB / 120 个 md / 10,500 行**（任务书写的「125 md」是旧快照；设计文档写的 126 也不等于当前实测，见 §1.1 的漂移说明）。其中卡内 `runs/`（约 24 MB）未入 git，不计入以上数字。
2. **目标结构：`skills/` 只留 3 个知识域** —— `auto-iteration`（保留，吸收 contract/bench/gate/stack-design/source-patch）、`hip-kernel`（新建，吸收 op-hip-compile + 外部 CUDA→HIP 移植 skill）、`perf-roofline`（新建，吸收 op-roofline + op-profiling）；**17 张卡只留题面数据目录，删除 17 个 SKILL.md + 17 个 INDEX.md**；卡数据目录不计入「skills 目录数」。
3. **card=数据、skill=知识、engine=契约**：卡片删除 SKILL.md 后仍有 5 处登记（atlas 卡 / registry / INDEX / ops/SKILL.md / gaps）与 1158 处仓内路径引用需要同步；**本方案只出施工单，不在本轮删任何文件**。
4. **体积目标**：md **120 → ≤40**（其中 14 个 `ledger.md` 属数据台账，P3.3 随 evidence 迁 `state/`；知识 md **77 → 24**）、md 行数 **10,500 → P3.2 ≤4,700 / P3.3 ≤4,000**（差在 ledger 迁出）、`skills/` 计入目录 **26 → 3**、带 SKILL.md 的目录 **26 → 3**、文件数 **425 → ≤360**。
5. **最大风险不是仓库内，而是仓外 harness**：`bench/hw/constants.py` 硬编码 `/workspace/toolkit_skills/Plugins/ops/skills/op-roofline/constants.yaml`；C 臂 `shutil.copytree(SKILL_ROOT)` + `verify.py` 的 `**/skills/*/_common.py` glob + `<卡>/runs/loop/*.jsonl` 证据判据，都假设「卡在 `skills/op-*`」。**结论：P3.2 不重命名/不搬迁 op-roofline 的数据与卡片目录，只合并文档层**（详见 §9 R1）。
6. **安全去重扫描结果：0 个可安全删除对象，本轮 0 个删除 commit。** 5 组字节重复全部是运行时/证据/契约必需的副本（§10）；9 个「零引用」文件全部是证据、模板或被约定加载的数据。**不建议为凑 commit 删任何知识/证据文件。**

---

## 1. 盘点口径与基线

### 1.1 数字口径（以及为什么和任务书的 125 不一致）

| 口径 | 数值 | 命令 |
|---|---|---|
| `skills/` 下 skill 目录 | **26**（17 卡 + 9 支撑） | `ls -d Plugins/ops/skills/*/ \| wc -l` |
| tracked 文件（`skills/`） | **425** | `git ls-files Plugins/ops/skills \| wc -l` |
| tracked 文件总字节 | **2,435.6 KB** | `git ls-files -s Plugins/ops/skills` + `du` 口径见附录 A |
| md 文件 | **120** | `git ls-files 'Plugins/ops/skills/**/*.md' \| wc -l` |
| md 总行数 | **10,500** | `git ls-files 'Plugins/ops/skills/**/*.md' \| xargs wc -l \| tail -1` |
| SKILL.md 行数 | 26 个 / **2,572 行** | 逐目录 `wc -l */SKILL.md` |
| INDEX.md（生成物） | 26 个 / **362 行** | `cat Plugins/ops/skills/*/INDEX.md \| wc -l` |
| `ledger.md`（数据台账） | 14 个 / **1,498 行** | `wc -l Plugins/ops/skills/*/ledger.md` |
| 分解：`120 = 26 SKILL + 26 INDEX + 14 ledger + 3 report + 10 卡知识 + 41 支撑 refs/cases` | — | 附录 A.1 |
| 知识 md（SKILL + refs/cases + 卡知识，不含 INDEX/ledger/report） | **77** 个 | 120 − 26 INDEX − 14 ledger − 3 report |

**md 数量漂移**：设计文档（`e00f712`）写「126 md」；任务书写「125 md」；**`227e397` 实测 tracked md = 120**。同一批 commit 里 `skills/` 只删过 1 个 md（`op-moe-layer-l1/kernels/reference/hbird-gemm/NOTICE.md`，P0-C 把它搬去 `docs/reference/hbird-gemm/`），且**新增 0 个**。差异来自旧快照把未跟踪/已忽略文件也数进去了（`runs/` 下还有历史 md）。**本方案以 120 为基线，目标仍按 ≤40**（更严），并在 §8 给可复测命令。

### 1.2 26 个目录总表（含引用方计数）

- 「引用方」= 该目录名出现在**该目录之外**的仓内文件数（`git grep -F <目录名>`），按区域分列。
- `eng` = `Plugins/ops/engine/`；`hook` = `Plugins/ops/hooks/`；`scr` = `scripts/`；`test` = `Plugins/ops/tests/`；`doc` = `docs/`；`reg` = 登记/索引面（`Plugins/ops/SKILL.md` + `op-atlas/` + `Plugins/ops/references/` + `data/` + `memory/`）。
- harness 引用见 §4.3（仓外，本机镜像，未计入上表）。

**支撑 skill（9）**

| 目录 | 文件 | KB | md 数/行 | SKILL 行 | eng/hook/scr/test/doc/reg 引用 |
|---|---:|---:|---:|---:|---|
| `auto-iteration` | 72 | 459.8 | 24/3558 | 235 | 6/2/16/19/19/23 |
| `op-contract` | 3 | 15.1 | 2/214 | 201 | 0/0/1/2/2/2 |
| `op-bench` | 5 | 22.2 | 4/336 | 136 | 2/0/4/1/3/1 |
| `op-gate` | 4 | 41.2 | 3/395 | 219 | 3/0/1/4/2/3 |
| `op-hip-compile` | 7 | 38.3 | 4/449 | 135 | 3/0/8/3/6/3 |
| `op-profiling` | 9 | 50.6 | 7/493 | 173 | 0/0/7/1/5/4 |
| `op-roofline` | 26 | 362.6 | 6/595 | 106 | **8/1/16/13/13/60** |
| `op-source-patch` | 13 | 40.8 | 5/264 | 167 | 0/0/0/0/1/1 |
| `op-stack-design` | 4 | 35.9 | 4/344 | 74 | 0/0/0/1/0/3 |
| **小计** | **143** | **1,066.5** | **59/6,648** | **1,446** | — |

**算子卡（17）**

| 目录 | 文件 | KB | md 数/行 | SKILL 行 | eng/hook/scr/test/doc/reg 引用 | 卡内额外 md（会被迁走的知识） |
|---|---:|---:|---:|---:|---|---|
| `op-flash-mla` | 29 | 469.0 | 7/785 | 198 | 8/2/3/10/3/3 | `dev/COMPILE.md`、`references/MQA-HANDOFF.md`、`references/fp8-kv-direct-read.md`、`report.md` |
| `op-moe-layer-l1` | 40 | 214.7 | 9/612 | 60 | 10/1/14/38/14/7 | `kernels/{COMPILE-FAQ,GEMM1-HIP-PLAN,PORTING-SPEC,QUICKSTART,README}.md`、`knowledge/brief.md` |
| `op-moe-w8a8` | 14 | 46.1 | 3/207 | 84 | 1/0/1/2/4/5 | `references/failure-modes.yaml`（yaml，随卡留） |
| `op-gemm-fp8` | 19 | 71.2 | 3/236 | 93 | 1/0/2/1/4/4 | — |
| `op-moe-topk-gating` | 15 | 57.3 | 3/171 | 106 | 1/0/3/2/2/3 | — |
| `op-moe-align-permute` | 12 | 31.2 | 3/141 | 81 | 0/0/0/0/2/3 | — |
| `op-rmsnorm-fused` | 22 | 92.8 | 3/409 | 82 | 2/0/6/8/5/4 | — |
| `op-fused-add-rmsnorm` | 20 | 60.2 | 3/262 | 96 | 1/1/6/5/3/3 | `reference/sealed/gen1/*`（证据，留） |
| `op-norm-act-swiglu` | 14 | 34.8 | 3/186 | 69 | 0/0/0/0/1/3 | — |
| `op-fusion-rmsnorm-rope` | 10 | 32.4 | 3/106 | 29 | 2/0/0/0/0/2 | — |
| `op-fusion-add-rmsnorm-quant` | 9 | 22.6 | 3/61 | 30 | 2/0/0/0/0/2 | — |
| `op-gemm-bf16` | 13 | 33.3 | 3/128 | 32 | 2/3/1/2/1/3 | — |
| `op-mqa-logits` | 9 | 26.2 | 3/69 | 31 | 2/0/0/1/1/2 | — |
| `op-gated-add` | 8 | 14.2 | 2/44 | 30 | 2/0/1/1/0/3 | — |
| `op-silu-mul` | 18 | 54.6 | 4/145 | 35 | 7/0/1/4/4/3 | `judge/CALIBRATION.md`、`report.md` |
| `op-moe-gating-curated` | 17 | 73.0 | 4/241 | 35 | 0/0/3/2/0/3 | `report.md` |
| `op-moe-layer-l1-opt-nofeed` | 13 | 35.7 | 2/49 | 35 | 1/0/2/2/1/3 | — |
| **小计** | **282** | **1,369.3** | **61/3,852** | **1,126** | — | 27 个 md（含 14 ledger + 3 report） |

> 读法：卡里被**代码引用**最多的是 `op-moe-layer-l1`（tests 38）与 `op-flash-mla`（engine 8）；支撑里 `op-roofline` 是**硬依赖之王**（reg 60 / engine 8 / tests 13），`auto-iteration` 是流程入口（tests 19 / scripts 16）。这两个目录不能「先删后补」，必须走兼容 shim（§9 R9）。

### 1.3 引用面总账（为什么不能大搬目录）

| 事实 | 数值 | 核实 |
|---|---|---|
| 仓内含 `Plugins/ops/skills/` 硬编码路径的行 | **1,158** | `git grep -F "Plugins/ops/skills/" \| wc -l` |
| 其中位于 `skills/` 自身文件内（卡内互引） | 116 | 同上过滤 |
| 仓外主要引用块 | `op-atlas` 276、`updates/` 267、`tests` 114、`memory/ledger.jsonl` 95、`scripts` 81、`lint-baseline.json` 51、`docs` 49、`data` 33、`engine` 27、`hooks` 12 | 同上按文件聚类 |
| 17 张卡的「5 处登记」完整性 | **17/17 全齐**（atlas 卡 + registry + INDEX 行 + ops/SKILL.md 索引 + gaps 生成物） | 见附录 A.4 |
| `data/ops/registry.json` 的卡条目 | 17 条（全部 `path` 指向 `Plugins/ops/skills/op-*`） | `python3 -c` 见附录 A.4 |

**推论**：卡「删除 SKILL.md」是文档层删除，不触路径；卡「搬出 `skills/`」是引擎/harness/测试/atlas/registry 的联合迁移（≥250 处路径），**不属于 P3.2**，P3.3 再评估（§11 Q3）。

### 1.4 卡数据构成（P3.2 不动的部分）

每张卡的数据骨架一致：`contract.yaml`（机器契约）+ `shapes.yaml`（档位）+ `candidates.yaml` + `_common.py`（adapter）+ `bench/ab.py`（A/B，**引擎 fail-closed 要求必须有**：`engine/loop.py:5052-5054`）+ 可选 `baselines/`、`kernels/`、`variants/`、`knowledge/`、`results/`、`roofline.json`、`ledger.md`、`evals/`、`tests/`、`judge/`、`dev/`、`reproduce.sh`、`trace_budget.py`。

- 17 张卡均有 `contract.yaml` + `shapes.yaml` + `_common.py` + `bench/ab.py`；13 张有 `candidates.yaml`（其余 4 张未进闭环：`op-moe-align-permute` 无 candidates）。
- `knowledge/`：4 张（`op-flash-mla`、`op-moe-layer-l1`、`op-moe-layer-l1-opt-nofeed`、`op-silu-mul`）有 `best_known.json`；这是 task-6「知识/证据分离」的产物，**绝不能被 skills 合并带走**。
- `runs/` 全部未跟踪（`.gitignore:5 **/runs/`），跨轮状态，**P3 的读写路径迁移需引擎先支持 `state/`**（`docs/design/2026-12-06-pipeline-blackboard-design.md` §4.1/§11）。

---

## 2. 目标结构（26 → 3 + 卡数据）

```
Plugins/ops/
├── skills/
│   ├── auto-iteration/        # ① 流程/口径/证据/门禁/选型（唯一入口，SKILL.md ≤120 行）
│   │   ├── SKILL.md
│   │   ├── references/        # ≤14 个 md；吸收 contract/bench/gate/stack-design/source-patch
│   │   ├── references/implementations/   # STUDY-METHOD + registry.yaml（P1-B 产物，保留）
│   │   ├── cases/             # 11 个 case 的脚本/结果保留；11 个 README 合并为 1 个索引
│   │   └── evals/evals.json
│   ├── hip-kernel/            # ② 新建：手写 HIP 编译调优 + CUDA→HIP 移植（SKILL.md ≤120 行）
│   │   ├── SKILL.md
│   │   ├── references/        # ≤3 个：compile-tuning.md / porting.md / dcu-pitfalls.md
│   │   ├── derive_flags.py    # 从 op-hip-compile 迁入（engine 有引用，路径要保留兼容）
│   │   ├── inspect_so.py      # 同上
│   │   └── evals/evals.json   # 合并来源：op-hip-compile + cuda-to-hip-port + cuda-hip-port
│   ├── perf-roofline/         # ③ 新建：roofline 模型 + PMC/ISA 读数（SKILL.md ≤120 行）
│   │   ├── SKILL.md
│   │   ├── derive.py / constants.yaml / models/ / tools/ / templates.py / results/
│   │   ├── references/        # ≤4 个：rules.md / pipeline.md / counters.md / cards.md
│   │   └── evals/evals.json   # 合并来源：op-roofline + op-profiling
│   ├── op-flash-mla/          # ↓ 17 张卡：只留题面数据（无 SKILL.md / INDEX.md）
│   ├── op-moe-layer-l1/
│   └── …（共 17 个数据目录）
├── op-atlas/                  # 算子的「索引层」，不并入 skills（P3 不动）
├── engine/ hooks/ prompts/    # 契约层（P3-B 不碰）
└── SKILL.md                   # 域入口：改成「3 知识域 + op-atlas」导航（P3.2 与索引门同步改）
```

**关键取舍**（为什么不是「3 个目录装完」）：

- `auto-iteration` 的 `loop.py` 是 **30 行兼容 shim**（`engine/loop.py` 才是真身），被 `hooks/ops_gate.py:59`、`test_loop_uniqueness.py` 与装好的插件布局依赖（`test_ops_gate.py:149`）——**shim 保留**，合并只动文档层。
- `op-roofline` 的 `derive.py` / `models/` / `constants.yaml` 被引擎和 tests 按**路径**读（`engine/constants.py`、`floor.py`、`nextstep.py:1721`、`perf_targets.py:346`、`selfdev.py:121`），并且 **harness 硬编码** `skills/op-roofline/constants.yaml` —— 目录名 `op-roofline` 在 P3.2 **不改**；`perf-roofline` 先作为**知识文档新域**落地（SKILL.md + references），代码留原目录，P3.3 视 harness 改造再迁。
- 同理 `hip-kernel` 新建为知识域，`op-hip-compile` 的两个**可执行工具**（`derive_flags.py`/`inspect_so.py`）在 P3.2 以「原路径 + hip-kernel 引用」并存，避免 engine 的 `constants.py` 取证路径断链。

---

## 3. 映射表（逐目录）

### 3.1 支撑 skill（9 → 3）

| 现目录 | 去向 | 保留（数据/代码/证据） | 迁移（知识文档） | 删除 |
|---|---|---|---|---|
| `auto-iteration` | **保留为主体**（唯一入口） | `loop.py` shim、`INDEX.md`（P3.2 可删，见 §8）、`cases/*` 的脚本+结果、`references/implementations/`、`references/*.yaml`、`evals/` | SKILL.md 235→≤120 行；现有 10 个知识 md 收敛：`loop.md`、`candidates.md`、`failure-taxonomy.md`、`tooling.md`、`implementations/STUDY-METHOD.md`、`structural-rewrite.md`（+吸收 `innovation-catalog.md` 的点子，二选一留一份）、`libraries-bounds.md`、`overlap-admissibility.md`、`charter.md`（70 行，与 CLAUDE.md/AGENTS.md 去重后并入 SKILL） | `cases/*/README.md` 11 个合并为 1 个 `cases/README.md`（1,349 行 → ≤150 行）；`cases/knowledge-audit.md`（审计快照，归 `updates/` 历史） |
| `op-contract` | 并入 `auto-iteration/references/contract.md` | `Plugins/ops/op-atlas/contract.schema.json`（schema 在 atlas，不在 skill 内）；`scripts/opcheck.py` 不动 | SKILL.md 201 行 → contract.md ≤90 行（只留「为什么有契约/最小可用/容差分级/不变量/地板依据」判据，字段表指向 schema） | SKILL.md、INDEX.md、`evals/`（并入 auto-iteration evals） |
| `op-bench` | 并入 `auto-iteration/references/bench.md` | `scripts/opbench.py`、`scripts/pmc*.py` 不动 | SKILL.md 136 行 + `references/judgments.md` 134 行 + `references/launch-bound.md` 52 行 → bench.md ≤130 行；「结论到顶前的口径」案例并入 perf-roofline cards | SKILL.md、INDEX.md、2 个 references、`evals/` |
| `op-gate` | 并入 `auto-iteration/references/gate.md`（判定/回退/留痕）+ 知识卡并入 `perf-roofline/references/cards.md`（口径类） | `scripts/opverify.py`、`scripts/opcheck.py`、`hooks/ops_gate.py` 不动（hook 是唯一 PreToolUse，合并不动代码） | SKILL.md 219 行 → gate.md ≤120 行 + cards 6 张（`references/cards.md` 162 行）按类拆：口径/判定类入 perf-roofline cards，流程类入 gate.md | SKILL.md、INDEX.md、`references/cards.md` 原件（内容迁移后） |
| `op-hip-compile` | **新建** `hip-kernel` 的知识主体 | `derive_flags.py`、`inspect_so.py`（engine 取证路径）、`references/isa-census.md` 内容 | SKILL.md 135 行 + `references/build-recipes.md` 142 行 + `isa-census.md` 158 行 → `hip-kernel/references/compile-tuning.md` ≤200 行 | SKILL.md、INDEX.md、evals（并入新 evals） |
| `op-profiling` | 并入 `perf-roofline` | `tools/pmc_collect.py`（MCP 工具入口，保留路径）、`scripts/pmc*.py` | SKILL.md 173 行 + `references/counters.md` 117 行 + `attribution.md` 60 行 + `tool-status.md` 25 行 → `perf-roofline/references/counters.md` ≤180 行；`references/cards.md` 88 行 → 并入 perf-roofline cards | SKILL.md、INDEX.md、其余 refs、evals |
| `op-roofline` | **新建** `perf-roofline` 的知识主体；**代码留原目录（P3.2 不改名）** | `derive.py`、`constants.yaml`、`models/*.py`、`tools/*`、`templates.py`、`results/*.json`、`tests/`、`evals/` | SKILL.md 106 行 + `references/rules.md` 123 行 + `pipeline.md` 193 行 + `cards.md` 130 行 → `perf-roofline/references/{rules,pipeline,cards}.md`；`hardware/README.md` 29 行并入 rules 后删 | SKILL.md、INDEX.md、`hardware/README.md`、evals（并入新 evals） |
| `op-source-patch` | 并入 `auto-iteration/references/source-patch.md` + 资产目录 | `cases/mqa-fp8-persistent/*`（配方证据）、`references/engine-recipes.yaml`（引擎级配方，被 ops/SKILL.md §5.1 指为唯一权威）、`templates/patch-template.diff` | SKILL.md 167 行 + `references/checklist.md` 14 行 → source-patch.md ≤80 行 | SKILL.md、INDEX.md、`references/sources-template.md`（8 行，并入 source-patch.md）、evals |
| `op-stack-design` | 并入 `auto-iteration/references/stack-design.md` | `references/libraries.md` 139 行、`pipeline-laws.md` 118 行作为该 reference 的两节（或拆 2 文件） | SKILL.md 74 行 → 只留四步法与判据（≤40 行），正文并入两个 references | SKILL.md、INDEX.md、evals |

> 归并后「支撑 skill」= `auto-iteration` + `hip-kernel` + `perf-roofline`，**SKILL.md 合计 3 个 / ≤360 行**。计数：9 个旧支撑 SKILL.md 中保留 1 个（`auto-iteration`，重写压缩）、删除 8 个（`op-contract/op-bench/op-gate/op-hip-compile/op-profiling/op-roofline/op-source-patch/op-stack-design`）、新建 2 个（`hip-kernel`/`perf-roofline`）→ 9 → 3。

### 3.2 决策记录（任务点名要回答的 4 个）

| 问题 | 决策 | 理由（证据） |
|---|---|---|
| `contract`/`bench`/`gate` 是否并入 `auto-iteration`？ | **并入**（references 层，不是 SKILL 正文） | 三者都是「一轮实验前后」的流程知识：contract=写之前定验收对象、bench=怎么量、gate=能不能判通过。设计文档 §10 把 `auto-iteration` 定义为「流程总则、五元组口径、证据期望、门禁语义」——正好覆盖这三者。保留为独立 skill 的代价是 agent 每轮要多加载 3 个 SKILL.md（共 556 行），且三份都在 `ops/SKILL.md §5.1` 被登记为「唯一权威」；合并后由 references 承载细节，SKILL 只留判据。**唯一保留的是代码**（`opcheck/opverify/opbench/ops_gate`）与「唯一权威」语义。 |
| `op-hip-compile` + `cuda-to-hip` 怎么并？ | 新建 `hip-kernel`；`cuda-to-hip` 取 **`Plugins/dcu-operators/skills/dcu-cuda-to-hip-port`**（工程级移植，88 KB/6 md）为主，`dcu-cuda-hip-port`（语法/API 级，24 KB）为补充 | 设计文档 §4.3 明写「`skills/op-hip-compile`、`cuda-to-hip` 外部 skill → 合并进 `skills/hip-kernel`」。仓内实际有**两个**近似同名 skill（`dcu-cuda-hip-port` 与 `dcu-cuda-to-hip-port`，职责分别是「语法/API 级」与「整个 CUDA 工程级」），**这本身是一处知识重复**，合进 `hip-kernel` 的 `porting.md` 时按「先 triage 架构/PTX 特性 → 再 hipify/API 对照」的组织方式合并。外部 skill 目录在 `dcu-operators` 域，删除需该域 owner 决定；P3.2 只做**内容吸收 + 外部目录标 deprecated**。 |
| `op-roofline` + `op-profiling` 怎么并？ | 新建 `perf-roofline` **知识域**，代码仍留在 `skills/op-roofline/`（P3.2） | 见 §2 与 §9 R1：`op-roofline` 的代码/常数被 engine 8 处、tests 13 处、harness 1 处硬依赖；`op-profiling` 的 PMC 知识正好补 `perf-roofline` 的「读数解释」层。**P3.2 只合并文档**，P3.3 待 harness 的 `constants.yaml` 路径改造后再搬代码。 |
| `op-source-patch` / `op-stack-design` 去哪？ | 都进 `auto-iteration/references/` | `op-source-patch` 是 S4 implement 的流程（六步：定位→取源→编译→改→回归→留痕），`op-stack-design` 是 S2 route/select 的选型知识（库画像 + 流水线定律）；都属「流程知识」，符合 `auto-iteration` 定位。`op-source-patch` 的 **`engine-recipes.yaml` 必须保路径**（`ops/SKILL.md §5.1` 唯一权威表 + `reports/` 引用）。 |

---

## 4. 「被谁引用」细节（迁移时必须同步的入口）

### 4.1 仓内硬入口（P3.2 必须一起改）

| 消费方 | 引用示例 | 影响 |
|---|---|---|
| `Plugins/ops/SKILL.md` | §5.2 索引表列全 26 个 skill；§5.1「唯一权威」表点名 `op-gate/op-bench/op-roofline/op-profiling/op-hip-compile/op-source-patch/op-stack-design` | 删除/合并 skill 必须同 commit 改索引；`test_doc_links._case_test_entry_index_lists_every_skill` 会红 |
| `test_doc_links.py` | `SKILLS` glob、`_card_dirs()` = 有 SKILL.md + contract.yaml 的目录、注册三方一致、`ENTRY = skills/auto-iteration` | 卡删 SKILL.md → `_card_dirs()` 变空，**「每张卡已登记」门会静默失效**，必须同时改测试（P3.2 施工项） |
| `scripts/card_sync.py` | `SKILLS / ("op-%s" % f.stem)).is_dir()`（第 77 行） | 卡目录带 `op-` 前缀是**卡_sync 的识别条件**：卡数据目录**名字不能改** |
| `Plugins/ops/tests/test_card_index.py` | `CARD_SKILLS = ("op-gate","op-profiling","op-roofline")` 的知识卡六段校验 | 合并后知识卡 id/索引全变，测试必须迁移到新域 |
| `scripts/check_data_contract.py` | `SKILLS/"auto-iteration"/"references"/"surfaces.yaml"` | auto-iteration 的 refs 文件名/位置要保 |
| `scripts/check_skill_names.py` | `SKILL.md` frontmatter `name` == 目录名 | 新目录 `hip-kernel`/`perf-roofline` 的 frontmatter 必须同名 |
| `engine/constants.py` | `skills/op-roofline/constants.yaml`、`skills/op-hip-compile/inspect_so.py::VGPR_BUDGET` | P3.2 不改这两个路径 |
| `nextstep.py:1721/1838`、`selfdev.py:121`、`floor.py:416`、`perf_targets.py:346` | `op-roofline/models`、`derive.py`、`hw_card.py` | 同上 |
| `hooks/ops_gate.py:59/68` | 提示文案里的 `auto-iteration/loop.py`、`op-roofline/derive.py`、`op-hip-compile/references/...` | 合并后提示要指新文档 |
| `.claude-plugin/marketplace.json` + `CLAUDE.md` + `AGENTS.md` | 路由与入口描述点名 auto-iteration / op-* | 计数与路由表在 P3.2 更新 |

### 4.2 prompts / 模板

`Plugins/ops/prompts/stages/*.md` 与 `Plugins/ops/instrument/prompts/*` 对 26 个 skill 名的引用很少（仅 `op-roofline` 1 处，`instrument/prompts`），合并时**只需改 1 处**；但 `prompts/stages/*.md` 引用的是 `auto-iteration` 流程概念，SKILL 收敛后要复核「stage 提示 vs 3 知识域」措辞一致（P3-C 的 StageSpec 工作会二次触碰）。

### 4.3 harness（仓外 `/workspace/toolkit-opbench`；本机镜像 HEAD `315b1b0`，2026-12-01）

> **口径声明**：任务要求 grep harness，但本轮 `ssh root@10.20.100.15` TCP 超时不可达（见 NOTES §3），改用本机 `~/Documents/hygon/toolkit-opbench` 镜像（`315b1b0`）。harness 近期有改动，**以下引用需在能连远程时复核一次**；但从 P2-D/P1 交接看，这几处是 harness 的稳定契约。

| harness 位置 | 内容 | 对我们合并的影响 |
|---|---|---|
| `bench/hw/constants.py:36` | 硬编码 `/workspace/toolkit_skills/Plugins/ops/skills/op-roofline/constants.yaml` | **op-roofline 目录名/路径不能动**；否则 harness 读不到硬件常数 |
| `harness/arms/c.py:29` | `SKILL_ROOT = "/workspace/toolkit_skills"`；`copytree` ignore `.git/__pycache__/*.pyc/runs/.artifacts` | C 臂整仓拷贝：删改 skills 即改 C 臂知识面 → **必须真臂 A/B 验证**（设计文档 §12「P3 前真臂 A/B」） |
| `harness/verify.py:137` | `glob("<arm>/**/skills/*/_common.py")`，按题面 tag 选卡 | 卡必须在 `skills/*/` 下且保留 `_common.py`；**卡目录不能搬去 `cards/`**（P3.2），否则 C 臂取不到实现 |
| `harness/launch.py:1040` | C 臂交付必须留 `<卡>/runs/loop/*.jsonl` | `runs/` 路径不能变（P3 的 `state/` 迁移需 harness 同步） |
| `harness/launch.py:1015-1035` | 注释：题面不得点名具体算子卡（`tests/test_check.py:392` 禁卡名） | 与合并无关，但说明「卡名」是题面/评分耦合面，改名前要过 harness 测试 |
| `reports/multi-artifacts.json`（377 KB） | 记录每轮 C 臂交付里 26 个 skill 的 SKILL.md/evals 等文件清单 | 合并后旧报告会引用已删文件；新报告需重跑生成 |

**结论**：P3.2 的「文档层合并」不触碰上述 4 个路径（`skills/op-roofline/`、`skills/op-*/_common.py`、`skills/op-*/runs/`、卡目录名），harness 零改动；任何**搬卡**动作（→ `cards/`）必须与 harness 同批改 `verify.py` + `bench/hw/constants.py`，并重跑一轮真臂（attempt 队列）。

---

## 5. 17 张卡：SKILL.md 删除 / 数据保留清单

**处置统一规则**（P3.2/P3.3 各卡一致）：

1. `SKILL.md`（17 个，共 1,126 行）→ **删除**。内容里「是什么/变体/档位/判据」已分别由 `contract.yaml`/`variants.yaml`/`shapes.yaml`/`op-atlas` 卡承载；**独有知识**（坑、编译/移植配方）在删除前并入 §5.2 的迁出去向。
2. `INDEX.md`（17 个，生成物）→ **删除** + `scripts/gen_card_index.py` 与 `test_card_index_gen.py` 同步改造（卡不再需要「agent 只读这一页」：入口改为 `op-atlas/INDEX.md` + brief 渲染）。
3. **数据/证据全部保留**（`contract.yaml`/`shapes.yaml`/`candidates.yaml`/`_common.py`/`bench/`/`baselines/`/`kernels/`/`variants(.yaml)`/`knowledge/`/`results/`/`roofline.json`/`ledger.md`/`evals/`/`tests/`/`judge/`/`dev/`/`reproduce.sh`/`trace_budget.py`/`gen2/`/`baseline_history.yaml`）。
4. 删除/迁移前逐卡跑该卡的 `bench/ab.py` 冒烟 + `python3 scripts/opcheck.py` 契约自检（无 GPU 环境下用 `--help`/结构检查），保证「删文档不动行为」。

**保留清单（字母图例）**：
`C`=contract.yaml `S`=shapes.yaml `K`=candidates.yaml `A`=_common.py `B`=bench/ `L`=baselines/ `H`=kernels/ `V`=variants.yaml `E`=variants/ `N`=knowledge/ `R`=results/ `F`=roofline.json `G`=ledger.md `T`=tests/ `J`=judge/ `W`=dev/ `D`=references/ `P`=report.md `X`=evals/ `Y`=baseline_history.yaml `Z`=gen2/ `U`=reproduce.sh `Q`=trace_budget.py `I`=_variants.py

| 卡 | 删除 | 保留（数据） | 卡内额外 md（非 SKILL/INDEX）的处置 | 其余处置 |
|---|---|---|---|---|
| `op-flash-mla`（SKILL 198 行） | SKILL.md、INDEX.md | C S K A B V N R F G W D P X U Q | `dev/COMPILE.md`、`references/*.md` → `hip-kernel/references/dcu-pitfalls.md` | `report.md` 生成物删（结果在 `results/bench_std.json`） |
| `op-moe-layer-l1`（60 行） | SKILL.md、INDEX.md | C S K A B L H V E N F G Y U Q | `kernels/*.md`（5 个，352 行：COMPILE-FAQ/GEMM1-HIP-PLAN/PORTING-SPEC/QUICKSTART/README）→ `hip-kernel/references/{compile-tuning,porting,dcu-pitfalls}.md` | `knowledge/brief.md` 保留（卡内知识）；`report.md` 已在卡外 |
| `op-moe-w8a8`（84 行） | SKILL.md、INDEX.md | C S K A B V G T D X U Q | — | `references/failure-modes.yaml` 是 yaml 卡数据，保留 |
| `op-gemm-fp8`（93 行） | SKILL.md、INDEX.md | C S K A B H V R G T X Y U Q | — | — |
| `op-moe-topk-gating`（106 行） | SKILL.md、INDEX.md | C S K A B L V G T U Q | — | — |
| `op-moe-align-permute`（81 行） | SKILL.md、INDEX.md | C S A B V G T U Q | — | 无 candidates（未进闭环），保留现状 |
| `op-rmsnorm-fused`（82 行） | SKILL.md、INDEX.md | C S K A B H V R F G T U Q | — | — |
| `op-fused-add-rmsnorm`（96 行） | SKILL.md、INDEX.md | C S K A B H V R F G T Z U Q | `reference/sealed/gen1/` 是证据快照 → 留（`gen2/target.json:3` 引用） | — |
| `op-norm-act-swiglu`（69 行） | SKILL.md、INDEX.md | C S K A B H V R F G | — | — |
| `op-fusion-rmsnorm-rope`（29 行） | SKILL.md、INDEX.md | C S K A B V F G | — | — |
| `op-fusion-add-rmsnorm-quant`（30 行） | SKILL.md、INDEX.md | C S K A B F G | — | — |
| `op-gemm-bf16`（32 行） | SKILL.md、INDEX.md | C S K A B R F G | — | — |
| `op-mqa-logits`（31 行） | SKILL.md、INDEX.md | C S K A B F G | — | — |
| `op-gated-add`（30 行） | SKILL.md、INDEX.md | C S K A B V | — | — |
| `op-silu-mul`（35 行） | SKILL.md、INDEX.md | C S K A B H V N R F J P I | `judge/CALIBRATION.md`（10 行）→ 并入 `auto-iteration/references/bench.md` 的「判定校准」节 | `report.md` 生成物删 |
| `op-moe-gating-curated`（35 行） | SKILL.md、INDEX.md | C S K A B L H V G P | — | `report.md` 生成物删 |
| `op-moe-layer-l1-opt-nofeed`（35 行） | SKILL.md、INDEX.md | C S K A B L V E N Y | — | 与 `op-moe-layer-l1` 是同一题的两代卡；**合并候选**（见 §12 Q2） |

> 合计：删除 **17 个 SKILL.md（1,126 行）+ 17 个 INDEX.md（≈362 行）+ 3 个 report.md + 1 个 CALIBRATION.md + 8 个知识 md（迁出后删）**；数据侧只删「可再生成的 report」，**runs/candidates/knowledge 一律不动**。

### 5.1 删除的文档量 vs 保留的数据量

| 项 | 现状 | P3.2 后 |
|---|---|---|
| 卡 SKILL.md | 17 个 / 1,126 行 | **0** |
| 卡 INDEX.md | 17 个 / **238 行** | **0** |
| 卡知识 md（kernels/dev/references/judge，不含 `knowledge/brief.md`） | **9 个 / 628 行** | 迁入新域 references 后删 |
| 卡数据/证据文件 | 282 − 61 md = 221 个文件 | **221 个全保留**（report 除外） |
| 绝对禁止触碰 | `runs/`（未跟踪，约 24 MB）、`candidates.yaml`、`knowledge/`、`ledger.md`、`baselines/`、`results/` | 同左 |

---

## 6. 卡内知识 md 的迁出去向（逐文件）

| 现文件 | 行数 | 目标 |
|---|---:|---|
| `op-moe-layer-l1/kernels/{COMPILE-FAQ,QUICKSTART,README}.md` | 50+39+132 | `hip-kernel/references/compile-tuning.md`（aicc 编译、.so 取证、codegen 报错二分） |
| `op-moe-layer-l1/kernels/{PORTING-SPEC,GEMM1-HIP-PLAN}.md` | 69+62 | `hip-kernel/references/porting.md`（MoE GEMM1 手写移植的 shape/分块/踩坑） |
| `op-flash-mla/dev/COMPILE.md`、`op-flash-mla/references/{MQA-HANDOFF,fp8-kv-direct-read}.md` | 56+110+100 | `hip-kernel/references/{porting,dcu-pitfalls}.md`（MQA 手写/FP8 直读的工程结论） |
| `op-silu-mul/judge/CALIBRATION.md` | 10 | `auto-iteration/references/bench.md`「判定校准」节 |
| `op-moe-layer-l1/knowledge/brief.md` | 172 | **保留在卡**（task-6 知识层，不进 skills） |

> 迁移原则：**先复制进新域 references、`git grep` 确认无断链、再删旧文件**（与 P0-C 的 `kernels/reference/hbird-gemm` 搬迁同一流程）；不采用「先删后补」。

---

## 7. 风险清单

| # | 风险 | 触发条件 | 证据 | 缓解 |
|---|---|---|---|---|
| **R1** | **harness 硬依赖被打破**：`bench/hw/constants.py` 硬编码 op-roofline 常数路径；`verify.py` glob `skills/*/_common.py`；C 臂整仓拷贝 | 改 `op-roofline` 目录名 / 把卡搬出 `skills/` | §4.3 | P3.2 不动这两个路径；搬卡/改名必须与 harness 同批（`bench/hw/constants.py`、`verify.py`）并跑 1 轮真臂 |
| **R2** | **三方一致门红**：`registry.json` ↔ 卡目录 ↔ `ops/SKILL.md` 索引 + gaps/INDEX 生成物 | 只删 SKILL.md 不改 ops/SKILL.md 索引 / 不改测试 | `test_doc_links` ③④ | 同一 commit：删文件 + 改索引 + 改 `_card_dirs()` 语义（改为按 `contract.yaml` 识别卡） |
| **R3** | **CI 红**：`run_evals.py`（evals 必须在、id 全库唯一、description 要有触发/不适用两面）、`op-atlas validate`、`skill_lint --baseline lint-baseline.json`（51 处 skills 路径）、GitLab `unittest discover` | 合并 skill 目录后 evals/描述/文件路径漂移 | `.github/workflows/ci.yml:36-85`、`.gitlab-ci.yml` | 新域自带新 evals（合并旧案例、重编 id）；跑 `run_evals.py --strict-description`；`skill_lint` baseline 重生成并单独 commit |
| **R4** | **并行 WIP 冲突**：远程工作树有 15 个别家未提交文件；`runs/` 约 24 MB 未跟踪；`updates/handoff` 多轨共用 | 编辑 `skills/` 或 `updates/` 时撞车 | 任务环境说明 + `.gitignore` | 只 add 显式路径（禁 `-A`）；删除动作放 P3.2 末（其他 P3 轨合入后）；每 commit 前 `git status --porcelain` 核对 |
| **R5** | **多文档登记漂移**：`ops/SKILL.md` §5.2/§5.1、`CLAUDE.md`、`AGENTS.md`、`.claude-plugin/marketplace.json`、`dcu-core/dcu-skill-router`、`dcu-orchestrator/tasks/*.yaml` 都点名旧 skill | 合并后未全量扫 | `git grep -F op-contract \| …` | P3.2 用脚本列出 9 个旧名的全部引用（本方案 §1.2 的计数可复用），一次性改；加一条「3 知识域之外不得出现旧 skill 名」的静态测试 |
| **R6** | **C 臂可发现性/行为变化**：Claude Code 只扫带 SKILL.md 的目录；卡不再可 Skill 加载后，C 臂上下文从「26 skill」变「3 知识域 + atlas 检索」 | P3.2 落地后未验证 | `harness/arms/c.py:40`（实测 16 skill 名可被 agent 选择） | **P3 前真臂 A/B**（设计文档 §12 已列为验收）：同题同卡 R1 轮对比；若不降分再继续删 |
| **R7** | **evals id 冲突**：`run_evals.py` 要求 `<skill>-t1/-f1` 连续编号且全库唯一 | 合并 5 个 skill 的 evals | `scripts/run_evals.py:1-30` | 合并时按新域重编 id（保留旧题面、改前缀）；`python3 scripts/run_evals.py` 全绿 |
| **R8** | **卡内相对路径语义**：卡内 `bench/ab.py`、`contract.yaml` 里的相对路径与 `paths.py` 的卡片定位耦合 | 卡目录名/层级变化 | `engine/paths.py:59`、`perf_evidence.py:174-182` | 卡目录名保持 `op-*`、层级保持 `skills/<卡>`（P3.2） |
| **R9** | **迁移期双入口漂移**：`auto-iteration/loop.py` shim 有 3 个迁移周期 + `test_loop_uniqueness` 锁；新 `hip-kernel`/`perf-roofline` 同样需要「旧名→新名」shim 或弃用告警 | 一次性删旧 SKILL.md | `docs/architecture/ENGINE.md:130/161`、`test_loop_uniqueness.py` | 先「并存」一轮：旧 SKILL.md 保留 1 行指针（≤5 行 shim），新域可用后再删；`test_loop_uniqueness` 同款守卫测试照抄 |
| **R10** | **平台打包限制**：`.gitlab-ci.yml` 注明「平台单 skill 归档上限 512 文件/域」 | skills 合并后新增 references 过多 | `.gitlab-ci.yml` 头部注释 | 合并是净减文件（§8），不新增其余域文件；上线前 `find Plugins/ops -type f \| wc -l` 复核 |

---

## 8. 体积目标（measurable 验收）

### 8.1 Before → After

| 指标 | 现状（`227e397` 实测） | P3.2 目标 | P3.3 目标 | 实测命令 |
|---|---:|---:|---:|---|
| skills 目录数（**计入**，不含卡数据目录） | 26（全部带 SKILL.md） | **3**（auto-iteration / hip-kernel / perf-roofline） | 3 | `find Plugins/ops/skills -maxdepth 2 -name SKILL.md \| wc -l` |
| 带 SKILL.md 的目录 | 26 | **3** | 3 | 同上 |
| 卡目录（数据化，不计入 skills 数） | 17（各带 SKILL.md） | 17（**无 SKILL.md**） | 17 | `ls -d Plugins/ops/skills/op-*` |
| md 文件（`skills/` 下全部） | **120** | **≤40** | ≤40 | `git ls-files 'Plugins/ops/skills/**/*.md' \| wc -l` |
| md 行数 | **10,500** | **≤4,700**（其中 ledger 1,498 属数据台账） | **≤4,000**（ledger 迁 `state/` 后） | `git ls-files 'Plugins/ops/skills/**/*.md' \| xargs cat \| wc -l` |
| 知识 md（SKILL + references/cases + 卡知识，不含 INDEX/ledger/report） | **77** | **≤25** | ≤25 | 上列 + 排除 `*/INDEX.md */*ledger.md */*report.md` |
| 卡 SKILL.md | 17 个 / 1,126 行 | **0** | 0 | `git ls-files 'Plugins/ops/skills/op-*/SKILL.md' \| wc -l` |
| 文件数（tracked，`skills/`） | 425 | **≤360**（−15%） | ≤340 | `git ls-files Plugins/ops/skills \| wc -l` |
| 体积（tracked，`skills/`） | 2,435.6 KB | ≤1.8 MB（估，删 md 为主） | ≤1.7 MB | 附录 A.1 |
| `ledger.md`（数据台账，数据层） | 14 个 / 1,498 行 | 原地保留（P3.2 不动） | 迁 `state/`（引擎先支持） | `ls Plugins/ops/skills/*/ledger.md` |

### 8.2 md 预算分配（目标 ≤40 文件 / ≤4,000 行）

| 域 | 文件 | 行数预算 | 内容 |
|---|---:|---:|---|
| `auto-iteration` | SKILL 1 + refs 13 + cases 1 = **15** | ≤1,500 | SKILL ≤120；references：loop/candidates/charter/failure-taxonomy/tooling/implementations-STUDY-METHOD/structural-rewrite(+前沿点子)/libraries-bounds/overlap-admissibility/contract-bench-gate 合并件/stack-design/source-patch/cases-README |
| `hip-kernel` | SKILL 1 + refs **3** = **4** | ≤700 | SKILL ≤120；compile-tuning ≤200、porting ≤200、dcu-pitfalls ≤180 |
| `perf-roofline` | SKILL 1 + refs **4** = **5** | ≤820 | SKILL ≤120；rules ≤130、pipeline ≤200、counters ≤180、cards ≤190 |
| 卡残留（数据/知识） | `ledger.md` 14 + `knowledge/brief.md` 1 = **15** | 1,670（ledger 1,498 + brief 172；其中 1,498 属数据，不计「知识 md」预算） | P3.3 随 evidence 迁 `state/` |
| **合计** | **39** | **≤4,690（P3.2）；ledger 迁出后 = 3,192（P3.3）** | — |

> 验收判定：`md 文件数 ≤40` 在 P3.2 即可达标（39）；`md 行数 ≤4,000` 需 P3.3 把 `ledger.md` 迁出，或 P3.2 额外压缩 references ≥700 行（两者任选其一，不能都不做）。
> **待恢复（容器验证）**：`pytest Plugins/ops`、`scripts/run_evals.py`、`op-atlas validate`、`card_sync --check`、`check_skill_names.py` 与真臂 A/B 都需要在 node3 容器可达后执行；本轮只做静态可验的文档与 `git grep` 级检查（见 NOTES §3）。

### 8.3 功能验收（与体积同批）

1. `python3 -m pytest Plugins/ops -q` 全绿；`python3 -I -m unittest discover -s Plugins/ops/tests` 全绿。
2. `python3 -I scripts/run_evals.py` 全绿（含 `--strict-description`）。
3. `python3 -I Plugins/ops/op-atlas/validate.py --atlas Plugins/ops/op-atlas` 全绿。
4. `python3 -I scripts/card_sync.py --check` 全绿（17 张卡 5 处登记一致）。
5. `python3 -I scripts/check_skill_names.py` 全绿（3 个新域 frontmatter == 目录名）。
6. `git grep -F "Plugins/ops/skills/" | wc -l` ≤ 1,158（不新增路径引用）；**harness 4 个硬依赖路径存在**（§4.3）。
7. **真臂 A/B**：同题同卡 R1 轮，C 臂 ACCEPTED/记录数/交付物不降（设计文档 §12 P3 验收）。

---

## 9. 迁移顺序（P3.1 文档 → P3.2 引用改 → P3.3 删旧）

> 原则：每步可回滚、每步单独 commit + 独立验证；**旧文件按「先并存、后删除」处理**。

### P3.1（本任务）：只出文档，不动文件
- 产物：本文件 + `updates/handoff/P3-B-NOTES.md`。
- 验收：文档数字可复测（附录 A）；安全去重结论（§10）有证据；不产生任何删除。

### P3.2：新建 2 个知识域 + 旧 SKILL 转 shim（可回滚）
1. 新建 `skills/hip-kernel/`（SKILL + 3 refs + 2 工具 + evals）与 `skills/perf-roofline/`（SKILL + 4 refs + evals），内容从旧目录复制/压缩（不删原件）。
2. `auto-iteration` 增补 3 个合并 reference（contract-bench-gate、stack-design、source-patch）+ cases 索引；SKILL.md 压到 ≤120 行。
3. 旧 8 个支撑 SKILL.md 改 ≤5 行指针 shim（`> 已并入 hip-kernel/perf-roofline/auto-iteration 的 references；保留到 P3.3`）——**不删除**，先让 `ops/SKILL.md` 索引/test_doc_links 全绿。
4. 17 张卡 `SKILL.md` 改 ≤3 行 shim（`> 本卡数据见 contract/shapes/…；知识入口 op-atlas/INDEX.md`），`INDEX.md` 暂留。
5. 同步：`ops/SKILL.md` §5.1/§5.2、`CLAUDE.md`、`AGENTS.md`、`marketplace.json`、`dcu-skill-router`、`orchestrator tasks`、`lint-baseline.json`。
6. 验证：§8.3 第 1–5 条 + **一轮真臂**。
- 回滚：`git revert` 单个 commit（纯新增/指针化，无数据删除）。

### P3.3：删旧（每类单独 commit）
1. 删除旧支撑 SKILL.md shim + 旧 references（内容已并入）→ 跑 `test_doc_links`/`run_evals`/`op-atlas validate`。
2. 删除 17 卡 SKILL.md + INDEX.md（先改 `scripts/gen_card_index.py`、`test_card_index_gen.py`、`test_doc_links._card_dirs()` 的识别口径为 `contract.yaml`）→ 跑 `card_sync --check`。
3. 卡内知识 md 迁出后删（§6），`report.md`/`CALIBRATION.md` 删（可再生成）。
4. `ledger.md`/`runs/` 迁 `state/`：**依赖引擎先支持 `OPS_ARTIFACTS_LEGACY` 双读**（`engine/paths.py`），本方案只给施工单，不在 P3.2/P3.3 强制。
5. harness 同步（独立仓库/任务）：`bench/hw/constants.py` 路径改 `perf-roofline`（或保留 op-roofline 兼容）、`verify.py` 卡定位、`multi-artifacts` 重生成 → 后再考虑 `cards/` 搬迁。
6. 验证：§8.3 全部 7 条 + 全量测试 + 真臂。

---

## 10. 安全去重（本轮已完成扫描；结论：0 删除）

任务允许「仅无引用的重复文档/空目录，≤3 commit」。**扫描结果没有任何对象满足「重复 + 零引用 + 非运行时/证据依赖」，因此本轮不产生删除 commit**（不为凑数删知识/证据）。证据如下：

### 10.1 精确重复（sha256 相同）在 `skills/` 内共 5 组，全部保留

| 重复组 | 判定 | 依据 |
|---|---|---|
| 4× `bench/ab.py`（gemm-bf16 / fused-add-rmsnorm / fusion-rmsnorm-rope / fusion-add-rmsnorm-quant） | 保留 | 引擎按 `<卡>/bench/ab.py` 找 A/B 适配器，缺了 fail-closed 拒跑（`engine/loop.py:5052-5054`）；CLEANUP-INVENTORY §4.3 业主裁决「不许再新建第 9 份」，不删存量 |
| 2× `bench/ab.py`（moe-layer-l1 / opt-nofeed） | 保留 | 同上（同题两代卡） |
| 2× `baseline_history.yaml`（两代卡）+ `engine/templates/baseline_history.yaml` | 保留 | 后者是 bootstrap 模板，前两者是各卡状态；模板→实例，不是重复 |
| 2× `shapes.yaml`（op-gated-add / op-silu-mul） | 保留 | 卡契约数据，删除即破坏卡；同形状不等于同卡 |
| 2× `fa-rms-reg.hip`（kernels/ 与 reference/sealed/gen1/） | 保留 | sealed 副本被 `gen2/target.json:3` 与 `MANIFEST.json` 引用（证据快照，不可变）；kernels/ 是编译输入 |

另 2 组跨目录重复（`updates/handoff/moe-layer-l1-opt-opt/kernels.py` vs 卡 `baselines/kernels.py`；`results/abba_*.json`）都在 `skills/` 外，CLEANUP-INVENTORY 已裁决「保留（交付/跑批证据）」。其余精确重复组（`dcu-core`/`dcu-inference`/`dcu-operators` 内）不属于本轨 26 目录，P3-B 只记录、不处置。

### 10.2 「零引用」文件 9 个，全部保留（非重复文档）

| 文件 | 类型 | 保留理由 |
|---|---|---|
| `op-gemm-bf16/results/decode-{m1,m32}.json` | 证据 | 实测结果文件（卡结论的可追溯证据） |
| `op-roofline/results/bf16-peak.json` | 证据 | 峰值标定结果（`constants.yaml` provenance 引用） |
| `op-moe-layer-l1-opt-nofeed/variants/impl-f.json` | 数据 | 被引擎按 `variants/*.json` 约定加载（非字面引用） |
| `auto-iteration/cases/011-launch-floor/launch_fine.hip` | 案例资产 | 同目录 README 引用 `launch_sweep.hip`；同为该 case 的源码资产 |
| `op-moe-gating-curated/kernels/gating_topk.hip` | 实现源码 | 卡实现资产（`_common.py` 按约定找卡内实现） |
| `op-source-patch/references/sources-template.md`、`templates/patch-template.diff` | 模板 | SKILL/ checklist 按 `templates/`、`references/` 泛化引用（字面 grep 命中不了） |
| `auto-iteration/references/structural-rewrite.md` | 知识 | 人类可读版；机器版 `op-atlas/structural-rewrites.yaml` 在别处引用，**应补链接而非删** |

### 10.3 空目录 / 运行时残留
- `skills/` 下 **0 个 tracked 空目录**（git 不跟踪空目录）；`find Plugins/ops/skills -type d -empty` 为空。
- 仓库根有 2 个 **0 字节 tracked 文件**：`.evidence_gate_once`、`.tool_gate_once`——是 `hooks/ops_gate.py:1502/1642` 的**一次性运行时 marker**（按 cwd 读写），被误提交进仓库。**建议 P3.3 卫生批处理**（`git rm --cached` + `.gitignore`），本轮不动：它不属「重复文档」，且改根文件超出本轨 scope。

---

## 11. 未决问题（需 lead/业主决策）

| # | 问题 | 选项 | 本方案建议 |
|---|---|---|---|
| Q1 | `op-roofline` 目录是否最终改名 `perf-roofline`？ | (a) 永不改，(b) shim 期后改，(c) 改并同步 harness | **先 (b)**：P3.2 只建 `perf-roofline` 知识域，代码留 `op-roofline`；harness 改造后再迁（否则 C 臂硬件常数读不到） |
| Q2 | `op-moe-layer-l1` 与 `op-moe-layer-l1-opt-nofeed` 两代卡是否合并？ | 保留两张 / 合并为一张 | 保留（`opt-nofeed` 是实验分支卡，数据不同；合并需引擎侧证据口径评审） |
| Q3 | 卡数据目录是否迁 `cards/`？ | P3.2 / P3.3 后 | **不在 P3.2/P3.3 做**：等 harness `verify.py` + `bench/hw/constants.py` 改造；否则 C 臂 `_common.py` 定位失效 |
| Q4 | `ledger.md`、`runs/` 迁 `state/` 的引擎改造谁做？ | P3-A（拆 engine）或独立任务 | 归 P3 engine 拆分轨；本方案只标依赖 |
| Q5 | 3 知识域是否还要 `evals/evals.json`？ | 全部保留 / 只保留 auto-iteration | 建议 3 个域各留 1 个 evals（`run_evals.py` 静态门需要，且是「能力路由」回归） |

---

## 附录 A · 取数与复核命令

> 全部在仓库根执行；当前基线 `227e397`、工作树干净。仓外 harness 数字需在 `/workspace/toolkit-opbench` 复测（本机镜像 `315b1b0`）。

### A.1 规模与 md

```bash
git rev-parse --short HEAD                                  # 期望 227e397
ls -d Plugins/ops/skills/*/ | wc -l                          # 26
git ls-files Plugins/ops/skills | wc -l                      # 425
git ls-files 'Plugins/ops/skills/**/*.md' | wc -l            # 120
git ls-files 'Plugins/ops/skills/**/*.md' | xargs cat | wc -l  # 10500
cat Plugins/ops/skills/*/INDEX.md | wc -l                    # 362
git ls-files Plugins/ops/skills | xargs -n1 wc -c | awk '{s+=$1} END {print s/1024" KB"}'  # 2435.6 KB
```

### A.2 引用面

```bash
git grep -F "Plugins/ops/skills/" | wc -l                    # 1158
git grep -F "Plugins/ops/skills/" | grep -v '^Plugins/ops/skills/' | cut -d: -f1 | cut -d/ -f1-3 | sort | uniq -c | sort -rn
for n in $(ls Plugins/ops/skills); do printf "%-30s %s\n" "$n" "$(git grep -l -F "$n" | grep -v "^Plugins/ops/skills/$n/" | wc -l)"; done
```

### A.3 harness（仓外）

```bash
cd /workspace/toolkit-opbench
grep -rn "op-roofline/constants.yaml" bench/ harness/     # 期望 bench/hw/constants.py:36
grep -n "SKILL_ROOT\|copy_tree\|copytree" harness/arms/c.py
grep -rn "skills/\*/\|_common.py" harness/verify.py
```

### A.4 卡登记（5 处）

```bash
python3 - <<'PY'
import json
from pathlib import Path
reg = {o['name'] for o in json.loads(Path('data/ops/registry.json').read_text())['ops']}
idx = Path('Plugins/ops/op-atlas/INDEX.md').read_text()
for d in sorted(Path('Plugins/ops/skills').glob('op-*')):
    s = d.name[3:]
    print(d.name, (Path('Plugins/ops/op-atlas/cards')/(s+'.yaml')).exists(), s in reg, ('cards/'+s+'.yaml') in idx)
PY
```

### A.5 重复/零引用扫描（§10 复现）

```bash
git ls-files 'Plugins/ops/skills/**/*' | xargs shasum | awk '{print $1}' | sort | uniq -d   # 5 组
# 零引用：对每个非约定文件，git grep -F <相对路径> 与 -F <basename> 均 0 命中（脚本见 P3-B-NOTES.md §2）
```

---

## 附录 B · 与任务书的对齐与偏差

| 任务书要求 | 本方案 | 说明 |
|---|---|---|
| 26 目录盘点（17 卡 + 9 支撑） | ✅ §1.2 | 17+9 核实一致 |
| 映射表：≤10，保留 auto-iteration / hip-kernel / perf-roofline，合并指定 4 个 | ✅ §3 | 收敛到 **3 个知识域**（比 ≤10 更严）；cuda-to-hip 取 `dcu-cuda-to-hip-port`（仓内另有同名近似 skill，已注明） |
| 每张卡 SKILL.md 删除 + 数据保留清单 | ✅ §5 | 17 张逐卡给「删除/保留/迁出」 |
| 风险与迁移顺序 | ✅ §7/§9 | 10 条风险 + P3.1/P3.2/P3.3 |
| 体积目标：md ≤40、目录 ≤10 | ✅ §8 | md 120→≤40、计入目录 26→3，附可复测命令 |
| 安全去重（可选，≤3 commit） | ✅ §10 | **0 删除**（无满足「重复+零引用+非依赖」的对象），不为凑数删文件 |
| `updates/handoff/P3-B-NOTES.md` | ✅ | 交接笔记同批提交 |
| 不动 runs/candidates/knowledge、不碰 engine | ✅ | 方案层明确「P3.2/P3.3 才动」，本轮无删改 |
| 提交 push | ✅ | 显式路径提交，推送 origin/main（远程容器不可达时的替代路径见 NOTES §3） |
