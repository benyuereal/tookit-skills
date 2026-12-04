# CLEANUP-INVENTORY · 2026-12-02 · 「哪些文件 / 代码段不再需要」盘点

> **只盘点，不删除。** 本文件是给人审的清单：每条结论都附核实命令与输出。
> 处置列只允许四种：`保留` / `标记 deprecated` / `归档` / `可删（需业主确认）`。
>
> - 盘点对象：`/workspace/tookit-skills`
> - 盘点快照：**HEAD `59cd968`**（2026-12-02 17:29:16，`fix(skills): SKILL.md 的 name 必须与目录名一致`）。任务下发的基线是 `923688b`，盘点期间其他 agent 提交了 `dd2d7fa`、`59cd968` 两个 commit，本清单数字以 `59cd968` 为准。
> - 本文件实际写入时 HEAD 已到 **`3d2677b`**（17:42，`test(flow): 产物链流程测试 —— 7 条…`；期间还落了 `3eb4ec3` 的 `docs/architecture/SKILL-DESIGN.md`）。这些并发提交不涉及本盘点的对象，本清单数字仍以 `59cd968` 实测为准；并发副作用见 §5.1「并发现场」。
> - 对照仓库：`/workspace/toolkit-opbench` HEAD `5c7a8a8`（未变）。
> - 只读自证：本次**没有**执行任何 `rm` / `git rm` / `mv` / 对既有文件的写入；唯一新增文件是本文件（文末 `git status` 自证）。
> - 方法：静态引用分析（`grep -rn` + Python `ast` 全仓标识符计数）为主；**不基于印象**。凡「无人调用」均贴命令与输出。
> - 核实截止时（`59cd968`）工作树状态：干净（`git status --porcelain` 为空）。写入时因并发 agent，多了一个未跟踪文件 `Plugins/ops/tests/test_workflow_chain.py`（非本盘点产物，见 §9）。

---

## 0. 结论先行（TL;DR）

1. **真正占空间的是 `.artifacts/`：4.9G / 338,481 个文件**（git 已忽略）。仓库本体（含 .git）只有 41M。
   → 清理性价比最高的一刀在这里，且**不影响 git**。但它是运行证据目录，删前需业主确认保留哪些记录。
2. **A 类 6 个编排器：任务里「5 个无人调用」的数字对，但名单要改 2 个**。
   - **`engine/iterate.py` 不是无人调用**：`scripts/smoke_e2e.py` 调它，而 smoke_e2e 在 `.github/workflows/ci.yml` 的 `smoke-e2e` job 里。
   - **`scripts/advance.py` 也没被「调用」**：`coordinate.py` / `check_means.py` 只是 docstring 提到它；CI 里只有一条注释。它现在的暴露方式是 `loop.py status` / `loop.py next` 打印命令（2026-12-02 16:31 的提交加的）。
   - 真正无运行期调用者的是：`advance`、`coordinate`、`self_evolve`、`orchestrator`、`driver`（5 个）。
3. **A 类不是「删不删」问题，是「接不接」问题**（见 §6）：
   - `advance.py`（879 行）已具备多轮编排全部能力 → **该接成 `loop.py advance` 子命令**，不是删。
   - `self_evolve.py`（564 行）的「世代封存 + MANIFEST/sha256」是 `loop.py promote` 缺的那一半 → 该接进 promote 尾步。
   - `coordinate.py`（462 行）的设计已被 `docs/architecture/ARCH-COORDINATOR.md` 判定**不新建文件**（协调者 = 扩 `nextstep.py` 到 12 类）→ 标 `deprecated`，不删。
4. **测试覆盖远比任务里说的好**：`advance` 42 用例 / `self_evolve` 16 用例 / `driver` 26 用例；`iterate`、`orchestrator` 各被 6 个测试文件引用。**只有 `coordinate.py` 真 0 测试**。
5. **`zz-*` 没有污染 repo**（任务背景里的担心不成立）：0 个被 git 跟踪、git 历史里也 0 个；只有 4 个 `.artifacts/local/` 下的被忽略残留目录。
6. **`DESIGN-OPTIMIZE-II-*.md` 已经不存在**：`updates/handoff/` 里只有 `DESIGN-OPTIMIZE-III`（242 行）和 `DESIGN-OPTIMIZE-IV`（212 行，定稿）。III 全仓 0 引用（连 IV 都不点名它），是被 IV 事实取代的。
7. **死代码很干净**：`scripts/` + `engine/` 共 1,421 个函数定义，**严格死函数只有 8 个（75 行）**，另有 2 个因其唯一调用者是死函数而连带死（34 行）→ **合计 10 个 / 109 行**。`loop.py`（4,803 行）**0 个严格死函数**（所有 handler 都在注册表里）。
8. **文档过期主要是「该更新」而不是「该删」**；可归档的约 21 个文件 / 3,018 行，删掉的收益远小于 `.artifacts` 一刀。

---

## 1. 盘点口径与基线数据

| 指标 | 数值 | 核实命令 |
|---|---|---|
| git 跟踪文件 | 1,912 | `git ls-files \| wc -l` |
| 仓库本体大小（不含 `.artifacts`/`.git`） | 41M | `du -sh --exclude=.artifacts --exclude=.git .` |
| `.artifacts/` | **4.9G / 338,481 文件** | `du -sh .artifacts`; `find .artifacts -type f \| wc -l` |
| `Plugins/ops/engine/*.py` | 24（含 `__init__.py`，实际模块 23） | `git ls-files \| grep -cE '^Plugins/ops/engine/[^/]+\.py$'` |
| `scripts/*.py`（顶层） | 83 | `git ls-files \| grep -cE '^scripts/[^/]+\.py$'` |
| 测试 `test_*.py`（全仓） | 179（任务背景写 176，是当日早些时候快照） | `git ls-files \| grep -cE '(^|/)test_[A-Za-z0-9_]*\.py$'` |
| `Plugins/ops/tests/` | 99 文件 / 18,318 行 | `git ls-files 'Plugins/ops/tests/*.py' \| wc -l` |
| `SKILL.md` | 169 | `git ls-files \| grep -c 'SKILL.md$'` |
| atlas 卡 | 58 | `git ls-files \| grep -cE '^Plugins/ops/op-atlas/cards/.*\.yaml$'` |
| `updates/handoff/*.md` | 132 个顶层（+1 个子目录 REPORT.md）/ 18,122 行 | `ls updates/handoff/*.md \| wc -l`; `cat updates/handoff/*.md \| wc -l` |
| `updates/` 总计 | 1.3M | `du -sh updates` |
| `.github/workflows` | 1 个（`ci.yml`，117 行）；另有 `.gitlab-ci.yml`（70 行） | `ls .github/workflows/` |

> 数字漂移说明：任务背景里的「70 个 scripts / 176 个测试 / 159 个 SKILL.md / 46 张卡」是 11-23~12-02 早些时候的快照；现在分别是 83 / 179 / 169 / 58。**本清单以 59cd968 实测为准**。（59cd968 之后并发 agent 又提交了 `3d2677b` 的 7 条流程测试，测试数会继续变化；不影响本清单任何结论。）

---

## 2. A 类：6 个编排器（核实 + 性质判断）

### 2.1 核实矩阵

| 文件 | 行数 | 最后提交 | 运行期调用者 | 测试 | CI 执行 | 结论（真无人调用？） |
|---|---|---|---|---|---|---|
| `scripts/advance.py` | 879 | 2026-11-28 `1837f89` | **无**（只有 `loop.py status/next` 打印命令字符串） | `test_advance.py` 42 用例 / 726 行 | ❌ 只有注释提及 | **无程序化调用者** |
| `scripts/coordinate.py` | 462 | 2026-11-28 `afa85b5` | **无** | **0** | ❌ | **真无人调用** |
| `scripts/self_evolve.py` | 564 | 2026-11-25 `b812cdb` | **无** | `test_self_evolve.py` 16 用例 / 221 行 | ❌ | **无运行链路（有测试）** |
| `Plugins/ops/engine/iterate.py` | 903 | 2026-12-01 `c55de08` | **`scripts/smoke_e2e.py:74` 子进程调用** | 6 个测试文件引用 | ✅ `smoke-e2e` job | **在用（CI 冒烟）** |
| `Plugins/ops/engine/orchestrator.py` | 385 | 2026-11-30 `7ed6620` | 仅 `driver.py:13` import（shim） | 6 个测试文件引用 | ❌ | 无直接运行期调用者 |
| `Plugins/ops/engine/driver.py` | 21 | 2026-11-29 `d69ad4e` | **无** | `test_driver_fake.py` 加载它（26 用例） | ❌ | **纯兼容 shim** |
| 合计 | 3,214 | | | | | |

### 2.2 逐个证据（命令 + 输出）

#### ① `scripts/advance.py`（879 行）—— 无程序化调用者，靠文案暴露

```sh
$ grep -rn "advance" .github/ .gitlab-ci.yml
.github/workflows/ci.yml:88:      #    2026-12-01 实测：C 臂 CLAUDE.md 的 op_bootstrap/advance 两条出口全死链
# → 只有注释，CI 不执行 advance.py（任务/PLAN 里写的「advance.py CI=1」是错的）

$ grep -n "advance" Plugins/ops/engine/loop.py
1987:              "python3 -I scripts/advance.py --card %s --max-rounds 3" % a.card)   # cmd_next 打印
2064:    # **单轮视图之外还有「多轮编排」**：scripts/advance.py 是唯一入口
2070:    print("  命令  python3 -I scripts/advance.py --card %s --max-rounds 3" % card) # cmd_status 打印
# → 暴露方式是「打印一条命令让 agent 自己跑」，不是代码级调用

$ grep -rn "import advance\|from advance import" --include=*.py .
（无输出）
```

真正与它相关的外部引用只有：
- `scripts/op_bootstrap.py:7`、`scripts/doc_cmd_check.py:13`、`scripts/forge_step.py:247` —— 全部是注释/docstring；
- `Plugins/ops/tests/test_advance.py`（726 行，42 用例，专测「advance 只许编排、不许自己跑 bench」）；
- `docs/operations/HOW-TO-USE.md`（10 处）、`docs/architecture/FLOW.md`、`docs/operations/OPBENCH-USAGE.md` 把它写成多轮入口。

**性质：未接入口（设计好且能用，缺代码级入口）。** 与 `docs/architecture/ARCHITECTURE.md` A-1、`updates/handoff/PLAN-CONSOLIDATE-2026-12-02.md` 阶段 3 一致。

#### ② `scripts/coordinate.py`（462 行）—— 真无人调用

```sh
$ grep -rn "coordinate" --include=*.py --include=*.yml --include=*.sh . | grep -v "scripts/coordinate.py:"
（0 条）

$ grep -rln "coordinate" --include='test_*.py' Plugins/ops/tests/
（0 条）

$ grep -c "coordinate" CLAUDE.md SKILL.md
CLAUDE.md:0
SKILL.md:0

$ grep -n "_engine(\"coordinate\")\|import coordinate" -r --include=*.py .
（0 条）
```

唯一引用它的是文档：`docs/architecture/ARCHITECTURE.md`（A-2/A.5）、`docs/architecture/ARCH-COORDINATOR.md`、`docs/CODE_MAP.md`、`scripts/gen_code_map.py`（注册表）、以及 5 篇 `updates/handoff/*`。

> ⚠️ 任务描述里「`coordinate.py` 它 `import advance`」**不成立**：`grep -n "advance" scripts/coordinate.py` 只有第 25/27 行 docstring 的「与 advance.py 的分工」。它没有 import，也没有 subprocess 调 advance。

**性质：未接入口 + 设计已被替代方案吸收。** `docs/architecture/ARCH-COORDINATOR.md`（2026-12-02）结论：「要不要 coordinator？**要**。但不是新建文件——它就是 `nextstep.py` 的扩展（现在只判 7 类，要扩到 12 类）」。coordinate.py 想解决的「agent 自己当协调者」问题，官方路线是 `nextstep.py` 12 类状态机，而不是再造一个 462 行 CLI。

#### ③ `scripts/self_evolve.py`（564 行）—— 无运行链路，但有测试与设计价值

```sh
$ grep -rn "self_evolve" --include=*.py . | grep -v "scripts/self_evolve.py:"
Plugins/ops/tests/test_self_evolve.py:3:"""scripts/self_evolve.py 的测试：自演化闭环。
Plugins/ops/tests/test_self_evolve.py:25:SCRIPT = REPO / "scripts" / "self_evolve.py"
# → 除测试外，0 个 .py 引用

$ python3 -I scripts/self_evolve.py --help   # CLI 面：--seal / --plan / --verify / --selftest
```

文档提及：`docs/judgment/DEBT.md:451`（D12 教训「`self_evolve.py --seal` 应该在封存前检查卡的状态」）、`docs/FORGEKERNEL-ABSORB.md`、`docs/FORGEKERNEL-VS-US.md`、`docs/architecture/ARCHITECTURE.md`、`updates/engineering-iteration/roadmap-history/*`（历史命令示例）。

**性质：未接入口。** 它实现的是「gen N 赢家 → 封存 reference/sealed/genN/（MANIFEST + sha256 + 编译参数 + 口径 + 实测）→ 变成 gen N+1 基线」。这正是 `loop.py promote`（只写 `base.json` + `baseline_history.yaml`）缺的「可复现封存」那一半，也是 D4 指标（代际提升）唯一可能的来源。

#### ④ `Plugins/ops/engine/iterate.py`（903 行）—— 在用（CI 冒烟），但与 orchestrator 重复

```sh
$ grep -rn "iterate" .github/ .gitlab-ci.yml scripts/smoke_e2e.py
scripts/smoke_e2e.py:74:    cmd = [PY, "-I", str(ws / "Plugins/ops/engine/iterate.py"),
scripts/smoke_e2e.py:75:           "-C", str(ws / a.card), "iterate", "--max-rounds", "1",
# smoke_e2e.py 被 .github/workflows/ci.yml 的 smoke-e2e job 调用 → iterate 有 CI 执行路径

$ grep -rl "iterate" --include='test_*.py' Plugins/ops/tests/
test_driver_fake.py / test_iterate_fixes.py / test_verdict_and_report.py /
test_verdict_semantics.py / test_closed_loop.py / test_ledger_rounds.py / test_code_map.py
```

**性质：在用 + 重复控制流。** 它与 `orchestrator.py` 是同一件事（多轮控制流）的两套实现：`iterate.py` 是「agent 只交实现」的工作流反转入口，`orchestrator.py` 是「Backend 抽象 + fake 可单测」的重写版（`driver.py` 变成转发 shim）。两套并存就是 `docs/architecture/ARCHITECTURE.md` C-1「6 个编排器并存，连引擎自己都没定谁说了算」的直接体现。**不建议现在删**——`smoke_e2e` 与 `check_closed_loop` 读它的 `iterate-*.jsonl` 记录格式。

#### ⑤ `Plugins/ops/engine/orchestrator.py`（385 行）—— 实现本体，只被 shim 转出

```sh
$ grep -rn "from orchestrator import\|import orchestrator" --include=*.py .
Plugins/ops/engine/driver.py:13:from orchestrator import (  # noqa: E402,F401
# → 全仓唯一 importer 是 driver.py（兼容 shim）

$ grep -rl "orchestrator" --include='test_*.py' Plugins/ops/tests/
test_verdict_and_report.py / test_guard.py / test_loop_uniqueness.py /
test_ledger_rounds.py / test_code_map.py / test_task_split.py
```

`scripts/gen_code_map.py` 对它的定位是「**循环拥有者**：iterate 控制流 + CLI（可 fake 单测）」；`test_code_map.py::test_engine_layer_has_no_cli_entry_except_loop` 把它列进 `CLI_OK` 白名单。

#### ⑥ `Plugins/ops/engine/driver.py`（21 行）—— 纯兼容 shim

```sh
$ cat Plugins/ops/engine/driver.py        # 全文 21 行，只有 docstring + 一行 from orchestrator import (...)
"""兼容 shim：迭代驱动的实现已迁到 `orchestrator.py`。……新代码请直接 import `orchestrator`。"""

$ grep -rn "_driver_test" Plugins/ops/tests/test_driver_fake.py
11:    "_driver_test", str(ROOT / "Plugins/ops/engine/driver.py"))
# → 唯一「调用者」是测试按路径加载它；它自己再转发到 orchestrator
```

`scripts/gen_code_map.py` 定位：「兼容 shim：转发到 orchestrator（旧命令/测试仍可用）」。

### 2.3 性质判定汇总（比「删不删」重要）

| 文件 | 性质 | 依据 |
|---|---|---|
| `advance.py` | **设计好没接入口** | 能力完整（批跑 top-K / forge / 门 / replan / 停）+ 42 用例，但只靠 `status` 打印命令暴露 |
| `coordinate.py` | **设计被新方案吸收**（nextstep 12 类），未接入口 | `docs/architecture/ARCH-COORDINATOR.md` §5：「不是新建文件，是 nextstep.py 扩展」 |
| `self_evolve.py` | **设计好没接入口** | 世代封存契约（MANIFEST/sha256）是 `loop.py promote` 缺的一半；D4 唯一机制 |
| `iterate.py` | **在用（CI 冒烟）+ 新旧两套控制流重复** | smoke_e2e 调用；与 orchestrator 职责重叠 |
| `orchestrator.py` | **当前实现本体**（被旧名 shim 包着） | driver.py 的实现已迁到这里；有 fake 单测 |
| `driver.py` | **被取代（只剩兼容层）** | 21 行，全部转发；唯一消费方是 test_driver_fake.py |

---

## 3. B 类：过期 / 陈旧文档

> 判断标准：**是否还有被其他文件引用**（`grep -rn <stem>`）+ **自身是否声明 SUPERSEDED/PARTIAL** + **内容数字是否已过期**。
> 注意：`updates/README.md` 的约定是「handoff 是快照，旧的保留（带日期）」——所以「旧」不等于「该删」，本清单只把**明确被取代**或**一次性快照**列为归档候选。

### 3.1 自己声明了 SUPERSEDED / PARTIAL 的（10 个，177 行）

| 路径 | 行数 | 最后修改 | 引用它的文件 | 建议处置 | 删了会坏什么 |
|---|---|---|---|---|---|
| `updates/handoff/RESULT-DISPATCH3-2026-11-29.md` | 16 | 2026-12-01 | `DISPATCH3-...md`（原文） | `保留` | 它是「未闭环清单」的结账凭证（原文写「标记出来，账才是平的」）；删了会让 9 份未闭环 dispatch 重新看起来在进行中 |
| `RESULT-DISPATCH6-2026-11-29.md` | 16 | 2026-12-01 | `DISPATCH6` | `保留` | 同上 |
| `RESULT-DISPATCH7-2026-11-30.md` | 16 | 2026-12-01 | `DISPATCH7` | `保留` | 同上 |
| `RESULT-DISPATCH9-2026-11-30.md` | 16 | 2026-12-01 | `DISPATCH9` | `保留` | 同上 |
| `RESULT-DISPATCH10-2026-11-30.md` | 16 | 2026-12-01 | `DISPATCH10` | `保留` | 同上 |
| `RESULT-DISPATCH11-2026-11-30.md` | 16 | 2026-12-01 | `DISPATCH11` | `保留` | 同上 |
| `RESULT-DISPATCH12-2026-11-30.md` | 16 | 2026-12-01 | `DISPATCH12` | `保留` | 同上 |
| `RESULT-DISPATCH15-2026-11-30.md` | 16 | 2026-12-01 | `DISPATCH15` | `保留` | 同上 |
| `RESULT-DISPATCH25-2026-12-01.md` | 16 | 2026-12-01 | 无（0） | `保留` | 同上（唯一 0 引用的 stub） |
| `RESULT-DISPATCH24-2026-12-01.md` | 33 | 2026-12-01 | `DISPATCH24` | `保留` | 标 PARTIAL，记录「哪部分被后续覆盖」；删了会丢交接信息 |

> 结论：这 10 个**不建议删**。它们总共只有 177 行，是「账平」的凭证；删除的收益接近 0。

### 3.2 事实被取代、但自己没标 SUPERSEDED 的

| 路径 | 行数 | 最后修改 | 被谁取代 | 引用情况 | 建议处置 | 风险 |
|---|---|---|---|---|---|---|
| `updates/handoff/DESIGN-OPTIMIZE-III-2026-12-02.md` | 242 | 2026-12-02 | `DESIGN-OPTIMIZE-IV-2026-12-02.md`（「前三版迭代后固化」） | **全仓 0 引用**（full stem 与 bare stem 都是 0；IV 也不点名它） | `归档`（移到 `updates/engineering-iteration/roadmap-history/`，或最小动作：顶部加 SUPERSEDED 横幅指向 IV） | 无代码依赖；仅损失「自研层设计演进」的一段过程记录 |
| `updates/handoff/PLAN-OPTIMIZE-2026-12-01.md` | 279 | 2026-12-01 | `ROADMAP-CLOSE-THE-LOOP-2026-12-01.md` 明写「本文取代：PLAN-OPTIMIZE-2026-12-01.md 的优先级排序」 | 2 处（`DISPATCH25`、`test_guard.py` 注释） | `标记 deprecated`（顶部加取代横幅，指向 ROADMAP） | 无运行风险；`test_guard.py` 只引用其名称作设计出处注释 |
| `updates/handoff/DISPATCH3-2026-11-29.md` | 132 | 2026-11-29 | ROADMAP（明确取代 DISPATCH 3/6/7/9/15/25 的优先级） | 1（对应 RESULT） | `归档` | 无；被取代的事实在 ROADMAP §0 + 9 份 RESULT stub 里已记账 |
| `updates/handoff/DISPATCH6-2026-11-29.md` | 118 | 2026-11-29 | 同上 | 2 | `归档` | 同上 |
| `updates/handoff/DISPATCH7-2026-11-30.md` | 235 | 2026-11-29 | 同上 | 2 | `归档` | 同上 |
| `updates/handoff/DISPATCH9-2026-11-30.md` | 265 | 2026-12-01 | 同上 | 4（含 `PLAN-WRONG-CARD`） | `归档` | 同上 |
| `updates/handoff/DISPATCH15-2026-11-30.md` | 216 | 2026-12-01 | 同上 | 1（对应 RESULT stub） | `归档` | 同上 |
| `updates/handoff/DISPATCH25-2026-12-01.md` | 42 | 2026-12-01 | 同上 | 2 | `归档` | 同上 |

> 小计：8 个文件 / 1,529 行。**归档 = 移动，不是删除**；建议统一移到 `updates/handoff/archive/`（新建目录）并在 `updates/README.md` 写明归档规则。

### 3.3 内容已过期、但应「保留并修」的（不是删）

| 路径 | 行数 | 最后修改 | 过期点（证据） | 建议处置 | 该怎么改（改动 <20 行） |
|---|---|---|---|---|---|
| `docs/map.md` | 288 | 2026-11-27 | 第 7 行自称「2026-11-23 实测快照：159 个 SKILL.md / 46 张 atlas 卡 / … / 70 个 scripts」，当前实测 **169 / 58 / 83** | `标记 deprecated`（顶部加「历史快照，当前状态看 `docs/CODE_MAP.md` + `docs/architecture/ARCHITECTURE.md`」） | 3 行横幅；或整体归档（见 §3.4） |
| `docs/architecture/ARCHITECTURE.md` | 490 | 2026-12-02 15:53 | A-1 写「`status`/`next` **0 处提及** `advance.py`」——但 `loop.py` 在 16:31 的提交 `4bde7ac` 已加 `status`/`next` 打印 advance 命令（`loop.py:1987`、`2064-2070`）；A.2 写「70 个脚本」，实际 83 | `保留`（修 3 处） | ① A-1 改为「已暴露（文案层），代码级入口未接」；② A-2 补 coordinate 判定；③ 70→83。**不要整体重写**，它是当前架构主文档 |
| `docs/judgment/DEBT.md` | 1,195 | 2026-11-27 | ① D1 写「`ab.py` 有 7 份且没有两份相同」——实测 **16 份**，其中 4 份 + 2 份字节相同（见 §4.3）；② 章节号重复：`D14`×2、`D15`×2、`D24`×5；③ 最高到 D24，但 `CLAUDE.md:37` 写「技术债 D1–D11」 | `保留`（修） | ① D1 数字更新为 16（并注明已出现字节相同的副本，D1 的护栏快被突破）；② D14/D15/D24 加 `-1/-2/更新/收尾` 后缀去重；③ `CLAUDE.md` 的 D1–D11 → 「D1–D24（见 DEBT.md）」 |
| `CLAUDE.md` | 49 | 2026-12-02 | 第 37 行「技术债 D1–D11」落后于 DEBT.md 实际 D1–D24 | `保留`（改 1 行） | 同上 |
| `updates/README.md` | 34 | 2026-11-27 | 「索引」只列 `HANDOFF-2026-11-25` 一篇 handoff，目录下现 132 篇；未提 `handoff/` 里 SUPERSEDED/PARTIAL 约定、也未提归档规则 | `保留`（改） | 把「索引」段改成「目录约定 + 归档规则 + 从哪里开始读（STATUS/HANDOFF 最新）」；不要再维护全量索引 |

### 3.4 一次性快照 / 0 引用（归档候选）

| 路径 | 行数 | 最后修改 | 引用数 | 说明 | 建议处置 |
|---|---|---|---|---|---|
| `updates/handoff/INSPECT-0100-2026-12-01.md` | 100 | 2026-12-01 | 0 | 07:00 巡检快照（一次性值班记录） | `归档` |
| `INSPECT-0300-2026-12-01.md` | 104 | 2026-12-01 | 1（`RESULT-ABBA-RUN1` 提及） | 同上 | `归档` |
| `INSPECT-0500-2026-12-01.md` | 102 | 2026-12-01 | 0 | 同上 | `归档` |
| `INSPECT-0700-2026-12-01.md` | 86 | 2026-12-01 | 0 | 同上 | `归档` |
| `INSPECT-1900-2026-11-30.md` | 137 | 2026-12-01 | 0 | 同上 | `归档` |
| `INSPECT-2100-2026-11-30.md` | 117 | 2026-12-01 | 0 | 同上 | `归档` |
| `INSPECT-2300-2026-11-30.md` | 98 | 2026-12-01 | 0 | 同上 | `归档` |
| `updates/handoff/PLAN-OPTIMIZE-2026-11-28.md` | 140 | 2026-11-28 | 0（bare 名会撞 12-01 版） | 已执行完的旧计划（含「撤回 advance 死代码」决定） | `归档` |
| `docs/WEEKLY-2026-11-13.md` | 112 | 2026-11-27 | 0 | 过期周报 | `归档` |
| `docs/SKILL-COMPARISON-SCORE.md` | 186 | 2026-11-27 | 0 | 一次性对比评分 | `归档` |
| `docs/MHC-CORPUS-ASSESS.md` | 107 | 2026-11-27 | 0 | 一次性语料评估 | `归档` |
| `docs/BASELINE-AND-CEILING.md` | 178 | 2026-11-27 | 0 | 已被 `docs/architecture/ENGINE.md` + `DEBT.md` + roofline 卡取代 | `归档` |
| `docs/scorecard-stalls.md` | 13 | 2026-11-29 | 0 | 一次性小笔记 | `归档` |
| `docs/archive/ops-design.html` | 64K | 2026-11-27 | 0 | 设计演示页，无任何入口链接（`architecture.html` 才是被 `ARCHITECTURE.md` 链接的那个） | `归档` |
| `docs/map.md` | 288 | 2026-11-27 | 0 | 见 §3.3（如不修则归档） | `归档`（或按 §3.3 标记 deprecated） |

> 小计：14 个文件 / 1,761 行 + 1 个 64K html（若 `map.md` 一起归档则 15 个 / 2,049 行）。

### 3.5 按约定应保留的历史（不要动）

| 路径 | 数量/行数 | 理由 |
|---|---|---|
| `updates/engineering-iteration/roadmap-history/` | 12 文件 / 4,928 行 | 该目录 `README.md` 明写「设计演进的历史留存，记录每一步为什么这么设计，包括被推翻的想法」→ **保留** |
| `updates/handoff/HANDOFF-2026-11-25/26.md` | 2 文件 / 430 行 | `updates/README.md` 约定「handoff 是快照，旧的保留（带日期）」→ **保留** |
| `updates/handoff/RESULT-P3.0~P3.3-2026-11-28.md`（4 个）+ `P3-CONTRACT.md` | 462 行 | P3 阶段的交付证据（driver 实现史）；虽然实现已搬到 orchestrator，但它们是「当时怎么验收的」记录 → **保留** |
| `docs/arch-html/architecture.html` | 51K | 被 `docs/architecture/ARCHITECTURE.md:3` 链接（「配套的可视化版本」）→ **保留**，但需随 ARCHITECTURE 一起更新 |

---

## 4. C 类：死代码 / 重复实现

### 4.1 方法

```python
# ast 提取全仓（排除 .artifacts/.git/__pycache__/runs）所有 def/async def；
# 统计每个函数名在全仓所有文本文件中的出现次数；
# 「严格死」= 出现次数 == 定义次数（名字只在 def 行出现过，任何 .py/.md/.yaml/.json/.sh 都没再提）
```
产出：全仓 610 个 .py / 6,645 个函数定义；**scoped（`scripts/` + `engine/` + `op-optimize/loop.py`）= 114 文件 / 1,421 个定义**。
另有「同文件内自用」567 个函数 / 9,040 行——那是正常内部实现，不算死代码，不列。

### 4.2 严格死函数（10 个 / 109 行）

| # | 函数 | 位置 | 体行数 | 核实命令 | 建议处置 | 删了会坏什么 |
|---|---|---|---|---|---|---|
| 1 | `decide_metric` | `scripts/efficiency.py:398` | 22 | `grep -rnw decide_metric .` → 1 条（仅 def 行） | `可删（需业主确认）` | 无调用者/无测试/无文档引用。但 docstring 自称「**总入口**：先判 launch 再判 roofline」——若本意是入口，应接进 `loop.py`/`signals.py` 的 bound 判定，而不是删（见 §6.4） |
| 2 | `classify_by_launch` | `scripts/efficiency.py:365` | 31 | 唯一调用点在 `decide_metric` 内（已死）→ 连带死 | `可删（需业主确认）` | 同上；与 #1 是同一条死链 |
| 3 | `build_contract` | `scripts/op_bootstrap.py:373` | 15 | `grep -rnw build_contract .` → 1 条 | `可删（需业主确认）` | 无调用者；`op_bootstrap` 生成 contract 的走的是另一条路径。删了 op_bootstrap 其他用例不受影响（0 测试引用） |
| 4 | `_pairs_by_variant` | `scripts/check_closed_loop.py:149` | 8 | `grep -rnw _pairs_by_variant .` → 1 条 | `可删（需业主确认）` | 函数体是 `return {}` 的空桩（docstring 说要按变体配对，实际没实现）。删了只是删掉一个未实现承诺；建议顺手把 `check_self_vs_engine` 的注释改成「未实现」 |
| 5 | `load_atlas_card` | `Plugins/ops/engine/card.py:322` | 5 | `grep -rnw load_atlas_card .` → 1 条 | `可删（需业主确认）` | 无调用者；与其唯一被调者 `atlas_card_path`(#6) 一起死 |
| 6 | `atlas_card_path` | `Plugins/ops/engine/card.py:317` | 3 | 唯一调用点在 `load_atlas_card` 内 | `可删（需业主确认）` | 同上；`card.py` 是核心模块，但这 8 行是孤立 helper，删后 `card.py` 其余 318 行不受影响 |
| 7 | `supported_params` | `scripts/kernel_scaffold.py:143` | 3 | `grep -rnw supported_params .` → 1 条 | `可删（需业主确认）` | 无调用者；`defaults()`/`parse_params()` 是实际在用的同族函数 |
| 8 | `apply_overlay` | `scripts/explore.py:75` | 3 | `grep -rnw apply_overlay .` → 1 条 | `可删（需业主确认）` | 无调用者；它只是 `ledger.write_overlay` 的转发壳，而 `advance.py:378`、`engine/cli.py:93` 都直接调 `write_overlay` → 删壳无影响 |
| 9 | `_change_name` | `Plugins/ops/engine/ablate.py:353` | 2 | `grep -rnw _change_name .` → 1 条 | `可删（需业主确认）` | 2 行等价于 `_method_id(m)` 的别名，无调用者 |
| 10 | `_render_standings` | `Plugins/ops/engine/selfdev.py:1046` | 17 | `grep -rnw _render_standings .` → 1 条 | `可删（需业主确认）` | 无调用者（`selfdev` 的 CLI 面在 `loop.py diagnose`；渲染走 `toolbox`/`status`） |

**合计：10 个函数 / 109 行。** 其中 8 个「严格死」（75 行）+ 2 个「因唯一调用者已死而连带死」（`classify_by_launch` 31 + `atlas_card_path` 3 = 34 行）。

> 删除方式建议：一次性 commit，`git grep` 复验后按文件删段落；**不建议**只删函数留下注释。删除后跑 `python3 -m pytest Plugins/ops -q`（约 3 分钟）+ `python3 -I scripts/gen_code_map.py --check`。

### 4.3 重复实现

| 对象 | 现状 | 证据 | 建议处置 | 风险/说明 |
|---|---|---|---|---|
| `Plugins/ops/skills/*/bench/ab.py` | **16 份 / 3,009 行**，其中 4 份字节完全相同、2 份字节完全相同 | `sha256sum` 分组：4× `087fc50…`（gemm-bf16 / fused-add-rmsnorm / fusion-rmsnorm-rope / fusion-add-rmsnorm-quant，各 232 行）；2× `743d8ab…`（gated-add / silu-mul，各 167 行） | `保留`（业主 2026-11-24 裁决「不许再新建第 9 份」；本清单不改代码） | **`docs/judgment/DEBT.md` D1 已过期**（写「7 份且没有两份相同」）。实际 16 份且已出现字节相同副本 → D1 的护栏事实上被突破。建议把 D1 数字与实际清单更新，并把「6 份可归并」记为待决 |
| `updates/handoff/moe-layer-l1-opt-opt/kernels.py` | 215 行，与 `Plugins/ops/skills/op-moe-layer-l1/baselines/kernels.py` **字节相同** | `sha256sum` 两者均 `5d27146…` | `保留`（它是 12-02 opt 跑批的交付证据副本） | 只是重复一份实现；若清理 docs，需保留 REPORT.md 的引用完整性 |
| `Plugins/ops/skills/op-optimize/loop.py` | 30 行 shim（`[deprecated] 已迁到 engine/loop.py`） | 与 `engine/loop.py` diff 不同（首选即 shim）；`test_loop_uniqueness.py` 守它 | `保留`（有意保留 3 个迁移周期，且被测试锁住） | 删了 `test_loop_uniqueness` 红；且外部旧命令失效 |
| `scripts/` 中「同名能力重复」 | `advance.py` / `coordinate.py` / `self_evolve.py` 三个编排器并存；`iterate.py` / `orchestrator.py` 两套控制流 | 见 §2 | 见 §6（接入口/标记，不是删） | 架构歧义 C-1，删除风险高 |

### 4.4 大文件健康度（任务点名关注的 loop.py / iterate.py）

| 文件 | 行数 | 严格死函数 | 说明 |
|---|---|---|---|
| `Plugins/ops/engine/loop.py` | **4,803**（PLAN-CONSOLIDATE 里写的 4,400 已过时） | **0** | 所有 `cmd_*` 都在 4,543–4,777 的 argparse 注册表/handler 表里；没有「定义了没人调」的函数。问题不是死代码，是**体积**（再塞 879 行 advance 会失控——PLAN 的判断正确） |
| `Plugins/ops/engine/iterate.py` | 903 | 0 | 全部函数在文件内被主流程/`cmd_iterate` 使用 |
| `Plugins/ops/engine/selfdev.py` | 1,081 | 1（`_render_standings`，17 行） | 只此一个 |
| `Plugins/ops/engine/ablate.py` | 664 | 1（`_change_name`，2 行） | — |

### 4.5 标记行统计（TODO / FIXME / deprecated / 已迁移 / 旧名 / legacy）

scoped 范围内共 **42 行 / 12 个文件**，主要是「历史解释」而非待办：

| 文件 | 行数 | 代表性内容 |
|---|---|---|
| `Plugins/ops/engine/loop.py` | 13 | `adopt` 是 `verify` 旧名；`OPS_ARTIFACTS_LEGACY=1` 迁移期兜底 |
| `scripts/op_bootstrap.py` | 9 | 生成模板里的 `TODO:` 占位符（**在生成的卡片里**，不是代码债务） |
| `scripts/check_means.py` | 4 | 「TODO/待定/略 不算写了」的判据 |
| `Plugins/ops/engine/backends.py` | 4 | `deprecated:true` 的卡不再派候选（功能，不是债务） |
| `scripts/rank_impls.py` / `scripts/card_doctor.py` / `scripts/evalrate.py` / `scripts/tool_probe.py` / `engine/signals.py` / `engine/ablate.py` / `engine/orchestrator.py` / `op-optimize/loop.py` | 1-3 各 | 实测/注释语境 |

> 结论：没有「TODO 堆积成灾」的问题；不建议按标记批量清理。

---

## 5. D 类：夹具 / 临时产物

### 5.1 `zz-*` 夹具卡：**没有污染 repo**（复核结论）

```sh
$ git ls-files | grep -E '/zz-|^zz-'          # 0 条（含 zz 的 1 条是 lds_bank_swizzle.md，误命中）
$ git log --all --oneline -- '*zz-*'           # 0 条（历史里也没有）
$ find . -name 'zz-*' -not -path './.artifacts/*' -not -path './.git/*'   # 0 条
$ find .artifacts -maxdepth 2 -name 'zz-*'
.artifacts/local/zz-selfdev-verify_local
.artifacts/local/zz-tmp-verify-all_zz-tmp-verify-all
.artifacts/local/zz-tmp-verify-rounds_zz-tmp-verify-rounds
.artifacts/local/zz-verify-batch1_zz-verify-batch1
```

→ 目前只有 **4 个被 `.artifacts/` 忽略的残留目录**（今天 verify 测试产生，12-02），**不在 git 里**。
建议处置：`可删（需业主确认）`（在 `.artifacts/local/` 下删这 4 个目录；无 git 影响，无引用）。
风险：无。它们是测试夹具卡的 runtime 目录；对应卡片本身已不存在。

#### 5.1.1 并发现场（盘点写入时的活证据）：zz 夹具存在漏进 repo 的竞态窗口

盘点写入期间（2026-12-02 17:43），并发 agent 的新提交 `3d2677b`（`test(flow): 产物链流程测试`）在仓库里**短暂**留下了一个未清理的夹具卡目录（17:44 复核时已被其 `finally` 清理掉，属并发时序竞态，不是稳定存在的残留）：

```sh
$ git status --porcelain        # 17:43 的中间态
?? Plugins/ops/skills/zz-flow-run-eb840c78/     ← 并发 agent 的测试产物（不是本盘点产生）
?? updates/handoff/CLEANUP-INVENTORY-2026-12-02.md

$ ls Plugins/ops/skills/zz-flow-run-eb840c78/
baseline_history.yaml  baselines/  bench/  candidates.yaml  _common.py
contract.yaml  INDEX.md  judge/  knowledge/  roofline_inputs.json  roofline.json  __pycache__/
```

- 该测试自己的注释写着「临时卡一律 finally 清理：`Plugins/ops/skills/` 下只允许出现 `zz-flow-*` 的短暂存在，并让 `ls | grep zz-` 之类的自检变红（今天踩过）」——**它防的事在并发跑测试时仍会出现一个窗口期**（17:43 存在 → 17:44 消失）。
- 本盘点**没有创建、也没有改动**这个目录（`git diff` 为空可证；它 mtime 17:43:48，晚于本盘点的所有写操作；17:44 已消失）。
- 建议（给业主/测试作者）：
  1. 夹具卡一律建在 `tmp_path` 或 `.artifacts/` 下，**不要建在 `Plugins/ops/skills/`**（竞态窗口 = 误提交窗口）；
  2. 若必须建在 repo 内，`.gitignore` 加一行兜底：`Plugins/ops/skills/zz-flow-*/`；
  3. 加一条 CI 自检：跑完测试后 `ls Plugins/ops/skills/ | grep -q '^zz-' && exit 1`。
- 风险：若测试进程被 kill / 并发跑批，`finally` 可能不执行或顺序错乱，夹具就会以 untracked 状态留在工作树，`git add -A` 时被误提交 —— 这正是任务背景里「污染 repo」的机制。

### 5.2 `.artifacts/`：4.9G / 338,481 文件（gitignore 已覆盖）

```sh
$ git check-ignore -v .artifacts/driver/x/workspace/...
.gitignore:52:.artifacts/    ...

$ du -sh .artifacts/* 
1.2M  .artifacts/local
 32K  .artifacts/arm-C
 12K  .artifacts/cron
4.9G  .artifacts/driver
```

| 子目录 | 大小 | 文件数 | 内容 | 建议处置 |
|---|---|---|---|---|
| `.artifacts/driver/*/workspace` | **≈4.9G**（8 个 run 的整仓工作区副本；最大 `p1_op-fusion-rmsnorm-rope_r2` 1.4G、`p1_op-flash-mla_r1` 1.2G） | ~338k | `driver.py` 每轮拉的整仓副本 + 编译产物（含 10,439 个 `.pyc`、73,545 个 `.md`、63,202 个 `.py`） | `可删（需业主确认）` |
| `.artifacts/driver/records/` | 92K | 12 个 `.jsonl` | **iterate 运行证据**（`iterate-20261128…jsonl` 等）；`scripts/check_closed_loop.py` 的默认 `DEFAULT_RECORDS` 就指这里 | `保留` |
| `.artifacts/local/` | 1.2M | 116（含 55 个 jsonl） | **本地 arm 的权威 runs/loop 账本**（`artifact_dir()` 对仓库内卡片的默认落点，见 `loop.py:622-662`）；含 4 个 zz 残留 | `保留`（仅删 5.1 的 4 个 zz 目录） |
| `.artifacts/arm-C/` | 32K | 4 | C 臂 attempt 目录（证据） | `保留` |
| `.artifacts/cron/` | 12K | 1 | cron 运行留痕 | `保留` |

> **清理建议（需业主确认）**：只删 `*/workspace` 目录，可回收 ≈4.9G；`records/`（92K）与 `local/`（1.2M）保留。
> 删了会坏什么：这些 workspace 是「当时那轮 driver 的整仓快照」，删掉后无法再回放当时的编译/补丁现场；但 `records/*.jsonl` 里的结论与数字仍在，且 workspace 可由 `driver.py --init-workspace` 重建（重建的是当时代码，不是当时现场）。**不影响 git、不影响测试、不影响 CI。**

### 5.3 `roofline.json` / `roofline_inputs.json` 是否该入库？——**该，保留**

```sh
$ git ls-files | grep "roofline" | grep -E "\.json$"
Plugins/ops/skills/op-fused-add-rmsnorm/roofline.json
Plugins/ops/skills/op-fusion-add-rmsnorm-quant/roofline.json
Plugins/ops/skills/op-fusion-rmsnorm-rope/roofline.json
Plugins/ops/skills/op-gemm-bf16/roofline.json
Plugins/ops/skills/op-moe-layer-l1/roofline.json
Plugins/ops/skills/op-moe-layer-l1/roofline_inputs.json
Plugins/ops/skills/op-mqa-logits/roofline.json
Plugins/ops/skills/op-norm-act-swiglu/roofline.json
Plugins/ops/skills/op-rmsnorm-fused/roofline.json
```

- `roofline.json`（8 份）：`loop.py::bottleneck_problems`、`engine/floor.py` 的「天花板」唯一取数链；属于**卡片的派生但需入库**的数据（否则 floor/remaining 全失效）。→ `保留`
- `roofline_inputs.json`（1 份，`op-moe-layer-l1`，2.4KB）：`Plugins/ops/skills/op-roofline/derive.py:140-149` 明确读它（`derive.py -C <卡> --shape` 的模型输入，且自带 `note` 说明「measured_us/achievable_tf 必须带来源；null=未知不是 0」）。→ `保留`
- 风险：删 `roofline_inputs.json` 只影响该卡 `derive.py` 自动取参（需改 `--model-args` 显式传）；删 `roofline.json` 会让该卡 floor/remaining 判据失效。

### 5.4 `__pycache__` / `.pytest_cache` / 运行目录的 gitignore 核查

```sh
$ cat .gitignore
__pycache__/            # line 15
*.pyc
.pytest_cache/
...
**/runs/                # line 5（各卡运行记录不入库）
.artifacts/             # line 52

$ git check-ignore -v scripts/__pycache__
.gitignore:15:__pycache__/   scripts/__pycache__
$ git check-ignore -v Plugins/ops/skills/op-silu-mul/runs/loop/x.jsonl
.gitignore:5:**/runs/        Plugins/ops/skills/op-silu-mul/runs/loop/x.jsonl
```

- 磁盘上有 20+ 个 `__pycache__` 目录（含 `engine/`、`scripts/`、各 skill），全部被忽略、无 tracked `.pyc`（`git ls-files | grep '\.pyc'` = 0）。
- `.pytest_cache/` 存在且被忽略。
- `git status --ignored` 共 63 条 ignored 条目（`.artifacts/`、`.pytest_cache/`、各 `__pycache__/`、若干 `runs/`）。
- 建议处置：`可删（需业主确认）`（清 `__pycache__`/`.pytest_cache` 无风险、会自动重建，释放空间很小）；**优先级低**。

### 5.5 `memory/ledger.jsonl`：**没有被测试污染，但有 5 条合成记录**

```sh
$ wc -l memory/ledger.jsonl
98 memory/ledger.jsonl          # 181KB

$ grep -c "tmp" memory/ledger.jsonl
0                                # 无 tmpXXXX 测试卡污染

$ grep -oE '"card": "[^"]*"' memory/ledger.jsonl | sort | uniq -c | sort -rn
39 op-moe-gating-curated / 13 op-fused-add-rmsnorm / 11 op-gemm-fp8 /
10 op-silu-mul / 10 op-moe-topk-gating / 4 op-x / 3 op-rmsnorm-fused /
3 op-fusion-rmsnorm-rope / 2 op-norm-act-swiglu / 2 op-gated-add / 1 op-demo
```

- `MEMORY_WRITE` 开关在 `engine/loop.py:90`，测试（`test_loop/test_json_contract/test_probe_cli`）都显式置 `False`；`memory/README.md` 规定只有 `loop.py` 能写。→ 今天没有测试污染。
- 但 `op-x`×4（ts `2026-10-28T10:00:00`，与 `a3c28a5`「memory 首写」一起进库）+ `op-demo`×1 是**合成/fixture 记录**（数字与任何真实卡无关）。`test_recall.py` 用 `tempfile` 自建 ledger，不依赖这 5 条。
- 建议处置：`可删（需业主确认）`（删这 5 行，98→93 行）。
- 删了会坏什么：`scripts/recall.py` 的跨卡检索会少 5 条可命中记录；这 5 条是假数据（`op-demo`/`op-x`），保留反而会让检索结果带上不可引用的 citation。**不影响任何测试**（已核实 test_recall 不读真文件）。

### 5.6 其他 tracked 生成物（保留）

| 路径 | 大小 | 说明 | 建议 |
|---|---|---|---|
| `results/abba_*.json/.log` | 88K（17 文件） | 12-01 ABBA 三臂测量原始日志/JSON（证据） | `保留` |
| `docs/scorecard-history.jsonl` | 19K | 计分器历史（生成但入库） | `保留` |
| `docs/state.json`? / `docs/STATE.md` | 2.4K | `scripts/state.py --write` 生成，但入库作看板 | `保留` |
| `sanitize.py` / `lint-baseline.json` / `docs/deadlink-baseline.json` | — | CI 门禁基线（删 = 门禁静默跳过） | `保留` |
| `.scratch/` | 0 文件（空目录） | 临时目录 | 无需处置 |

---

## 6. ★ 特别标注：「该接入口而非删」（比删重要）

> 判断依据：这些代码有设计价值 + 有测试或文档支撑，缺的只是「从唯一入口（`loop.py`）能到达」。

### 6.1 `scripts/advance.py` → 接成 `loop.py advance` 子命令（最高优先，PLAN-CONSOLIDATE 阶段 3）

- **接进哪里**：`Plugins/ops/engine/loop.py` 的 argparse 注册表（`loop.py:4543-4776`）加一个 `advance` 子命令，实现 ≤20 行：`subprocess` 调 `scripts/advance.py`，把 `--max-rounds/--dry-run/--json/--forge` 透传。
- **现状**：`loop.py status`（2064-2070）与 `next`（1987）已经打印 `python3 -I scripts/advance.py --card <卡> --max-rounds 3` → **文案层暴露已完成**，缺的是「一个脚本名」。
- **防环**：advance.py 本来就 `subprocess` 调 `loop.py run`；反向转发不递归（转发仅在 `advance` 子命令路径上，`run` 路径不转发）。验收：`loop.py advance --dry-run` 输出与 `advance.py --dry-run` 一致。
- **收益**：agent 需要记的命令从「6 编排器 + 83 脚本」收敛到 1 个前门（`loop.py`）。
- **不做的代价**：继续依赖「agent 读了 status 输出后自己复制命令」；`review-3` 已证明这正是 12-02 的失败模式。

### 6.2 `scripts/self_evolve.py` → 接进 `loop.py promote` 的封存尾步

- **接进哪里**：`engine/ledger.py::promote`（`loop.py promote` 的实现）在写 `base.json` + `baseline_history.yaml` 之后，追加 `seal`（复用 `self_evolve.py` 的 `--seal` 三段：MANIFEST + sha256 + 编译参数 + 口径 + 实测），落 `reference/sealed/genN/`。
- **为什么该接**：`docs/judgment/DEBT.md` D12 已记录「`self_evolve.py --seal` 应该在封存前检查卡的状态」→ 说明作者仍认为它在链路里；而 D4（代际提升）是计分器唯一缺失的维度，封存是它唯一来源。
- **最小接入**：把 `self_evolve.py` 的 seal/plan/verify 三个纯逻辑函数抽到 `engine/seal.py`（或直接按路径加载），`loop.py promote --seal` 调用；**不必**把 564 行整体搬进 loop.py。

### 6.3 `scripts/coordinate.py` → **不接独立 CLI**（官方路线是 nextstep 扩 12 类）

- **接进哪里**：不接。`docs/architecture/ARCH-COORDINATOR.md`（12-02）明确：「要不要 coordinator？要。但**不是新建文件**——它就是 `nextstep.py` 的扩展（现在只判 7 类，要扩到 12 类）」。coordinate.py 的 `Implementer` 接缝（把「实现变体」变成一次可调用步骤）可并入 `nextstep.py` 的 `implement` 分支。
- **处置**：`标记 deprecated`（顶部加「由 `nextstep.py` 12 类方案取代，仅作历史设计参考」）。**不删**（`docs/architecture/ARCHITECTURE.md` A-2 的原话是「要么暴露，要么删」，既然确定了「不暴露独立 CLI」，下一步才是归档）。
- **若业主坚持保留命令面**：落地形态是 `loop.py do`（ARCH-COORDINATOR §5 第 3 步：判定 + 执行一步），而不是 `coordinate.py`。

### 6.4 `scripts/efficiency.py::decide_metric` → 要么接进 bound 判定，要么删

- 它 docstring 自称「**总入口**：先判 launch，再判 roofline」，但全仓 0 调用；唯一被它调的 `classify_by_launch` 也一起死（§4.2 #1-#2）。
- 判定「launch-bound 还是 roofline-bound」是 `loop.py::bottleneck_problems`/`signals.py` 现在缺的一步（目前 LAUNCH 判定散在注释里）。**接入口 = `loop.py` 的 bound 判定路径**（`bottleneck_problems` 附近，`loop.py:411-466`）。
- 二选一：接（推荐，22+31 行有明确语义）或删（需业主确认）。**不要让它继续以「总入口」的注释存在却无人调用**。

### 6.5 `engine/iterate.py` 的收敛（不是「接入口」是「去重」）

- 现状：在用（CI smoke）。若将来把 `smoke_e2e.py` 的第 2 步改成 `loop.py`/`advance`（`--fake` 模式），并把 `check_closed_loop` 的记录格式迁到 `runs/loop`，iterate 即可归档。
- 前置：`test_iterate_fixes.py`（6 用例）、`test_verdict_and_report.py`（11）、`test_verdict_semantics.py`（4）先迁移或删除；`smoke_e2e` 与 `check_closed_loop` 改调用点。
- 建议：本轮**只标记** `legacy-for-smoke`，不动。

---

## 7. 处置汇总（按四种处置统计）

### 7.1 `保留`

| 类别 | 内容 | 数量 |
|---|---|---|
| A 类 | `advance.py`、`self_evolve.py`、`iterate.py`、`orchestrator.py`（其中 3 个建议接入口/标记状态） | 4 |
| B 类 | 10 个 SUPERSEDED/PARTIAL 结账凭证；`HANDOFF-11-25/26`；`roadmap-history/`；P3 系列；`architecture.html`；`docs/architecture/ARCHITECTURE.md`、`DEBT.md`、`CLAUDE.md`、`updates/README.md`（保留但需修） | 10 + 2 + 12 + 5 + 1 + 4 |
| C 类 | 16 份 `bench/ab.py`；handoff kernels 副本；`op-optimize/loop.py` shim | 3 组 |
| D 类 | `roofline*.json`（9）；`.artifacts/driver/records`；`.artifacts/local`；`.artifacts/arm-C`、`cron`；`results/`、`scorecard-history.jsonl`、CI 基线 | 9 + 5 组 |

### 7.2 `标记 deprecated`

| 路径 | 标记文案（建议） | 行数 |
|---|---|---|
| `Plugins/ops/engine/driver.py` | 「兼容 shim，新代码 import `orchestrator`；保留至旧测试迁移完成」 | 21 |
| `scripts/coordinate.py` | 「设计已由 `nextstep.py` 12 类方案取代（见 `docs/architecture/ARCH-COORDINATOR.md`），仅作历史参考」 | 462 |
| `updates/handoff/PLAN-OPTIMIZE-2026-12-01.md` | 「优先级排序已被 `ROADMAP-CLOSE-THE-LOOP-2026-12-01.md` 取代」 | 279 |
| `docs/map.md` | 「2026-11-23 历史快照；当前看 `docs/CODE_MAP.md` / `docs/architecture/ARCHITECTURE.md`」 | 288 |
| 合计 | | 1,050 |

### 7.3 `归档`（移动到 `updates/handoff/archive/` 或 `roadmap-history/`，**不是删除**）

| 组 | 文件数 | 行数 |
|---|---|---|
| `DESIGN-OPTIMIZE-III` + `PLAN-OPTIMIZE-2026-11-28` | 2 | 382 |
| 被 ROADMAP 取代的 `DISPATCH 3/6/7/9/15/25` | 6 | 1,008 |
| `INSPECT-*` 值班快照 | 7 | 744 |
| `docs/` 一次性产物（`map.md` 若归档、`WEEKLY-11-13`、`SKILL-COMPARISON-SCORE`、`MHC-CORPUS-ASSESS`、`baseline-and-ceiling`、`scorecard-stalls`） | 6 | 884 |
| `docs/archive/ops-design.html` | 1 | 64K |
| **合计** | **21 个 .md + 1 html** | **3,018 行 + 64K** |

### 7.4 `可删（需业主确认）`

| 对象 | 规模 | 影响 |
|---|---|---|
| 10 个死函数（§4.2） | 109 行 | 不影响任何调用者/测试；需跑全量 pytest + code_map 校验 |
| `.artifacts/driver/*/workspace` | **≈4.9G / ~338k 文件** | 不影响 git/CI/测试；丢失「当时现场」，records 仍在 |
| `.artifacts/local/` 下 4 个 `zz-*` 残留目录 | 数十文件 | 无影响 |
| `memory/ledger.jsonl` 中 5 条合成记录（op-x×4、op-demo×1） | 5 行 | `recall.py` 少 5 条假数据命中；无测试依赖 |
| `__pycache__/`、`.pytest_cache/` | 20+ 目录 | 无影响，自动重建 |
| **合计** | 约 4.9G + 109 行代码 + 5 行数据 | |

> 注：`git ls-files` 里的 1,912 个文件**没有一个是建议直接删除的**。本清单的立场是「先接入口 / 先标注 / 先归档」，删只删死函数和运行时产物。

---

## 8. 执行风险与前置条件（给下一步动手的人）

1. **删任何被 `docs/CODE_MAP.md` 收录的 `.py` 会直接红 CI**：
   `Plugins/ops/tests/test_code_map.py::test_every_listed_path_exists` 断言「地图里每个路径真实存在」。删文件必须同时改 `scripts/gen_code_map.py` 的 `GROUPS` 并重跑它（`python3 -I scripts/gen_code_map.py`）。
2. **`engine/` 的 CLI 白名单**：`test_code_map.py::test_engine_layer_has_no_cli_entry_except_loop` 的 `CLI_OK` 含 `driver.py/orchestrator.py/iterate.py`。删这些文件要同步改白名单。
3. **`install.sh` 会把 `scripts/` 同步进安装态的 `_dcu-toolkit-shared/`**（`install.sh:531-541`）。删脚本会改变安装包内容；归档脚本（移走）也会让安装态缺失该文件 —— 归档前确认安装态是否需要。
4. **文档命令死链门禁只看「新增」**：`docs/deadlink-baseline.json` 已把 12 条历史死链（含 `scripts/branch_explore.py`、`scripts/ledger.py`、`scripts/sediment.py`、`skill/Plugins/ops/../scripts/advance.py` 等）钉进基线。**把文档里的命令改对不会红，写错新命令会红**——所以 §3.3 的文档修正可以放心做。
5. **本轮不要删任何编排器**：`PLAN-CONSOLIDATE-2026-12-02.md` §4 明写「删任何编排器」是明确不做项（业主「删除还需谨慎」）。
6. **删死函数后必须跑**：`python3 -m pytest Plugins/ops -q`（约 3 分钟）+ `python3 -I scripts/gen_code_map.py --check`（若生成器有该模式；否则重跑后 `git diff docs/CODE_MAP.md` 应为空）。
7. **并发注意**：盘点期间其他 agent 仍在提交（HEAD 从 `923688b` → `59cd968`）。动手清理前先 `git pull --rebase`/确认 HEAD，避免按本清单行号操作时错位。

---

## 9. 自证：只新增了本文件

> 写入本文件后立即执行（与写入同一批命令）：

```sh
$ cd /workspace/tookit-skills
$ git status --porcelain                            # 2026-12-02 17:44 最终复核
?? updates/handoff/CLEANUP-INVENTORY-2026-12-02.md  ← 本盘点唯一产物（status entries = 1）
$ git diff --stat          # 空（没有任何既有 tracked 文件被修改）
$ git diff --cached --stat # 空（没有暂存任何东西）
$ git rev-parse --short HEAD
3d2677b
```

（文件完整性：写入侧已比对 `sha256sum` 与本机源文件一致；此处不硬编码哈希，避免「改一次文件哈希就作废」的自指问题。）

- **本盘点只新增 `updates/handoff/CLEANUP-INVENTORY-2026-12-02.md` 一个文件**；对既有文件 0 修改、0 删除、0 暂存。
- 中间态（17:43）并发 agent 的 flow 测试曾短暂留下 `Plugins/ops/skills/zz-flow-run-eb840c78/`（见 §5.1.1），17:44 已由其 `finally` 清理；**不是本盘点产生，也未被我改动**。最终 `git status` 只剩本文件。
- 全仓没有 `rm` / `git rm` / `mv` 痕迹；`.artifacts/` 等 ignored 条目与盘点开始时一致（本次只 `du`/`find` 只读访问过）。
- 另一仓库 `/workspace/toolkit-opbench` 工作树干净（`git status --porcelain` 空），未被触碰（只读 grep 过 `harness/arms/c.py`）。


---

## 附录 A：本次「无人调用」核实的完整命令清单

```sh
# 1) 文件名/模块名出现处（排除 .artifacts/.git/__pycache__）
grep -rn --exclude-dir=.artifacts --exclude-dir=.git --exclude-dir=__pycache__ \
  --include='*.py' --include='*.md' --include='*.yml' --include='*.yaml' \
  --include='*.sh' --include='*.json' "<name>" .

# 2) import 关系（按路径加载的也要查 _engine()/sibling()/文件名）
grep -rn --include='*.py' -E "_engine\(\"<name>\"\)|sibling\(\"<name>\"\)|<name>\.py" .

# 3) 子进程调用
grep -rn --include='*.py' --include='*.sh' --include='*.yml' -E "python3? .*<name>\.py" .

# 4) CI
grep -rn "advance\|coordinate\|self_evolve\|iterate\|orchestrator\|driver" .github/ .gitlab-ci.yml

# 5) 测试归属
grep -rln --include='test_*.py' "<name>" Plugins/ops/tests/

# 6) 入口/暴露面
grep -rn "add_parser(" Plugins/ops/engine/loop.py
grep -rn "scripts/[a-z_]+\.py" /workspace/toolkit-opbench/harness/arms/c.py

# 7) 文档引用数（Python 精确匹配 stem）
#    → 见 §3 每行的「引用数」；方法：对每个 doc 的 stem 做全仓 .md/.py/.yml/.json/.sh 全文匹配
```

## 附录 B：6 个编排器「性质」的原始出处（供人审复核）

| 出处 | 断言 | 本次核实 |
|---|---|---|
| `updates/handoff/PLAN-CONSOLIDATE-2026-12-02.md` §1 | 「advance.py 被 coordinate.py、check_means.py 调用」「CI=1」 | ❌ 两处都不成立（仅 docstring；CI 只有注释） |
| 同上 | 「iterate.py 无人调用」 | ❌ 不成立（smoke_e2e.py 调用，进 CI smoke job） |
| 同上 | 「coordinate + self_evolve + iterate + orchestrator 约 2300 行无调用者」 | ⚠️ 数字接近（462+564+385=1411 无调用者；iterate 903 有 CI 调用） |
| `docs/architecture/ARCHITECTURE.md` A-1 | 「status/next 0 处提及 advance」 | ❌ 已过期（12-02 16:31 的 `4bde7ac` 加了打印） |
| `docs/architecture/ARCHITECTURE.md` A-3 | 「17 门禁 + 12 测量 + 8 评分器 0 处提及」 | ⚠️ 部分已修（`engine/toolbox.py` 已按 stage 暴露 3-5 条） |
| `docs/architecture/ARCHITECTURE.md` A.9 | 「24 模块 + 70 脚本，说明书只给 2.9%」 | ⚠️ 数字需更新：24 模块 / **83** 脚本 / 暴露 2/83 = **2.4%**（`harness/arms/c.py` 仍只提 `advance.py` 与 `op_bootstrap.py` 两个） |
| `docs/architecture/ARCH-COORDINATOR.md` §5 | 「coordinator 不新建文件，是 nextstep 扩 12 类」 | ✅（这是 coordinate.py 的处置依据） |
| `docs/judgment/DEBT.md` D1 | 「ab.py 有 7 份且无两份相同」 | ❌ 已过期（16 份，含 4 份+2 份字节相同） |

---

*本清单由 cleanup-audit 生成；所有结论可用附录 A 的命令在 HEAD `59cd968` 上复现。*
