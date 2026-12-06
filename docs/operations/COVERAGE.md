# COVERAGE · 关键模块覆盖率守门（T2）

> **一句话**：测试分层（默认 unit / 完整套件）与测试去重都是为了「跑得快、迭代快」；
> 代价必须盯住——**完整套件对关键模块的行覆盖不得比 main 基线下降 > 2pt**。
> 判定统一走 `scripts/coverage_check.py`（读 `coverage json` + 阈值表，红则 `rc≠0`）。

配套文档：[`TESTING.md`](TESTING.md)（三层测试在哪跑、按什么顺序跑）。

---

## 0. 结论速览（2026-12-06）

| 项 | 数字 | 判定 |
|---|---|---|
| 基线（main `d41882a`，完整套件 2242 个） | 23 个关键模块行覆盖：engine 53.7–89.3% / pipeline 64.9–100% / ops_gate 48.3% | 见 §3 |
| 分层后复测（T0 `wip/test-tiers` @`4e8ba2d`） | 默认 unit **450 collected / 450 passed / 44.0s**；完整套件 **2242**，失败集与基线**逐 ID 一致** | ✅ 无下降 |
| 完整套件覆盖 Δ（分层 vs 基线） | **23/23 模块 Δ=0.00pt**，最大下降 0pt（验收线 2pt） | ✅ 全绿 `rc=0` |
| 去重后复测（T1 `wip/test-dedupe` @`3b646b0`） | collected 2242→2176（0 删除，item 收拢）；完整套件 **20F/2145P/9S/2xf**；**23/23 模块 Δ=0.00pt** | ✅ 全绿 `rc=0` |
| 守门工具 | `scripts/coverage_check.py`：阈值表（=基线-2pt）+ `--baseline` Δ + `--json/--markdown`，红 `rc=1`，15 条自测 | ✅ |

**给合并流程的一句话**：合并测试分层/去重分支前，用 §5 的命令在**完整套件**上跑一次
coverage + `coverage_check.py`；`rc=0` 才合。

---

## 1. 为什么需要这个门

分层（T0：把 integration/char 移出默认道）和去重（T1：合并重复用例）都只应改变
**跑测试的组织方式**，不应改变**测试对关键模块的覆盖**。但两者都有静默丢覆盖的路径：

| 动作 | 静默丢覆盖的路径 | 这个门怎么拦 |
|---|---|---|
| 文件级 marker（T0） | 整文件被误标成 `integration` → 默认道看不到；若完整套件也没跑，覆盖没人看 | 完整套件重测 + 关键模块阈值 |
| 去重/合并（T1） | 合并时删掉了某条「等价」用例，但实际断言更强的那条没覆盖到 | 完整套件对关键模块逐文件比 Δ |
| 关键模块重构（P3/P5） | 逻辑搬进子包/改名，旧覆盖点没了却没人发现 | 模块从 coverage json 消失 = 红 |

**范围**（任务书 task-114）：`Plugins/ops/engine/{loop,nextstep,persist,escalation,perf_targets,perf_evidence,deliverable}.py`、
`Plugins/ops/pipeline/*`、`Plugins/ops/hooks/ops_gate.py`。

---

## 2. 口径（先看这一节，再看数字）

1. **测的是 in-process 行覆盖**：`coverage run -m pytest ...`。
   子进程里的代码（E2E 调 `loop.py` 子进程、编译器、真臂）**不计入**；
   所以这是「进程内可测部分」的下界，不是全链路覆盖。
2. **只用「完整套件」做验收**：默认 unit 套件覆盖单独记录（它天然比完整套件低，
   不用于判定）；完整套件 = 不按层过滤的全量 pytest。
3. **基线口径固定**：`main d41882a` + 容器 `qwen38-yuebin-dflash2` +
   下列命令。换形状/换过滤/换 Python 版本，数字都不可直接比。
4. **2pt 余量**：覆盖对测试顺序、flaky、并发负载有小抖动（实测 ≤1pt），
   验收线留 2pt 吸收正常抖动；不是给「真掉覆盖」留空间。

### 2.1 完整套件 + coverage 的命令（容器内，仓库根）

```bash
# 1) 完整套件（单元 + hooks + 根契约测试；E2E 另跑，见 TESTING.md）
COVERAGE_FILE=/tmp/.coverage-full \
python3 -m coverage run \
    --source=Plugins/ops/engine,Plugins/ops/pipeline,Plugins/ops/hooks \
    -m pytest -q Plugins/ops/tests Plugins/ops/hooks tests --ignore=tests/e2e \
    -p no:cacheprovider > /tmp/cov-full.pytest.log 2>&1

# 2) 产出 coverage json（守门输入）
python3 -m coverage json -o /tmp/cov-full.json --pretty-print

# 3) 守门
python3 -I scripts/coverage_check.py --coverage-json /tmp/cov-full.json
```

> `--source=` 限定关键路径：只测这些文件，overhead 小、json 干净。
> coverage 未预装时：`pip3 install coverage`（容器内已验证 7.16.2）。
> **T0 分支之后**：默认 `pytest` 会带 `-m "not integration and not char ..."`，
> 跑完整套件必须显式 `-m "not __never__"` 覆盖它（T0 的 `run_unit_container.sh --full` 已封装）。

### 2.2 为什么不用子进程覆盖

E2E（`tests/e2e`，27 条）走 `subprocess` 调 `loop.py`，`coverage` 默认不跨进程统计；
要用 `COVERAGE_PROCESS_START` + `sitecustomize` 覆盖子进程，收益小、复杂度高，
且 E2E 不参与 T2 验收（T2 验收对象是「完整单元套件」）。**明确排除**，不假装统计。

### 2.3 两种「完整套件」口径

| 口径 | 路径 | collected（main） | 说明 |
|---|---|---:|---|
| **A：显式路径**（本门验收口径） | `Plugins/ops/tests Plugins/ops/hooks tests --ignore=tests/e2e` | **2242** | 与 main 基线可直接比；T0 的 `--full` 之前也用它 |
| **B：testpaths**（T0 `--full`） | `Plugins/ops tests`（pytest.ini） | **2333** | = A + 27 E2E（子进程，不计覆盖）+ 64 skills 卡测试 |

本门的阈值按 **A 口径**标定；B 口径复测见 §4.2 附注（补测 skills+e2e 后 Δ 同为 0）。

---

## 3. 基线（main `d41882a`，完整套件 A 口径）

环境：容器 `qwen38-yuebin-dflash2`，Python 3.10.12，pytest 9.1.1，coverage 7.16.2，
2026-12-06；**多轨并发负载下跑**（该窗口同时有 4–7 个全量 pytest 在跑，
数字只看覆盖，耗时不可比）。

- collected：**2242**（不含 E2E；含 E2E 为 2269）
- 结果：**20 failed / 2211 passed / 9 skipped / 2 xfailed**（1284.01s）
  - 失败 = TESTING.md §3.4 的既有红 + 并发窗口下的顺序敏感用例
    （12 个 `test_characterization` 快照、`test_p4c_blocked` 2 个、
    `test_scheduler_shadow`/`test_stage_registry` 3 个）；
    **失败的用例照样执行代码**，覆盖口径不受影响（见 §7-3）。
- 耗时：1284s（并发窗口；低负载基线见 TESTING.md §3.4 = 762s）

### 3.1 关键模块行覆盖（基线）

| 模块 | stmts | 覆盖% | 阈值%（=基线-2） |
|---|---:|---:|---:|
| Plugins/ops/engine/loop.py | 272 | 89.34 | 87.3 |
| Plugins/ops/engine/nextstep.py | 336 | 88.39 | 86.3 |
| Plugins/ops/engine/persist.py | 24 | 87.50 | 85.5 |
| Plugins/ops/engine/escalation.py | 1103 | 88.94 | 86.9 |
| Plugins/ops/engine/perf_targets.py | 810 | 83.46 | 81.4 |
| Plugins/ops/engine/perf_evidence.py | 348 | 82.47 | 80.4 |
| Plugins/ops/engine/deliverable.py | 750 | 53.73 | 51.7 |
| Plugins/ops/pipeline/blackboard.py | 1027 | 87.24 | 85.2 |
| Plugins/ops/pipeline/command.py | 64 | 92.19 | 90.1 |
| Plugins/ops/pipeline/compose.py | 228 | 87.28 | 85.2 |
| Plugins/ops/pipeline/contracts.py | 601 | 87.85 | 85.8 |
| Plugins/ops/pipeline/decision.py | 357 | 91.60 | 89.5 |
| Plugins/ops/pipeline/executor.py | 496 | 86.29 | 84.2 |
| Plugins/ops/pipeline/__init__.py | 4 | 100.00 | 98.0 |
| Plugins/ops/pipeline/producers.py | 107 | 89.72 | 87.7 |
| Plugins/ops/pipeline/render.py | 280 | 93.57 | 91.5 |
| Plugins/ops/pipeline/rules.py | 30 | 86.67 | 84.6 |
| Plugins/ops/pipeline/scheduler.py | 247 | 86.23 | 84.2 |
| Plugins/ops/pipeline/shadow.py | 1044 | 66.95 | 64.9 |
| Plugins/ops/pipeline/stage_registry.py | 290 | 83.79 | 81.7 |
| Plugins/ops/pipeline/stop_policy.py | 338 | 90.83 | 88.8 |
| Plugins/ops/pipeline/task_registry.py | 487 | 85.42 | 83.4 |
| Plugins/ops/hooks/ops_gate.py | 1318 | 48.25 | 46.2 |

> 阈值 = `floor10(基线 - 2.0)`，已固化进 `scripts/coverage_check.py::KEY_MODULES`
> （那 23 行是**数字真源**，本表与其保持一致；改基线走 §6 流程）。

### 3.2 附加观测（不守门）：`engine/persist/` 拆分后的实现体

`persist.py` 是 P3 拆分后的门面（24 stmts），实现体在子包里。任务书只要求守门面，
子包数字列在这里便于人看趋势（**不参与红绿判定**）：

| 模块 | stmts | 覆盖% |
|---|---:|---:|
| persist/__init__.py | 20 | 100.00 |
| persist/assets.py | 68 | 95.59 |
| persist/attempt.py | 79 | 82.28 |
| persist/base.py | 267 | 83.52 |
| persist/brief.py | 163 | 79.14 |
| persist/candidates.py | 316 | 86.71 |
| persist/champion.py | 418 | 80.86 |
| persist/io.py | 144 | 79.17 |
| persist/readback.py | 194 | 60.82 |
| persist/steps_basic.py | 222 | 85.59 |

---

## 4. 分层后 / 去重后复测（验收）

### 4.1 分层复测（T0 `wip/test-tiers` @`4e8ba2d`）

**怎么测的（模拟 + 分支核对）**：T0 push 前，把其工作区未提交快照
（`git diff`：243 文件 = pytest.ini 默认 `addopts` + 241 个测试文件 marker +
`run_unit_container.sh`/`TESTING.md`）apply 到独立 worktree `/workspace/t2-sim`
（base = main `d41882a`）复测——任务书允许「T0 分支未合时模拟 marker」。
T0 push 后核对：分支 `4e8ba2d` 只改 tests / pytest.ini / scripts / docs
（**无 engine/pipeline/hooks 源码改动**）；`pytest --collect-only`
默认 unit **450**、完整 **2242**，与模拟 worktree 的**测试 ID 集合逐行 diff 一致**
（`IDS_IDENTICAL`）→ 模拟测得的覆盖结果对分支成立。

| 套件 | 命令 | collected | 结果 |
|---|---|---:|---|
| 默认 unit（裸 pytest） | `pytest -q Plugins/ops/tests Plugins/ops/hooks tests --ignore=tests/e2e` | **450**（deselect 1792） | **450 passed / 0 failed / 44.0s**（T0 复跑 30.7s，负载差异） |
| 完整套件（--full） | 同路径 + `-m "not __never__"` | **2242** | **20F / 2211P / 9S / 2xf / 1311.4s** |

- 完整套件失败集与基线**逐 ID 一致**（`FAILSET_IDENTICAL`，20/20）——
  分层没有改变执行行为，只改变「默认选哪层」。
- 结论：**分层达标**（默认 ≤500 collected / ≤180s）且**完整套件覆盖无下降**。

### 4.2 完整套件覆盖 Δ（验收结果）

分层后（A 口径）vs 基线（A 口径）逐模块 Δ：

| 模块 | 基线% | 分层后% | Δpt | 状态 |
|---|---:|---:|---:|---|
| Plugins/ops/engine/loop.py | 89.34 | 89.34 | +0.00 | OK |
| Plugins/ops/engine/nextstep.py | 88.39 | 88.39 | -0.00 | OK |
| Plugins/ops/engine/persist.py | 87.50 | 87.50 | +0.00 | OK |
| Plugins/ops/engine/escalation.py | 88.94 | 88.94 | +0.00 | OK |
| Plugins/ops/engine/perf_targets.py | 83.46 | 83.46 | +0.00 | OK |
| Plugins/ops/engine/perf_evidence.py | 82.47 | 82.47 | -0.00 | OK |
| Plugins/ops/engine/deliverable.py | 53.73 | 53.73 | -0.00 | OK |
| Plugins/ops/pipeline/blackboard.py | 87.24 | 87.24 | -0.00 | OK |
| Plugins/ops/pipeline/command.py | 92.19 | 92.19 | +0.00 | OK |
| Plugins/ops/pipeline/compose.py | 87.28 | 87.28 | -0.00 | OK |
| Plugins/ops/pipeline/contracts.py | 87.85 | 87.85 | -0.00 | OK |
| Plugins/ops/pipeline/decision.py | 91.60 | 91.60 | +0.00 | OK |
| Plugins/ops/pipeline/executor.py | 86.29 | 86.29 | -0.00 | OK |
| Plugins/ops/pipeline/__init__.py | 100.00 | 100.00 | +0.00 | OK |
| Plugins/ops/pipeline/producers.py | 89.72 | 89.72 | +0.00 | OK |
| Plugins/ops/pipeline/render.py | 93.57 | 93.57 | -0.00 | OK |
| Plugins/ops/pipeline/rules.py | 86.67 | 86.67 | +0.00 | OK |
| Plugins/ops/pipeline/scheduler.py | 86.23 | 86.23 | -0.00 | OK |
| Plugins/ops/pipeline/shadow.py | 66.95 | 66.95 | +0.00 | OK |
| Plugins/ops/pipeline/stage_registry.py | 83.79 | 83.79 | -0.00 | OK |
| Plugins/ops/pipeline/stop_policy.py | 90.83 | 90.83 | +0.00 | OK |
| Plugins/ops/pipeline/task_registry.py | 85.42 | 85.42 | +0.00 | OK |
| Plugins/ops/hooks/ops_gate.py | 48.25 | 48.25 | -0.00 | OK |

**结果：23/23 关键模块 OK，最大下降 0.00pt（验收线 2pt），`--baseline` 守门 `rc=0`。**

> 附注（B 口径 = T0 `--full` 的 testpaths）：补测被 A 口径排除的 27 E2E（子进程，
> in-process 覆盖贡献 0）+ 64 skills 卡测试（**90 passed / 1 deselected / 93.8s**），
> 与主数据 `coverage combine` 后重算：**23/23 模块 Δ 仍 = 0.00、rc=0**。
> 对账：A 口径 2211P/20F/9S/2xf + 补测 90P+1S = **2301P/20F/10S/2xf = 2333**，
> 与 T0 自测 `--full` 完全一致 → 两种口径对本门结论一致
> （skills 卡测试不触碰这些关键模块的覆盖）。

### 4.3 默认 unit 覆盖（单独记录，**不用于验收**）

分层后默认 unit = 450 个（44.0s）对关键模块的覆盖：

| 模块 | 默认 unit% | 完整套件% |
|---|---:|---:|
| engine/loop.py | 77.2 | 89.34 |
| engine/nextstep.py | 31.6 | 88.39 |
| engine/persist.py | 87.5 | 87.50 |
| engine/escalation.py | 42.4 | 88.94 |
| engine/perf_targets.py | 55.2 | 83.46 |
| engine/perf_evidence.py | 12.9 | 82.47 |
| engine/deliverable.py | 8.9 | 53.73 |
| pipeline/blackboard.py | 87.0 | 87.24 |
| pipeline/command.py | 90.6 | 92.19 |
| pipeline/compose.py | 87.3 | 87.28 |
| pipeline/contracts.py | 87.7 | 87.85 |
| pipeline/decision.py | 91.0 | 91.60 |
| pipeline/executor.py | 64.5 | 86.29 |
| pipeline/__init__.py | 100.0 | 100.00 |
| pipeline/producers.py | 65.4 | 89.72 |
| pipeline/render.py | 85.7 | 93.57 |
| pipeline/rules.py | 50.0 | 86.67 |
| pipeline/scheduler.py | 20.6 | 86.23 |
| pipeline/shadow.py | 63.5 | 66.95 |
| pipeline/stage_registry.py | 29.3 | 83.79 |
| pipeline/stop_policy.py | 29.9 | 90.83 |
| pipeline/task_registry.py | 85.2 | 85.42 |
| hooks/ops_gate.py | 8.5 | 48.25 |

**这是预期行为**：重行为/CLI/loop/治理用例被移出默认道，默认 unit 只保留
纯函数/契约/解析/注册表类测试（pipeline 纯模块仍有 85–100% 覆盖）。
**默认 unit 覆盖低不判红；验收只看 4.2 的完整套件。**

### 4.4 去重复测（T1 `wip/test-dedupe` @`3b646b0`）

### 4.4 去重复测（T1 `wip/test-dedupe` @`3b646b0`）

T1 的动作 = 36 个同类文件合并成 7 个 + 2 处 parametrize 收拢（render_task_card 76→17、
command_contract 11→4），**0 删除用例**（断言逐条保留，映射见 T1 报告 §3.1/§4.2）。

- 显式路径口径 collected：**2242 → 2176**（-66，item 粒度变粗）；testpaths 2333 → 2267。
- 完整套件（A 口径，2176 个）实测：**20F / 2145P / 9S / 2xf / 1269.9s**。
  - 与基线对账：passed 2211→2145（差 66 = 收拢的 item 数），
    **failed / skipped / xfailed 集合完全一致**（T1 另按「旧文件→新文件」映射归一，
    结论 0 NEW / 0 FIXED / 20 MATCHED，与本次实测互证）。
- 覆盖 Δ（逐模块 vs 基线）：**23/23 模块 Δ=0.00pt**（无任何模块下降），
  `coverage_check.py --baseline` **`rc=0`**。

**结论：T1 去重未丢关键覆盖（0 删除 + item 收拢 → 执行路径不变），可合。**

---

## 5. 守门脚本 `scripts/coverage_check.py`

```bash
# 只看阈值表（= main 基线 - 2pt；绝对下限）
python3 -I scripts/coverage_check.py --coverage-json /tmp/cov-full.json

# 与基线 json 对比（分层/去重后验收，双保险：阈值 + Δ）
python3 -I scripts/coverage_check.py --coverage-json /tmp/cov-after.json \
    --baseline /tmp/cov-full-main.json --max-drop 2

# 机器可读 / markdown（贴 CI、贴文档）
python3 -I scripts/coverage_check.py --coverage-json /tmp/cov.json \
    --json /tmp/coverage-gate.json --markdown /tmp/coverage-gate.md
```

| 退出码 | 含义 |
|---|---|
| `0` | 全绿：关键模块都 ≥ 阈值（给 `--baseline` 时也都未超 2pt 下降） |
| `1` | 红：低于阈值 / 比基线下降 >2pt / 关键模块从 coverage json 消失 |
| `2` | 输入错误：coverage json 缺失/损坏、阈值表为空等 |

**模块缺失也算红**：「coverage json 里没有该模块」意味着没被 import / 路径变了 /
被测没了——任何一种都不该静默通过。若确实是**有意删除/改名**，必须走第 6 节的
阈值表更新流程；`--allow-missing` 只是给「评审过的一次性 diff」留的逃生门，
不许在常驻流程里加。

自测：`Plugins/ops/tests/test_coverage_guard.py`（合成 coverage json 钉死
绿/红/缺失/`--baseline`/`rc=2` 等 15 条契约，不依赖真跑完整套件）。
变异验证（真实基线数据）：把 `loop.py` 覆盖人为砍 4.78pt → `rc=1`，
`RED（覆盖 84.56% < 阈值 87.30%；比基线下降 4.78pt）`；原数据 vs 自己 → `rc=0`。

---

## 6. 维护规程（什么时候、怎么更新阈值表）

阈值表不是手调的，是从**基线实测**生成的：

1. main 上关键模块发生**有意**增删/重构（例如 `pipeline/scheduler.py` 被 DELSTAGE 删除）；
2. 重跑第 2.1 节完整套件 coverage；
3. 生成阈值行：

   ```bash
   python3 -I scripts/coverage_check.py --emit-thresholds /tmp/cov-full.json
   ```

   把输出贴回 `scripts/coverage_check.py::KEY_MODULES`（保留 `# 基线 xx%` 注释）；
4. commit message 写清：**为什么基线变了**（模块删除/重构，而不是「测试删了所以阈值降」）；
5. 同时更新本文第 3 节数字。

**禁止**：

- 为了变绿手调阈值（先把丢的测试/覆盖找回来）；
- 用默认 unit 套件的 json 生成阈值（口径不同，会系统性降门）；
- 合并测试分层/去重分支时不重跑完整套件就放行。

---

## 7. 已知限制（诚实列）

1. **子进程覆盖不计**：CLI/E2E 链路里的 `loop.py` 代码行不算；关键模块的
   「命令入口部分」可能被低估。
2. **行覆盖 ≠ 断言质量**：一个用例只要执行到就被记覆盖，哪怕断言很弱。
   本门只能拦「覆盖流失」，拦不住「测试变弱」；后者靠 review + 变异测试（另轨）。
3. **抖动**：flaky/顺序敏感用例（TESTING.md §3.4）会让覆盖 ±1pt；
   实测两次完整套件（基线 vs 分层后）的逐模块 Δ 见 §4.2，2pt 余量是给这个的。
4. **并发运行**：多轨同时在容器里跑全量会拉长耗时（1.5–2.5×），但不影响行覆盖数字；
   拿耗时做验收的场景要单独在低负载窗口复测。
5. **只覆盖进程内路径**：真臂（GPU/付费会话）不参与，也不该参与。
