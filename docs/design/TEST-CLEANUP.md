# 测试清理（P0-F）：2198 → 1371，零删除、全部断言保留

> 2026-12-06 · 范围：`Plugins/ops/tests/*.py`（186 个）、`Plugins/ops/hooks/test_*.py`（3 个）、
> `pytest.ini`。**不动 engine / hooks 源码，不动其他 P0 轨新增的测试文件。**
>
> 结论先说：legacy 用例从 **2198 → 1264（-42.5%）**，加上其他轨新增的 107 条后
> 旧路径总计 **1371（-37.6%）**；根 `tests/` 52 条（P0-A/P0-B）也一并进 testpaths，
> 裸 `pytest` 全仓 **1468** 条。**所有原始用例体一个没删**（1099 条收进表驱动，
> 965 条保持独立），快速道 **2:02**，全量仍全绿。

## 1. 为什么是「合并」而不是「删除」

清理前 `Plugins/ops/tests` 已涨到 2198 个 collected item / 186 个文件 / 8:40 全量。
审计后的判断：**绝大多数是「同一函数/接口的字段矩阵 / 错误矩阵」**——每个用例 2~5 行断言，
彼此只差输入与期望值。它们的价值是覆盖矩阵，不是「失败后独立定位」。

因此本轮的取舍是：

- **MERGE 优先**：把同质用例收进一个表驱动 item，断言逐条保留、失败逐条报 case 名；
- **DELETE = 0**：没有一条能证明「被更上层测试完全覆盖」；且此刻另有 6 个 P0 轨在改
  engine（roofline 口径 / ToolRegistry / loop 收据 / guard 写权…），删测试等于给正在
  重构的接口撤守卫 —— 宁可多合并，不删。
- **QUARANTINE**：重型用例标 `slow`/`env`，全量默认仍跑，另给 ≤6 分钟的快速道。

合并后 item 少了，但**执行过的代码一行没少**（见 §5 的结构等价验证）。

## 2. 结果

| 指标 | before | after | 变化 |
|---|---|---|---|
| `pytest Plugins/ops/tests Plugins/ops/hooks` collected | **2198**（186 文件） | **1371**（190 文件*） | **-827 / -37.6%** |
| 其中 legacy 文件（清理前就存在的 186 个） | 2198 | **1264** | **-934 / -42.5%** |
| 根 `tests/`（testpaths 新增） | 未收集（漏跑） | **52** | 裸 pytest 合计 **1468** |
| 全量 `pytest Plugins/ops/tests Plugins/ops/hooks -q` | 2188 passed / 10 skipped / 0 failed / **520.77s** | **1364 passed / 7 skipped / 0 failed / 520.71s（8:40）** | 持平（体量大头是子进程/GPU） |
| 裸 `pytest -q`（testpaths = Plugins/ops + tests） | 未收集根 tests（漏跑） | **1461 passed / 7 skipped / 0 failed / 8:48**，collected **1468** | — |
| 快速道 `-m "not env and not slow"`（legacy 路径） | 无（原先没有快速道） | **1295 passed / 7 skipped / 66 deselected / 122.70s（2:02）** | ≤6 分钟 ✅ |
| 快速道（裸 `pytest`，含根 tests + 卡片内测试） | — | 收集 1402（66 deselected） | — |

\* after 的 190 文件 = 186 legacy + 4 个其他 P0 轨新增（`test_pipeline_contracts.py` 63、
`test_blackboard_render.py` 38、`test_isa_mmac.py` 4、`test_mcp_isa_record.py` 2，合计 107
条；不是本轮改的）。

清理规模：

| 处理 | 数量 |
|---|---|
| 合并的 unittest.TestCase 类（≥3 个同质方法 → 1 个 `test_cases_matrix`） | **121** 类 |
| 合并的普通 pytest class（同上） | **2** 类 |
| 模块级表驱动 aggregate（fixture-free 函数 ≥3 → `test_module_cases`） | **42** 个 |
| 收进 aggregate 的原始用例体 | **1099** |
| 保持独立的用例体 | **965**（含全部带 fixture / marker / 参数化 / 有副作用耦合的） |
| 删除的用例 | **0** |
| 隔离（`slow` / `env` 标注） | 12 个文件（66 条 item 从快速道排除） |

## 3. 机制（怎么合并的）

### 3.1 新文件

| 文件 | 作用 |
|---|---|
| `Plugins/ops/tests/_case_matrix.py` | 运行时助手：`run_unittest_cases` / `run_class_cases` / `run_function_cases` |
| `Plugins/ops/tests/conftest.py` | 只把 tests 目录加入 `sys.path`（`--import-mode=importlib` 下 `import _case_matrix` 需要） |
| `Plugins/ops/hooks/conftest.py` | 同上，指向 `../tests`（单独跑 hooks 目录时也需要） |

助手做的事（语义与原来逐条独立 test **逐位对齐**）：

- **unittest.TestCase**：每个 case 用**全新实例** + `setUp()` / case / `tearDown()` /
  `doCleanups()`，和 unittest 原生逐测例语义一致；**按方法名字母序**执行（pytest 对
  TestCase 就是用 `dir()` 字母序，聚合必须复刻，否则依赖类级状态的用例会变序——见
  `_case_matrix.py::_case_names(alphabetical=True)`）。
- **普通 pytest class**：按**定义顺序**（pytest 对普通 class 的定义顺序）调用同一个实例的方法。
- **模块级**：显式列表 `run_function_cases([("test_x", _case_test_x), …])`，定义顺序。
- 失败：**一条失败不中断后面的 case**，最后汇总报 `case 名 + 完整 traceback`；
- 跳过：`unittest.SkipTest` / 全部跳过时整条 aggregate 记 skip，部分跳过照常 pass；
- 调试：`CASES=<case 名子串>` 只跑匹配的 case，例如
  `CASES=overflow pytest Plugins/ops/tests/test_robustness.py -q`。

### 3.2 为什么不用 `pytest.mark.parametrize`

`parametrize` 的每个参数仍会生成**独立 collected item**，不减少数量；要真正减量必须把
表写在用例体里循环。这与「合并同类项但一条断言不少」的目标一致。代价：单个 case 不再
是独立 nodeid、`-k` 不能选到单 case —— 用上面的 `CASES=` 过滤补偿。

### 3.3 哪些**不**合并（保守边界）

- 带 fixture 参数 / `@pytest.mark.*` / `skipif` 装饰器的用例（marker 聚合后不再生效，会静默全跑 → 不碰）；
- 带 `autouse=True` fixture 的文件（`test_broken_chains.py`、`test_discipline_gates.py`：
  autouse 从 per-test 变 per-aggregate 会改变语义 → 整文件跳过聚合）；
- 其它 P0 轨正在新增/改的测试文件（`test_tool_registry.py` / `test_roofline_consistency.py` /
  `test_pipeline_contracts.py` / `test_blackboard_render.py`）与根 `tests/`；
- 其他轨点名的回归锁：`test_toolbox_paths.py::test_selfcheck_passes`、
  `::test_stage_for_tool_matches_registry` 保持独立可见 test；
- `test_mcp_tool_owners.py` 的 11 条 P0-B registry 用例**全部保留**（收进表驱动，断言不变）。

## 4. QUARANTINE：快速道（≤6 分钟）

`pytest.ini` 新增 markers `env` / `slow` / `integration`（保留 `gpu` / `l3`）：

```bash
# 快速道（本地迭代 / CI 冒烟）：2:02，全绿
pytest Plugins/ops/tests Plugins/ops/hooks -q -m "not env and not slow"
# 全量（默认，不传 -m）：隔离用例照样跑，只是打了标
pytest Plugins/ops/tests Plugins/ops/hooks -q
```

被隔离的 12 个文件（依据：2026-12-06 基线 `--durations=30` 实测，这些文件贡献了
520s 中约 400s）：

| 文件 | 标记 | 为什么 |
|---|---|---|
| `test_workflow_chain.py` | slow + env | 真实端到端跑 loop/自检（单条 40.7s，需 GPU/真实卡） |
| `test_explore_and_hint.py` | slow | 5 条各 ~17s，真实卡探索 |
| `test_robustness.py` | slow | 3 条各 ~23–27s，注入缺陷/编译 |
| `test_route_wiring.py` | slow | 真实卡路由，3 条 8–12s |
| `test_required_actions.py` | slow | 真实卡动作生成，多条 3–7s |
| `test_kernel_scaffold.py` | slow | 4 条 3–7s，编译资源 |
| `test_plan_cmd_contract.py` | slow | 多条 2–4s，子进程 |
| `test_peak_constant.py` | slow | 4.6s，全仓扫描常数 |
| `test_import_path_callable.py` | slow | 4.4s，全仓 import 扫描 |
| `test_force_hip.py` | slow | 4.1s，真实卡 |
| `test_stop_perf_gate.py` | slow | 多条 2.5s，子进程 |
| `test_perf_tools.py` | slow + env | GPU / PMC 真跑（setup 18.9s） |

`test_perf_l3_real_claude.py` 原本就有 `l3`（默认 skip，`OPS_L3=1` 才跑），未重复标注。

## 5. 覆盖率守门：工具不可用 → 结构等价证明 + 子集实测

**工具现状**：容器内没有 `coverage` / `pytest-cov`，`pip install` 无网络（PyPI 不可达），
Python 3.10 也没有 `sys.monitoring`。因此「行覆盖率 before/after」无法用标准工具测。

替代手段（两层）：

1. **结构等价（强保证）**：`Plugins/ops/tests/_p0f_verify_cases.py` 逐文件校验——
   原始 2064 个 test 函数，**965 个保持独立 + 1099 个改名为 `_case_*` 且确实被 aggregate 执行**，
   **0 丢失、0 孤儿**。合并只改名不删体，断言与执行路径逐条保留。
2. **子集行覆盖实测**：自建 `sys.settrace` 行跟踪器（只跟踪 `engine/`、`hooks/` 下的文件），
   在同一子集上分别测 before（原始测试文件）与 after（合并后），结果见下表。

实测口径：选 8 个有代表性的测试文件（`test_loop` / `test_persist` / `test_escalation` /
`test_perf_targets` / `test_perf_evidence` / `test_nextstep_12` / `test_ops_gate` /
`hooks/test_ops_gate_rules`），分别用「原始文件」与「合并后文件」跑同一套 `engine/`+`hooks/`
行跟踪（这 8 个文件跑起来 59s，可控；全量跑跟踪器在 6 个 agent 并行的机器上会 >25min，放弃）。

| 指标 | before | after | Δ |
|---|---|---|---|
| engine/ 总行覆盖（43 模块） | **1636/2412 = 67.83%** | **1636/2412 = 67.83%** | **0.00pt** |
| hooks/ 源码总行覆盖 | 91/225 = 40.44%（含测试文件自身） | 同上 | **0.00pt** |
| `engine/loop.py` | 295/299 = 98.66% | 295/299 = 98.66% | 0 |
| `engine/persist.py` | 106/106 = 100% | 106/106 = 100% | 0 |
| `engine/escalation.py` | 118/118 = 100% | 118/118 = 100% | 0 |
| `engine/nextstep.py` | 202/202 = 100% | 202/202 = 100% | 0 |
| `engine/perf_targets.py` | 93/93 = 100% | 93/93 = 100% | 0 |
| `engine/perf_evidence.py` | 59/59 = 100% | 59/59 = 100% | 0 |
| `engine/deliverable.py` | 41/41 = 100% | 41/41 = 100% | 0 |
| `hooks/ops_gate.py` | 76/77 = 98.70% | 76/77 = 98.70% | 0 |

逐文件 diff 只有 1 处 `test_ops_gate_rules.py 29→15 行`：那是被跟踪的**测试文件自身**，
before/after 是两份不同内容的文件（行号整体位移），不是源码覆盖回退；其余 50 个文件全部一致。

守门线：总行覆盖降 ≤2pt、关键模块单模块降 ≤3pt。**结论：全部 0 变化，守门通过。**
（注：全量口径没有实测，属工具缺失；结构等价证明覆盖「所有原始用例体仍在执行」这一前提，
该子集实测覆盖 `engine/` 主力 43 个模块和 `hooks/` 源码，符合清理影响面的抽样边界。）

复现方式（容器内，仓库根）：

```bash
# 1) 自建跟踪器（把本节两份脚本放 /tmp/p0f/）
#    covplug.py  —— pytest 插件，settrace 只记录 COV_TARGET 前缀文件的行
#    covreport.py —— 用 dis.findlinestarts 求可执行行，输出每文件行覆盖
PYTHONPATH=/tmp/p0f \
COV_TARGET=$PWD/Plugins/ops/engine,$PWD/Plugins/ops/hooks \
COV_OUT=/tmp/p0f/cov_after.json \
python3 -m pytest Plugins/ops/tests Plugins/ops/hooks -q -m "not env and not slow" -p covplug
python3 /tmp/p0f/covreport.py /tmp/p0f/cov_after.json \
  --base $PWD/Plugins/ops --sub engine --sub hooks
# 2) before：把原始测试文件（git checkout <旧 HEAD> -- Plugins/ops/tests Plugins/ops/hooks）
#    放回后跑同一条命令
```

## 6. 全量验证与提交

- 最终全量（HEAD 45863c9）：`pytest Plugins/ops/tests Plugins/ops/hooks -q` →
  **1364 passed, 7 skipped, 0 failed in 520.71s (0:08:40)**；裸 `pytest -q` →
  **1461 passed, 7 skipped, 0 failed, 8:48**（collected 1468）。
- 期间发现一个**外部 engine 回归**（不是本轮清理引入）：`engine/nextstep.py` 两处调用
  未定义的 `_load_candidates` → `NameError`，打断 `test_route_wiring.py` /
  `test_required_actions.py` 的 real-card 路径（P0-B 已修 `_load_candidates`；随后
  `test_route_wiring` 两条回归锁因 P0-B fast-lane 改为优先分段候选
  `impl-hip-gemm1`，P0-B 把断言放宽为「reason 或 cmd 点名 tag」「fast lane 允许
  native 或 gemm1」——两处测试期望修改由 P0-B owner 判定、随本批 commit 提交）
- 快速道：**1295 passed / 7 skipped / 66 deselected / 122.70s（2:02）** ✅
- 分批提交（每批 ≤3 组，显式路径 add，禁 `git add -A`）：
  - `69dc0f6` —— 基础设施（`_case_matrix.py` + 两个 conftest + `pytest.ini`；collected 数不变）
  - `b2d6eb3` —— 合并批 A：57 个文件 717 → 252（-465）
  - `cee5446`（P0-B 回归修复 commit 顺带收编了本已 `git add` 的批 B 索引）——
    合并批 B：57 个文件 756 → 289（-467）+ hooks
    `test_ops_gate_rules.py` 59→57 + `_p0f_verify_cases.py` + 本文档；
    其中 `test_mcp_tool_owners.py` 的 11 条 P0-B registry 用例逐条保留、随本批提交
  - `45863c9` —— 收尾 2 条红（`test_force_hip` 真卡状态依赖改成状态无关软跳过、
    `test_mcp_tool_owners` 的 ISA 落盘签名断言适配新增可选 `isa_path` 参数；
    由 lead 在我批次基础上修）
  - 本文档单独一个 docs commit（`TEST-CLEANUP.md`）
- 期间发现并清理了 tar 同步产生的 macOS AppleDouble `._*` 垃圾 123 个（导致
  `test_code_map.py` 红过；已删除，最终全绿）。

## 7. 维护约定（后续加测试请照这个来）

1. **同质的字段/错误矩阵**：优先进现有 `_case_test_*` 表或直接写成 `_case_*` 函数，
   别再加第 N 个 5 行 test 函数；
2. 新加**独立 test** 时，若真是不同行为（不同前置/契约/回归锁），保持独立；
3. **不要**给 `_case_*` 函数加 fixture 参数或 skipif 装饰器（aggregate 里不会生效）；
4. 大量 `CASES=` 过滤调试；
5. 若删除测试：必须在本文档 §2/§4 加一条「`文件::用例 → 为什么可删 / 被谁覆盖`」映射。

## 8. 没做/待集成后清理

- **DELETE=0**：本轮不做删除。等 P0-A/B/C/D/E 全部合入、接口稳定后，可再做一轮
  「删死测试」，候选标准：对应模块已删 / 被新契约测试完全覆盖。当前保守不动。
- 其他 P0 轨新增的测试文件（根 `tests/` 52 条、`test_pipeline_contracts.py` 63、
  `test_blackboard_render.py` 38、`test_isa_mmac.py` 4）**未纳入本轮重写**，只确认
  testpaths 能收集到、跑得绿；它们若后续也要压缩，用同一套 `_case_matrix` 机制即可。
- `test_hook_protocol.py` / `test_hook_assembly.py` 还有 ~64 条带 fixture 的用例未合并
  （fixture 注入无法在循环里复现）；hooks 侧本轮只合并了 1 个类（-2 条）。
