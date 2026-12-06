# 代码清理报告（C1 轨）· 2026-12-06

> 任务：清理弃用代码 / 合并薄文件，让代码变轻薄（**只删有证据的零引用代码**）。
> 分支：`wip/clean-dead`（base = main `41ca65b`，容器内独立 clone `/workspace/clean1`，**不推 main**）。
> 环境：`ssh root@10.20.100.15` + `docker exec -i qwen38-yuebin-dflash2`；单元测试只在容器内跑。
> 方法：vulture 2.16（临时 `pip install`，不进仓库）+ 自研 AST/词边界索引 + 模块级 import/动态加载图；
> 判定门槛 = **静态引用 0 + 动态字符串引用 0 + 测试不依赖**，任何一条不确定 → 只列清单不删。

---

## 0. 结论摘要

| 项 | 数字 |
|---|---|
| 删除的**整文件** | **0 个**（engine/pipeline/scripts 顶层模块无真孤儿，见 §2） |
| 删除的死代码 | **净 -50 行 / 9 个文件**（52 行删除 + 8 行替换性插入：5 个函数级死代码、1 处不可达、2 处恒假分支、1 个孤儿 helper、2 处未使用绑定） |
| 合并的薄文件 | **0 个执行** + **6 条建议清单**（薄 CLI/模板是分层设计，强并会破命令与契约；见 §5） |
| `.py` 文件数 | 819 → **819**（不变） |
| `.py` 总行数 | 236187 → **236161**（**-26**：死代码 -50、生成器 `gen_code_map.py` +24） |
| engine/ 行数 | 37675 → **37629**（-46） |
| scripts/ 行数 | 40995 → **41015**（+20：`gen_code_map.py` 修 bug +24、`op_bootstrap.py` -4） |
| CODE_MAP 覆盖 | 163 文件 / 267 行 → **169 文件 / 280 行**（补齐 `pipeline/` 6 个模块） |
| 容器全量测试 | before：**8 failed / 1687 passed / 9 skipped**（756.6s）<br>after：**8 failed / 1687 passed / 9 skipped**（746.25s）—— 失败集合与 before **完全一致**（逐条见 §7） |

**一句话**：零引用死代码删除净 -50 行；文件数不降是因为**没有零引用整文件**（有证据）；
测试 0 新红（8 个红全是 clean-main 已有的 ENV 基线）。

---

## 1. 盘点方法与规模

| 盘点对象 | 规模 | 手段 |
|---|---|---|
| 全仓 `.py` | 819 个 / 236187 行 | `find` + `wc` |
| engine 顶层模块 | 54 个（含 `__init__`） | 同上 |
| pipeline 模块 | 7 个 | 同上 |
| scripts | 110 个 | 同上 |
| 文本文件索引（引用扫描用） | 2194 个（py/md/yaml/json/sh/toml/ini） | 自研词边界索引 |
| 非测试非卡 py 目标 | 464 个 | 自研 `refscan`（文件名 token + `sibling()/script()/_engine()/load_module()` 动态名 + import AST） |
| 函数/类定义（engine+pipeline+scripts） | 2456 个 | 自研 AST（vulture 交叉验证） |
| vulture 候选 | 167 条（`--min-confidence 60`，engine+pipeline+scripts） | vulture 2.16 |

> 排除（P4/P5 正在改，明确不碰）：`engine/loop_run_eval.py`、`engine/loop_run_gates.py`、
> `engine/loop_base.py`、`engine/plan/`、`engine/persist/`、`pipeline/task_registry.py`、`prompts/tasks/`；
> 测试文件归 C2 轨，本轮不改 tests。

## 2. 模块级零引用盘点：**0 个真孤儿**

做法：对 `engine/`、`pipeline/`、`scripts/`（含子目录）每个 `.py`，在**全仓 2194 个文本文件**里找
三类引用——① `xxx.py` 路径串（含 `spec_from_file_location`/子进程命令）；② 动态加载名
`sibling("xxx")`/`script("xxx")`/`_engine("xxx")`/`load_module(..., "xxx")`；③ import AST。
**排除自身文件**后统计。

结果：**0 个顶层模块是零引用**。唯一零引用文件是：

| 文件 | 行数 | 引用情况 | 处理 |
|---|---|---|---|
| `Plugins/ops/engine/plan/text.py` | 46 | 全仓 0 代码引用，仅 `docs/design/P3-SPLIT-PLAN.md` 文字提及 | **未删**（`engine/plan/` 属 P4/P5 scope）；建议 P4/P5 收尾时删 |

与 P0-E《CODE-QUALITY-AUDIT》§2.2 结论一致（"未引用模块 0 个真孤儿；唯一候选
`scripts/hygon-upstream-sync.py` 实为 `scripts/README.md` 引用的独立 CLI"）。因此本轮不可能靠
删整文件降文件数——这是**有证据的"删不动"**，不是没做。

## 3. 死代码删除清单（逐条证据）

证据口径：vulture 置信度 + 全仓**词边界**扫描（含 tests/docs/yaml/prompts，`git grep -w` 等价）
在**定义之外 0 命中**；核对不在 `__all__`、不被 `getattr`/名字列表动态取用、对应测试不依赖。

| # | 文件:行（删除前） | 删除内容 | 净行数 | 证据 |
|---|---|---|---|---|
| 1 | `Plugins/ops/engine/attribution.py:95` | `StageFamily.axes_of()` 访问器 | -2 | vulture 60%（unused method）；全仓 0 引用 |
| 2 | `Plugins/ops/engine/ledger.py:650` | `BudgetSpend.add_session()` | -20 | vulture 60%；全仓 0 引用；`from_doc/describe/to_doc` 保留 |
| 3 | `Plugins/ops/engine/ledger.py:692,702` | `load_budget()` + `save_budget()`（跨会话预算层，未接线） | -23 | vulture 60%；全仓 0 引用；`load_progress/save_progress` 保留 |
| 4 | `Plugins/ops/engine/backends.py:529` | `return got` 之后的 `card = Path(card)` | -1 | vulture **100%**（unreachable code after return） |
| 5 | `scripts/atlas_query.py:155` | `"nl" if False else "n"` | 0（改 1 行） | vulture **100%**（unsatisfiable ternary）；恒等于 `"n"` |
| 6 | `scripts/op_bootstrap.py:443` | `out_names = ... if False else "y"` 恒假分支 | -1 | vulture **100%**；恒等于 `"y"` |
| 6b | `scripts/op_bootstrap.py:530` | 因 6 成孤儿的 `outputs_ref()` | -3 | 修 6 后全仓仅定义；0 其它引用 |
| 7 | `scripts/gen_level_candidates.py:205` | `_p4_candidate_of(pattern, families)` 未使用形参 `families` | 0（改 2 行） | vulture **100%**（unused variable）；调用点同步 |
| 8 | `Plugins/ops/engine/floor.py:386` | 未使用局部绑定 `bind_why` → `_bind_why` | 0 | vulture 60%（unused variable） |
| 9 | `Plugins/ops/engine/iterate.py:653` | 未使用元组元素 `claim_out` → `_claim_out` | 0 | vulture 60%（unused variable） |

合计：9 个文件 **52 行删除 / 8 行替换性插入 = 净 -50 行**。

### 3.1 一次误删与回滚（`OK` 常量）——方法教训

首轮把 `engine/loop_output.py:44` 的 `OK` ANSI 常量当死代码删了（vulture 60% + 全仓 `\.OK\b` 0 命中），
结果容器全量测试立刻爆 **36 个收集错误 + 99 failed**，全部是
`AttributeError: module '_ops_engine_loop_output' has no attribute 'OK'`。

根因：`engine/loop.py:149-157` 有**按名再导出**：
```python
_REEXPORTS = {'output': ['…', 'OK', 'WARN', …], …}
for _n in _names: globals()[_n] = getattr(_mod, _n)
```
`OK` 是真引用，只是形式是"名字列表 + getattr"。**已回滚**（保留注释说明不可删）。

教训：① 词边界扫描要覆盖 **2 字符 token**（首轮索引把 <3 字符的词过滤掉了，`OK` 正好漏网）；
② 删任何名字前必须再查一遍 `getattr`/名字列表/`globals()[...]` 形式的动态取用。
这也是本报告把"删除条件"写成**静态 0 + 动态 0 + 测试 0**而不是只看 vulture 的原因。

## 4. 未删除清单（"不确定只列清单"）

| 位置 | 行数 | 为什么没删 |
|---|---|---|
| `engine/selfdev.py:1395 discover_records` / `:470 guard_role_write` / `:406 mode_mismatch` / `:483 role_hashes` / `:1221 state_note` | 30+11+9+9+2 | 全仓 0 调用，但**都在 `selfdev.__all__` 显式导出**（模块公开 API）；删需同步 `__all__`，不确定 → 只列清单 |
| `pipeline/stop_policy.py:780 render_line` | 6 | 在 `__all__` 显式导出（P1-B 接线预留），非死代码 |
| `engine/guard.py:157,165 guard_artifact_write / guard_no_bench` | 14 | 文件内标注 **deprecated**（"不再拦任何命令，保留函数只为旧测试不炸"）；删需改 `test_guard.py`/`test_accountability.py` → C2 测试轨 |
| `engine/perf_targets.py:532 _ceiling_tf` | 6 | 全仓 0 调用（仅审计文档提及），但 `perf_targets.py` 属 **P4-A** 正在改的文件 → 不碰 |
| `engine/nextstep.py:139,206` 未用 import（`_cands_mtime`/`has_current_best`） | 2 | `nextstep.py` 属 **P4-C** 正在改的文件 → 不碰 |
| `engine/plan/plans/lifecycle.py:110` 不可达代码 | 1+ | `engine/plan/` 明确排除 |
| `scripts/advance.py:179 _sweep_key`、`scripts/pmc_tools.py:734 require_xcompute` | 3+7 | 仅**测试**引用；删需同步改/删 tests（C2 scope） |
| `engine/driver.py` | 21 | 兼容 shim：旧命令 `python3 -I engine/driver.py` + `test_driver_fake.py` 26 用例依赖 → 保留，进 §5 |
| `engine/mcp_tool_owners.py` | 114 | 只读兼容 shim（20 条旧工具名 → `tools/registry.py`），测试锁定 → 保留，进 §5 |
| `scripts/mcp_toolbox_server.py::method_options(intent=...)` | - | `intent` 是 **MCP tool schema 入参**（agent 可见契约），不是死参数 |
| `engine/opt_matrix.py:54 TILE_SWEEP_FLAT` | 1 | 仅在字符串 `"judge": "tile_sweep_spread < TILE_SWEEP_FLAT"`（对外文案）中被引用，保留 |
| `engine/contract.py` 的 dataclass 字段（round_id/workspace_commit/agent_meta…） | - | vulture 误报：dataclass 字段经构造/序列化消费 |
| `scripts/floor.py::card_spec` / `scripts/tools/explore.py::explore` | 3+2 | 历史别名，0 调用，但模块 docstring 明示"保留历史名字"；删需同步改文档 → 列 §5 合并建议 |

## 5. 薄文件合并：0 执行 + 6 条建议清单

**为什么本轮不合并**：本仓 `scripts/` 的薄是**设计**（CODE_MAP §一：scripts 只做 argparse+打印+退出码，
实现沉到 engine/）；`scripts/templates/*` 的薄文件是**逐字注入卡内源码的模板**（合并会破生成契约）；
`engine/driver.py`、`engine/mcp_tool_owners.py` 是**显式兼容 shim**（旧命令/旧工具名仍有测试锁定）；
且 P4/P5 正在改 engine/，硬并会引入跨轨冲突。故只给清单：

| # | 文件（行数） | 现状 | 建议合并到 | 前置条件 |
|---|---|---|---|---|
| 1 | `engine/driver.py`(21) | compat shim：16 个名字转发 `orchestrator.py` | `engine/orchestrator.py` 的 `__main__` 分支 | `test_driver_fake.py`（审计记 26 用例）迁到 orchestrator；旧命令退役一个版本后再删 shim |
| 2 | `engine/guard.py:157-171`(14) | 两个 deprecated 函数（不再拦任何命令） | 直接删 | C2 同步改 `test_guard.py`/`test_accountability.py` 断言 |
| 3 | `scripts/floor.py::card_spec`(3) | 历史别名，0 调用 | `engine/floor.py::atlas_spec` 调用点 | 同步删 `engine/floor.py:10` docstring 提及 |
| 4 | `scripts/tools/explore.py::explore`(2) | 历史别名，0 调用 | `engine/cli.py::explore_report` | 确认无 `from explore import explore` |
| 5 | `engine/contract.py`(126) + `engine/prompt.py`(77) → `engine/orchestrator.py`(454) | 三者是同一套「迭代栈」（orchestrator 直接 `from contract/prompt import ...`，driver.py 再转发 orchestrator），拆 3 文件但只有一条调用链 | 合成 `engine/orchestrator.py`（保留 `contract/prompt` 一版 import shim） | 该栈只被 `driver.py`/`iterate.py`/`scripts/smoke_e2e.py` 使用；先退役 driver shim（建议 1） |
| 6 | `scripts/tools/*.py`(10 个薄 CLI) / `scripts/templates/*.py` | 分层 CLI 与源码模板 | **不建议合并**（破 CODE_MAP 分层约定/生成契约） | — |

## 6. CODE_MAP / 生成器更新（修 bug，不是顺手改）

1. **`scripts/gen_code_map.py` 硬编码仓库根**：`REPO = Path("/workspace/tookit-skills")`。
   在独立 clone（`/workspace/clean1`）里跑生成器会**读写别人的树**（本次首次运行就暴露了这一点）
   → 改为 `Path(__file__).resolve().parents[1]`。
2. **生成器 `extra` 判定错误导致永远 `rc=1`**：原 `extra = listed - actual` 把 `scripts/tools/*.py`、
   `prompts/stages/*.md`、`skills/*/references/*.md` 等「有效但不在强制覆盖范围」的路径全报
   "地图里有但仓库里没有"，生成器**每次都 rc=1**（门禁形同虚设）→ 改为真正的死链判定
   `[p for p in listed if not (REPO/p).is_file()]`。
3. **CODE_MAP 覆盖补齐 `pipeline/`**：P0-D/P1/P2 新增的 6 个 pipeline 模块此前不在地图上 →
   `GROUPS` 新增第 ⑩ 组，`collect_actual()` 纳入 `Plugins/ops/pipeline/*.py`；地图 163→169 文件、267→280 行。
4. 验证：`python3 -I scripts/gen_code_map.py` → `rc=0`；`pytest Plugins/ops/tests/test_code_map.py` → 1 passed。

## 7. 容器全量测试结果

命令（容器内、clone 根目录）：

```sh
python3 -m pytest -q --continue-on-collection-errors
```

| 轮次 | collected | passed | failed | errors | skipped | 耗时 | 说明 |
|---|---|---|---|---|---|---|---|
| **before**（clean main `41ca65b`） | 1704 | 1687 | 8 | 0 | 9 | 756.59s | ENV 基线 |
| 首轮 after（含误删 `OK`） | 1704 | 1336 | 99 | 36 | 8 | 451.25s | **抓到真回归**：36 × `AttributeError: no attribute 'OK'` → 已回滚（§3.1） |
| **终版 after**（回滚后） | 1704 | **1687** | **8** | **0** | **9** | **746.25s** | 失败集合与 before 逐条一致 |

**before 的 8 个基线红（clean-main 即红，ENV/环境基线，与本分支无关）**：
`test_baseline_ref` / `test_card_index::TestReferencePathsExist` / `test_depth_rules` /
`test_evidence` / `test_ingest_check` / `test_scheduler_shadow`×2 / `test_stage_registry`。

**终版 after 的失败集合**：`test_baseline_ref` / `test_card_index::TestReferencePathsExist` / `test_depth_rules` / `test_evidence` / `test_ingest_check` / `test_scheduler_shadow`×2 / `test_stage_registry`（与 before **逐条相同**）

> 说明：本容器是共享节点，C2/C3/C4/P4/P5 轨同一时间在跑全量/GPU 测试，`/tmp` 写到 32G；
> 首轮 after 还叠了"误删 OK"造成的 36 个收集错误。回滚后重跑，失败集合回到 before 的 8 条 → **0 新红**。
> 另：改动文件对应定向测试单独跑 **56 passed**（`test_ledger*/test_attribution/test_advance/test_op_bootstrap*/test_code_map/test_entry_contract`）。
> 复跑方式：`cd /workspace/clean1 && python3 -m pytest -q --continue-on-collection-errors`。

## 8. 复现（证据链）

```sh
# 1) 零引用模块扫描（自研，临时脚本不进仓库）
python3 /tmp/refscan3.py       # 464 非测试 py 目标 × 2194 文本文件
python3 /tmp/importgraph.py    # 模块级 import/动态加载图，分 prod/test/doc 引用

# 2) 函数级 vulture + 词边界+动态取用复核
python3 -m vulture Plugins/ops/engine Plugins/ops/pipeline scripts --min-confidence 60 --sort-by-size
python3 /tmp/verify_vulture.py # 每条候选在全仓（含 tests/docs）按词边界数外部命中
git grep -n "getattr(.*name\|globals()\[" Plugins/ops/engine  # 名字列表式动态取用（OK 的教训）

# 3) 改动后验证
python3 -I scripts/gen_code_map.py && python3 -m pytest Plugins/ops/tests/test_code_map.py -q
python3 -m pytest -q --continue-on-collection-errors
```

## 9. 边界与遗留

- **未碰**：P4/P5 正在改的 `engine/loop_run_*.py`/`engine/loop_base.py`/`engine/plan/`/`engine/persist/`/
  `pipeline/task_registry.py`/`prompts/tasks/`；tests（C2）；卡数据（`skills/*/candidates|runs|baselines*`）。
- **下一步建议**（按收益排序）：
  1. `engine/plan/text.py`（46 行，0 引用）→ P4/P5 收尾时删；
  2. `selfdev.py` 5 个零调用导出 + `stop_policy.render_line` → 确认无外部消费后连 `__all__` 一起删；
  3. `guard.py` 两个 deprecated 函数 → 与 C2 测试清理同批删；
  4. `engine/driver.py` → instrument/orchestrator 收口后删（保留一版 import shim）。

---

## 10. C1b 复核：§5 六条合并建议逐条评审（2026-12-06）

> 执行轨：C1b。分支 `wip/clean-merge`（base = main `41ca65b` + cherry-pick 本文件所在 commit；
> 独立 clone `/workspace/clean5`，**不推 main**）。
> 评审门槛（三条全过才合并）：① **安全**：不改行为/输出、不删测试、不破 import 契约；
> ② **净减**：保留一版 import 兼容 shim 后，文件数或行数**仍**净减；
> ③ **不碰** P4/P5 文件（`loop_run_eval`/`loop_run_gates`/`loop_base`/`plan/`/`pipeline/`/
> `task_registry`/`render`/`executor`）。

### 10.1 结论（before / after）

| 项 | before（clean main `41ca65b`） | after（`wip/clean-merge`） | Δ |
|---|---|---|---|
| `.py` 文件数 | 819 | 819 | 0 |
| `.py` 总行数 | 236187 | **236178** | **-9** |
| §5 建议 | — | 执行 **2**（含 1 条部分执行）/ 拒绝 **4** | — |
| 定向测试（改动模块） | — | **22 passed**（129.67s） | — |

- **文件数不降是评审后的结论，不是漏做**：6 条里唯一能减文件的路径，都需要先迁/改测试
  （C2 scope）或删掉兼容 shim（违反“保留一版”），见 10.3。
- 全量测试（容器 `python3 -m pytest -q --continue-on-collection-errors`）：

| 轮次 | collected | passed | failed | errors | skipped | 耗时 | 失败集合 |
|---|---|---|---|---|---|---|---|
| before（本文件 §7，clean main） | 1704 | 1687 | 8 | 0 | 9 | 756.59s | §7 的 8 条 ENV 基线红 |
| after（本分支） | 1704 | 1687 | 8 | 0 | 9 | 761.12s | 与 before **逐条一致** → **0 新红** |

> 说明：本轨第一次 before 全量跑到 59% 时被容器内并行轨（多 clone 同时跑全量）杀掉，
> 未留摘要（`/tmp/clean5-baseline.log` 止于 59%）；after 的 8 条失败**名字逐条**等于 §7
> 记录的 clean-main 8 条基线红：`test_baseline_ref` / `test_card_index::TestReferencePathsExist` /
> `test_depth_rules` / `test_evidence` / `test_ingest_check` / `test_scheduler_shadow`×2 /
> `test_stage_registry` → 等价判据成立。

### 10.2 执行 2 条（逐条 before/after + 等价性证据）

**#1 `engine/driver.py`（21 → 15 行）—— 部分执行：shim 压到最小、导出名单源化**
- C1 前置是“迁 `test_driver_fake.py` 26 用例后删文件”。tests 不属本轨可改范围 → **不删文件**，
  只做安全部分：把 21 行 shim 里**重复的 17 名转发清单**换成 `from orchestrator import *`，
  并把 3 个常量 `NOISE_FLOOR`/`MAX_NOOP`/`MAX_PLATEAU` 补进 `orchestrator.__all__`
  （导出名单源，1 行）。
- 等价性（实测）：旧 shim 显式导出的 17 个名字 与 `orchestrator.__all__` 的 17 个名字**集合相同**；
  实测 `dir()` 对比 `missing=[] extra=[]`；`test_driver_fake.py` 用到的 12 个名字
  （含 `MAX_NOOP`/`NOISE_FLOOR`）全部仍可用；`python3 -I engine/driver.py`（旧命令）rc=0。
- 验证：`test_driver_fake.py` + `test_code_map.py` + `test_entry_contract.py` 全绿（见 10.4）。

**#3 `scripts/floor.py::card_spec`（63 → 59 行）—— 3 行包装 → 1 行兼容别名**
- 原 `card_spec(card_id)` 只是 `return _floor.atlas_spec(card_id)` 的**同对象包装**，而
  `atlas_spec` 已在同文件导出；改为 `card_spec = _floor.atlas_spec`——保留历史 import 一版
  （`from floor import card_spec` 仍可用），且实测 `card_spec is atlas_spec`。
- 调用点：全仓 0 处（`git grep -n "card_spec" -- '*.py'` 只有本文件定义 + `engine/floor.py:10`
  历史说明 + 无关的 `card_spec_check`）；无行为/输出变化。
- 验证：`python3 -I scripts/floor.py --help` rc=0；`test_floor_block/test_floor_caliber/
  test_explore_and_hint` 全绿。

### 10.3 拒绝 4 条（逐条原因 + 证据）

**#2 `engine/guard.py` deprecated 函数（C1 记 14 行）—— 拒绝：引用/测试锁定不在本轨，且 C1 行号有误**
- 实读 `guard.py`：deprecated 段只有 **1 个**函数 `guard_no_bench`（`:165`，11 行）；
  C1 记的 `:157` 是**在用**的 `guard_artifact_write`（hooks/ops_gate.py 调用、test_guard 断言它抛错）。
- `guard_no_bench` 被 **3 个测试文件**断言引用（`test_guard.py:125`、
  `test_accountability.py:95-96`），删除即红；tests 不在本轨可改范围（C2）且任务要求“不删测试”。
- 文档仍把它写成在用机制（`docs/architecture/ARCHITECTURE.md:279`、
  `docs/arch-html/architecture.html:753`），删函数还要同步改文档（超出本轨）。
- 净 -11 行、破坏面大 → **拒绝，留给 C2 同批处理**（与本文件 §9 建议 3 一致）。

**#4 `scripts/tools/explore.py::explore`（2 行）—— 拒绝：删则破 import 兼容，改 alias 改导入时序，净收益 <3 行**
- 0 调用属实（唯一引用是自身定义）；但它是 `from explore import explore` 的历史入口。
- 改成 `explore = _engine("cli").explore_report` 会在 **import 时**加载 `engine/cli.py`
  （现状是惰性：调用时才 `_engine("cli")`）；该文件还会被 importlib 按路径加载（测试），
  导入时序变化越过“不改行为”门槛。
- 净收益仅 2 行 → **拒绝**（保留惰性兼容包装）。

**#5 `engine/contract.py`(126) + `engine/prompt.py`(77) → `engine/orchestrator.py`(454) —— 拒绝：保留一版 shim 后不净减，且 contract shim 会成 import 环**
- 文件数 3 → 3：两个 shim 必须保留，否则 `backends.py:22`、`iterate.py:336`、
  `scripts/tools/check_closed_loop.py:57-58` 与测试的 import 全断。
- 行数 657 → ≈668：内容搬移不减少，两个 shim 的头注释/导入约 +11 → **不净减**。
- 硬阻塞：`backends.py` 依赖 `contract`，而 `orchestrator.py` import `backends`；若 `contract.py`
  变 shim 指向 orchestrator，就是 `orchestrator → backends → contract(shim) → orchestrator`
  **导入环**，无法安全 shim。
- C1 的“先退役 driver shim”前置，恰好也卡在 #1 的“删文件需迁测试”上 → 一并拒绝。

**#6 `scripts/tools/*.py`（实为 16 个）/ `scripts/templates/*.py`（5 个）—— 拒绝：分层设计与生成契约**
- `docs/CODE_MAP.md` §一 约定 scripts 只做 argparse+打印+退出码、实现沉 engine/；
  `scripts/templates/*.py` 是**逐字注入卡内源码**的模板，合并破坏生成契约。
- `scripts/tools/*.py` 每个都是 MCP registry 的独立工具入口（`Plugins/ops/tools/registry.py`
  + `test_code_map.py::CLI_OK` 分层断言），合并会改工具表面与地图。
- 本文件 §5 自己已标“不建议合并” → 维持。

### 10.4 验证记录

```sh
# 定向（改动模块）
python3 -m pytest -q Plugins/ops/tests/test_driver_fake.py Plugins/ops/tests/test_code_map.py \
  Plugins/ops/tests/test_entry_contract.py Plugins/ops/tests/test_floor_block.py \
  Plugins/ops/tests/test_floor_caliber.py Plugins/ops/tests/test_explore_and_hint.py
# → 22 passed, 2 warnings in 129.67s

# 冒烟
python3 -I Plugins/ops/engine/driver.py     # rc=0（旧命令保留）
python3 -I scripts/floor.py --help          # rc=0
python3 -I scripts/tools/explore.py --help  # rc=0

# 全量（容器、clone 根）
python3 -m pytest -q --continue-on-collection-errors
# after → 1704 collected / 1687 passed / 8 failed / 0 errors / 9 skipped
#         in 761.12s（失败 8 条与 §7 基线逐条同名）
```

### 10.5 边界与集成说明

- **未碰** P4/P5 文件、tests、卡数据；未跑 GPU/真臂。
- 本分支**不含** C1 的 -50 行死代码删除（在 `wip/clean-dead`）；两分支同 base，
  集成本分支无代码冲突；`CLEANUP-CODE.md` 的两个 commit 同源（cherry-pick），
  先合 `wip/clean-dead` 再合本分支即可顺接。
- 遗留（本轨未做，需其它轨前置）：`driver.py` 删文件（待 C2 迁 `test_driver_fake`）、
  `guard_no_bench` 删除（待 C2 改测试断言）、`explore()` 删除（收益不足，暂留）、
  §5 #5/#6 维持不合并。
