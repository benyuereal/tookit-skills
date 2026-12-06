# INT-1 NOTES — 已完成分支合成 `wip/integration-v2`（容器验证）

> 执行：INT-1（task-81）· 2026-12-06 · 容器 `qwen38-yuebin-dflash2`（node3 `10.20.100.15`）
> 分支：`wip/integration-v2`（**push origin，未推 main**）· base `main = 41ca65b`
> 约束遵守：所有测试在容器内跑；未跑 GPU/真臂；未改动任何未完成分支。

## 0. 结论速览

- **合并 6/6** 分支（全部 `git merge --no-ff origin/<branch>`）；**冲突 0 个文件**；6 个分支 tip 均校验为 HEAD 祖先。
- 唯一被 git 自动合并的共享文件：`docs/design/GATES-LAYERING.md`（P4-B 改 2 行门表 + C3 改关联链接，两处均保留，语义未丢）。
- 全量 pytest（容器，`python3 -m pytest -q --continue-on-collection-errors`）：
  - clean-main 基线：**8 failed / 1687 passed / 9 skipped / 759.29s**（收集 1704）
  - 合并后首跑：**16 failed / 1977 passed / 9 skipped / 820.67s**（收集 2002）
  - 处理新增 8 红后终验：**8 failed / 1985 passed / 9 skipped / 801.82s** —— 失败集合与基线**逐条完全相同**，**新增红 0**。
- char：`test_characterization.py` **29/29 passed**（25 快照 + 4 结构，140.21s）
- P5/P4 相关 6 文件一批：**3 failed / 299 passed / 57.75s**；3 红为 P4-B×P5-B 的**读卡缓存/顺序依赖交互**（全量跑不触发、单文件跑触发），已定位根因并给修法，见 §5.2。
- 集成期间新增 3 个 commit：`b8d2c66`（char 快照重生成）、`89858ff`（本 NOTES 首版）、本 NOTES 更新 commit。

## 1. 环境与分支准备

- 独立 clone：`/workspace/int1`（`git clone -q --branch main /workspace/tookit-skills /workspace/int1`）+ `git checkout -b wip/integration-v2`。
- 把 clone 的 `origin` 切到 GitHub `git@github.com:benyuereal/tookit-skills.git`，本地仓 `/workspace/tookit-skills` 另存为 `seed` remote；`git fetch origin` 后 6 个分支均可从 `origin/wip/*` 取到（含 `p4-purpose@8ed83ec`、`clean-docs@c1f0b6d`）。
- 基线对照：独立 worktree `/workspace/int1-base`（main 41ca65b，未合任何分支）。
- 分支 tip 校验（均与任务给定 hash 一致）：

| 分支 | tip | merge commit |
|---|---|---|
| `wip/p4-dirty-base` | 3f3464c | e7db1de |
| `wip/p4-purpose` | 8ed83ec | 343d2dc |
| `wip/p5-task-model` | 80321b4 | 0db4711 |
| `wip/p5-decision` | 6143ad5 | 38e5369 |
| `wip/p5-prompts` | a23474d | a1d9818 |
| `wip/clean-docs` | c1f0b6d | 09cc00f |

## 2. 合并顺序与结果

按任务顺序执行 `git merge --no-ff origin/<branch> -m "merge(INT-1): ..."`，全部成功：

1. `p4-dirty-base`（P4-A 脏分母）：`loop_run_eval.py` +387、新增 `test_dirty_base.py`、`updates/handoff/P4-A-NOTES.md`
2. `p4-purpose`（P4-B purpose 后门）：新增 `engine/purpose_policy.py`、`test_purpose_exemption.py`；改 `deliverable/escalation/loop_*/nextstep/perf_evidence/hooks/ops_gate` 等 28 文件
3. `p5-task-model`（P5-A）：新增 `pipeline/task_registry.py`、`tasks/*/task.py`(12)、`prompts/tasks/*.md`(12)、`test_task_registry.py` 等 28 文件（纯新增）
4. `p5-decision`（P5-B）：新增 `pipeline/decision.py`、`test_decision_table.py`、设计文档（纯新增）
5. `p5-prompts`（P5-C，基于 80321b4）：新增 `pipeline/render.py`、`prompts/global.md`、`prompts/states/*.md`、`test_render_task_card.py`（相对 P5-A 的增量）
6. `clean-docs`（C3）：文档收敛（新增 `docs/INDEX.md`/`CLEANUP-DOCS.md`，18 份旧 handoff 归 archive，删 2 份重复计划并入设计文档附录）

- 校验：6 个 `origin/wip/<branch>` tip 全部 `git merge-base --is-ancestor` HEAD；`main..HEAD` 含 6 个 merge commit + 6 个分支 commit。
- 累计 diff vs main：109 files changed, +9376 / −474（不含快照 commit 与本 NOTES）。

## 3. 冲突与解决（冲突文件数：0）

- **真实冲突：0 个文件**，无需手工解冲突；所有 merge 均由 `ort` 策略完成。
- 自动合并的唯一共享文件 `docs/design/GATES-LAYERING.md`：
  - P4-B（8ed83ec）改门表 2 行：「证据门测试开关（仅 pytest 生效；arm 内出现记 WARN）」；
  - C3（c1f0b6d）改第 4 行关联链接 → `2026-12-06-pipeline-blackboard-design.md 附录 E`；
  - 解决方式：两处改动在 HEAD 中同时存在（`证据门测试开关` 出现 2 次 + 新链接行），逐处核对无覆盖、无语义丢失。
- P5-A/P5-C 同源文件（`pipeline/task_registry.py`、`tasks/*`、`prompts/tasks/*`、`P5-TASK-MODEL.md`）：P5-C 的父提交就是 P5-A（80321b4），同内容不产生重复/覆盖，merge 仅引入 a23474d 增量，符合「新结构优先（P5-A/C）」。
- 无冲突的结构原因：6 分支均从 41ca65b 分出，文件域基本不交（P4-A/P4-B 改 engine/钩子，P5-A/B/C 几乎纯新增文件，C3 仅文档与移动）。

## 4. 全量测试对比（容器，命令 `python3 -m pytest -q --continue-on-collection-errors`）

### 4.1 基线 clean-main @41ca65b（`/workspace/int1-base`）

- 收集 **1704**；**8 failed / 1687 passed / 9 skipped / 2 warnings in 759.29s**。
- 8 条既有红（环境/夹具类，与本次合并无关）：
  1. `tests/test_baseline_ref.py::TestBaselineRef::test_cases_matrix`
  2. `tests/test_card_index.py::TestReferencePathsExist::test_repo_paths_in_reference_section_exist`
  3. `tests/test_depth_rules.py::TestDepthRules::test_cases_matrix`
  4. `tests/test_evidence.py::TestEvidence::test_cases_matrix`
  5. `tests/test_ingest_check.py::TestSchemaContract::test_cases_matrix`
  6. `tests/test_scheduler_shadow.py::test_scheduler_task_type_matches_decided_stage`
  7. `tests/test_scheduler_shadow.py::test_s1_caliber_conflict_falls_back_to_s0`
  8. `tests/test_stage_registry.py::test_gate_s0_scenarios`

### 4.2 合并后首跑（快照未重生成，default 环境）

- 收集 **2002**；**16 failed / 1977 passed / 9 skipped / 2 warnings in 820.67s**。
- 16 红 = 基线 8 条（node id 完全一致）+ 新增 8 条：
  - `test_characterization.py::test_snapshot[...]` ×7
  - `hooks/test_hook_assembly.py::TestStageContract::test_staged_copy_contains_the_hook_script` ×1

### 4.3 新增 8 红的归因与处理

**(a) 7 条 char 快照红 = P4-B 有意输出变更，已重生成快照（commit `b8d2c66`）**

| 快照 | 差异 | 归因 |
|---|---|---|
| `history_moe__status_json` / `op-moe-layer-l1__status_json` | `brief` 172→178 行 | P4-B 给 moe 卡 `knowledge/brief.md` +6 行 |
| `op-moe-layer-l1__status_plain` | `brief` 172→178 行 + 新增规则 4 | 同上 + P4-B 全局 purpose 硬规则 |
| `op-flash-mla__status_plain` / `op-silu-mul__status_plain` | 新增规则 4「禁止用 `purpose` 绕门」 | P4-B 全局硬规则 |
| `history_moe__claim_tag_json` | claim 输出变为 `reasons:[purpose_exempt]`、checks 清空、带 purpose/why | P4-B claim/promote 对豁免 purpose 硬拒 |
| `persist__real_run` | brief 167→173 行 | P4-B brief +6 行 |

- 处理：`OPS_CHAR_REGEN=1 python3 -m pytest Plugins/ops/tests/test_characterization.py -q`（25 快照重生成 + 4 结构 passed）；`git diff` 逐条核对：**仅这 7 个文件、每处差异均可归因 P4-B，无意外 diff** → 单独 commit `b8d2c66`。重生成后 char 29/29 绿（见 §5.1）。
- 结论：这是「分支有意改了对外可观察输出、但没同步 char 契约」，不是合并语义丢失；快照已按新语义重冻结。

**(b) 1 条 hook 装配红 = 环境耦合，非合并缺陷**

- 断言：`staged 的 ops_gate.py 与仓库当前版本不一致`。
- 原因：harness `toolkit-opbench/harness/arms/c.py` 的 `SKILL_ROOT` 默认指共享仓 `/workspace/toolkit_skills`（→ `/workspace/tookit-skills`，main 版 `ops_gate.py`），而本 clone 的 P4-B 改过 `hooks/ops_gate.py` → 字节不一致。clean-main 基线能过，只是因为基线内容恰好等于共享仓内容。
- 验证：设 `OPBENCH_SKILL_ROOT=/workspace/int1`（harness 官方支持的测试换源开关）后该用例转绿（终验即在此配置下跑）。

### 4.4 终验（重生成快照后 + `OPBENCH_SKILL_ROOT=/workspace/int1`）

- 收集 **2002**；**8 failed / 1985 passed / 9 skipped / 2 warnings in 801.82s (13:21)**。
- 失败集合 = §4.1 的 8 条基线红，**逐条 node id 完全相同**；**新增红 0**。
- 备注：若按 default 环境（不设 `OPBENCH_SKILL_ROOT`）跑，终验为 9 红 = 基线 8 + §4.3(b) 环境耦合 1 条（非代码回归）。

## 5. char 与 P5/P4 专项测试

### 5.1 char（25 + 4）

```
python3 -m pytest Plugins/ops/tests/test_characterization.py -q
→ 29 passed in 140.21s        （25 条快照 + 4 条结构/环境断言）
```

### 5.2 P5/P4 相关（6 文件一批）

```
python3 -m pytest Plugins/ops/tests/test_task_registry.py \
  Plugins/ops/tests/test_decision_table.py Plugins/ops/tests/test_render_task_card.py \
  Plugins/ops/tests/test_purpose_exemption.py Plugins/ops/tests/test_dirty_base.py \
  Plugins/ops/tests/test_dirty_base_circuit_breaker.py -q
→ 3 failed, 299 passed in 57.75s
```

分文件：

| 文件 | 结果 |
|---|---|
| `test_task_registry.py`（P5-A） | 131 passed（0.81s） |
| `test_decision_table.py`（P5-B） | **3 failed**, 16 passed（18.33s） |
| `test_render_task_card.py`（P5-C） | 73 passed（0.24s） |
| `test_purpose_exemption.py`（P4-B） | 62 passed（37.62s） |
| `test_dirty_base.py`（P4-A） | 13 passed（0.12s） |
| `test_dirty_base_circuit_breaker.py`（P4-A 既有） | 4 passed（0.08s） |

**3 红 = 合并交互/读卡缓存顺序依赖（需后续修，非本分支冲突）：**

- 失败：`test_decision_table.py::test_signature_real_cards_traceable_and_readonly[{op-moe-layer-l1,op-flash-mla,op-silu-mul}]`
- 机制（已实测定位）：
  - P4-B `card.py` 读卡层在 `normalize_document` 自动补登豁免候选的 `exempt_reason`，并把「请补写」提示 `print(..., file=sys.stderr)`；`load_candidates` 有 `_CANDIDATES_CACHE`（按 mtime/size 缓存、返回**同一个 dict**），因此**同一进程内只有首次读某张卡会打 stderr**。
  - P5-B 该用例断言「纯函数不许 print 任何东西（stdout+stderr 都要空）」。若该进程里这张卡此前已被别的用例读过（卡对象已补登、缓存命中）→ 不打印 → 通过；若本用例是首次读卡 → 打印 → 失败。
- 证据：
  - 单文件 `test_decision_table.py` → 3 failed / 16 passed；
  - `test_blackboard_shadow.py test_decision_table.py` → **34 passed, 2 skipped**（黑板书先用例已读卡，缓存命中）；
  - `test_blackboard_fields.py test_decision_table.py` → 1 failed（只覆盖 moe/flash，silu-mul 仍首次读）；
  - 全量 2002 跑（合并首跑与终验）→ **0 条该红**（更早用例已读这三张卡）。
- 建议（归 P4-B/P5-B 任一）：① P4-B 侧把自动登记提示改 opt-in（如 `OPS_PURPOSE_WARN=1`）或只在非纯函数上下文输出；② P5-B 侧只断言 stdout 为空、允许 `[purpose]` 前缀的 stderr（弱化契约，不推荐）。
- 判定：**非合并语义冲突，是测试顺序依赖**（单独跑 P5-B 文件即红，需 CI 里加固定顺序或修上面一处）。

## 6. 剩余待合分支（本分支未包含、未改动）

`p4c`、`p5d`、`p5e`、`clean1/2/4`、`c4`（按 task-81 描述口径）。
另：`wip/clean-dead`、`wip/clean-tests`、`wip/p5-executor`、`wip/p3-*` 也未纳入本轮。

## 7. 复现命令

```sh
# clone + 分支（容器内）
rm -rf /workspace/int1 && git clone -q --branch main /workspace/tookit-skills /workspace/int1
cd /workspace/int1 && git checkout -b wip/integration-v2
git remote set-url origin git@github.com:benyuereal/tookit-skills.git && git fetch -q origin

# 合并（顺序）
for b in p4-dirty-base p4-purpose p5-task-model p5-decision p5-prompts clean-docs; do
  git merge --no-ff "origin/wip/$b" -m "merge(INT-1): wip/$b -> wip/integration-v2"
done

# 基线（独立 worktree main）
git worktree add -q /workspace/int1-base main
cd /workspace/int1-base && python3 -m pytest -q --continue-on-collection-errors

# 合并后全量（char 快照重生成后；OPBENCH_SKILL_ROOT 消除环境耦合的 hook 装配红）
cd /workspace/int1 && OPBENCH_SKILL_ROOT=/workspace/int1 python3 -m pytest -q --continue-on-collection-errors
```
