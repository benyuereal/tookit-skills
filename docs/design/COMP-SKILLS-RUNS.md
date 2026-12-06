# COMP-SKILLS-RUNS：skills 历史运行残留归档（skills 14,560 → 7,965 行，−6,595）

> 轨：COMP-SKILLS-RUNS（task-127）· 分支 **`wip/comp-skills-runs`**（base main `1af2b9a`，**不推 main**）
> 环境：`ssh root@10.20.100.15` + `docker exec -i qwen38-yuebin-dflash2`；容器内测试，**未跑 GPU / 真臂**
> 纪律：只搬不删（`git mv` 保留结构）；卡数据（candidates / knowledge / baselines / loop 账本）不动

---

## 0. 结论摘要

| 指标 | 前（main `1af2b9a`） | 后（本分支） | 变化 |
|---|---:|---:|---:|
| skills `**/*.py` 行数 | **14,560** | **7,965** | **−6,595（−45.3%）** |
| skills `**/*.py` 文件数 | **141** | **76** | **−65（−46.1%）** |
| 其中 `runs/` 下 `.py` | 6,595 | **0** | — |
| skills 内 `runs/` 文件总数 | 1,696 | 1,559 | −137 |
| 归档区 `updates/archive/skills-runs-2026-12-06/` | — | **137 文件 / 10,221 行 / 856K** | 新增（保留结构） |
| 完整套件（`pytest -m "not __never__"`） | 6 failed / 549 passed / 1 skipped | **6 failed / 549 passed / 1 skipped** | **0 NEW**（同一失败集） |
| char 快照 | 23 条 / 26 collected（含 3 条结构断言） | **23 条 / 26 collected** | **不变** |
| `sanitize.py .` | FAIL 72 行命中 | **FAIL 72 行命中** | 0 新增（归档前脱敏 1 处） |
| `doc_cmd_check.py --baseline` | 15 条死链 | **15 条死链** | 0 新增 |
| `run_evals.py --root .` | PASS | **PASS** | 一致 |
| `check_data_contract.py` | 0 PASS / 5 FAIL / 5 SKIP | **完全相同** | 0 变化 |

**口径澄清**：14,560 是 main 的**工作区实测值**（`find Plugins/ops/skills -name '*.py' | xargs cat | wc -l`）。
`runs/` 被 `.gitignore` 的 `**/runs/` 全忽略，所以这些行**在 git 里本来就不存在**（`git ls-files` 只数到 76 文件 / 7,965 行）。
本轨要清掉的是「工作区/skills 树里 6,595 行运行残留」，让 `skills/**/*.py` 的口径与 git 跟踪口径一致。

---

## 1. 残留清单（137 文件 / 10,221 行；`.py` 65 文件 / 6,595 行）

| 原位置 | 文件 | 行数 | `.py` 文件 | `.py` 行数 | 是什么 |
|---|---:|---:|---:|---:|---|
| `op-moe-layer-l1/runs/a3-backup-20261203T202944/` | 6 | 955 | 2 | 873 | moe 卡旧实现扁平备份（`_common.py` 309 行 + `baselines__impl-d.py` 564 行） |
| `op-flash-mla/runs/sediment/opbench-1129-mla-sparse-l1/` | 40 | 1,787 | 20 | 1,167 | 11-29 C 臂沙箱抢救副本（20 个探针脚本） |
| `op-fused-add-rmsnorm/runs/sediment/opbench-1129-norm-fused-add-rmsnorm-l1/` | 22 | 1,586 | 11 | 1,160 | 同上（HIP/triton 探针） |
| `op-moe-topk-gating/runs/sediment/opbench-1129-moe-gating-l1/` | 63 | 5,619 | 31 | 3,224 | 同上（最大一份：31 个探针脚本 + 33 份 results） |
| `op-silu-mul/runs/sediment/opbench-iter-1129-silu/` | 6 | 274 | 1 | 171 | 同上（含 `_common.py` 副本） |
| **合计** | **137** | **10,221** | **65** | **6,595** | |

> 精确对齐任务书的 873 / 5,722 行：`sediment/**` 的 `.py` = 1,167 + 1,160 + 3,224 + 171 = **5,722**；`a3-backup-*` = **873**。合计 6,595。

`sediment/` 的 `SOURCE.md` 自己写明了来源（例）：
> 三臂：C（toolkit-skills），题 `moe-gating-l1`；沙箱：`/tmp/opbench-run/_archive_1129/round2/C__moe-gating-l1`；
> 卡：`op-moe-topk-gating`；时间：2026-11-29T14:50:45+08:00；
> 说明：该次 C 臂判定 `invalid:no_loop_evidence`（插件未加载时产生），**沙箱数字只作线索，未主线复跑**

即：**结论/线索未被引用，数字未进主线**，所以搬走不丢证据链。

---

## 2. 引用核查（归档前，`git grep` 逐条）

### 2.1 代码引用：0

| 查什么 | 结果 |
|---|---|
| `runs/sediment` / `a3-backup` 出现在 `Plugins/ops/skills/**` | **0 命中** |
| 同上出现在 `engine/` `hooks/` `pipeline/` `scripts/` `tests/` | **0 命中** |
| 同上出现在 `toolkit-opbench/harness/**` | **0 命中** |
| 同上出现在 `Plugins/ops/tests` / 根 `tests/` | **0 命中** |

### 2.2 唯一的 `.md` 提及：历史计划（不是可执行引用）

`updates/handoff/archive/2026-11/PLAN-SEDIMENT-2026-11-29.md` 6 处提到 `runs/sediment/<tag>/`，
但那是**当时抢救方案的原文快照**（"复制 impl → runs/sediment/<tag>/impl.py" 这类历史动作），
且该文件本身在 `archive/` 下 —— `doc_cmd_check.py` 的 `SKIP_DIRS` 含 `archive`，不参与死链门禁。
按归档区"历史文档按快照冻结、不改写"的约定，**不改**。

### 2.3 glob 核查：路径写死，不扫 `runs/` 全树

任务书要求确认 `_common.py` / `bench/ab.py` / bootstrap / harness 是否按 `runs/*` glob。
逐条实测结论：**没有一处 glob `runs/*` 全树**。

| 位置 | 实际访问的路径 | 会不会扫到 sediment/a3-backup |
|---|---|---|
| `_shared/cardkit.py:86-92` | `Path(card)/"runs"/"forged"`（`forged_variants` / `load_forged`） | **不会**（只认 `runs/forged/*.py`） |
| 卡内 `_common.py`（如 `op-fused-add-rmsnorm:45`） | `FORGED_DIR = .../runs/forged` | **不会** |
| `engine/plan/preflight.py:72` | `card/"runs"/"forged"` | **不会** |
| `engine/loop.py` / `ctx.py` / `ledger.py` / `perf_targets.py` | `runs/loop`、`runs/isa`、`runs/pmc`、`runs/receipts`、`runs/persist`、`runs/advance` | **不会**（每条都是具体子目录） |
| `scripts/op_bootstrap.py` | 只在 docstring/候选文本里提 `runs/loop/*.jsonl`；不 glob | **不会**（`--selftest` PASS） |
| `scripts/skill_eval.py:56` | `SKIP_DIRS = {..., "runs"}` —— 显式跳过整个 `runs` | **不会** |
| `scripts/run_evals.py:26` | `SKIP_DIR_NAMES` 不跳 `runs`，但只认 `<...>/skills/<skill>/SKILL.md` | **不会**（不进子目录判 skill） |
| `skill_lint.py` | SK003/SK008 走 `os.walk(root)`，无 `runs` 排除 | **会遍历** → 见下 |
| `sanitize.py` | `ROOT.rglob("*")`，`SKIP_DIRS={".git"}` | **会遍历** → 见下 |
| `toolkit-opbench/harness/launch.py` | `toolkit-opbench/runs/<arm>/...`（另一套命名空间） | **不会**（跨仓，且是 `ROOT/runs`） |

**两个会遍历 `runs/` 的例外，已处理/已量化**：

1. **`skill_lint.py` SK003（文件命名 kebab-case）**：会走到 `runs/` 下，历史残留里有
   `非py用下划线` / `含大写` 的文件名 → 归档后这些违规自然消失。
   实测 `SK003 457 → 398`（−59），`新增违规 593 → 534`。**是变好，不是变坏**；
   `RESULT: FAIL（新增违规）` 在 main 上本来就是红（main 534 条，同 `lint-baseline.json` 已漂移），本轨**不引入新增**。
2. **`sanitize.py`（全仓脱敏扫描）**：会扫到归档内容。归档里唯一 1 处内部路径
   （`op-flash-mla/.../results/_correct.json` 的 `/builds/<internal-group>/flashmla/...`）
   **归档前已换成占位符** → 改后 `sanitize.py .` 命中数与 main **逐行一致**（72 行）。

**逐文件继承的 glob（`runs/*` 之外）无需新增排除**。任务书的"若有 glob 需同步排除"一项 → 结论：**无此需求**。

---

## 3. 归档映射（`git mv`，结构原样保留）

```
updates/archive/skills-runs-2026-12-06/
├── README.md                                          ← 新增（归档说明，含清单/引用核查/脱敏）
├── op-moe-layer-l1/runs/a3-backup-20261203T202944/    ← 6 文件（扁平备份，原样）
├── op-flash-mla/runs/sediment/opbench-1129-mla-sparse-l1/
├── op-fused-add-rmsnorm/runs/sediment/opbench-1129-norm-fused-add-rmsnorm-l1/
├── op-moe-topk-gating/runs/sediment/opbench-1129-moe-gating-l1/
└── op-silu-mul/runs/sediment/opbench-iter-1129-silu/
```

执行方式（**两段提交**，为了 git 里有 `R` 重命名记录、可 `--follow` 追溯）：

1. `7cb168d`：先 `git add -f` 把 137 文件**在原路径**入库（它们此前被 `**/runs/` 忽略，
   git 里根本没有对象；不先入库 `git mv` 就只是普通删除+新增）。
2. `347f40a`：`git mv` 到归档区（git 记为 136 个 `R` + 1 个 `RM`），
   同时补 `.gitignore` 否定规则、脱敏 1 处。

**没有 `rm` 任何文件**（`git status` 全为 `R`/`RM`，`git ls-files` 归档区 137 个）。

### 3.1 `.gitignore` 的必要补充

`**/runs/` 会把归档区里按原结构保留的 `runs/` 也忽略掉 → "已跟踪却被 ignore"
（`git ls-files -ci` 报警、下次改动必须 `-f`）。补两条**只放行归档区**的否定规则：

```gitignore
# 归档区按原路径保留 `runs/`（结构可原样恢复），但不能被上面的 `**/runs/` 当成
# 运行时产物忽略：忽略 + 已跟踪 = `git ls-files -ci` 常年报警，下次改动还得 -f。
# 只放行归档区，卡内 `runs/` 仍然全忽略（证据不入库的约定不变）。
!updates/archive/**/runs/
!updates/archive/**/runs/**
```

实测：`Plugins/ops/skills/*/runs/*` **仍命中** `.gitignore:5:**/runs/`（rc=0）；
归档区文件**不再命中**（rc=1）。`git ls-files -ci --exclude-standard` 无新增。

---

## 4. 测试与门禁证据（容器内实测）

### 4.1 完整套件：0 NEW

两个**同源 clone** 对照（`/workspace/skillsruns-pristine` = main 无残留；
`/workspace/skillsruns` = 分支+归档），同容器、同命令 `pytest -m "not __never__" -q`：

| 运行 | 结果 | 耗时 |
|---|---|---|
| pristine（main `1af2b9a`） | **6 failed / 549 passed / 1 skipped** | 321.04s |
| 本分支（归档后） | **6 failed / 549 passed / 1 skipped** | 319.44s |

失败集**逐条完全一致**（全是 main 已有的红，与本轨无关）：

```
FAILED Plugins/ops/tests/test_characterization.py::test_snapshot[history_moe__next_json]
FAILED Plugins/ops/tests/test_characterization.py::test_snapshot[op-flash-mla__next_json]
FAILED Plugins/ops/tests/test_characterization.py::test_snapshot[op-flash-mla__status_json]
FAILED Plugins/ops/tests/test_characterization.py::test_snapshot[op-flash-mla__status_plain]
FAILED Plugins/ops/tests/test_characterization.py::test_snapshot[op-moe-layer-l1__next_json]
FAILED Plugins/ops/tests/test_gates.py::test_gate_s1_scenarios
```

> 这 6 条是 main 的 `char_snapshots` 与当前 HEAD 输出漂移 + `s1_profile_gate` 证据门
> （`stage.s1_evidence` 要求 PMC/ISA/TRACE），**在 pristine clone 上同样红** → 非本轨引入。

### 4.2 char：26 collected / 23 快照，不变

```
pytest -m char --collect-only  →  26/556 tests collected
ls Plugins/ops/tests/fixtures/char_snapshots/*.txt | wc -l  →  23
```
（26 = 23 条快照 + 3 条结构/环境断言；归档前后**同一数字**）

### 4.3 其它门禁：与 main 逐行一致

| 检查 | pristine（main） | 本分支（归档后） | 结论 |
|---|---|---|---|
| `sanitize.py .` | FAIL 72 行 / 2,366 文件扫描 | FAIL **72 行** / 2,495 文件扫描 | 命中集**逐行一致**（仅文件计数 +129 = 新增归档文件）；0 新增 |
| `sanitize.py --selftest` | — | **SELFTEST OK** | 规则表未被破坏 |
| `scripts/doc_cmd_check.py --baseline` | 死链 15 条 / 899 md | 死链 **15 条** / 894 md | 0 新增（归档区在 `SKIP_DIRS`） |
| `scripts/doc_cmd_check.py --selftest` | — | **SELFTEST OK** | |
| `scripts/run_evals.py --root .` | PASS（20 skill / 163 skill 统计） | **PASS**，输出逐字节一致 | 0 变化 |
| `scripts/check_data_contract.py` | 0 PASS / 5 FAIL / 5 SKIP | **完全相同**（diff 空） | 0 变化 |
| `scripts/op_bootstrap.py --selftest` | — | **selftest PASS**（含"生成的卡 bench/acc_probe 合契约"） | 卡 bootstrap 未受影响 |
| `Plugins/ops/op-atlas/validate.py` | 1 错误 / 12 警告（`rope-mla`/`rope` 缺 evidence） | 同 | main 已有，非本轨 |
| `scripts/gen_gaps.py --check` | rc=1「gaps.md 与卡片不同步」 | 同 | main 已有，非本轨 |
| `skill_lint.py --baseline lint-baseline.json` | 新增违规 **534**、`RESULT: FAIL` | 新增违规 **534**（pristine 同值） | **0 新增**；SK003 反而 −59 |
| `toolkit-opbench` `pytest tests -q` | — | **477 passed / 2 skipped / 66 subtests** | 跨仓 harness 全绿 |

### 4.4 `skill_lint` 的 SK003 变化为什么是好事

`SK003 457 → 398`（−59）：被归档的残留里有 59 个文件名违反 kebab-case
（`baselines__impl-d.py`、`_ab_entry.py`、`bench_std.py`、`20261129.jsonl` 等）。
它们从 skills 树里消失 → 违规自然减少。**`新增违规` 总数与 pristine 相同（534）**，
即本轨没有引入任何新的 lint 违规，而 `lint-baseline.json` 本来就是漂移态。

---

## 5. 提交

| commit | 内容 |
|---|---|
| `7cb168d` | 先把 137 文件在原路径 `git add -f` 入库（137 files / +10,321 行），为 `git mv` 留历史 |
| `347f40a` | `git mv` 到 `updates/archive/skills-runs-2026-12-06/`（136 R + 1 RM）+ `.gitignore` 归档区放行 + 脱敏 1 处 |
| （本报告） | `docs/design/COMP-SKILLS-RUNS.md` + 归档区 `README.md` |

分支：`wip/comp-skills-runs`（base `1af2b9a`），推送 origin；**不推 main**。

---

## 6. 未做 / 明确不动

| 项 | 为什么不动 |
|---|---|
| 卡内 `runs/loop` / `runs/isa` / `runs/pmc` / `runs/forged` / `runs/persist` / `runs/receipts` 等**运行时账本** | 是**证据**，`.gitignore` 全忽略、三臂 copytree 依赖它做 carryover；动它会打断 loop-evidence 门与 attempt 状态 |
| `runs/` 下**非 .py** 的 1,559 文件（1,696 − 137） | 同样是运行时产物，不是本次"skills 代码行数口径"的对象 |
| `gaps.md` / `op-atlas` 的 1 错误 12 警告 | main 已有红，与 skills `runs/` 无关，属别的轨 |
| `skill_lint` 的 534 条新增违规 / 15 条文档死链 / 72 行脱敏命中 | main 已有；本轨只保证 **0 NEW**，不去清零历史债 |
| 5 个变空的 `Plugins/ops/skills/<卡>/runs/` 目录 | git 不跟踪空目录；工作区留空目录无副作用（真臂会往里写账本）。**不删**，避免让"卡没有 runs 目录"看起来像异常态 |
| `PLAN-SEDIMENT-2026-11-29.md` 里的历史路径 | 归档区历史文档按快照冻结，不改写；`doc_cmd_check` 已 skip `archive` |

---

## 7. 一句话

skills 的 6,595 行"代码"其实是 `runs/` 里的历史跑批残留（sediment 5,722 + a3-backup 873），
**0 代码引用、0 glob 消费**；`git mv` 到 `updates/archive/skills-runs-2026-12-06/` 后
skills `.py` 从 **14,560 → 7,965 行**（141 → 76 文件），完整套件、char 26、sanitize/doc/evals/lint
全部 **0 NEW**（与 pristine clone 同一失败集）。
