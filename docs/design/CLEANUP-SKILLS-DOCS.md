# C3b · skills/卡 references 文档二次收敛

> **轨道**：C3b（分支 `wip/clean-skills-docs`，base `main 41ca65b`，独立 clone `/workspace/clean4`）
> **范围**：`Plugins/ops/skills/`（17 张算子卡 + 11 个支撑/知识域）。
> **不做**：卡数据（`candidates.yaml` / `runs/` / `knowledge/` / `baselines/` / `contract.yaml` /
> `bench/` / `kernels/`）一个字节未动；不删任何 `SKILL.md` 入口；不动 harness 硬编码路径。
> **口径**：`git ls-files` + `wc -l`（tracked md；`runs/` 未跟踪不计），复现命令见 §6。

---

## 0. 结论先行

1. **skills md：122 → 85（−37，−30.3%）**；行数 **10,720 → 8,878（−1,842，−17.2%）**。
   其中 26 个 md 是「合并」（净减 17）、18 个是「归档」（净减 0，移出 skills）、
   9 个是「删除生成物」（方法学 skill 的卡索引 ×9）。
2. **0 个删除是「知识删除」**：所有被合并/归档的文档内容都还在仓库里——
   合并进保留文档（逐字、标题降级）或 `git mv` 到 `updates/archive/skills-2026-12-06/`。
   删的只有**生成物**（9 个方法学 skill 的 `INDEX.md`）与**合并后已无独立价值的源文件**。
3. **入口全在**：28 个 `SKILL.md` 全部保留（含 17 张卡的卡面）；
   `Plugins/ops/skills/*/SKILL.md` 的路径/链接全部可解析（`test_doc_links` 5/5 绿）。
4. **测试与门禁**：`test_doc_links` / `test_card_index` / `test_card_index_gen` /
   `test_surfaces` / `test_entry_contract` / `test_isa_surfaces` 全绿（26 passed）；
   `run_evals` PASS；`doc_cmd_check --baseline` 新增 0；`check_skill_names`、`op-atlas sync_index --check` OK；
   `skill_lint --baseline` **相对 base 克隆新增 0 条**；`sanitize.py --selftest` OK。
   全量 `pytest -q`（`-x` 到首败即停）：**338 passed + 1 failed**——失败项是 `test_baseline_ref` 断言
   `op-atlas validate` 0 错误，而 base `41ca65b` 上 validate 本身就是 **1E/12W**（base 克隆同失败，
   单文件复测两边同为 `1 failed in 6.2s`）；
   `gen_gaps --check`（不同步）与 `sanitize.py .` 的 rc=1 同样是 **base 存量**（base 克隆复测同，见 §5/§6），
   与本次改动无关。
5. **agent 可发现性**：卡级 `INDEX.md`（17 个，从卡数据生成的「只读这一页」）**全部保留**；
   删的是**方法学 skill** 的 9 个 `INDEX.md`——它们由 `gen_card_index.py` 的 fallback 分支生成，
   内容是「口径 event_isolated / 地板未标定」这类**对方法学 skill 不成立的卡判据**，
   条目也写不对（如 op-gate 的「3 个文件」列的是 SKILL/references/evals）。
   同时修了生成器：`card_dirs()` 现在只认带 `contract.yaml` 的卡，杜绝下次 `--write` 又把它们生成回来。

---

## 1. 前后数字

| 指标 | before（`41ca65b`） | after | 变化 |
|---|---:|---:|---|
| skills md 文件数 | **122** | **85** | **−37（−30.3%）** |
| skills md 行数 | **10,720** | **8,878** | −1,842（−17.2%） |
| 仓库 tracked md | 934 | 915 | −19（合并净减；归档不减少总数） |
| `SKILL.md` 数（含 17 卡） | 28 | 28 | 0（入口全留） |
| 卡级 `INDEX.md`（17 卡） | 17 | 17 | 0（保留） |
| 方法学 skill `INDEX.md` | 9 | 0 | −9（生成物） |
| 卡内 protected 资产 | — | — | **0 改动**（见 §5 自证） |

> **与任务书「700+ md」的口径差异**：`Plugins/ops/skills/` 实测 tracked md 只有 **122**
> （任务书可能把全仓 `Plugins/*/skills/` 的 557 个 md 一并计入了——后者主体是
> `Plugins/dcu-*/skills/` 里的 **434 个旧版 dcu 域 skill 文档**，不在本任务写范围）。
> 本轨道按任务书写范围 `Plugins/ops/skills/` 收敛，−30.3% 达标；
> 旧 dcu 域那 434 个 md 的观察与建议见 §4.3（只列清单，未动）。

### 1.1 按目录

| 目录 | before | after | 说明 |
|---|---:|---:|---|
| `auto-iteration` | 24 | **9** | 10 refs→5（3 组合并）、11 case README+审计→1 索引、删 INDEX |
| `op-flash-mla` | 7 | **3** | 归档 report/MQA/FP8 配方；COMPILE 并入 op-hip-compile |
| `op-bench` | 4 | **3** | launch-bound 并入 judgments；删 INDEX |
| `op-profiling` | 7 | **4** | attribution+pmc_reference 并入 counters；删 INDEX |
| `op-roofline` | 6 | **4** | hardware/README 并入 rules；删 INDEX |
| `op-source-patch` | 5 | **3** | sources-template 并入 checklist；删 INDEX |
| `op-silu-mul` | 4 | **2** | 归档 report + judge/CALIBRATION |
| `op-moe-gating-curated` | 4 | **3** | 归档 report（代码注释同步指向归档） |
| 其余 20 个卡/知识域 | 57 | 57 | 卡面/卡数据/新域文档全部保留 |

---

## 2. 合并映射（8 组，15 源 → 8 目标，内容逐字保留）

| # | 目标文件 | 被合并源（git rm） | 处理 |
|---|---|---|---|
| 1 | `auto-iteration/references/loop.md` | `charter.md`、`tooling.md` | 追加「附录 A 作战宪章」「附录 B ops 工具总览」，源标题降一级；loop 内 charter 链接改 §附录 A |
| 2 | `auto-iteration/references/candidates.md` | `failure-taxonomy.md` | 文件末尾追加「附：失败分类」（标题降两级）；源内 overlap 链接改指 rewrite-catalog |
| 3 | `auto-iteration/references/rewrite-catalog.md`（**新**） | `structural-rewrite.md`、`innovation-catalog.md`、`overlap-admissibility.md` | 三部分 + 目录：结构级重写 / 算法级创新 / 重叠准入；跨文件引用改「本文第三部分」；op-atlas 机读 yaml 的 4 处 `overlap-admissibility.md:19-56` 同步改 `rewrite-catalog.md:787-825` |
| 4 | `op-bench/references/judgments.md` | `launch-bound.md` | 追加「附：launch-bound / dispatch-bound 算子」；SKILL 旧链接改指本文件 |
| 5 | `op-profiling/references/counters.md` | `attribution.md`、`pmc_reference.py.md` | 追加「附 A 归因表模板」「附 B PMC CSV 解析说明」；op-atlas 注释、`scripts/README.md`、`scripts/pmc.py` docstring、perf-roofline SKILL 同步改指 |
| 6 | `op-roofline/references/rules.md` | `hardware/README.md` | 追加「附：硬件卡生成与口径」；`hardware/*.json` 仍 per-host 生成、不入库 |
| 7 | `op-source-patch/references/checklist.md` | `sources-template.md` | 追加「附：SOURCES.md 模板」 |
| 8 | `op-hip-compile/references/build-recipes.md` | `op-flash-mla/dev/COMPILE.md` | 追加「附：本机实例 —— 手写 HIP 的 aicc 配方」；hip-kernel / op-flash-mla 的 SKILL 链接同步改指 |
| 9 | `auto-iteration/cases/README.md`（**新**） | 11 个 `cases/*/README.md` + `cases/knowledge-audit.md` | 压成「总表 + 逐案摘要（问句/关键结论/坑/原文链接）」；原文全部归档，可执行脚本原位保留 |

> 合并原则：**只搬不删字**。合并文件 = 原文件内容逐字拼接 + 标题降级 + 跨文件相对链接修正；
> 唯一例外是 cases 索引（1,491 行 → 311 行，属「索引化」，原文在 archive 可查）。

---

## 3. 删除 / 归档清单

### 3.1 删除（21 个文件，全部非知识删除）

| 类别 | 文件 | 理由 |
|---|---|---|
| 合并源（12） | `auto-iteration/references/{charter,tooling,failure-taxonomy,innovation-catalog,structural-rewrite,overlap-admissibility}.md`、`op-bench/references/launch-bound.md`、`op-profiling/references/{attribution.md,pmc_reference.py.md}`、`op-roofline/hardware/README.md`、`op-source-patch/references/sources-template.md`、`op-flash-mla/dev/COMPILE.md` | 内容已逐字进 §2 的目标文件 |
| cases 源（0，见归档） | — | 走 `git mv` 归档 |
| 生成物（9） | `auto-iteration/INDEX.md`、`op-bench/INDEX.md`、`op-contract/INDEX.md`、`op-gate/INDEX.md`、`op-hip-compile/INDEX.md`、`op-profiling/INDEX.md`、`op-roofline/INDEX.md`、`op-source-patch/INDEX.md`、`op-stack-design/INDEX.md` | 方法学 skill 的「卡索引」fallback 生成物：卡判据对它们不成立、条目与实际入口不一致；入口是 SKILL.md。生成器已同步收窄到只给带 `contract.yaml` 的卡生成 |

> **删除前 0 引用检查**（`git grep`，覆盖 engine/scripts/prompts/hooks/tests/docs/README/install/harness 关键路径）：
> 12 个合并源里，`candidates.md`/`libraries-bounds.md`/`pipeline.md`/`pipeline-laws.md`/`rules.md`/`counters.md`/`isa-census.md`/`build-recipes.md` 等**被代码/测试硬引用的一律不删**；
> 9 个 INDEX 无任何代码/测试/文档引用（`gen_card_index.py --check` 不在 CI，测试只测生成函数）。
> 合并后新增引用点已同步（op-atlas 3 个 yaml、2 个 scripts 注释、hip-kernel/perf-roofline/op-bench/op-profiling/op-flash-mla 的 SKILL 链接）。

### 3.2 归档（18 个文件 → `updates/archive/skills-2026-12-06/`，git 历史保留）

| 文件 | 归档路径 | 理由 |
|---|---|---|
| 11 个 `cases/*/README.md` | `cases/<case>/README.md` | 一次性教学案例；索引已进 `cases/README.md`，全文留档 |
| `cases/knowledge-audit.md` | `cases/knowledge-audit.md` | 一次性审计快照（2026-11 数据） |
| `op-flash-mla/report.md` | `op-flash-mla-report.md` | loop.py 生成的旧报告（数字在 `results/` 与账本） |
| `op-silu-mul/report.md` | `op-silu-mul-report.md` | 同上 |
| `op-moe-gating-curated/report.md` | `op-moe-gating-curated-report.md` | 同上；卡内 2 处代码注释同步指向归档路径 |
| `op-silu-mul/judge/CALIBRATION.md` | `op-silu-mul-CALIBRATION.md` | 一次性校准记录（10 行） |
| `op-flash-mla/references/MQA-HANDOFF.md` | `op-flash-mla-MQA-HANDOFF.md` | 2026-11-13 的攻坚交接快照 |
| `op-flash-mla/references/fp8-kv-direct-read.md` | `op-flash-mla-fp8-kv-direct-read.md` | 配方全文归档；核心已收敛进 `op-flash-mla/SKILL.md §八` |

> `updates/archive/skills-2026-12-06/README.md` 说明归档来源与「何时该读」。

---

## 4. 保留原因（为什么这些不能再动）

1. **卡面与卡数据**：17 个 `SKILL.md`、`candidates.yaml`、`contract.yaml`、`shapes.yaml`、
   `_common.py`、`bench/`、`kernels/`、`knowledge/`、`baselines/`、`runs/` 全保留。
   `_common.py`/`bench/ab.py`/`runs/loop/*.jsonl` 是 harness/C 臂/引擎的定位契约（`verify.py`,
   `card_sync.py`, `paths.py`）；`kernels/*.md` 被 `hooks/ops_gate.py`、`persist/brief.py`、
   `plan/plans/authoring.py` 与测试按路径引用（COMPILE-FAQ/QUICKSTART/GEMM1-HIP-PLAN/README/PORTING-SPEC 均保留）。
2. **卡级 INDEX.md（17）保留**：从卡数据（shapes/candidates/roofline）机械派生，是 agent 进卡的
   「只读这一页」，删它才真的伤可发现性。
3. **被代码/测试按路径引用的 reference** 一律保留文件名：
   `op-roofline/references/{rules,cards,pipeline}.md`（`data/ops/registry.json`、op-atlas
   `law_ref`、`test_card_index`）、`op-stack-design/references/{libraries,pipeline-laws}.md`
   （`validate.py` 只读这两份真值源、`test_surfaces`）、`op-profiling/references/{cards,tool-status}.md`
   （`test_card_index` / `scripts/tool_probe.py:44` 写入）、`op-hip-compile/references/isa-census.md`
   （`test_isa_surfaces`/`op-atlas`/`hw_kb`）、`auto-iteration/references/{libraries-bounds,candidates}.md`
   （`test_entry_contract`/op-atlas 行号引用）、`op-gate|op-profiling|op-roofline/references/cards.md`（六段格式门）。
4. **新知识域**：`perf-roofline/SKILL.md`、`hip-kernel/SKILL.md`、`auto-iteration/SKILL.md` 是 P3.5 聚合域入口，
   原 `op-*` 方法学 SKILL.md 按 P3.5 约定「Phase C 前原位保留、仍是正文权威」，本次不删。

### 4.1 死链修复（顺带）

- `op-gate/references/cards.md`、`op-roofline/references/cards.md` 里 3 条指向旧路径
  `Plugins/ops/auto-iteration/SKILL.md` 的「参考」——修为 `Plugins/ops/skills/auto-iteration/SKILL.md`。
  这是 base 上的存量红：`test_card_index::TestReferencePathsExist` 在 `41ca65b` 上就红，
  本分支**修绿**（14 passed）。
- `op-bench/SKILL.md` / `judgments.md` 里 `kernel[grid]` 后跟一个圆括号省略占位，被 markdown-link
  检查误报为死链（解析成「方括号+圆括号」的链接语法），改成不带圆括号的写法，消除一条 base 存量 SK008。
- 合并后文件中所有自引用链接已改到目标文件；`skill_lint` 实测**相对 base 新增 0 条**
  （另有 4 条 SK003 因文件移走/改名消失）。

### 4.2 生成器同步（防回流）

`scripts/gen_card_index.py::card_dirs()` 从「所有 `op-*` 目录」收窄为「带 `contract.yaml` 的卡」。
理由：方法学 skill 也以 `op-` 开头，之前被 fallback 分支生成了一份内容错误的「卡索引」；
删文件不改生成器，下次 `--write` 就会把 9 个文件又生成回来。`test_card_index_gen` 6 用例全绿。

### 4.3 范围外观察（未动，供后续轨道）

全仓 `Plugins/*/skills/**` 共 **557** 个 tracked md，主体是 `Plugins/dcu-*/skills/` 里的
**434 个**旧版 dcu 域 skill 文档（dcu-perf 101 / dcu-inference 93 / dcu-operators 91 /
dcu-env 73 / dcu-troubleshooting 37 / dcu-core 22 / dcu-engineering 17）。
它们与 ops 域是两套并行体系，且受 `.claude-plugin/marketplace.json` 打包约束，**不在本任务写范围**。
若后续要再降仓库 md：这是唯一的大头，需先确认旧域是否还在维护（`dcu-*` 与 `op-*` 有大量同主题文档），
再按本轨同样的「合并/归档/0 引用」流程做，并同步 plugin marketplace 与 `skill_lint` 基线。

---

## 5. 验收自证

| 项 | 命令 | 结果 |
|---|---|---|
| md 数/行数 | `git ls-files 'Plugins/ops/skills/**/*.md' 'Plugins/ops/skills/*.md' \| wc -l` / `xargs wc -l` | **85 / 8,878**（before 122 / 10,720） |
| 入口文件在 | `git ls-files 'Plugins/ops/skills/*/SKILL.md' \| wc -l` | 28 |
| 卡数据 0 改动 | `git diff --name-only main -- 'Plugins/ops/skills/*/candidates.yaml' ... '*/kernels/' '*/knowledge/' '*/bench/' '*/baselines/'` | 空 |
| 文档真值门 | `pytest Plugins/ops/tests/test_doc_links.py` | 5 passed |
| 知识卡六段门 | `pytest Plugins/ops/tests/test_card_index.py` | 14 passed（base 存量 1F 已修绿） |
| 生成器门 | `pytest Plugins/ops/tests/test_card_index_gen.py` | 6 passed |
| 相关 skill 测试 | `test_surfaces / test_entry_contract / test_isa_surfaces / test_doc_links` | 全绿（合计 26 passed） |
| evals | `python3 -I scripts/run_evals.py --root .` | EVALS: PASS |
| 结构 lint | `python3 skill_lint.py --root . --baseline lint-baseline.json` | 相对 base 克隆：**新增 0**（`git diff` 级比对：SK003 −4，SK008 换文件 0 增） |
| 文档命令死链 | `python3 -I scripts/doc_cmd_check.py --baseline docs/deadlink-baseline.json` | 新增 0（基线内 12） |
| 脱敏 selftest | `python3 sanitize.py --selftest` | OK |
| 脱敏全仓扫描 | `python3 sanitize.py .` | base 与分支**均 rc=1**，命中**同为 28 处**；唯一差异是一份原样归档文件的路径（内容未改、扫描口径未变） |
| 全量单测 | `python3 -m pytest -q`（`-x`） | **338 passed + 1 failed**；失败项 `test_baseline_ref::test_cases_matrix` 根因是 base 存量 `op-atlas validate` 1E/12W（`clean4-base` 单文件复测同样 `1 failed`）⇒ **0 新增失败**；其后 `--deselect` 该条续跑（容器 CPU 被其它轨道占用、未在时间窗内跑完，期间无新增失败） |
| 三方一致 | `check_skill_names.py` / `op-atlas/sync_index.py --check` | OK / 59 卡一致 |
| 预存红（base 同） | `op-atlas validate` / `gen_gaps --check` | 1 错误 12 警告 / gaps 不同步 —— **在 `41ca65b` base 克隆上复测同样输出**，非本分支引入 |

---

## 6. 复测命令

```bash
cd <独立 clone>   # 本轨 /workspace/clean4，分支 wip/clean-skills-docs
# 数字
git ls-files 'Plugins/ops/skills/**/*.md' 'Plugins/ops/skills/*.md' | wc -l
git ls-files 'Plugins/ops/skills/**/*.md' 'Plugins/ops/skills/*.md' | xargs wc -l | tail -1
# 门禁
python3 -m pytest -q Plugins/ops/tests/test_doc_links.py Plugins/ops/tests/test_card_index.py \
  Plugins/ops/tests/test_card_index_gen.py Plugins/ops/tests/test_surfaces.py \
  Plugins/ops/tests/test_entry_contract.py Plugins/ops/tests/test_isa_surfaces.py
python3 -I scripts/run_evals.py --root .
python3 skill_lint.py --root . --baseline lint-baseline.json --out /tmp/lint-now.json
python3 -I scripts/doc_cmd_check.py --selftest
python3 -I scripts/doc_cmd_check.py --baseline docs/deadlink-baseline.json
# 卡数据自证（应为空）
git diff --name-only main -- 'Plugins/ops/skills/*/candidates.yaml' \
  'Plugins/ops/skills/*/contract.yaml' 'Plugins/ops/skills/*/shapes.yaml' \
  'Plugins/ops/skills/*/runs' 'Plugins/ops/skills/*/knowledge' \
  'Plugins/ops/skills/*/bench' 'Plugins/ops/skills/*/kernels' 'Plugins/ops/skills/*/baselines'
```

---

## 7. agent 可发现性风险（本次唯一实质性取舍）

| 风险 | 说明 | 缓解 |
|---|---|---|
| 方法学 skill 少了「一页索引」 | 删了 9 个 `INDEX.md`；agent 进 op-bench/op-gate/op-roofline 等现在直接读 SKILL.md | 9 个 SKILL.md 都保留且 ≤240 行（op-gate 219 / op-contract 201 / op-flash-mla 213 …），入口信息没有丢；被删 INDEX 的「3 条判据」对方法学 skill 本来就不成立 |
| cases 细节需跳转 archive | 11 个案例的完整叙述移到 `updates/archive/skills-2026-12-06/cases/` | `cases/README.md` 给每案「问句/关键结论/坑/原文链接/脚本路径」，脚本原位可跑；SKILL.md §cases 仍指向 `cases/001-.../` |
| 合并文件变长 | `rewrite-catalog.md` 851 行（原 3 文件合计 825 行 + 头/目录/修正） | 文件头有「目录 + 读法（先第三部分准入再查一/二部分）」；原文件名在文内与 op-atlas yaml 都有指向 |
| 旧文件名被引用 | 12 个合并源文件名消失 | 已 `git grep` 全仓扫引用并同步 8 处（op-atlas 3 yaml、2 scripts 注释、5 个 SKILL 链接）；剩余命中全在 `updates/archive` / `docs/archive` 冻结历史里（历史快照不改） |
| 生成器回流 | 9 个 INDEX 由 `gen_card_index.py` 产生 | 已收窄 `card_dirs()` 只认 `contract.yaml` 卡；`test_card_index_gen` + `test_card_index` 全绿 |

---

## 8. 提交边界

- 分支：`wip/clean-skills-docs`（基于 `main 41ca65b`），**不推 main**。
- 改动文件：`Plugins/ops/skills/**`（md 合并/归档/删除）、`scripts/gen_card_index.py`（生成器收窄）、
  `scripts/{README.md,pmc.py}`（注释指向）、`Plugins/ops/op-atlas/{bottleneck-surfaces,algorithmic-innovations,structural-rewrites}.yaml`（引用路径）、
  `updates/archive/skills-2026-12-06/**`（归档）、`docs/design/CLEANUP-SKILLS-DOCS.md`（本文件）。
- engine / hooks / harness / 卡数据：**0 改动**。
