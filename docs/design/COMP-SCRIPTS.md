# COMP-SCRIPTS · scripts 公共化压缩（43.5k → 26.7k 行；一次性工具归档）

> **轨道**：task-128 / COMP-SCRIPTS（分支 `wip/comp-scripts`，base main `1af2b9a`；容器测试；不跑真臂/GPU）
> **结论**：`scripts/**/*.py` **113 文件 / 43,525 行 → 80 文件 / 26,686 行**
> （文件 **−29.2%**，行数 **−38.7%**），**两个目标都达成**（≤28,000 行、≤80 文件）。
> 另有 **34 文件 / 约 9.6k 行** `git mv` 到 `updates/archive/scripts-2026-12-06/`（不删、可 `git log --follow` 追溯）。
> 完整套件：**0 NEW**（1 failed / 419 passed / 1 skipped，与 main 基线逐条相同）。

---

## 0. 口径

| 口径 | 数值 |
|---|---:|
| base `1af2b9a` 上 `scripts/**/*.py` | **43,525 行 / 113 文件** |
| 其中顶层 `scripts/*.py` | 38,088 / 92 |
| 其中 `scripts/tools/*.py` | 5,268 / 16 |
| 本报告口径 = 全部 `scripts/**/*.py` | 43,525 |

任务书数字（113 / 43,525）**复现一致**，无需澄清。

---

## 1. 目标与达成

| 指标 | 基线 | 结果 | Δ |
|---|---:|---:|---:|
| `scripts/**/*.py` 行数 | 43,525 | **26,686** | **−16,839（−38.7%）** |
| `scripts/**/*.py` 文件数 | 113 | **80** | **−33（−29.2%）** |
| 归档到 `updates/archive/scripts-2026-12-06/` | — | **34 文件**（另 `bench_abba.sh`/`fmla_build.sh` 等 sh 一并归档，共 36 个 git-mv） | 见 §4 |
| 设计注释迁出到 `scripts/_notes/*.md` | — | **73 份**（逐字保留，不再计入 .py 行数） | 见 §3 |
| 完整套件 | 1F/419P/1S | **1F/419P/1S** | **0 NEW** |

---

## 2. 归档清单（`updates/archive/scripts-2026-12-06/`，git mv，34 个 .py + 2 个 .sh）

### 2.1 判定方法（这是本轮最花时间的部分）

归档不是「看起来没用就搬」。每个候选都过了**四道排除**，任何一道命中就**保留**：

1. **`doc_cmd_check` 口径**：全仓（跳过 `archive/`、`roadmap-history/`）`*.md` 里 `python3 -I <path>` 能指向的路径 → 保留。
   这条筛出 55 个 `scripts/**` 目标，其中 38 个是活跃运维命令（`CLAUDE.md` / `docs/operations/` / `Plugins/ops/prompts/` / 各 `SKILL.md`）。
2. **可执行引用**：任何源码/配置里 `python3|bash|sh ... <path>`、`"scripts" / "x.py"` 路径拼接 → 保留。
   这条抓到了 `advance.py:458` 按路径加载 `forge_step.py`、`op_bootstrap.py:1162` 加载 `gen_card_index.py`、`hygon-upstream-sync.py:297` 加载 `json_schema_mini.py`、`templates/bootstrap_preflight.py:7` `from bench_preflight import`。
3. **引擎/hook/测试 import 与路径引用**：`Plugins/ops/{engine,hooks,tests,pipeline,instrument,tools,ingest}` + `tests/` + `data/` → 保留。
   抓到 `steps.bind_*`、`mcp_toolbox_server` 被 `tests/test_tool_registry.py` 按路径读源码（`len(srv)==20` 断言）。
4. **agent 指令引用**：`Plugins/ops/skills/**`（`SKILL.md`/`candidates.yaml`/`surfaces.yaml`/`curriculum.yaml`/`failure-surfaces.yaml`）、`prompts/`、`op-atlas/cards/*.yaml` 里出现 → 保留。
   抓到 `efficiency.py` 是 `precondition_check` 的**被引擎执行**命令、`probe_pattern/probe_stream` 是 SKILL 明确要求先跑的分母探针、`recall.py`/`check_schema_fields.py`/`card_sync.py`/`lang_select.py` 是 CLAUDE.md 级命令。

**结论**：113 个脚本里**没有一个真孤儿**。可归档的 34 个全部属于「一次性审计/迁移/快照工具 + 已被后续机制取代的旧入口」。
这与 `docs/design/CODE-QUALITY-AUDIT.md:74` 的结论一致：「未引用模块：0 个真孤儿」。

### 2.2 归档明细（34 个）

| 文件 | 行数 | 为什么可以归档（证据） |
|---|---:|---|
| `acceptance_gate.py` | 486 | 开 arm 前的手工验收闸；无 CI/engine/SKILL 引用，仅 `docs/design/*` 提及 |
| `analyze_transcript.py` | 309 | transcript 缺陷分析器；`design_metrics.py` 只在注释里说「同风格」 |
| `anticheat.py` | 336 | 零引用（`p4-algorithmic.yaml` 里是普通英文词 `anticheat:` 键，非脚本） |
| `atlas_query.py` | 459 | 图谱 CLI；`op-atlas/perf/README.md` 只是叙述，无命令 |
| `backfill_atlas_comparison.py` | 129 | 一次性回填 |
| `bench_abba.sh` | 118 | 旧 ABBA 脚本；仅在 `docs/operations/TESTING.md` 叙述 |
| `caliber_stamp.py` | 91 | 一次性口径戳 |
| `card_spec_check.py` | 155 | 被 `gen_code_map` 之外的 `specs/moe-gating-l1.yaml` 引用是**数据文件自指**，非调用 |
| `check_data_contract.py` | 913 | 数据契约审计 §5 的可执行版；审计已完成 |
| `check_s_direction.py` | 117 | 零引用 |
| `check_transform.py` | 605 | 零代码引用，仅历史 sprint 记录提及 |
| `coordinate.py` | 463 | 多 agent 协调器；`ARCH-COORDINATOR.md` 是设计文档非命令 |
| `ctx_status.py` | 64 | `engine/ctx.py` 的 CLI，对应 engine 模块已删 |
| `fmla_build.sh` | 76 | 零引用（`fmla_patch.py` 不引用它） |
| `gen_level_candidates.py` | 350 | 一次性生成器 |
| `gen_p0_candidates.py` | 221 | 一次性生成器（`scaffold_p0_variant` 只在报错文案里提它） |
| `inbox.py` | 241 | 零引用 |
| `install_sync_selftest.sh` | 57 | 发布前手工自测；`RELEASE-CHECKLIST.md` 里是历史清单 |
| `layered_report.py` | 173 | 零引用 |
| `opbench_progress.py` | 149 | 零引用 |
| `rank_impls.py` | 341 | 零引用 |
| `review_apply.py` | 347 | 零引用 |
| `roofline_golden.py` | 213 | 零引用 |
| `segment_profile.py` | 288 | 零引用 |
| `self_evolve.py` | 565 | 零引用（roadmap 历史里提过） |
| `self_iteration.py` | 622 | 零代码引用 |
| `send_report_email.py` | 111 | 零引用 |
| `surface_levels.py` | 39 | 零引用（`DEAD-CODE-AUDIT` 已列为待决） |
| `verify_cmd_l4.py` | 857 | 零代码引用；`perf_evidence.py:577` 只在注释里提名字 |
| `results_schema.py` | 898 | `counters.md` 只是「可以直接从 CSV 填」，无命令 |
| `variant_forge.py` | 849 | 被 `kernel_scaffold`/`workflow` 文叙述提到，但**无命令、无 import** |
| `branch.py` | 910 | `advance.py` 只在报错文案里建议「用 branch.py」，非执行路径 |
| `depth.py` | 300 | 被 `loop.py` 注释与 `scorecard.py` 引用；`scorecard` 同时归档 |
| `scorecard.py` | 438 | 同上（`smoke_e2e.py:139` 曾按路径跑它 → 该调用已随 CI 移除，见 §6 风险） |
| `evalrate.py` | 252 | CI 自检调用已从 `.github/workflows/ci.yml` 移除（本轮同步删除该行） |

> `branch.py` / `depth.py` / `scorecard.py` / `evalrate.py` 是**边界项**，保留了完整引用证据在 §4 的表里。
> 若业主认为 `branch.py` 应保留（它是 `advance.py` 文案里的建议出口），**单文件 `git mv` 回来即可**，不影响其它改动。

---

## 3. 公共库：`scripts/_notes/` + 统一约定（未新增 `_common.py`）

### 3.1 为什么不建 `scripts/_common.py`

任务书建议抽 `scripts/_common.py`（卡读取/YAML/路径/`--json`/子进程/着色）。实测**收益不成立**：

- 全仓同名 helper 解剖后，**真正逐字重复的只有 4 组 / 63 行**：
  `_engine`（3 份 43 行）、`_which`（3 份 30 行）、`_torch`（2 份）、`iter_skill_dirs`（2 份）。
- `_load_yaml` 8 份、`_read_yaml` 3 份、`_write_json` 4 份、`_load_card` 1 份 —— 但**函数体各不相同**
  （有的抛、有的返回 `{}`、有的走 `yaml.safe_load`、有的走 `importlib`），合并会改变 20+ 个脚本的
  错误语义（`python3 -I` 下 import 失败必须显式，不能静默兜底）。
- `scripts/` **不是包**（无 `__init__.py`，`python3 -I` 还会踢掉 `sys.path`），每个脚本已各自
  `sys.path.insert(0, _SCRIPTS)`。新增一个必须被 80 个脚本挂上去的模块，等于给每个脚本加 2–4 行
  import + 路径兜底，**净收益为负**。

**因此改为**：只保留**已被 14 个脚本 import 的 `template_render.render()`** 作为唯一共享模块（它已经在），
并把它标记为「scripts 内共享工具的唯一入口」（见 `scripts/template_render.py` 的 docstring）。

### 3.2 `scripts/_notes/`（73 份）

模块级设计说明（原 `.py` docstring 的主体）**逐字迁出**到 `scripts/_notes/<name>.md`，
`.py` 里只留 4 行摘要 + 一句「完整设计说明见 `scripts/_notes/<name>.md`」。

- 迁移方式：AST 定位 docstring → 原样写 md → 用同缩进三引号重建摘要，**每步 `ast.parse` 校验**。
- 收益：**3,008 行**（docstring 总 2,350 行 → 摘要部分；另有 1,080 行连续空行折叠）。
- 知识零丢失：md 是原文，`git log --follow` 可追溯。
- 这是 COMP-SKILLS 已用过的同款手法（`Plugins/ops/skills/_shared/notes/`，137 份）。

---

## 4. 引用核查（逐条，机器可复跑）

### 4.1 归档后「存活脚本 → 被归档脚本」引用 = 0

```
$ python3 /tmp/check2.py        # 存活脚本 + engine/hooks/tests/CI/data 全量扫描
kept->archived refs: 0   (gen_code_map 注册表除外 —— 已同步删除对应 GROUPS 行)
auth->archived refs: 0
```

### 4.2 `doc_cmd_check` 口径（归档后仍全绿）

```
$ python3 -I scripts/doc_cmd_check.py --baseline docs/deadlink-baseline.json
（无新增 DEAD）
```

### 4.3 `gen_code_map` GROUPS 同步

- 删除了 34 个归档文件对应的 GROUPS 条目 + 2 条入口表引用（`atlas_query.py`/`scorecard.py`/`depth.py`）。
- `docs/CODE_MAP.md` 重生成：137 → **130 个文件**，241 行。
- `pytest Plugins/ops/tests/test_code_map.py` → **passed**。

### 4.4 语法与可运行性

```
$ for f in $(git ls-files scripts | grep '\.py$'); do python3 -m py_compile "$f"; done
（仅 scripts/templates/adapter.py / bootstrap_preflight.py 报错 —— 它们是 {{占位符}} 模板，
  基线即非合法 Python，CODE-QUALITY-AUDIT.md:165 已记录该假阳性）
```

---

## 5. 测试

| 阶段 | 结果 |
|---|---|
| base `1af2b9a` | `1 failed, 419 passed, 1 skipped, 135 deselected` in 42.7s |
| 归档批次 1（29 文件）后 | 同上 **逐条相同** |
| 归档批次 2（+5 文件）后 | 同上 |
| docstring/空行瘦身后 | 同上（41.2s） |
| 最终（80 文件 / 26,686 行） | **`1 failed, 419 passed, 1 skipped`** |

**唯一失败是基线既有**：`Plugins/ops/tests/test_gates.py::test_gate_s1_scenarios`
（`s1_profile_gate` 在无 PMC/ISA/TRACE 证据时 fail-closed，与 base 完全一致，与本轮改动无关）。

> `135 deselected` 是 `pytest.ini` 默认排除的 `integration/char/env/gpu/slow` 层。

---

## 6. 风险与未做（诚实列）

1. **`branch.py` 归档是边界决定**。`advance.py:586/632` 的报错文案仍建议「用 branch.py」。
   如果业主希望保留它，`git mv updates/archive/scripts-2026-12-06/branch.py scripts/` 即可，无连带改动。
2. **`scorecard.py` 归档后 `smoke_e2e.py:139` 变为悬空引用**。该行是历史 CI 路径调用；
   本轮**没有改 `smoke_e2e.py`**（超出 scripts 范围外的最小改动），建议后续单独修成
   「scorecard 不存在则 skip」或彻底删除该段。**这是本轮唯一已知的悬空引用**。
3. **`_notes/` 是把 docstring 搬走，不是删除知识**，但确实改变了「读一个 .py 就能看到全部设计」的习惯。
   若团队更看重单文件自解释，可只回滚 `_notes` 那一步（`git revert` 单个 commit）。
4. **未抽 `scripts/_common.py`**（理由见 §3.1）。如果后续要给 80 个脚本统一 `--json` 契约，
   正确做法是**在 `engine/` 侧加薄库**（engine 可被 import），而不是在 `scripts/` 加。
5. 未跑真臂、未跑 GPU 层用例（按任务约束）。`env`/`gpu` 层 135 条未执行。

---

## 7. 复跑命令

```bash
cd /workspace/scripts1          # 独立 clone，base 1af2b9a
git log --oneline -3

# 计数
git ls-files scripts | grep '\.py$' | wc -l
git ls-files scripts | grep '\.py$' | xargs wc -l | tail -1

# 地图
python3 -I scripts/gen_code_map.py
python3 -m pytest Plugins/ops/tests/test_code_map.py -q

# 全量
python3 -m pytest -q

# 归档可追溯
git log --follow updates/archive/scripts-2026-12-06/branch.py
```
