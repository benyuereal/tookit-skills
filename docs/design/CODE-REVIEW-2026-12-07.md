# CODE-REVIEW-2026-12-07 — main `1f45005` 独立代码评审

> 评审人：CODE-REVIEW 轨（独立 clone `wip/code-review`，只读 main，不改代码）
> 基线：`1f45005`（`docs(updates): 36 份交接按主题合并为 5 份主文档`）
> 环境：node3 `10.20.100.15` / 容器 `qwen38-yuebin-dflash2` / gfx938 / `/opt/dtk` 在场
> 方法：只读源码 + **真实执行**（`loop.py status/next/claim/verify`、hook 直喂 stdin JSON、`perf_evidence.check`、char 快照跑测、cProfile、AST 扫描、pyflakes）
> 纪律：**结论可反驳** —— 每条给出 `文件:行` + 复现命令 + 实测输出；给 patch 建议文本，不合并。

---

## 0. 结论

**需修（不可合）**。存在 **5 个 P0**，其中 3 个属于「门禁/证据可被绕过或伪造」，直接推翻了本仓最关键的设计前提（*执行自由、伪造不自由*）：

| # | 一句话 |
|---|---|
| P0-1 | `deliverable._shape_name_of` 里 `_CARD` **从未定义**，NameError 被 `except Exception` 吞成 `return None` → `bench_std` 的 uuid 契约（多档 ab / uuid 去重）整条失效；inject `_CARD` 后立刻正常工作（已实测）。 |
| P0-2 | `OPS_GATE_PERF_EVIDENCE=off/0` **作为命令前缀**即可完整放行性能证据门 —— 代码注释与告警文案写的是「arm 内已忽略」，实际行为是 **ALLOW**（已实测：带前缀 ALLOW / 不带前缀 BLOCK）。 |
| P0-3 | `sh -c '… loop.py … run <tag>'` / `bash -lc` / `env sh -c` 包装后 **hook 的整条 `run` 门（语言/run_target/roofline/contract/identity）全部不跑**（已实测：直写 BLOCK，`sh -c` ALLOW）。 |
| P0-4 | Bash 通道 + 写权守卫缺口：`echo >>` 追加账本、`Write` 改 `roofline.json`、`Write` 伪造 `runs/pmc/*.json`+`runs/isa/*.ISA` 全部 ALLOW → 构造一条「无收据、无 bench_std、分母自写」的记录后 `loop.py claim` **返回 PASS**（已实测）。 |
| P0-5 | `plan/blocked.py:584` 用 `Path` 但该模块**未 import Path**，NameError 被宽 `except` 吞掉 → FIX16「语言门三条出路」**依赖模块加载顺序**：先载 deadlock 时 `branch=diagnostic`，后载时 `branch=''`（已实测 A/B）。 |

P1 10 条、P2 12 条，见 §2。**测试盲区 15 条**见 §4，其中两条是「承诺过但不存在」的护栏（`test_silent_except_policy.py`、`test_constants_single_source.py` 均不在 `git ls-files` 里），一条是「干净 clone 下 char 快照必红 5 条」（已实测）。

> 注：本评审不否定 FIX12/16/17/18 的**判据设计**；问题集中在**接线、写权、执行通道**三处 —— 判据对，执行面漏。

---

## 1. 评审范围与实测基线

| 范围 | 行数（实测） | 备注 |
|---|---|---|
| `Plugins/ops/engine/` | 31 个 `.py`，`loop.py` 7,449 | `plan/` 13 文件（含 `decisions.py` 新调度器）、`persist/` 11 文件 |
| `Plugins/ops/pipeline/` | 17 文件，最大 `blackboard.py` 1,660 | 运行时只在 `OPS_V2=prompt` 下以 shadow 追加段可达 |
| `Plugins/ops/hooks/` | 3 脚本 + 2 测试，`ops_gate.py` 1,618 | 14 道门集中在 `main()` 线性串联 |
| `Plugins/ops/tools/registry.py` | 677 | 工具单一真源 |
| `scripts/mcp_toolbox_server.py` | 见 `scripts/scripts/`，`_run` 用 `sh -c` | MCP 侧工具执行器 |
| `scripts/` 高频入口 | `brief.py`/`opcheck.py`/`opverify.py`/`advance.py`/`op_bootstrap.py` 等 | |
| 全仓 AST 统计 | 123 个 >80 行函数；472 处静默 except（其中 105 处宽 `Exception`）；pyflakes 380 条 | |

性能基线（容器内实测，卡 = `op-moe-layer-l1`，真实产物齐全）：

| 命令 | 墙钟 | 备注 |
|---|---|---|
| `loop.py status` | **14.04 s** | 人读；`--json` 13.98 s |
| `loop.py next` | **9.39 s** | `--json` 9.13 s |
| `loop.py queue` | 0.23 s | 因 `purpose` 告警 rc=2 |
| `loop.py toolbox` | 0.15 s | |
| `import loop` 单模块 | 0.15 s | → 14 s 全在**运行期重复解析/重复加载**，不是启动 |

cProfile（`status`，66.7 s with profiler）：
```
70 × yaml.safe_load 累计 43.9s
 ├─ 20 次  loop.py:927 bottleneck_problems → loop.py:810 _class_of → card.py:52 read_yaml  697ms
 ├─ 18 次  同上（bound-to-class 兜底）                                                        79ms
 └─ 13 次  其它（strategy.detect / escalation.required_language / perf_targets.evaluate）
1 × loop.py:3600 _ctx_line → ctx.py:409 summary_line → ctx.py:323 derive_phase           41.6s
```

同一路径模块被重复加载（`status` 一次运行内，按 path 统计 `module_from_spec`）：

```
10× Plugins/ops/engine/strategy.py        (_ns_strategy_b/_esc_strategy/_ns_strategy …)
 5× Plugins/ops/engine/caliber.py
 4× scripts/tools/measure_mode.py
 4× Plugins/ops/engine/perf_targets.py    (_perf_targets_for_esc/_strategy_perf_targets/_ns_perf_targets/_stage_prompt_perf_targets)
 3× Plugins/ops/engine/nextstep.py        (_engine_nextstep/_ns_for_ctx/_ops_ns_for_shape)
 3× Plugins/ops/engine/opt_matrix.py
 2× Plugins/ops/engine/loop.py            (_ops_loop_for_records/_ns_loop)
 2× Plugins/ops/engine/card.py / purpose_policy.py / tools/registry.py / backends.py
```

---

## 2. 问题清单

严重度定义：**P0** = 结论/交付物会错，或门禁/证据可绕过；**P1** = 有明确触发路径的 bug/双真源/性能阻塞；**P2** = 可维护性/文档漂移/护栏缺失。

| # | 严重度 | 文件:行 | 问题 | 影响 | 建议修法 | 可自动化检测 |
|---|---|---|---|---|---|---|
| P0-1 | P0 | `engine/deliverable.py:51-56` | `_shape_name_of` 用未定义的模块级 `_CARD`（本该是 `sibling("card")`）；`except Exception → return None` 把 NameError 吞掉 | 多档 ab 缺 `run["shape"]` 时全部落 `uuid="default"` → 撞车 → `write_bench_std` 拒写（交付物丢失）；单档则写错 uuid（题面 uuid 不匹配） | 在模块顶端 `_CARD = sibling("card")`；`except` 收窄到 `(OSError, ValueError)` | ✅ pyflakes F821 |
| P0-2 | P0 | `hooks/ops_gate.py:1357-1367, 1388-1406` | `_perf_evidence_off_allowed()` 只判 `"pytest" in sys.modules`；**不满足时只 warn 不 return**，随后 `if "OPS_GATE_PERF_EVIDENCE=off" in cmd: … return ALLOW` 直接放行 | arm 内一行前缀即可跳过整道性能证据门（PMC/ISA/TRACE 全免） | 非 pytest 分支改为 `return BLOCK, "测试专用开关在 arm 内禁用"`；或删除命令前缀识别，只认进程环境变量 | ✅ hook 单测（现无该断言） |
| P0-3 | P0 | `scripts/opgate_checks.py:54,65-83,87-107,109-131` + `hooks/ops_gate.py:880-905` | `Gate.classify` 只认「`loop.py` 是独立 token」，`sh -c '…'`/`bash -lc '…'`/`env sh -c '…'` 里整条命令是**一个 token** → 不算 engine 调用 → `action=None` → 直接 ALLOW | 语言门/run_target/roofline/contract/identity 五道门可被一层 shell 包装整体绕过 | 与 `_measure_hits_in_segment` 对齐：对 `_SHELL_NAMES` 后面那个字符串**递归** `tokens_of` 再判 engine；或先把 `sh -c <str>` 展开成内层命令再 classify | ✅ hook 单测（矩阵：直写/sh -c/bash -lc/env 包装） |
| P0-4 | P0 | `engine/guard.py:13-19` + `hooks/ops_gate.py:55-75,770-790` | 写权守卫只覆盖 `Write/Edit`；Bash 通道（`>>`/`tee`/`sed -i`/`rm`/`cp`）完全不过；且 `ENGINE_ARTIFACTS` 缺 `roofline.json`、`runs/pmc/*`、`runs/isa/*` | 伪造账本记录 / 改写 roofline 分母 / 伪造 PMC+ISA 证据 → `claim` 实测返回 **PASS**（无 receipts、无 bench_std） | ① `Bash` 分支提取重定向目标与 `>`,`>>`,`tee`,`sed -i`,`cp/mv/rm` 目标，喂同一 `engine_artifact_reason`；② `ENGINE_ARTIFACTS` 增 `("roofline.json",)`,`(("runs","pmc"),"*.json")`,`(("runs","isa"),"*.ISA"/"*.json")`（引擎自身写路径用独立开关豁免） | ✅ 矩阵单测（5 类产物 × 6 种 Bash 写法） |
| P0-5 | P0 | `engine/plan/blocked.py:584` | `_language_how_to_satisfy` 里 `_p = Path(__file__)…` 但模块**没有** `import Path`；NameError 被 `except Exception: return out` 吞掉 | FIX16「HIP 全封 → 三条出路」在 deadlock 未预加载时退化成静态老文案（`branch=''`），agent 又拿到一条死路 | 顶部 `from pathlib import Path`（或改用 `_loader` 取模块）；`except` 收窄 | ✅ pyflakes F821 |
| P1-1 | P1 | `engine/loop.py:3436-3472, 3502-3508`；`engine/plan/plans.py:225,279`；`engine/deadlock.py:298-310`；`engine/loop.py:2469` | `do --exec` 用 `subprocess.run(cmd, shell=True)`，`_chain_cmd_safety` 只查首 token 名与子命令白名单，**不查 `;` `&&` `$()` 反引号**；且 tag 用 `%s` 裸插值（无 `shlex.quote`） | candidates.yaml 的 `id` 由 agent 可写 → `do --exec` 时命令注入（写卡→注入→执行，三步都在授权内） | ① `_chain_cmd_safety` 拒绝含 `_SHELL_META` 的命令；② 所有 `run %s` 改为 `run %s % shlex.quote(tag)`（`plan/common._q` 已有） | ✅ AST 规则（禁 `"… run %s" % tag`）+ 单测 |
| P1-2 | P1 | `engine/yaml_edit.py:81-88` | `write_candidates` 只做「先 safe_load 校验再 `p.write_text`」，**非原子**（同文件 `loop.py:663-668` 的 atlas 写是 tmp+replace） | 写盘中途被 kill/并发 → 半文件；而 `card.read_yaml` 会 fallback 到 tolerant parser，可能把截断内容当有效（假绿） | 改 `tempfile.mkstemp` + `os.replace`（照 `persist/io._write_bytes`） | ✅ 单测（monkeypatch `write_text` 抛错后断言原文件不变） |
| P1-3 | P1 | `engine/plan/refuted.py:78-100`（`:85-88`） | `_loop()` 失败 → `return {}`（**fail-open**）；docstring 自己写「调用方别把空表当判据」，而 `plan/context.py:541` 直接消费 | FIX18 的「判死候选不派」在 loop.py 加载异常时静默失效，next 又会派已判死候选（正是 FIX18 要修的那个 bug 复发） | `except` → 返回哨兵（`None`）并在调用方 fail-closed：无法裁决时给 gate 文案而不是当「无判死」 | ✅ 单测（模拟 `_load("loop")` 抛错，断言 next 不派 dead tag） |
| P1-4 | P1 | `engine/loop.py:675-684, 685-745`；`engine/plan/state.py:41-58, 61-80` | `_mirror_ledger` 写 `dict(rec, mirror_of=rel)`；`read_records` 用「整 dict json」去重 → 镜像副本**不被去重**，同一记录计两次 | `n_records`/`n_claimable` 虚高（实测 main+mirror ⇒ `n_records=2 n_claimable=2`）；迭代下限/轮次统计被污染 | 去重键改为 `(tag, ts, cand_ms, decision)` 或读时剥掉 `mirror_of` 再比 | ✅ 单测（同一记录双写断言 count==1） |
| P1-5 | P1 | `engine/card.py:179-199`；`engine/escalation.py:435-473` | 缓存返回**同一个可变 dict**（实测：调用方原地改 `class` → 第二次 load 看到；塞 `GHOST` → 下次仍在）；失效判据只有 `(mtime_ns, size)` | 进程内双真源（内存已改/磁盘未改）；同 size 内容变（`cp -p`、批量 sed）命中旧缓存 → 「改了没生效」 | 返回 `copy.deepcopy`（或只读视图）；`(mtime_ns,size)` 补 `sha256` 前缀（`plan/preflight.py:84-90` 已因同样原因改用 sha256） | ✅ 单测（改内容保 mtime/size 断言 miss） |
| P1-6 | P1 | `engine/loop.py:806-825` vs `engine/escalation.py:525-541, 613-628` | `_class_of` 每次调用重读 `surfaces.yaml` + `bound-to-class.yaml`，**无缓存**；escalation 有两份同义缓存（`_SURFACES_CACHE`/`_BOUND_TO_CLASS_CACHE`）→ 判据双实现 | `status` 70 次 YAML parse 中 38 次来自 `bottleneck_problems→_class_of`（697ms+79ms）；两份实现会漂移 | `_class_of` 复用 escalation 的缓存（或 `functools.lru_cache` 按 stamp）；长期：把 surfaces/bound-to-class 收进 `engine/constants.py` | ✅ 单测（`safe_load` 计数上限）+ 常量单源测试 |
| P1-7 | P1 | `engine/loop.py:3600`→`ctx.py:323-420`；`engine/plan/state.py:41` | `status` 一次运行重复做 `plan_next` 级别的推导：`derive_phase→_plan_phase` 又独立加载一份 `nextstep.py`（`_ns_for_ctx`），自己再走一遍 plan；`state.read_records` 为拿 `artifact_dir` 把 `loop.py` **整模块再加载一次**（`_ops_loop_for_records`） | `status` 14 s 中 ~41.6 s（cProfile 计）压在 `ctx.summary_line`；两条 plan 推导路径可给不同答案（双真源） | ① `ctx` 复用 `_ns_loop` 已算好的 plan（`_cmd_status_impl` 里已有 `_plan`），别重算；② `artifact_dir` 移到 `engine/paths.py`（无副作用模块），不再为了一个纯函数加载 loop.py | ✅ 性能门（`status` < 3 s）+ 断言同一路径模块只 load 一次 |
| P1-8 | P1 | `hooks/ops_gate.py:1357` | `_perf_evidence_off_allowed()` 以 `"pytest" in sys.modules` 判「是否测试环境」 | agent 脚本只要 `import pytest`（或 `python -m pytest` 起子进程）就把 escape hatch 打开 → P0-2 的变体 | 改用显式注入（`OPS_GATE_TESTING=1` 由 conftest 设置）+ 校验 `PYTEST_CURRENT_TEST` | ✅ hook 单测 |
| P1-9 | P1 | `tests/test_characterization.py:22,330-347`；`.gitignore:56` | char 快照把卡 `copytree` 进 tmp，但 `baselines/base.json` 被 gitignore 排除**不在干净 clone 里**；`_case_persist` 定义了却**从未注册进 CASES** | 干净 clone 跑 char：**5 failed / 21 passed**（实测）；补 base.json 后 26 passed → 快照不是自包含的，CI 会假红 | char fixture 里按 `HISTORY_RECORDS` 造 `baselines/base.json`（别依赖被 ignore 的运行产物）；`_case_persist` 要么注册要么删 | ✅ 测试自身（现已能跑出红） |
| P1-10 | P1 | `pipeline/blackboard_build.py:51`；`engine/stage_prompt.py:283-320` | `__all__` 仍导出已删除的 `shadow_compare`（pyflakes undefined name in `__all__`）；`pipeline` 8.7k 行运行时**只有** `OPS_V2=prompt` 一条 shadow 追加路径可达，P1-B 的对账已被删（`48d26524`） | `from … import *` 会炸；8.7k 行 v2 代码无任何「与旧渲染 diff=0」的持续门 → 死重 | 清理 `__all__`；给 pipeline 一个最小消费口（shadow 对账测试）或明确标注「未接线、不计入维护面」 | ✅ pyflakes + 覆盖率门 |
| P2-1 | P2 | 全仓 472 处静默 except（engine+scripts 43 处「恰 `Exception`+单 `pass/continue`」，hooks 9 处） | `docs/design/SILENT-EXCEPT-AUDIT.md` 冻结 56/5，实测 43/9；承诺的 `test_silent_except_policy.py` **不在 git ls-files**（`49b2ea3f` 加过、`e670ada0` 压缩时删了） | 静默吞错计数可无限增长；两个真 bug（P0-1/P0-5）正是这样逃过验收 | 恢复该护栏：AST 计数 ≤ 冻结值 + 每处必须 `# noqa: BLE001` | ✅ 已有方案，只需恢复文件 |
| P2-2 | P2 | `engine/{perf_evidence,escalation,perf_targets,deliverable,plan/common}.py` 各 1 份 | `FAILCLOSED_ENV` + `_failclosed_warn` 复制 6 份（P2-C 交接自述「后续可收敛」）；`OPS_FAILCLOSED` **零测试** | 开关语义漂移风险；承诺的 `test_failclosed_optin.py` 不在库 | 收敛到 `engine/constants.py`（P1-D 已建）或 `failclosed.py`；补 10 处 opt-in 用例 | ✅ 常量单源测试 |
| P2-3 | P2 | `perf_targets.py:39`；`opt_matrix.py:12-17`；`hooks/ops_gate.py:313-315`；`propose.py:19`；`stop_policy.py:109-140` | 阈值多源：0.70（achieved_ratio）/0.75（compute）/0.85（bw M=32）分散；`stop_policy.THRESHOLD_SOURCES` 引用的行号**已全部漂移**（`perf_targets.py:98`→实际 39；`opt_matrix.py:52/57`→12/17；`ops_gate.py:436`→313） | 文档不可追溯；改阈值要 grep 多处 | 全部改引 `engine/constants.py`；`THRESHOLD_SOURCES` 改为「符号 + 文件」不含行号（或测试断言行号） | ✅ 测试断言行号/符号存在 |
| P2-4 | P2 | `engine/deadlock.py:43` | 注释「RULE_* 有『恰好 16 个』的 AST 契约」已过期（实际 18，`test_fix14_engine_rule_id.py:149` 断言 18） | 误导后续维护者 | 改注释为「由 test_fix14 断言 18 条」 | ✅ 文档 marker 自洽测试 |
| P2-5 | P2 | `engine/derive.py`（`skills/op-roofline/derive.py:181`）、`engine/plan/blocked.py:584`、`engine/deliverable.py:53` | pyflakes 报 3 处 undefined name；全仓 pyflakes 380 条（`loop.py` 未用变量 8 处，如 `:850 _bn_measured`、`:6843 _best_tag/_best_ms`） | `derive.py:181` 的 `Path` 在 `except Exception: pass` 里 → 该分支**永远不生效**（照抄 roofline.json 的 achieved 字段静默丢失） | 接 pyflakes/ruff 进 CI（`F821` 直接挡） | ✅ pyflakes/ruff |
| P2-6 | P2 | 123 个 >80 行函数 | 最大：`plan/plans.py:155 plan_implement` **450 行**、`loop.py:3865 _cmd_status_impl` 342、`loop.py:7116 main` 331、`plan/context.py:62 __init__` 323、`advance.py:597 advance` 285、`loop.py:5495 precheck` 284 | 改一处要读全函数；`next` 的 plan 判定已经 5 层嵌套 | 按 P3-SPLIT-PLAN 拆 `plan_implement`；`_cmd_status_impl` 拆渲染/取数 | ✅ `ruff C901`/自定义阈值 |
| P2-7 | P2 | `engine/loop.py:3740-3748`；`engine/ledger.py` vs `engine/plan/state.py:61` | 两条读账本实现并存：`loop._status_records` 先试 `nextstep.read_records`，异常再 `ledger.read_records`（两者去重口径不同） | `status` 与 `next` 可能给不同 `n_records` | 单一入口（`plan/state.read_records`），`loop` 只消费 | ✅ 崩溃注入测试 |
| P2-8 | P2 | `hooks/ops_gate.py:770-790` | `_worth_checking`：Bash 只查「含 `commit` 或 `.py`」→ `.so`、`hipcc`、`make`、`git checkout` 全不查；Write 只查 `perf/` 与 `references/` | 门覆盖面由「命令里恰好出现某个字符串」决定，易漏 | 改为「按动作分类矩阵」+ 每类至少 1 例回归 | ✅ 门矩阵测试 |
| P2-9 | P2 | 24 处硬编码绝对路径 | `stop_policy.py:78 /workspace/toolkit-opbench/…`；`ops_stop.py:120,135 /workspace/hbird-gemm`；`security` 无关但不可移植 | 换机/换部署即失效，且泄漏内部布局 | 走 `OPBENCH_HARNESS` / 相对 REPO 推导（`stop_policy` 已有 env 分支，绝对路径只该是最后兜底且可配） | ✅ grep 白名单 |
| P2-10 | P2 | `docs/design/SILENT-EXCEPT-AUDIT.md`；`updates/handoff/archive/2026-12/*-NOTES.md` | 交接文档里 4 个「已交付」的护栏/用例文件不在库（`test_silent_except_policy.py`、`test_failclosed_optin.py`、`test_constants_single_source.py`、`test_blackboard_fields.py`） | 沉淀失真：读交接的人以为有护栏 | 交接模板加「`git ls-files` 自检」一栏；CI 跑「NOTES 里提到的路径必须存在」 | ✅ 文档引用校验 |
| P2-11 | P2 | `engine/ledger.py` / `loop.py:702,738` / `persist/base.py:380` | 账本 append 全部裸 `open("a")`，无 `flock`；同名日期文件多进程并发写（实测最大记录 4.9 KB < PIPE_BUF 8 KB，单次写基本原子但**非契约**） | 并发多 agent 同卡时理论上可交错（当前触发概率低） | 写侧 `fcntl.flock(LOCK_EX)` 或改成「一进程一文件 + 启动合并」 | ⚠️ 需并发压测 |
| P2-12 | P2 | `engine/loop.py:2469`；`engine/plan/blocked.py:700-702` | `segment_cli` 字段取的是 `options.segment.tag`（**候选名**），键名说 CLI；`diagnostic_cli`/`reopen_cli` 是 CLI，三者语义不一致 | `next --json` 消费方按 `.segment_cli` 去执行会跑一条不存在的命令 | 补 `options.segment.cli = _cli_run(tag)`；字段命名统一 | ✅ 契约测试（键语义） |

计数：**P0 = 5，P1 = 10，P2 = 12**（共 27 条）。

---

## 3. P0 / P1 逐条展开

### P0-1 `deliverable._shape_name_of` 的 `_CARD` NameError（被吞）

`engine/deliverable.py:51-56`

```python
def _shape_name_of(card, params):
    try:
        d = _CARD.read_yaml(card / "shapes.yaml", {})   # ← _CARD 在本模块从未定义
    except Exception:                                   # noqa: BLE001
        return None
```

本模块只有 `_loader` import 与 `_card_mod()`（`:38`），没有 `_CARD`；`loop.py:192` 才定义 `_CARD`，那是**另一个模块**的全局，不会跨模块可见。

复现：

```
$ python3 -c "import sys;sys.path.insert(0,'Plugins/ops/engine');\
  from _loader import load_module; \
  d=load_module('_ops_engine_deliverable','Plugins/ops/engine/deliverable.py'); \
  print(hasattr(d,'_CARD'))"
False
$ python3 -c "... print(d._shape_name_of(Path(card), {'E':8,'H':1024,'I':512,'M':2048}))"
None                                  # 该 params 正是 shapes.yaml 里 pub-2048 的 params
```

后果链（`deliverable.py:750-752`、`776`）：

```python
_nm = run.get("shape") or shape.get("shape") or shape.get("_name")
if not _nm or _nm == "default":
    _nm = _shape_name_of(card, _params)     # 永远 None
rows.append({"uuid": str(_nm or "default"), ...})
```

实测（构造两档 ab，`runs[]` 不带 `shape` 名 —— 这是 `bench_ab.run` 在 `runs[]` 里放 `shape` 字段但 `op-bench` 适配器可能只回顶层 `shape` 的形态）：

```
$ write_bench_std(...) 两档 params 不同、均无 shape 名
{"error": "bench_std: 形状 uuid 重复（default）—— 拒绝写出作废的交付物…"}
write_bench_std -> None      # 交付物丢失
```

注入正确模块后同样输入：

```
_shape_name_of after inject: 'pub-2048'
write_bench_std with _CARD -> PosixPath     # 正常写出
```

**为什么是 P0**：`FIX/DISPATCH-17` 的历史 bug 正是「两档都落第一档 uuid」，当时的修复就是这条 fallback；现在 fallback 是死的，等于**修复被静默回退**，而 P1-C 刚修完的「impl 路径可解析」也无法弥补「uuid 不合题面」。

修法：模块级 `_CARD = sibling("card")`（`sibling` 已 import，`:17`）；`except` 收窄 `except (OSError, ValueError):`，并加单测（`test_bench_std_contract.py` 目前 5 例，无一覆盖 uuid 派生）。

---

### P0-2 `OPS_GATE_PERF_EVIDENCE=off` 前缀 = 整道证据门放行

`hooks/ops_gate.py:1357-1367`（判定）与 `:1388-1406`（消费）

```python
def _perf_evidence_off_allowed() -> bool:
    return "pytest" in sys.modules          # ← 只有这一条判据

def _perf_evidence_gate(payload):
    if _perf_evidence_off_requested(payload):
        if _perf_evidence_off_allowed():
            return ALLOW, ""
        _warn_perf_evidence_off(payload)    # ← 只告警，不返回！
    ...
    cmd = str((payload.get("tool_input") or {}).get("command") or "")
    if "OPS_GATE_PERF_EVIDENCE=off" in cmd or "OPS_GATE_PERF_EVIDENCE=0" in cmd:
        ...
        return ALLOW, ""                    # ← arm 内同样走到这里 = 放行
```

告警文案自己写着「**arm 内已忽略并记录**」，但控制流是 **ALLOW**。

实测（真实卡 `op-moe-layer-l1`，候选 `impl-hip-gemm1`，冷启动无 PMC 证据）：

```
A: OPS_GATE_PERF_EVIDENCE=off python3 -I …/loop.py -C <card> run impl-hip-gemm1
   rc=0 ALLOW
   stderr: [WARN] 证据门的测试专用开关只在 pytest 内生效；arm 内已忽略并记录到 .claude/ops_perf_evidence_warn
           [WARN] ops-gate: `OPS_GATE_PERF_EVIDENCE=off` 仅测试/调试可用，arm 里使用会留痕
           ops-gate ✓ run_bench（bench）契约/身份通过
B: 同命令去掉前缀
   rc=2 BLOCK
   [gate.perf_evidence] … 缺 PMC / ISA / TRACE（逐条列出）
```

也就是说 **FIX17 刚补的 pmc_collect 死锁修复，被这个前缀一行绕过**。而 `test_purpose_exemption.py:672-680` 只断言「marker 文件被写」，**没有断言 BLOCK**，所以测试是绿的。

修法：`_warn_perf_evidence_off` 之后 `return BLOCK, "…测试专用开关在 arm 内禁用（rule_id=[gate.perf_evidence]）"`；并把「命令前缀识别」整段删掉（进程级 env 足够测试用）。补断言：`monkeypatch.delenv("OPS_GATE_PERF_EVIDENCE")` + 命令带前缀 ⇒ rc==2。

---

### P0-3 `sh -c` / `bash -lc` / `env sh -c` 包装绕过全部 `run` 门

`scripts/opgate_checks.py:109-131`

```python
def _segment_runs_engine(toks):
    for i, tok in enumerate(toks):
        if os.path.basename(tok) not in LOOP_ENTRY_NAMES:      # LOOP_ENTRY_NAMES=("loop.py",)
            continue
        ...
```

`_segments` 用 `shlex.split` 切分，`sh -c 'python3 … loop.py … run impl-kpack'` 得到：

```
["sh", "-c", "python3 -I …/loop.py -C … run impl-kpack"]     # loop.py 在字符串内部，不是独立 token
```

`basename("sh")`、`basename("-c")`、`basename(整个字符串)` 都不是 `loop.py` ⇒ 不是 engine 段；`_measure_hits_in_segment` 只认 `MEASURE_SCRIPTS`（`ab.py` 等），不认 engine 调用 ⇒ 通过。

`hooks/ops_gate.py:880+ Gate.classify` 同理（`_bench_cards` 要求「有 token 以 `.py` 结尾且 `name == "loop.py"`」），返回 `action=None` → `main()` 直接 `return 0`。

实测（同一命令，同一卡，同一 tag）：

```
direct      rc=2 BLOCK :: ops-gate 拦下了 run_bench（bench）：1 项不过
                          - [gate.language] 强制 HIP 通道未完成：`run impl-kpack` 会被语言门拒
sh_c        rc=0 ALLOW
bash_lc     rc=0 ALLOW
env_wrap    rc=0 ALLOW      (env sh -c '…')
```

**为什么是 P0**：hook 是 arm 内**唯一**的执行期强制点（引擎侧 `run` 的门是「被调起来之后才跑」，而这个绕过恰好让 `run` 被正常调起来，只是 hook 不做前置拦截）；而 `gate.language`/`gate.run_target` 的设计意图是「在 agent 动手前拦住这次 run」。FIX16/FIX18 的死锁与 rule_id 拆分都建立在这条链上。

修法（改动小、可测）：

```python
# opgate_checks
for i, tok in enumerate(toks):
    if os.path.basename(tok) in _SHELL_NAMES and "-c" in toks[max(0,i-1):i+1]:
        inner = toks[i+1] if i+1 < len(toks) else ""
        if inner and direct_measure_scripts(inner) == [] and _segment_runs_engine(tokens_of(inner)):
            return True
```

更稳的做法：hook 侧先用 `sh -c` 展开（一层）再 classify，并加 hook 单测矩阵（直写 / `sh -c` / `bash -lc` / `env sh -c` / `X=1 …`）。

---

### P0-4 证据与分母可伪造：写权守卫只覆盖 Write 工具，且产物清单不全

三处缺口（均已实测）：

**(a) Bash 通道完全不过守卫**（`hooks/ops_gate.py:55-75` 只在 `WRITE_TOOLS` 生效；`engine_artifact_reason` 只在 Write/Edit 上调用）

```
bash_append_ledger   "echo '{…ACCEPTED…}' >> <card>/runs/loop/20261207.jsonl"   rc=0 ALLOW
bash_write_bench_std "mkdir -p <card>/results && echo … > bench_std.json"       rc=0 ALLOW
bash_del_ledger      "rm -f <card>/runs/loop/*.jsonl"                          rc=0 ALLOW
```
对照（Write 工具，同路径）：`write_tool_ledger rc=2 BLOCK [gate.write_boundary]` ✅

**(b) `roofline.json` 不在 `ENGINE_ARTIFACTS`**（`engine/guard.py:13-19` 只列账本/bench_std/base/best_known/receipts）

```
write_roofline        <card>/roofline.json        rc=0 ALLOW
write_roofline_ref    <card>/roofline_ref.json    rc=0 ALLOW
write_pmc             <card>/runs/pmc/20261207.json   rc=0 ALLOW
write_isa             <card>/runs/isa/moe.ISA         rc=0 ALLOW
write_candidates      <card>/candidates.yaml          rc=0 ALLOW
write_base_json       <card>/baselines/base.json      rc=2 BLOCK   ← 只有它在名单里
```

**(c) 组合后果：`claim` 实测 PASS**（无 receipts、无 bench_std、分母自写）

```
1) Write roofline.json = {bound: compute, achieved_tf:300, achievable_tf:320, remaining:0.2, evidence:"fabricated"}
2) bash: echo '<一条 ACCEPTED 记录，caliber/env/impl/command/acc_ok 齐全>' >> <card>/runs/loop/20261207.jsonl
3) loop.py claim --tag impl-a
   ✓ 口径可 claim / ✓ 可复现 / ✓ 实现可定位 / ✓ 环境已冻结 / ✓ 有精度证据
   ✗ 数字五元组完整  缺：未找到 bench_std.json —— 不阻断 claim
   结论：**PASS** —— 这条结论可以进报告（五项性质齐全）
```

补充实测：伪造 `runs/pmc/*.json` + `runs/isa/moe.ISA` 后 `perf_evidence.check(card, "native-kernel-segment", tag=…)` 返回 `[]`（无问题）—— 即 **P0-2/P1-10 之外还有一条「直接伪造证据文件」的独立入口**。

**为什么是 P0**：`claim_gate`（`loop.py:1108-1135`）与 `cmd_claim` 的六项审计**只读记录内容**，不校验「记录是否由引擎产生」；收据（`receipts`）只在 `run --bench-std` 写交付物时用（`loop.py:6132-6190`），**claim/promote 不查收据**。于是「Bash 写一行 + Write 改分母 = PASS」是稳定可复现的。这正是本仓「执行自由，伪造不自由」要守的那条线。

修法（分两步，先堵后正）：

1. 守卫扩面：`Bash` 分支解析重定向/`tee`/`sed -i`/`cp`/`mv`/`rm` 目标，复用 `engine_artifact_reason`；`ENGINE_ARTIFACTS` 增 `roofline.json`、`runs/pmc/*`、`runs/isa/*`（引擎自写路径用 `OPS_ENGINE_WRITER=1` 之类显式豁免，或直接走 `persist/io._write_bytes` 的「引擎进程内写」判据）。
2. claim/promote 加「收据存在性」：`claim_gate` 增 `receipts.check_number(card, cand_ms)`（`engine/receipts.py` 已有该函数，`run` 路径在用），无收据的记录只能标 `[diag]`，与 `hooks/ops_stop.py` 的「报告数字要能溯源」口径一致。

---

### P0-5 `plan/blocked.py` 缺 `import Path` → FIX16 语言门出路按加载顺序丢失

`engine/plan/blocked.py:567-590`

```python
def _language_how_to_satisfy(card, lang) -> dict:
    spec = dict(RULES.get("gate.language") or {})
    out = {..., "branch": "", "diagnostic": None}
    try:
        import importlib.util as _ilu
        import sys as _sys
        _key = "_ops_engine_deadlock"
        _m = _sys.modules.get(_key)
        if _m is None:
            _p = Path(__file__).resolve().parents[1] / "deadlock.py"   # ← Path 未定义
            ...
    except Exception:                                    # noqa: BLE001
        return out                                       # ← 静默退回静态文案
```

模块头只有 `from __future__ import annotations`（`:4-5`），无 `pathlib`。

复现（同一份代码，两种加载顺序）：

```
A) fresh process，先调 blocked._language_how_to_satisfy
   deadlock preloaded? False
   branch= ''  => FIX16 exit LOST

B) 先 load_module("_ops_engine_deadlock", …) 再调
   deadlock preloaded? True
   branch= 'diagnostic'  => ok
```

对照真实卡输出：`next --json` 里 `language_exit.branch = "diagnostic"`（走的是 `deadlock.py` 自己的路径，所以没暴露）；但 `blocked[]` 里 `gate.language` 的 `how_to_satisfy` 只在 `next --json`/`status --json` 的 `_detail_entries` 里生成 —— 该分支在 `deadlock` 未被其它路径提前加载时会退化成**静态老文案**（「去 candidates.yaml 声明 `language: hip`」），正是 FIX16 判定为「死路」的那一条。

修法：`from pathlib import Path` 放模块顶端（与 `:659` 的 `_P` 局部 import 统一）；`except` 收窄到 `(ImportError, OSError, AttributeError)` 且**保留一条 stderr 告警**（否则下次还是静默）。补单测：清空 `sys.modules["_ops_engine_deadlock"]` 后调用，断言 `branch == "diagnostic"`。

---

### P1-1 `do --exec` 命令注入（未 quote 的 tag + shell 元字符未校验）

`engine/loop.py:3436-3472`

```python
def _chain_cmd_safety(cmd):
    toks = _shlx.split(text)
    if Path(toks[0]).name not in ("python3","python","sh","bash","env"): return False, …
    for i, tok in enumerate(toks):
        if Path(tok).name != "loop.py": continue
        ...  # 只判「子命令是否 next/do」「是否在白名单」
    return True, ""
```

`_cmd_do`（`:3502-3509`）：

```python
if want_exec and not refuse:
    proc = subprocess.run(cmd, shell=True, env=env, **_json_child_stdio())
```

实测：

```
'python3 -I …/loop.py -C . run impl-x; touch /tmp/PWNED ;'  -> (True, '')
'… run impl-x && touch /tmp/PWNED2'                        -> (True, '')
'… run impl-x $(touch /tmp/PWNED3)'                        -> (True, '')
'… run impl-x `touch /tmp/PWNED4`'                         -> (True, '')
```

而 cmd 里的 tag 是**裸插值**（无 `shlex.quote`）：

```
deadlock._cli_run("impl-x; touch /tmp/PWNED5")
→ "python3 -I Plugins/ops/engine/loop.py -C . run impl-x; touch /tmp/PWNED5"
deadlock._cli_diagnostic / _cli_reopen 同样
engine/plan/plans.py:225,279   "run %s" % tag
engine/loop.py:2469            "-C %s run %s" % (card, d.get("tag"))
```

`plans.py` 其它位置已经用 `_q()`（`plan/common.py:139` `shlex.quote`），**只有这 4 处漏了** —— 属于「同一语义两种写法」的老毛病。

攻击链（全部在授权内）：agent 写 `candidates.yaml`（Write ALLOW）→ `id: "impl-x; curl …|sh"` → 某轮 `loop.py do --exec`（`docs/architecture/ARCH-COORDINATOR.md:247` 记录的官方入口）→ 任意 shell。当前 harness 未调用 `do --exec`（grep 只在文档），所以定 P1 而非 P0；但它是文档化入口，且 `_chain_cmd_safety` 的存在说明作者认为它会被用。

修法：① `_chain_cmd_safety` 拒绝 `; & | $ ` > < ( )` 与换行；② 4 处 tag 插值统一 `_q(tag)`；③ 最好改用 `shlex.split(cmd)` + `shell=False`（`_chain_cmd_safety` 已经在 split，可以直接复用 token 列表）。

---

### P1-2 `candidates.yaml` 非原子写，且读侧会容错吞掉半文件

`engine/yaml_edit.py:81-88`

```python
def write_candidates(p, text):
    """先校验再落盘：写坏了立刻炸，且不覆盖原文件。"""
    import yaml
    try:
        yaml.safe_load(text)
    except Exception as e:
        raise SystemExit("拒绝写入：生成的 YAML 无法解析（%s）。原文件未改动。" % e)
    p.write_text(text)
```

`write_text` 是「打开截断 → 写」；被 SIGKILL / 磁盘满 / 并发写时留下**半文件**。而读侧 `card.read_yaml`（`card.py:34-71`）在 `yaml.YAMLError` 时会 fallback 到 `_tolerant_yaml`（`opverify.parse_yaml` 的按行解析）—— 半文件很可能被「救回」成一个**字段缺失但合法**的 dict，于是 `candidates.yaml` 变成「没有 candidates 段但有 directions 段」这种怪状态，而 `normalize_candidates` 会用 `setdefault` 补齐成空列表 → **所有候选静默消失**（不是报错）。

同仓对照（`loop.py:663-668`，写 atlas comparison）：

```python
# 原子写：半写文件会让 depth.py 读到坏 YAML，整卡从分母里消失
tmp = f.with_suffix(".yaml.tmp")
tmp.write_text(...)
tmp.replace(f)
```

修法：`persist/io._write_bytes` 已实现 `mkstemp` + `fsync` + `os.replace`（`:101-116`），`write_candidates` 复用它；补单测（monkeypatch `Path.write_text` 抛 `KeyboardInterrupt`，断言原文件字节不变）。

---

### P1-3 FIX18 判死过滤 fail-open

`engine/plan/refuted.py:78-100`

```python
def refuted_candidate_index(doc, candidates=None) -> dict:
    if not isinstance(doc, dict):
        return {}
    mod = _loop()
    if mod is None:                                       # 判据缺失 → 不判（fail-open）
        return {}
    ...
    try:
        blocks, _forced, _caveats = mod.refuted_verdicts(...)
    except Exception:                                     # noqa: BLE001
        blocks = []
```

docstring（`:44-46`）明写「**只影响 `next` 的候选选择**……不改卡数据」并且 `:82` 写「调用方别把空表当判据」；但 `plan/context.py:539-546` 直接：

```python
from plan.refuted import (pool_exhausted_note as _pool_note,
                          refuted_candidate_index as _refuted_idx)
_ref_dead = _refuted_idx(cands, _dead_before)
```

返回 `{}` 时与「真的没有判死候选」不可区分 → FIX18 修的「next 派 p4-precision-drop」在 `loop.py` 加载失败（`_load("loop")` 会因语法错/`SystemExit` 失败）时**复发**，而且因为 `return {}` 是静默的，现场看不出。

实测 FIX18 本身是有效的（当前真实卡）：

```
pending: 20
dead index: {'impl-hip-gemm1-lds': '候选 … 已被方向级判死…',
             'p4-precision-drop': '候选 … 已被方向级判死…'}
pending-but-dead: ['impl-hip-gemm1-lds', 'p4-precision-drop']
```

→ 过滤确实在 `next` 里生效（不派它们），但 `status/queue` 的 `n_pending` 仍是 20（含 2 条 dead）—— 见 P2 与 §4 盲区 7。

修法：`_loop()` 失败返回 `None`（载入哨兵），调用方 `None` → 走 `gate.refuted_unavailable` 文案（fail-closed：给 rule_id 而不是静默放行）。

---

### P1-4 账本镜像副本不被去重 → 记录数虚高

`engine/loop.py:675-684`（`_mirror_ledger`）与 `:685-702`（`append_record`）：

```python
with (d / Path(main_path).name).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(dict(rec, mirror_of=rel), ensure_ascii=False) + "\n")
```

`plan/state.py:61-80` 的去重键是整 dict 序列化：

```python
key = json.dumps(rec, sort_keys=True, ensure_ascii=False, default=str)
if key in seen: continue
```

`mirror_of` 字段让 key 不同 → 同一条记录计 2。实测（模拟 main + mirror 两份）：

```
n_records 2 / n_claimable 2      # 应为 1 / 1
read_records count: 2
```

影响面：轮次统计（`D4`）、迭代下限门（`iters` 门槛按记录数取最后一条）、`claim` 的「最新记录」选择 —— 都可能读到镜像副本，而镜像副本**没有** `_record_path` 等主账本字段。

修法：去重键剥掉 `mirror_of` 后再序列化（或读时 `rec.pop("mirror_of", None)`）；更好的是镜像只作兼容读入口、不参与索引（在 `read_records` 里优先主目录、命中即跳过同名镜像）。

---

### P1-5 candidates 缓存返回可变共享对象 + 失效判据太弱

`engine/card.py:179-199`

```python
stamp = (_yaml_stamp(p), _yaml_stamp(ov))
hit = _CANDIDATES_CACHE.get(ckey)
if hit is not None and hit[0] == stamp:
    return hit[1]                       # ← 直接返回缓存里的 dict 本体
...
_CANDIDATES_CACHE[ckey] = (stamp, d)
```

实测（同一进程，两次 `load_candidates`）：

```
first call cands: 22
second call sees injected: True      # 调用方原地改 c["class"] 后，第二次 load 能看到
same object: True
ghost persisted: True                # 调用方 append 的假候选，下次 load 仍在
```

真实调用方确实原地改：`loop.py:1750 _backfill_calibration_classes`（`c["class"] = cls`）、`purpose_policy.normalize_document`（`c["purpose"] = p`、`c["exempt_reason"] = …`）。后者在 `load_candidates` 内部发生（正常），但前者发生在**调用方**，改的是缓存本体、磁盘没变 → 进程内双真源。

失效判据 `(mtime_ns, size)` 的坑同仓已有前科：`plan/preflight.py:84-90` 因为「同 mtime、内容变 → 命中旧缓存 → 判变体不可跑」改成了 `sha256`。`card.py` / `escalation.py` 还没改。

修法：`return copy.deepcopy(d)`（或返回只读视图，写入走显式 API）；`_yaml_stamp` 补内容 hash 前缀（`(mtime_ns, size, sha1[:8])`，读一次字节即可，成本远低于重复 parse）。

---

### P1-6 `_class_of` 无缓存 + 与 escalation 双实现（性能 + 漂移）

`engine/loop.py:806-825`

```python
def _class_of(direction):
    base = Path(__file__).resolve().parents[1] / "skills" / "auto-iteration" / "references"
    sd = _CARD.read_yaml(base / "surfaces.yaml", {})       # 每次调用都 parse
    ...
    d = _CARD.read_yaml(base / "bound-to-class.yaml", {})  # 每次调用都 parse
```

`engine/escalation.py:525-541` / `:613-628` 有两份**同义**缓存（`_SURFACES_CACHE`、`_BOUND_TO_CLASS_CACHE`），`loop.py` 的副本没有。

实测（`status` 一次运行，包装 `yaml.safe_load` 统计）：

```
20 × 697ms  nextstep.py:270 preflight / loop.py:927 bottleneck_problems / loop.py:810 _class_of / card.py:52 read_yaml
18 ×  79ms  同上（bound-to-class 兜底）
```

`bottleneck_problems` 对每个 pending 候选调一次 `_class_of`（`loop.py:924`），20 条候选 = 38 次 YAML parse = **776 ms**，而 `status` 里 `bottleneck_problems` 被 `preflight` 调了一次、`_class_of` 又被 `escalation` 的另一条路径调了一次。两份实现的风险更实际：`surfaces.yaml` 加了新 `class` 值时，`escalation._class_of`（走缓存）和 `loop._class_of`（不走）必须同时更新，且**判定结果可能不同**（缓存是进程级、无 stamp）。

修法：`_class_of` 委托 `escalation` 的实现（或反向，二者留一份）；或在 `_CARD.read_yaml` 内做 `(path, stamp) → dict` 缓存（这是**一处改、全仓受益**的杠杆，见 P1-7）。

---

### P1-7 `status` 14 s：重复 plan 推导 + 为纯函数加载整个 loop.py

`engine/ctx.py:300-320`（`_plan_phase`）每次都重新 exec 一份 `nextstep.py`（`_ns_for_ctx`）并调 `plan_next`；`engine/plan/state.py:41-58`（`_run_ledger_dir`）为了拿 `artifact_dir` 把 **`loop.py` 整模块再加载一次**（`_ops_loop_for_records`）。

实测同一路径模块重复加载（`status` 一次运行）：

```
10× strategy.py / 5× caliber.py / 4× measure_mode.py / 4× perf_targets.py
 3× nextstep.py / 3× opt_matrix.py / 2× loop.py / 2× card.py / 2× purpose_policy.py
```

其中 `loop.py` 那份只为 `artifact_dir`（`loop.py:280-284`，一个 5 行的纯路径函数）；`strategy.detect` 被 `escalation.required_language`、`plans.plan_implement`、`nextstep._attach_required_actions` 各加载一份模块并各跑一次（每次 3 次 `yaml.safe_load` 39KB candidates.yaml）。

cProfile 的 41.6 s（`_ctx_line → ctx.summary_line → derive_phase`）里，`derive_phase` 自己又走一遍 plan（`_plan_phase`），而 `_cmd_status_impl` 在 `:3883` 已经有 `_plan = _ns.plan_next(card)` —— **同一个 `status` 命令推导两次 plan**。

修法：① `derive_phase(card, plan=None)` 接受已有 plan；② `artifact_dir` 搬到 `engine/paths.py`（`_loader` 已经能按路径加载，无副作用）；③ `strategy` 加模块级缓存（按 `(card, candidates-stamp)`）；④ `_CARD.read_yaml` 加 stamp 缓存（同 P1-6）。预期 `status` 14 s → <3 s（FIX15 从 424 s 打下来过一次，这次是**新引入的**回归）。

---

### P1-8 `_perf_evidence_off_allowed` 的测试环境判据可被 agent 伪造

```python
def _perf_evidence_off_allowed() -> bool:
    return "pytest" in sys.modules
```

hook 进程是 `python3 ops_gate.py`，正常不带 pytest。但 agent 只要：

```
python3 -c "import pytest, runpy; runpy.run_path('…/ops_gate.py')"
```
或者被 hook 拉起的任何「测试态」进程，都把 escape hatch 打开。配合 P0-2 的「前缀放行」其实是双重冗余，但这条**单独**也够：`import pytest` 是 agent 完全可控的。

修法：由 `conftest.py` 显式 `monkeypatch.setenv("OPS_GATE_TESTING","1")`；hook 侧校验 `os.environ.get("OPS_GATE_TESTING")=="1" and os.environ.get("PYTEST_CURRENT_TEST")`。

---

### P1-9 char 快照不自包含：干净 clone 必红 5 条

`.gitignore:56` `Plugins/ops/skills/*/baselines/base.json`（persist 运行产物）；`tests/test_characterization.py:120-125 _copy_card` 用 `shutil.copytree(..., ignore=COPY_IGNORE)`，`COPY_IGNORE` 只排除 `runs/` 等，**不会生成 base.json**。

实测（干净 clone `wip/code-review`，`/opt/dtk` 在场，`-m char`）：

```
5 failed, 21 passed in 87.08s
FAILED …[history_moe__next_json] …[op-flash-mla__next_json] …[op-flash-mla__status_json]
FAILED …[op-flash-mla__status_plain] …[op-moe-layer-l1__next_json]
diff: "has_baseline": true → false       # 快照里有 base.json，clone 里没有
```

补 `baselines/base.json`（从 `/workspace/tookit-skills` 拷）后：

```
26 passed in 82.81s
```

**为什么是 P1**：`pytest.ini` 的 `-m char` 是 P3 重构的唯一「行为冻结」手段（P3-SPLIT-PLAN 每步都要跑 char 子集）；现在它在**任何全新 clone/CI** 上都是 5 红，等于这条门不可用（或者会被当「已知红」忽略）。另外 `_case_persist`（`:330-343`）定义了但**从未注册进 `CASES`**（`CASES` 只有 5 处赋值：3 卡 × REQUIRED_CLI + RENDER_CLI + brief；`HISTORY_CASES`），所以 task-47 承诺的「persist 子步骤冻结」根本不存在。

修法：char fixture 里按 `HISTORY_RECORDS` 同款思路写一个最小 `baselines/base.json`（内容来自卡内 `baseline_history`，别依赖 gitignore 产物）；`_case_persist` 注册或删除。

---

### P1-10 `pipeline` 8.7k 行未接线 + `__all__` 指向已删符号

`pipeline/blackboard_build.py:51`：`__all__` 里仍有 `shadow_compare`（P1-B 对账已在 `48d26524` "删 P1-B 影子对账" 中移除）→ `from pipeline.blackboard_build import *` 抛 `AttributeError`。

`engine/stage_prompt.py:283-320` 是唯一运行期入口，且只在 `OPS_V2=prompt` 时**追加**一段 shadow（异常一律 `return ""` 降级）。`grep -rn "OPS_V2"` 全仓无任何地方设置它（只有测试与文档）→ **8.7k 行 v2 契约/决策/渲染/执行器在生产路径上是死代码**。

**为什么是 P1**（不是 P2）：`pipeline/stop_policy.py` 的 `THRESHOLDS` 在**模块 import 时**就从 6 个模块（含 `loop.py`）抓常量（`:96-107`），而它又被 `stage_registry`/`gates` import —— 只要有人 import `pipeline`（哪怕只是跑测试），就会额外加载一份 `loop.py`（P1-7 的重复加载来源之一）；同时没人保证它与引擎真实判据同步（`THRESHOLD_SOURCES` 行号已全漂，见 P2-3）。

修法：短期给 `pipeline` 一个「不接线」的显式标注 + 清 `__all__` + 把它从默认 import 链移出（惰性 import）；中期由 P5 决定接或删。

---

## 4. 测试盲区（≤15，按优先级）

| # | 盲区 | 优先级 | 证据 |
|---|---|---|---|
| 1 | `deliverable._shape_name_of` / `bench_std` uuid 派生 | **P0** | `test_bench_std_contract.py` 5 例，无 uuid/shapes.yaml 用例；P0-1 由此逃过 |
| 2 | `OPS_GATE_PERF_EVIDENCE=off` 在 arm 内的行为（应 BLOCK） | **P0** | `test_purpose_exemption.py:672-680` 只断言 marker 写入，不断言 rc |
| 3 | hook 的 Bash 路径总线：`sh -c` / `bash -lc` / `env sh -c` 包装 | **P0** | `test_ops_gate.py` / `test_ops_gate_rules.py` 全部直写命令；P0-3 由此逃过 |
| 4 | Bash 通道写引擎产物（`>>` / `tee` / `sed -i` / `rm` / `cp`） | **P0** | `test_guard.py` 只测 Write；`guard.engine_artifact_reason` 单测 | 
| 5 | `roofline.json` / `runs/pmc/*` / `runs/isa/*` 的写权边界 | **P0** | `ENGINE_ARTIFACTS` 无这三个；无测试 |
| 6 | `do --exec` 的 `_chain_cmd_safety`（元字符 / quote） | P1 | 全仓 grep `_chain_cmd_safety` 测试 **0 命中** |
| 7 | FIX18 的可观察行为：判死候选是否仍在 `n_pending` / 是否被派 | P1 | 真实卡 `n_pending=20` 含 2 条 `refuted_candidate_index` 命中；char 快照 `op-moe-layer-l1__next_json` 无任何 `判死/已死` 字样（`grep -c` = 0） |
| 8 | FIX16 三条出路的字段语义：`diagnostic_cli`/`reopen_cli`/`segment_cli` | P1 | `segment_cli` 实际返回候选名（P2-12）；无契约测试 |
| 9 | `OPS_FAILCLOSED` opt-in 行为（10 处） | P1 | `grep -rn OPS_FAILCLOSED tests/` **0 命中**；`test_failclosed_optin.py` 不在库 |
| 10 | 静默 `except` 计数护栏 | P1 | `test_silent_except_policy.py` 不在 `git ls-files`（`49b2ea3f` 新增、`e670ada0` 压缩删除） |
| 11 | char 快照自包含（干净 clone 可跑） | P1 | 实测 5 failed / 21 passed；补 base.json 后 26 passed |
| 12 | 账本双源去重（镜像副本 / artifacts + card 两份） | P1 | 无测试；实测 `n_records=2` |
| 13 | `load_candidates` 缓存失效（同 size 改内容） | P1 | 无测试；`preflight` 已改用 sha256，card/escalation 未改 |
| 14 | hooks 14 道门的「每门 ≥1 例」契约 | P1 | 仅 `test_ops_gate.py`（8 例）+ `test_ops_gate_rules.py`；`_budget_gate`/`_repeat_run_gate`/`_library_swap_gate`/`_fake_card_gate` 等无直测 |
| 15 | `pipeline` 影子层与旧渲染的 diff=0 | P2 | P1-B 对账已删；`OPS_V2=prompt` 无任何快照/断言 |

---

## 5. 可自动化的 lint / guard 建议（按性价比排序）

### 5.1 立即可加（当天可落地，能挡住本报告 2 个 P0）

```ini
# pyproject.toml / ruff.toml
[lint]
select = ["F821", "F841", "F811", "E9"]
```
```bash
ruff check Plugins/ops scripts   # 当前 380 条；F821 命中 P0-1(_CARD)、P0-5(Path)、derive.py:181(Path)
```
`F821 undefined-name` 一条规则就能挡住 3 个真 bug，且零误报（这三处都在 `except Exception` 里，正是最该报的）。

### 5.2 hook 门矩阵（堵 P0-3 / P0-4，需 1 天）

```python
# tests/test_gate_matrix.py（新）
BASH_FRAMINGS = [
    "python3 -I {loop} -C {card} run {tag}",
    "sh -c 'python3 -I {loop} -C {card} run {tag}'",
    "bash -lc \"python3 -I {loop} -C {card} run {tag}\"",
    "env sh -c 'python3 -I {loop} -C {card} run {tag}'",
    "X=1 python3 -I {loop} -C {card} run {tag}",
    "cd {repo} && python3 Plugins/ops/engine/loop.py -C {card} run {tag}",
]
@pytest.mark.parametrize("cmd", BASH_FRAMINGS)
def test_language_gate_blocks_all_framings(cmd, ...):
    assert run_hook({"tool_name": "Bash", "tool_input": {"command": cmd}}) == 2
```
当前除第 1/5 条外全部 ALLOW（实测）。

### 5.3 写权守卫矩阵（堵 P0-4）

```python
ARTIFACTS = ["runs/loop/{d}.jsonl", "results/bench_std.json", "baselines/base.json",
             "knowledge/best_known.json", "runs/receipts/{id}.json",
             "roofline.json", "runs/pmc/{d}.json", "runs/isa/{k}.ISA"]     # 后 3 项新增
BASH_WRITES = ["echo x >> {p}", "echo x > {p}", "tee {p} <<< x",
               "sed -i s/a/b/ {p}", "cp /tmp/x {p}", "rm -f {p}"]
# 全部必须 BLOCK（当前 0/6）
```

### 5.4 AST 护栏（恢复已承诺但被删的）

| 护栏 | 规则 | 复位文件 |
|---|---|---|
| 静默 except | `ExceptHandler(type=Exception, body=[pass/continue])` 计数 ≤ 冻结值（当前 43；文档 marker 56）+ 每处必须 `# noqa: BLE001` | `tests/test_silent_except_policy.py`（恢复） |
| 常量单源 | `CU_COUNT / 1730 / 196608 / 0.70 / 0.75 / 0.85` 在 `engine/` 的字面量出现次数 ≤ N | `tests/test_constants_single_source.py`（新建） |
| shell 注入 | 禁 `"… run %s" % tag` 模式（必须过 `shlex.quote`/`_q`）；`shell=True` 只许出现在白名单 5 处 | `tests/test_shell_hygiene.py`（新建） |
| 门 catalog 一致 | `loop.RULE_* ∪ deadlock.RULE_*` ⊆ `plan/blocked.RULES`，反向差集空 | 扩展 `test_fix14_engine_rule_id.py` |
| 模块单例 | `status`/`next` 运行期同一 path 的 `module_from_spec` 调用 ≤ 1（当前 strategy=10、perf_targets=4） | `tests/test_module_singleton.py`（新建） |

### 5.5 性能门（防 P1-7 回归）

```python
def test_status_budget(card):
    t = subprocess.run([sys.executable, LOOP, "-C", card, "status"], ...)  # 计时
    assert t < 3.0, "status 首屏预算 3s（FIX15 曾到 5s；当前 14s）"

def test_yaml_parse_budget(card):
    n = count_calls(yaml.safe_load, lambda: run_status(card))
    assert n <= 10, "一次 status 的 candidates/surfaces 重复解析上限"
```

### 5.6 文档/交接自检（防 P2-10）

```python
def test_handoff_paths_exist():
    for md in Path("updates/handoff").rglob("*.md"):
        for p in re.findall(r"`(Plugins/[\w/.-]+|tests/[\w/.-]+)`", md.read_text()):
            if p.endswith((".py", ".md", ".yaml")):
                assert Path(p).exists(), f"{md}: 引用了不存在的 {p}"
```
当前会立刻报出 4 个「已交付但不存在」的文件。

---

## 6. 一句话风险排序（给决策者）

1. **先修 P0-4 + P0-3**：这两条决定「引擎吐出的结论可不可信、门禁拦不拦得住」——不修，后面所有测量都在给一个可伪造的账本添砖。
2. **再修 P0-2 + P0-5**：两条都是「文档说已修好、代码说没修好」的形态，属于最容易在交接里被当成已完成的部分。
3. **P0-1 单独小补丁即可**（3 行），但它证明了一件事：`except Exception` 会吃掉 `NameError`，所以 §5.1 的 `F821` 必须进 CI。
4. **P1-7/P1-6/P1-9 决定 agent 体验与重构可验证性**：`status` 14 s 直接吃掉首屏预算（FIX15 的努力被新代码回退），char 5 红让 P3 拆分的验收门失效。

---

## 附录 A：本次评审的复现命令（全部只读，不改仓库）

```bash
# 环境
ssh root@10.20.100.15
docker exec -i qwen38-yuebin-dflash2 sh -c 'cd /workspace/review3 && git log --oneline -1'

# 基线性能
cd /workspace/review3
python3 -I Plugins/ops/engine/loop.py -C Plugins/ops/skills/op-moe-layer-l1 status     # 14.0s
python3 -I Plugins/ops/engine/loop.py -C Plugins/ops/skills/op-moe-layer-l1 next --json # 9.1s

# P0-1
python3 -c "import sys;sys.path.insert(0,'Plugins/ops/engine');from _loader import load_module;
d=load_module('_ops_engine_deliverable','Plugins/ops/engine/deliverable.py');
print('has _CARD:', hasattr(d,'_CARD'))"

# P0-2 / P0-3（hook 直喂 stdin JSON，两种命令形态对比）
python3 - <<'PY'
import json,subprocess,sys
HOOK="Plugins/ops/hooks/ops_gate.py"
for cmd in ["python3 -I …/loop.py -C /tmp/hookcard run impl-hip-gemm1",
            "OPS_GATE_PERF_EVIDENCE=off python3 -I …/loop.py -C /tmp/hookcard run impl-hip-gemm1",
            "sh -c 'python3 -I …/loop.py -C /tmp/hookcard run impl-kpack'"]:
    p=subprocess.run([sys.executable,HOOK],input=json.dumps(
        {"hook_event_name":"PreToolUse","tool_name":"Bash",
         "tool_input":{"command":cmd},"cwd":"/tmp/hookcard"}),
        capture_output=True,text=True,cwd="/workspace/review3")
    print(p.returncode, cmd[:70])
# 期望 2,2,2；实测 2,0,0
PY

# P0-5（加载顺序）
python3 -c "import sys,pathlib;sys.path.insert(0,'Plugins/ops/engine');
from _loader import load_module;
b=load_module('_ns_blocked','Plugins/ops/engine/plan/blocked.py');
print('branch=',repr(b._language_how_to_satisfy(
  pathlib.Path('Plugins/ops/skills/op-moe-layer-l1'),'hip')['branch']))"
# 期望 'diagnostic'；实测 ''（先载 deadlock 才 'diagnostic'）

# P0-4（伪造 → claim PASS）：见 §3 P0-4 三步脚本
# P1-9（char 干净 clone）
python3 -m pytest Plugins/ops/tests/test_characterization.py -q -m char   # 5 failed / 21 passed
```

## 附录 B：与既有文档的关系

| 文档 | 关系 |
|---|---|
| `docs/design/P0-ACCEPTANCE.md` / `P1-ACCEPTANCE.md` / `P2-ACCEPTANCE.md` | 本报告 **P0-4/P0-2/P0-3 与其「门禁已分层/已修」的结论冲突**，建议以本报告的实测为准复核 |
| `docs/design/GATES-LAYERING.md` | 14 门清单准确；但「逃生口」一节未记录 P0-2 的**实际放行**行为 |
| `docs/design/SILENT-EXCEPT-AUDIT.md` | 计数过时（56/5 → 实测 43/9）；承诺的护栏文件已不在库 |
| `docs/design/FIX16-LANGUAGE-DEADLOCK.md` | 判据设计 OK；P0-5 是接线 bug，不否定设计 |
| `docs/design/FIX18-NEXT-FILTER.md` | 判据 OK；P1-3 是 fail-open，P1-9/盲区 7 是快照没覆盖 |
| `docs/design/P3-SPLIT-PLAN.md` | 其「每步跑 char 子集」的前提被 P1-9 破坏，拆分前必须先修快照自包含 |
