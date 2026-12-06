# attempt-66 空转 / 门拦截 / HIPBLAS 根因诊断（DIAG66）

> 对象：C 臂 `moe-layer-l1-opt` **attempt-66**（v2 设计验收基线轮，W1 未接线）
> 时间：2026-12-06 12:15:00 → 12:34:26（+08）｜wall 1133s｜91 turns｜exit 0｜`status=no_progress`
> 引擎：`/workspace/tookit-skills` **HEAD=a181bab**（attempt 副本同源；`next --json` 无 `v2` 键）
> 规模（官方 design_metrics）：90 次工具调用（Bash 82 / Skill 4 / Write 2 / Edit 2）、82 个 thinking 块、tool_errors=7；**Read/Grep/Glob = 0**
> 结果：**本轮 0 条账本记录**（`.artifacts/C/op-moe-layer-l1_attempt-66/runs/loop/` 为空）、**无 `results/bench_std.json`**、`accuracy=null`、`artifacts=["report.md"]`
> 性质：**只读诊断**。未跑 GPU、未改仓库/attempt/transcript、未 kill 进程。行号以 attempt-66 副本（a181bab）为准。

数据源（全部可核，见 §10）：meta.json / prompt.txt / report.md / transcript `7e27c3fc-*.jsonl` / MCP 日志 / `skill/runs/ops-gate.jsonl` / `.claude/*` marker / launch 日志 `/workspace/claude-session/logs/armC-att66_1206_1214.log` / GPU watcher `/tmp/gpu_watch.log` / design_metrics `/tmp/m66.json|md`、`/tmp/att66-vs-65.json|md` / 归档的 64、65 transcript。

---

## 0. 结论先行（TL;DR）

1. **0 记录不是「agent 懒」**：唯一能 claim 的目标（冠军 `impl-kpack` 的 e2e 转正）在 a181bab 上被 **`next` 推荐 → hook `gate.run_target` 拒 → 引擎 `_champion_remeasure_problem` 也会拒 → 改 purpose=calibration 又被 P4-B 拒交付参数** 四面夹死，结构上无合法转正通道。
2. **hook 指定的替代路线也是死路**：`gate.run_target` 文案让 agent 去跑 `impl-hip-gemm1`/`impl-hip-native`，但同一引擎在启动时就打印 `[direction] 跳过已封方向的候选：impl-hip-gemm1-lds, impl-hip-gemm1, impl-hip-native（… run 的方向预算门会拒）`；且 `kernels/moe_ops.cpp` 是 27 行 stub（`return -1`），`gate.perf_evidence.isa` 要的 ISA 根本没有产物可采。
3. **唯一活路撞上自家 GPU 抢占**：唯一被 hook+引擎同时放行的 target 是 `purpose=calibration` 的 `impl-hip`；它 12:30:09 起跑，12:30:44 被 ab.py 前置检查判「没有干净卡（HCU0=100%）」，0 记录。抢占者是**同一 WorkBuddy 会话的并行 track**（W2 pytest 全量 / P3-A `test_characterization` / DELSTAGE `pmc_kernel_driver`），不是外部用户。
4. **时间被拦截至死**：8.2s 首次 engine 调用，但 **501.7s 才第一次 `run`**（65 为 68.7s，+630%）；5 次拦截中 4 次到下一次 run 的中位间隔 **10.5 轮 / 203.9s**；19 分钟里约 14 分钟花在「被拦→解释→换路」。12:34 收工时还有约 21 分钟预算未用。
5. **`HIPBLAS_STATUS_ALLOC_FAILED` = 环境瞬时故障，非 P3/P4 引入**：同一命令 41s 后原样重跑即 PASS；发生前后 8 卡 HCU/VRAM 全 0%；64/65 及全部 opb_c transcript 无同类；失败点 `_common.py:82`（12-05 11:20 至今未变，65/66 副本 sha 相同）、`scripts/opcheck.py` 三 attempt sha 相同。
6. **0 Read/Grep ≠ 没读书**：Bash 82 次里 73 次是 `cat/sed/head/tail/grep/ls/find/wc/stat`；这是工具选择（多文件/多段/管道一次搞定），且 hooks.json 只挂 `Bash|Write|Edit`，Read/Grep 根本不进门。

---

## 1. 先更正一条交接事实：GPU 不是「全程 0%」

arm60 的交接与 task-102 事实里写「GPU 全程 0%、非抢占」。**该结论与实测不符**。`/tmp/gpu_watch.log`（40s 采样，8 卡 HCU%）逐行证据：

| 时段（+08） | 8 卡 HCU | 含义 |
|---|---|---|
| 12:14:04 – 12:30:07 | 全 **0.0%** | agent 的 16 分钟「空转窗口」：GPU 完全空闲，它在读文件/补契约 |
| **12:30:47 – 12:34:07** | 全 **约 100%**（VRAM 41%） | **唯一一次真实 A/B（12:30:09 起）正好落进抢占窗口** |
| 12:35:27 起 | 回全 0% | agent 12:34:26 已收工；此后才有干净窗口 |

`12:30:51` 的 `ps`（transcript row565）显示占卡进程全部来自本会话并行 track：

```
1550503  python3 -m pytest Plugins/ops/tests/test_compose.py ... -q        (elapsed 00:35)
1542647  python3 -m pytest Plugins/ops/tests/test_characterization.py -q    (elapsed 02:02)
1551885  python3 -I /workspace/delstage/scripts/pmc_kernel_driver.py --card .../op-moe-layer-l1 --iters 6 (elapsed 00:15)
1529683  python3 -m pytest -q --continue-on-collection-errors              (elapsed 07:53)  ← W2 全量
```

→ 「0 记录」中的 GPU 那 1/3，是**自家并行任务把测量窗口吃掉了**；而 GPU 空闲的 16 分钟恰好被管理动作（补 e2e 契约）与门冲突排查消耗完。这也解释了为什么 harness 持有的 `/tmp/opbench-gpu-card0.lock`（launch.py:1360，整轮持锁）没用：其它 track 的 pytest/pmc 不认这把锁。

---

## 2. 时间线（+08；括号内为 transcript 行号/来源）

| 时刻 | 动作 | 是否在交付前 | 证据 |
|---|---|---|---|
| 12:14:52 | harness 启动；转储 64 transcript、清 /tmp（guard 归档 18 项） | — | launch log 头 |
| 12:15:00 | attempt 起跑（budget 2400s / max-usd 12 / GPU0 / sclk 1200） | — | meta.started_at |
| 12:15:28 | Skill(`ops:auto-iteration`)、Skill(`ops:op-moe-layer-l1`) | ✓ | row23–32 |
| 12:15:32 | 读 `knowledge/brief.md` 头 → brief 说「implement impl-hip-gemm1-lds / 最低可做层 P0」（**旧/冲突**） | ✓ | row46–53 |
| 12:15:36 | `loop.py next` → **action=fix**：冠军 PENDING_E2E 但卡无 `e2e:` 契约（同时打印 `[direction] 跳过已封方向…`） | ✓ | row55–56 |
| 12:15:40–12:19:22 | 读 contract/opcheck/acc_probe/_common；发现 `_common` 缺 `run_isolated`；**12:17:08 被 `gate.masked_stderr` 拦 1 次**；写 `e2e_adapter.py`（首次代码写 T+234.5s） | ✓（管理动作） | row64–263 |
| 12:19:26–12:21:57 | 4 次 `opcheck correctness` 验证（pub-2048 PASS；pub-4096 **首次 HIPBLAS ALLOC_FAILED**，12:21:57 重跑 PASS） | ✓ | row269–311，§6 |
| 12:22:26 | 用 Edit 给 `contract.yaml` 加 `e2e:` 一行；opverify 校验通过 | ✓ | row341–348，row655 |
| 12:22:34 | `next` → action=report，cmd=`run impl-kpack … --report … --deliver … --e2e '…'`（**这是 hook 随后拒掉的命令**） | ✓ | row353–354、row378 |
| **12:23:49** | **run#1** `run impl-kpack --report/--deliver/--e2e` → **hook `gate.run_target` ×2 拦** | ✗ | row370–371 |
| 12:23:58–12:25:40 | `status --json`（blocked 只有 `gate.purpose_exempt`）→ 读 candidates（发现 P0/P1/P2/P3 方向全封）→ `derive_hip_plan.py` | ✓（排查） | row377–438 |
| 12:25:46–12:26:08 | 读 `moe_ops.cpp`（27 行 stub return -1）、`gen_hip_kernel.py`（只生成 TODO 框架）、`GEMM1-HIP-PLAN.md` | ✓（排查） | row445–459 |
| **12:26:28** | **run#2** `run impl-hip-native --iters 1` → **hook `gate.perf_evidence.isa` 拦**（ISA 过期，要求 MCP `isa_probe`） | ✗ | row466–467 |
| 12:26:36–12:26:41 | 找 `.so`/ISA：`runs/isa/gemm1_swiglu.ISA`（12-04）但无 `libmoe_ops.so`；**12:26:41 第二次 `gate.masked_stderr`**（cwd 变了，marker 不复用） | ✓ | row475–482 |
| 12:27:07 | `next` → 「下一步：交付报告（report）」；剩余预算 28:05 | ✓ | row495–496 |
| 12:27:45–12:29:57 | 评估移植脚手架（`port_baseline.py`/`porting_spec.json`）、读 Triton kernels.py、查 Triton cache、读 ledger | ✓（排查） | row503–595 |
| **12:29:58** | **run#3** `run impl-hip --iters 1` → loop.py **argparse 错**（`unrecognized arguments: --iters 1`） | ✗ | row544–548 |
| **12:30:09** | **run#4** `run impl-hip`（purpose=calibration，hook/引擎均放行） | ✗ | row556 |
| **12:30:44** | 引擎 ab.py **preflight 拒测**：`[preflight] 卡状态：✗ 没有干净卡（HCU0=100.0%）` → `A/B 失败(rc=2)，没有记录` | ✗ | row558 |
| 12:30:51 | `hy-smi` + `ps`：8 卡全 100%，占卡者是本会话其它 track（见 §1） | ✓ | row564–565 |
| 12:31:11 | `promote --tag impl-kpack --dry-run` → `没有 impl-kpack 的记录`；`claim` → `NO_RECORD`（历史账本 380 条 ≠ 本轮 .artifacts 账本 0 条） | ✓ | row579–585 |
| **12:31:50** | **run#5** `run --help`（相对路径，但 cwd 漂移到卡目录）→ `No such file` | ✗ | row602–604 |
| **12:31:54** | **run#6** `run --help`（绝对路径）→ **hook `gate.run_target` 误拦**（tag 被解析成 `2>&1`） | ✗ | row609–610 |
| 12:32:10 | 再查 hy-smi（仍 100%）+ 剩余 1391s | ✓ | row618–623 |
| 12:32:50 | 写 `report.md`；12:33:56 Edit 补「数字来源」说明 | ✓ | row631/670 |
| 12:34:14 | 给用户的收尾总结（诚实报告，含 rule_id）；12:34:26 结束 | — | row678 |
| （12:34:26 后） | persist：`written={ledger:0,receipts:0,knowledge:false,base:false,history:0,overlay:false}`；**本轮 e2e_adapter/contract 增量没有写回仓库** | — | launch log 627–700 |

> 关键比例：19 分钟里，**管理动作（fix e2e）8 分钟 + 门冲突排查/换路 6 分钟 + GPU 拒测后收尾 4 分钟**，没有任何一分钟用于「写优化代码」。

---

## 3. 6 次 `loop.py run`：逐条还原 + 分类

> 统计口径：命令里真正带 `run <tag>` 的调用共 6 次（另有 2 次 `--help`、1 次 promote/claim 不计）。本轮 `.artifacts/C/op-moe-layer-l1_attempt-66/runs/loop/` 为空 → **6 次全部 0 记录**。

| # | 时刻 | 命令（tag） | 拦截层 | 门消息 / rule_id | agent 之后做了什么 | 分类 |
|---|---|---|---|---|---|---|
| R1 | 12:23:49 | `run impl-kpack --report --deliver --e2e` | PreToolUse hook | `ops-gate 拦下了 run_bench：2 项不过`：①`[gate.run_target] 强制 HIP 通道未完成：run impl-kpack 会被语言门拒（force_language=hip）` ②`[gate.run_target] 重测 champion impl-kpack 不产生新结论`；两条都附「唯一允许动作：derive_hip_plan→gen_hip_kernel→填 moe_ops.cpp→build.sh→run impl-hip-gemm1/impl-hip-native」 | 读 status --json blocked[]（只有 purpose_exempt）→ 读 candidates 全量 → 发现 P3 方向全 sealed → derive_hip_plan | **规则冲突**（`next` 推荐 × hook 拒绝；promotion 无合法用途）+ **门合理但无路**（HIP 目标被引擎方向预算封） |
| R2 | 12:26:28 | `run impl-hip-native --iters 1` | PreToolUse hook | `[gate.perf_evidence] … 缺必需的性能证据`：`[gate.perf_evidence.isa] ISA 早于被测源码（gemm1_swiglu.ISA 之后 kernel 又改过）`，满足方式=MCP `isa_probe` | 找 `.so`/ISA → 无 `libmoe_ops.so`、`moe_ops.cpp` 是 stub → 结论「无源码产物可探」→ 放弃整层重写 | **门合理但无路**（无产物可采 ISA；且 native-kernel 方向已 exhausted，`run` 到引擎也会被方向预算拒） |
| R3 | 12:29:58 | `run impl-hip --iters 1` | loop.py argparse | `error: unrecognized arguments: --iters 1`（rc=2） | 去掉 `--iters` 重试（R4） | **非门**（agent 命令错误；它没有 `run --help` 可用，见 R5/R6） |
| R4 | 12:30:09 | `run impl-hip` | 引擎 ab.py preflight | `[preflight] 卡状态：✗ 没有干净卡（HCU0=100.0%）` / `A/B 失败（rc=2，第 1/1 次），没有记录`（提示 `--skip-preflight` 可强制但数字不可信） | `hy-smi`+`ps` 确认 8 卡被占；不 `--skip-preflight`（守纪律）→ 转去 promote/claim 找历史记录 | **环境**（自家并行 track 抢卡；引擎行为正确） |
| R5 | 12:31:50 | `run --help`（相对路径） | python | `can't open file '.../op-moe-layer-l1/skill/Plugins/ops/engine/loop.py'` | 改为绝对路径重试（R6） | **非门**（cwd 漂移：`cd` 会被持久化到 Bash 会话） |
| R6 | 12:31:54 | `run --help`（绝对路径） | PreToolUse hook | `[gate.run_target] 强制 HIP 通道未完成：run 2>&1 会被语言门拒…`（tag 被 `_loop_run_tag` 解析成 `2>&1`，见 §5.4） | thinking 里确认「hook 连 --help 都拦（crude pattern match）」，死锁成立 → 写报告 | **门误拦**（解析 bug，见 §9-1） |

**分类汇总**

- 「门合理但无路」：**R1、R2**（判据成立，但门给的满足路径本身被引擎封死/无产物）。
- 「规则冲突」：**R1**（`next` 的 cmd × hook run_target；hook 指定目标 × 引擎 direction skip；hook 说「会被语言门拒」而引擎对冠军豁免语言门——双重口径漂移）。
- 「误拦/解析 bug」：**R6**（`--help` 被当 run 目标）、R2 附带（`--iters` 非法参数本应 argparse 先报）。
- 「非门」：R3（参数错）、R5（cwd 错）。
- 「环境」：R4（GPU 抢占；非门问题，但直接导致 0 记录）。

---

## 4. 5 次 hook 拦截：原文 / rule_id / agent 后续

> `skill/runs/ops-gate.jsonl` 只记录了 D2、D5 两条（rc=2）——D1/D3/D4 由 `main()` 里更早的硬门返回，**没有走 `_log()`**（ops_gate.py:1895–2070 的早退路径），这是审计缺口（§9-2）。

### D1 12:17:08 `gate.masked_stderr`（第 1 次）
- 原文（截断）：`PreToolUse:Bash hook error: [gate.masked_stderr] 看到你在用 2>/dev/null（这次只提醒一次）：它会把「路径不存在 / 权限不足」一起吞掉…` +「满足方式：去掉重定向…重试：重跑同一条命令（不吞 stderr）」+「机器读：loop.py status --json | jq .blocked」
- 触发命令：`grep -rn "def run_isolated" skill/Plugins/ops/skills/*/_common.py 2>&1 | head; … 2>/dev/null …`（找 `run_isolated` 的良性搜索）
- agent 后续：立刻去掉 `2>/dev/null` 重跑，1 次调用解决。**代价**：约 40s。**分类**：规则合理，但文案把「良性搜索」当风险，且 cwd=attempt-66 写下的 marker 与后续 cwd 不共享（见 D4）。
- 证据：row143–149；`.claude/ops_masked_warn`（attempt-66，12:17）

### D2 12:23:49 `gate.run_target` ×2（第 1 次）
- 原文：见 §3-R1（完整 1098 字符；两条 item 各自重复一遍「唯一允许动作」5 步）。
- agent 后续：读 `status --json`（见 §5.4，blocked 只有 purpose_exempt）→ `grep candidates.yaml` → 读 P3 候选段 → `sed -n '625,710p'` refuted 段 → 结论「所有 P3 surface 方向已 refuted」→ 转 `derive_hip_plan`。**代价**：约 2 分钟。
- **分类：规则冲突 + 无路**（见上）。附注：hook 文案里的「run impl-kpack 会被**语言门**拒」不准确——引擎 `escalation._language_exempt`（escalation.py:1946）对**当前冠军**豁免语言轴；真正会拒它的是 `_champion_remeasure_problem`（loop_run_gates.py:320）。

### D3 12:26:28 `gate.perf_evidence.isa`
- 原文：见 §3-R2（678 字符；含「缺的是 [gate.perf_evidence.isa] ISA 早于被测源码」+「满足方式：MCP isa_probe」）。
- agent 后续：`ls runs/isa/`、`find *.so/*.hsaco`、`find /home /root /tmp /workspace -path '*triton*' -name '*.so'`（被 D4 拦）→ 确认无 `libmoe_ops.so` → 判定「先写完整 HIP gemm1 再采 ISA」在剩余 28 分钟内不可行。
- **分类：门合理但无路**（无被测产物；且该 direction 已被引擎封）。附注：门文案里「被拒时看  的 blocked[]」占位为空（perf_evidence.py:534 的 bug，§9-3）。

### D4 12:26:41 `gate.masked_stderr`（第 2 次——「只提醒一次」失效）
- 原文同 D1。触发命令：`find /home /root /tmp /workspace -path '*/triton*' -name '*.so' … 2>/dev/null | head -20; find /home/opb_c -name '*.so' 2>/dev/null …`。
- **为什么又拦**：marker 写到 `payload.cwd/.claude/ops_masked_warn`（ops_gate.py:1013-1021）。D1 时 cwd=`attempt-66`（写 attempt-66/.claude），D4 时 cwd 已被 `cd` 漂移到**卡目录**（写 op-moe-layer-l1/.claude）。两处 marker 互不可见 → 再次触发。实测两份 marker 都存在（12:17 attempt-66 / 12:26 卡目录）。
- agent 后续：去掉 `2>/dev/null` 改 `find … | head`（并撞上 `/workspace/*` 一堆 Permission denied，无害）。**代价**：约 30s。
- **分类：门合理但实现有 bug（per-cwd 一次性失效）**。

### D5 12:31:54 `gate.run_target` ×1（误拦）
- 原文：见 §3-R6。`run --help` 被 `_loop_run_tag`（opgate_checks.py:149-171）解析成 tag=`2>&1`。
- agent 后续：thinking 记录「hook even blocks `run --help` (crude pattern match)」→ 不再试 run → 写报告。
- **分类：门误拦（纯解析 bug）**。同类风险：任何 `run <tag> | head`、`run <tag> 2>&1`、`run <tag> > log` 若 tag 前有 `-` 开头选项，都可能被错解析。

---

## 5. 为什么 0 记录 / 0 优化代码 / 0 Read-Grep

### 5.1 为什么 0 本轮记录 + 无 `bench_std.json`

`records=0` 是三个独立不可行的叠加，不是单点：

**(a) 唯一可 claim 的目标（冠军 e2e 转正）在 a181bab 上无合法通道**
- `next` 给的命令是 `run impl-kpack --report … --deliver … --e2e '…'`（row354/378，`plan/plans/champion.py:30` `plan_deliver(champion_e2e)`）。
- PreToolUse：`gate.run_target` 拒（force_language=hip + champion 重测）。
- 引擎（若过 hook）：`loop_run_gates.py:320` `_champion_remeasure_problem` 会拒——`impl-kpack` 在 a181bab 的 `candidates.yaml` 里是 `purpose: performance`（committed），而该守卫只在 `purpose: calibration` 或 `--force` 时放行。
- 改 `purpose: calibration` 呢？P4-B（8ed83ec，10:44 合入，早于本 attempt）在 `loop_run_gates.py:113-155` 对豁免件做交付硬拒：`purpose_policy.py:75 DELIVERY_ARGS` 含 `report/e2e/promote_to_card`，`CALIBRATION_DENIED_ARGS`（:79）明确 `report/e2e/promote_to_card` 不许——**calibration 只能写 `--bench-std`，不能转正**。
- → `ACCEPTED_NUMERICS_PENDING_E2E` 在 a181bab 上**永远无法转正**；`promote` 又只读本轮 `.artifacts` 账本（空）→ `NO_RECORD`（row580–585）。

**(b) hook 指定的替代 HIP 目标被引擎自己封死**
- 启动日志（launch log 头）：`[direction] 跳过已封方向的候选：impl-hip-gemm1-lds, impl-hip-gemm1, impl-hip-native（方向 barrier-width, native-kernel, native-kernel-segment, structure-residency, swap-library 已 exhausted/refutes≥2，run 的方向预算门会拒）`。
- 即：hook 说「唯一允许 run impl-hip-gemm1 / impl-hip-native」；引擎说「这三个候选的方向已封，run 会被 budget 门拒」（`loop_gates.py:57-97`）。**两个门对「允许的目标集合」给出空交集**。
- 且这两个 target 连产物都没有：`kernels/moe_ops.cpp` 27 行 `return -1`；`runs/isa/gemm1_swiglu.ISA` 是 12-04 旧产物 → `gate.perf_evidence.isa` 无解。

**(c) 唯一同时放行的 target（impl-hip，purpose=calibration）撞上 GPU 抢占**
- hook：`_candidate_segment('impl-hip')` 因前缀 bug 命中 `- id: impl-hip-gemm1-lds` 段（含 `language: hip`）→ 规则①放行；引擎：calibration 豁免层/语言门 → 放行。
- 12:30:09 起跑 → 12:30:44 ab.py preflight：HCU0=100% → `A/B 失败(rc=2)，没有记录`。抢占窗口 12:30:47–12:34:07（§1）。
- 讽刺点：hook 这个「前缀 bug」恰好是本轮唯一放行合法 run 的原因；若把 `_candidate_segment` 修成精确匹配而不把引擎的 purpose 豁免接过来，`run impl-hip` 也会被 hook 拦（见 §8-1 的连带要求）。

**(d) 记录口径本身也放大困惑**：`next` 显示「记录 380 条（可 claim 55）」、persist readback `ledger_n=380` —— 这些是**卡内历史共享账本**；本轮 `.artifacts` 账本 0 条。agent 12:29:21 读 20261206 历史账本后得出结论「prior attempt only re-measured champion… no progress」，进一步确认「此路无望」→ 收尾。历史记录与「本轮记录」在提示层未区分（design_metrics 的 records fallback 也是同一个坑，§9-7）。

### 5.2 为什么 0 次「真实优化代码」写

**先精确化事实**：本轮写盘共 4 次（Write 2 + Edit 2）= `e2e_adapter.py`(12:19:22)、`contract.yaml`(12:22:26)、`report.md`(12:32:50)、`report.md` 编辑(12:33:56)。其中前两者是**卡资产（非 kernel 代码）**，且 **persist 没有写回仓库**（`written` 全 0，launch log 627 行）；后两者是报告。→ 「0 真实代码」= **0 kernel/impl/candidates 变更**，成立。

**时间都去哪了**（design_metrics `tool_usage_by_task`：`fix:62 / report:22 / implement:1`）：
1. **T+0 → T+8.5min：`next` 的 fix 动作（补 e2e 契约）**。读 opcheck/_common/contract → 写 adapter → 4 次 correctness（其中 1 次 HIPBLAS 失败重试）→ 改 contract → 校验。这是「正确的管理动作」（确实让冠军在本轮通过了 e2e 门），但**不产生代码/记录**，且把 GPU 空闲窗口的前 8 分钟用掉。
2. **T+8.5 → T+13min：门冲突排查**。被 run_target 拒后读 candidates/refuted/derive plan/scaffold，确认「所有 P0–P3 方向已封、HIP 无骨架」。
3. **T+13 → T+15min：`next` 已改口「交付报告(report)」**（row495-496），agent 只剩「评估 HIP scaffold / 试 calibration run」两件事。
4. **T+15 → T+19min：GPU 拒测 → 写诚实报告收工**（还有约 21 分钟预算未用；`next` 给的合法出口就是 report，Stop 门只要求数字可溯源）。

**结构性原因**：任务 prompt（prompt.txt:13、:100）要求「超过 champion、重测不算」，但引擎状态机在本轮只给出**两个合法动作**：①补 e2e（fix，管理）②交付冠军（report，被 hook 拒）。**没有任何「可执行的优化动作」**：唯一合法的语言=hip，而 HIP 方向（native-kernel / native-kernel-segment）在 `directions` 里都是 `status: exhausted, refutes: 2`。agent 在有限预算下选择「不再硬写一个 6 次证伪、且无 GPU 可测的 kernel」，是理性决策。
**合规性**：本轮**没有**用 `--force`、没有改 purpose、没有用 `OPS_GATE_PERF_EVIDENCE=off`（对比 attempt-64 用了 5 次 off + 2 次 purpose 改写，见 `updates/handoff/ATTEMPT-64-GATE-ANALYSIS.md`）；thinking 明确写「Per the rules I must not bypass the gate」。

### 5.3 为什么 0 次 Read/Grep（但读了 73 次 Bash）

- **工具完全可用**：`hooks.json:15` 的 matcher 是 `Bash|Write|Edit` → Read/Grep/Glob **根本不进 PreToolUse hook**；allowedTools 也含 Read/Grep。没有任何限制。
- **实际读法**：Bash 82 次里 **73 次**含 `cat/sed/head/tail/grep/ls/find/wc/stat`（逐条命令核对）；常用「一次调用看 3 个文件/两段行号 + 管道过滤」，比 Read 的逐文件行号输出更省 turn/context。
- **诱因**：harness 注入的 `CLAUDE.md:22` 直接给 `cat <卡>/knowledge/brief.md | head -60`；`_read_loop_gate`（ops_gate.py:692）在 18 次时计数（阈值 25 未到），且它把**含 `loop.py`/`git `/`>`/`rm `/`mkdir`/`cp `/`mv ` 的命令排除**（:718-725）→ 大量「带 `> /tmp/x` 的读」不计入；`.claude/ops_read_calls=18` 远低于真实的 73 次读。
- **结论**：0 Read/Grep **不代表没读书**，是工具选择；因此 `engine_read_ratio=0.0111`（1/90）低估了总阅读量，但准确反映「读 engine 源码只有 1 次」——这一点是好的（对比 64 的 0.10）。

### 5.4 是否理解 `next` / `blocked`？——理解，但信息通道残缺；W1 未接线

**理解层（实测均成立）**
- 能读 `next` 的 `action/reason/cmd`，并严格照 cmd 执行（row353–370）。
- 能解析 `status --json .blocked[]` 五字段（row378：`rule_id=gate.purpose_exempt / threshold / current / how_to_satisfy / retry_hint`）。
- 能记住并**在报告/收尾里复述 rule_id**：`gate.run_target`、`gate.perf_evidence.isa`（report.md §3、row678）。
- 能主动识别「engine next 与 PreToolUse gate 冲突」（row386 原话："This is a direct contradiction between the engine's state machine and the PreToolUse gate."），并选择「不绕门、报告 rule_id」。

**信息通道残缺（关键）**
- `status --json .blocked[]` 的构造是 `loop_views._gate_blockers`（loop_views.py:1016）：只补 `plan.blocked` + perf_evidence + 脏窗口 + 预算四类。**hook 的 `gate.run_target` / `gate.masked_stderr` 与引擎自己的 run-time `_champion_remeasure_problem` 都不在其中**；04:24 实测 blocked 只有 1 条 `gate.purpose_exempt`。
- 而 hook 每条拒绝都以「（机器读：`loop.py status --json | jq .blocked`）」结尾 → **机器可读承诺不成立**，agent 只能靠试错发现冲突（这正是 P4-C 想消灭的「门禁考古」；本轮 archaeology thoughts=33，65 为 6）。
- design_metrics 的 `rule_id_coverage=0` 是**解析器 bug**：5 条拒绝全部含 `[gate.*]` 前缀（D1/D4 `[gate.masked_stderr]`，D2/D5 `[gate.run_target]`，D3 `[gate.perf_evidence]`），但脚本只认 `rule_id=`/`rule_id:` 字样。真实覆盖率 5/5=1.0（或首行 2/5）。

**W1 未接线（符合计划，但不够）**
- attempt-66 是 V2 plan 的「不接线基线」：`next --json` 无 `v2` 键（row378 KEYS 无 v2；status KEYS 也无），三开关未设。
- W1 已有本地实现（`wip/w1-next-v2` 747240a，12:35:53，未推 origin），给 `next --json` 追加 `v2{decision,execution,blocked,...}`；但它的 `execution.blocked` 来源是 `pipeline.compose/executor`（只读引擎侧 plan），**不包含 hook 的 run_target**。→ W1 上线后，attempt-66 的冲突大概率只会变成 `v2.diff.unexplained`，agent 仍然会撞墙。彻底解决需要 §8-1 的「单一真源」。
- **旧 prompt 的硬引导**：harness `CLAUDE.md:179` 写「`loop.py status` 会告诉你当前卡在哪一步…**直接抄它给的命令**」；`prompt.txt` 全文没有 `blocked[]` / `rule_id` 用法。而 **brief 与 next 互相矛盾**：attempt-66 副本 `knowledge/brief.md` 的「⚡ 本轮第一件事」写 `implement / impl-hip-gemm1-lds / 最低可做层 P0`，engine next 写 `fix / impl-kpack / P3`。agent 选择问 next（正确），但这暴露了 **prompt/brief/next 三个「下一步」来源不同源**，且 brief 的 auto 段是旧状态（repo 里 brief 在 12:34 之后才被另一 track 重渲染成 fix/P3，并新增「被阻时 blocked[]」硬规则）。

---

## 6. `HIPBLAS_STATUS_ALLOC_FAILED` 根因

**事件**
- 12:21:16，`python3 -I skill/scripts/opcheck.py correctness --contract … --adapter e2e_adapter --shape pub-4096 --variants impl-kpack`（agent 12:19 新建的 e2e 门）报：
```
File ".../e2e_adapter.py", line 28, in reference
    return C.reference(*inp, params=params)
File ".../op-moe-layer-l1/_common.py", line 82, in reference
    p = torch.softmax(xf @ gate_w.float().t(), dim=-1)
RuntimeError: CUDA error: HIPBLAS_STATUS_ALLOC_FAILED when calling `hipblasCreate(handle)`
```
- 12:21:28 同一命令 41s 后重跑 → `PASS impl-kpack max_abs=3.125e-02 / cosine=0.9999944`；pub-2048 在 12:20:45 就已 PASS。

**判定：环境瞬时故障，不是 P3/P4 引入，也不是内存问题**
1. **自愈**：同命令同参数 41s 后 PASS，无任何代码改动。
2. **现场空闲**：失败前后 `hy-smi` 全 8 卡 HCU=0%/VRAM=0%/23°C（12:21:21），`/tmp/gpu_watch.log` 12:20:45、12:21:25 均全 0% —— 不是「显存被别的进程占满」。host RAM total 1506GB / available 1383GB（12:5x 复核）—— 不是 host 内存。
3. **错误位置**：`hipblasCreate(handle)` 发生在 reference 的**第一次 matmul**（`x.float() @ gate_w.float().t()`，输出仅 `[4096,8]`，分配量 <20MB），不是大张量分配失败，符合「HIP 句柄/workspace 初始化瞬时失败」特征。
4. **代码未变**：失败点 `_common.py:82` 自 2026-12-05 11:20 未改；65/66 副本 `_common.py` sha256 相同（`67d08c99…`）；`scripts/opcheck.py` 三 attempt sha256 相同（`a5e51ffe…`）。P3（拆分）只动 `engine/loop_*`，本调用链是 agent 直跑 `scripts/opcheck.py`，不经引擎；P4 改的是门禁/perf/next，未触碰 reference/opcheck。
5. **唯一性**：grep 全部 `/home/*/.claude/projects/` transcript，该错误只出现于 attempt-66 的 3 行（同一事件 content+toolUseResult 重复）；64/65 无。
6. **可疑诱因（未证实）**：同进程 preceding `Successfully preprocessed all matching files.`（tilelang JIT 预热）与 torch HIP 上下文初始化在短时间内连续发生；在 ROCm 上 `hipblasCreate` 偶发 workspace 分配失败是已知噪声类型。若复现，再查驱动/ROCm 版本，而非改代码。

**影响**：损失约 40s + 1 次重试；**与 0 记录无因果关系**。建议：`opcheck correctness` 的 reference 首调用加一次重试/warmup，并把该错误登记为「已知环境噪声」（不影响判定，自动重试）。

---

## 7. 与 attempt-64 / 65 对比：本轮哪一步变差

| 指标 | attempt-64（v1） | attempt-65（P3 回归） | **attempt-66（v2 基线）** | 变化要点 |
|---|---|---|---|---|
| wall / turns | 2015.3s / 34 | 1030.4s / 84 | **1133.0s / 91** | 时长接近 65，turn 更多 |
| 引擎 HEAD | d777ba6 | 8377a64 | **a181bab** | P4-A/B/C + P5 |
| 首次 run | ≈288.9s（T+4.6min） | **68.7s**（官方） | **501.7s**（官方；transcript 507.4s） | **+630%**（最明显的变差） |
| 本轮记录 | 14 | 4 | **0** | 归零 |
| `bench_std.json` | 有（CALIBRATION_ONLY） | 有（claimable） | **无** | 归零 |
| `accuracy.ok` | true | true | **null** | 无交付物 |
| hook 拦截（transcript） | 4（masked×2 + perf_evidence×2） | 1（masked） | **5**（masked×2 + run_target×2 + perf_evidence×1） | 新增 run_target 拦截 |
| `impl-kpack` 的 purpose（启动时） | performance（agent 08:37 改成 calibration + 5 次 `OPS_GATE_PERF_EVIDENCE=off`） | **calibration（继承 64 的未提交工作树改动）** | **performance（干净 HEAD；P4-B 已封 calibration 交付）** | **本轮最关键的退化** |
| 首次「代码写」 | 08:30（impl-kpack4，真优化候选） | 无（只重测 champion） | 234.5s（e2e_adapter，管理 shim） | 仍无优化代码 |

**变差的三步（按因果顺序）**

1. **`next` 首动作从「直接 run」变成「fix 管理动作」**：64/65 的 next 直接让跑冠军（或 impl-kpack4），65 在 68.7s 内就开跑；66 因 P4-C/P5 把「冠军 PENDING_E2E 缺 e2e 契约」前置成 fix，agent 花了 8 分钟补契约 → time_to_first_run 501.7s。这本身是「做对了管理动作」，但把 GPU 唯一的干净窗口（12:14–12:30）耗尽。
2. **候选状态回退 + P4-B 封死转正**：64/65 能跑冠军，靠的是 64 号 agent 08:37 在**未提交工作树**里把 `impl-kpack` purpose 改成 calibration，65 启动时恰好继承（`meta.skill_version.dirty_files` 含 candidates.yaml）；66 启动时工作树已干净（committed purpose=performance），且 10:44 的 P4-B 对 calibration 的 `report/e2e/promote` 硬拒 → 冠军 e2e 转正**从「可绕」变成「结构不可达」**。同时 hook run_target 在 66 用绝对路径时开始生效（65 用相对路径 + cwd 漂移 → `_resolve_card` 拼出不存在的路径 → candidates 读失败 → force/champion 都 None → **门 fail-open 放行**）。同一个 `run impl-kpack`，65 放行、66 拦。
3. **GPU 窗口被自家并行任务吃掉**：65 全程干净窗口；66 前 16min 干净但被管理动作耗掉，唯一测量（12:30:09）被本会话其它 track 的 pytest/PMC（W2 全量、P3-A char、DELSTAGE pmc_kernel_driver）打到 8 卡 100%（§1）→ preflight 拒测。

**附带恶化项**：`archaeology_thoughts` 6→33（+450%，因为在脑内反推 next/门语义，且 blocked[] 不含 hook 门）；`engine_read_ratio` 反而从 0.1765→0.0111（它没去读 engine 源码，是「缺少机器可读阻塞信息」而非「读太多」）；brief 的「⚡第一件事」仍是旧状态（implement/P0），与 next（fix/P3）冲突；masked_stderr 因 per-cwd marker 触发 2 次；`blocked_resolution` 5 次拦截中 4 次到下一次 run 中位 203.9s（≈14/19 分钟）。

---

## 8. 三条最高杠杆修复

### 8-1（P0）run 目标规则「单一真源」+ 冠军转正白名单 + hook 解析 bug

**问题**：同一件事（这个 tag 能不能 run）现在有三套判据/文案：引擎 `precheck`（loop_run_gates.py:64）、引擎 `_champion_remeasure_problem`（:320）+ `escalation.gate_problems`（:2042）、hook `run_target_problems`（scripts/opgate_checks.py:230）。三套已在 attempt-66 互相矛盾（hook 指 sealed 方向、hook 说语言门会拒而引擎豁免冠军、`next` 推荐 hook 必拒的 cmd）。

**改法**
1. 把「强制 HIP / 冠军重测 / 方向已封」三条判定**收口到引擎**（复用 `escalation.required_language` + `_language_exempt` + `loop_gates.budget_problems` + `_champion_remeasure_problem`），新增 `engine/run_target.py::problems(card, tag, args)` 单一实现；hook 侧 `run_target_problems` 改为 import 该函数（保留 `--help`/管道解析防御），删掉重复正则逻辑。
2. `next` / `status` 的 blocked[] 必须包含上述三类的 rule_id（`gate.language` / `gate.champion_remeasure` / `gate.direction_sealed`）；`next` 不得再产出「自己会被拒」的 cmd（`plan/plans/champion.py:30` 的 `plan_deliver(champion_e2e)` 先查 `problems()`，非空则改给可执行替代或直接 blocked）。
3. 给冠军 `PENDING_E2E` 转正新增**受限用途**（如 `purpose: promotion`，只允许 `--e2e`，不允许 report/best/claimable）：`_champion_remeasure_problem` 放行、`purpose_policy.delivery_denied`（:337）只对 ablation/calibration 拒、hook 规则②同步放行；这样 `next` 的 cmd 才真正可达。或者最小改：`_champion_remeasure_problem` 已支持 `--force`，让 hook 规则②在「命令带 `--force` 且 tag==champion」时放行（不推荐——仍留人工绕门面）。
4. 修 hook 三个解析 bug（一并）：`_loop_run_tag` 在 `|`/`;`/`&`/`>`/`--help` 处停止（opgate_checks.py:149）；`_candidate_segment` 改**精确匹配**，不得 startswith（:204，66 里 `impl-hip` 被 `impl-hip-gemm1-lds` 命中；65 里 `impl-kpack` 被 `impl-kpack4` 命中 → 影响语言/purpose 判定）；`_resolve_card` 解析命令里的 `cd <dir> &&` 前缀、并对相对 `-C` 做存在性校验（:187；65 的 fail-open 根因）。
5. **验收**：用 attempt-66 的卡跑 `next --json` → `v2.execution.blocked` 含 `gate.run_target`/`gate.champion_remeasure`；`run impl-kpack --e2e`（promotion 用途）不被 hook/engine 拦并能走到 ab.py；`run --help` 与 `run foo 2>&1` 不再触发 run_target；`run impl-hip-native` 被 run_target 正确以「方向已封」拒（与引擎 budget 同因）。

**文件**：`Plugins/ops/hooks/ops_gate.py:1197`、`scripts/opgate_checks.py:149/187/204/230`、`Plugins/ops/engine/loop_run_gates.py:64/320`、`Plugins/ops/engine/escalation.py:1946/2042`、`Plugins/ops/engine/purpose_policy.py:75-79/337`、`Plugins/ops/engine/plan/plans/champion.py:30`、`Plugins/ops/engine/loop_views.py:1016`（blocked[] 扩项）。

### 8-2（P0）GPU 独占/等待窗口：别让测量窗口被自家 track 吃掉

**问题**：attempt-66 的 0 记录有 1/3 直接来自 GPU 抢占，而抢占者是**同会话并行 track**（W2 pytest 全量 / P3-A char / DELSTAGE pmc_kernel_driver），不是外部用户；harness 的 per-card lock（launch.py:1360）只对 harness 生效，其它 track 不认。

**改法（二选一或并做）**
1. **全局 GPU lease**：所有会碰 GPU 的 WorkBuddy 任务（pytest 的 GPU 用例、pmc_kernel_driver、characterization、attempt）统一 `flock /tmp/opbench-gpu-card{N}.lock`（或单一 `/workspace/.gpu-lease`）；runbook 的「起跑前 HCU<10% 连续 2 次」只覆盖起跑，不覆盖「agent 20 分钟后才测量」，必须由 lease 覆盖**整个 attempt 生命周期**。
2. **引擎 preflight 支持等待**：`ab.py` 在「没有干净卡」时支持 `--wait-clean <sec>`（默认 120s，每 10s 重采），超时才 rc=2；并把「等待中」写进 meta，不污染五元组。当前 attempt-66 的唯一测量被 12:30:47–12:34:07 的 4 分钟抢占打断，只要等 ~3 分钟就能拿到 calibration 记录（虽然仍不能交付）。
3. 附：attempt 与 pytest 高峰错峰（本轮 P3-A/W2 的 pytest 就在 12:28–12:34 起跑）。验收：`/tmp/gpu_watch.log` 在 attempt 测量窗口内无其它 track 100% 占用；preflight 在抢占时不再「立即 0 记录」。

**文件**：`toolkit-opbench/harness/launch.py:1360`、`toolkit-opbench/harness/bench/hw/dcu.py`（gpu_lock/pick_device）、`Plugins/ops/skills/op-moe-layer-l1/bench/ab.py`（preflight）、`Plugins/ops/engine/loop_run_gates.py:372`（`--skip-preflight` 语义）。

### 8-3（P1）卡状态可持久化 + brief/next 单源 + 首跑时间门

**问题**：attempt-65 唯一的成功来源（4 records + bench_std）依赖 64 号 agent 在**未提交工作树**留下的 `purpose: calibration`；66 启动时工作树干净 → 状态回退 → 全盘皆输。同时 brief 的「⚡ 本轮第一件事」与 next 冲突，time_to_first_run 68.7→501.7s。

**改法**
1. **卡资产/候选修改必须持久化**：把 agent 对 `candidates.yaml`（purpose/exempt_reason/cost_account）、`contract.yaml`、卡内新脚本（`e2e_adapter.py` 之类）的修改纳入 persist/sediment 白名单；或 launch 时强制「工作树 clean 或显式 overlay 清单」，禁止依赖脏工作树继承。66 的 persist `written` 全 0，导致本轮唯一真实增量（e2e 门 + adapter）下一轮丢失。
2. **brief/next 单源**：`knowledge/brief.md` 的 auto faststart 必须由**同一次 `next` 计划**渲染（或在 launch 时校验一致）；66 副本 brief=`implement/impl-hip-gemm1-lds/P0` vs next=`fix/impl-kpack/P3`，agent 必须额外花一次 `next` 才发现矛盾。
3. **首跑时间门**：`time_to_first_run_s` 作为 launch 验收指标（65=68.7s，66=501.7s）；`next` 的首动作不应是纯管理动作——把「fix/contract 补齐」做成**启动前 harness 侧自动模板**（或卡 bootstrap 时一次性生成 e2e 契约），让 agent 的第一分钟就在优化路径上。
4. 附：`status/next` 的「记录 N 条」必须区分**本轮 .artifacts 账本** vs **卡历史共享账本**（66 显示 380 条历史，agent 误读为「上一轮也没进展」）；`next` 的「机器读 blocked[]」承诺（hook 文案）必须随 8-1 兑现。

**文件**：`Plugins/ops/engine/persist/*`、`toolkit-opbench/harness/launch.py`（overlay/clean 检查）、`scripts/brief.py`、`Plugins/ops/engine/plan/decisions.py:61`、`Plugins/ops/engine/loop_views.py`（records 来源标注）、`docs/design/V2-WIRING-PLAN.md`（W1/W3 接线时带上 run_target 单一真源）。

---

## 9. 其它修复点清单（P1/P2，带文件:行；行号以 attempt-66 副本 a181bab 为准）

| # | 问题 | 证据 | 建议 | 优先级 |
|---|---|---|---|---|
| 1 | `_loop_run_tag` 不识别 shell 分隔/`--help`，`run --help 2>&1` 被解析成 tag=`2>&1` → 误拦 | §3-R6；opgate_checks.py:149-171 | 在 `\|`/`;`/`&`/`>`/`--help` 处停止；`--help` 直接 `return []` | P0（并入 8-1） |
| 2 | `_candidate_segment` 用 startswith 前缀匹配 | 66 的 `impl-hip` 命中 `impl-hip-gemm1-lds` 段（language=hip）→ 规则①放行；65 的 `impl-kpack` 命中 `impl-kpack4`（purpose=ablation） | 精确匹配 `- id: <tag>`/`variant: <tag>` | P0（并入 8-1） |
| 3 | `_resolve_card` 相对 `-C` 按 hook cwd 拼接、不校验存在性 → 门 fail-open | 65 `cd attempt-65 && ... -C skill/...`（cwd 曾漂到卡目录）→ 拼出不存在路径 → `force/champion=None` → 放行；66 用绝对路径才生效 | 解析命令里的 `cd`；`Path.exists()` 失败则用 `_find_card_dir` 回退 | P0（并入 8-1） |
| 4 | hook 早退硬门不写 `runs/ops-gate.jsonl` | 66 5 次拦截日志只记 2 条（D2/D5）；D1/D3/D4 无记录（ops_gate.py:1895-2070 早 return） | 每个 BLOCK 分支统一 `_log()`（含 rule_id） | P1 |
| 5 | masked_stderr / repeat_run / read_loop 的 marker 按 cwd 存放 → cwd 漂移导致重复/漏触发 | D1 与 D4 同一条规则被拦 2 次（attempt-66/.claude 与卡目录/.claude 各一份 marker）；`ops_run_counts.json` 也分裂在两处 | marker 存 `$CLAUDE_PROJECT_DIR` 或 attempt 根（稳定单一根） | P1 |
| 6 | `_repeat_run_gate` 按「整条命令 sha」计数，agent 换 cwd/加参数即清零 → 6 次 run 一次没提醒 | ops_gate.py:851-898；`.claude/ops_run_counts.json` 两处各 1~3 条 | 改为按 `tag` 计数（同 tag 第 3 次拦） | P2 |
| 7 | `_read_loop_gate` 计数把含 `loop.py`/`git `/`>`/`rm`/`cp`/`mv` 的读全部排除 | 66 实际 73 次读，只计 18，阈值 25 未达 → 8 分钟空转无提醒 | 只排除真正的写/引擎执行（`loop.py ... (run|record|...)`），不排除 `2>&1`/`>` 临时文件 | P2 |
| 8 | perf_evidence 文案占位为空 | `被拒时看  的 blocked[]`（perf_evidence.py:534） | 填 `next --json` 或 tag | P2 |
| 9 | hook run_target 文案「会被语言门拒」与引擎漂移（引擎 `_language_exempt` 豁免冠军） | escalation.py:1946 vs opgate_checks.py:261 | 与引擎同源（并入 8-1） | P0（并入 8-1） |
| 10 | hook 指定的 HIP 目标被引擎方向预算封死（两门无交集） | launch log `[direction] 跳过已封方向…` vs D2/D5 文案 | 同源后自然消失；另需 `next`/brief 不再推荐 sealed 方向 | P0（并入 8-1） |
| 11 | `next` 的 cmd 会是自己 run-time 门必拒的命令 | row354/378 vs D2 | `plan_*` 出 cmd 前先跑 `problems()`（并入 8-1） | P0（并入 8-1） |
| 12 | persist 不写回卡资产（`e2e_adapter.py`/`contract.yaml`） | launch log 627-700 `written` 全 0；readback `added 0` | 白名单或 overlay（8-3） | P1 |
| 13 | design_metrics `records` fallback 到历史账本 → `records=514` 假 PASS | /tmp/att66-vs-65.md；`records_claimable.records` 4→514 | 用 attempt `.artifacts` 增量；fallback 时标 `records_source` | P1 |
| 14 | design_metrics `rule_id_coverage=0` 解析 bug | 5 条拒绝全含 `[gate.*]`，脚本只认 `rule_id=` | 正则接受 `[gate.xxx]` / JSON `"rule_id"` | P1 |
| 15 | `next` 把 380 条历史记录与「本轮 0 条」混在一句 | row56「记录 380 条（可 claim 55）」；row586 `.artifacts` 空 | 分开显示「本轮 / 卡历史」 | P2 |
| 16 | 报告/实际口径不一致的小 bug：agent 报告 pub-4096 champion 写 0.26072（best_known 的 impl-fastmath）而 prompt/baseline 是 0.25984 | report.md §1；prompt.txt:20 | 卡数据单源（并入 8-3 的「brief/next 单源」思路） | P2 |

---

## 10. 证据索引（可复现）

**attempt-66**（容器 `qwen38-yuebin-dflash2`）
- 目录：`/workspace/claude-session/runs/arm-C/moe-layer-l1-opt/attempt-66/`
- meta：`meta.json`（wall/turns/status/accuracy/artifacts/skill_version=a181bab）
- prompt / 报告：`prompt.txt`、`report.md`
- transcript：`/home/opb_c/.claude/projects/-workspace-claude-session-runs-arm-C-moe-layer-l1-opt-attempt-66/7e27c3fc-2f14-4afe-8ed9-62415f3303bd.jsonl`（682 行；本文所有 row 号）
- MCP 日志：`/home/opb_c/.cache/claude-cli-nodejs/…-attempt-66/mcp-logs-ops-toolbox/2026-12-06T04-15-22-266Z.jsonl`
- 门日志：`attempt-66/skill/runs/ops-gate.jsonl`（历史+本轮；本轮只 2 条 rc=2）
- marker：`attempt-66/.claude/{ops_masked_warn,ops_read_calls=18,ops_wrote_once,ops_run_counts.json}`；`attempt-66/skill/Plugins/ops/skills/op-moe-layer-l1/.claude/{ops_masked_warn,ops_run_counts.json,ops_wrote_once}`
- launch 日志：`/workspace/claude-session/logs/armC-att66_1206_1214.log`（含 `[direction] 跳过已封方向…`、persist `written` 全 0）
- GPU：`/tmp/gpu_watch.log`（12:14–12:39 逐 40s）
- 指标：`/tmp/m66.json|md`、`/tmp/att66-vs-65.json|md`
- 监控报告：`/workspace/claude-session/reports/attempt-66-subagent.md`、`attempt-66-runbook.md`

**attempt-64 / 65（对比）**
- 归档 transcript：`/tmp/opbench-archive/20261206_095220-transcripts/opb_c/…attempt-64/9673d52b-*.jsonl`；`/tmp/opbench-archive/20261206_121452-transcripts/opb_c/…attempt-65/0c9d82c6-*.jsonl`
- 目录：`…/attempt-64/`、`…/attempt-65/`（含 `.artifacts/C/*/runs/loop/20261206.jsonl` 14/4 条、`results/bench_std.json`）
- 门分析：`/workspace/tookit-skills/updates/handoff/ATTEMPT-64-GATE-ANALYSIS.md`
- 监控报告：`/workspace/claude-session/reports/attempt-65-subagent.md`

**代码（attempt-66 副本，`attempt-66/skill/`）**
- `Plugins/ops/hooks/ops_gate.py`：`_masked_stderr_gate`:994、`_repeat_run_gate`:851、`_read_loop_gate`:692、`run_target` 调用:1197、`_perf_evidence_gate`:1780、`_with_rule_id`:1606、`main` 门序:1895-2070
- `scripts/opgate_checks.py`：`tokens_of`:60、`_loop_run_tag`:149、`_resolve_card`:187、`_candidate_segment`:204、`run_target_problems`:230
- `Plugins/ops/engine/loop_run_gates.py`：`precheck`:64（P4-B 交付硬拒:113-155）、`_champion_remeasure_problem` 调用:320、`--skip-preflight`:372
- `Plugins/ops/engine/purpose_policy.py`：`DELIVERY_ARGS`:75、`CALIBRATION_DENIED_ARGS`:79、`delivery_block_reason`:300、`delivery_denied`:337
- `Plugins/ops/engine/escalation.py`：`required_language`:1787、`_language_exempt`:1946、`gate_problems`:2042、语言轴:2117-2136
- `Plugins/ops/engine/perf_evidence.py`：`DIRECTION_EVIDENCE`:57、`isa_status`:261、`check`:478、`block_message`:507（:534 占位 bug）
- `Plugins/ops/engine/loop_views.py`：`_gate_blockers`:1016（blocked[] 只补 4 类）
- `Plugins/ops/engine/plan/plans/champion.py`：`plan_deliver(champion_e2e)`:30
- 卡：`Plugins/ops/skills/op-moe-layer-l1/{contract.yaml, candidates.yaml, _common.py, kernels/moe_ops.cpp(27 行 stub), knowledge/brief.md}`
- 注入上下文：`attempt-66/CLAUDE.md`（179 行「直接抄它给的命令」；22 行 `cat brief`）

---

## 11. 一句话结论

**attempt-66 的 0 记录不是「agent 不努力」**：唯一可 claim 的冠军 e2e 转正在 a181bab 上被 `next`（推荐）→ hook `gate.run_target`（拒）→ 引擎 `_champion_remeasure_problem`（拒）/ P4-B（封 calibration 交付）四层夹死；hook 指定的 HIP 替代目标又被引擎方向预算封死、且无产物可采 ISA；唯一活路（calibration `impl-hip`）恰好落在自家并行 track 造成的 GPU 100% 窗口 → preflight 拒测。**修复优先级：run 目标规则单一真源 + 冠军转正白名单（含 hook 3 个解析 bug）> GPU 独占/等待窗口 > 卡状态持久化 + brief/next 单源 + 首跑时间门**。
