# P2-C：C 类静默 `except` fail-closed（opt-in）交接

- 任务：task-45（P1-E 审计 `docs/design/SILENT-EXCEPT-AUDIT.md` §6 的 C 类 10 处）
- 分支：`main`；批 1 commit `ec09ab8`，批 2 见本文末
- 结论：**C 类 10/10 已接 `OPS_FAILCLOSED` 开关（默认关 = 旧行为）**；新增 29 条用例；相关测试全绿

## 1. 开关契约（全轨统一）

| 环境变量 | 行为 |
|---|---|
| 未设 / `0` / `off` / 空 | **旧行为逐字节不变**：不打印、不改返回值、不改判据（真臂不回归） |
| `OPS_FAILCLOSED=1` / `true` / `yes` / `on` | 显式 stderr `[FAILCLOSED] <位置>: <原因>`；证据链断/自检不可信的点改变返回（见下表） |

6 个文件各自内联同一个 6 行 `_failclosed_warn()`（`FAILCLOSED_ENV="OPS_FAILCLOSED"`）；
值集合与实现由 `tests/test_failclosed_optin.py::test_flag_value_semantics` 统一断言。
（未新增 engine 模块：本轨 write scope 只含既有文件；后续可收敛到 `engine/constants.py` 或独立
`engine/failclosed.py`，需评审 scope。）

## 2. C 类 10 处清单与处理（# = 审计文档 §4.1 行号）

| # | 位置 | 原静默行为 | `OPS_FAILCLOSED=1` 时 | 语义变化 |
|---|---|---|---|---|
| 37 | `perf_evidence.isa_status` | sidecar 扫描异常 → 静默退回 mtime 旧路径（可能把旧 ISA 当新证据） | stderr 告警 + **返回 `ok=False`**（不退回 mtime） | 证据门 fail-closed（仅开关开） |
| 30 | `nextstep.preflight` | 纪律门自检函数抛错 → 跳过该项，自检仍报「通过」 | stderr 告警 + **记 problem**（`preflight.ok=False`，`next` 推 fix） | 仅 `next` 自检结论（不碰 run 门禁） |
| 31 | `nextstep._real_hip_candidates` | mismatch 检查异常 → 当作「没有 mismatch」放行假声明 | stderr 告警 + **该候选不再算「已交付 HIP」** | 仅方向指引（不碰 run 的声明门） |
| 6 | `deliverable._impl_from_variant_runner` | 反射取不到 runner → 静默跳过变体 | stderr 告警（逐变体 + 整体失败各一条） | **不改**（仍跳过 / 仍返回 None,None） |
| 7 | `escalation._utilization` | `utilizations()` 失败 → 静默留空（升级判据少一维） | stderr 告警 | **不改**（字段仍 None） |
| 8 | `escalation._bottleneck` | 物理天花板判定失败 → 静默按「未触顶」继续 | stderr 告警 | **不改**（仍按未触顶） |
| 26 | `loop._bump_direction_refutes` | yaml 重解析/增量校验失败 → 静默跳过该方向回写 | stderr 告警（带方向名） | **不改**（仍跳过回写） |
| 38 | `perf_targets._leb_bw_from_ledger` | `import loop` 失败 → 静默少一条账本目录候选（分母来源缺失） | stderr 告警 | **不改**（仍退回卡内 `runs/loop`） |
| 40 | `perf_targets._ledger_best_us` | 同 #38（账本 best 缺失） | stderr 告警 | **不改**（仍退回卡内 `runs/loop`） |
| 43 | `perf_targets.gate` | achieved_tf 账本同步失败 → 静默仍用旧值放行（数字口径过期） | stderr 告警 | **不改**（判据仍用旧值） |

**为什么后 7 处只告警**：这些点的返回值直接进晋升/判停/交付语义（task-45 明确「不改判停/交付
语义、不动态改阈值」）。要让它们真 fail-closed 必须改判据本身（例如分母缺失时 `verdict=unknown`
而不是旧值），属评审级改动 → 本轨只做可见性，建议列 P3。

## 3. 改动文件（显式路径提交）

```
Plugins/ops/engine/perf_evidence.py   #37 + helper
Plugins/ops/engine/nextstep.py        #30 #31 + helper
Plugins/ops/engine/deliverable.py     #6 + helper
Plugins/ops/engine/escalation.py      #7 #8 + helper
Plugins/ops/engine/loop.py            #26 + helper
Plugins/ops/engine/perf_targets.py    #38 #40 #43 + helper
Plugins/ops/tests/test_failclosed_optin.py（新，29 passed）
updates/handoff/P2-C-NOTES.md（本文件）
```

未动：`hooks/ops_gate.py`、`Plugins/ops/pipeline/*`、`op-roofline/models/*`、P2-A/B/D 文件、判停阈值。

## 4. 测试

- 新文件：`Plugins/ops/tests/test_failclosed_optin.py` → **29 passed**（每条 C 类 1 开 + 1 关；开关值语义；无 GPU/子进程）
- 相关回归（实测全绿）：
  - `test_perf_evidence.py test_nextstep*.py test_silent_except_policy.py` → 121 passed
  - `test_escalation.py test_perf_targets.py test_bench_std_contract.py test_silent_except_policy.py tests/test_roofline_consistency.py` → 93 passed
  - `test_loop.py test_loop_uniqueness.py test_read_loop_gate.py test_closed_loop.py` → 30 passed
- `test_silent_except_policy.py` 不回归：本次把 10 处 `except Exception: pass/continue` 改成带
  告警的多语句 handler，静默计数只会下降（基线 56 是上限，不要求相等）。

## 5. 风险

1. **默认关 = 零风险，但也是零收益**：不设 `OPS_FAILCLOSED` 时行为与改前逐字节一致（测试已断言
   不打印、返回值不变）。需显式开才生效。
2. **isa_status 开→拒可能拦死真臂**：只有「sidecar 扫描本身抛异常」才拒，正常路径（无 sidecar/
   sidecar 正常）不受影响；但真臂若出现坏 sidecar（坏 JSON 的 `_load` 返回 None 不抛，安全），
   建议先 dry-run 观察再默认开。
3. **preflight/#31 开→`next` 指引变化**：自检不可信时会更早推 `fix`/换语言动作，可能多一轮；
   但只影响建议、不影响 `run` 门禁与判停。
4. **后 7 处 fail-open 仍在**：开关开也只是「可见」，不改变判据；不要把 `OPS_FAILCLOSED=1`
   当成这些点的安全保证。
5. **helper 内联 6 份**：ENV 名/值集合靠测试守卫（`test_flag_value_semantics` 遍历 6 模块），
   但后续若要改语义（如新增值），需同步 6 处；建议 P3 收敛单源。

## 6. 默认开启建议（何时把 `OPS_FAILCLOSED=1` 变成默认）

**不建议现在默认开；分三步：**

1. **下一轮真臂以 `OPS_FAILCLOSED=1` 显式跑**（不改默认）：收集 stderr 里 `[FAILCLOSED]` 的行数与
   位置分布。判据：只出现可解释项（如无 sidecar 的旧卡触发 #38/#40），且 `#37/#30/#31` 触发次数
   为 0 或每次都能解释 → 进入第 2 步；
2. **把 `#37/#30/#31` 的默认值翻成 on**（这 3 处已改变返回语义且只影响证据/自检/指引）；
   同时把 7 处 warning-only 保持 opt-in，观察两轮真臂；
3. **7 处要默认 fail-closed 必须改判据**（分母缺失→`unknown`/拒绝 stop；升级判据缺维→显式
   `unknown` 而不是「未触顶」），属 P3 评审项，建议在 `docs/design/SILENT-EXCEPT-AUDIT.md` 更新后
   统一开，而不是仅靠环境变量。

**回滚**：不设 `OPS_FAILCLOSED` 即回旧行为；无需 revert 代码。
