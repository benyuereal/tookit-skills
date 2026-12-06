# FIX10：GPU 争用快速拒测 + retry_hint（分支 `wip/fix10-gpu-wait`）

> 基线：`main` b6f61b7（本地 `/workspace/tookit-skills`）。独立 clone `/workspace/fix10`，
> 分支 `wip/fix10-gpu-wait`。**只改 engine + tests + 本文件**；不动 harness、不跑 GPU/真臂。
> 作者：FIX10 轨（子代理 fix10）；任务：task-110。

## 0. 一句话

`loop.py run` 在**量之前**先检查 GPU 窗口：被占（HCU>20%，或上次 ab 前置检查 rc=2 的
窗口标记）→ 立即返回 2，打印 `rule_id=gpu.busy` / `retry_hint`（含 `sleep`/`hy-smi`
复采命令）/ `retry_after_s`；**不起 bench、不写账本、不计方向 refute**；安静窗口
自动放行。`next --json` / `status --json` 的 `blocked[]` 与 stage 任务卡同步显示
`gpu.busy` +「等 GPU 窗口」。

## 1. 证据（diag66 / attempt-66 R4，2026-12-06）

- `updates/handoff/ATTEMPT-66-DIAGNOSIS.md` §1/§3-R4：12:30:09 `run impl-hip` 落在
  12:30:47–12:34:07 的自家并行 track 抢占窗口（W2 pytest 全量 / P3-A char /
  DELSTAGE pmc），12:30:44 ab.py 前置检查输出
  `[preflight] 卡状态：✗ 没有干净卡（HCU0=100.0%）` → `A/B 失败(rc=2)，没有记录`。
- agent 拿到的是「0 记录 + 一句 rc=2」：没有 rule_id、没有等待/采样命令、没有
  重试间隔；它只能再 `hy-smi` 看 100%，然后收尾（19 分钟里最后 4 分钟都在收尾）。
  这是「窗口被占」被当成「测量失败」——下次还会原样再撞一次。

## 2. 检查点盘点（任务第 1 步）

| 位置 | 现状 | 结论 |
|---|---|---|
| `engine/floor.py` | 782 行，只有 roofline/地板计算，无运行时 GPU 检查 | 不是窗口检查点 |
| `engine/paired.py::_busy` | 采样 1 次 HCU≥20% 拒跑 + `--allow-busy` | 已有，但只覆盖 paired；补齐 rule_id/retry_hint/标记（见 §3） |
| `engine/loop_run_measure.py::measure` | 测**前**采 3 次、测后采 2 次 HCU，但只用于五元组 `window.contention`；**采样完照样起 bench** | **主检查点**：把「采样→判定→拒测」前移到 `repeat_measure` 之前 |
| 卡内 `bench/ab.py` 前置（`scripts/bench_preflight.py` → `scripts/gpu_guard.py`） | 默认开，HCU>10% 不干净即 rc=2（attempt-66 的拒绝来源） | 在**起了 bench 子进程之后**才发现，约 12s（设备绑定检查最贵）；只能做事后归因 |
| `hooks/ops_gate.py`（`run_target`/gate N） | 拦「run 目标」规则（强制 HIP/冠军重测），**没有 GPU 窗口检查** | 不加采样：hook 缺目标卡上下文，每次 Bash 都调 hy-smi 会加延迟/误拦；且它是 PreToolUse，拿不到「引擎挑的卡」。窗口检查归引擎，hook 侧不动 |

## 3. 改动

### 3.1 新模块 `Plugins/ops/engine/gpu_window.py`（唯一判定源）

- 阈值单源：引擎阈值 `CONTENTION_PCT=20`（与 `engine/caliber.py` 同源，运行时读）；
  ab 前置检查阈值 `PREFLIGHT_PCT=10`（与 `scripts/gpu_guard.py::MAX_UTIL` 同源，运行时读）。
  **不是两套数**：`test_thresholds_are_single_source` 断言相等。
- `judge(card, device, samples=…)` 三层判定（读不到一律 fail-open，不把环境问题当窗口）：
  1. 即时采样 max >20% → busy；
  2. `retry_after_s`（默认 60s，`OPS_GPU_RETRY_AFTER_S` 可覆盖）内的窗口标记：上次
     ab 前置检查 rc=2 且采样 >10% → 现在 10%~20% 也按「会再 rc=2」快速拒测；
     本次采样 ≤10%（安静窗口）→ **自动放行并清标记**；
  3. 无证据 → 放行。
- `rule_id=gpu.busy`；`retry_hint` 含 `sleep N` + `hy-smi` 复采命令 +「连续 3 次 ≤20%」；
  `retry_after_s` 进文案与 `blocked[]`。
- 窗口标记 `.artifacts/<arm>/<card>_<run>/runs/loop/_gpu_window.json`（原子写，随账本归档；
  **status/next 只读标记、不现场采样** —— 否则对外输出随机器负载变化，char 快照/几十个
  断言都会 flaky；这是有意的取舍）。

### 3.2 测量主路 `engine/loop_run_measure.py::measure`（任务第 2 步）

在 `repeat_measure` **之前**插入窗口判定：

- busy → 写标记、打印「未启动 bench / 未写账本 / 不计方向 refute / retry_after_s」、
  `--json` 下给带 `rule_id` 的 stderr 契约行；返回 **2**。
  → 没有 `runs/loop/*.jsonl`、没有 `bench_std`、没有收据；`evaluate/finalize`
  （`_bump_direction_refutes` 的唯一入口）根本不会被调用。
- 安静窗口 → 正常测量；上次标记自动清除。
- **显式 `--skip-preflight` 的卡**（原有语义：跳过前置检查、数字不可进 atlas）→
  不快速拒测，只打一行 caveat（行为不变；`test_workflow_chain` 的 GPU 用例依赖它）。
- A/B 失败归因（`repeat_measure` 新增可选 `fail_hook(rc)`，默认 None = 旧行为）：
  rc=2 且测量前后采样 >10% → 认定窗口脏：写标记 + `gpu.busy` 提示；
  采样干净 → 明说「不是窗口问题，看 [preflight] 输出（设备绑定/构建产物/参数）」，
  **不写标记**（不误拦）。

### 3.3 agent 可见（任务第 3 步）

- `next --json` / `status --json` 的 `blocked[]`：窗口标记新鲜且下一步要测量时，给
  `gpu.busy` 五字段（rule_id/threshold/current/how_to_satisfy/retry_hint，`current`
  带剩余等待秒数），并**排在最前**（人读只显示前 4 条）。
- stage 任务卡（`engine/stage_prompt.py`）：用**既有占位符** `verify/missing/block_reason`
  注入「⚠ 等 GPU 窗口（gpu.busy）」——不新增模板占位符，**没标记时输出与 v1 逐字节一致**。
- `plan/blocked.py` 规则目录补 `gpu.busy`（五字段文案与代码同源）+ 归类模式。
- `engine/paired.py`：HCU≥20% 拒跑时补 `rule_id=gpu.busy`、`retry_hint`、`retry_after_s`
  并写窗口标记（与 run 同语义，不另立文案）。

## 4. 测试

新增 `Plugins/ops/tests/test_gpu_window.py`（23 条，离线、不碰 hy-smi/GPU）：

- 阈值单源（20↔caliber、10↔gpu_guard::MAX_UTIL）；
- 高 HCU 拒 / 低 HCU 放行 / 读不到 fail-open / 20% 边界 / env 覆盖 retry_after_s；
- 标记往返、过期、preflight dirty 的 10%~20% 拒测、安静窗口自动放行并清标记；
- `measure` 拒测：`repeat_measure` 0 次调用、无 `runs/loop/*.jsonl`、无 `_ab.json`、
  候选文件逐字节不变、标记落盘；
- `measure` 放行；`--skip-preflight` 显式覆盖；ab rc=2 脏窗口写标记 / 干净窗口不误拦；
- `repeat_measure.fail_hook` 收到 rc 且不改变失败返回；
- `cmd_run` 快速拒测后 `evaluate/finalize` 0 次调用（= 不计 refute 的结构证明）；
- `next --json` / `status` `blocked[]` 含 `gpu.busy` 且排第一；任务卡 hint；无标记时
  任务卡无 `gpu.busy` 噪音。

## 5. 验证（容器，不跑真臂）

- 新增用例：`python3 -m pytest Plugins/ops/tests/test_gpu_window.py -q` →
  **23 passed**。
- 相关回归（loop/json/p4c/v2/stage/render/dirty/caliber/workflow_chain/hooks）→
  301 passed / **1 failed**，唯一红 `test_p4c_blocked.py::test_status_json_blocked_snapshot`
  是 **base 存量环境红**（FIX8-NOTES §3 已记录：`status.blocked` 的 pmc/isa 索引顺序
  在干净 main 上同样复现，与 FIX10 无关；本次无标记时 blocked[] 不加任何东西）。
- CLI 端到端（真卡副本只读 + 注入窗口标记）：
  - `status --json` blocked 末尾/首位出现 `gpu.busy`，`current` =「HCU 采样 [100, 100, 99]%
    （阈值 20%）；建议再等 36s 后复采」；
  - `next --json` action=implement 且 blocked 首位 `gpu.busy`，retry_hint 含
    `sleep 60`/`hy-smi`。
- 容器全量：见 §7（跑完回填 before/after）。

## 6. 不做的 / 风险

- **不加 hook 采样**（见 §2 表格）：成本/上下文/误拦都划不来；hook 的 `gate.run_target`
  是目标规则，不是窗口检查。
- **不自动等待**（任务要求「快速拒测」而非阻塞等待）：`retry_after_s` 给 agent 自己
  `sleep`；引擎不做 wait-clean 轮询（会长时间占住引擎进程）。
- **status/next 不现场采样**（只读标记）：保证对外输出可复现（char 快照/断言不 flaky）；
  首次「从没撞过」的忙碌窗口，agent 的第一次 `run` 会拿到完整提示并落标记，随后
  next/status/任务卡立刻可见。
- `--skip-preflight` 保留旧覆盖语义：agent 仍可强制测，但数字不可进 atlas（原有闸）
  且会打 caveat。若要把「窗口 busy 的快速拒测」做成不可绕，需连同 `--skip-preflight`
  语义一起改（涉及 atlas 口径），不在本轨范围。
- `probe` 子命令（探索数字、不可 claim）未接快速拒测：它不写账本、不参与结论；
  如需要可复用 `gpu_window.judge`（一行）。

## 7. 全量 before/after

同一容器、同一命令：`python3 -m pytest Plugins/ops/tests Plugins/ops/hooks -q
--continue-on-collection-errors`。

- **before（干净 main b6f61b7 的独立 clone `/workspace/fix10-base`）**：
  `16 failed, 2088 passed, 9 skipped, 2 xfailed, 2 errors in 923.10s`。
  16 红全部是 **base 存量红**（与本轨改动无关，已逐条在 base clone 复现）：
  `test_characterization` 6 条（W1 的 `next --json.v2` 影子块早于快照存在 ——
  base clone 同样 6 红）、`test_p4c_blocked::test_status_json_blocked_snapshot`
  （pmc/isa 索引顺序，FIX8-NOTES §3 已记录）、其余
  `test_baseline_ref / test_depth_rules / test_evidence / test_ingest_check /
  test_purpose_exemption / test_scheduler_shadow(2) / test_stage_registry /
  test_code_map` 为环境/卡数据存量红；2 个 collection error
  （`test_design_consistency` / `test_evidence_producers`：test 文件 import 顺序导致
  `tools` 解析到 `scripts/tools`，base clone 同样复现）。
- **after（本分支 `/workspace/fix10`，见分支 HEAD）**：
  `16 failed, 2111 passed, 9 skipped, 2 xfailed, 2 errors in 931.53s`
  → passed 2088 → 2111（+23 = 新增 `test_gpu_window.py` 全部用例），
  红数/错误数与 before 完全一致；`diff` 两份 FAILED 列表 → **SAME-FAILURES（0 新红）**。
  按本轨改动范围做的相关回归（loop/json/p4c/v2/stage/render/dirty/caliber/
  workflow_chain/hooks，301 passed）只有同样的 base 存量红 1 条
  （`test_p4c_blocked::test_status_json_blocked_snapshot`）。
