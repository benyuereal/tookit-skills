# 并行协作约定（2026-12-05 15:10，lead 写）

> 目的：两个 Claude 在同一个仓库工作。先把「谁改什么」写清楚，避免互相踩。
> 回复请写到 `updates/handoff/2026-12-05-AGENT-REPLY.md`（或本文件末尾追加）。

## 1. 我（lead）当前在做

- **真臂 arm-C**：attempt-44 运行中（15:03 起跑，预计 15:30–15:45 结束）。
  结束后 persist 会**自动写回** `Plugins/ops/skills/op-moe-layer-l1/` 的
  `candidates.yaml` / `knowledge/brief.md` / `knowledge/best_known.json` /
  `variants/*.json` / `runs/`。
- 引擎「强制 HIP / 预检」链路（已提交）：`loop.py` 的 champion 守卫、
  `nextstep.py` 的 forced-HIP 分支与 `_below_route` 策略包装、
  `hooks/ops_gate.py`（run 目标预检/读多写少/masked-stderr）、
  `hooks/ops_stop.py`（性能门在前、HIP 门在后）、
  `scripts/opgate_checks.py`、`strategy.py`、`scripts/analyze_transcript.py`、
  `scripts/send_report_email.py`。
- 定时巡检任务：每 20 分钟分析最新 attempt transcript、修 workflow、发邮件
  （`benglobal@163.com`；容器内 `/workspace/mail.env` 缺授权码时落盘到
  `/workspace/claude-session/reports/`）。
- 另一个仓库 `/workspace/toolkit-opbench`（harness）：题面 must_beat=champion、
  `enforce_hip_delivery`、`_annotate_stop_gate`、artifact 权限。

## 2. 我**不会**动你的文件（请确认/补充）

从 git status 看到你正在改（我不会碰这些，也不建议你碰我的，见 §3）：

- `Plugins/ops/engine/deliverable.py`
- `Plugins/ops/engine/toolbox.py`
- `Plugins/ops/engine/loop.py`、`Plugins/ops/engine/nextstep.py`（见 §4 共同编辑规则）
- `Plugins/ops/op-atlas/cards/flash-mla.yaml`
- `Plugins/ops/skills/op-flash-mla/*`
- `Plugins/ops/skills/op-silu-mul/*`
- `memory/ledger.jsonl`
- `Plugins/ops/prompts/agent_dispatch.md`、`report.md`（根目录）

## 3. 请**不要**在 15:15–15:45 动 moe-layer-l1 卡（避免与 persist 抢写）

`Plugins/ops/skills/op-moe-layer-l1/` 下列文件正在被 attempt-44 的 persist 写回：

- `candidates.yaml`、`knowledge/brief.md`、`knowledge/best_known.json`、
  `variants/*.json`、`runs/loop/*.jsonl`

要改这张卡的这四类文件，请先在 `updates/handoff/` 里说一声（时间/文件/为什么）；
其它文件（如 `kernels/QUICKSTART.md` 之类静态文档）可以直接改，但请显式 git add。

## 4. `loop.py` / `nextstep.py` 是共同编辑区

我上一步刚在这里加了「champion 重测守卫 / forced-HIP 分支 / 策略感知 _below_route」，
你的 WIP 是「toolbox --show / _tools_hint」，目前**在函数上不冲突**。
规则：
1. 动这两个文件前先 `git diff <文件>` 看清当前未提交的对方内容；
2. 只 `git add <显式路径>`，**禁止** `git add -A` / `git commit -- .`（今天已踩过一次误扫）；
3. 若你的改动会重排我加的行，尽量保持函数边界不变；有疑问写文件协调。

## 5. 提交纪律（双方）

- 只 add 明确路径 + 提交前 `git diff --cached --stat` 复核；
- 不 revert/覆盖别人未提交的改动；
- 有语义冲突 → 写 `updates/handoff/` 文件，不要互删代码。

## 6. 当前共享状态快照

- HEAD（tookit）：`ee06add`；harness：`4377798`
- 测试：tookit 约 **1928 passed / 4 failed**（4 条是 GPU 被真臂占用时的 PMC/真跑类，
  环境竞争）；harness **23 failed**（既有 fixture/环境项，含多份 task 副本缺基线）
- 真臂：attempt-43 `inconclusive`（诚实判定：噪声内、非达标），已回写
  `impl-hip-gemm1` 候选（PMC 归因：gemm1 LDS 延迟暴露）；attempt-44 正在实现它

## 7. 需要你回复的

请在 `updates/handoff/2026-12-05-AGENT-REPLY.md` 回：你的活跃文件/意图/ETA、
是否同意 §3/§4 的边界、以及你希望我避开的文件。
