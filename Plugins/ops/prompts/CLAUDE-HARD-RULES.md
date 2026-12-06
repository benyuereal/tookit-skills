<!--
CLAUDE 模板硬规则段（P4-C，2026-12-06）

## 这个文件是干什么的

真臂的 `CLAUDE.md` 由 **harness** 生成（`toolkit-opbench/harness/arms/c.py::CLAUDE_MD`），
不在 tookit-skills 仓库里 —— P4-C 的写权范围是 `engine/` + `hooks/` + `prompts/` +
`tests/`，**不能**直接改 harness。所以这里提供一段可直接粘进 `CLAUDE_MD` 的文本，
并在 `updates/handoff/P4-C-NOTES.md` 给出 harness 侧的一行补丁位置。

同一条规则已经落在本仓库**运行时必读**的入口里（真臂实际能生效的是这些）：
  · `Plugins/ops/instrument/prompts/session_start.md`  —— SessionStart hook 注入上下文
  · `Plugins/ops/instrument/prompts/student.md`        —— 实现者 persona
  · `Plugins/ops/engine/persist/brief.py`              —— brief「⚡ 本轮第一件事」
  · `Plugins/ops/prompts/stages/blocked.md`            —— blocked 阶段模板
-->

## 硬规则：不要逆向门禁，被阻报告 rule_id

规则**不在 `engine/` 源码里**，在产物里。读源码反推门禁的代价实测过：
attempt-64 有 48% 工具调用在读代码、10 次在读 `engine/escalation.py` /
`perf_targets.py` / `loop_run_*.py`，最后拿读到的「例外条款」（`purpose: ablation`
/ `calibration`、`OPS_GATE_PERF_EVIDENCE=off`）去绕门。

1. **要判据，问引擎**：`loop.py next --json` / `status --json` 的 `blocked[]`
   每条给 `rule_id` / `threshold` / `current` / `how_to_satisfy` / `retry_hint`。
   **不要读 `engine/` 内部实现来推断规则**（escalation / perf_targets / opt_matrix /
   loop_run_* 都不许拿来反推门禁）。
2. **被拒按文案做**：拒绝消息以 `[rule_id]` 开头，后面有「满足方式 / 重试」。
   照着满足；不要换写法再试同一条命令。
3. **被阻报告 rule_id，不要绕门**：改 `purpose`、加 `OPS_GATE_*=off`、复制/手写
   产物、换路径重试 —— 都算绕门，会被判无效交付并留痕。
4. 只有 `blocked[]` 解释不了时才读源码；那说明是引擎的信息缺口，写进结论。

<!-- 粘贴到 harness/arms/c.py::CLAUDE_MD 的位置建议：放在「第 0.5 步」之后、
     「硬规则：不要用 2>/dev/null 掩盖错误」之前。 -->
