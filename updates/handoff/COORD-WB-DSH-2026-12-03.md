# 协作分工（WB ↔ DSH）2026-12-03 23:05

> 目的：两条线同时改同一个仓库，先划边界，避免互相覆盖。

## WB 在做（已完成/在做的文件，DSH 请勿同时改）
- `Plugins/ops/engine/loop.py` 的 `cmd_status` 里「工具」三行（commit 9036b4b + 后续）
- `Plugins/ops/hooks/ops_gate.py` 的 `_tool_gate` / `_mcp_seen`（commit 41623cb）

## DSH 在做（WB 不碰）
- 工作流后半段：`nextstep.py` / `brief.py` / `persist.py` / 卡目录 `candidates.yaml methods:`
- behavioral_probe 判据与 v3 报告
- 起臂/批量/对照实验

## 共享约定
- `loop.py` 若 DSH 必须改，先在本文件登记，再改；改完 commit message 里带 [DSH]。
- 每次提交前 `git pull --rebase`（若配置了远端）。
- 判据/门槛变更必须单独 commit + 重跑历史回填。

## 已确认的实测事实（两边都按这个走）
- tool search 默认开，但 MCP 工具**直接可见**（ENABLE_TOOL_SEARCH 开/关无差别）
- 只列「可用工具」→ 0 次调用；把工具写进「下一步命令」旁边 → 真臂出现调用（attempt-15：MCP=2）
- 工具调用的下一步目标：参数正确 + 输出被 report 引用
