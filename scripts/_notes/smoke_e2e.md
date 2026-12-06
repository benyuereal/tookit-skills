# smoke_e2e - module notes (verbatim from scripts/smoke_e2e.py module docstring)

端到端冒烟：一条命令从候选走到「计分器看得见」。

## 为什么需要它（DISPATCH-14 §3）

2026-11-30 一天里同一类错犯了 4 次：**每一层各自正确，接起来断**。
  · iterate 会写 ledger 了 —— 但写进 workspace 副本，计分器读主仓；
  · 卡注册了 competitor —— 但 tolerance 从没生成，claim 仍 FAIL；
  · 补了候选 —— 但 direction 没挂到 directions 段，run 直接 rc=2。
每次都是「grep 到函数存在」就算过，从没人验过**一整条链**。

本脚本只做一件事：把六步串起来跑一遍，任何一步断就 rc=1 并指名断在哪。

    python3 -I scripts/smoke_e2e.py --card Plugins/ops/skills/op-moe-gating-curated         --tag skillhub-baseline [--workspace <ws>] [--fake]

`--fake`：用 `--agent-cmd true` 跑（不调模型，只验管道）。
