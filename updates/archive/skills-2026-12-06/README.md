# skills 文档收敛归档（2026-12-06，C3b）

本目录收的是 **C3b 文档二次收敛**（分支 `wip/clean-skills-docs`）从
`Plugins/ops/skills/` 移出的旧文档。归档 = `git mv`，内容不变；**不是删除**。

| 归档物 | 原位置 | 为什么归档 | 现在去哪读 |
|---|---|---|---|
| `cases/001…011/README.md` | `auto-iteration/cases/<case>/README.md` | 一次性教学案例全文；每案脚本（`bench.py`/`stage_timing.py`/`results/`）仍在原 case 目录可复跑 | 索引 `Plugins/ops/skills/auto-iteration/cases/README.md`（总表+逐案摘要） |
| `cases/knowledge-audit.md` | `auto-iteration/cases/knowledge-audit.md` | 一次性审计快照（2026-11 数据） | 同上索引「附：知识层价值审计」 |
| `op-flash-mla-report.md` | `op-flash-mla/report.md` | `loop.py` 生成的旧报告；数字在 `results/` 与账本 | `op-flash-mla/results/`、`ledger.md` |
| `op-silu-mul-report.md` | `op-silu-mul/report.md` | 同上 | `op-silu-mul/results/`、`ledger.md` |
| `op-moe-gating-curated-report.md` | `op-moe-gating-curated/report.md` | 同上 | 该卡 `results/`、`ledger.md` |
| `op-silu-mul-CALIBRATION.md` | `op-silu-mul/judge/CALIBRATION.md` | 一次性校准记录 | `judge/tolerance.json`、`contract.yaml` |
| `op-flash-mla-MQA-HANDOFF.md` | `op-flash-mla/references/MQA-HANDOFF.md` | 2026-11-13 攻坚交接快照（历史状态，不是现行配方） | `op-flash-mla/SKILL.md`、`op-source-patch/references/engine-recipes.yaml` |
| `op-flash-mla-fp8-kv-direct-read.md` | `op-flash-mla/references/fp8-kv-direct-read.md` | 配方全文；核心已收敛进 `op-flash-mla/SKILL.md §八` | `op-flash-mla/SKILL.md §八` |

> 冻结约定：本目录文档按快照保留，**不再随仓内路径调整**；
> `docs/deadlink-baseline.json` 与 `skill_lint` 的既有死链基线可覆盖这里的失效相对链接。
> 收敛报告：`docs/design/CLEANUP-SKILLS-DOCS.md`。
