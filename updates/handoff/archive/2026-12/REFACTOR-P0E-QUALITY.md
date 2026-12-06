# P0-E（代码质量）交接 · 2026-12-06

**状态：完成。** 报告：[`docs/design/CODE-QUALITY-AUDIT.md`](../../docs/design/CODE-QUALITY-AUDIT.md)
（9 类问题 / P0-P1-P2 / 每条带 file:line、影响、修复成本、风险）。

## 修复 commit（均已 push main）

1. `dbdd7f1` fix(docs): 文档命令死链门恢复绿色（归档冻结 + 修 2 条现行死链 + selftest 第 5 变异）
   - 门禁修前 exit=1 / 59 dead / 35 new → 修后 exit=0 / 新增 0；selftest 5/5 OK。
2. `5e22a17` chore(clean): 删 20 条未用 import（19 文件；scripts/ 与根文件清零）
3. `d2b61a7` chore(dead-code): 删 4 处全仓零引用死代码（ledger.track_spend / strategy.force_hip /
   guard.GuardViolation / roofline_inputs._pattern_from_contract）
4. `cd00f10` refactor(engine): `_engine` 加载器收口到 engine/_loader.py（10→6 份；4 处有测试）
5. （报告 + 本文件）

## 给 P0.5 集成 / 后续的提示

- **P0 残留**：分母/带宽/占用率常量仍多源且冲突（`CU_COUNT=64` 散在 12 文件；
  `BW_PEAK` 1680 vs 1730；`VGPR_PER_CU` 196608 vs 262144；`UTIL_CEILING` 0.95 vs 0.96；
  `TOLERANCE_PCT` 2.0 vs 5.0）——A 轨 ADR-001 冻结的是 `roofline_view()`，模型层常量
  仍在，建议 P1 收口到 `constants.yaml`。E 轨刻意没动（属 A/skills scope）。
- **P1**：`nextstep._plan_next_impl` 1951 行/CC491、`loop.cmd_run` 942/279；67 处
  `except Exception: pass/continue`；`OPBENCH_DEADLINE_TS/BUDGET_S` 在 3 个文件各自解析
  （L4 门刚加，建议收成 1 个 helper）；34 个模块无测试引用（`acceptance_gate.py` 优先）。
- **验证注意**：审计时全量基线子集有 7 个失败来自其他轨 WIP（`test_code_map` 看到
  `scripts/._brief.py` AppleDouble；toolbox 快照；nextstep WIP），与 E 轨 commit 无关，
  集成后请以全量结果为准。
- **未动**：attempt 目录、`runs/`、卡数据、hooks、loop/nextstep/persist/brief/perf_targets/
  toolbox/registry/pipeline。
