# P1-D（常量单源 + 四消费方迁移）交接 · 2026-12-06

**状态：完成（单源 + 5 处迁移 + 同源断言测试）。** 不改判停阈值语义（StopPolicy 仍归 P1-A）、
不碰 hooks、不动 `runs/`/attempt。

## 1. 单一来源（新文件）

`Plugins/ops/engine/constants.py` —— 硬件/分母常量的**唯一 Python 入口**。

| 取值 | 权威源（文件即单源） | 消费方 |
|---|---|---|
| `CU_COUNT=64` / `WAVE_SIZE` / `VGPR_PER_CU` / `LDS_BUDGET=65536` | `skills/op-roofline/constants.yaml::compute.*` | `scripts/results_schema.py`、`scripts/efficiency.py` |
| `VGPR_BUDGET=196608`（768-VGPR 模式）/ `VGPR_BUDGET_NON_768=65536` / `VGPR_PER_THREAD_768=768` | `skills/op-hip-compile/inspect_so.py::VGPR_BUDGET`（唯一校准来源） | 同上 |
| `BW_PEAK_BY_MODE` 四档：read_only **1870** / write_only **1692** / rw_1to1 **1680** / rw_2to1 **1730** | `op-atlas/bw-ladder.yaml::layers.2_*`（与 constants.yaml `stream_read_peak` 同步） | `bw_peak_gbs(mode)` / `bw_mode_for_rw(r,w)` / `bw_peak_for_rw(r,w)` |

- 值**不复制**：import 时读 YAML/校准文件；只有权威源不可读时才用同文件内的
  `_FALLBACK`（仍只有一份字面量，`available()` 会标 False 并在报告里注明）。
- 历史值显式登记、禁止再引用：`1965`（纯读旧读法，2026-11-26 起作废→1870）、
  `262144`（elementwise.py 把 CU 数乘进寄存器堆的错误推导，**不是** VGPR 预算）。
- `CU_COUNT`/`1730`/`196608` 在 `engine/` + `scripts/` 里**不再有第二处定义**；
  测试用 tokenize 扫代码字面量（注释/docstring 的历史说明豁免）。

## 2. 迁移点（全部改为 `perf_targets.roofline_view()`，ADR-001）

| # | 位置 | 旧行为 | 现在 |
|---|---|---|---|
| ① | `scripts/brief.py` ③f 可及率/差距 | P0-A 已迁移 | 本次只加**同源断言**（`tests/test_roofline_consistency.py` 已有，P1-D 测试再锁消费方） |
| ② | `nextstep._route_eval_hint`（A4 路线分流门；status stage 块的数据源） | 直读 `roofline.json` 的 achieved/achievable/gap | `_route_perf_view(card)`；view=unknown → **不回落**旧字段（needed=False）。触发条件保留卡片契约：roofline 声明了 `gap` 才启用 A4（否则 `test_perf_stop_gate` 的「链齐+达标/未达标」行为会变，P1-D 不改判停语义） |
| ③ | `escalation._bottleneck` → `_utilization` | 自己除 `achieved_tf/achievable_tf` | `achieved_ratio`=view.util；`compute_util` 同源（view 不可得才退回 opt_matrix） |
| ④ | `strategy.detect` 的 `performance.util`（persist faststart 顶部 `util=` 渲染它） | 直读 roofline 字段、旧 schema 回退 | 只从 view 取；`performance.source="perf_targets.roofline_view"` |
| ⑤ | `stage_prompt.build_fields` 的 `gap` / `achieve_ratio` | 从 `plan.detail.route_eval`（旧口径）取 | 直接读 view；route_eval 仅旧结构兜底 |
| ⑥ | `loop.cmd_status` 的「性能目标」行 | 已是 `evaluate()`→view（P0-A） | 本次加 status 同源断言（41.9% 而不是旧 25.6%） |
| ⑦ | `scripts/results_schema.py` / `scripts/efficiency.py` 的 CU/LDS/VGPR 预算默认值 | 各自写死 64/65536/196608/40 | import `engine/constants.py` |

> ②③④⑤⑦ 超出 task-39 的 `writeScopes` 字段（该字段只列了 6 个路径），但都是
> task-39 正文点名的迁移点；核对过 P1-A/B/C/E 的 write scope 与当时工作树，均未占用
> 这些文件（P1-E 在 escalation/nextstep/loop 的「宽异常加 stderr 警告」改动已先合入，
> 本轨对 fresh 版本重放补丁，未覆盖其改动）。

## 3. 测试

- 新增 `Plugins/ops/tests/test_constants_single_source.py`（14 条）：
  - 值与 YAML/校准工具一致（CU/LDS/四档带宽/196608）；`262144`/`1965` 不得当预算/档位；
  - `engine/`+`scripts/` 无常量二次定义（正则）+ 无裸字面量 `1730`/`196608`/`262144`
    （tokenize，仅 `floor.py::_fake_ladder` 的 selftest 假数据 allowlist 且写明理由）；
  - 消费方默认参数 == constants；
  - 同源断言：同一张「roofline.json 存量 `achieved_tf=54.73` + roofline_inputs 同范围
    `measured_us`」的病卡上，view=41.9%；strategy/escalation/nextstep/stage_prompt/
    status/`persist faststart` 全部 == 41.9%（没有一处 25.6%）；view 判不了时
    route hint 不回落旧字段。
- 实测（2026-12-06，容器内）：
  - `test_constants_single_source.py` **16 passed**；
  - `test_roofline_consistency.py` + perf/strategy/escalation/level_routing/required_actions **101 passed**；
  - `test_nextstep*.py` + `test_perf_stop_gate.py` + plan/claim/stop/record 门 **114 passed**；
  - brief/loop/workflow/persist/perf_evidence/roofline_sync/model/**peak_constant** **全部绿**；
  - `scripts/results_schema.py --selftest` PASS、`scripts/efficiency.py --selftest` PASS（9 项）。

## 4. 剩余未迁移点 / 风险（交给后续收口）

1. **`skills/op-roofline/models/*.py` 仍各自写死 `CU_COUNT=64` / `PEAK_BW_GBS`（4 个模型）**：
   属 skills 层（非 engine/scripts），本轨未动，避免改模型输出口径（需 A 轨一致性断言兜底）。
   建议 P2：模型统一从 `op-roofline/constants.yaml` 读（`sparse_mla`/`mqa_logits` 已是这样，
   `attention_decode`/`elementwise`/`matmul`/`reduce_lastdim` 未迁）。
   `elementwise.py:50` 的 `VGPR_PER_CU=262144` 是**错误推导**，必须按 `constants.VGPR_BUDGET`
   （196608，768 模式）或 65536（非 768）改，别当预算用。
2. **`auto-iteration/cases/*/bench.py` 的 1680/1730 分母、`op-hip-compile/inspect_so.py` 的
   196608** 仍是各自模块内的值（前者是案例脚本、后者是校准工具本身就是「权威源」）。
   engine/scripts 的新代码禁止再引用；案例脚本要迁，走各自的卡 scope。
3. **`UTIL_CEILING` 0.95/0.96、`TOLERANCE_PCT` 2.0/5.0**（P0-E 审计同条风险）不在本轨 scope
   （属模型/判停阈值语义，P1-A 的 StopPolicy 收口）。
4. **`bw_util`（带宽利用率）尚未单源**：`escalation` 仍走 `opt_matrix.utilizations()` 读
   roofline 的 `bw_gbs/peak_bw_gbs`；`constants.bw_peak_gbs()` 已可用，但 roofline 的
   `peak_bw_gbs` 是卡内推算值（分母选择属 A 轨冻结范围），本轨不替换。
5. **并发**：P1-E 同时在改 `loop.py`/`nextstep.py`/`escalation.py` 的宽异常处理；本轨基于
   其已合入版本重放补丁（未覆盖），后续若有人整文件回写这些文件，需重跑
   `test_constants_single_source.py` 验证同源断言仍绿。
