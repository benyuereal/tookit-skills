# P1 验收报告（2026-12-06）

> 范围：P1-A ~ P1-E 五轨（13 commits，HEAD f929470，已 push origin/main）。
> 设计：`docs/design/2026-12-06-pipeline-blackboard-design.md`；P0 验收：`docs/design/P0-ACCEPTANCE.md`。
> 原则：全部为**影子/新增/低风险修复**，未切运行时主路径；回滚开关 `OPS_BB=0` / `OPS_GATE_LAYER`。

## 1. 一句话结论

P1 达成：**StopPolicy/Blackboard 影子可对账、常量口径单源、bench_std/accuracy 口径修复、静默 except 有审计与护栏、gates 分层方案就位**；
全量测试 **1553 passed / 7 skipped / 0 failed（9:16）**；attempt-63 真臂正在验证交付物口径（结果另附）。

## 2. 指标

| 指标 | P0 后 | P1 后 |
|---|---|---|
| 全量测试 | 1461 passed / 7 skipped / 8:48 | **1553 passed / 7 skipped / 0 failed / 9:16**（+92，P1 新增 34+17+16+5+20 条） |
| tests collected | 1468 | 1560 |
| P1 新增模块/文档 | — | `pipeline/stop_policy.py`、`pipeline/shadow.py`、`engine/constants.py`、`test_bench_std_contract.py`、`SILENT-EXCEPT-AUDIT.md`、`GATES-LAYERING.md` 等 |
| 代码质量 | 强 except 未治理 | 74 处审计（B16 修复 13 / C10 待 P2 / D48 带 noqa）；护栏 5 绿 |
| 常量 | CU/BW/VGPR 多源 | 单源 `constants.py`；engine/scripts 无重复定义与裸 1730/196608 |
| 交付物口径 | impl 路径不可解析、非 ACCEPTED 数字入 bench_std | impl 按 attempt 根 + path_base；`is_claimable_decision` 撤下非 ACCEPTED（改名 `.rejected.json`）；attempt-62 副本 accuracy.ok=true |

## 3. 五轨交付

| 轨 | commit | 关键证据 |
|---|---|---|
| P1-A StopPolicy 单源 | `272d682` | 34 条测试；影子对账真卡 4 处旧判停全 stop=False，新策略同判 + run_engine_first/change_language/next_candidate；**0 冲突**；已知差异：预算耗尽时新策略判停、旧 Stop 钩子会拦停（接入前协调） |
| P1-B Blackboard 影子 | `ec77f60` | moe match10/explained8；flash 12/6；**unexplained=0/ok=True**；17 tests + 141 相关；12 项字段缺口（binding 枚举、denominator rank-3、next_action/stop 注入、ActionKind、CandidateState.refutes、账本摘要、budget、ISA 新鲜度、StageSpec 注册表、候选 level） |
| P1-C bench_std/accuracy | `22ca6b9` `ca03815` | impl 路径 + finalize_bench_std（ACCEPTED*/CALIBRATION_ONLY 可 claim）；20 tests；attempt-62 只读 accuracy.ok=true（cos 0.999994） |
| P1-D 常量单源 | `f2fca25` | `engine/constants.py`（CU/WAVE、VGPR 196608/65536、LDS 64KB、带宽 1870/1692/1680/1730，来源注明）；16 tests；四消费方迁移 brief/status/stage/nextstep/escalation/strategy |
| P1-E 静默 except + gates | `b406074` `f331443` `78ec6cd` `c2f0c5f` `49b2ea3` | 74 处审计（A0/B16/C10/D48）；13 处 B 加 warn；`GATES-LAYERING.md`（safety4/evidence3/stage4/退役3 + M0-M4 shim + parity 判据） |

## 4. attempt-63（P1-C 后端到端验证，arm60 执行）

- 状态：进行中（截至 03:31 0 记录，起步/采集/实现阶段；budget 2400s）
- 验收点：`accuracy.ok=true`、impl 路径可解析、bench_std 仅 claimable 数字、ISA 门 0 误拦（v_mmac）且 SIMT 仍拦、`runs/isa` 新 `.ISA`
- 结果将追加到本文件 §4 或 `attempt-63-subagent.md`

## 5. 残留 / P2 backlog

1. **接入（P2 第一步）**：P1-B 12 项字段缺口 → Blackboard 枚举单源 + loop 注入 plan（`OPS_BB=1` 影子日志）→ status 双渲染 → stage 注册表。
2. **P2 停判**：P1-A 预算耗尽差异需先协调 ops_stop/harness 语义，再按 ①ops_stop→②perf_targets→③escalation→④budget 接入；`OPS_GATE_LAYER` 回滚。
3. **P2 fail-closed**：P1-E C 类 10 处（isa_status/preflight/账本分母）改 fail-closed，需真臂 A/B。
4. **P2 模型层**：`op-roofline` 4 个模型仍自写 CU/带宽（P1-D 剩余）。
5. **P3**：拆 loop/nextstep/persist、skills 合并、删旧门/旧渲染、体积（runs 27M/.git 71M）。
6. **交付可信**：attempt-63 若再暴露口径问题，优先修（P1-C 已覆盖两个主因）。

## 6. 回滚

- `OPS_BB=0` 回旧 brief/status 渲染；`OPS_GATE_LAYER` 逐层回退；P1-A/B/D 纯新增模块可直接停用；P1-C/P1-E 修复可单 commit revert。
