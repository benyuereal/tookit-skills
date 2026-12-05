# P2 验收报告（2026-12-06）

> 范围：P2-A ~ P2-D 四轨（5 commits，HEAD 4c7d458，已 push）；无运行时主路径切换（影子/新增/opt-in）。
> 前置：P0 验收 `P0-ACCEPTANCE.md`、P1 验收 `P1-ACCEPTANCE.md`。
> 原则：全部可回滚（`OPS_BB=0`、`OPS_FAILCLOSED=0`、scheduler/StageSpec 纯函数未接线）。

## 1. 一句话结论

P2 达成：**Blackboard 字段/枚举补齐（unexplained=0）、7 StageSpec + scheduler 影子可对账、C 类 fail-closed 10/10 opt-in、op-roofline 7 模型常量化**；
全量测试 **1668 passed / 7 skipped / 0 failed（9:20）**；attempt-64 正在 GPU 空闲窗口验证交付物闭环。

## 2. 指标

| 指标 | P1 后 | P2 后 |
|---|---|---|
| 全量测试 | 1553 passed / 7 skipped / 0 failed / 9:16 | **1668 passed / 7 skipped / 0 failed / 9:20**（+115） |
| P2 代码改动 | — | 28 files changed / +6341 −217 |
| pipeline 模块 | contracts/blackboard/shadow/stop_policy | + **stage_registry.py / scheduler.py** |
| Blackboard 对账 | P1-B unexplained=0（match 10/12） | **unexplained=0，match 18/16**；视图 48/12/43 行 |
| scheduler 影子 | — | 7 StageSpec；moe/flash：`s5_verify → 未达标 41.9%/31.9% → back_edge S4`；与 plan_next **4 match/2 explained**；task_type 映射 3/3 |
| fail-closed | 审计 10 处 C 类 | **10/10 opt-in 开关**；默认逐字节不变；29 用例；`OPS_FAILCLOSED=1` 打 `[FAILCLOSED]` |
| roofline 模型常量 | engine/scripts 单源 | **op-roofline 7 模型**迁 constants；19 用例（含哨兵变异）；真实卡 36 用例 diff=0（唯一预期差异 by_vgpr 25→19） |

## 3. 各轨交付

| 轨 | commit | 关键证据 |
|---|---|---|
| P2-A 字段/枚举 | `6df9c14` | 12 缺口→10 closed/3 interface；binding 10 值归一、ActionKind 19 值、ArtifactKind 对齐 registry；28 tests；AST 锁 CI |
| P2-B StageSpec/scheduler | `6b536e1` | 7 stage；工具/门/模板单源；scheduler 纯函数；39 tests + 管线 229；影子 back_edge S4 |
| P2-C fail-closed | `ec09ab8` `58168db` | 10/10；#37/#30/#31 开时拒、其余 7 处只告警；29 tests；默认关 |
| P2-D 模型常量化 | `4c7d458` | 7 模型、删 27 处字面量；19 tests；diff=0；elementwise 唯一预期差异 25→19 |

## 4. 残留 / P3 backlog

1. **接线未做**：Blackboard 未接 brief/status/stage（`OPS_BB=1` 影子日志）/ StageSpec 未接 loop —— P3 前置：先真臂跑通影子日志 1–2 轮。
2. P2-A 3 个 interface 字段（与 P2-B 接口约定）；P2-B 2 项 explained diff 需在接线时统一。
3. P2-C 默认关；7 处 warn-only 需先改判据（分母缺失→unknown）再评审默认开；建议真臂 `OPS_FAILCLOSED=1` 取证。
4. P2-D 剩余：279 算力峰值仍在 3 个模型本地（constants.py 未导出，受“不改 engine”约束）→ P3 批量注册。
5. **attempt-64**：GPU 空闲窗口（8 卡 HCU 0%）已启动验证；重点 accuracy.ok/bench_std 只 claimable/ISA 0 误拦/ACCEPTED 记录。
6. P3：拆 loop/nextstep/persist；skills 合并到 ≤3 知识域；删旧渲染/旧门；体积（runs 27M/.git 71M）；P3 前真臂 A/B。

## 5. 回滚

- `OPS_BB=0`（Blackboard 影子日志）/ `OPS_FAILCLOSED=0`（默认）/ scheduler+StageSpec 未接线（删除 pipeline 新文件即可）/ P2-D 单 commit revert。
- 全量测试 1668/0 红为回滚基线。
