# P0 验收报告（2026-12-06）

> 范围：P0-A ~ P0-G 七轨 + ISA 门 P0 修复，全部已 push origin/main（HEAD 45863c9）。
> 设计：`docs/design/2026-12-06-pipeline-blackboard-design.md`；计划：`docs/design/2026-12-06-pipeline-blackboard-design.md` 附录 E。

## 1. 一句话结论

P0 达成：**测试全绿（1468 用例 / 0 失败 / 8:48，legacy 2198→1468 −33%）、harness 454→426 / 0 红、
roofline 口径唯一（41.9% 恢复且可推导）、20 工具单源、仓库少 11M、pipeline/Blackboard 骨架就位**；
运行时行为未切换（全部为新增/修复/清理，P1 才做影子接入），可回滚。

## 2. 验收指标（before → after）

| 指标 | P0 前 | P0 后 | 说明 |
|---|---|---|---|
| tookit 测试 collected | 2198 | **1468**（1461 pass + 7 skip） | legacy −33%；根 tests 已纳入 testpaths |
| tookit 全量 | 有 4–6 条红（并行 WIP 之外） | **0 红**，8:48 | 慢/环境用例标 `slow`/`env`，默认仍跑 |
| harness 测试 | 454 / 23 红 / 52.4s | **426 / 0 红 / 38.9s** | 快速道 32.4s |
| roofline 口径 | achieved/util 三次漂移（89.67→102.49→54.73）/ 多源渲染 | **唯一入口 `roofline_view()`**：achieved 89.67 / achievable 213.9 / ceiling 90 / util 41.9%；断言 achieved≤ceiling≤achievable | brief/status/brief 同源 |
| 工具事实 | toolbox 17 / MCP owners 20 / nextstep 6 类 12 条（三套不一致） | **`tools/registry.py` 20 条单源**；5 消费点自动生成/校验 | `toolbox --show` 20/20 rc=0 |
| 仓库体积 | 152M（.git 56M；非 .git 84M） | **148M**（.git 71M 因新提交；非 .git ≈72M）；文件 4926→4072 | runs/ 27M 与 .git gc 留 P1 |
| 代码质量 | 文档死链门红、20 处未用 import、4 处死代码、_engine 10 份拷贝 | 死链门绿（新增 0）、import 清、死代码删、_engine 10→6 | 报告：`docs/design/CODE-QUALITY-AUDIT.md` |
| ISA 门 | v_mfma 不匹配 gfx938（v_mmac）→ 正确 kernel 永久误拒；旧 ISA；逃生口无效；MCP 落 JSON | v_mmac 可过门（attempt-62 拦截 0 次，attempt-61 为 1 次）；新 `.ISA` 落盘；逃生口生效；MCP 落真实汇编 | 8+2 条测试 |
| 新增骨架 | — | `pipeline/{contracts,blackboard}.py` + schema + 101 tests（纯新增，不接运行时） | P1 影子接入 |

## 3. 七轨交付

| 轨 | commit(s) | 关键证据 |
|---|---|---|
| P0-A 口径 | `ed3788f` | `roofline_view/denominator_policy`；16 tests；ADR-001；真卡 41.9% |
| P0-B 工具单源 | `ce02f02` + `b342bb1` | registry 20 条；5 消费点；47 tests；关联 160 |
| P0-C 体积卫生 | `2ba397d` `b8b886c` `aa221ba` | reference 去重 1.3M；pycache 11M；`.bak` 清零；旧路径 grep=0 |
| P0-D 骨架 | `8bf1bcd` `f9a5d1c` | contracts/blackboard + schema；101 tests；render ≤60 行 |
| P0-E 质量 | `dbdd7f1` `5e22a17` `d2b61a7` `cd00f10` `52796d9` | 9 类问题报告；死链门绿；import/死代码清理 |
| P0-F 测试清理 | `69dc0f6` `b2d6eb3` `cee5446`(扫入) `45863c9` | 归属 3 批；覆盖率 0 变化；全量 0 红 |
| P0-G harness 测试 | `1551d7f` | 23 红→0；454→426；38.9s |
| ISA 门修复 | `fd4a48b` `1401bd1` | v_mmac / 新 ISA / 逃生口 / MCP 真实汇编 |

## 4. 残留问题（进 P1/P2/P3 backlog）

1. **运行时未切换**：brief/status/stage_prompt 仍走旧渲染；Blackboard 只读影子接入 = P1 第一件事。
2. **StopPolicy 未单源**：4 处判停仍在（escalation / perf_targets / ops_stop / harness budget）→ P1。
3. **gates 未分层**：14 门仍集中 `ops_gate`；P1 先做 safety/evidence shim，P2 才并 stage gate。
4. **P0-E top 风险**：`nextstep._plan_next_impl` 1951 行/CC491、常量多源（CU_COUNT/BW_PEAK/VGPR）、67 处静默 except → P1/P3。
5. **arm60 attempt-62 残留**：② bench_std impl 路径口径 ③ REJECTED_ACCURACY 数字入 bench_std ④ PMC 指纹 scripts/* 解析 → P1 先修 ②③（影响交付物可信度）。
6. **P0-A 交接**：4 处待迁消费方（brief/status/stage_prompt 全部走 roofline_view）→ P1 收尾。
7. **体积**：卡内 `runs/` 27M（跨轮状态迁移需改引擎路径）、`.git` 71M（gc/filter-repo）→ P1/P3。
8. **未提交 WIP**：16 个文件（早前并行 agent 的卡/文档 WIP）原样保留，未纳入本次验收。
9. **P0-B 遗留**：loop.py 手写 stage 映射、harness 旧工具名切换 → P1/P2。

## 5. P1 建议开工顺序（约 1–2 天）

1. `stop_policy.py` 单源（阈值+动作矩阵，影子模式：与现有 4 处判停同输入 diff=0）
2. Blackboard 只读影子：brief/status/stage_prompt 双渲染 diff=0（`OPS_BB=0` 可回旧路）
3. 修 arm60 残留 ②③（bench_std impl 路径 / accuracy 数字），再跑 attempt-63 验证
4. P0-A 四消费方迁移 + P0-E 常量多源收口 + 静默 except lint
5. gates 分层 shim（safety/evidence/stage），不动行为

## 6. 回滚

- 所有 P0 改动 = 新增模块 + 修复 + 清理；未改运行时主路径（除 nextstep 回归修复/MCP ISA 修复）。
- 单轨回滚：`git revert <commit>`；Blackboard/pipeline 未接线，删除新目录即可；P0-A/B 有独立测试可先关。
