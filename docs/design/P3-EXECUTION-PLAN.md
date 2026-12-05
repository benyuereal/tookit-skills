# P3 执行计划：拆分 / 收敛 / 删旧（2026-12-06）

> 前置：P0/P1/P2 验收完成（`P0-ACCEPTANCE.md`/`P1-ACCEPTANCE.md`/`P2-ACCEPTANCE.md`），
> HEAD `de9600c`（含 P3-A 离线特征测试网与拆分计划、P3-B skills 收敛方案）。
> 本计划在 node3 内网中断（04:23 EasyConnect 被动登出）期间编写；所有“容器验证”项标记 blocked。
> 原则：**先铺网 → 只搬运不改行为 → 每步 char 快照 + 全量 + 真臂三级验证 → 不可逆删除最后做**。

## 0. 恢复后的第一小时（P3.0，blocked: 内网/容器）

1. 网络恢复 → `git pull` → 确认 origin/main 与容器 HEAD 一致。
2. `OPS_CHAR_REGEN=1 pytest Plugins/ops/tests/test_characterization.py` 生成 25 条快照
   （重点 review silu-mul：rc<0 拒绝冻结保险；torch/tvm 冲突不得快照）。
3. 快照单独 commit → push → 跑全量 `pytest`（期望 **1697 passed / 7 skipped**）。
4. 起 **attempt-64**（arm60 看门狗，≤60s 采样）：验证 ACCEPTED 记录 + bench_std 真臂闭环 +
   accuracy.ok + ISA 门 0 误拦。这是 P2 唯一未验证项。
5. 以上全绿才允许进入 P3.1。

## 1. 阶段与顺序

| 阶段 | 内容 | 文件/产出 | 验收 | 回滚 |
|---|---|---|---|---|
| **P3.1** 特征网固化 | 25 快照入库、`P3-A-NOTES` review、char 测试进 fast lane 之外（全量跑） | `tests/fixtures/char_snapshots/` | 全量绿、快照可重生成 | 删快照目录 |
| **P3.2a** nextstep 纯函数 | `_plan_next_impl` → 12 个 `plan_<task>()`（每类先搬判定、保持返回结构）；调度器 ≤200 行 | `engine/nextstep.py` 减 ~1.7k 行 + 新 `engine/plan/` | 每步 char + `test_required_actions`/`test_route_wiring`/全量 | 单 commit revert |
| **P3.2b** nextstep 模块壳 | 调度器/常量/工具提示分层到 `engine/plan/` 包；`nextstep.py` 只留入口 | `engine/nextstep.py` ≤800 行 | 同上 | 同上 |
| **P3.3a** loop 无副作用层 | 先剥输出契约、账本/atlas、门与主张、base 可信性、视图命令（按 `P3-SPLIT-PLAN.md` §3 顺序） | `engine/loop_*.py` 新模块；`loop.py` 逐步减 | char 25 + 全量 + `loop` 单测 | 每 commit 独立 revert |
| **P3.3b** cmd_run 7 阶段 | 门→测量→记账→交付→归因拆阶段函数，最后才动 `cmd_run` | `loop.py` ≤900 行 | char + 真臂 A/B | 同上 |
| **P3.4** persist 12 step | 按 12 write step 拆包；`verify_readback` 独立 | `engine/persist/` 包；`persist.py` ≤1.2k | persist/回读测试 + 全量 | 同上 |
| **P3.5** skills 收敛执行 | 按 `P3-SKILLS-CONSOLIDATION.md`：文档→引用改→删旧；**不搬卡/不改名** | 26 目录→≤10；md ≤40 | `git grep` 引用 0 断链；全量；卡 bootstrap | 分 3 子阶段各自可回滚 |
| **P3.6** 删旧渲染/旧门 | Blackboard 接线影子→默认后删旧 brief/status/stage_prompt 渲染与退役 3 门 | 见 `GATES-LAYERING.md`/`P1-B-NOTES` | 真臂 A/B（工具覆盖/误拦率/性能不降） | `OPS_BB=0`/`OPS_GATE_LAYER` |
| **P3.7** 体积 | 卡 `runs/`→`state/`（改路径解析）、`.git gc`、reference 去重收尾 | workspace <80M、.git <40M | `du`/`git count-objects` | 路径兼容层保留 1 轮 |

## 2. 拆分红线（每步必须）

1. **char 25 条逐字节不变**（除显式允许的字段；变更须先改快照并单独 commit）。
2. 显式路径提交（`git commit -q -m ... -- <paths>`），禁 `git add -A`；并行 WIP 不夹带。
3. 每步跑：`pytest Plugins/ops/tests/test_characterization.py -q` +
   `pytest <相关模块测试> -q` + 全量 `pytest -q`（0 红）。
4. 拆分期间**拒绝顺手优化**（行为变化与搬运混在一起无法评审）。
5. 真臂 A/B 在 P3.2/P3.3/P3.6 后各一轮：同卡同 seed，比较工具覆盖/误拦率/性能不降。

## 3. 风险

| 风险 | 缓解 |
|---|---|
| char 快照是“环境相关”（路径/时间/GPU） | 生成前归一化 REPO/TMP；rc<0 拒绝冻结；silu-mul torch/tvm 崩溃跳过 |
| harness 硬编码 `op-roofline/constants.yaml`、`verify.py` 按 `skills/*/_common.py` 定位 | P3.5 不搬卡/不改名；引用改先于删除 |
| 拆 `cmd_run` 破坏门顺序/收据 | 先拆无副作用层；`cmd_run` 最后动；A/B 对比门拒绝次数 |
| 并行 WIP（卡/文档） | 只碰 engine/tests/docs；提交显式路径 |
| 网络中断导致验证空窗 | 所有 P3 步骤以“容器全量 + char”为准，本地不作验收依据 |

## 4. 分工建议（P3.2–P3.4 可并行）

- `p3-next:` nextstep 拆函数（P3.2a/2b，单轨、串行）
- `p3-loop:` loop 剥层（P3.3a/3b，单轨、串行）
- `p3-persist:` persist 拆包（P3.4，可与 loop/nextstep 并行，文件不重叠）
- `p3-skills:` skills 收敛执行（P3.5，文档/引用；卡不搬）
- `p3-state:` runs→state 迁移（P3.7，需 engine 路径改动，最后做）

所有轨：先 claim Team 任务 → 显式路径提交 → 每步报告 char/全量数字。
