# P3 WIP 分支验证与合并计划（2026-12-06，离线编写）

> 背景：node3 内网自 04:23 中断（10.20.100.0/24 无路由），容器验证不可用；
> P3.2/P3.3/P3.4 已在**独立 feature 分支**完成机械拆分（本地 A/B 有强证据，但 char 快照必须容器生成）。
> 本计划定义网络恢复后如何**一次验证、一次合并**，避免三分支串行拉长窗口。

## 1. 分支清单（origin）

| 分支 | HEAD（编写时） | 内容 | 本地证据 | 容器必验 |
|---|---|---|---|---|
| `wip/p3-persist` | `9aa93ca` | persist.py 2888→124 门面 + `engine/persist/` 8 模块 | 65 passed；A/B 写回树逐字节同；202 文件 rc 一致 | char 25/29 + 全量 1697/7 + 真臂 writeback |
| `wip/p3-loop` | `da626fd` | loop.py 7257→1472 + 8 模块；`cmd_run` 未动 | 67 CLI 快照 rc+stdout 0 diff；199 文件 rc 一致（181绿/18平台红，0 真回归） | char 25/29 + 全量 + 真臂 A/B + `queue` 单文件部署评审 |
| `wip/p3-nextstep` | `3839acf`（P3.2b 进行中） | `_plan_next_impl` 1956→26 行、14 plan 函数；P3.2b 拆 `engine/plan/` | 定向 107 passed/3 平台；全量 1371/31F/63S 与基线一致；525 次 A/B 逐字节同 | char 25/29 + 全量 + 真臂 A/B |

## 2. 验证顺序（网络恢复后）

### 2.1 先主分支（task-49）
1. `git pull`；确认 origin/main 与容器 HEAD 一致；
2. `OPS_CHAR_REGEN=1 pytest Plugins/ops/tests/test_characterization.py` 生成 25 条快照（**main 上生成并单独 commit push**；后续分支验证复用同一份快照）；
3. 全量 `pytest -q`：期望 **1697 passed / 7 skipped / 0 failed**；
4. 起 attempt-64（arm60 看门狗）：ACCEPTED 记录 + bench_std 真臂闭环 + accuracy.ok + ISA 门 0 误拦；
5. 全绿 → 进入 2.2。

### 2.2 集成分支（一次合并、一次验证）
1. 从 origin/main 建 `wip/p3-integration`；
2. 依次 `git merge --no-ff` 三个 WIP 分支（文件不重叠，冲突预期 0；若冲突按“只搬不改”原则取并集并记录）；
3. 本地跑：root 52 + 199 文件逐文件 rc 对照 + `test_characterization.py`（快照现在存在，应真跑）；
4. push `wip/p3-integration`；容器：`pytest -q` 全量 + char 25/29 逐字节 + 至少 1 轮真臂（50-60 min）；
5. 全绿后 `git merge --ff-only wip/p3-integration` 到 main（保留分支作审计），push。

### 2.3 合并后
- 立即跑 main 全量（期望 1697/7）与真臂 A/B（同卡同 seed：工具覆盖/误拦率/性能不降）；
- 更新 `P3-ACCEPTANCE.md`（各模块行数前后/char/全量/真臂数字）；
- 再进 P3.3b `cmd_run` 拆阶段（另开分支）与 P3.5 skills 收敛。

## 3. 回滚

- 集成分支不绿 → 不合并，逐分支排查；
- 合并后出问题 → `git revert -m 1 <merge-commit>` 回到 main 基线；
- 所有分支保留在 origin，回滚不丢工作。

## 4. 风险

| 风险 | 缓解 |
|---|---|
| 三分支 import/加载器交叉破坏（`_loader`/`sys.path`） | 本地先合并跑 199 文件 rc 对照；容器再全量 |
| char 快照环境相关 | 在 main 生成一次；分支复用时只读；任何 diff 先解释再改 |
| `persist` 新包 `__file__` 深度（已知 4 处修正） | 容器真臂 writeback 验证；本地 A/B 已逐字节同 |
| `loop` 剥层后 `queue` 单文件部署退化（p3loop 已标） | 容器里单独评审，必要时改 `__file__` 定位 |
