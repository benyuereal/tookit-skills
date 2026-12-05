# P3 集成分支验证记录（离线，待容器复验）

- 分支：`wip/p3-integration`（HEAD `a74706d`），基于 `origin/main` `d777ba6`
- 合并：`wip/p3-persist`(`9aa93ca`) + `wip/p3-loop`(`da626fd`) + `wip/p3-nextstep`(`064073c`)
- 合并结果：**3 次 merge 全部无冲突**（三支文件不重叠）
- 相对 main：45 files changed, +16262 −13543

## 行数/结构（集成后）

| 文件 | 行数 | 新模块 |
|---|---|---|
| `engine/loop.py` | **1472**（原 7257） | `engine/loop_*.py` 8 个（output/ledger/gates/base/impl/promote/views/actions） |
| `engine/nextstep.py` | **766**（原 5225） | `engine/plan/` 15 文件（common/state/preflight/route/roofline/tasks/actions/text/context/decisions/plans/*） |
| `engine/persist.py` | **124**（原 2888） | `engine/persist/` 9 文件（io/steps_basic/candidates/champion/base/brief/readback/attempt + \_\_init\_\_） |

`cmd_run`（979 行）本轮**未动**，139/140 原函数逐字节 IDENTICAL（P3.3-WIP 证明）。

## 本地验证（集成后）

1. **逐文件 rc 对照（24 个关键测试文件，独立进程）**
   - 集成分支 vs main：**24/24 rc 完全相同（0 diff）**
   - 平台性失败两支一致：`test_loop.py`/`test_nextstep*.py`/`test_route_wiring.py`/`test_plan_cmd_contract.py` rc=134（macOS torch/tvm `Abort trap: 6`，容器无此问题）；`test_required_actions.py`/`test_scheduler_shadow.py` rc=1（本地缺卡/DTK 环境），main 同状态；
   - 其余 15 文件 rc=0。
2. **单进程全量**本地不可用：torch/tvm 原生扩展在本机互斥导致 `Abort trap: 6`（P3-A 已记录）；**不能据此验收**。
3. `test_characterization.py` 本地全 skip（无 `/opt/dtk`）——**必须容器生成/比对 25 条**。

## 待容器复验（task-58）

1. `pytest -q` 全量：期望 **1697 passed / 7 skipped / 0 failed**；
2. `test_characterization.py` 25 条快照逐字节对照 `origin/main` 上生成的快照（先在 main 生成并 commit）；
3. 1 轮真臂 A/B（同卡同 seed）：工具覆盖/误拦率/性能不降；persist writeback 真跑；
4. 全绿后再 `git merge --ff-only wip/p3-integration` 合 main，保留分支审计。

## 回滚

- 未合 main；删除分支即可。合并后如有问题 `git revert -m 1 <merge-commit>`。
