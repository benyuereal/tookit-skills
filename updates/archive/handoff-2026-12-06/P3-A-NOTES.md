# P3-A 交接：拆分前特征测试网 + 拆分计划

> 轨：P3-A（task-47）· 2026-12-06
> 基线：`tookit-skills` HEAD `227e397`（P2 验收后，origin/main 同点）
> 状态：**离线部分已交付；char 快照待 GPU 容器生成**（VPN/EasyConnect 04:23 被动登出，
> node3 10.20.100.15 从 04:23 起不可达；GitHub origin 可达，故本地 clone 可提交/push）。

## 1. 本次提交内容

| 路径 | 说明 |
|---|---|
| `Plugins/ops/tests/test_characterization.py` | 特征测试网：25 条输出快照 + 4 条结构/环境断言（详见 §2） |
| `Plugins/ops/tests/fixtures/char_snapshots/README.md` | 快照目录说明 + **待容器生成**的补步骤 |
| `docs/design/P3-SPLIT-PLAN.md` | loop / nextstep / persist 拆分边界、顺序、每步 char 子集、验收标准 |

未提交（等容器）：`char_snapshots/*.txt`（25 个快照文件）。

## 2. 特征测试网口径（test_characterization.py）

25 条快照用例：

- **18 条真实卡输出**：moe / flash-mla / silu-mul ×
  - `loop.py status --json`（stdout 是 JSON 契约行）
  - `loop.py status`（人读渲染；`--json` 下这段走 stderr，故单列）
  - `loop.py next --json`、`loop.py queue`、`loop.py toolbox --all`
  - `scripts/brief.py --card <卡> --dry-run` 的关键行（当前最强/可及率/已证伪/优化策略/该往哪走）
- **5 条带账本历史**（moe 卡副本 + 合成 2 条记录）：
  `status --json` / `next --json` / `report --json` / `claim --json` / `claim --tag`
- **2 条 persist 报告**：`persist_attempt(dry_run=True/False)` 全量报告
  （12 个 write step + 读回验证；路径/时间戳归一化），只写 tmp fake repo，不碰真卡。

归一化：本仓根 → `<REPO>`，用例临时根 → `<TMP>`，persist 的 `started_at/finished_at/ISO ts` → `<TS>`；
其余逐字节比较，不做空白折叠/行序排序。

环境门槛：`/opt/dtk` 存在才跑（快照必须在 GPU 开发容器生成，卡依赖 DTK/torch/tilelang/lightop）；
非规范环境整文件声明式 skip；**快照缺失时逐条 skip**（所以"代码先入库、快照随后"不会红）。

验证（本地 macOS 用临时补丁 `CANONICAL_ENV=True` + 本地快照跑过端到端，不是提交内容）：
- `OPS_CHAR_REGEN=1` → 25 条快照全部生成（4 条结构断言 passed，25 skipped）；
- 再跑比对 → **29 passed / 0 failed**；两次独立进程输出一致（确定性已验证）；
- 本地生成快照含本机环境差异（moe preflight 缺 lightop、silu torch/tvm 冲突），
  **已删除、未提交**，符合"不要用本地假快照污染 main"。

## 3. 恢复容器后必须补的步骤（按顺序）

1. `ssh root@10.20.100.15` + `docker exec -i qwen38-yuebin-dflash2 ...` 恢复后，
   先确认容器 `/workspace/tookit-skills` HEAD 是否落后 origin/main（本轨 commit push 之后会领先）；
   `git pull --ff-only`（工作树有 15 个别家 WIP，先确认无冲突，**不要 stash/丢弃它们**）。
2. 在容器里生成快照：
   `cd /workspace/tookit-skills && OPS_CHAR_REGEN=1 python3 -m pytest Plugins/ops/tests/test_characterization.py -q`
   （生成期保险：rc<0 被信号杀死的输出默认拒绝写入；确需记录设 OPS_CHAR_ALLOW_CRASH=1）
3. **逐条 review** `git diff Plugins/ops/tests/fixtures/char_snapshots/`（25 个 .txt）；
   特别检查：silu-mul 的 `status/next` 在容器里是否正常（本地是 torch/tvm ffi 冲突 SIGABRT；
   若容器里也崩，说明该卡 `_common.py` 在规范环境不可 import，需先修卡或用例降级为
   queue/toolbox/brief，并在 handoff 说明——不要冻结崩溃输出当基线）。
4. 快照**单独 commit**（message 标注"P3-A 基线快照"，显式路径），push origin main。
5. 复跑：`python3 -m pytest Plugins/ops/tests/test_characterization.py -q` 必须 25 passed/0 failed；
   再跑全量 `pytest Plugins/ops/tests Plugins/ops/hooks -q`（基线 1668 passed/0 红；
   快照齐全后 = 1668 + 25 条快照 + 4 条结构断言 = **1697 passed / 0 skip**）。
6. 真臂检查：不 kill 任何 harness/claude；本次未启动任何真臂。

## 4. 风险/已知边界

- **快照环境漂移**：换 DTK/torch/tilelang/lightop 版本输出会变 → 只在规范容器 regen；README 已写。
- `runs/` 是 gitignore 的本机账本，复制卡时排除 → 真实卡快照冻结"git 卡数据 + 空账本"这一新臂起点；
  带账本路径由合成 `history_moe__*` 覆盖，不是真实臂历史。
- `cmd_run` 真实测量路径无 GPU 不可测 → 不在此网内，继续由现有 `test_loop*.py` + 后续真臂兜底。
- stderr 不冻结（诊断行/环境噪声），只冻结 stdout+rc；`status --json` 的人读渲染用 `status` 纯文本用例补。
- 拆分期间**不允许**用"刷新快照"提交掩盖行为变化；A/B 方法（worktree / git stash）写在测试
  docstring 与 `docs/design/P3-SPLIT-PLAN.md`。

## 5. 与并行轨/真臂的关系

- 只新增 3 个路径，未改 engine/卡数据/测试；不碰 `Plugins/ops/pipeline/`；工作树 15 个别家 WIP
  文件未动。
- 本轨未启动/未 kill 任何真臂进程；VPN 断开与真臂无关。
- 拆分计划中标注了每步必须保持绿的 char 子集，供 P3 后续执行者直接照表验收。
