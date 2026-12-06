# HARNESS-COMPAT-v2 —— harness ↔ tookit v2 结构兼容性检查（attempt-66 前）

> 作者：R2（review2）｜**只读检查 + 容器内实测**（不跑 GPU、不跑真臂、不改 tookit/harness 代码）
> 结论：**attempt-66 可跑**（结构层 **0 阻断**）。建议上跑前修 **1 个 P0 + 2 个 P1**（见 §4）；
> 不修也能起跑，但 `loop_evidence` 统计会继续失真、agent 会被 CLAUDE.md 的两个死路径浪费几分钟。

## 0. 被测对象与结论速览

| 项 | 值 |
|---|---|
| harness | `/workspace/toolkit-opbench` @ `1551d7f`（`test(cleanup)` 之后，工作树干净） |
| tookit main | `/workspace/tookit-skills` @ `41ca65b`（工作树有并行 WIP：9 改 + 6 未跟踪，**无结构变化**） |
| v2 模拟合并 | `/tmp/v2sim` @ `49dae55` = main + 6 个 v2 分支（`p4-dirty-base`、`p4-next-explain`、`p4-purpose`、`p5-prompts`（含 `p5-task-model`）、`p5-decision`、`p5-executor`）；**未合并 main**，4 文件冲突按 p4-purpose 侧解，仅用于结构验证 |
| harness 单测 | **424 passed / 2 skipped / 42 subtests / 39.74s**（容器内，绿） |
| 兼容探针 | A 结构/staging/加载 39/41（2 个 fail 都是 CLAUDE.md 旧路径，主仓同样复现）；B `run_one(dry_run)` 全流程 PASS；C 逐门 12/12 |
| 阻断项 | **0** |

一句话：v2 的新目录会被 C 臂整仓拷贝，卡/账本/收据/交付/精度/写回/MCP/hook 的路径假设全部仍然成立；
真正的风险只有两个——① `_loop_evidence` 的**时区比较**（attempt-65 已实测复发，`loop_evidence=[]`）；
② `enforce_target_card` 对本题**不生效** + CLAUDE.md 两处死路径。

## 1. v2 到底变了什么（本检查的基线）

- **只在分支上、尚未合 main**：
  - `Plugins/ops/tasks/<12 task>/task.py`（P5-A，`p5-prompts` 分支含其全部内容）；
  - `Plugins/ops/prompts/global.md` + `prompts/states/*` + `prompts/tasks/*`（P5-C）；
  - `Plugins/ops/pipeline/{task_registry,decision,render,executor}.py`（P5-B/E，纯新增、**不接运行时**）；
  - `engine/plan/blocked.py`、`next/status --json` 顶层 `blocked[]` 五字段（P4-C）；
  - P4-A 脏采样熔断 / P4-B purpose 白名单（改运行时判定语义，不改路径）。
- **不变（harness 依赖的部分）**：`Plugins/ops/skills/<card>/` 卡位置、`engine/persist.py`（P3 后为 124 行 shim + `persist/` 包）、
  账本主路径 `.artifacts/<arm>/<op>_<attempt>/runs/loop/` + 卡内 `runs/loop/` 镜像、`results/bench_std.json` 契约、
  `scripts/mcp_toolbox_server.py`、hooks 入口。
- main 现状：`prompts/` 只有 `stages/` + `agent_dispatch.md`；`Plugins/ops/tasks/` 不存在。

## 2. 兼容矩阵

> 判据 = harness 的代码假设 vs v2 合并树上的**实测**（不是读文档推测）。✅=兼容；⚠️=需注意/建议修；❌=阻断（本表无）。

| # | 项 | harness 假设（文件:行） | v2 现状（实测） | 结论 |
|---|---|---|---|---|
| 1 | C 臂整仓拷贝 | `arms/c.py:329-339` copytree 全仓，仅忽略 `.git/__pycache__/*.pyc/.artifacts` | v2 新目录 `tasks/`、`prompts/`、`pipeline/`、`engine/plan/` 全部被拷入；探针 staged 逐项存在 | ✅ |
| 2 | 卡目录 | `launch.py:2007/1463/1488/2135/2307` 写死 `skill/Plugins/ops/skills/<card>` | v2 保留 `skills/`；6 分支 diff **无 rename/delete**，仅 p4-purpose 改 1 个卡内数据文件 `op-moe-layer-l1/knowledge/brief.md` | ✅ |
| 3 | CLAUDE.md 静态路径 | `arms/c.py:47-286` 的 `CLAUDE_MD` 文案 | **2 处死路径**：`skill/Plugins/scripts/op_bootstrap.py`（实际 `skill/scripts/op_bootstrap.py`）、`scripts/advance.py`（实际 `skill/scripts/advance.py`）。v2 前就存在；SessionStart hook 注入的路径是对的，可兜底 | ⚠️ P1 |
| 4 | 引擎模块按路径加载 | `persist.py:1460`、`perf_targets.py:1991`、`escalation.py:2166` 按 `spec_from_file_location` 加载 | v2 三个文件都在、都能 exec；`persist.py` shim 把 `persist/` 包符号平铺，`persist_attempt()` 可用 | ✅ |
| 5 | 交付物/精度链 | `launch.py:2337/2502-2622/2776`；`results/bench_std.json` 的 `shapes[]/impl/median_ms/detail.generated_by` | v2 未改契约；`impl` 相对 attempt 根可解析；attempt-65 实测 `accuracy.ok=true`（cos 0.999994）、`deliverable_schema.ok=true`、`engine_evidence=loop.py::write_bench_std` | ✅ |
| 6 | persist 写回 | `launch.py:1438-1511` 载入 `engine/persist.py` 并调 `persist_attempt` | v2 shim 可加载、`persist_attempt` 存在；探针返回 `ok=true`，未触发 `invalid:persist`；写回后卡内读回正常 | ✅ |
| 7 | 账本证据 | `launch.py:3045-3088` `os.walk` 找 `runs/loop/*.jsonl`，按 `ts >= started_at` 过滤 | 路径 walk 兼容（同时命中 `.artifacts/.../runs/loop` 与卡内镜像）；**但 ts 比较有时区 bug**（§4 P0） | ⚠️ P0 |
| 8 | status 归一化 | `launch.py:2250-2281` glob `skill/.artifacts/*/*/runs/loop/*.jsonl` | 与 engine 实跑布局完全吻合（attempt-65：`skill/.artifacts/C/op-moe-layer-l1_attempt-65/runs/loop/`），探针计数正确 | ✅ |
| 9 | status/next JSON 新 `blocked[]` | harness **不解析** status/next JSON（全仓 git grep：无 `status --json`/`next --json` 消费者；只有 `arms/c.py` 文案与 `probe_v3.py` 离线读中文 stage） | v2 为**纯增字段**：`status --json` 8→9 键（+`blocked`，实测 3 条五字段）；`next --json` 保留 `blocked_by` 并 +`blocked`（18 键）。旧字段未删 | ✅ 无需改 |
| 10 | MCP 工具链 | `launch.py:898-925` `_stage_mcp_config` → `scripts/mcp_toolbox_server.py` | v2 路径不变；`initialize` 握手成功（`ops-toolbox` 1.30.0）；`.mcp.json` 指向 staged 副本 | ✅ |
| 11 | 插件 hooks | `plugins/hooks/hooks.json`，PreToolUse `onFailure=block`（hook 崩溃 = 全部 Bash/Write/Edit 被 block） | v2 合并树三个 hook 均可运行（root 与 `opb_c` 双用户）：SessionStart rc=0 注入上下文；PreToolUse rc=0 放行 `loop.py status`/写卡；Stop 正常 block（rc=2 + 理由）不崩 | ✅ |
| 12 | target-card 门 | `launch.py:2038-2091` 从题面正则 `Plugins/ops/skills/(op-...)` 取目标卡 | attempt-66 的 `tasks/moe-layer-l1-opt/task.md` 用 `<卡>` 占位 → `_task_target_card()=None` → **门不生效**；仓库里有诱饵卡 `op-moe-layer-l1-opt-nofeed` → 跑错卡无人判（attempt-14 曾发生） | ⚠️ P1 |
| 13 | 新目录重名 | cwd 根 `tasks/<task>/`（题目输入，`launch.py:678-731`） | v2 的 `Plugins/ops/tasks/` 在 staged 副本内，不同根；harness 只读写 cwd/tasks 白名单 | ✅ |
| 14 | 硬件常量路径 | `bench/hw/constants.py:36`、`harness/collect.py:233` 写死 `/workspace/toolkit_skills/...`（symlink→主仓） | v2 分支不动这两文件；symlink 与 `op-roofline/constants.yaml`、`data/ops/libraries-registry.yaml` 都在 | ✅ 低 |
| 15 | v2 prompt 体系 | harness 仍靠 `CLAUDE.md` + `Skill` 加载；不读 `prompts/` | 分支声明"不接运行时"：attempt-66 **不会消费**新 prompt 文件（无冲突、也无收益） | ✅ 说明项 |
| 16 | P4-B 交付撤单 | `launch.py:2919-2958` 只认 `results/bench_std.json` | 非 claimable 全撤时 engine 改名 `bench_std.rejected.json` → harness 判"未交付"：`_normalize_ok_by_evidence` 落 `no_progress`（安全但不精确） | ⚠️ P2 |

## 3. 实测证据（可复现）

### 3.1 harness 单测（容器）
```
cd /workspace/toolkit-opbench && python3 -m pytest tests/ -q
# → 424 passed, 2 skipped, 42 subtests passed in 39.74s   (Python 3.10.12 / pytest 9.1.1)
```

### 3.2 v2 合并树结构/staging/加载（探针 A → B）
- `arms/c.py::stage_files` 在 `OPBENCH_SKILL_ROOT=/tmp/v2sim` 下成功，staged：
  `skill` + `.claude/settings.local.json` + `CLAUDE.md`；另含 `tasks/moe-layer-l1-opt/{task.md,workload.jsonl}`；
  `skill_version.git_head=49dae55`、`dirty_engine=false`。
- `run_one("moe-layer-l1-opt", "C", 2400, dry_run=True)` 全流程 PASS（guard_* 打桩、`RUNS_DIR=/tmp/compat-runs`），
  生成 cwd/`meta.json`/`prompt.txt`/`CLAUDE.md`/`.claude/settings.local.json`，prompt_sha256 正常。
- 按路径加载 `perf_targets.py`/`escalation.py` 成功；`perf_targets.gate(card)` 可调用（verdict=short，符合 attempt-65 基线）；
  `escalation_report(card)` 可调用（required_language=triton）。
- v2 探针 A 的 2 个 fail 全部是 §4 P1 的 CLAUDE.md 死路径（main 41ca65b 上同样 fail，非 v2 回归）。

### 3.3 v2 引擎 CLI（agent 实际会跑的命令）
- `status --json` 键：`best, blocked, brief, candidates, card, directions, knowledge, next, records`（+blocked 3 条五字段）。
- `next --json` 键：`action, blocked, blocked_by, card, cmd, detail, downstream, floor_source, n_claimable, n_pending,
  n_proposed, n_records, n_refuted, reason, remaining, task_type, upstream, why` —— `blocked_by` 仍在，`blocked=1`。
- `run --bench-std / --deliver / --report`、`record --impl/--ms/--command` 等 CLAUDE.md 用到的 flag 全部存在。
- `opb_c` 用户下 `python3 -I skill/Plugins/ops/engine/loop.py -C <card> status --json` 正常（权限/路径 OK）。

### 3.4 hooks 冒烟（v2 合并树，root + opb_c）
- `ops_session_start.py` → rc=0，输出 `hookSpecificOutput.additionalContext`（正确给出 `skill/scripts/op_bootstrap.py` 路径）。
- `ops_gate.py` PreToolUse：放行 `loop.py status`（rc=0）；处理 Write 到卡内（rc=0，不崩）→ `onFailure=block` 不会误伤。
- `ops_stop.py`：rc=2 + block 理由（设计要求，不崩）。

### 3.5 P0 时区 bug 的实测证据（attempt-65，只读）
- attempt 内主账本：`skill/.artifacts/C/op-moe-layer-l1_attempt-65/runs/loop/20261206.jsonl`，**4 条记录**，`ts=2026-12-06T01:5x`（UTC）。
- meta：`started_at=2026-12-06T09:52:28+08:00`（harness 进程 TZ=Asia/Shanghai）。
- `_loop_evidence(attempt65, started_at)` 实测返回 `[]`；把 cutoff 换成 `2026-12-06T01:52:28`（UTC）后能命中两个账本文件。
- 根因：`su - opb_c` 重置环境 → 引擎进程 `TZ` 为空（UTC）；harness 以 root 跑且 `TZ=Asia/Shanghai`。`_loop_evidence` 直接字符串比
  `ts[:19] >= started_at[:19]`，UTC 的 `01:5x` 永远小于本地 `09:5x`。

## 4. 风险与最小补丁建议（不直接改代码）

### P0 — `_loop_evidence` 时区比较（`harness/launch.py:3045-3088`）
- **影响**：本轮 attempt 自己的账本被过滤 → `record.loop_evidence=[]`。对 `requires_loop:true` 的题会直接 `invalid:no_loop_evidence`
  （本题 `tasks/moe-layer-l1-opt/definition.json` 没有 `requires_loop`，所以 attempt-66 **不会因此判 invalid**，但"走没走引擎"统计/报告会继续失真）。
- **建议补丁**（把两边都解析成绝对时间，naive 的一侧按 UTC 解释）：
```diff
 def _loop_evidence(cwd: str, started_at: str | None = None) -> list:
-    cutoff = str(started_at)[:19] if started_at else ""
+    from datetime import datetime, timezone
+
+    def _epoch(s):
+        try:
+            dt = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
+        except (TypeError, ValueError):
+            return None
+        if dt.tzinfo is None:   # 引擎 ts 无时区：su - opb_c 下 TZ=UTC
+            dt = dt.replace(tzinfo=timezone.utc)
+        return dt.timestamp()
+
+    cutoff = _epoch(started_at)
@@ 过滤处
-                        if str(d.get("ts") or "")[:19] >= cutoff:
+                        _ts = _epoch(d.get("ts"))
+                        if cutoff is None or (_ts is not None and _ts >= cutoff):
```
- 备选（不推荐）：给 `build_cmd` 的 `su` 命令加 `TZ=Asia/Shanghai` —— 会改变引擎所有时间戳语义，影响面更大。

### P1-a — CLAUDE.md 两处死路径（`harness/arms/c.py:244,257`，v2 前已存在）
```diff
-    python3 -I scripts/advance.py --card <卡> --max-rounds 3
+    python3 -I skill/scripts/advance.py --card <卡> --max-rounds 3
...
-**没有语义相同的现成卡** → `python3 -I skill/Plugins/scripts/op_bootstrap.py` 建一张。
+**没有语义相同的现成卡** → `python3 -I skill/scripts/op_bootstrap.py` 建一张。
```
- 影响：agent 照抄会失败并浪费回合（SessionStart hook 注入的路径是对的，可兜底；本题也不需要 bootstrap）。

### P1-b — target-card 门对 attempt-66 不生效（`launch.py:2038-2091`）
- 根因：`tasks/moe-layer-l1-opt/task.md` 用 `<卡>` 占位，正则取不到 `Plugins/ops/skills/<card>`。
- 最小改法（**不改 harness 代码**，只补题面一行）：在 task.md「背景」里加一句
  `本卡：Plugins/ops/skills/op-moe-layer-l1`，`_task_target_card()` 即可命中、错卡交付会被判 `invalid:wrong_card`。
- 备选：接受现状（CLAUDE.md 已写死卡路径 + 禁止自建卡），但 decoy 卡 `op-moe-layer-l1-opt-nofeed` 仍在仓库里，历史 attempt-14 正是跑错卡。

### P2（记录，不阻断）
1. **P4-B 撤单 vs harness 交付门**：若本轮最终只留下 `bench_std.rejected.json`（全部数字非 claimable / 只跑 calibration/ablation），
   harness 会按"未交付"判 `no_progress`。安全但会低估。已于 P4-B 设计内（引擎强制只有 claimable 才写 `bench_std.json`）；
   建议 attempt-66 交付轮必须跑出 ACCEPTED* 记录。
2. **probe_v3 离线 stage 映射漂移**：`harness/probe_v3.py` 按中文 stage 映射解析 `loop.py status` 历史文本，
   v2 status 文案为"当前阶段：has_candidate —— 有候选可跑…"。仅影响事后行为分析，不影响 attempt-66。
3. **硬件常量走共享 symlink**：`bench/hw/constants.py`/`collect.py` 读 `/workspace/toolkit_skills/...`。若 attempt 用独立快照跑，
   常量仍读主仓版本 —— 口径源可能差一个 commit。本轮无关（都在同一 main），记录备用。

## 5. attempt-66 前置检查清单与结论

- [x] harness 单测绿：424 passed / 2 skipped（39.7s）。
- [x] v2 合并树：`stage_files`/`run_one(dry_run)`/引擎按路径加载/账本 walk/.artifacts 计数/MCP/hooks 全部通过。
- [x] 引擎 CLI：`status --json`（含 `blocked[]`）/`next --json`（保留 `blocked_by`）/`run`/`record` flags 与 CLAUDE.md 指引一致；
      `opb_c` 权限下可跑。
- [x] accuracy/persist/交付物链：attempt-65 既有产物可被 harness 解析（`accuracy.ok=true`、`generated_by` 非空、`persist.ok=true`）。
- [ ] 建议补丁：P0 时区 + P1 CLAUDE.md（两处小 diff，测试不受影响）；P1-b 题面补一行。
- 参数约束（`assert_arms_comparable`）：attempt-66 必须与 attempt-65 同 `budget_s=2400`、`max_usd=12`；
  task 用 `moe-layer-l1-opt`（attempt-61..65 编号已占，下一个 66）；当前无 `harness/launch.py`/`claude -p` 在跑。
- 参考（非兼容项，任务难度）：attempt-65 交付 `pub-2048=0.158` / `pub-4096=0.26352`，`must_beat=0.15696/0.25984`
  → margin `-0.66%/-1.42%` 判 `no_progress`；attempt-66 要 `ok` 需 ≤`0.15617/0.25854`（0.5% 噪声门）。

**结论：attempt-66 可跑（无需修 harness 代码即可起跑）。**
建议先落 2 个最小补丁（`_loop_evidence` 时区、CLAUDE.md 两处路径）再跑——它们不改变任何判定语义，只让
`loop_evidence`/报告与 agent 指引变可信；v2 的新目录与 `blocked[]` 字段**不需要** harness 侧适配。

## 附录 A：本次检查用到的命令/脚本

- 单测：`ssh root@10.20.100.15 "docker exec -i qwen38-yuebin-dflash2 sh -c 'cd /workspace/toolkit-opbench && python3 -m pytest tests/ -q'"`
- v2 模拟合并：`git worktree add --detach /tmp/v2sim 41ca65b`，依次 merge 6 个分支（冲突文件 2 个取 p4-purpose 侧）。
- 探针 A（staging/CLAUDE 路径/loaders/证据/persist/MCP/hooks）、B（`run_one(dry_run)` 全流程）、C（逐门）为本次临时脚本，
  判据即上表；全部在容器内以 root/opb_c 跑，未占用 GPU、未启动 claude API 会话。

## 附录 B：限制与未覆盖

1. **未合并 main**：v2 六个分支只在 `/tmp/v2sim` 模拟；该模拟 4 个冲突文件（`ops_gate.py`/`perf_evidence.py` 等）按单侧解，
   真实合并需 P4 owner 解冲突后复跑本矩阵（结构项不受冲突影响）。
2. **未跑真臂/GPU**：accuracy 门未在本轮重跑，用 attempt-65 的既有产物 + 路径解析验证；`enforce_accuracy` 的 torch 执行属于
   attempt 运行时，dry-run 不覆盖。
3. **未验证真实 claude 会话加载插件**（只到 `stage_files` + hook 直接调用）；`claude` 2.1.332 二进制存在，hooks 的
   `onFailure` 要求 ≥2.1.295 满足。
4. 工作树口径：检查时 tookit main 有并行 WIP（candidates/roofline 等数据文件），本报告结论针对**结构**，不受数据修改影响。
