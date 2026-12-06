# FIX13：GPU 独占标记 + 测试自动避让（跨仓）

> 分支：harness `wip/fix13-gpu-exclusive`（基于 `main` 8920ddc）、
> tookit `wip/fix13-gpu-exclusive`（基于 `main` d41882a）。**两边都不推 main。**
> 独立 clone：`/workspace/fix13h`、`/workspace/fix13t`。
> 作者：FIX13 轨（子代理 fix13）；任务：task-121。
> **本轨没有跑真臂**：标记用假 hy-smi / 假标记 / 真实子进程验证；真实窗口检查只用
> `hy-smi` 采样 + ≤1s 的标记读写（业主 2026-12-06 指令允许在 HCU 空窗口真跑小测量）。

## 0. 一句话

真臂起跑时写一个跨仓共读的独占标记 `/tmp/opbench-gpu-exclusive.json`，结束就删；
tookit 侧 `scripts/gpu_window.py` 统一回答「现在能不能跑 GPU」，后台测试
（`scripts/run_unit_container.sh`）看到活跃标记自动 `-m "not gpu and not env"`。
**标记只护真臂测量窗口，不禁止别人用卡**：无标记 + HCU 空 = 任何人可用。

## 1. 证据（attempt-67，2026-12-06）

| 事实 | 出处 |
|---|---|
| 真臂 `rule_id=gpu.busy`，采样 `100,100,0` | attempt-67 日志 / `updates/handoff/FIX10-NOTES.md` §1 |
| 占卡的是**我们自己的**后台 pytest / roofline / PMC 子进程，不是外部租户 | attempt-67 时间线（并行 track W2/P3-A/DELSTAGE） |
| 真臂那一轮 0 记录 → 30 分钟预算白烧 | 同上 |
| 并发两个臂 → rocprof 抓不到 dispatch（`dispatches=0`） | attempt-19/21 实测（`launch.py::guard_exclusive` docstring） |

FIX10 补的是「被占 → 真臂快速拒测」；**没人管「别人别来」**，于是下一轮原样再撞。
FIX13 补这一半。

## 2. 跨仓改动总表

| 仓库 | 文件 | 改动 |
|---|---|---|
| harness | `harness/launch.py` | 标记读写 + 起跑前拒 + 全程 try/finally 释放 + atexit/信号清理 + 拒绝文案 + `record/meta` 审计字段 |
| harness | `tests/test_gpu_exclusive.py` | **18 条**（写/删/后缀/并发/陈旧/跨主机/force/坏 JSON/`run_one` 端到端 3 条） |
| tookit | `scripts/gpu_window.py` | **新增** `--status/--wait/--hold/--clear`（读标记 + hy-smi 2 次采样 + arm 进程扫描；JSON 契约；退出码 0/3/2/1） |
| tookit | `scripts/run_unit_container.sh` | 标记活跃 → 自动 `-m "not gpu and not env"`、降级 `--gpu`、打印持有者与等待命令；新增 `--gpu-window`、`--ignore-gpu-mark` |
| tookit | `Plugins/ops/tests/test_gpu_window_fix13.py` | **26 条**（25 离线 + 1 真实窗口检查） |
| tookit | `scripts/gen_code_map.py` + `docs/CODE_MAP.md` | 新脚本进地图（`test_code_map.py` 要求） |
| tookit | `docs/operations/GPU-WINDOW.md` | 新增运维文档；`docs/INDEX.md` / `docs/operations/README.md` 挂链接 |
| tookit | `updates/handoff/FIX13-NOTES.md` | 本文件 |

> **来源说明（task-121 第 2 条）**：`scripts/run_unit_container.sh` 在 main 上已存在
> （来自 `wip/test-tiers` 的 T0 测试分层，commit `4e8ba2d`，已合入 main）。
> 本轨**基于 main 的版本改**，没有从 `wip/test-tiers` 分支拉新东西 —— 所以
> 「自动避让」这段是新增，不是合 T0 分支。`--skip-gpu` 这个旗标在 main 上不存在，
> 等价语义用 pytest marker 表达：`-m "not gpu and not env"`（本轨采用）。

## 3. 标记契约（两仓**必须**一致）

路径 `/tmp/opbench-gpu-exclusive.json`；`OPBENCH_GPU_MARK` 可覆盖（测试/换根）。
字段：`schema / kind / arm / task / device / pid / ppid / host / ts / epoch / cmd / reason`
（+ harness 写 `path`）。

| 语义 | 实现 |
|---|---|
| 活跃 = 持有者还活着 | `pid` 存在 + `host` 与本机一致（跨主机 → 保守当活跃） |
| 陈旧 = pid 不在 | **不阻塞**（硬杀/OOM 残留不能堵死下一轮）；`--clear` / `--status --clean-stale` |
| 自己写的不算占自己 | 同 pid 视为 no-op（续跑 / `--hold` 期间自查） |
| 只删自己写的 | `release_gpu_exclusive` 按 pid 对账；绝不删别人的 |
| 坏 JSON | 当「没有标记」处理（不放行也不崩），随后正常写 |

## 4. harness 侧：插入点为什么是这三处

```
run_one()
  ├─ guard_answer_readable()                       ← 原有
  ├─ guard_gpu_exclusive()      ★ 新增（只读，建 cwd 之前）
  │    已有他人活跃标记 → return {"status": "gpu_exclusive"}，**不建 attempt**
  ├─ isolated_cwd()/prepare_cwd()                  ← 原有（建目录）
  ├─ if dry_run: return                            ← 原有（预演不占窗口）
  ├─ _begin_gpu_exclusive()     ★ 新增（写标记）
  └─ try:                                          ★ 新增 try/finally
        GPU 锁 / pick_device / ramp / _execute
        + 全部验收门 / persist / trace
     finally: _end_gpu_exclusive()                 ★ 一定释放
```

三个决定都对着实测坑：

1. **只读检查放在建 cwd 之前**：被拒时若已建 `attempt-1`，下游 `select_attempt`
   只认 attempt-1 → 「没跑」会被记成「跑了但没产物」，下一轮还会复用这个空目录。
2. **写标记放在 dry_run 之后**：`--dry-run` 只是预演，不该把窗口占掉
   （一次预演堵住整批，是很难查的故障）。
3. **写标记放在锁/子进程之前**：抢不到窗口就不该去锁卡、不该烧 claude 的钱。

释放三重兜底：`run_one.finally`（异常/门抛错）→ `atexit`（正常退出）→
`SIGTERM/SIGINT/SIGHUP` handler（`timeout` / Ctrl-C）。SIGKILL 无法兜底，
靠「陈旧标记按 pid 判活」兜。

`meta.json` 审计字段：
`gpu_exclusive: {path,pid,ts,device}`、`gpu_exclusive_released: true`、
被拒时 `status: "gpu_exclusive"` + `note`。

## 5. tookit 侧：判定顺序（`gpu_window.status()`）

```
活跃标记？ ──有──> 被占（reason 点名 arm/task/pid/起始时间）
   │没有
真臂进程？ ──有──> 被占（列 pid + cmdline）
   │没有
HCU 2 次采样 ──≥10%──> 被占
   │都<10%
可用（reason 写采样值）
```

读不到 `hy-smi` → **可用**（`known=false`）。这是 FIX10 的同一取舍：环境问题
不该被当成窗口问题（否则一台没有 hy-smi 的机器上所有测试都被判「不能跑」）。

阈值单源：`WINDOW_PCT=10` 与 `scripts/gpu_guard.py::MAX_UTIL` 同源（ab.py 前置
检查口径）；引擎侧 `CONTENTION_PCT=20`（FIX10）是不同的量，别混 ——
`docs/operations/GPU-WINDOW.md` §四有对照表。

## 6. 测试（本轨全部实跑）

### harness（`/workspace/fix13h`）

```bash
$ python3 -m pytest tests/test_gpu_exclusive.py -q
18 passed in 0.23s
$ python3 -m pytest tests -q            # 全量回归
492 passed, 2 skipped, 66 subtests passed in 43.95s
```

覆盖：契约字段 / 写→读→删 / 释放幂等 / finally 路径 / 被拒时 record 干净且不覆盖
别人标记 / 同 pid 不自拒 / **两个真实子进程并发第二个被拒** / 陈旧不阻塞 /
跨主机保守 / `OPBENCH_GPU_MARK_FORCE` / 坏 JSON / 路径覆盖 / atexit 兜底 /
`run_one` 端到端 3 条（写标记→执行期可见→返回后删除；被拒不建 attempt；
验收门抛异常仍释放）。

### tookit（`/workspace/fix13t`）

```bash
$ python3 -m pytest Plugins/ops/tests/test_gpu_window_fix13.py -q
26 passed in 1.02s
$ python3 -m pytest Plugins/ops/tests/test_gpu_window.py \
                   Plugins/ops/tests/test_code_map.py \
                   Plugins/ops/tests/test_doc_links.py -q
55 passed
```

覆盖：路径覆盖 / harness 字段可读 / 活跃-陈旧-跨主机判定 / 阈值边界 /
**2 次采样都 <10% 才可用** / 读不到 hy-smi fail-open / arm 进程阻塞 /
标记优先于采样 / `--hold` 写-跑-删（含命令 rc≠0）/ `--hold` 被占时拒绝且不覆盖 /
`--require-quiet` / `--wait` 立即返回与超时 / `--clear` 拒绝活跃 + force /
`--status --clean-stale` / JSON 契约 / **真实窗口检查 1 条**。

### 脚本层（标记 → pytest `-m` 的真实展开）

```
$ bash scripts/run_unit_container.sh --gpu-window          # 无标记
GPU 窗口：可用                                     rc=0

$ (python3 -I scripts/gpu_window.py --hold --seconds 25 ... &) ; \
  bash scripts/run_unit_container.sh --gpu-window
GPU 窗口：被占（测试请加 -m "not gpu and not env"）
  [gpu-window] 被占（别跑 GPU）：独占标记被持有：C 臂 task=moe-layer-l1 pid=2319497 ...
  等窗口：python3 -I scripts/gpu_window.py --wait           rc=3

$ bash scripts/run_unit_container.sh --full --dry-run      # 标记活跃
 过滤=-m not gpu and not env
 ⚠ FIX13：真臂正在独占 GPU（见 docs/operations/GPU-WINDOW.md）
   → 查窗口：python3 -I scripts/gpu_window.py --status
   → 等窗口：python3 -I scripts/gpu_window.py --wait

$ bash scripts/run_unit_container.sh --e2e --gpu --dry-run  # 显式要 GPU 也降级
[FIX13] 真臂独占标记活跃 —— 忽略 --gpu，本轮不跑 GPU 用例
 过滤=-m not gpu and not env

$ bash scripts/run_unit_container.sh --fast --dry-run
 过滤=-m not slow and not env and not gpu        # 幂等拼接，无重复子句

$ bash scripts/run_unit_container.sh --ignore-gpu-mark --fast --dry-run
 窗口：（已显式忽略真臂独占标记：OPS_TEST_IGNORE_GPU_MARK/--ignore-gpu-mark）
```

## 7. 真实窗口检查（业主指令）

`Plugins/ops/tests/test_gpu_window_fix13.py::test_real_window_when_idle`：

- 当前 HCU 空（`hy-smi` 采样 <10%）→ **真跑**：`--status` 必须 rc=0 且
  `available=True`，再做一次 `--hold --seconds 0.2` 验证标记写入 + 清理，
  释放后再查仍可用；
- 窗口忙 / 读不到 hy-smi → `pytest.skip`（脏窗口不做结论，不假装通过）；
- `OPS_REAL_GPU_WINDOW=0` 可显式关闭这条。

2026-12-06 15:5x 实跑：`1 passed, 25 deselected in 0.47s`（当时 8 卡 HCU 全 0%）。

## 8. 已知边界（诚实写）

1. **标记不是锁**：它表达「谁在占」，不保证原子抢。两个 arm 同时起跑仍有极窄
   竞态窗口（只读检查通过 → 写标记前）；`_begin_gpu_exclusive` 会在写前再查一次，
   所以最坏是「两个都写，后写的覆盖先写的」。要彻底杜绝得用 `flock` + 标记双写
   （本轨没做：真臂起跑是人工/串行调度，实测并发概率极低；且 flock 无法表达
   持有者信息）。**这是本轨最大的已知缺口。**
2. **跨主机**：`host` 不同时假设标记活跃（无法验 pid），不会误放行，但需要人清。
3. **SIGKILL** 无法兜底释放：靠陈旧判活（pid 不在 = 不阻塞），可能留文件但要人清。
4. **`prepare_cwd`（B 臂非 dry-run）在 main 上就有 `cwd` 未赋值缺陷**：
   `if _isolated_arm(arm): cwd = ...` → `if not dry_run: guard_exclusive(arm)` 没有
   `else` 分支赋 cwd → `staged = list(mod.stage_files(cwd) ...)` 抛
   `UnboundLocalError`。B 臂没有 `USER`，理论上会踩到。**不是本轨引入**，
   本轨未修（超出 scope），已在 `tests/test_gpu_exclusive.py` 的 run_one 用例里
   绕开（走 `_isolated_arm=True` 路径）并在此记录，留给 lead 决定。
5. **`--hold` 的 `kind=hold` 标记**同样会让测试避让（这是有意的：谁占了窗口，
   测试就该让），但不会让 harness 拒绝起臂 —— harness 的 `guard_gpu_exclusive`
   对 `kind` 一视同仁地拒。若要让「测试占窗」不阻塞真臂，需再加 kind 白名单，
   本轨没做。

## 9. 怎么用（速查）

```bash
# 我要跑 GPU（先确认窗口）
python3 -I scripts/gpu_window.py --status        # rc=0 可用；rc=3 被占
python3 -I scripts/gpu_window.py --wait          # 等到安静

# 我要占一段跑长测量（跑完自动释放）
python3 -I scripts/gpu_window.py --hold --seconds 300 --task <task> --arm C
python3 -I scripts/gpu_window.py --hold -- python3 my_bench.py

# 我要跑测试（什么都不用加：标记活跃时自动避开 GPU）
bash scripts/run_unit_container.sh --fast

# 排障
python3 -I scripts/gpu_window.py --status --json | python3 -m json.tool
cat /tmp/opbench-gpu-exclusive.json
```

## 10. 全量回归（实跑，收尾核对）

### tookit（`/workspace/fix13t`）

```
$ python3 -m pytest Plugins/ops/tests Plugins/ops/hooks tests --ignore=tests/e2e \
      -q -m "not slow and not env and not gpu"
11 failed, 2148 passed, 9 skipped, 98 deselected, 2 xfailed in 312.71s (0:05:12)
```

**11 条失败全部是 main 上既有红**（同一组用例在干净 main clone `/tmp/fix13main`
@ `d41882a` 上逐个复跑，同样 11 failed / 82 passed）：

```
test_baseline_ref / test_depth_rules / test_evidence / test_ingest_check
test_p4c_blocked（2 条快照）/ test_scheduler_shadow（2 条）/ test_stage_registry（2 条）
hooks/test_hook_assembly::test_staged_copy_contains_the_hook_script
```

与本轨改动无关（都不碰 `scripts/gpu_window.py` / `scripts/run_unit_container.sh` /
文档），本轨新增的 26 条全绿。默认收集数 2359（含新文件 26 条）。

### harness（`/workspace/fix13h`）

```
$ python3 -m pytest tests -q -p no:cacheprovider
495 passed, 2 skipped, 66 subtests passed in 40.91s
```

## 11. 收尾环境核查

- `/tmp/opbench-gpu-exclusive.json`（真实契约路径）不存在 —— 所有测试都指向 tmp；
- `python3 -I scripts/gpu_window.py --status` → 可用（HCU `[0, 0]`，无标记）；
- 两仓 `main` 未动：harness `8920ddc`、tookit `d41882a`。

## 12. 提交

两仓分支名相同：`wip/fix13-gpu-exclusive`（**均未推 main**）。

| 仓 | commit | 说明 |
|---|---|---|
| toolkit-opbench | `eca5f46` | harness 侧标记写/删/拒 + 18 条测试 + `docs/GPU-WINDOW.md` |
| tookit-skills | `655969e` | `gpu_window.py` + runner 避让 + 文档 + 26 条测试 |
