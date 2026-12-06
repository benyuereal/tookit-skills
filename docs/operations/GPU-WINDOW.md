# GPU 窗口：谁能占卡、怎么等、怎么避免互相抢占（FIX13）

> **一句话：真臂测量期间由它独占 GPU；没有活跃独占标记、且 HCU 空 = 任何人可以
> 直接跑 GPU。** 这条规则由机器执行，不靠人记得加参数。
>
> 背景见 `updates/handoff/FIX13-NOTES.md`；FIX10 的「被占快速拒测」见
> `Plugins/ops/engine/gpu_window.py`（引擎侧）；本文讲**窗口本身**。

**目录**

- [一、为什么会互相踩（实测证据）](#一为什么会互相踩实测证据)
- [二、两条规则（业主指令）](#二两条规则业主指令)
- [三、独占标记：唯一契约](#三独占标记唯一契约)
- [四、怎么查：`scripts/gpu_window.py`](#四怎么查scriptsgpu_windowpy)
- [五、测试自动避让](#五测试自动避让)
- [六、真臂一侧（harness）](#六真臂一侧harness)
- [七、常见问题](#七常见问题)
- [八、验收（离线 + 真实窗口）](#八验收离线--真实窗口)

---

## 一、为什么会互相踩（实测证据）

attempt-67（2026-12-06）真臂出现 `rule_id=gpu.busy`，采样 `100,100,0`。
**不是外部租户**，是我们自己的并行 track：W2 的 pytest 全量、P3-A 的
characterization 快照、DELSTAGE 的 PMC 采集，在真臂测量窗口里往同一批卡上派活。
真臂那一轮 0 记录 → 30 分钟预算白烧。

机制上有两个缺口：

| 缺口 | 现象 | 谁补 |
|---|---|---|
| 真臂不知道「现在有人要测」 | 它只看 `hy-smi` 的瞬时占用，GUI 型抖动挡不住后台测试 | FIX10（被占 → 快速拒测，`gpu.busy` + `retry_hint`） |
| 别人不知道「现在真臂在测」 | 后台 pytest / 子 agent 照常跑 GPU 用例 | **FIX13（本文）** |

再往后才是「两个真臂并发」（历史上 attempt-18+19 并发 → rocprof 抓不到
dispatch，`dispatches=0`），FIX13 用同一个标记一并挡住。

---

## 二、两条规则（业主指令）

1. **可用窗口 = 允许任何人用 GPU。**
   采样 2 次 HCU 都 < 10%，且没有 `harness/launch.py` / `opbench-node/bin/claude`
   真臂进程 → **可以直接跑**，不需要申请、不需要等。
2. **独占标记只为「真臂测量」护窗，不是禁止别人用卡。**
   标记只在**真臂真的在量**的时候存在；没有标记 + HCU 空 = 空窗，谁都能跑。
   谁要跑长测量，就用 `--hold` 自己占一段（见 §四），跑完立刻释放。

---

## 三、独占标记：唯一契约

路径：`/tmp/opbench-gpu-exclusive.json`（`OPBENCH_GPU_MARK` 可覆盖，测试/换根用）。

```json
{
  "schema": 1,
  "kind": "arm",                      // arm = harness 真臂；hold = gpu_window.py --hold
  "arm": "C", "task": "moe-layer-l1",
  "device": 0,                        // 绑的卡；未定时 null
  "pid": 12345, "ppid": 1, "host": "node3",
  "ts": "2026-12-06T15:00:00+08:00", "epoch": 1790000000.0,
  "cmd": "...", "reason": "..."
}
```

**读写双方**：

| 谁 | 干什么 |
|---|---|
| `toolkit-opbench/harness/launch.py` | 真臂起跑写标记（`kind=arm`）、结束删（finally + atexit + SIGTERM/SIGINT/SIGHUP） |
| `tookit-skills/scripts/gpu_window.py` | 读标记判活跃；`--hold` 时可写 `kind=hold` 标记；`--clear` 清陈旧标记 |
| `tookit-skills/scripts/run_unit_container.sh` | 读标记 → 自动 `-m "not gpu and not env"` |
| pytest `gpu`/`env` 用例 | 由上面的 `-m` 排除（不靠每个用例自己查标记） |

**活跃判据：pid 还活着 + host 一致。**

- pid 已不在 = **陈旧标记**（硬杀 / OOM / 断电残留）。陈旧**不阻塞**——否则一次
  异常退出就把下一轮堵死；`python3 -I scripts/gpu_window.py --status --clean-stale`
  可清，人读输出会打一行「陈旧」。
- host 不同 = 无法验 pid → **保守当活跃**（宁可等，也别在别人真跑时抢卡）。
- 同一 pid（自己）→ 不算占用（`--hold` 期间自己再查、续跑重入都靠这条）。

**为什么不是 flock？** 锁不能表达「持有者是谁、占哪张卡、什么时候起」，而这些
恰好是提示文案和排障需要的；而且锁在进程被 SIGKILL 后由内核释放，但**标记不会**
——所以判活只能靠 pid，这也是上面「陈旧不阻塞」的原因。

---

## 四、怎么查：`scripts/gpu_window.py`

```bash
python3 -I scripts/gpu_window.py --status                 # 能不能跑（人读）
python3 -I scripts/gpu_window.py --status --json           # 机器读（agent/脚本用）
python3 -I scripts/gpu_window.py --status --quiet          # 只在被占时输出一行
python3 -I scripts/gpu_window.py --status --clean-stale    # 顺带清陈旧标记
python3 -I scripts/gpu_window.py --wait --timeout 600      # 等安静窗口
python3 -I scripts/gpu_window.py --hold --seconds 300 --task moe-layer-l1 --arm C
python3 -I scripts/gpu_window.py --hold -- python3 bench.py   # 占窗跑命令，结束即释放
python3 -I scripts/gpu_window.py --hold --require-quiet --seconds 300  # 只在空窗时占
python3 -I scripts/gpu_window.py --clear --force           # 强清（含活跃标记，调试用）
```

退出码（脚本据此分流）：`0` 可用 / `3` 被占 / `2` 参数错或抢窗口失败 / `1` 内部错误。

`--status --json` 关键字段：

| 字段 | 含义 |
|---|---|
| `available` | 现在能不能跑 GPU（**这就是唯一结论**） |
| `reason` | 人读原因（被谁占 / HCU 多少 / 窗口安静） |
| `samples` / `max_pct` / `window_pct` | 采样值 / 最大值 / 阈值（默认 10） |
| `mark` / `mark_alive` / `mark_stale` | 独占标记 / 是否活跃 / 是否陈旧 |
| `arms` | 检测到的真臂进程（pid + cmdline） |
| `retry_after_s` / `retry_hint` | 建议重试间隔与命令（与 FIX10 的 `OPS_GPU_RETRY_AFTER_S` 同名） |

### 「可用窗口」判据（三条全满足）

1. 无**活跃**独占标记；
2. 无 `harness/launch.py` / `opbench-node/bin/claude` 进程；
3. `hy-smi` 连续 **2** 次采样 HCU 都 < **10%**
   （`OPS_GPU_WINDOW_PCT` 可改；阈值与 `scripts/gpu_guard.py::MAX_UTIL` 同源）。

读不到 `hy-smi` → **放行**（`known=false`），不把环境问题当占用（FIX10 同语义）。

### 和引擎侧阈值的关系（别混）

| 阈值 | 值 | 谁用 | 语义 |
|---|---|---|---|
| `WINDOW_PCT` | 10% | `scripts/gpu_window.py`（本工具）、`scripts/gpu_guard.py` | 「这张卡现在干净吗」= ab.py 前置检查口径 |
| `CONTENTION_PCT` | 20% | `Plugins/ops/engine/gpu_window.py`（FIX10） | 「引擎要不要快速拒测」= 比前置检查宽，留余量 |

改了其中一个，另一个要显式同步（`test_gpu_window.py` 有同源断言）。

---

## 五、测试自动避让

```bash
bash scripts/run_unit_container.sh            # 全量单元（默认）
bash scripts/run_unit_container.sh --fast     # 快速道
bash scripts/run_unit_container.sh --gpu-window  # 只查窗口：rc=0 可用 / 3 被占
```

**标记活跃时脚本自动做三件事**（不需要任何人记得加参数）：

1. pytest 追加 `-m "not gpu and not env"`（`--fast` / `--e2e` 也一样，表达式幂等拼接）；
2. 即使显式给了 `--gpu` / `--e2e --gpu`，也**降级**为不跑 GPU 用例，并打印
   `[FIX13] 真臂独占标记活跃 —— 忽略 --gpu`；
3. 头部打印持有者（arm/task/pid/起始时间）+「查窗口 / 等窗口」两行命令；
   结尾汇总里也会有一行 `gpu_mark : busy`。

逃逸（**仅调试**，会让测试压住真臂测量）：`--ignore-gpu-mark` 或
`OPS_TEST_IGNORE_GPU_MARK=1`。

想自己确认「这句 -m 到底展开成什么」，用 `--dry-run`：

```bash
$ bash scripts/run_unit_container.sh --fast --dry-run
 过滤=-m not slow and not env and not gpu
[dry-run] python3 -m pytest -q Plugins/ops/tests Plugins/ops/hooks tests --ignore=tests/e2e -m not slow and not env and not gpu ...
```

---

## 六、真臂一侧（harness）

`toolkit-opbench/harness/launch.py`：

- **起跑前只读检查**：`guard_gpu_exclusive()` —— 已有他人活跃标记 → 返回
  `status=gpu_exclusive`，**不建 attempt 目录**（空 attempt-1 会被下游当成
  「跑了但没产物」）。
- **写标记**：`acquire_gpu_exclusive()`（原子写 tmp + rename）在 dry-run 之后、
  GPU 锁/子进程之前；绑卡确定后 `refresh_gpu_mark(device=N)` 把 device 填实。
- **释放**：`run_one` 的 `finally` + `atexit` + SIGTERM/SIGINT/SIGHUP 处理，
  只删**本进程**写的标记（按 pid 对账）——绝不动别人的。
- **拒绝文案**给出持有者、标记路径、查询命令、等待命令，以及「陈旧标记怎么删」。
- 记录：`meta.json` 里有 `gpu_exclusive`（path/pid/ts/device）与
  `gpu_exclusive_released`，审计时能看出「这一轮占没占窗口、什么时候放的」。

调试抢窗口：`OPBENCH_GPU_MARK_FORCE=1`（**别在正式跑时设**，等于关掉这道门）。

---

## 七、常见问题

**Q1：`--status` 说可用，但我看 HCU 有 30%，谁对？**
以 `--status` 为准：它采 2 次、取 max、比 10% 阈值；你自己 `hy-smi` 那一眼可能
正好采在两个 kernel 之间。反过来，如果你要跑**长测量**，用
`--hold --require-quiet`，它会在占用期间把结论固定下来。

**Q2：标记文件躺在 `/tmp` 但没人跑，能不能直接删？**
先 `--status`：`mark_stale: true` 就是没人持有（持有进程已退出），
`--clear` 或 `--status --clean-stale` 会删；别手动 `rm` 活跃标记。

**Q3：两个真臂能并发吗？**
不能。第二个会在起跑时被拒（`status=gpu_exclusive`）。历史实测并发 → rocprof
抓不到 dispatch（`dispatches=0`），数字直接作废。要并行只能用不同**题**、
不同**卡**的 `harness/parallel_run.py`（每卡一把锁，同题三臂串行）。

**Q4：为什么不是「谁先跑谁占，别人等着」？**
等窗口是**调用方**的事：`--wait` 会阻塞到安静，`run_unit_container.sh` 会降级跑
非-GPU 用例。真臂不会替你等——它被拒一次就返回，让上层调度重排。

**Q5：测试里怎么模拟窗口忙？**
不要真占卡。`test_gpu_window_fix13.py` 用 `monkeypatch` 替换 `sample` /
`running_arms`，标记写到 `tmp_path`（`OPBENCH_GPU_MARK` 覆盖）；
harness 侧 `tests/test_gpu_exclusive.py` 用真实子进程写标记模拟第二个 arm。

---

## 八、验收（离线 + 真实窗口）

| 层 | 用例 | 命令 |
|---|---|---|
| harness（写/删/拒/并发/陈旧/switch） | 18 条 | `cd /workspace/toolkit-opbench && python3 -m pytest tests/test_gpu_exclusive.py -q` |
| tookit（判定/hold/wait/clear） | 25 条离线 + 1 条真实窗口 | `cd /workspace/tookit-skills && python3 -m pytest Plugins/ops/tests/test_gpu_window_fix13.py -q` |
| 脚本层（标记 → `-m` 展开） | 见 §五 `--dry-run` | `bash scripts/run_unit_container.sh --gpu-window` |

真实窗口那条（`test_real_window_when_idle`）**按业主指令真跑**：当前 HCU 空时
`--status` 必须 rc=0，并做一次 ≤1s 的 `--hold` 验证标记写入/清理；窗口忙时
声明式 skip（不是假装通过）。关掉它：`OPS_REAL_GPU_WINDOW=0`。
