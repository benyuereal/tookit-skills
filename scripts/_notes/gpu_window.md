# gpu_window - module notes (verbatim from scripts/gpu_window.py module docstring)

gpu_window —— 统一回答「现在能不能跑 GPU」的唯一小工具（FIX13）。

## 为什么需要它（attempt-67 实测，2026-12-06）

attempt-67 真臂出现 `rule_id=gpu.busy`（samples `100,100,0`）**不是外部租户**，
是**我们自己**的后台 `pytest` / roofline 子进程把 8 张卡吃满。真臂在量的时候，
任何进程（包括本仓库的测试）再往同一张卡上派活，都会把 HCU 打抖 →
数字不可比、甚至整轮 0 记录（见 `updates/handoff/FIX10-NOTES.md`）。

所以需要一个**跨仓、跨进程、机器可读**的窗口查询入口：

  · harness `harness/launch.py` 起真臂时写**独占标记**；
  · 本脚本读标记 + 采 `hy-smi` + 看有没有 arm 进程，回答「现在能否跑 GPU」；
  · `scripts/run_unit_container.sh` 与 pytest 的 `gpu`/`env` 用例据此**自动避让**；
  · agent/脚本用 `--wait` 等窗口、用 `--hold` 占窗口，不再各写一套 `sleep + hy-smi`。

## 独占标记契约（两仓共读，路径与字段是契约，别各改各的）

```
/tmp/opbench-gpu-exclusive.json          # OPBENCH_GPU_MARK 可覆盖（测试/换根）
{
  "schema": 1,
  "kind": "arm",                          # arm（harness 真臂）| hold（本脚本 --hold）
  "arm": "C", "task": "moe-layer-l1",
  "device": 0,                            # 绑的卡号；未定时为 null/"auto"
  "pid": 12345, "ppid": 1, "host": "node3",
  "ts": "2026-12-06T15:00:00+08:00", "epoch": 1790000000.0,
  "cmd": "...", "reason": "..."
}
```

活跃判据：**pid 还活着**（且 host 一致；跨主机无法验 pid → 保守当活跃）。
pid 不在了 = **陈旧标记**：不阻塞（打印 WARN，`--clean-stale` 可清），
因为硬杀 / OOM 之后标记文件会残留，不能把下一轮堵死。

## 可用窗口判据（业主 2026-12-06 明确指令）

> 只要 `hy-smi` 显示 HCU 未被占用（无其它 arm/opb 进程），就可以直接用 GPU。

落实成三条**全部满足**才算可用：

1. 没有**活跃**独占标记（即没有别的真臂/工具在测量）；
2. 没有 `harness/launch.py` / `opbench-node/bin/claude` 真臂进程在跑；
3. `hy-smi` 连续 2 次采样的 HCU 都 < 10%（`WINDOW_PCT`；与 ab.py 前置检查
   `scripts/gpu_guard.py::MAX_UTIL` 同阈值；引擎快速拒测阈值 20% 另见
   `Plugins/ops/engine/gpu_window.py::CONTENTION_PCT`）。

读不到 `hy-smi` 时**放行**（`known=false`）——不把环境问题当窗口问题（FIX10 同语义）。

**独占标记是保护真臂测量，不是禁止别人用卡**：没有标记 + HCU 空 = 任何人可用。

## 用法

```bash
python3 -I scripts/gpu_window.py --status               # 能不能跑（人读）
python3 -I scripts/gpu_window.py --status --json        # 机器读
python3 -I scripts/gpu_window.py --status --quiet       # 只在被占时输出（脚本用）
python3 -I scripts/gpu_window.py --wait --timeout 600   # 等安静窗口（默认 600s）
python3 -I scripts/gpu_window.py --hold --seconds 300 --task moe-layer-l1 --arm C
python3 -I scripts/gpu_window.py --hold -- python3 bench.py   # 占窗跑命令，结束即释放
python3 -I scripts/gpu_window.py --clear --force        # 清掉（含陈旧）标记
```

## 退出码（脚本据此分流）

| 码 | 含义 |
|---|---|
| 0 | 可用（窗口安静 / 无活跃标记） |
| 3 | 不可用（标记活跃 / 有 arm 进程 / HCU 超阈值 / --wait 超时） |
| 2 | 参数或环境错误（例如 --hold 抢不到标记） |
| 1 | 意外异常 |

## 环境变量

    OPBENCH_GPU_MARK             标记文件路径（默认 /tmp/opbench-gpu-exclusive.json）
    OPS_GPU_WINDOW_PCT           可用窗口 HCU 阈值（默认 10）
    OPS_GPU_WINDOW_SAMPLES       采样次数（默认 2）
    OPS_GPU_RETRY_AFTER_S        建议重试间隔（默认 60，与 FIX10 同名）
