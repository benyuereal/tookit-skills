# RESULT · 三臂表的分母错了：A/D 的 8.6–8.9 µs 同脚本同卡复现不出来

> 触发：`RESULT-DISPATCH17 §4.1` 把「本引擎 33–47 µs vs opbench 8.6–8.9 µs」
> 归因为**引擎测量膨胀**。本轮用 A/D **自己的脚本、自己的实现**在同一张空卡上重测，
> 该假说被推翻。

## 一、决定性实验（GPU 4，空载 0%，2026-11-30 20:0x）

| 测量 | 命令（原脚本，未改一行） | decode-128 |
|---|---|---|
| D 臂提交的实现 | `arm-D/.../scripts/bench_std.py --iters 50 --warmup 10 --rounds 3` | **28.48 µs**（轮中位 32.48/28.16/28.48） |
| D 臂（隔一次再测） | 同上 | **23.20 µs** |
| A 臂提交的实现 | `arm-A/.../scripts/bench_std.py`（其交付的 `[triton]` 路径） | **27.84 µs**（p10 19.4 / p90 33.4） |
| **落盘值（13:31–13:33）** | 同一批文件 | **A 8.64 / D 8.88 µs** |

同一份脚本、同一张卡、同样的 50 iters + 10 warmup + 32 MiB flush：
**落盘值 8.88，现在复现 23–28 µs。** 不是引擎的问题 —— 是**时间窗口**的问题。

## 二、时间窗口证据

```
arm-A/results/bench_std.json   11-30 13:33   8.64 / 22.24 µs
arm-D/results/bench_std.json   11-30 13:31   8.88 / 22.08 µs
arm-C/results/bench_std.json   11-30 19:29  33.04 / 33.68 µs
```

三臂表把 **13:31 的 A/D** 和 **19:29 的 C** 放进一张表。两侧相隔 6 小时，
而同一脚本在这两个时点的读数差 3 倍以上 ⇒ 该表**不可用于排名**。

## 三、同窗口重测（20:0x，GPU 4，全部本机现场跑）

| 臂 | 路径 | decode-128 | prefill-8192 |
|---|---|---|---|
| A | 自己的 bench_std.py（`[triton]`） | 27.84 µs | 26.88 µs |
| D | 自己的 bench_std.py | 23.20–28.48 µs | 24.08 µs |
| C | 卡内 `ab.py --measure-mode event_batched`（base 与 cand 同批） | **41.68 / 43.28 µs**（cand/base） | 38.64 / 40.64 µs |

⇒ 真实差距是 **~1.5–1.8×**，不是 4–5×；而且 1.5× 里有可归因的部分，见 §4。

## 四、剩余 1.5× 的根因（已定位到具体调用层）

同一进程内逐层剥离（同协议、同 50 iters、同 flush）：

| 每轮调用的东西 | decode-128 median | min |
|---|---|---|
| 卡内路径（`_call` → `_skillhub_runner` → entry） | 40.8 µs | 33.4 |
| 去掉 `_call`，直接 `_skillhub_runner` | 42.9 µs | 34.9 |
| 绕开 `_skillhub_runner`，直接调 pybind（entry 内部） | **27.5 µs** | **17.4** |

- `_call` 本身**不花钱**（0–2 µs，在噪声内）；
- 13–15 µs 全部来自**卡内 runner 包装**：每轮 `int(shape)` ×2、`str(device)`、
  tuple 建键、dict 查，再叠加 entry 自己的同类工作。
- 机制：`start.record()` 与 kernel 入队之间的 host 时间**直接落在 event 窗口里**
  （GPU 空转等 host）。D 臂脚本的 `[triton_jit]` 一栏 84.8 µs 是同一机制的极端例。
- 旁证：D 臂自己的脚本 `device (graph) 4.88 µs / CPU entry 9.50 µs`，
  协议值 23–28 µs —— **连他们自己的脚本也量不到 8.9**。

**这不影响引擎内 A/B 的比值**（base 与 cand 走同一层包装，两边同付），
但**绝对 µs 不能与 A/D 自己报的数并列**。

## 五、判定

1. **三臂排名继续作废**（DISPARTCH17 的 INCONCLUSIVE 不变，且现在连分母都换了）；
2. `RESULT-DISPATCH17 §4.1`「引擎测量膨胀」**撤回**：引擎与 A/D 同脚本同窗口同量级；
3. 引擎内 A/B 结论不变：3 次重复全部 `sig=False` ⇒ **测不出显著差异**。

## 六、可做但需授权（都在 `skills/**`）

1. `python3 -I scripts/card_sync.py --card moe-gating-curated`（D4 4→5，消 9 条新红）；
2. 卡内 `bench/ab.py` 的 event_batched 热路径**预绑定**（把 §4 的 13–15 µs 拿掉，
   与 A/D 脚本的调用层对齐）—— 只影响绝对数，不改变 A/B 比值。

## 七、测试

全量：**21 failed / 1222 passed**，与 `RESULT-DISPATCH17 §6` 同一集合，**未新增红**。
