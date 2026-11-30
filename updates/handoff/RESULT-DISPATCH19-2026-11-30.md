# RESULT · DISPATCH-19 阶段 0 完成；阶段 1 按 §2 未执行

## 一、§0.1 改了哪几行（commit 3222c08）

只动 `Plugins/ops/skills/op-moe-gating-curated/bench/ab.py` 的**计时与调用路径**，
计算逻辑一行未动、判据未放宽：

| 点 | 改法 | 行 |
|---|---|---|
| 预绑定 | 新增 `_make_launcher(fn, inp)`：参数 tuple 只在建一次时解析，热路径只调 `launch()` | 56–66 |
| iters | `BATCHED_ITERS = 50`，event_batched 分支 `iters = BATCHED_ITERS`（不再 `max(50, rounds*7)`） | 70, 88 |
| flush 位置 | 未变（原本就在 event 对之外），已在注释里写明 | 97–102 |
| sync 点 | 未变（原本只在末尾 synchronize），三种模式统一用同一 launcher | 94–103, 110, 127 |
| 取值 | median 与 min 都写（原有行为），`rounds` 下限 **3** | 164–168 |

回显：`prebind=yes iters=50 flush=outside sync=end`。

## 二、§0.2 离线自检（不占卡）

```
✓ 口径自检通过 event_batched
  [('pub-decode-128', 50, 0.0330400001257658), ('pub-prefill-8192', 50, 0.03367999941110611)]
```

回显实测（跑在后续会被前置检查拒绝的卡上，未产生任何测量）：

```
prebind=yes iters=50 flush=outside sync=end
[preflight] 卡状态：✗ 没有干净卡（HCU2=81.2%）
✗ 前置检查未全过 —— 加 --skip-preflight 可强制继续，但测出的数字不可信
```

## 三、§0.3 `scripts/bench_abba.sh`

已写好并 `bash -n` 通过。行为：`bash scripts/bench_abba.sh <GPU> [轮数]`，
顺序 `A→D→C→C→D→A`，每步记 `sclk` 与 `HCU`，开头 `HCU≥60%` 直接拒绝（退出码 3），
结束时汇总每格 median。

## 四、§1 阶段 1：**未执行**，按 §2 表

检查时刻：8 卡 HCU = `100 100 46.9 78.1 100 84.4 84.4 81.2`。
最低的卡 2 也在 **20–60% 区间 ⇒ 「不跑，只做阶段 0」**；其余全 ≥60%。
没有任何卡满足「<20% 且无他人进程」，因此**不换卡硬塞**。

## 五、一个必须提前说清的预期

本次对齐去掉的是 **外层参数拼装**（`isinstance` / 切片 / `fn(*args)` 展开），
实测这部分只有 ~1–2 µs。`RESULT-DISPATCH18` 里量到的 **12 µs 在卡片 runner 内部**
（`_common._skillhub_runner` 每轮的 `int(shape)` / `str(device)` / 建键 / dict 查），
它在本次授权范围之外（授权仅限 `bench/ab.py`）。
⇒ 对齐后 C 的数**会降一点，但不会降到 A/D 的水平**；要消那 12 µs 必须动 `_common.py`。

## 六、顺带发现（未动）

`Plugins/ops/engine/templates/ab_generic.py` 是新卡的生成模板，仍是
`max(3, rounds*7)` 的旧协议。**新建的卡不会继承这次对齐**。
它属于 `engine/**`（cron 允许），但不在本次授权文字里，故未改 —— 需要一句确认。

## 七、未做

未改判据、未 kill 他人评测、未 amend；`_call` 保留（不再被热路径调用），
供其它卡/工具以旧签名引用。
