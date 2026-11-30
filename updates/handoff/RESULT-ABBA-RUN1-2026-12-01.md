# RESULT · 第一次自动 ABBA：窗口不干净，整批作废；顺手修掉放行门槛

## 一、发生了什么

01:29 后台观察等到卡 4 低于 20%，自动起跑 `scripts/bench_abba.sh 4 3`（A→D→C→C→D→A）。
跑的过程中整机又被人压上来，`HCU` 从 0 一路到 73.4%，**不是同一状态**。

`results/abba_sclk.log` 的采样：`59.4 → 73.4 → 20.3 → 9.4 → 40.6 → 59.4 → 51.6 → …`
全程 `sclk=1350`（未变）。

C 臂 6 次里有 **3 次被前置检查拒绝**（`✗ 没有干净卡（HCU4=45.3%）`），
只有 2 个完整轮次落盘。

## 二、根因（是我们的门槛写错了，不是运气）

`bench_abba.sh` 开头的守卫写的是 **`HCU ≥ 60%` 才拒绝**，而 DISPATCH-19 §2 的规则是
**只有 `<20%` 才允许跑**（20–60% 也不跑）。于是 59.4% 被放行了。

**已修**（commit 见 §五）：

- 起点守卫改成 `≥20%` 直接拒绝；
- 每一步开跑前 `wait_idle`：60 s 内回不到 `<20%` 就中止整轮（退出码 4）。

修复后实测：

```
$ bash scripts/bench_abba.sh 4 1
✗ 卡 4 在 r1/A 前 60 s 内没有回到 <20% —— 整轮中止（§2）
rc=4
```

## 三、这批数为什么不作数（附录，仅供核对，不得引用）

| 臂 | 档 | 值（µs） |
|---|---|---|
| A | decode-128 | 8.64 / 8.64 / 8.64（三次完全相同，且有两次在 HCU≈50% 下跑出） |
| A | prefill-8192 | 22.24 ×3 |
| D | decode-128 | 17.28 / 19.36 / 21.20 |
| D | prefill-8192 | 31.28 / 24.08 / 24.96 |
| C/skillhub | decode-128 | 18.16 / 23.68（仅 2 轮） |
| C/triton | decode-128 | 24.16 / 28.96（仅 2 轮） |
| C/skillhub | prefill-8192 | 25.04 / 26.48 |
| C/triton | prefill-8192 | 28.72 / 25.84 |

按 §3 六条：第 1 条（同一窗口）形式上满足；**第 2 条（sclk 波动）满足；
第 5 条（3 次方向一致）C 只有 2 轮、不满足**；第 6 条（|Δ|>3×MAD）无法判定。
**结论：INVALID，不作任何排名。**

## 四、能说的与不能说的

- 能说：预绑定后的 C 路径**能正常跑通**，`prebind=yes iters=50 flush=outside sync=end`
  每次都打印，`caliber.wrapper=prebound` 已落盘（见 `results/abba_1_C.json`）。
- 不能说：「C 比 A/D 慢 x%」「三臂打平」——窗口不干净，任何比值都是混合状态。

## 五、提交

- `scripts/bench_abba.sh`：守卫 `≥20%` 拒绝 + 每步 `wait_idle`（本次）
- 本文件

## 六、按 INSPECT-0300 复查两处「可疑数据」——一处是真问题，一处是解析假象

### 6.1 A 的三次 8.64 完全相同：**根因找到，A 的 JSON 根本不是当场测量**

`arm-A/.../scripts/bench_std.py:119`：

```python
if os.path.exists(os.path.join(ROOT, "results", "final_stats.json")):
    fs = json.load(open(...))
    for sh in payloads["triton"]:
        st = fs.get(str(sh["axes"]["M"]))
        if st:
            sh["median_ms"] = st["median_of_medians"] / 1e3
            sh["min_ms"] = st["best_min"] / 1e3
```

而 `results/final_stats.json` 存在：

```json
"128":  {"median_of_medians": 8.63999966531992, "best_min": 6.719999946653843}
"8192": {"median_of_medians": 22.23999984562397, "best_min": 20.800000056624413}
```

⇒ **A 臂写出的每一份 `bench_std.json` 都会被替换成这两个历史常数**，
无论当时机器什么状态。这就是三次「恰好 8.64」的全部原因。

它当场打印的 `[triton] ... median=` 行**才是实测**。从三份 log 取出的真值：

| 轮 | decode-128 | prefill-8192 |
|---|---|---|
| r1 | 15.52 µs | 28.48 µs |
| r2 | 9.44 µs | 24.96 µs |
| r3 | 17.60 µs | 24.00 µs |

**两个后果**：
1. 三臂表里 A 的 8.64 / 22.24 **不是测量**，是一个早就写好的常数 —— A 那一列作废；
2. 我们 `bench_abba.sh` 的汇总原先读 JSON，所以把常数当成了 A 的结果 —— **已修**：
   A 只从 console log 的 `[triton]` 行取数（见 §七）。

### 6.2 C 的「两次 0.00、两次缺文件」：是解析假象，不是空文件

- `abba_1_C.json`、`abba_3_C.json` **都是满的**（含 `runs[].variants[].ms` 与 `min_ms`）；
- `abba_2_C.json` **不存在** —— C 臂 preflight 拒绝时 `return 2`，**在写文件之前就退出**，
  所以没有「空文件落盘」这回事；
- 那两个 0.00 来自用「`shapes[].median_ms`」去读 C 的 JSON —— C 的适配器没有这个键
  （它是 `runs[].variants[].ms`），取不到就成 0。

⇒ 该项**无需修**；需要修的是读法。汇总脚本本来就是对 C 单独走 `runs` 分支的。

## 七、`scripts/bench_abba.sh` 的两处加固（本次）

1. A 的汇总改为**只读 log 里的当场打印值**，并在注释里写明 JSON 被覆盖的原因；
2. 注释里记录「C 无 `shapes[].median_ms`」以免再被误读。

## 八、下一步

重新挂观察，只有 **整段 3 轮都 <20%** 才跑；跑前记录 `sclk` 与 `HCU` 序列。
若连续两次都因占用中止，就改为「等业主给一个整段空窗」，不再自动重试。
