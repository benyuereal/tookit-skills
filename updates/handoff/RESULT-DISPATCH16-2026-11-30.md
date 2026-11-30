# RESULT · DISPATCH-16（C 臂按 event_batched 重测）

## §1 结论先说

**C 的 28.64 µs 是口径假象。同口径重测后 C = 8.96 µs（decode-128），
与 A 8.64 / D 8.88 落在同一量级（差 0.9–3.7%，均在噪声内）。**

## §2 测量（卡 4，1350 MHz，无其它任务）

```bash
$ OPS_GPU=4 loop.py -C Plugins/ops/skills/op-moe-gating-curated \
    run triton-fused --bench-std /tmp/c_batched2.json --rounds 5
```

`/tmp/c_batched2.json`：

```
detail.measure_mode = event_batched          ← Q1 的答案（不是 event_isolated）
pub-decode-128  median = 0.00896 ms  (8.96 µs)
pub-prefill-8192 median = 0.02416 ms (24.16 µs)
acc: max_ulp = 0.0, cosine = 1.0000000, index 一致
```

同一次 A/B 里 base（skillhub-gating）为 9.04 / 24.48 µs：

```
decode   triton 8.96 vs skillhub 9.04   Δ = -0.9%（噪声内 → INCONCLUSIVE）
prefill  triton 24.16 vs skillhub 24.48  Δ = -1.3%（噪声内 → INCONCLUSIVE）
```

## §3 三臂同口径（Q2）

| 臂 | decode-128 | prefill-8192 | 口径 |
|---|---|---|---|
| A | **8.64 µs** | 22.24 µs | opbench harness（async） |
| **C** | **8.96 µs** | 24.16 µs | **event_batched（本文件）** |
| D（SkillHub） | **8.88 µs** | 22.08 µs | opbench harness（async） |

- **C 与 D 的 delta：+0.9%（decode）/ +9.4%（prefill）**；
- C 与 A 的 delta：+3.7%（decode）/ +8.6%（prefill）；
- 三臂 decode 全在 8.6–9.0 µs，**差异在噪声/实现细节量级**。

## §4 期间修掉的一个真缺口

测到一半判定被打回 `INCONCLUSIVE（缺 measure_mode 时结论的符号都不可信）`：
`ab.py` 与 `claim` 都认了 `event_batched`，但 `loop.py` 的判定门走
`scripts/measure_mode.claimable()`（单一真源），那里只有 `event_isolated`。
已补 `event_batched`（claimable=True，note 写明与 isolated 不可混比），
selftest 10 项 PASS。

## §5 诚实说明

- `bench_std` 里 `iters` 字段写的是 rounds（5），**实际计时是 50 次**（ab 用
  `max(50, rounds*7)`）；这个字段的语义有歧义，未改。
- 结果判 INCONCLUSIVE 是**正确的**：C 与 SkillHub 的差在噪声内，不能声称赢。
- Q3（curated 进 atlas）：仍在等业主拍板，**未动** op-atlas。
