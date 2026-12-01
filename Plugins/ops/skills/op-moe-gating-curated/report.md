# op-moe-gating-curated — 实测报告（由 loop.py 生成）

> 本文件由 `loop.py run` 用**实测数据**生成；判定与数字都可回溯到
> `op-moe-gating-curated/runs/loop/*.jsonl`。

## 1. 落到的实现

- 变体名：`triton-fused`
- 适配器：`op-moe-gating-curated/bench/ab.py`（`_common.get_runner` 分派）
- 口径：`event_batched`（**不可 claim**）

## 2. 实测耗时

| 项 | 值 |
|---|---|
| 基线（base） | 0.0340 ms（MAD 0.0000） |
| 本实现（cand） | 0.0350 ms（MAD 0.0000） |
| Δ | +3.06%（在噪声内，不建议据此下结论） |

## 4. 正确性

- qscale=1：max_abs=5.960e-08，max_ulp=0.00，cosine=1.0000000，nonfinite=0
- 容差：0.01
- **acc_ok=True**

## 5. 引擎判定

- `decision` = **None**
- 理由：None

## 6. 复跑

```bash
/usr/bin/python3 -I /workspace/tookit-skills/Plugins/ops/engine/loop.py -C /workspace/tookit-skills/Plugins/ops/skills/op-moe-gating-curated run triton-fused --bench-std /workspace/tookit-skills/results/bench_std.json
```
