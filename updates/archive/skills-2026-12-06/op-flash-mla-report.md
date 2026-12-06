# op-flash-mla — 实测报告（由 loop.py 生成）

> 本文件由 `loop.py run` 用**实测数据**生成；判定与数字都可回溯到
> `op-flash-mla/runs/loop/*.jsonl`。

## 1. 落到的实现

- 变体名：`hip-glm-maxn32`
- 适配器：`op-flash-mla/bench/ab.py`（`_common.get_runner` 分派）
- 口径：`event_isolated, per-iter sync`（可 claim）

## 2. 实测耗时

| 项 | 值 |
|---|---|
| 基线（base） | 0.2403 ms（MAD 0.0003） |
| 本实现（cand） | 0.2266 ms（MAD 0.0002） |
| Δ | -5.73%（显著） |
## 3. 逐档耗时（**每档独立，禁止跨档对比**）

| 档位 | base (ms) | 本实现 (ms) | Δ |
|---|---|---|---|
| `decode-glm53@s32` | 0.2403 | 0.2266 | -5.73% |

> ⚠️ 各档 base 不同，**只能同档内比 Δ**；不许拿 4096 的数比 2048。


## 4. 有效流量与达成率

| 项 | 值 |
|---|---|
| 地板 | 2583.9 µs（来源 `atlas`） |
| 实测 | 230.2 µs |
| 达成率 | 1122.5% |
| 判定 | `below_floor` |

分母依据：memory 地板 2583.9 us（r_only 档 1870 GB/s（confidence=high））；binding=memory；实测 230.2 us

## 5. 正确性

- qscale=1：max_abs=8.685e-04，max_ulp=0.00，cosine=0.9999979，nonfinite=0
- 容差：0.01
- **acc_ok=True**

## 6. 引擎判定

- `decision` = **ACCEPTED_VS_TASK_BASELINE**
- 理由：

## 7. 依据（工具输出）

<!-- 若本轮调过 kernel_trace / pmc_counters / isa_probe / att_trace，
     把原始关键数字贴在此处；未调则写「未调用工具」。 -->
未调用工具

## 8. 复跑

```bash
python3 -I Plugins/ops/engine/loop.py -C Plugins/ops/skills/op-flash-mla run hip-glm-maxn32 --s 32 --base-impl hip-glm --report Plugins/ops/skills/op-flash-mla/report.md
```

## 9. 下一步

引擎建议：`implement` —— 冠军 'hip-glm-maxn32' 已定（0.2302 ms，ACCEPTED_BITEXACT），12 类产物链已齐、交付物齐 —— **不许收工**（判据是 roofline 目标，不是跑赢基线）：目标未达标 —— 还差：带宽 28.9% / 目标 85%（差 56.1pt）；达成率未知（roofline 缺 achieved_tf/achievable_tf ⇒ 达成率算不出）。按 manual_steps 换结构继续压，直到触顶或达标

```bash

```
