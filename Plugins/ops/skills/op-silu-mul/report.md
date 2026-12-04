# op-silu-mul — 实测报告（由 loop.py 生成）

> 本文件由 `loop.py run` 用**实测数据**生成；判定与数字都可回溯到
> `op-silu-mul/runs/loop/*.jsonl`。

## 1. 落到的实现

- 变体名：`vec0`
- 适配器：`op-silu-mul/bench/ab.py`（`_common.get_runner` 分派）
- 口径：`event_isolated`（可 claim）

## 2. 实测耗时

| 项 | 值 |
|---|---|
| 基线（base） | 0.5893 ms（MAD 0.0005） |
| 本实现（cand） | 0.2243 ms（MAD 0.0011） |
| Δ | -61.93%（显著） |
## 3. 逐档耗时（**每档独立，禁止跨档对比**）

| 档位 | base (ms) | 本实现 (ms) | Δ |
|---|---|---|---|
| `s0` | 0.5893 | 0.2243 | -61.93% |

> ⚠️ 各档 base 不同，**只能同档内比 Δ**；不许拿 4096 的数比 2048。


## 4. 有效流量与达成率

| 项 | 值 |
|---|---|
| 地板 | 116.4 µs（来源 `atlas`） |
| 实测 | 136.6 µs |
| 达成率 | 85.2% |
| 判定 | `structural` |

分母依据：memory 地板 116.4 us（rw_2to1 档 1730 GB/s（confidence=high））；binding=memory；实测 136.6 us

## 5. 正确性

- qscale=1：max_abs=3.123e-02，max_ulp=0.50，cosine=0.9999987，nonfinite=0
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
python3 -I Plugins/ops/engine/loop.py -C Plugins/ops/skills/op-silu-mul run vec0-single-pass --report Plugins/ops/skills/op-silu-mul/report.md --deliver Plugins/ops/skills/op-silu-mul/results/bench_std.json
```

## 9. 下一步

引擎建议：`report` —— 冠军 'vec0' 已定（0.2191 ms，ACCEPTED_VS_TASK_BASELINE），但交付物缺 report.md —— 报告和数字并列是硬交付物，缺它按未完成。先补，别开新一轮 （另外：首轮冠军（ACCEPTED_VS_TASK_BASELINE）不进入晋升：晋升要求「赢过当前最强」，而这张卡还没有当前最强可比 —— `can_promote` 会拒绝，所以不给这条命令；沉淀（sediment）后下一轮才有真参照）

```bash
python3 -I /workspace/tookit-skills/Plugins/ops/engine/loop.py -C /workspace/tookit-skills/Plugins/ops/skills/op-silu-mul run vec0 --report /workspace/tookit-skills/Plugins/ops/skills/op-silu-mul/report.md
```

## 2026-12-05：HIP 版实测与 Triton 打平（略输），方向不成立

| 实现 | 耗时 | 带宽 | 占 R2W1 (1730) |
|---|---|---|---|
| Triton 融合 vec4 | 152.7 µs | 1322 GB/s | **76.4%** |
| HIP grid-stride, 16B 向量, U=1 | 154.9 µs | 1300 GB/s | 75.1% |
| HIP U=4 | 228.1 µs | 883 GB/s | 51.0% |
| HIP U=8 | 400.2 µs | 503 GB/s | 29.1% |
| torch silu*x2 | 354.7 µs | 568 GB/s | 32.8% |

- 数值两边完全一致：对 fp32 参考 maxerr 都是 3.12e-2（bf16 舍入）。
- UNROLL 4/8 掉速是寄存器压力（每线程 8 个 float4 + 索引），不是带宽问题。
- grid cap 16/32/64/128 单调变差（1237→1170 GB/s）：这个算子是**纯带宽**，
  多波次持久化没有收益，一次铺满更快。
- ⇒ **Triton 已把这条 2:1 流量的 76% 吃干**，剩下的 24% 不是「换个语言」能拿到的。
  实现留在 `kernels/silu_vec4.hip` 供复核，不注册为变体。
- 分母提醒：torch 的 568 GB/s 是 elementwise 派发开销，**不能当基线**。
