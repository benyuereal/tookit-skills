# RESULT-D21 · 2026-12-01 · 三张卡补可派候选（不占 GPU）

> 对应 `updates/handoff/DISPATCH21-2026-12-01.md` §2。
> 本次**没有**跑 GPU 任务：未执行 `iterate.py` / `loop.py run` 的真实测量。

## §0 结论

三张卡的 `next_candidate()` 均返回非 None，且都通过 `loop.py run` 的三个前置门
（bottleneck / done_when / direction 预算）与（有 roofline 时的）动作类门：

```
op-gemm-fp8 → tilelang_preshuffle
op-fusion-rmsnorm-rope → hip-fused-single-pass
op-flash-mla → maxn32_registered
```

## §1 三张卡的新候选

| 卡 | 新候选 id | variant（不在 VARIANTS） | direction | expect | confidence |
|---|---|---|---|---|---|
| op-gemm-fp8 | `tilelang_preshuffle` | `tilelang-preshuffle` | `tilelang-preshuffle-path` | `-10%` | low |
| op-fusion-rmsnorm-rope | `hip-fused-single-pass` | `hip-fused` | `fusion-boundary` | `-25%` | low |
| op-flash-mla | `maxn32_registered` | `maxn32` | `shorten-max-chain` | `-11%` | medium |

已实现清单（`_common.VARIANTS`，来自 `implemented_variants()` 实测）：

- op-gemm-fp8：`tilelang / tilelang-rs / aiter / hand-hip`
- op-fusion-rmsnorm-rope：`ref-heavy / torch-unfused`
- op-flash-mla：`tilelang / tilelang-prefetch / flash_mla / hip-glm / fp8-bh64 / fp8-bh64-qonly`

三个新 variant 均不在各自清单里。

### 1.1 expect_basis（摘要）

- **gemm-fp8**：aiter opus 在 prefill-8k 实测 5.786 ms = 47.6 TF，仅 nominal 560 的
  8.5%（`results/prefill-8k-aiter.json`）；preshuffle 省运行期布局转换 + k_pack=2，
  保守取 -10%（≈52.9 TF）。未在本机实测。
- **fusion-rmsnorm-rope**：`contract.traffic` 融合 2 读 2 写 vs 未融合 3 读 3 写，
  字节比 4/6=0.667（理论 -33%）；扣单趟 kernel 的归约/发射开销取 -25%。
  未在本机实测。
- **flash-mla**：ledger §二 30 实测三个 SKV 档位一致 -11.7~-11.9%（非逐位一致）；
  本候选只补「把 xform 收进仓库并注册成可跑变体」，取 -11% 作下沿。
  未在本仓复跑。

## §2 验证输出（逐字）

### 2.1 next_candidate

```
op-gemm-fp8 → tilelang_preshuffle
   variant= tilelang-preshuffle  direction= tilelang-preshuffle-path  expect= -10%
op-fusion-rmsnorm-rope → hip-fused-single-pass
   variant= hip-fused  direction= fusion-boundary  expect= -25%
op-flash-mla → maxn32_registered
   variant= maxn32  direction= shorten-max-chain  expect= -11%
```

### 2.2 loop.py run 前置门（按新 tag 逐个卡片）

```
== op-gemm-fp8 → tilelang_preshuffle tag_declared= True
   bottleneck: []
   done_when : []
   budget    : []
   allowed_actions: None cand.action_class= raise-issue-rate => skip(no roofline)
== op-fusion-rmsnorm-rope → hip-fused-single-pass tag_declared= True
   bottleneck: []
   done_when : []
   budget    : []
   allowed_actions: {'reuse-across-iter', 'reduce-bytes', 'improve-locality'} cand.action_class= reduce-bytes => True
== op-flash-mla → maxn32_registered tag_declared= True
   bottleneck: []
   done_when : []
   budget    : []
   allowed_actions: None cand.action_class= reduce-flops => skip(no roofline)
```

### 2.3 expect 质量

```
✓ op-gemm-fp8              1 个候选，1 条可校准
✓ op-fusion-rmsnorm-rope   4 个候选，1 条可校准
✗ op-flash-mla             （仍是既有两条散文 expect：prefill_fp8_bh64 / prefill_gather_floor）
```

flash-mla 的 ✗ 是**本次之前就存在**的，与新增的 `maxn32_registered` 无关
（新候选是数值 `-11%`，已计入可校准）。

### 2.4 回归

```
python3 -m pytest Plugins/ops/tests/ -q -k "card or schema"
4 failed, 113 passed, 4 skipped, 1090 deselected  （与改动前基线完全一致）
```

4 条失败均为既有问题（test_card_index 参考路径 / test_check_card_semantics D8 /
test_ingest_check schema 文件 / test_ratio_kind atlas 卡缺 kind），本次未新增失败。

```
python3 -I scripts/card_sync.py --check
✓ 5 个位置一致（只检查，未写）
```

## §3 超出「只追加候选」的一处必要改动

`iterate.py` 每轮实际调 `loop.py run <tag>`，而 `loop.py run` 的**第 3 步门**
（`bottleneck_problems`）会拒绝没有 bottleneck 记录的卡。改动前实测：

```
op-gemm-fp8   bottleneck: ['缺 bottleneck 记录：先做第 3 步 ...']
op-flash-mla  bottleneck: ['缺 bottleneck 记录：先做第 3 步 ...']
```

这会让下一步的 3 轮迭代在第一轮就 rc=2，候选虽在队列里却跑不起来。因此我在
这两张卡的 `candidates.yaml` 里补了 `bottleneck` 块（fusion 已有 `roofline.json`，
未改）：

- **op-gemm-fp8**：`bound: compute`。依据是卡内 `contract.yaml` 自己的分档
  （M≥128 算力型）与本卡实测 `results/prefill-8k-aiter.json`（47.6 TF = nominal 8.5%）。
- **op-flash-mla**：`bound: mixed`。依据是 `refuted:cross_head_kv_reuse_g64` 里的
  实测：DRAM 348 MB / 1724 GB/s = 202 µs，只占实耗 693 µs 的 29%（MBU 26.9%，
  无单元打满）——两个地板都没顶到，按 `bound-to-class.yaml` 的定义就是 mixed。

两处证据都来自卡内已有实测，未新造数字；也未改 scorecard 判据或 `MEASURED_BASELINE`。

## §4 未做 / 下一步

- 未跑 GPU：`iterate.py` / `loop.py run` 的真实测量留给 DISPATCH21 §3。
- 三个新变体都还需要 agent 实现并注册到 `_common.py`（候选的 `note` 写明了落点）。
- op-flash-mla 仍有两条既有散文 expect；不在本次范围，未动。
