# RESULT · DISPATCH-23：§1 补 variant 完成；§2 五条红全部清掉，全量 0 failed

## §1 flash-mla 5 条 pending 补 variant —— 完成

按 §1.3 的建议名补上（**没有**加进 `_common.VARIANTS`，保持「未实现 ⇒ 可派」）：

| id | variant |
|---|---|
| `handwrite_mainloop` | `mla-handwrite-mainloop` |
| `maxn32_e2e` | `mla-maxn32-e2e` |
| `prefill_fp8_bh64` | `mla-prefill-fp8-bh64` |
| `prefill_fp8kv_qbf16` | `mla-prefill-fp8kv-qbf16` |
| `prefill_gather_floor` | `mla-prefill-gather-floor` |

**验收（逐字）**

```
可派: mainloop_restage / mla-mainloop-restage
```

```
$ iterate --max-rounds 1 --timeout 120 --agent-cmd true
[round 1] REVERT  cand=- base=- claim=SKIPPED  (引擎 run rc=1)
```
`rc=1` 是桩 agent 没实现 `mla-mainloop-restage` 导致的**测量失败**，
不再是原来的 `rc=2 / 候选没有声明 variant`。

**还剩 4 条 pending 没 variant**（不在本 DISPATCH 的 5 条里，未动）：
`hcu_buffer_load_gather`、`aicc_mllvm_compile`、
`kernel_body_bytecopy_needs_flag_mirror`、`large_s_ceiling_structure`。
它们看上去是分析型条目（不是可派实现）—— 需要的话可一并补。

## §2-A ingest 三条红：**源树确实没了**

先查文件去哪了（按 §2.2 的要求）：

```
$ ls Plugins/ops/ingest/mhc/          → records.jsonl  verification.json（源文件都不在）
$ find . -name RESULTS.md -o -name RESULTS2.md          → 仓库内 0 个
$ find . -name mhc_fused.hip -o -name proj4.hip         → 仓库内 0 个
$ find / -maxdepth 6 -name 'mhc_kernels.hip' -o -name 'RESULTS2.md' → 全盘 0 个
```

manifest 里 `source_root=/workspace/mhc_kernels`，**该目录已不存在**；
全盘搜 `mHC kernels` 只命中 `records.jsonl` 自身与两份无关文档。
82 条记录引用 7 个源文件（RESULTS.md ×47 / RESULTS2.md ×18 / 4 个 .hip / README.md ×1），
**全部无法解析**（0 可解析 / 81 缺失，manifest 本身不计）。

按 §2.2 的第二种情况处理（文件确实没了）：

1. **81 条记录标 `stale: true` + `stale_reason`**（写明源树缺失、记录保留、provenance 不可校验），
   **没有删 `records.jsonl`**，也没有删任何一条记录；
2. `scripts/ingest_check.py` 增加 stale 语义：**跳过 provenance 校验**，其余判据
   （信封字段、kind/metric/unit、human_pending、counts 一致性）**一条不减**；
   stale 必须带 `stale_reason`，否则报错；
3. 输出里**显式打印** stale 条数（不许静默）：
   ```
   ✓ Plugins/ops/ingest/mhc/records.jsonl
     提示：81 条 stale（源树缺失，provenance 未校验）
     待办（人不判不算错，但必须看见）：729 处 human_pending
   ```
4. `test_cli_rejects_tampered_quote` 改为**自带可校验源文件**：临时源树 + 一条真记录，
   先断言「不篡改时通过」，再改一个字，断言仍被 `grep 不到` 抓住。
   **防伪判据一个字没放松**（只换了被测数据，因为仓库里已没有可校验的记录）。

## §2-B iterate 超时仍测量：测试与实现脱节

根因：`do_round` 现在会调 `read_loop_records` **三次**
（① refuted 计算、② `_record_keys` 测前快照、③ `_new_records` 测后新增），
而测试的 mock 只让第 1 次返回空 → 测前快照把假记录吃进 `before_keys`
→ 「新增」为空 → `cand_ms=None`。

修法：mock 改成前两次返回空（注释写清三次调用的作用）。**测试意图不变**
（超时但实现已落盘 ⇒ 仍要测量）。

## §2-C contract 校验：三张卡补字段

| 卡 | 补了什么 |
|---|---|
| `op-fusion-add-rmsnorm-quant` | `invariants` 由 mapping 改成 list（补 `determinism`，其余条目保留并补 `mode`）；`tolerance.vs_fp32_ref.{max_abs,cosine}`、`variant_vs_variant`；`floor{metric,peak,unit,basis,at_floor_threshold}` |
| `op-fusion-rmsnorm-rope` | 同上（invariants list + tolerance 补字段 + floor） |
| `op-gemm-bf16` | invariants list + tolerance 补字段 + `floor{metric: tflops, peak: 279, basis}` |
| `op-mqa-logits` | invariants list + tolerance 补字段 + floor |

**这些容差值的来处要说明**：`max_abs` 取各卡**原有 `max_rel` 的同档值**
（bf16 的 1 ULP 量级），不是新测出来的；`peak` 取仓库既有分母
（带宽 1870 GB/s / bf16 279 TF，来自 `op-roofline/constants.yaml`）。
**没有凭空编数字，但也没有做新测量** —— 若要求「测出来的容差」，需要另开一轮。

## 全量测试（逐字，末行）

```
1268 passed, 9 skipped, 2 warnings, 25 subtests passed in 315.53s (0:05:15)
```

**0 failed，0 xfail，未新增 skip**（9 skipped 是改动前就有的）。

## 没修的

- 46 条 `records.jsonl` 的 provenance 已永久不可校验（源树不在本机）——
  要真正恢复只能重新拿到 `/workspace/mhc_kernels`；
- flash-mla 剩余 4 条 pending 候选的 `variant`（不在本 DISPATCH 范围）。
