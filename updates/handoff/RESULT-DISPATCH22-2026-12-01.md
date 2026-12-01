# RESULT · DISPATCH-22：§1/§2 完成并通过验收；§3 清红 19→5（余下 5 条已逐条定性）

## §1 D4 防灌水 —— 通过

**实现**（`scripts/scorecard.py::ledger_rounds`）：轮标题数与决策词取小，**再减掉
SKIPPED 轮**。SKIPPED 的机器标记就是 `cand=None` / `cand=-`（agent 没跑 / 引擎
run 失败）。逐块判，**不是全文匹配** —— 否则别的块里的数字会替 SKIPPED 轮作证。

**V1（逐字）**

```
$ python3 -I scripts/scorecard.py --json --no-pytest | ...
D4= 7 D= 6.3
```

**V2（逐字）**

```
$ python3 - <<'PY'   # 有实测的卡仍计入
  fused-add-rmsnorm        7
  moe-gating-curated       8
  gemm-fp8                 4
  fusion-rmsnorm-rope      3
  flash-mla                0
PY
```

**V3 变异验证（逐字）**

```
  before=4  after(+1 SKIPPED 轮)=4  => 不变 ✓
```
做法：把 `op-gemm-fp8` 的 ledger 复制到临时目录，追加一条
`### 轮 99 / 判定 stalled / 测量：cand=None`，计数不变。**没动仓库里的台账。**

## §2 flash-mla 补 variant —— 通过

三条 pending 候选补了 `variant:`：`mainloop_restage → mla-mainloop-restage`、
`maxn32 → mla-maxn32`、`bm64_vgpr_squeeze → mla-bm64-vgpr-squeeze`；
`_common.py` 的 `VARIANTS` 未加（保持「未实现 ⇒ 可派」）。

**V2（逐字）**

```
可派: mainloop_restage / mla-mainloop-restage
```

iterate 不再报 `候选 'mainloop_restage' 没有声明 variant`（rc=2 消失）；用
`--agent-cmd "true"` 跑一轮，引擎正常进入测量阶段（rc=1 是因为 `true` 没实现
`mla-mainloop-restage`，属于预期）。

## §3 清红：19 → 5

已修（12 条）：

| 测试 | 修法 |
|---|---|
| `test_evidence` ×3 / `test_baseline_ref` / `test_depth_rules` | 重新生成 `gaps.md`；curated 的 evidence sha256 更新（哈希不符 1→0） |
| `test_card_index` | 3 个 references 里的 `op-sparse-mla/*` 改指 `op-flash-mla/*` |
| `test_doc_links::path_token` / `test_ops_gate::settings_matcher` | gate 配置搬进 `Plugins/ops/hooks/hooks.json`（matcher 仍是 `Bash\|Write\|Edit`），文档与测试同步；不再引用不存在的 `.claude/settings.json` |
| `test_check_card_semantics` | 标识符扫描补 `def` 名与 `#` 注释（Triton 源是 .py，原来只认 `//`） |
| `test_ratio_kind` | curated 补 `ratio{kind,value,vs,unit}` |
| `test_check_expect` | 3 条散文 expect 标 `expect_confidence: low` + 补 `expect_basis` |
| `test_ingest_check::test_mapping_files_exist` | `field_mapping` 指向存在的 loop jsonl |
| `test_refute_mechanism` | 裸 list 归一化（`card.normalize_candidates` 的合法输入）+ 给 `bf16-gemm` 补 mechanism |
| `op-moe-topk-gating/tests/test_adapter` | 原断言「除 ref-heavy 外一律抛错」已过时（卡里后来接了可用变体）。改为守「不许假装」：能返回必须 callable，不能返回必须 RuntimeError |
| `test_ops_gate::every_real_contract` | 4 张卡补 `gates` 段 |

**V3（逐字，当前）**

```
FAILED Plugins/ops/tests/test_ingest_check.py::TestRepoRecords::test_cli_exit_zero
FAILED Plugins/ops/tests/test_ingest_check.py::TestRepoRecords::test_cli_rejects_tampered_quote
FAILED Plugins/ops/tests/test_ingest_check.py::TestRepoRecords::test_records_clean
FAILED Plugins/ops/tests/test_iterate_fixes.py::test_agent_timeout_still_measures_landed_work
FAILED Plugins/ops/tests/test_ops_gate.py::TestRealRepo::test_every_real_contract_is_valid
5 failed, 1263 passed, 9 skipped, 2 warnings, 25 subtests passed in 329.74s (0:05:29)
```

**剩下 5 条逐条定性（都不许 xfail/skip）**

1–3. `test_ingest_check` ×3：`ingest/mhc/records.jsonl` 的 provenance 指向
`RESULTS.md`，其源树 `/workspace/mhc_kernels` **本机已不存在**（`find /` 只有
测试临时目录里的同名文件）。不编造源文件就无法通过；要么恢复源树，要么把这份
ingest 标为「源不可用」并调整判据 —— 两条都需要拍板。

4. `test_ops_gate::every_real_contract`：4 张卡（fusion-add-rmsnorm-quant /
   fusion-rmsnorm-rope / gemm-bf16 / mqa-logits）还缺 `floor.*`、
   `tolerance.vs_fp32_ref.{max_abs,cosine}`、`tolerance.variant_vs_variant`。
   这些是**按卡给的真实数值**（各卡 dtype/量级不同），不是机械补齐 ——
   照抄别的卡等于编数。

5. `test_iterate_fixes::test_agent_timeout_still_measures_landed_work`：
   在 HEAD 上就是红的（早前用 `git stash` 交叉验证过，与本次改动无关）。

## V4 五元组仍在（逐字）

```
{'caliber': True, 'code': True, 'env': True, 'window': True, 'denominator': True}
```

## 附：gemm-fp8 三臂同窗口（一并交付）

同一进程、同一形状 `prefill-8k`（8192×4096×4096）、`--rounds 3`，基线 = hbird-gemm：

```
# tilelang-preshuffle:     1.9098 ms (2.6962x)  |Δ|=1.20144 > 3.0*MAD=0.00575709
# lightop-channelwise-kme: 8.1048 ms (11.4423x) |Δ|=7.39648 > 3.0*MAD=0.00191689
# aiter:                   6.0602 ms (8.5557x)  |Δ|=5.35183 > 3.0*MAD=0.0451198
```

⇒ 基线 hbird-gemm 0.7085 ms ≈ **388 TF**；我们的 preshuffle 慢 2.70×、
lightop 慢 11.4×、aiter 慢 8.6×。三条都验过数值（对 fp32 参考 cos≈0.9993）。
**结论：preshuffle 对着最强基线是输的；lightop 也不是更强的基线。**

## 代码整理（按业主指示）

`test_refute_mechanism.py` 的消息改为模板渲染：新增 `REFUTE_MSG` 字典与
`_render(key, **ctx)`，判据只挑 key、不拼字符串；`_refute_problems()` 返回渲染后的
条目，断言处只做一次 `"\n".join`。行为不变（3 passed）。
