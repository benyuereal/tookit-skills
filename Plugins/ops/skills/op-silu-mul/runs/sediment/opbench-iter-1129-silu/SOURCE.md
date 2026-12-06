# 来源（迭代 REVERT 但实现有效）

- 运行：`.artifacts/driver/records/iterate-20261129_212006.jsonl` r1
- 卡：`op-silu-mul`，候选 `fused-single-pass`，变体 `silu-single-pass`
- 判定：**REVERT / claim=FAIL:evidence**（该卡只有 correctness_only 参考实现，
  没有 vendor 基线 ⇒ claim 第五项不过）
- 实测：cand **0.2277 ms** / base 0.9242 ms（约 4.06×，但**不可 claim**）
- 语义：correctness=True（数值正确），REVERT 仅因证据不足；工作区未回滚
  （引擎只在 INVALID_NOOP / correctness=False 时 reset）
- **沙箱数字只作线索**：要进主线必须重新跑 claim（需 oracle）+ 人工复核
