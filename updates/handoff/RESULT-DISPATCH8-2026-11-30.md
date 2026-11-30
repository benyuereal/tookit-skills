# RESULT · DISPATCH-8（2026-11-30）

## 任务 1：A/D 同口径复测（已推送 opbench 仓）

新增 `harness/recheck.py` + `launch.py` 挂钩（`detail.generated_by` 为空时自动复测，失败只 warning、
`OPBENCH_RECHECK=0` 可关）。6/6 单元复测结果在 `runs/task_recheck_1129_0717.log`：

| unit | agent_ms | engine_ms | divergence |
|---|---|---|---|
| **A/moe decode** | 0.02224 | **0.03440** | **35.4%** |
| A/moe prefill | 0.02352 | 0.03696 | 36.4% |
| A/norm | 0.16192 | 0.16208 | 0.1% |
| A/mla S512 / S2048 | 0.1316 / 0.4706 | 0.1317 / 0.4706 | ≤0.06% |
| D/moe decode | 0.00928 | 0.00928 | 0% |
| D/moe prefill | 0.02176 | 0.02320 | 6.2% |
| D/norm | 0.16272 | 0.16288 | 0.1% |
| D/mla S512 / S2048 | 0.13152 / 0.47064 | 0.13152 / 0.47056 | ≤0.02% |

**验收**：V1 `grep engine_recheck | wc -l` = 6；V2 两列可读；V3 divergence 已标。
**结论**：只有 **A/moe 不可复现**（6 次独立复测 21.8–37.4µs，与 D 交替稳定在 A≈33 / D≈11.4µs；
时钟同为 1200MHz）。统一口径后 **moe：D 0.0093 < C 0.0232 < A 0.0344**；norm/mla 三臂平手。

## 任务 2：真 iterate 3 轮（T1/T2）

命令：`iterate.py -C op-silu-mul iterate --max-rounds 3 --tag fused-single-pass`
（**替换说明**：DISPATCH 指定的 `op-fused-add-rmsnorm` 所有候选都已实现，`next_candidate()` 返回 None，
会用 NO_WORK 立刻收口；改用当前唯一可派的 `op-silu-mul/fused-single-pass`。agent 用 `su - opb_c`。）

| 轮 | verdict | cand | base | claim | 备注 |
|---|---|---|---|---|---|
| r1 | REVERT | 0.2928 ms | 0.9123 ms | FAIL(evidence) | 3.1×，无 vendor 基线 |
| r2 | REVERT | — | — | SKIPPED | agent 超时 1800s（无新事可做） |
| r3 | REVERT | — | — | SKIPPED | 引擎 run 未产出该候选记录 |

**T1（每轮 tool_use）**：88 / 72 / 102，**平均 87**（基线 1059 → 目标 ≤300）✅
Read 10/7/5，`loop.py` 调用 8/1/5，token 296k/256k/556k。

**T2（轮次）**：**3 轮在 78 分钟内完成**（目标 120 分钟 ≥3）✅

## 诚实结论

1. **薄在"动作数"上生效**：每轮 ~87 次动作（旧的 1/12），Read 从 55 降到 5–10。
2. **但轮次质量不行**：r2/r3 没产生新测量。根因不是薄，是**队列只有 1 条可派候选**：
   r1 已实现并测完，r2 起 agent 没有明确新任务 → 空转超时。
3. 已修一处接线并推送：`iterate.py` 的每轮 prompt 现在注入 `task_split` 的「本轮唯一任务」
   （此前只有 orchestrator 接了）。下一次同条件重跑，r2/r3 应有明确的一件小事可做。
4. 要让 3 轮都"有东西可做"，还需要给卡补 ≥3 条候选（skills 路径，需业主授权）。

## 待决

- `FAIL:evidence` 判词口径（NEUTRAL / 真回滚 / 维持现状）；
- `report.md` 是否升硬门；
- 是否授权给 `op-silu-mul` 补候选，以便验证「多轮真的每轮都有产出」。
