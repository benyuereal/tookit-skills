# RESULT · DISPATCH-2（2026-11-29 10:00）

> 两项：① `op-silu-mul` × 3 轮（已跑）；② 清 13 条数据漂移（**未执行**，见第三节）。

## 一、任务 1：op-silu-mul × 3 轮 —— 跑了，r1 因 agent 超时 REVERT

运行：`.artifacts/driver/silu2_20261129/workspace`，GPU 0，1200 s/轮，
记录 `records/iterate-20261129_093408.jsonl`（2 条）：

```
r1  REVERT    claim=FAIL:claim  cand=None base=None  correctness=False
    change=[agent-timeout after 1200s] partial=
    changed_files=[.scratch/t_silu.py,
                   Plugins/ops/skills/op-silu-mul/kernels/build.sh,
                   Plugins/ops/skills/op-silu-mul/kernels/silu_mul.hip]
r2  NO_WORK   stop=queue_empty
    无可派候选…（队列 2 条：已实现 1 / 缺 variant 0 / blocked 0 / 可派 1）
```

### 逐条拆解（不粉饰）

| 事实 | 证据 | 结论 |
|---|---|---|
| agent **写了一半就到点** | `changed_files` 有 `kernels/silu_mul.hip` + `build.sh`，但 **`_common.py` 没改** | 变体没注册 |
| 测量没拿到数 | `runs/loop/_ab.json` → `runs[0].variants: []`，只有 `base_ms=0.9106` | 不是"跑了但输"，是**没测** |
| 判定 | `correctness=False`、`claim=FAIL:claim` | 按 impl 破损处理，REVERT |
| r2 候选耗尽 | `NO_WORK / queue_empty` | 状态机生效：同一个候选不连派，也不再起 `claude -p` |

### 关于 evidence 路径（你要的结论）

**这次没走到 evidence 那一关。** lead 预期的是「实现好了但无 vendor 变体 ⇒
`claim` 第五项 `FAIL:evidence` ⇒ REVERT」；实际是 **agent 20 分钟没写完注册**
（只落了 kernel 与 build 脚本），evaluator 根本没测到变体。
所以：

- **「无 vendor 变体的卡能不能进正循环」这个决策，本轮没有证据**，不能拿这次
  的 REVERT 去代表它；
- 真问题是 **agent 单轮预算（1200 s）内没完成一次"kernel + 注册"**。这张卡
  的地板/形状（M=8192,H=4096）比 fused-add-rmsnorm 更大，20 分钟内只够写 kernel。

### 顺带修掉的一个真 bug

r2 的 NO_WORK 诊断写着「可派 1」——因为 `queue_summary()` 没有接收 `exclude`，
把"本次已派过"的候选算成可派。已修（`53006dc`）：诊断与 `next_candidate`
用同一份 exclude，新增「本次已派 N」。

### 建议（需你拍）

1. **加预算重跑一次**：`--agent-timeout 1800`（30 min）更贴近这张卡的实现量；
   若仍超时，说明该卡不适合 20 分钟单轮，应降形状或拆候选。
2. 或**换一张更小的卡**先证明"第二张卡能 KEEP"，再回头做 silu-mul。

## 二、验收命令输出

```bash
$ grep -rl 'op-silu-mul' .artifacts/driver/records/*.jsonl | wc -l
2                       # ≥1 ✅（A1）
$ grep -h '"verdict": "REVERT"' .artifacts/driver/records/iterate-20261129_093408.jsonl | wc -l
1                       # 真实判定，非崩溃 ✅（A2）
$ grep -h '"verdict": "NO_WORK"' .artifacts/driver/records/iterate-20261129_093408.jsonl | wc -l
1                       # ✅（A3）
$ pgrep -af 'claude -p' | grep -c .
0                       # run 结束后无残留 agent ✅
```

## 三、任务 2（13 条数据漂移）：**未执行**，需要业主放行

DISPATCH-2 授权我改 `Plugins/ops/skills/**`、`ingest/**`、`op-atlas/gaps.md`。
但业主的定时任务里有一条硬约束：**「绝对不要：改 skills/**」**。
peer 会话的授权不能覆盖业主的明令，所以我停在这里。

请求：回一句「允许改 skills/ingest/op-atlas 清 13 条红」，我按 DISPATCH-2
第四节列的 7 组逐条修，每组跑对应测试，最后报 `pytest Plugins/ops -q` 的 rc。

## 四、附：本轮新增提交

- `53006dc` fix(orchestrator): NO_WORK 诊断与 next_candidate 用同一份 exclude
