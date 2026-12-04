# RESULT · DISPATCH 2026-11-29（03:40 回执）

> 对应：`DISPATCH-2026-11-29.md` 的两项。**没有启跑**，原因在下面第 1 节，全部实测。

## 一、任务 1：3 卡 × 3 轮 —— 卡住了，卡在**卡片队列**，不是引擎

### 实测证据

用 `--agent-cmd true`（桩）在控制卡真跑了一轮，引擎自己的判定是：

```
r1  NO_WORK   stop=queue_empty
change = 无可派候选：队列里没有未实现的 pending 候选
```

逐卡核对 `RealBackend.next_candidate()`（`_implemented_variants()` 读 `_common.py` 的
`VARIANTS/HIP_VARIANTS`）：

| 卡 | 候选 | status | variant | 结果 |
|---|---|---|---|---|
| op-fused-add-rmsnorm | reg-resident | pending | `fa-rms-mr2` | 已实现 → 跳过 ⇒ **NO_WORK** |
| op-silu-mul | baseline-ref | pending | `ref-heavy` | 已实现 → 跳过 |
| op-silu-mul | fused-single-pass | pending | **未声明** | 跳过（引擎只派"已声明且未实现"的 variant） |
| op-moe-topk-gating | baseline-ref | pending | `ref-heavy` | 已实现 → 跳过 |
| op-moe-topk-gating | fused-gate-topk / aiter-topk | **blocked** | **未声明** | 跳过 |

⇒ 三张卡都 **没有可派候选**。公平地说这是引擎按设计工作（派一个没有变体名的候选，
等于让 agent 自己编一个名字，事后无法对账），不是 bug。

### 为什么我没顺手改

补 `variant:`（或把 `blocked` 改成 pending）是 **`Plugins/ops/skills/**` 的改动**，
本 cron 明令禁止，且属于「谁能进循环」的设计决定，不该由巡检代拍。

### 需要的最小授权（二选一）

1. 允许我在 `op-silu-mul/candidates.yaml` 给 `fused-single-pass` 补
   `variant: silu-single-pass`（并在 `_common.py` 侧登记由 agent 实现）；
2. 或由你/lead 直接补，我接到通知就跑（工作区与 wrapper 的起法已就绪：
   `--workspace .artifacts/driver/<run>/workspace` + `su - opb_c` 的 claude wrapper，
   1200 s/轮，卡 0–6 空闲）。

## 二、任务 2：13 条基线红 —— 全在允许路径之外，未动

| 组 | 条数 | 根因位置 | 修法 |
|---|---|---|---|
| `test_ingest_check` | 4 | `Plugins/ops/ingest/**` | 补 `ingest/mhc/RESULTS.md`；`schema.yaml` 的 mapping 指向已删除的 `op-rmsnorm-fused/runs/loop/20261124.jsonl` |
| `test_ops_gate` | 2 | 仓库根 `.claude/settings.json` **不存在** | 补该文件，或把 `op-gate/SKILL.md` 的引用改到 `Plugins/ops/hooks/hooks.json` |
| `test_evidence` | 2 | `Plugins/ops/op-atlas/gaps.md`（生成物，11-27 09:29） | `python3 -I scripts/gen_gaps.py` |
| `test_doc_links` | 2 | `skills/op-optimize/SKILL.md` 244>240 行；`skills/op-gate/SKILL.md` 死链 | 拆 4 行到 `references/`；修引用 |
| `test_refute_mechanism` | 1 | `candidates.yaml` 的 refuted 缺 `mechanism`（48 条） | 补字段（逐条判断） |
| `test_check_expect` | 1 | `op-flash-mla` 两条候选 expect 是散文且未标 `expect_confidence: low` | 改数值或标 low |
| `test_card_index` | 1 | `op-gate`/`op-profiling`/`op-roofline` 的 references 指向已不存在的 `op-sparse-mla/*` | 改指向 `op-flash-mla` 或恢复该卡 |

**为什么不 xfail**：13 条里没有一条是「夹具过期」，全是仓库数据漂移；把数据漂移标成
xfail 会让"卡该不该修"永久失去信号，和你「不许为变绿放宽判据」冲突。且其中 11 条是
`unittest.TestCase` 方法，`pytest.mark.xfail` 根本不生效（只能 `skip`，更藏）。

## 三、验收命令与输出（本回执）

```bash
$ python3 -I Plugins/ops/engine/orchestrator.py --real \
    --workspace . --card-rel Plugins/ops/skills/op-fused-add-rmsnorm \
    --tag reg-resident --agent-cmd true --demo 3 --gpu 0 --agent-timeout 1200
r1  NO_WORK      cand=None base=None claim=  stop=queue_empty
→ .artifacts/driver/records/iterate-20261129_033114.jsonl（rc=0）
```

```bash
$ pt_status() { ... }   # next_candidate() 逐卡核对（见上表）
op-fused-add-rmsnorm → None
op-silu-mul          → None
op-moe-topk-gating   → None
```

## 四、没做到的 / 有疑问的

- **没跑 3 卡 × 3 轮**：队列无工可派（见一）。
- **13 条红未清**：全在 `skills/**`、`ingest/**`、`op-atlas/`，超出本 cron 允许的
  `engine/**` + `tests/**`；改测试只会变成 hide。
- 一个观察（报告，不猜）：`next_candidate` 对「没有 variant 的候选」是**跳过**而不是
  「派给 agent 让它自己定名」。这可能是卡写得太粗，也可能是引擎想强制"先想清楚变体名"。
  两者都合理，但需要你定口径：要不要在 `docs/architecture/ENGINE.md` 写明「候选必须有 variant 才可派」。
