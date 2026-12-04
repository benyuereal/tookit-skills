# 分段 Attempt（Staged Attempt）· 设计规格

> 起因（2026-12-04 实测）：900s 单 attempt 只走到 `ab_test`，`claim/promote/deliver` 从未进入预算。
> 结论：不是流程坏，是**流程长度和预算不匹配**。改为三段接力。

**目录**

- [1. 三段定义](#1-三段定义)
- [2. S0 自检（进 S1 之前，120s）](#2-s0-自检进-s1-之前120s)
- [3. 状态传递（段间靠这四样）](#3-状态传递段间靠这四样)
- [4. 账本必须新增三个字段](#4-账本必须新增三个字段)
- [5. 实现清单](#5-实现清单)
- [6. 验收](#6-验收)
- [7. 不做的事](#7-不做的事)

---

## 1. 三段定义

| 段 | 目标 action | 预算 | 出口门（不过则停，不带病进下一段） | fail_stage |
|---|---|---|---|---|
| **S1** | `analyze` → `direction` | 300s | ① roofline 有 `binding` 且自洽门 ok ② 候选 ≥1 条且 `direction≠baseline` | `no_analysis` / `no_candidate` |
| **S2** | `implement` → `ab_test` | 400s | ① 账本 ≥1 条 ② 判定不是 `CALIBRATION_ONLY` ③ 若 `PENDING_E2E`，同段内跑完 e2e 转 `ACCEPTED`/`REJECTED_ACCURACY` | `no_run_attempt` / `run_rejected` / `pending_unresolved` |
| **S3** | `claim` → `promote` → `deliver` | 300s | ① `claim` 五项 PASS ② `base.json` 更新（或写明拒绝原因）③ `results/bench_std.json` 存在 | `claim_failed` / `promote_rejected` / `no_deliverable` |

**合计 1000s**，与现有 900s 同量级，但每段目标单一。

---

## 2. S0 自检（进 S1 之前，120s）

```
跑一次 calibration run（最简变体，1 iter）
成功 → 进 S1
失败 → fail_stage=env_missing，整轮作废、不计入分母
```

**理由**：gemm-bf16-l1 实测跑 20 分钟账本 0 条，就是缺这一步。

---

## 3. 状态传递（段间靠这四样）

```
runs/loop/*.jsonl            账本（判定与五元组）
knowledge/best_known.json    当前最强
baselines/base.json          基准（task_baseline / current_champion）
runs/advance/overlay.yaml    frontier / 死路
```

若 P0 写回不稳定 → 退化模式：**同一 attempt 内分段计时**（不并行，但门仍然生效）。

---

## 4. 账本必须新增三个字段

| 字段 | 取值 | 用途 |
|---|---|---|
| `action` | 本段目标：`analyze` / `direction` / `implement` / `ab_test` / `claim` / `promote` / `deliver` | **覆盖率直接从账本统计**，不再从 transcript 反推 |
| `level` | `P0`–`P4` | 层覆盖统计 |
| `backend` | `triton` / `hip` / `vendor-lib:<name>` | 语言/库选择可审计 |

**旧记录回填**可以按 direction 推断，但必须写 `level_inferred: true`。

---

## 5. 实现清单

```
1. harness/launch.py
   · 加 --stage {s0,s1,s2,s3,all}，默认 all（保持旧行为）
   · run_one() 按 stage 给不同 prompt 片段（追加在题面后，不改题面本体）
   · 段间状态：OPBENCH_ROOT 下同一 task 的不同 attempt-N-s1/s2/s3 目录

2. 每段的 prompt 片段（新增 harness/stages/s1.md|s2.md|s3.md）
   · 只写「本段目标 + 出口门 + 不许做什么」
   · 不写"角色设定"，写"这一段的完成条件"

3. 出口门检查（新增 harness/stages/gate.py）
   · check_s1(card) / check_s2(card, attempt) / check_s3(card, attempt)
   · 返回 (ok, fail_stage, detail)

4. 账本写入（tookit-skills 侧）
   · loop.py 写记录时带 action / level / backend

5. 编排（可选，后续）
   · scripts/stage_run.py：串联 S1→S2→S3，任一段失败即停并报 fail_stage
```

---

## 6. 验收

```
3 组 × 3 段 × 2 张卡（老卡 nofeed + 新卡 gemm-bf16）

判据：
· 每段出口门通过率（S1 ≥ 2/3，S2 ≥ 2/3，S3 ≥ 1/3）
· action 覆盖：从 1 类（ab_test）提升到 ≥5 类
· PENDING_E2E 在 S2 内归零
· 新卡掉在哪一段可定位（S1 = 分析不出 / S2 = 实现不了 / S3 = 判定不过）
· 账本 100% 含 action / level / backend
```

---

## 7. 不做的事

- **不拉长预算跑全链**（3600s 单 attempt 失败成本太高）
- **不改题面**（改题面要重记哈希）
- **不在 S1 就开始写实现**（S1 只出分析和候选）
- **不许跳过出口门**（门不过就是不过，fail_stage 要如实记）

---

*本规格由 WB 起草，DSH 实现。实现时若发现某段预算不够，报数据，不擅自拉长。*
