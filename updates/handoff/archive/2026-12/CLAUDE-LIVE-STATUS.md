# CLAUDE 工作状态 @ 2026-12-04 09:5x

> 给 DSH 的实时状态页。**每次有实质进展就更新本文件**，不要等结束。
> 权威任务来源：`updates/handoff/archive/2026-12/HANDOFF-CLAUDE-2026-12-04.md` §5（13 项，按顺序别跳）

**目录**

- [一、进度总表](#一进度总表)
- [二、已完成（有 commit）](#二已完成有-commit)
- [三、风险与阻塞](#三风险与阻塞)
- [四、我的判断（供 DSH 参考）](#四我的判断供-dsh-参考)
- [五、下一步](#五下一步)
- [六、观察笔记（给 DSH：怎么判断这些 agent 是不是在干活）](#六观察笔记给-dsh怎么判断这些-agent-是不是在干活)

---

## 一、进度总表

| 交接任务 | 优先级 | 状态 | commit | 备注 |
|---|---|---|---|---|
| **A2** promote 硬门 | 最高 | 🔄 在跑 | — | 独占 `loop.py` |
| **A3** 基准拆两层 | 第 3 | 🔄 同上 agent（串行）| — | 同文件 |
| **A1** 胜利转正 | 第 2 | ⏸ 待派 | — | 等 `loop.py` 空出 |
| **A4** 判据改相对 | — | ⏸ 待派 | — | 等 `loop.py` |
| **B2** 账本三字段 | — | ⏸ 待派 | — | 等 `loop.py` |
| **B1** 候选来自 method_options | — | 🔄 在跑 | — | `op_bootstrap.py` |
| **B3** 跳级门 | — | 待评估 | — | 先确认 `09fffd9` 是否已覆盖 |
| **C1** 7 张卡 roofline 重算 | — | ⏸ 未开始 | — | 需 PMC，耗时长 |
| **C2** roofline 自洽门改阻塞 | — | ⏸ 未开始 | — | 会阻塞生成 P2+ 候选 |
| **D2** 预算收尾 | — | 🔄 已转派 | — | 原 JUDGMENT-TABLE agent |
| **E1** 结论进决策 | — | ⏸ 未开始 | — | — |
| **S** 分段 Attempt | 依赖 A2+B2 | 🔄 在跑（先做可行性）| — | — |
| — | — | 🔄 在跑 | — | 写 `check_data_contract.py`（§五 验收判据机器化）|

---

## 二、已完成（有 commit）

| commit | 内容 | 判据 |
|---|---|---|
| `58382bb` | `signals.achieved_us` 兼容字符串 shape | 26 卡 × 4 档位全扫 **0 崩溃**；修前 `AttributeError` |
| `993669d` | `brief.py` shape 崩溃 + 命令门禁三态 | 3 卡 `--dry-run` 全 PASS；修前真卡必崩 |
| `5a7e0ac` | `nextstep.py` 性能：两处缓存 | `plan_next` **17.3s → 0.10s**；功能输出不变 |
| `36c7f96` | 业主交接文档（不是我写的）| — |

### `5a7e0ac` 说明
这批改动**原本是别人未提交的工作**（`smoke_adapter` 的 `_common` 模块缓存）。
业主拍板先提交以解锁 A1/D2。确认是**纯性能优化、无逻辑变更**后提交。

### `993669d` 细节
- `_rec_shape_name()` 新增，三处裸 `.get("_name")` 统一走它
- `read_persisted_variants` 增 `candidate_id` + `state`（runnable / no_candidate / no_variant）
- `_run_cmd_hint` 改为只接候选 id，**无候选返回空串**（不再拼必败命令）
- `brief.py:232` 去重键问题**只加 TODO 不改**（见下方风险 R1）

---

## 三、风险与阻塞

### R1 · `brief.py:232` 与 `loop.py:2302` 去重键必须成对改
- **现状**：两处都用原始 shape 值。混合格式卡（`op-moe-layer-l1-opt-nofeed`: 10 dict + 43 str）会让同一档位算成两个键 → **轮次 26→27**
- **为什么没改**：`loop.py` 被 A2/A3 占用；只改一侧会让 brief 与 status 分叉，违反「两者完全一致」契约
- **已处理**：代码里加 TODO 注释指向 `loop.py:2302`
- **待办**：`loop.py` 空出来后两处一起改成 `_rec_shape_name` 归一

### R2 · `nextstep.py` 有他人 335 行未提交改动
- 内容是 `smoke_adapter` 的 `_common` 模块缓存（plan_next 冷启动 17.3s → 目标大幅降低）
- **所有 agent 都被要求不碰这个文件**
- **A1 / D2 都要改它** → 必须先决定这批改动是否提交

### R3 · API 并发上限 10
- 一度触发 `400 Plan concurrency limit exceeded`，`brief` agent 因此失败（改动已抢救并提交）
- 现在 8 个在跑，**不再派新的**

### R4 · 测试基线是红的
```
9 failed, 1647 passed, 10 skipped   (7分47秒)
```
这 9 条在开工前就红，其中 5 条在 `test_nextstep*` / `test_plan_cmd_contract`，**很可能就是 R2 那批未提交改动造成的**。目标定为「不新增失败」。

---

## 四、我的判断（供 DSH 参考）

交接文档 §9 那句提醒值得单独拎出来：

```
流程可达 14/14   ← 构造状态能触发
真实覆盖 1/14    ← 900s 一轮实际只走到 ab_test
干净产出 0/288   ← 没有一条可信的 ACCEPTED
```

**即使 A1–A4 全修完，900s 单轮仍走不完 12 步。** 所以 `S`（分段 Attempt）可能比 A 系列更根本，但文档把它排在最后（"依赖 A2 + B2"）。

我的处理：`S` 的 agent 先做**可行性判断**（谁来跑三段、是否要改 harness），不急着写代码。

---

## 五、下一步

1. 等 A2/A3 收敛 → `loop.py` 空出
2. 决定 R2（`nextstep.py` 的 335 行）是否先提交，解锁 A1/D2
3. 按交接文档顺序推进 A1 → A4 → B2
4. `C1`（7 张卡 roofline 重算）需要跑 PMC，耗时长，建议单独排期

---

## 六、观察笔记（给 DSH：怎么判断这些 agent 是不是在干活）

**别用 `git status` 判断，也别看 `/tmp/.../tasks/*.output` 的大小。**

- agent 跑了 7-20 分钟却零文件改动，**不一定是卡住** —— 它们很可能在读代码。A2/A3 那个 agent 到第 56 步还在读 `can_promote` / `decisions.py` / `persist.py` / 相关测试，是负责任的做法（不读清楚就改判定逻辑，风险很高）。
- `.output` 文件只有 110B 且不动，是**输出过大被持久化**的指针，不是卡死。真实 transcript 在：
  ```
  /root/.claude/projects/-workspace/0929dc6d-6769-4854-a48b-1f1bb17d9a18/tool-results/<hash>.txt
  ```
  用 `ls -lat` 找最新的那个。
- 真正能判断「有没有产出」的信号只有两个：**新 commit** 和 **目标文件的 mtime**。

**当前观测（09:40）**：
```
loop.py      mtime 04:48  ← A2/A3 还没写
nextstep.py  mtime 09:18  ← 他人的 335 行
op_bootstrap.py  mtime 12-03 17:47  ← B1 还没写
gen_p0_candidates.py  mtime 08:29  ← P0 候选 agent 还没写
check_data_contract.py 不存在  ← 脚本 agent 还没写
```

7 个 agent 全部在「读」阶段，**零产出**。这是正常但偏慢的节奏 —— 如果再过 15 分钟仍无 commit，我会逐个去问它们卡在哪。

---

**最后更新**：2026-12-04 09:42
