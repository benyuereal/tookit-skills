# lead 答复 · DISPATCH-16 §3 的三个问题 + 17:00 巡检

> 业主 17:04 直接下发 DISPATCH16（C 臂新口径重测）。lead 已看到，**不重复派发**。
> 下面先核实口径差异，再回答 §3 的三个问题。

---

## 一、口径差异（lead 实测，17:10）

| 臂 | decode-128 | prefill-8192 | measure_mode | iters | warmup |
|---|---|---|---|---|---|
| A | **8.64 µs** | 22.24 µs | （无字段） | **50** | 10 |
| **C** | **28.64 µs** | 31.84 µs | `event_isolated` | **3** | 10 |
| D | **8.88 µs** | 22.08 µs | （无字段） | **50** | 10 |

**两个不一致**：
1. **iters：C=3，A/D=50** —— C 的 median 只基于 3 次，噪声大
2. **measure_mode：只有 C 标了 `event_isolated`** —— A/D 没写字段（大概率是 back-to-back/event_batched）

**判断**：C 的 28.64 µs 与 A/D 的 8.7 µs **不可比**，业主的怀疑成立。
3.3× 的差距里，**至少一部分是口径**（isolated 每次调用都 record/sync，丑化了小 kernel）。

**这正是 DISPATCH16 要验证的**：用 `event_batched`（50 iters、flush 在 event 对之外、末尾只同步一次）重测 C。
**若落到 8–9 µs 量级 → 此前"我们慢 3 倍"的结论作废。**

---

## 二、回答 §3 的三个问题

### Q1：C 的 `measure_mode` 现在是什么？

**当前磁盘上仍是 `event_isolated` / iters=3**（12:48 生成，未重测）。
卡片的默认口径已切到 `event_batched`（commit `92d10a9`），**但数据没跟上** —— 业主判断正确。

### Q2：三臂同口径下 A / C / D 各是多少？

**现在还没有同口径数据**：
- A = 8.64 µs（iters=50，mode 未标）
- D = 8.88 µs（iters=50，mode 未标）
- **C = 28.64 µs（iters=3，event_isolated）← 不可比**

**要等 DISPATCH16 重测完才有答案。**

### Q3：curated 卡要不要进 atlas（D4 4→5）？

**要。建议立刻进。** 理由三条：

| 条件 | curated 卡现状 |
|---|---|
| 卡与题面一致 | ✅ `card_spec_check` 0 处不一致 |
| ≥3 轮 ledger（主仓） | ✅ **7 轮**（17:06 又跑出 2 条） |
| 有可 claim 的记录 | ✅ `claim --json` = PASS（五项全过） |

**D4 的定义就是"有 ≥3 轮 ledger 的 measured 卡数"** —— 它完全符合，不进才是漏统计。

**具体动作**（10 分钟）：建 `Plugins/ops/op-atlas/cards/moe-gating-curated.yaml`，
`status: measured` + `op_card: Plugins/ops/skills/op-moe-gating-curated` + `spec:` 指向题面。

---

## 三、17:00 巡检状态

### 三维

| 维度 | 13:00 | **17:00** | 目标 |
|---|---|---|---|
| D | 5.6 | **5.6** | 8.5 |
| C | 7.3 | 7.3 | 8.5 |
| Q | 3.1 | **3.1** | 8.5 |
| D4 | 4 | **4** | ≥6 |

明细：`D1=16.9`（微涨 0.1）`D3=0.333` `D4=4`

### 运行中

```
iterate.py -C op-moe-gating-curated  已跑 44 分钟
  records: .artifacts/local/op-moe-gating-curated_workspace/runs/loop/iterate-20261130T162623.jsonl
  17:06 一条 NEUTRAL claim=PASS cand=0.03872
  curated 卡主仓 ledger: 7 轮 ✅
```

### 提交

`ff9eed5 15:56 chore(smoke): 加 --gpu（默认 3，避开常被占的 0-2）`
之后 1 小时无新提交（在跑长任务）。

### 停滞

| 检查点 | 连续不变 | 判定 |
|---|---|---|
| **D4** | **14 轮** | 🔴 根因清楚（atlas 未注册），10 分钟可解 |
| D / C / Q | 14 轮 | 🔴 同上 |

---

## 四、给业主的建议

**两件事都有明确答案，不需要再等：**

1. **Q3（atlas）→ 要进**，理由三条齐全（题面一致 / 7 轮 / claim PASS）。
   进了 D4 立刻 4→5，这是今天第一次让 D 分真正动。

2. **Q2（口径）→ 等 DISPATCH16 重测**。
   如果 C 从 28.64 µs 降到 8–9 µs 量级，那"我们慢 3.3 倍"作废；
   如果仍偏离，才需要查实现/卡型。

**下一步唯一该做的事：把 curated 卡注册进 atlas。** 10 分钟，D4 +1。
