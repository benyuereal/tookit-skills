# UPDATE · 2026-11-28 22:20 · 多轮迭代**首次真跑通**，但有两个误判要修

> 对应 run：`--tag fused-mr8 --demo 3`（21:43 启动，第 3 轮进行中）
> 记录文件：`.artifacts/driver/records/iterate-20261128_214359.jsonl`

---

## 一、突破：第一次出现「合法的多轮闭环」

| iter | verdict | correctness | claim | vs_base | noise_floor |
|---|---|---|---|---|---|
| **1** | **KEEP** ✅ | True | PASS | **0.6316（快 36.8%）** | **0.0444** |
| 2 | REVERT | **False** | PASS | 1.001 | 0.015 |

### iter=1 是真闭环，证据链完整

**agent 侧**（自述原文）：

> 已完成。`fa-rms-mr8` 已实现并注册；**我没有做任何测量**。

改动文件：

```
kernels/fa-rms-mr8.hip     ← 新 kernel（从 fa-rms-reg-mr.hip 复制，-DBLOCK_ROWS=8）
kernels/build.sh
_common.py                 ← 注册进 HIP_VARIANTS
variants.yaml
.scratch/probe_regs.sh
```

**引擎侧**：`base 0.2523 → cand 0.1594`（**-36.8%**），
`acc: max_ulp=0.50 / cosine=0.9999986`，claim PASS → **KEEP** → 基线晋升。

**三个此前从未真机验证过的机制，这次一起生效**：

| 机制 | 证据 |
|---|---|
| 动态噪声底（R1 修复） | `noise_floor=0.0444`，**不是固定 0.015** |
| 逐轮落盘（P1-5） | 两条记录都在 22:13 写出 |
| 基线晋升（P1） | iter=2 的 `base=0.1602`（= iter=1 的 cand） |

**这是今天最重要的一次结果。** 之前所有"闭环"的说法都缺这一条。

---

## 二、🔴 BUG 1（要修）：`correctness` 把「数值对不对」和「有没有收益」混成一个字段

### 现象

iter=2：

```json
{"correctness": false, "claim": "PASS",
 "acc": {"max_ulp": 0.50, "cosine": 0.9999986, "nonfinite": 0},
 "vs_base": 1.001}
```

**精度完全正常，却判 correctness=False → REVERT → 回滚。**

### 根因（`engine/backends.py:263`）

```python
"correctness": (rec.get("decision") or "").startswith("ACCEPTED")
```

**decision 是"收益判定"，不是"正确性判定"。**

iter=2 的真实情况：agent 重新登记了**同一个已实现的变体** → base 与 cand 是同一个实现 →
差值 ≈0 → `decision` 不是 `ACCEPTED_*`（应为 `REJECTED_NO_GAIN`）→ 被当成"正确性破坏"。

### 后果

1. 每一轮"没收益"都被算成"正确性破坏" → **REVERT + 回滚**，但什么都没坏；
2. `impl_fails` 累加（3 次即停），会把正常的多轮提前掐死；
3. 报告里写的是"**只有正确性破坏才回滚**"，实际回滚的是"没收益" —— 口径与实现不一致。

### 修法

```python
# correctness 只看精度门；收益判定单独一个字段
"correctness": bool(rec.get("acc_ok", rec.get("skv") == 0)),
"decision": rec.get("decision") or "",
```

如果 record 里没有 `acc_ok`，用这条路：

```python
dec = str(rec.get("decision") or "")
"correctness": not dec.startswith(("REJECTED_NUMERICS", "REJECTED_ACCURACY")) and dec != "",
```

**验收（fake 场景即可）**：

```python
# 无收益但精度正常 → NEUTRAL，不是 REVERT
eval() 返回 {"correctness": True, "cand_ms": base_ms, "claim": "PASS"}
→ _verdict(...) == "NEUTRAL"

# 真正破坏数值 → REVERT
eval() 返回 {"correctness": False, ...} → "REVERT"
```

---

## 三、🟠 BUG 2（要修）：队列空时仍然派 agent

iter=2 的 agent 自述：

> 本轮做完了。核心结论：**这个候选要的产物，上一轮已经全部落地，本轮没有新 kernel 可写。**

它还是被派了任务、跑了 20 分钟、改了 `_common.py` / `ledger.md` 去凑。

`grep -rn "NO_WORK\|no_work\|queue_empty" Plugins/ops/engine/*.py` → **零命中**。

**要改**：`iterate()` 在调 `run_agent` **之前**检查「本轮目标是否已经实现」；
已实现 → 不调 agent，直接记：

```python
IterationRecord(
    iter=i, round_id="r%d" % i,
    change="候选 %r 已在上一轮落地，本轮无可派任务" % tag,
    changed_files=[],
    verdict="NO_WORK", stop_reason="queue_empty")
break
```

**关键语义**：`NO_WORK` **不占** `noop` 配额、**不占** `impl_fails`、**不触发告警** ——
它是"该换任务了"，不是"agent 失败"。

**验收**：

```bash
# 候选已实现的卡上跑 --demo 3
# 期望：只产生 1 条记录、stop_reason=queue_empty、**进程列表里没有 claude -p**
ps -eo cmd | grep -c '[c]laude -p'   # 期望 0
```

---

## 四、连带建议：第 3 轮大概率还是空转

当前 run 的第 3 轮还在跑（34 分钟）。按 iter=2 的模式，
它会再走一次"没活干 → 改文档/引擎 → 判定"。

**修完 BUG 1+2 之后，下一轮实验的建议配置**：

```bash
# 用真正有 pending 候选的卡；每个候选只派一次
--demo 3          # 3 轮
--agent-timeout 1200
```

**通过条件（三条同时）**：

1. **≥3 条**记录（不是 1 条就停）
2. **≥1 条 `verdict=KEEP` 且 `changed_files` 含代码文件**（这次已达成）
3. **0 条** `correctness=False 但 acc 正常`（BUG 1 修复的判据）
4. **`NO_WORK` 之后不再调 agent**（BUG 2 修复的判据）

---

## 五、一句话

> **机制通了，产出也通了（-36.8% 的 KEEP）。现在的两个 bug 都在"判定语义"上，
> 不在"控制流"上** —— 修完这两个，多轮迭代才算能连续跑。
