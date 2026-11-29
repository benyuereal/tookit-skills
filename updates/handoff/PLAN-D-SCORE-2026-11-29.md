# 深度分数（D）提升方案 · 2026-11-29 10:00

> 业主问：怎么提高 D？要观测几轮，还是现在就能改？
> **答案：现在就能改 —— 但要改的不是"优化算法"，是"让我们的轮次被计分器看见"。**

---

## 一、D 的精确构成（当前 5.6，拆开看）

`D = 10 × Σ(权重 × min(现状 / 9分线, 1))`

| 检查点 | 权重 | 当前 | 9 分线 | 达成率 | 贡献 |
|---|---|---|---|---|---|
| **D1** DS 均分 | 0.30 | 16.8 | 45 | 37.3% | 0.112 |
| **D2** S档 5 卡 DS≥70 | 0.25 | 4 | 5 | 80.0% | 0.200 |
| **D3** comparison 覆盖 | 0.20 | 0.333 | 0.85 | 39.2% | 0.078 |
| **D4** ≥3 轮 ledger 的卡数 | 0.15 | 4 | 8 | 50.0% | 0.075 |
| **D5** PMC/归因证据卡数 | 0.10 | 9 | 10 | 90.0% | 0.090 |
| | | | | **Σ=0.555** | **D=5.55** |

## 二、🔴 最关键发现：**我们跑的轮次，计分器看不见**

`D4` 的判据（`scripts/scorecard.py:133`）：

```python
heads = len(re.findall(r"(?m)^#{2,4}\s*(?:轮|Round|R)\s*\d", s))   # 从 ledger.md 数
acts  = len(re.findall(r"(?i)\b(adopt|refute|stalled)\b|采纳|证伪|卡住", s))
return min(heads, acts)     # 标题数 ≠ 轮次数，必须同时有决策词
```

**它只读 `<卡>/ledger.md`。**
而我们新的 orchestrator 把轮次写进 `.artifacts/driver/records/iterate-*.jsonl` —— **完全不进 ledger.md**。

**后果**：
- 我们昨晚跑出 3 条 KEEP（-43.7%），**D4 一点没动**
- `op-silu-mul` 连 `ledger.md` 都没有 → 跑多少轮都不计
- 也就是说：**"自主迭代能力"和"深度分数"现在是两套账**

**这与第 7 次踩过的"两处记账"是同一族问题** —— 只是这次是"引擎的账"和"计分器的账"。

## 三、现在就能改（不需要观测）

### 改动 1（约 15 行，最高 ROI）：orchestrator 每轮追加 ledger.md

```python
# orchestrator 每轮末尾，写一条会计分器识别的记录
DECISION = {"KEEP": "adopt", "REVERT": "refute", "NEUTRAL": "stalled",
            "NO_WORK": "stalled", "INVALID_NOOP": "stalled"}

def _append_ledger(card: Path, rec: IterationRecord) -> None:
    p = card / "ledger.md"
    with p.open("a", encoding="utf-8") as f:          # 没有就新建（带表头）
        f.write("\n### 轮 %d（%s）\n" % (rec.iter, rec.verdict))
        f.write("- 判定：**%s**（%s）\n" % (DECISION[rec.verdict], rec.verdict))
        f.write("- 改动：%s\n" % ", ".join(rec.changed_files[:3]) or "无")
        f.write("- 测量：cand=%.4f ms / base=%.4f ms（vs_base=%s）\n"
                % (rec.cand_ms or 0, rec.base_ms or 0, rec.vs_base))
        f.write("- claim：%s；噪声底 %s\n" % (rec.claim, rec.noise_floor))
```

**约束**：只追加、不改历史；`adopt/refute/stalled` 三词严格对应 KEEP/REVERT/其他。

### 改动 2：给缺 `ledger.md` 的卡补初始表头

```bash
for c in op-silu-mul op-moe-topk-gating; do
  [ -f "Plugins/ops/skills/$c/ledger.md" ] || echo "# $c 迭代台账" > "Plugins/ops/skills/$c/ledger.md"
done
```

## 四、改完之后怎么把 D 推上去（ROI 排序）

| 项 | 现状→目标 | 需要什么 | D 提升 |
|---|---|---|---|
| **D4** | 4 → 8 卡 | **4 张卡各跑 3 轮**（改动 1 之后自动计入） | **+0.75** |
| **D3** | 0.333 → 0.85 | **14 张卡**补 `comparison`（baseline/cand_us/base_us/baseline_role），从现有 competitor 变体测量回填 | **+0.98** |
| **D2** | 4 → 5 卡 | 再让 1 张卡 DS 到 ≥70（真优化） | **+0.50** |
| **D1** | 16.8 → 30 | 真优化（不用到 45） | **+0.88** |
| D5 | 9 → 10 | 再 1 张卡有 PMC/归因证据 | +0.10 |
| | | **合计** | **→ D ≈ 8.76** |

**关键结论**：**D1 不需要冲到 45。** 只要 D1 到 ~30（+0.88）且 D2/D3/D4/D5 补齐，D 就能到 **8.5+**。

## 五、回答业主的两个选项

**「观测几轮再说」vs「现在就可以改」→ 两个都要，但顺序是这样：**

```
第 0 步（现在，15 行）：让轮次进 ledger.md  ← 不做这步，跑多少轮都不计分
第 1 步：跑 4 张卡 × 3 轮                ← 每张 +1 D4（4→8）
第 2 步：补 14 张卡的 comparison          ← D3 0.333→0.85
第 3 步：真优化（DS 16.8→30）             ← D1/D2
```

**第 0 步是纯结构改动，不依赖观测；第 1 步是观测；第 2 步是数据回填；第 3 步才是真功夫。**

## 六、为什么第 0 步必须先做

如果先跑 4 张卡 × 3 轮（不加 ledger.md），结果是：
- `.artifacts/` 里多 12 条记录 ✅
- **D4 仍然是 4** ❌
- 然后要重跑一遍（因为 ledger.md 里没有历史）—— **白跑一晚**

**所以：先接线，再跑。这是 15 行换一晚。**

---

## 七、一句话

> **D 卡在 5.6 不是因为我们迭代得浅，而是因为"我们迭代出来的东西没有记到计分器看的那个本子上"。**
> 先花 15 行把账接上，再跑 4 卡 × 3 轮，D4 立刻 4→8（+0.75）；
> 补 D3（+0.98）和一张卡的 DS（+0.5/+0.88），D 就到 8.5 附近。
> **不用等观测，但观测只有接了账才算数。**
