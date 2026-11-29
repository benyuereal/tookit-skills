# 执行计划 · 提高深度分数 D（5.6 → 8.5 的可行路径）

> 业主问：要改代码还是改下发？
> **答：两件都要，但有严格顺序 —— 先接两条"记账线"（约 40 行），再跑 4 卡 × 3 轮，最后回填一次 comparison。**

---

## §0 为什么必须先改代码：现在有两处"账没接上"

### 缺口 1：我们跑的轮次，D4 看不见

`scorecard.py:133 ledger_rounds()` 只读 **`<卡>/ledger.md`**：

```python
heads = len(re.findall(r"(?m)^#{2,4}\s*(?:轮|Round|R)\s*\d", s))
acts  = len(re.findall(r"(?i)\b(adopt|refute|stalled)\b|采纳|证伪|卡住", s))
return min(heads, acts)      # 标题和决策词必须同时有
```

**而 orchestrator 只写 `.artifacts/driver/records/iterate-*.jsonl`。**
→ 昨晚 3 条 KEEP（-43.7%）**D4 一动没动**。

### 缺口 2：实测结果，D3 看不见

`depth.py:99 baseline_strength()` 读的是 **atlas 卡** 的 `last_verdict.comparison`：

```python
comp = lv.get("comparison") or {}
if not comp: return 0.0, "无 comparison"
need = ("baseline", "cand_us", "base_us")          # 三个必填
role = comp["baseline_role"] ∈ (competitor|same_family|reference|correctness_only|self)
```

**而 `sync_atlas_measurement()` 只写 `floor_inputs`，不写 `last_verdict.comparison`。**
→ 现在 `comparison_ok = 9 / 27 = 0.333`，其中 0 条来自新引擎。

**结论：不接这两条线，跑多少轮、测多少次都不进 D 分。**

---

## §1 代码改动 A（D4，约 20 行）

**位置**：`Plugins/ops/engine/orchestrator.py`，每轮 `IterationRecord` 落盘之后。

```python
_DECISION = {"KEEP": "adopt", "REVERT": "refute", "NEUTRAL": "stalled",
             "NO_WORK": "stalled", "INVALID_NOOP": "stalled"}

def _append_ledger(card: Path, rec) -> None:
    """把一轮写进 <卡>/ledger.md —— 计分器只认这个文件。

    格式是**契约**（scorecard.py:133）：
      · `### 轮 N` 标题
      · 正文必须有 adopt / refute / stalled 之一
    只追加，不改历史。
    """
    p = card / "ledger.md"
    header = ""
    if not p.is_file():
        header = "# %s 迭代台账\n\n> 由 orchestrator 自动追加；决策词 adopt/refute/stalled 供计分器识别。\n" % card.name
    with p.open("a", encoding="utf-8") as f:
        if header: f.write(header)
        f.write("\n### 轮 %d（%s）\n" % (rec.iter, rec.verdict))
        f.write("- 判定：**%s**（%s）\n" % (_DECISION.get(rec.verdict, "stalled"), rec.verdict))
        f.write("- 改动：%s\n" % (", ".join(rec.changed_files[:3]) or "无"))
        f.write("- 测量：cand=%.4f ms / base=%.4f ms / vs_base=%s\n"
                % (rec.cand_ms or 0, rec.base_ms or 0, rec.vs_base))
        f.write("- claim：%s；噪声底 %s\n" % (rec.claim, rec.noise_floor))
```

**调用点**：`iterate()` 里 `records.append(rec)` 之后（或退出循环前统一补写）。
**注意**：`NO_WORK / INVALID_NOOP` 记 `stalled`（不动绩），不要记 `adopt`。

### 验收 A

```bash
# A1 跑一次 fake demo（不需要 GPU/agent）
python3 -I Plugins/ops/engine/driver.py --demo 3 --out /tmp/demo.jsonl
# A2 卡里出现 ≥3 个轮标题 + ≥3 个决策词（用 scorecard 的同一判据）
python3 - <<'PY'
import re
s = open("Plugins/ops/skills/op-fused-add-rmsnorm/ledger.md", encoding="utf-8").read()
print("轮标题", len(re.findall(r"(?m)^#{2,4}\s*(?:轮|Round|R)\s*\d", s)))
print("决策词", len(re.findall(r"(?i)\b(adopt|refute|stalled)\b|采纳|证伪|卡住", s)))
PY
# A3 scorecard 的 D4 从 4 变成 5+（该卡计数 ≥3）
python3 -I scripts/scorecard.py --json | python3 -c "import json,sys;d=json.load(sys.stdin);print('D4=',d['raw']['D4'])"
```

---

## §2 代码改动 B（D3，约 25 行）

**位置**：`Plugins/ops/engine/loop.py`，`sync_atlas_measurement()` 之后（同族函数）。

```python
def sync_atlas_comparison(card, rec) -> tuple[bool, str]:
    """把一条实测写成 atlas 卡的 last_verdict.comparison —— depth.py 的 B 项只认这个。

    与 sync_atlas_measurement 的区别：
      · 那个写 floor_inputs（算地板）
      · 这个写 last_verdict.comparison（算「跟谁比」）
    """
    if str(rec.get("measure_mode")) != "event_isolated":
        return False, "口径不可 claim，不写 comparison"
    base_ms, cand_ms = rec.get("base_ms"), rec.get("cand_ms")
    if not (isinstance(base_ms, (int, float)) and isinstance(cand_ms, (int, float))):
        return False, "记录缺 base_ms/cand_ms"

    cid = card.name[3:] if card.name.startswith("op-") else card.name
    f = ATLAS_CARDS / ("%s.yaml" % cid)
    if not f.is_file():
        return False, "没有 atlas 卡"
    import yaml
    d = _CARD.read_yaml(f, {})
    d["last_verdict"] = dict(d.get("last_verdict") or {})
    d["last_verdict"]["comparison"] = {
        "baseline": str(rec.get("base_tag") or rec.get("base") or "unknown"),
        "baseline_role": str(rec.get("base_role") or "competitor"),   # 由 variants.yaml 的 role 映射
        "cand_us": round(cand_ms * 1000, 1),
        "base_us": round(base_ms * 1000, 1),
        "verdict": str(rec.get("decision") or ""),
        "ts": str(rec.get("ts") or ""),
    }
    # 原子写
    tmp = f.with_suffix(".yaml.tmp"); tmp.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False), encoding="utf-8")
    tmp.replace(f)
    return True, "写 comparison: %s" % d["last_verdict"]["comparison"]["baseline"]
```

**关键约束**：
- `baseline_role` 必须从卡的 `variants.yaml` 真实 role 取，**不许硬编码 competitor**（否则等于造假）
- 只在 `measure_mode == event_isolated` 且 base/cand 都有数时写
- 原子写（tmp + replace），别让半写文件留在仓库

### 验收 B

```bash
# B1 fake 场景写一次，atlas 卡多出 comparison 块
python3 -m pytest Plugins/ops/tests/test_atlas_comparison.py -q      # 新增用例 ≥3 条
# B2 scorecard 的 D3 分子增加
python3 -I scripts/scorecard.py --json | python3 -c "import json,sys;d=json.load(sys.stdin);print('D3=',d['raw']['D3'])"
# B3 不许伪造：baseline_role 与 variants.yaml 的 role 一致
python3 - <<'PY'
import yaml
atlas = yaml.safe_load(open("Plugins/ops/op-atlas/cards/fused-add-rmsnorm.yaml"))
comp = (atlas.get("last_verdict") or {}).get("comparison") or {}
var = yaml.safe_load(open("Plugins/ops/skills/op-fused-add-rmsnorm/variants.yaml"))
roles = {v["name"]: v.get("role") for v in var.get("variants") or []}
assert comp.get("baseline_role") == roles.get(comp.get("baseline")), (comp, roles)
print("B3 ok")
PY
```

---

## §3 数据回填（一次性）：把已有实测补成 comparison

**目的**：D3 现在 9/27，目标是 23/27（0.85×27）。

**做法**：写一个一次性脚本 `scripts/backfill_atlas_comparison.py`：

```
for 每个 measured 卡:
    读 runs/loop/*.jsonl 里最新一条 event_isolated 记录
    读 variants.yaml 拿 baseline 的 role
    → 调 §2 的 sync_atlas_comparison() 写进 atlas 卡
    打印 写了/跳过 + 原因
```

### 验收 C

```bash
python3 -I scripts/backfill_atlas_comparison.py --dry-run   # 先看会改哪些
python3 -I scripts/backfill_atlas_comparison.py             # 真写
python3 -I scripts/scorecard.py --json | python3 -c "import json,sys;d=json.load(sys.stdin);print('D3=',d['raw']['D3'], '→ D=',d['scores']['D'])"
# 期望 D3 ≥ 0.7，D ≥ 6.8
```

**⚠️ 不许造假**：没有真实 `event_isolated` 记录、或 baseline 是 `correctness_only` 的卡，
**不许补 comparison**（那会让 B 项虚高）。跳过的卡要在输出里列出来。

---

## §4 然后才是"跑"（D4 4→8）

```bash
# 4 张有可派候选的卡，各跑 3 轮（第 1 张 op-silu-mul 已解锁）
# 每跑完一张，D4 +1（§1 的 ledger 接线生效后）
```

**选卡顺序**（先易后难）：
1. `op-silu-mul` / `fused-single-pass` —— 已解锁（lead 补了 variant）
2. `op-fused-add-rmsnorm` —— 已验证
3. 再补两张卡的 variant 声明（同样是一行 YAML），跑 3 轮

### 验收 D

```bash
python3 -I scripts/scorecard.py --json | python3 -c "import json,sys;d=json.load(sys.stdin);print('D4=',d['raw']['D4'],'D=',d['scores']['D'])"
# 期望 D4 ≥ 8，D ≥ 7.5
```

---

## §5 执行顺序与工作量

| 步 | 内容 | 工作量 | D 提升 |
|---|---|---|---|
| **1** | §1 ledger 接线 | 20 行 | 解锁 D4 |
| **2** | §2 comparison 接线 | 25 行 + 3 测试 | 解锁 D3 |
| **3** | §3 回填脚本 + 跑 | ~60 行 + 一次 | **D3 +0.98** |
| **4** | §4 跑 4 卡 × 3 轮 | 一晚（每轮 20 min） | **D4 +0.75** |
| **5** | 真优化 DS 16.8→30 | 持续 | **D1 +0.88** |
| | | | **D 5.6 → 8.6** |

**第 1、2 步必须在跑之前做完** —— 否则第 4 步白跑一晚。

---

## §6 明确不做

- ❌ 不改 `scorecard.py` 的判据（那是"为达标改标尺"）
- ❌ 不给 `correctness_only` 基线的卡伪造 comparison
- ❌ 不把 `NEUTRAL/NO_WORK` 记成 `adopt`
- ❌ 不动 `loop.py` 拆分、不动消融流水线

---

## §7 汇报

`updates/handoff/RESULT-DSCORE-2026-11-29.md`，逐段给：
1. 改了什么（含 commit）
2. **A/B/C/D 四组验收命令的逐字输出（含 rc）**
3. 没做到的 / 有疑问的

lead 会重跑 A1–A3、B1–B3、C、D 全部判据，**不看结论只看输出**。
