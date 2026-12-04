# 结构化审计 · 2026-11-28 23:00 · 全盘 review

> 业主的假设：「输出越结构化，工作流越顺」。**这个假设是对的，而我们正好在某一层上严重不结构化。**

---

## 一、总评：**数据层 9 分，命令层 2 分**

| 层 | 结构化程度 | 证据 |
|---|---|---|
| **数据文件** | **9/10** ✅ | `IterationRecord`（18 字段 dataclass）、`runs/loop/*.jsonl`、`tolerance.json`（含 sha256）、`bench_std.json`、`variants.yaml` |
| **内部函数返回** | **8/10** ✅ | `dict` / dataclass / `List[IterationRecord]`，没有"返回一段话让上层解析" |
| **agent 输出** | **8/10** ✅ | **设计正确**：只留痕，不解析（`change` 字段是自由文本，但不参与任何判定） |
| **源码解析** | **4/10** ⚠️ | `backends.py:329` 用正则扫 `_common.py` 的 `VARIANTS = (...)` |
| **命令输出** | **2/10** ❌ | **14 个子命令里只有 2 个有 `--json`，而 `claim` 没有 → 两个消费者在解析中文文案** |

**总分约 6.2/10。**

---

## 二、❌ 最严重的一处：`claim` 没有 `--json`，于是 driver 在解析中文

### 现状（三处代码）

**生产者**（`loop.py:2334`）：

```python
print("结论：**PASS** —— 这条结论可以进报告（五项性质齐全）")
```

**消费者 1**（`backends.py:230-234`）：

```python
if "没有 tag=" in c.stdout and variant_hint:   # ← 解析中文
    ...
if "结论：**PASS**" in c.stdout:                # ← 解析中文
    claim = "PASS"
fails = [ln for ln in c.stdout.splitlines() if ln.strip().startswith("✗")]  # ← 解析符号
```

**消费者 2**（`iterate.py:304-313`）：同样的三行。

### 为什么这是结构性问题（不只是丑）

1. **改一句文案就改判定**：把「结论：**PASS**」改成「判定：通过」，driver 立刻全部判 FAIL，且**不会有任何报错**。
2. **无法本地化/换风格**：想改输出措辞，先得改两处解析代码。
3. **测试脆弱**：测试要么测中文串，要么绕开这条路径。
4. **driver 分不清失败原因**：靠 `startswith("✗")` 收集原因，拿不到机器可判的 `reason` 码。

### 修法：`claim --json`（约 20 行）

```json
{
  "tag": "fa-rms-mr8",
  "verdict": "FAIL",
  "exit_code": 1,
  "checks": [
    {"name": "caliber",  "label": "口径可 claim", "passed": true,
     "why": "measure_mode=event_isolated"},
    {"name": "repro",    "label": "可复现",       "passed": true,  "why": "..."},
    {"name": "impl",     "label": "实现可定位",   "passed": true,  "why": "..."},
    {"name": "env",      "label": "环境已冻结",   "passed": true,  "why": "..."},
    {"name": "evidence", "label": "有精度证据",   "passed": false,
     "why": "证据种类必须是 independent_reference / vendor_library"}
  ],
  "reasons": ["evidence_unverified"]
}
```

**消费者改成**：

```python
claim = json.loads(c.stdout)          # 没有中文解析
ok = claim["verdict"] == "PASS"
```

**验收**：

```bash
# 1) --json 输出可被解析
python3 -I Plugins/ops/engine/loop.py -C <卡> claim --tag <tag> --json | python3 -c "import json,sys;d=json.load(sys.stdin);assert 'checks' in d and 'reasons' in d"
# 2) 引擎里不再解析中文
grep -rn '结论：\*\*PASS\*\*\|没有 tag=\|startswith("✗")' --include='*.py' Plugins/ops/engine | wc -l   # 期望 0
# 3) 改文案不影响判定（回归保护）
#    把 "结论：**PASS**" 改成任意文案，跑 pytest，判定逻辑必须仍全绿
```

---

## 三、其余缺口（按价值排序）

| # | 缺口 | 现状 | 建议 |
|---|---|---|---|
| **S2** | `run` 无 `--json` | driver 靠 glob 账本目录再取 `recs[-1]`（能跑，但绕） | `run --json` 输出 record 本体 + decision + 落盘路径 |
| **S3** | `status` / `queue` / `report` / `enumerate` / `verify` 无 `--json` | 只有人类表格 | 至少 `status --json`（driver 用它做 quota 判断） |
| **S4** | 正则解析 `_common.py` 的 `VARIANTS` | `re.search(r"^VARIANTS\s*=\s*\(([^)]*)\)")` —— **已经被单行 dict 坑过一次**（HIP_VARIANTS） | 改用 `ast.parse` + 找 `Assign`；或在卡里提供 `variants()` 函数 |
| **S5** | 没有"命令 → 机器输出"的契约表 | 谁知道哪个命令能喂给机器？ | 在 `docs/architecture/ENGINE.md` 加一张表：命令 / `--json` / 消费者 |

**已有 `--json` 的**（做对了）：`resume --json`、`next --json`、`cli explore/floor --json`、`judge --json`（隐式）、`ablate --json`。

---

## 四、`agent 输出` 这一层 —— 设计是对的，别改

现在的做法：

```python
change = backend.run_agent(prompt)     # 自然语言，只留痕
rec.change = change[:4000]             # 进记录，但**不参与任何判定**
```

**这是正确的**：agent 的自然语言本来就不可靠，拿它做判定等于把噪声当信号。
我们的判定 100% 来自 `loop.py` 的账本 + `claim` 的机器输出。

**唯一可以加的**：给 agent 输出要求一个**极简结构**（比如最后一行 `CHANGED: a.py,b.py`），
但**只用于"agent 自己说改了什么"的留痕展示**，不用于判定 —— 优先级低。

---

## 五、整改清单（可执行）

```
S1  claim --json              ← 最高价值，替掉两处中文解析（~20 行）
S2  run --json                ← driver 不再 glob 账本（~15 行）
S3  status --json             ← quota/next 判断（~10 行）
S4  VARIANTS 用 AST 解析       ← 替掉正则（~15 行）
S5  docs/architecture/ENGINE.md 加契约表    ← 文档（~20 行）
```

**S1+S2 做完，结构化程度 6.2 → 8.0；S4 补上 → 8.5。**

---

## 六、一句话

> **我们的"数据"已经高度结构化（JSONL/dataclass/冻结容差），
> 但"命令"还停在人类文案层 —— 而 driver 正在解析这些文案。**
> 这是整条链上唯一一处"用字符串匹配做控制流"的地方，
> 也是**改一句话就能让所有判定静默失效**的地方。S1 必须做。
