# 方案 · 错题治理：让「卡 = 题面」变成机器可检的硬约束

> 2026-11-30。`card_spec_check` 发现我们的卡与题面不是同一个算子，
> 于是产生「-41.7%」这种自欺的赢。
> **本文件是完整方案：先修检查器自己的 2 个假阳性，再接线，再重测。**

---

## 一、问题（证据链，全部 lead 实测复核）

### 1.1 主仓的 `op-moe-topk-gating` 与题面不是同一算子（6 处）

```
$ python3 -I scripts/card_spec_check.py \
    --card Plugins/ops/skills/op-moe-topk-gating \
    --spec scripts/specs/moe-gating-l1.yaml

✗ 有 6 处不一致
  - 输入缺 gating_output（题面有、卡里没有）
  - 卡里多出输入 ['x', 'W_gate'] —— 把 GEMM 也算了进来
  - 题面不归一化，但卡 math 写了归一化
  - 常量 E：题面 64 vs 卡 128（decode-m1 / decode-m32 / prefill-8k）
  - 常量 E：题面 64 vs 卡 100（e-not-pow2）
```

**卡的 math（错）**：`w, idx = normalize(topk(softmax(x @ W_gate^T), K))`
**题面的 math（对）**：`p = softmax(gating_output, -1); w, i = topk(p, K)；w 不归一化`

**→ 两个不同的算子。**

### 1.2 正确的新卡 `op-moe-gating-curated` **只在沙箱里**

```bash
$ git log -- Plugins/ops/skills/op-moe-gating-curated/   # 空
$ ls Plugins/ops/skills/ | grep curated                   # 无
$ ls /tmp/opbench-run/arm-C/moe-gating-l1/attempt-1/skill/.../op-moe-gating-curated
  → 在（沙箱内，opb_c 所有）
```

**后果：任何从主仓起的新跑都不会有它，会再次落到错卡上。**

### 1.3 🔴 `card_spec_check` 自己还有 2 个假阳性

对**正确的** curated 卡跑检查：

```
✗ 有 2 处不一致
  - `gating_output` dtype：题面 fp32 vs 卡 float32        ← 同一个 dtype 的两种写法
  - 题面**不归一化**，但卡 math 写了归一化：
    'p = softmax(...); w, i = topk(...) 降序；**w 不归一化**'   ← 卡明明写了"不归一化"
```

**两个 bug**：
1. **dtype 别名没归一化**：`fp32` / `float32` / `float` 是同一个东西
2. **否定词没识别**：`不归一化` / `未归一化` / `no-norm` 被当成"写了归一化"

**→ 检查器现在不能直接当闸门，否则会把正确的卡也拦掉。**

### 1.4 作废清单（离它越近的数字越不可信）

| 数字 | 出处 | 判定 |
|---|---|---|
| **-41.7%**（0.0912 vs 0.1565） | `5daa91c`，`op-moe-topk-gating` | ❌ **作废**（错算子：多了 GEMM + 归一化） |
| `skillhub-fp32c` 系列 | 同上 | ❌ 作废 |
| 三臂 C 的 moe `0.0232` | `op-moe-topk-gating` | ❌ 作废 |
| 三臂 C 的 moe `0.0429`（11:07） | `op-moe-gating-curated` | 🟡 **口径对，需复测**（当轮无 report） |
| 三臂 D 的 moe `0.0093` | SkillHub 自己按题面实现 | ✅ 待与 0.0429 同口径比较 |
| norm / mla 三题 | 与 moe 卡无关 | ✅ 不受影响 |

---

## 二、方案：5 块，顺序不能反

```
P0-1  修检查器的 2 个假阳性           ← 不做，后面接线会把好卡拦掉
P0-2  提交 curated 卡进主仓           ← 不做，新跑还是用错卡
P1-1  参考实现交叉校验（claim 第六项） ← 防今早那种 reference bug 复发
P1-2  next/status 前置卡检查          ← 防 agent 在错题上干活
P1-3  任务 → 卡显式绑定               ← 根治"靠名字猜卡"
```

---

## 三、P0-1：修 `card_spec_check` 的 2 个假阳性（2 小时）

### 3.1 dtype 别名归一化

`scripts/card_spec_check.py` 里加一份 `_DTYPE_ALIAS`：

```python
_DTYPE_ALIAS = {
    "fp32": "float32", "float": "float32", "float32": "float32", "f32": "float32",
    "fp16": "float16", "half": "float16", "float16": "float16", "f16": "float16",
    "bf16": "bfloat16", "bfloat16": "bfloat16",
    "fp64": "float64", "double": "float64", "float64": "float64",
    "int8": "int8", "int32": "int32", "int64": "int64",
}

def _norm_dtype(s):
    return _DTYPE_ALIAS.get(str(s or "").strip().lower(), str(s or "").strip().lower())
```

比较时两边都过 `_norm_dtype`。

### 3.2 否定词识别

现在大概率是 `if "归一化" in math` 这种朴素匹配。改成：

```python
_NEG = ("不归一化", "未归一化", "不除以", "no-norm", "nonorm",
        "without normalization", "不进行归一化", "不做归一化")

def _has_normalization(math_text: str) -> bool:
    """判断 math 里**声称要归一化**。

    先剔掉否定短语再找"归一化" —— 否则 `w 不归一化` 会被误判成"写了归一化"。
    """
    t = str(math_text or "").lower()
    for neg in _NEG:
        t = t.replace(neg, "")
    return ("归一化" in t) or ("normalize" in t)
```

### 验收

```bash
# V1 正确的 curated 卡 → 0 处不一致
python3 -I scripts/card_spec_check.py \
  --card <cloned curated card> --spec scripts/specs/moe-gating-l1.yaml
# 期望：rc=0，"0 处不一致"

# V2 错的 op-moe-topk-gating → 仍报错（不能因为修假阳性而漏真问题）
python3 -I scripts/card_spec_check.py \
  --card Plugins/ops/skills/op-moe-topk-gating --spec scripts/specs/moe-gating-l1.yaml
# 期望：仍报 ≥3 处（输入 / GEMM / E）

# V3 回归测试
python3 -m pytest Plugins/ops/tests/test_card_spec_check.py -q
# 至少 6 条：真阳性 3 / 假阳性 3（fp32 vs float32 / 不归一化 / no-norm）
```

---

## 四、P0-2：提交 curated 卡进主仓（10 分钟）

```bash
CURATED=/tmp/opbench-run/arm-C/moe-gating-l1/attempt-1/skill/Plugins/ops/skills/op-moe-gating-curated
cp -a "$CURATED" Plugins/ops/skills/
rm -rf Plugins/ops/skills/op-moe-gating-curated/{__pycache__,runs}
git add Plugins/ops/skills/op-moe-gating-curated
git commit -m "feat(card): op-moe-gating-curated —— 与题面逐项一致的 moe-gating 卡"
```

**同时给错卡标 deprecated**：

```yaml
# Plugins/ops/skills/op-moe-topk-gating/contract.yaml 顶部追加
deprecated: true
deprecated_reason: "math 含 GEMM + 归一化，与 opbench 题面 moe-gating-l1 不是同一算子（见 DISPATCH11 §0）"
replaced_by: op-moe-gating-curated
```

**并且**：`backends.next_candidate()` 遇到 `deprecated: true` 的卡 → 返回 None + 提示 `replaced_by`。

### 验收

```bash
git log --oneline -1 -- Plugins/ops/skills/op-moe-gating-curated/   # 有提交
python3 -I scripts/card_spec_check.py --card Plugins/ops/skills/op-moe-gating-curated \
  --spec scripts/specs/moe-gating-l1.yaml                            # 0 处（依赖 P0-1）
python3 - <<'PY'
import sys; sys.path.insert(0,'Plugins/ops/engine')
from pathlib import Path
from backends import RealBackend
b = RealBackend.__new__(RealBackend); b.card = Path("Plugins/ops/skills/op-moe-topk-gating")
print("deprecated 卡的可派候选:", b.next_candidate())   # 期望 None
PY
```

---

## 五、P1-1：参考实现交叉校验（claim 第六项，半天）

### 做什么

在 `claim` 的五项后加第六项 `reference_match`：

```
当卡注册了 role: competitor 的变体时：
  1. 各跑一次 acc_probe（competitor vs reference()）
  2. 若 index_mismatch / n > 50%，或 max_ulp > 2
     → claim 判 FAIL:reference_suspect
  3. 判词要写：**这不是候选的错，是卡的参考实现可能坏了**
```

**为什么最高价值**：今早那个 `_stable_topk` 复合键 bug
（`key*(E+1)+idx/(E+1)` 在 E=128 时退化 → row0 返回 `[116,0,1,...]`）
**会当场暴露**，而不是等三臂跑完、写进报告才发现。

### 修改点

- `Plugins/ops/engine/judge.py`（291 行）里加一个函数
- `loop.py claim` 的五连后追加
- **不改已有五项阈值**，只新增第六项

### 验收

```bash
# V1 用当年的 bug 做回归（fake 卡里把 reference 故意写错）
python3 -m pytest Plugins/ops/tests/test_reference_suspect.py -q    # ≥4 条
# V2 正常卡不受影响
python3 -I Plugins/ops/engine/loop.py -C Plugins/ops/skills/op-moe-gating-curated claim --tag <tag> --json
# 期望：checks 里有 reference_match，且 PASS
```

---

## 六、P1-2：`next`/`status` 前置卡检查（2 小时）

### 做什么

卡在 `contract.yaml` 里声明 `spec: moe-gating-l1`（可选字段）。
`loop.py next` / `status` 在**派出候选之前**：

```python
if card_meta.get("spec"):
    r = card_spec_check.check(card_dir, specs_dir / (card_meta["spec"] + ".yaml"))
    if not r.ok:
        print("✗ 这张卡的建模与题面 %s 不一致，拒绝派发：" % card_meta["spec"])
        for line in r.diffs:
            print("   ", line)
        print("   修法：改 %s/contract.yaml 让它与题面一致，或换卡" % card_dir)
        return 2
```

**agent 就不会在错题上认真干活。**

### 验收

```bash
# V1 错卡声明 spec → next 拒绝（rc=2）
# V2 对卡 → next 正常返回候选
# V3 没声明 spec 的卡 → 不受影响（向后兼容）
```

---

## 七、P1-3：任务 → 卡 显式绑定（2 小时）

### 做什么

`scripts/specs/<task>.yaml` 里加 `card:` 字段：

```yaml
id: moe-gating-l1
card: op-moe-gating-curated      # ← 显式指定，不再靠名字猜
```

**并且**：三臂 C 臂的 prompt 里**直接给这张卡**（从 spec 读），不靠 agent 自己找。

**为什么需要**：我用模糊匹配试过，`moe-gating-l1` 会匹配到 `op-moe-align-permute`（完全错）。

### 验收

```bash
python3 -I scripts/card_spec_check.py --list     # 列出所有题 → 卡的绑定
# 期望：每个 spec 都有 card 字段，且指向的卡存在
```

---

## 八、P2：用 curated 卡重测 moe 基线（1 小时）

**P0/P1 做完后**，用正确的卡跑一次基线：

```bash
loop.py -C Plugins/ops/skills/op-moe-gating-curated run <tag> --deliver <ws>/results/bench_std.json
```

**期望**：得到一个与 SkillHub 同口径（E=64, TOPK=8, M=128）的数字，
**和 D 臂的 0.0093 可比**。

**注意**：当前三臂跑出的 `0.0429` 是 curated 卡的、但**同轮没有 report**，
按 DISPATCH9 的硬门应判 NEUTRAL。重测要带 `--deliver` + report。

---

## 九、排期

| 步 | 内容 | 工作量 | 依赖 |
|---|---|---|---|
| **1** | P0-1 修检查器假阳性 | 2 小时 | — |
| **2** | P0-2 提交 curated 卡 + 标 deprecated | 10 分钟 | — |
| **3** | P1-1 参考交叉校验 | 半天 | — |
| **4** | P1-2 next 前置检查 | 2 小时 | 1、2 |
| **5** | P1-3 任务→卡绑定 | 2 小时 | 2 |
| **6** | P2 重测 moe 基线 | 1 小时 | 1、2 |

**1、2 可以今天做完；3–6 明天。**

---

## 十、明确不做

- ❌ **不删** `op-moe-topk-gating`（保留 + 标 `deprecated: true`）
- ❌ **不改** claim 已有五项阈值（只加第六项）
- ❌ **不删**历史实验记录（保留，标 `wrong_card`）
- ❌ **不在检查器修好前**把它接成硬闸门（会把好卡拦掉）
- ❌ **不因为"-41.7% 作废"就否定整轮工作** —— 三臂的 norm/mla 两题不受影响

---

## 十一、一句话

> **今天的教训不是"数字算错了"，是"我们从来没验证过卡和题面是不是同一件事"。**
> **而检查器自己也有假阳性 —— 所以第一步是修它，不是接它。**
> **顺序：修检查器 → 提交对卡 → 加两道闸（reference + next）→ 显式绑定 → 重测。**
