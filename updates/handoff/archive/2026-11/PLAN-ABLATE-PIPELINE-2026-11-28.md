# 方案 · 消融流水线（把已有的 ablate.py 接进 orchestrator）

> 前置：先修完 `UPDATE-MULTIROUND-2026-11-28-2220.md` 里的两个 bug，并跑通一次 3 轮。
> 本方案不新增归因算法 —— 算法我们已经有了，缺的是它前面那一环。

---

## 一、现状：算法有，流水线缺一半

```
scripts/ablate.py          316 行   归因算法（纯读）
tests/test_ablate.py       310 行   24 条用例
--selftest                 正向 1 + 反向 6 + 边界 1 全 PASS
```

它的能力（比 SkillHub 的 209 行严）：

| 项 | 我们 |
|---|---|
| 显著性 | `3×max(MAD)`（复用 `loop.py::_significant()`，判据只有一份） |
| 口径 | `measure_mode` 三态；`back_to_back` 判不可 claim、不进合计 |
| spec 校验 | `derived_from: champion\|baseline` 强制；引用不存在的 tag → rc=2 |
| 诚实性 | `share<0.8` 或 `share>1.2` → `unexplained`；全不显著 → `no_significant_attribution` |

**但它第一行就写着**：`纯读：不跑 bench / 不写 runs/ / 不改卡片`。

**缺的那一半**：谁去生成"冠军减去某项"的变体？谁去把它们逐个测出来？

SkillHub 的做法是**假设 agent 已经生成好了**（`iterv{i}/ablations/{method_id}/kernel.<ext>`）。
我们现在有 `orchestrator`，可以把这个假设变成自动步骤。

---

## 二、设计：`orchestrator --task-kind ablate`

现在的 orchestrator 一轮是：

```
render_prompt → agent（写实现）→ commit → loop.py run → claim → verdict → record
```

加一个任务类型，只换 prompt 和收尾：

```
--task-kind implement（默认）   → 现有行为
--task-kind ablate              → prompt 改成"逐项删方法，生成 N 个消融变体"
                                   → 引擎逐个 run（tag 天然不同）
                                   → 自动生成 spec → 调 ablate.py
                                   → 把归因写进 record
```

### 2.1 前置条件（不满足就 fail fast，别空跑）

```python
def preflight_ablate(card, champion_tag) -> list[str]:
    """返回问题列表；非空拒绝开跑。"""
    probs = []
    rec = latest_record(card, champion_tag)
    if not rec:
        probs.append("冠军 tag %r 没有 run 记录 —— 先跑一次再消融" % champion_tag)
    elif not str(rec.get("measure_mode")) == "event_isolated":
        probs.append("冠军记录不是 event_isolated，不可 claim，消融没有意义")
    methods = (load_candidates(card).get("methods") or [])
    if len(methods) < 2:
        probs.append("方法数 < 2（当前 %d）—— 消融至少要能删两项" % len(methods))
    return probs
```

### 2.2 prompt（给 agent 的，只做一件事）

```
# 消融任务：<卡> / 冠军 = <champion_tag>

冠军实现用了这 N 项方法：<methods 列表>
你的任务：**逐个删掉一项**，各生成一个变体（N 个），每个变体：
  ① 只删这一项，其它保持与冠军逐字节相同
  ② 在 _common.py 注册成 `<champion>-no-<method>`（VARIANTS/HIP_VARIANTS）
  ③ 保证数值仍正确（删错了就说明这不是可消融的方法，如实标注）
不要测性能。删完就停，一句话说每个变体删了什么。
```

### 2.3 引擎侧（新增 ~80 行）

```python
# 1) 逐个测量（复用现有 run 路径，不用新代码）
for m in methods:
    tag = "%s-no-%s" % (champion, m["id"])
    backend.eval(tag)                       # 落 runs/loop/*.jsonl

# 2) 自动生成 spec（不再手写）
spec = {
    "baseline": baseline_tag,
    "champion": champion_tag,
    "ablations": [
        {"id": m["id"], "tag": "%s-no-%s" % (champion, m["id"]),
         "derived_from": "champion",
         "numerically_valid": bool(acc_ok_for_that_tag)}
        for m in methods
    ],
}

# 3) 调 ablate.py（子进程，判据不复制）
r = subprocess.run([sys.executable, "-I", "scripts/ablate.py",
                    "--card", card, "--spec", spec_path, "--json"], ...)
```

### 2.4 判定语义（照 ablate.py 的退出码，不重写）

| ablate.py 退出码 | record.verdict | 含义 |
|---|---|---|
| 0 | `ATTRIBUTED` | 收益被解释（`sum(share) ∈ [0.8, 1.2]`） |
| 1 + `unexplained` | `UNABLE_TO_EXPLAIN` | **诚实报告"没解释清楚"**，不许编 |
| 1 + `no_significant_attribution` | `NO_ATTRIBUTION` | 各项都不显著 → 冠军的提升可能只是噪声 |
| 2 | `SPEC_ERROR` | 数据/spec 不可用，不是判据结论 |

**新增 `IterationRecord.attribution` 字段**：

```python
attribution: dict | None   # {"share_sum": 1.02, "items": [{"id":..., "delta_ms":..., "share":...}]}
```

---

## 三、验收（四条）

```bash
cd /workspace/tookit-skills

# A1 ablate.py 仍能独立跑（回归基线）
python3 -I scripts/ablate.py --selftest | tail -1          # 期望 selftest PASS
python3 -m pytest Plugins/ops/tests/test_ablate.py -q      # 期望 24 passed

# A2 spec 是**自动生成**的，不是手写
ls .artifacts/driver/<run>/ablations/*.yaml                # 存在且由 orchestrator 写出

# A3 record 里有 attribution
python3 -c "
import json,glob
rs=[json.loads(l) for f in glob.glob('.artifacts/**/iterate-*.jsonl',recursive=True) for l in open(f) if l.strip()]
a=[r for r in rs if r.get('attribution')]
print('有归因的记录:', len(a))
print(a[0]['attribution'] if a else None)"

# A4 诚实性：构造"各项都不显著"的 fake → 必须 NO_ATTRIBUTION，不许 ATTRIBUTED
python3 -m pytest Plugins/ops/tests/test_orchestrator_ablate.py -q -k no_attribution
```

**并通过一次真跑（在 `op-fused-add-rmsnorm` 上）**：
- 冠军 = `fa-rms-mr8`（今天 -36.8% 的那个）
- 它的方法至少两项（BLOCK_ROWS 多行 + 尾块处理）
- 期望：生成 2 个消融变体 → 测 → `ATTRIBUTED` 或诚实的 `UNABLE_TO_EXPLAIN`

---

## 四、为什么值得做（排在这两个 bug 之后）

1. **它补的是"深度"而不是"广度"** —— 今天那个 KEEP 的 -36.8% 我们只知道"快了"，不知道"哪一项带来了多少"。
2. **它验证 orchestrator 的通用性** —— 换个 prompt 就能干别的活，说明它不是"只会写变体的脚本"。
3. **几乎不新增代码** —— 归因算法（316 行）和测量路径都有了，新增主要是 prompt + ~80 行编排。
4. **它天然防造假** —— ablate.py 的反向用例已经把"硬凑数字"堵死了（share 越界就 `unexplained`）。

---

## 五、排期

```
1. 修 UPDATE-MULTIROUND 的两个 bug（correctness 语义 / NO_WORK）   ← 先
2. 跑通一次真 3 轮                                                  ← 先
3. 本方案：--task-kind ablate（P1，约半天到一天）
4. 然后是 SkillHub 的另两件：branch_explore 批量择优 / autotune 公平性预检
```
