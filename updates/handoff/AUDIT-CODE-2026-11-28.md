# 代码审计 · 2026-11-28 22:45 · 模板化 / 重复 / 低效

> 业主：「渲染做成模板占位符，类似这种我们代码中重复、低效的地方，帮我浏览一下」
> 方法：AST 扫描 engine/ + scripts/ 的文本密度、近重复函数、惯用法统计。

---

## 一、模板化：**已经做了大半**，只剩一块大的

`engine/instrument/` 这套范式已经建好并铺开：

```
engine/instrument/__init__.py          render(name, **ctx)，{{key}} 占位，缺失→空串
engine/instrument/prompts/
    student.md          22 行   ← 实现者任务
    system_student.md   29 行   ← 实现者角色契约
    next_step.md        62 行   ← 下一步（按 <!-- name --> 分片段）
    explore.md           5 行   ← 出题头
```

**已经迁完的**（`append` 归零，全部走模板）：

| 文件 | 之前 | 现在 |
|---|---|---|
| `nextstep.py` | 25 次 append | **0**（3 处 instrument） |
| `propose.py` | 19 次 append | **0**（2 处 instrument） |
| `ablate.py` | 手拼报告 | **0**（3 处 instrument） |
| `prompt.py` | 45 行手拼 | 模板 + 上下文 |

### 唯一剩下的：`loop.py::write_report`

```
def write_report(...)     89 行 / 56 次 L.append / 0 处 instrument
```

**它是最该模板化的一个** —— 生成的是 `report.md`，**对外文本契约**（题面六问、数字口径）。

**建议**：`instrument/prompts/report.md`

```markdown
# {{card}} — 实测报告（由 loop.py 生成）

> 本文件由 `loop.py run` 用**实测数据**生成；判定与数字可回溯到
> `{{card}}/runs/loop/*.jsonl`。

## 1. 落到的实现
- 变体名：`{{tag}}`
- 适配器：`{{card}}/bench/ab.py`
- 口径：`{{measure_mode}}`（{{claimable_note}}）

## 2. 实测耗时
{{timing_table}}

## 3. 有效流量与达成率
{{traffic_table}}
...
```

代码侧只剩 `_tables(rec, floor) -> dict[str, str]` 几个纯函数，89 行 → 约 35 行。

**验收**：`report.md` 逐字不变（golden test），`write_report` ≤ 40 行、0 次 append。

---

## 二、重复：`_load` 家族（**10 处定义 / 31 次调用**）

同一段"按路径加载模块"写了 10 遍，只有错误处理不一样：

```python
# nextstep.py:51          _load(name)            key="_ns_*"    无错误处理
# signals.py:32           _engine(name)          key="_ops_engine_*"  无错误处理
# judge.py:52             _load_common()         加载卡的 _common.py
# loop.py:225             _load_measure_mode()   key="_op_measure_mode"  try/except→None
# loop.py:1439            _load_floor()
# ablate.py:35            _load_yaml(path)
# atlas_query.py:73       _load_yaml(p)
# op_bootstrap.py:763     _load_json(p)
# ingest_check.py:446     _load_jsonl(p)
# depth.py:75             _load(p)
```

`importlib.util.spec_from_file_location` 全仓 **31 次 / 24 个文件**。

### 建议：`engine/_loader.py`（约 40 行，替掉 10 处）

```python
def load_module(key: str, path: Path):
    """按路径加载模块（带缓存）。唯一实现。"""
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, str(path))
    if spec is None:
        raise ModuleNotFoundError(str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[key]        # ← 关键：失败的模块不许留在缓存里
        raise
    return mod


def sibling(name: str):             # engine/ 下的兄弟模块
    return load_module("_ops_engine_" + name, Path(__file__).parent / (name + ".py"))


def script(name: str):              # scripts/ 下的脚本
    return load_module("_op_script_" + name, REPO_ROOT / "scripts" / (name + ".py"))
```

**顺带修一个真 bug**：`loop._load_measure_mode()` 失败时**不清理 `sys.modules`** ——
第一次失败后，缓存里留着一个只执行了一半的模块，**后续调用会拿到坏模块**。

**验收**：`grep -c spec_from_file_location` 从 31 降到 ≤5；加载失败后第二次调用能重试。

---

## 三、`except Exception`：102 次 / 34 个文件

这个数字本身不是错（fail-closed 需要兜底），但**我们已经吃了一次亏**：

> `judge.py` 的 `except Exception: return "self-consistent-only"`
> —— 把「解析失败」伪装成「确实没有独立证据」，是一个真 bug（已修）。

**建议分类处理**（不用全改）：

| 类型 | 处置 |
|---|---|
| **fail-closed 型**（返回 None/False 让调用方拒绝） | 保留，但**至少留一行 stderr 说明吞了什么** |
| **静默降级型**（出错就当"没有"） | 逐个审：改成显式状态（`unknown` / `error`）或收窄异常类型 |
| **CLI 兜底型**（`main()` 最外层打印错误） | 保留 |

**最小动作**：新增一条 lint —— `except Exception:` 之后**紧跟 `return`/`pass` 且函数体无 print/log** 的，列为待审清单。

---

## 四、低效：两处

### 4.1 `load_candidates()` 无缓存，28 次调用 / 8 个文件

`card.read_yaml` 每次都重新读文件。`nextstep.plan_next` 这类函数里会调多次
（preflight、implementable_variants、done_variants 各一次），**同一个 YAML 被读 3–5 遍**。

**建议**：`card.py` 加一个 `functools.lru_cache`（按 `(path, mtime)` 缓存，mtime 变了就失效）。
**风险**：低（读卡是纯函数）。**收益**：`next` 的启动耗时可见下降。

### 4.2 `_load` 在少数地方没有 `sys.modules` 缓存

`judge._load_common()` 每次调用都会重新 exec 卡的 `_common.py`（那是最大的一个文件）。
一次 `judge generate` 会调 2 次 → 重复 exec。

**建议**：并入 `_loader.load_module` 后自动带缓存。

---

## 五、结论与顺序

| 项 | 价值 | 风险 | 建议 |
|---|---|---|---|
| **① `write_report` 模板化** | 高（89 行 → ~35，对外契约集中） | 中（必须逐字不变，先写 golden） | **先做** |
| **② `_loader.py` 合并 10 处** | 中高（顺带修真 bug） | 低 | 第二 |
| **③ `load_candidates` 缓存** | 中（启动/plan 变快） | 低 | 第三 |
| ④ `except Exception` 分类 | 中（防第二起"静默降级"） | 低（只加 lint，不改行为） | 之后 |

**不要做**：`loop.py` 拆文件（业已定调：不拆）。
**不要做**：把 `gen_code_map.py` 的 markdown 生成也模板化 —— 它是一次性脚本，收益低于风险。

---

## 六、一句话

> **模板化这活已经做了 80%（student / next_step / explore / system_student / ablate 都迁完了），
> 只剩 `write_report` 这一块 89 行。真正值得动的是另外两件：
> 10 处重复的 `_load` 合并（顺带修一个缓存脏模块的 bug），
> 和 `load_candidates` 加缓存（现在同一个 YAML 一次 `next` 要读 3–5 遍）。**

---

# 附录 · 命令模板化（playbook）—— 业主 22:50 建议的评估

## 一、先分清两类"命令"，混淆会做错

| 类型 | 谁消费 | 正确做法 | 模板化？ |
|---|---|---|---|
| **执行命令** | `subprocess` | **argv list**（`["python3","-I",str(loop),...]`） | ❌ **不要**（字符串→再解析是倒退） |
| **展示命令** | 人或 agent 复制粘贴 | 字符串 | ✅ **要**（模板/playbook） |

**实测**：全仓 44 处 `subprocess` 调用，**23 处已经传 argv list**，只有 6 处 `shell=True`。
**执行层是对的，不该动。**

需要模板化的是**展示层**。

## 二、展示命令现在散在 5 个地方（约 15 条）

```
nextstep.py   ~6 条  run / next / claim / explore / implement / fix
loop.py        3 条  explore / run / 另一处拼接
judge.py       1 条  calibration_cmd
backends.py    4 条  引擎测量命令
propose.py     ? 条
```

现在都是就地 `"%s ..." % (...)` 拼的。**后果**：

> 将来 `loop.py run` 加一个必填参数（比如 `--repeat 3`），
> **要改 5 个文件里的 6 处字符串**，漏一处就是"文档给了一条跑不通的命令"
> —— 这个坑我们踩过（`next` 给的相对路径命令在沙箱里跑不起来，`93b6bbf` 修的就是它）。

## 三、方案：`engine/playbook.py`（约 50 行）

```python
# -*- coding: utf-8 -*-
"""展示给用户/agent 的命令模板 —— **唯一真源**。

执行层不用本模块（执行用 argv list，见 backends.py / loop.py）；
这里只管「复制粘贴即可」的那一行。

为什么集中：命令里带绝对路径与必填参数，散在 5 个文件里改一处漏四处，
漏掉的那处就是一条跑不通的指令（2026-11-28 踩过：相对路径命令在沙箱里跑不起来）。
"""
from __future__ import annotations
from pathlib import Path

_ENGINE = Path(__file__).resolve().parent
_REPO = _ENGINE.parents[2]

_PLAYS = {
    "run":       "%(py)s %(loop)s -C %(card)s run %(tag)s",
    "run_std":   "%(py)s %(loop)s -C %(card)s run %(tag)s --bench-std %(bench)s --report %(report)s",
    "next":      "%(py)s %(loop)s -C %(card)s next",
    "claim":     "%(py)s %(loop)s -C %(card)s claim --tag %(tag)s",
    "explore":   "%(py)s %(explore)s --card %(card)s --apply",
    "judge":     "%(py)s %(judge)s generate --card %(card)s --out %(out)s",
    "iterate":   "%(py)s %(orch)s --real --workspace %(ws)s --card-rel %(card_rel)s --tag %(tag)s --demo %(rounds)s",
}


def render(name: str, **kw) -> str:
    """渲染一条展示命令。缺参数直接 KeyError（宁可报错，不给半条命令）。"""
    ctx = dict(py="python3 -I",
               loop=_ENGINE / "loop.py",
               orch=_ENGINE / "orchestrator.py",
               explore=_REPO / "scripts" / "explore.py",
               judge=_ENGINE / "judge.py",
               **kw)
    return _PLAYS[name] % ctx
```

**关键设计**：缺参数 → `KeyError`，**不渲染半条命令**（现在 `"..." % (a, b)` 少一个参数会直接崩，但 `+` 拼接不会）。

**验收**：

```bash
# 每条 play 都能渲染，且含绝对路径
python3 -c "
import sys; sys.path.insert(0,'Plugins/ops/engine')
from playbook import render, _PLAYS
for k in _PLAYS:
    s = render(k, card='X', tag='t', bench='b', report='r', out='o', ws='w', card_rel='c', rounds=3)
    assert s.startswith('python3 -I /'), (k, s)
    print('  ok', k, '->', s[:70])
"
# 全仓不再出现内联的 "python3 -I ... % " 拼命令（迁移完成后）
grep -rn '"python3 -I %s' --include='*.py' Plugins/ops/engine | wc -l    # 期望 0
```

## 四、质量分会提升多少（诚实估算）

我现在给代码质量打的分（自定口径，10 分制）：

| 维度 | 现在 | 做完文本模板化① | 再做完命令模板化② | 再做完 _loader③ |
|---|---|---|---|---|
| 结构（分层/职责） | 7.0 | 7.0 | **7.5** | 7.5 |
| 命名与自解释 | 7.0 | 7.0 | 7.0 | 7.0 |
| 重复度 | 6.0 | **6.5** | **7.5** | **8.0** |
| 文本/命令一致性 | 6.0 | **8.5** | **9.0** | 9.0 |
| 可测性 | 7.0 | 7.0 | **7.5** | 7.5 |
| 测试覆盖 | 5.0 | 5.0 | 5.0 | 5.0（不动） |
| **均分** | **6.3** | **6.8** | **7.3** | **7.5** |

**结论：两项做完，代码质量 6.3 → 7.3（+1.0）；再合并 `_loader` 到 7.5。**

## 五、但要分清它**不**提升什么

| 分数 | 现在 | 做完文本+命令模板化 |
|---|---|---|
| **代码质量分** | 6.3 / 10 | **7.3 / 10** |
| **自主迭代能力分** | 6.0 / 9 | **6.0 / 9（不动）** |

**自主迭代的分数由这四件决定**：sandbox 边界、跨代进化、M0 架构层、样本量（≥3 卡 × ≥8 轮）。
**模板化是"卫生"，不是"能力"** —— 它让代码更好维护、命令不再给错，但不会让 agent 多迭代一轮。

## 六、建议的合并顺序

```
① write_report 模板化（最该做的文本块，89→35 行）      ← 先
② playbook.py 命令模板（~15 条命令集中，改一处全对）    ← 紧接着
③ _loader.py 合并 10 处（顺带修缓存脏模块 bug）        ← 然后
④ load_candidates 缓存                                  ← 最后
```

**①② 建议一起做**：它们都是"对外契约集中化"，同一个 PR 里做完，验收方式也一样（golden test + 命令可渲染）。
