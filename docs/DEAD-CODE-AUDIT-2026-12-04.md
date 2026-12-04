# 死代码 / 旧代码 / 文档 盘点（2026-12-04）

> 方法：AST 抽取全仓函数定义 + 全仓引用计数。**排除 `gen_code_map.py` 注册表本身**
> —— 否则「被登记」会被误算成「被调用」（第一次跑就踩了这个坑：所有脚本都显示引用 1）。
> 对每个候选做「本模块内部调用 + 外部文件引用」双重确认。

---

## 一、已清理（本次提交 f66dc9e）

| 项 | 规模 | 零引用证据 |
|---|---|---|
| `engine/_ns_p0b.py` | **2103 行** | 静态 import 0 / 动态加载 0 / 测试 0 |
| `engine/_nextstep_p0b.py` | **2053 行** | 同上 |
| `docs/STATE-MACHINE-DESIGN.md` | **469 行** | `state_machine.py` 已删，文档成孤儿 |
| `decisions.py::is_e2e_verified` | 5 行 | 内部 0 / 外部 0（我 A1 时加的，自己删） |
| `ctx.py::_newest_mtime` | 12 行 | 内部 0 / 外部 0 |
| `tool_evidence.py::has_evidence` | 2 行 | 内部 0 / 外部 0 |
| **合计** | **约 4644 行** | |

`_p0b` 两份的 docstring 与 `nextstep.py` 逐字相同，是遗留快照。审计发现 #2 已指出
它们是「任何全仓 grep / AST 检查」的永久噪声源。历史可从 `dfd69c9` 恢复。

---

## 二、待业主决策（未删）

### 2.1 零调用脚本（可能是人工 CLI，删前要确认）

| 脚本 | 行数 | 判断依据 |
|---|---|---|
| `scripts/par_check.py` | 290 | 零引用；名字像并行检查 |
| `scripts/check_s_direction.py` | 116 | 零引用 |
| `scripts/send_report.py` | 110 | 零引用；可能是外部回调入口 |
| `scripts/ctx_status.py` | 63 | 零引用；是 `engine/ctx.py` 的 CLI（引擎层不许有 CLI，故搬到这） |
| `scripts/surface_levels.py` | 38 | 零引用；surfaces level 统计（B3 判据脚本） |

> 建议：`ctx_status.py` / `surface_levels.py` 保留（是判据/运维工具）；
> 其余三个若确认无人手工调用可删。

### 2.2 零引用文档

| 文档 | 行数 | 说明 |
|---|---|---|
| `docs/PERF-TOOLS-PMC-XCOMPUTE-2026-12-02.md` | 432 | 一次性调研报告，日期已过 |
| `docs/RECALL-MEMORIES-DESIGN.md` | 239 | 设计文档，对应功能未见实现 |
| `docs/README.md` | 106 | 目录索引，但无人引用（人读的不是机器读的） |

> 建议：前两份移到 `archive/` 或删；`docs/README.md` 保留（是给人看的入口）。

### 2.3 `updates/handoff/` 堆积

```
144 个文件 / 1.4 MB
最近的：JUDGMENT-TABLE-STATUS / STAGED-ATTEMPT-FEASIBILITY / AUDIT-FINDINGS /
        CLAUDE-LIVE-STATUS / HANDOFF-CLAUDE （2026-12-04）
```
> 建议：按月归档到 `updates/handoff/archive/2026-11/`、`/2026-12/`，
> 保留最近 10 个在顶层。**不要删**——这些是审计轨迹。

---

## 三、遗留兼容层（不建议删，但要知道）

| 项 | 位置 | 为什么不删 |
|---|---|---|
| `cmd_adopt`（旧名 = verify） | `loop.py:6761` + argparse | 老脚本在用 |
| `OPS_ARTIFACTS_LEGACY=1` | `loop.py:670` | 账本双根迁移期兜底 |
| `detail.caliber` deprecated 标记 | `loop.py:3998` | 旧账本兼容 |
| `nextstep.action`（task_type 的别名） | `nextstep.py:535` | 退出码/报告模板按老名字写死 |
| `_CALIBER_ALIASES` | `loop.py:1172` | 口径字段旧名映射 |

---

## 四、盘点中发现的**活跃问题**（不是死代码，但要修）

### 4.1 全仓 `why` → `reason` 重命名正在进行（未提交）

20+ 个文件在改：`ablate / cli / ctx / iterate / ledger / loop / nextstep /
paired / persist / receipts / selfdev / stage_prompt / toolbox` + 2 个模板 + 多个测试。

**当前状态**：测试红。`test_nextstep_12.py::test_each_task_type[analyze]` 失败，
因为 `blocked_by` 多了一项（`roofline.json 的 layer 不可用…`），且测试断言用的是
`plan["reason"]` 而部分代码仍返回 `why`。

> 风险：这是一次**跨 20 个文件的重命名**，半成品状态下任何人跑测试都会红。
> 建议：要么尽快收口并单独 commit，要么回退后再择机做。

### 4.2 `check_baseline_integrity` 是死门（审计发现 #1）

`<卡>/baseline_history.yaml` 有 0 条记录（只有模板注释），而
`<卡>/baselines/baseline_history.jsonl` 有 4 条。两者格式不同，前者恒空
→ `check_baseline_integrity` **恒返回 (True, '')** = 「防偷换」门是死代码。
（A3 改 `base.json` 时会直接相撞）

### 4.3 `ctx._best_ms` 与 `loop` status 算出不同的「最强」

`ctx._best_ms` 把 `ACCEPTED_VS_TASK_BASELINE` 算进 best；`loop` 的 status 明确排除。
→ 同一概念两处定义（审计「打架」类第 3 条）。

---

## 五、本次盘点的方法学（供复用）

```bash
# 1. 函数级死代码
python3 - <<'PY'
import ast, re
from pathlib import Path
REPO = Path(".")
corpus = [(p, p.read_text(encoding="utf-8", errors="replace"))
          for p in REPO.rglob("*.py")
          if not any(x in str(p) for x in (".git","__pycache__",".artifacts","/runs/"))]
for p in (REPO/"Plugins/ops/engine").glob("*.py"):
    tree = ast.parse(p.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef): continue
        pat = re.compile(r"\b%s\s*\(" % re.escape(node.name))
        ext = sum(1 for q,t in corpus if q != p and pat.search(t))
        inner = len(pat.findall(p.read_text(encoding="utf-8"))) - 1
        if ext == 0 and inner == 0:
            print(p.name, node.name, node.lineno)
PY

# 2. **必须排除注册表**
#    gen_code_map.py / CODE_MAP.md 会把每个文件都「提到」一次，
#    不排除的话所有脚本都显示「引用 1」= 假活。

# 3. **必须查动态加载**
#    grep 字符串形式的模块名 + spec_from_file_location，不能只查 import 语句。
```
