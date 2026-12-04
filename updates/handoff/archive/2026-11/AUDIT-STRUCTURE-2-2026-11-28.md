# 结构化复检 · 2026-11-28 23:25 · 工作流 / 代码 / 命令

> 上一次审计（AUDIT-STRUCTURE-2026-11-28.md，22:58）给的是 **6.2/10**。
> 这两小时里 S1/S2/S4 + `_loader` 合并 + `write_report` 模板都做了 —— 本次复检。

---

## 一、总评：**6.2 → 8.0 / 10**

| 层 | 上次 | 现在 | 变化 |
|---|---|---|---|
| **数据文件** | 9.0 | **9.5** | `IterationRecord` 19 字段（新增 `candidate` / `agent_meta`） |
| **命令输出** | **2.0** | **7.0** | `claim --json`、`run --json`、`status/enumerate/resume/next --json` |
| **内部函数返回** | 8.0 | **8.5** | `_loader.load_module` 统一，返回模块对象而不是散落 import |
| **工作流各跳** | 7.0 | **8.5** | prompt 模板化 + 回写结构化记录 |
| **源码解析** | 4.0 | **8.0** | `VARIANTS` 改 AST 解析（不再正则） |
| **agent 输出** | 8.0 | 8.0 | 仍是自由文本，但**只留痕不解析**（设计正确） |
| **均分** | **6.2** | **8.0** | **+1.8** |

---

## 二、工作流逐跳检查（现在的真实数据流）

```
① 编排      orchestrator.iterate()                   → Python 控制流（结构化）
              ↓
② prompt    instrument.render("student", **ctx)      → 模板 + {{占位符}}
              ↓
③ agent     claude -p --output-format json           → stdout JSON
             backends 解析 .result（自由文本，只留痕）
              ↓
④ 提交      WorkspaceGit.commit()                     → git commit hash
              ↓
⑤ 测量      loop.py run --json                        → ✅ 结构化 record
              ↓
⑥ 审计      loop.py claim --json                      → ✅ {verdict, checks[], reasons[]}
              ↓
⑦ 判定      contract._verdict(correctness, delta, noise, claim, files)  → 纯函数
              ↓
⑧ 记账      IterationRecord(19 字段) → JSONL          → ✅ 结构化
              ↓
⑨ 下一轮    prompt 里塞上一轮 record 的 JSON          → ✅ 结构化
```

**九跳里八跳是结构化的。唯一自由文本是③ agent 的自然语言 —— 而它被刻意设计成不参与判定。**

**关键验证（我实测的 claim --json 输出）**：

```json
{"tag": "fused-mr8", "found": false, "verdict": "NO_RECORD",
 "exit_code": 1, "checks": [], "reasons": ["no_record"]}
```

**引擎里已经不再解析中文了**：

```
grep '结论：**PASS**|没有 tag=|startswith("✗")' → 只剩 2 处，**都是 print（生产者），不是解析**
```

---

## 三、模块分层：**import graph 干净，无环**

```
contract        （叶子：数据结构 + 纯函数）
   ↑
backends → contract
   ↑
orchestrator → backends, contract, prompt
   ↑
driver → orchestrator            （兼容 shim）

prompt   → contract, instrument
judge    → instrument
propose  → instrument
ablate   → instrument
nextstep → instrument, _loader
signals  → _loader
```

**没有循环依赖，没有"下层 import 上层"。`contract.py` 是干净的叶子。**

`engine/` 现在 19 个模块：

```
ablate backends card cli contract driver floor guard __init__ iterate
judge ledger _loader loop nextstep orchestrator prompt propose signals
+ instrument/{__init__, prompts/*.md}
```

---

## 四、命令层现状：15 个子命令，6 个有 `--json`

| 有 `--json` ✅ | 没有 ❌ |
|---|---|
| `claim`（S1，新增） | `report` |
| `run`（S2，新增） | `record` |
| `status` | `impl-broken` |
| `enumerate` | `direction-refuted` |
| `resume` | `stalled` |
| `next` | `refute` / `verify` / `adopt` |
| | `queue` |

**建议补三个就够**：`status`（driver 判断 quota）、`report`（三臂报告取数）、`queue`（出题侧）。
其余是**人用命令**，不需要 JSON。

---

## 五、⚠️ 这次复检发现的新问题：测试 13 → 20 failed

```
FAILED  13 条（基线，一直在）
ERROR   10 条  test_variant_forge.py  ← 新增
```

**ERROR 的原因不是 import，是测试与实现漂移**：

```
_variant_forge.ForgeError: 模板 reduce-lastdim 没有可 forge 的锚点
（kernel 签名 / launch 关键字里没有登记的参数）
```

**10 条全挂在同一个根因上**，说明 `scripts/variant_forge.py` 改过锚点规则，
但 `tests/test_variant_forge.py` 的夹具没跟着改。

**这不是"新的功能 bug"，是"改完没跑全量测试"。**
按计划铁律第 5 条（不许让测试变红），需要在下次提交前修掉或 `xfail` 掉并注明原因。

**另注**：我 23:04 那次跑出 `40 failed / 5 errors` 是**假的** —— 当时他正在改文件，
pytest 撞上了半写入的状态。**教训：巡检跑测试前要先确认工作区没有并发编辑。**

---

## 六、还剩的结构化缺口（按价值）

| # | 缺口 | 影响 | 工作量 |
|---|---|---|---|
| **1** | `record` 无 `--json` | agent 自测记录只能人读 | ~10 行 |
| **2** | `verify`/`adopt` 无结构化返回 | 外部完成后判定只能看文案 | ~15 行 |
| **3** | `agent` 输出无结构（自由文本） | 只影响可读性，不影响判定 | 低优先 |
| **4** | `variant_forge` 测试漂移 | 质量门红（见上） | ~30 行 |

---

## 七、一句话

> **工作流的结构化已经做完了最关键的一块**：`claim --json` 让"改一句文案就改判定"的风险消失了，
> 数据流九跳里八跳是结构化的，模块分层无环。
>
> **结构化分数 6.2 → 8.0。** 剩下的缺口都是次要命令，不是主链路。
> **现在质量门的问题不是"结构"，是"改完没跑全量测试"（10 条 variant_forge ERROR）。**
