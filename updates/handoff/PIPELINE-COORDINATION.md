# 流水线与协作记录

> **合并自 7 份原始交接**：W1 / W2 / INT-1 / VERIFY-FIX / WorkBuddy 协调 ×2 / EVIDENCE-GATE
> **性质**：v2 块、分支合成、测试修复、跨会话协作
> **最后更新**：2026-12-06

---

## 0. 总览

| 文档 | 内容 | 状态 |
|---|---|---|
| W1 | `next --json` 增加 v2 shadow 块 | ✅ |
| W2 | `stage_prompt` 接入 v2 render_prompt | ✅ |
| INT-1 | 6 分支合成（0 冲突）| ✅ |
| VERIFY-FIX | 3 个 NEW 红修复 | ✅ |
| WorkBuddy ×2 | 跨会话协调（attempt-46/47）| 📌 历史 |
| EVIDENCE-GATE | 性能证据门 + 工具统一 + MCP 全真执行 | ✅ |

---

## 1. W1 · `next --json` v2 shadow 块

### 做了什么

`loop.py next --json` 新增 `"v2": {...}` **只读影子块**：

- **旧字段一字不改、只追加在末尾**
- 纯只读（卡面产物 sha256 前后不变）、不 print、不跑 GPU
- 任何异常降级 `{"ok": false, "error": ...}`，**不改 rc**

### 开关矩阵（`OPS_V2`）

| 值 | 行为 |
|---|---|
| 未设 / `shadow`（默认）| 输出 v2 块 |
| `next` | 输出 v2 块 |
| `off` | 不输出 |
| `prompt` | 属 W2，W1 不输出（stderr 告警）|
| 非法值 | 回退 shadow + 告警 |

### 改动范围

本分支改 4 个文件（2 新增 + 1 改 + 本文件）。

### 待办

4 条 `next_json` char 快照**待安静窗口 regen**（本轮故意未做，attempt-66 占用 GPU）。

---

## 2. W2 · `stage_prompt` 接入 v2 render_prompt

### 做了什么

1. `render_stage_block()` 的 v1 渲染逻辑**逐字节保留**：先算出旧的 `block`，随后再考虑 v2
2. 仅当 `OPS_V2` 去空白/小写后**恰好等于** `prompt` 时，在旧模板之后追加 v2 段
3. **降级链**：缺 `pipeline/` 包 / 缺 prompt 模板 / Blackboard 非法 / 渲染异常 → 降级到 v1
4. 行数上限双保险：取 `compose.MAX_PROMPT_LINES`（=render 的 100）与另一上限的较小值

### 核心验收：默认不变

| 验证项 | 结果 |
|---|---|
| 真实卡 `loop.py status` 逐字节比对（op-moe-layer-l1）| 完全一致 |
| char 快照（默认 shadow ⇒ 0 diff）| 0 diff |

### 显式开启验证

真实卡 `status`，`OPS_V2=prompt` 下 v2 段正确追加。

---

## 3. INT-1 · 分支合成

### 结果

```
合并 6/6 分支（全部 git merge --no-ff origin/<branch>）
冲突 0 个文件
6 个分支 tip 均校验为 HEAD 祖先
```

### 全量 pytest 数字（容器内）

| 阶段 | 数字 |
|---|---|
| clean-main 基线 | **8 failed / 1687 passed / 9 skipped / 759.29s**（收集 1704）|
| 合并后首跑 | **16 failed / 1977 passed / 9 skipped / 820.67s** |
| 处理后 | **新增红 0** |

新增 8 红全部可归因：

- **7 条 char 快照** = P4-B 有意变更 → 已重生成
- **1 条 hook 装配** = 环境耦合

### 专项测试

```
test_characterization.py：29/29 passed（25 快照 + 4 结构，140.21s）
P5 相关 6 文件：3 failed / 299 passed / 57.75s
  3 红为 P4-B × P5-B 的顺序依赖交互（全量跑不触发），需后续修
```

### 唯一被 git 自动合并的共享文件

`docs/design/GATES-LAYERING.md`（P4-B 改 2 行门表 + C3 改关联链接，两处均保留，语义未丢）。

### 集成期间新增 2 个 commit

见原文档 §6。

---

## 4. VERIFY-FIX · 3 个 NEW 红修复

三个「verifymain 报告 §3.2」的 NEW 红全部修复，**均属测试隔离/生成物/文案，无产品回归**。

| # | NEW 红 | 修法 | 验证 |
|---|---|---|---|
| 1 | 2 个 collection error（`test_design_consistency` / `test_evidence_producers`）| 同名 `tools` 包冲突 → 改按路径 importlib 加载 + `_fix4_helpers` 无条件抢 `Plugins/ops` 到 `sys.path` 最前 + 新增回归守卫 | 单独/全量/污染顺序/反序 collect 全 0 error；变异验证守卫会红 |
| 2 | `test_code_map::test_module_cases` | `scripts/gen_code_map.py` GROUPS 补 11 个新模块（purpose_policy / v2_shadow / design_metrics + 8 个 pipeline P5/FIX4 模块）后重生成 | 生成器 rc=0（180 文件 / 292 行，幂等）；`test_code_map` 绿 |
| 3 | `test_purpose_exemption::test_off_hint_removed_from_prompts_and_errors` | 改**文案**：`CLAUDE-HARD-RULES.md:23` 删掉后门字面量 `OPS_GATE_PERF_EVIDENCE=off`，保留「反门禁考古」语义 | 全树零命中 |

---

## 5. WorkBuddy 协调（2026-12-05，历史记录）

### 5.1 协调通知

**WorkBuddy 接管两处门禁改动 + 起 attempt-47**（2026-12-05 16:30）

### 5.2 attempt-46 实测补充

**来自 WorkBuddy：attempt-46 实测补充 +「性能不下降」底线**

> 通道说明：DSH 桌面端输入框在任务运行中不接受程序化粘贴，故走 handoff 文件。

#### attempt-46 的第二版仍不达标

| 项 | 数据 |
|---|---|
| 结果 | 不达标 |
| 原因判断 | **路线错，不是 kernel 写错** |

#### 用户底线：性能不许下降（请落成门禁，别靠自觉）

**这条是后来 P4-A/B 的起点。**

#### attempt-46 上实测到的两个环境缺陷

见原文档 §4。

---

## 6. EVIDENCE-GATE · 性能证据门 + 工具统一

### 做了什么

| 项 | 内容 |
|---|---|
| 性能证据门 | `gate.perf_evidence.pmc` / `.isa` 结构化 |
| 工具统一 | 20 个 toolbox 工具统一入口 |
| MCP 全真执行 | 从 stub 改为真执行 |

### 验证结果

见原文档 §3。

### attempt-59 为什么更差（它自己的归因）

见原文档 §4。

### 环境与常用命令

见原文档 §5。

### 待办（按优先级）

见原文档 §6。

> ⚠️ **已知问题（本文档 §6 与 attempt-69 报告共同证实）**：
> `gate.perf_evidence.pmc` 的 `how_to_satisfy` 说「调用 MCP `pmc_counters` 会落盘
> `runs/pmc/<ts>.json`，含 geometry / metrics / profiled_source_sha256」，
> 但**该 MCP 工具实测只返回 61 条计数器清单，不写任何文件**。
> → 要么修工具真落盘，要么改文案指向 `scripts/pmc_tools.py`。

---

## 7. v2 流水线整体状态

| 项 | 状态 |
|---|---|
| W1（`next --json` v2 块）| ✅ 默认 shadow，旧字段不变 |
| W2（`stage_prompt` v2 段）| ✅ 默认 v1，`OPS_V2=prompt` 才追加 |
| P2-B（StageSpec 7 个）| ✅ 影子输出，未接 loop |
| P3.3b（`cmd_run` 拆 7 阶段）| ✅ 已集成 |
| P5（移除 stage 层）| ⏳ 待做（3 红为 P4-B × P5-B 交互）|

### 设计原则

1. **默认不变**：所有 v2 功能默认关闭或 shadow，旧路径逐字节不变
2. **降级安全**：任何异常降级到 v1，不改 rc
3. **开关单一**：`OPS_V2` 一个环境变量控制，取值 `off` / `shadow` / `next` / `prompt`
