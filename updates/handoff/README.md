# 交接记录 · handoff/

> **2026-12-06 整理**：36 份原始交接已按主题合并为 **5 份主文档**，原文归档到
> [`../archive/handoff-2026-12-06/`](../archive/handoff-2026-12-06/)（不维护、只追溯）。
>
> 全仓文档地图见 [`../../docs/README.md`](../../docs/README.md)。

---

## 五份主文档

| 文档 | 内容 | 合并自 | 行数 |
|---|---|---|---|
| [**GATE-FIXES.md**](GATE-FIXES.md) | 门禁/引擎缺陷：症状 → 根因（文件:行）→ 修法 → 验证数字 | 8 份（FIX6–15）| 278 |
| [**ENGINE-TRACKS.md**](ENGINE-TRACKS.md) | 引擎层轨道：StopPolicy / Blackboard / 后门封堵 | 9 份（P1/P2/P4）| 214 |
| [**REFACTOR-P3.md**](REFACTOR-P3.md) | `loop.py`/`nextstep`/`persist`/`skills` 拆分与集成 | 8 份（P3 系列）| 246 |
| [**PIPELINE-COORDINATION.md**](PIPELINE-COORDINATION.md) | v2 流水线 + 跨会话协作 | 7 份（W1/W2/INT/VERIFY/协调）| 204 |
| [**ARM-DIAGNOSIS.md**](ARM-DIAGNOSIS.md) | 真臂行为复盘（attempt-64/66、实现状态、合规实测）| 4 份 | 191 |

**另有独立保留**：

| 文档 | 为什么独立 |
|---|---|
| [**OPBENCH-FLOW-DEFECTS-2026-12-06.md**](OPBENCH-FLOW-DEFECTS-2026-12-06.md) | 战略级流程缺陷清单（7 项 + 复现命令），不属于引擎内部记录 |

---

## 按「我要查什么」找

| 我要查… | 读这份 | 定位 |
|---|---|---|
| 某个门禁 bug 怎么修的 | GATE-FIXES.md | §1 FIX9 / §2 FIX7 / §3 FIX6 … |
| 引擎某个模块为什么这么设计 | ENGINE-TRACKS.md | §1 P1-A / §8 P4-B … |
| `loop.py` 是怎么从 7257 行拆到 555 行的 | REFACTOR-P3.md | §0 总览 + §4 P3.3 |
| v2 流水线的开关矩阵 | PIPELINE-COORDINATION.md | §1 W1 开关矩阵 |
| 真臂为什么 0 产出 | ARM-DIAGNOSIS.md | §2 ATTEMPT-66 |
| opbench 流程有哪些缺陷 | OPBENCH-FLOW-DEFECTS-2026-12-06.md | 全文 |
| 某次交接的原始上下文 | `../archive/handoff-2026-12-06/` | 36 份原文 |

---

## 归档

`../archive/handoff-2026-12-06/` 下是整理前的 **36 份原文**，包括：

```
FIX6/7/8/9/10/13、REPLAY-FIX14/15            8 份 → GATE-FIXES.md
P1-A/B/C/D、P2-A/B、P4-A/B/C                  9 份 → ENGINE-TRACKS.md
P3-A/B、P3.2/3/3b/4/5、P3-INTEGRATION         8 份 → REFACTOR-P3.md
W1/W2、INT-1、VERIFY-FIX                      4 份 → PIPELINE-COORDINATION.md
WorkBuddy×2、EVIDENCE-GATE                    3 份 → PIPELINE-COORDINATION.md
ATTEMPT-64/66、IMPL-STATUS、REAL-ARM-P-LEVEL  4 份 → ARM-DIAGNOSIS.md
```

**归档不删除** —— 原文在 git 历史里，也在 archive 目录下。

---

## 写法（新交接）

1. **属于已有主题 → 直接追加到对应主文档**，不新建单文件
2. **全新主题才建新文件**：`TOPIC-YYYY-MM-DD.md`（全大写 kebab，日期后缀）
3. **开头三行内说清**：给谁、什么事、结论是什么
4. **数字必须带口径**（`event_isolated` / `back_to_back`）和来源
5. **未验证的推测显式标注「未验证」**
6. **结论之后才写过程**
