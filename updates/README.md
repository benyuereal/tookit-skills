# 历史留档 · updates/

> **这里放的是审计轨迹，不是指导性文档。** 读它们是为了知道「当时为什么这么定」；当前该怎么做，看 [文档站正文](../docs/README.md)。

← [文档站首页](../docs/README.md) · 浏览器版：[INDEX.html](INDEX.html)

**目录**

- [三个目录](#三个目录)
- [约定（和 `docs/` 相反的那几条）](#约定和-docs-相反的那几条)
- [目录结构](#目录结构)

## 三个目录

| 目录 | 是什么 | 入口 | 量 |
|---|---|---|---|
| [`handoff/`](handoff/README.md) | 交接记录：一次交接一份快照（做成了什么、踩了哪些坑、下一步） | [index.html](handoff/index.html) | 顶层 17 + 归档 160 |
| [`engineering-iteration/`](engineering-iteration/README.md) | 工程迭代复盘：一个 sprint 一篇；`roadmap-history/` 存路线图演进 | [index.html](engineering-iteration/index.html) | 3 + 11 |
| [`archive/`](archive/README.md) | 2026-12-02 的整体归档（旧 docs / 旧 handoff） | — | 23 |

## 约定（和 `docs/` 相反的那几条）

1. **handoff 是快照**：一次交接写一份新的，旧的**不删除**（`git mv` 进 `handoff/archive/<YYYY-MM>/`）。
2. **iteration 是按时间段的复盘**：一个 sprint 一篇，讲「当时以为的问题 vs 实际的问题」。
3. **不重复正文**：架构边界去 `docs/architecture/ENGINE.md`，技术债去 `docs/judgment/DEBT.md`。
4. **数字必须带口径**（`event_isolated` / `back_to_back`）和来源（`results/*.json`）。
5. **一次性报告只进这里**，不进 `docs/`。

## 目录结构

```
updates/
  README.md                 ← 本文件
  INDEX.html                ← 本区的 HTML 索引
  handoff/                  ← 交接记录：顶层放未消化/被引用的（当前 17 份）
    README.md / index.html
    archive/2026-11/        ← 按月归档（不维护、只追溯）
    archive/2026-12/
  engineering-iteration/    ← 工程迭代记录
    README.md / index.html
    roadmap-history/        ← 路线图版本留存（v5.1 → v8）
  archive/                  ← 更早的整体归档
```

**规则**：新的交接文档写进 `handoff/` 顶层；任务完成后把不再需要的 `git mv` 到 `handoff/archive/<YYYY-MM>/`。

> 2026-12-06 文档收敛：18 份旧交接 + `docs/judgment/` 2 篇一次性报告 + 根 `HANDOFF.md` 已归位到 `handoff/archive/`（映射见 [docs/design/CLEANUP-DOCS.md](../docs/design/CLEANUP-DOCS.md)）。
