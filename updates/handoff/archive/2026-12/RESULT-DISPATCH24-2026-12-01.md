# RESULT · DISPATCH24 · 代码已落地，但**验收未复核**

> 状态：**PARTIAL**（2026-12-01 20:05）
> 原文：`DISPATCH24-2026-12-01.md`（冠军晋升：让基线自己往上走）
> 代码提交：`d620fb0 feat(promote): 基线晋升闭环`

## 已确认落地

| 项 | 证据 |
|---|---|
| `promote_base()` | `loop.py:716` |
| `can_promote()` | `loop.py:2459` |
| `check_baseline_integrity()` | `loop.py:2410`，调用点 `:2633` |
| `baseline_history.yaml` | 已创建（gemm-fp8） |
| 基线已向上换 | `op-gemm-fp8/candidates.yaml` `defaults.base: deepgemm` |

## 未完成（这就是为什么标 PARTIAL）

DISPATCH24 §5 要求的三项**变异验证**，从未独立复核过：

- **V1**：更快的候选 → 应自动晋升为新基线
- **V2**：更慢的候选 → 必须**拒绝**晋升
- **V3**：篡改 `baseline_history.yaml` → 必须被 `check_baseline_integrity` 抓到

没有这三条，「基线只能向上不能向下」这句话就只是**代码里看起来有**，
和三臂表当年「grep 到函数存在就算过」是同一个毛病。

## 归到哪个 Phase

并入 `ROADMAP-CLOSE-THE-LOOP` **Phase 2**：冠军晋升需要一次真实的多轮迭代才能被真正跑出来。
先有 Phase 2 的 ≥6 轮，再补 V1/V2/V3 的变异验证，顺序不能反。

> 在那之前：**不要在任何汇报里说「基线晋升已闭环」。**
