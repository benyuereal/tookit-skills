# skills `runs/` 历史残留归档（2026-12-06，COMP-SKILLS-RUNS）

本目录收的是从 `Plugins/ops/skills/*/runs/` 里**移出仓内 skills 树**的历史实验产物。
归档 = `git mv`，**保留原目录结构**（`<卡>/runs/...`），内容除 1 处脱敏外不变；
**不是删除** —— `git log --follow <新路径>` 可追溯到原位置。

## 为什么归档

这些是 2026-11-29 / 12-03 的历史跑批残余（`sediment/` 是"sediment step 0 抢救"的沙箱副本，
`a3-backup-*` 是 moe 卡旧实现备份），不是卡本体：

- 不被 runtime / engine / hooks / scripts / harness 引用（`git grep` 0 命中，见下）；
- 卡自己的 `_common.py` / `bench/ab.py` 只认 `runs/forged/`、`runs/loop/`，不扫 `runs/` 全树；
- 但 `.py` 计入「skills 代码行数」口径 → 6,595 行虚高（skills 14,560 → 7,965 行）。

## 归档清单（137 文件 / 10,221 行；其中 `.py` 65 文件 / 6,595 行）

| 原位置 | 文件 | 行数 | `.py` 文件 | `.py` 行数 |
|---|---:|---:|---:|---:|
| `op-moe-layer-l1/runs/a3-backup-20261203T202944/` | 6 | 955 | 2 | 873 |
| `op-flash-mla/runs/sediment/opbench-1129-mla-sparse-l1/` | 40 | 1,787 | 20 | 1,167 |
| `op-fused-add-rmsnorm/runs/sediment/opbench-1129-norm-fused-add-rmsnorm-l1/` | 22 | 1,586 | 11 | 1,160 |
| `op-moe-topk-gating/runs/sediment/opbench-1129-moe-gating-l1/` | 63 | 5,619 | 31 | 3,224 |
| `op-silu-mul/runs/sediment/opbench-iter-1129-silu/` | 6 | 274 | 1 | 171 |
| **合计** | **137** | **10,221** | **65** | **6,595** |

> `a3-backup-*` 目录内是**扁平备份**（`baselines__impl-d.py`、`_common.py`、
> `baselines__base.json` 等），保持原样，不重排成卡的正式结构。

## 引用核查（归档前，全仓 `git grep`）

| 查什么 | 结果 |
|---|---|
| `runs/sediment` / `a3-backup` 出现在 `Plugins/ops/skills/**` | **0 命中** |
| 同上出现在 `engine/` `hooks/` `pipeline/` `scripts/` `tests/` | **0 命中** |
| 出现在 `toolkit-opbench/harness/**` | **0 命中**（harness 是 `runs/` 的另一套命名空间：`toolkit-opbench/runs/<arm>/...`） |
| 出现在 `.md`（含 `updates/`） | 仅 `updates/handoff/archive/2026-11/PLAN-SEDIMENT-2026-11-29.md` 的**历史计划原文**（描述当时的抢救动作，不是可执行引用；历史文档按快照冻结，不改写） |
| `runs/forged`（真正被 `_common.FORGED_DIR` / `_shared/cardkit.py` 读的目录） | 不在本次归档范围，未动 |

## 目录约定（为什么归档区还能叫 `runs/`）

`.gitignore` 有 `**/runs/`（卡内账本是证据，不入库）。归档区按原结构保留了 `runs/`，
所以补两条**只作用于归档区**的否定规则：

```gitignore
!updates/archive/**/runs/
!updates/archive/**/runs/**
```

已实测：`Plugins/ops/skills/*/runs/*` 仍命中忽略（证据不入库约定不变），
归档区不再命中（`git ls-files -ci` 不报警）。

## 脱敏

归档前把 `op-flash-mla/.../results/_correct.json` 里 1 处
`/builds/<internal-group>/flashmla/...` 换成占位符 —— 这是 `sanitize.py` 的
「内部git路径」规则唯一命中项，改后 `sanitize.py .` 命中数与 main 完全一致（72 行）。

## 冻结约定

本目录按 2026-12-06 快照冻结，**不再随仓内路径调整**。
`doc_cmd_check.py` 的 `SKIP_DIRS` 已包含 `archive`，这里的命令字面量不参与死链门禁。
归档报告：`docs/design/COMP-SKILLS-RUNS.md`。
