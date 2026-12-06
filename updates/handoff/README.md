# 交接记录 · handoff/

> 一次交接一份快照。**顶层只留未消化的交接（当前 16 份 + 本 README）**，已完成的按月归档在 `archive/<YYYY-MM>/`（共 160 份，只追溯）。
> 全仓文档地图见 [`../../docs/INDEX.md`](../../docs/INDEX.md)；本区 HTML 索引见 [index.html](index.html)。

← [文档站首页](../../docs/README.md) · [updates 总览](../README.md) · [文档地图](../../docs/INDEX.md)

**目录**

- [顶层：在用交接](#顶层在用交接)
- [归档](#归档)
- [写法](#写法)

## 顶层：在用交接

> 保留规则：① 正在做的阶段（P3 集成收尾）；② 被 `Plugins/ops/engine/*.py`、`docs/design/*.md` 或验收报告**按路径引用**的交接说明（删了会造成死链）；③ 被现行文档当作证据引用的快照。

### P3 重构 / 集成（未收尾）

| 文件 | 一句话 |
|---|---|
| [`P3-A-NOTES.md`](P3-A-NOTES.md) | 特征测试网（char 25 条）+ `loop/nextstep/persist` 拆分计划 |
| [`P3-B-NOTES.md`](P3-B-NOTES.md) | skills 收敛方案（26 目录 → 3 知识域；卡数据全保留） |
| [`P3.2-WIP-NOTES.md`](P3.2-WIP-NOTES.md) | nextstep 拆 14 个 `plan_<task>()`（离线分支，待容器验证） |
| [`P3.3-WIP-NOTES.md`](P3.3-WIP-NOTES.md) | loop.py 剥无副作用层（离线分支） |
| [`P3.3b-WIP-NOTES.md`](P3.3b-WIP-NOTES.md) | `cmd_run` 拆 7 阶段（被 `engine/loop.py` 注释引用） |
| [`P3.4-WIP-NOTES.md`](P3.4-WIP-NOTES.md) | persist.py 按 12 个 write step 拆包 |
| [`P3.5-WIP-NOTES.md`](P3.5-WIP-NOTES.md) | skills 聚合域 Phase A/B（`hip-kernel` / `perf-roofline`） |
| [`P3-INTEGRATION-NOTES.md`](P3-INTEGRATION-NOTES.md) | 三分支集成与 char 对账记录 |

### P1 / P2 已完成轨（被代码/验收文档引用，保留）

| 文件 | 一句话 |
|---|---|
| [`P1-A-NOTES.md`](P1-A-NOTES.md) | StopPolicy 单源 + 影子对账（被 `pipeline/stop_policy.py` 引用） |
| [`P1-B-NOTES.md`](P1-B-NOTES.md) | Blackboard 只读影子渲染 + diff（被 `pipeline/shadow.py` 引用） |
| [`P1-C-NOTES.md`](P1-C-NOTES.md) | `bench_std` impl 路径 + accuracy 口径（被 `loop_run_final.py` 引用） |
| [`P1-D-NOTES.md`](P1-D-NOTES.md) | 常量单源 + 四消费方迁移（被 `engine/constants.py` 引用） |
| [`P2-A-NOTES.md`](P2-A-NOTES.md) | Blackboard 字段补全 + 枚举单源（被 `pipeline/shadow.py` 引用） |
| [`P2-B-NOTES.md`](P2-B-NOTES.md) | StageSpec 注册表 + scheduler 影子（P5 将移除 stage，见设计文档附录 B） |

### 真臂状态 / 证据快照（被现行文档当证据引用）

| 文件 | 一句话 |
|---|---|
| [`IMPL-STATUS-2026-12-04.md`](IMPL-STATUS-2026-12-04.md) | 实现状态快照（被 `docs/workflow/OPTIMIZATION-SOP.md` 引用） |
| [`REAL-ARM-P-LEVEL-2026-12-04.md`](REAL-ARM-P-LEVEL-2026-12-04.md) | 真 Claude 臂 P 层合规性实测（被 `docs/ladder/ESCALATION.md` 引用） |
| [`moe-layer-l1-opt-opt/REPORT.md`](moe-layer-l1-opt-opt/REPORT.md) | moe-layer-l1 opt 实测报告（被 `op-atlas` / `auto-iteration/references` 引用） |

## 归档

| 目录 | 份数 | 内容 |
|---|---|---|
| [`archive/2026-12/`](archive/2026-12/) | 94 | 2026-12 交接；其中 **2026-12-06 文档收敛归档 21 份**（12-04/12-05 快照、P1-E/P2-C/P2-D、REFACTOR-P0 交接，以及 `docs/judgment/` 两篇一次性报告） |
| [`archive/2026-11/`](archive/2026-11/) | 66 | 2026-11 交接；含根目录旧 `HANDOFF.md`（2026-10-30 评测线，2026-12-06 归位） |

**归档规则**：不删除，`git mv` 进 `archive/<YYYY-MM>/`；归档目录不维护、只追溯。完整清单见 [index.html](index.html)。

## 写法

1. 文件名 `TOPIC-YYYY-MM-DD.md`（全大写 kebab，日期后缀）。
2. 开头三行内说清：**给谁、什么事、结论是什么**。
3. 结论之后才写过程；未验证的推测要显式标注「未验证」。
4. 任务完成后把它 `git mv` 到 `archive/<YYYY-MM>/`，并在本页/`index.html` 留一行索引。
