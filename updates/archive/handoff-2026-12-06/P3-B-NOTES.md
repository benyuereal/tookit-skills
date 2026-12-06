# P3-B 交接笔记 · skills 目录收敛方案（文档层完成，容器验证待恢复）

> 任务：task-48（P3-B：skills 收敛方案 + 安全去重）
> 基线：`227e397`（2026-12-06 04:17）；交付物：`docs/design/P3-SKILLS-CONSOLIDATION.md` + 本文件
> 状态：**文档层完成；安全去重经扫描后判定 0 删除；容器内验证项待 node3 恢复**

---

## 1. 本轮交付

| 文件 | 内容 |
|---|---|
| `docs/design/P3-SKILLS-CONSOLIDATION.md` | 26 目录盘点（文件/大小/md/行数/引用方）、映射表（9 支撑 → 3 知识域 + 17 卡数据化）、17 卡 SKILL.md 删除/数据保留清单、风险 10 条、P3.1→P3.3 迁移顺序、体积目标与 measurable 验收、安全去重扫描结论 |
| `updates/handoff/P3-B-NOTES.md` | 本文件（交接 + 环境限制 + 待恢复项 + 复核命令） |

**没有修改任何 skill / 卡 / engine / harness 文件；没有删除任何文件。**

---

## 2. 关键结论（供 lead 直接引用）

1. **盘点**（`227e397` 实测）：`skills/` 共 **26 目录 = 17 卡 + 9 支撑**；**425 tracked 文件 / 2,435.6 KB / 120 md / 10,500 行**。任务书的「125 md」与设计文档的「126」是旧快照：同批 commit 内 `skills/` 只删过 1 个 md（hbird-gemm NOTICE，P0-C 搬出）、新增 0 个；`227e397` 实测 120。卡内 `runs/` 约 24 MB 未跟踪、不计入。
2. **映射**：收敛到 **3 个知识域**（比任务上限 ≤10 更严）——
   - `auto-iteration`（保留，吸收 `op-contract` + `op-bench` + `op-gate` + `op-stack-design` + `op-source-patch` 的知识到 references）；
   - `hip-kernel`（新建，吸收 `op-hip-compile` + 外部 `dcu-cuda-to-hip-port`（工程级）/ `dcu-cuda-hip-port`（语法级））；
   - `perf-roofline`（新建知识域，吸收 `op-roofline` + `op-profiling`）。
   - 17 张卡：**删除 SKILL.md（17 个 / 1,126 行）+ INDEX.md（17 个 / 238 行）**，只留题面数据（contract/shapes/candidates/_common/bench/baselines/kernels/knowledge/results/roofline/ledger… 221 个数据文件全保留）。
3. **关键约束（本方案最重要的技术判断）**：
   - `op-roofline` **目录名与代码路径 P3.2 不能改**：仓外 harness `bench/hw/constants.py:36` 硬编码 `/workspace/toolkit_skills/Plugins/ops/skills/op-roofline/constants.yaml`；engine 8 处、tests 13 处按路径读。`perf-roofline` 先作为知识域并存。
   - 卡 **不能搬出 `skills/`**（P3.2/P3.3）：harness `verify.py:137` 用 `**/skills/*/_common.py` 定位实现；`engine/paths.py`/`ledger.py` 按 `<repo>/Plugins/ops/skills/<卡>` 解析。搬卡需 harness 同批改造 + 真臂验证。
   - `auto-iteration/loop.py` 是 30 行 shim（被 hooks/tests/插件布局依赖），**保留**。
4. **体积目标**：md **120 → ≤40**（知识 md **77 → ≤25**）；md 行数 **10,500 → P3.2 ≤4,700 / P3.3 ≤4,000**；计入 skills 目录 **26 → 3**（卡数据目录不计）；文件数 425 → ≤360。验收命令见设计文档 §8.1。
5. **安全去重：0 删除、0 commit（配额未用完是有意的）**。扫描证据：
   - `skills/` 内 sha256 精确重复 5 组，全部是运行时/证据/契约必需副本（`bench/ab.py` 被引擎 fail-closed 要求每卡一份；`shapes.yaml`/`baseline_history.yaml` 是卡数据/模板；`fa-rms-reg.hip` sealed 副本被 `gen2/target.json` 引用）；CLEANUP-INVENTORY 已裁决同类（`updates/handoff/moe-layer-l1-opt-opt/kernels.py`）保留。
   - 「零引用」文件 9 个，全部是证据/模板/被约定加载的数据（`results/*.json`、`variants/impl-f.json`、`templates/*`、`structural-rewrite.md` 等），**不是重复文档**；结论是「补链接/保留」，不是删。
   - tracked 空目录 0 个；仓库根 2 个 0 字节运行时 marker（`.evidence_gate_once`/`.tool_gate_once`）建议 P3.3 卫生批处理（`git rm --cached` + `.gitignore`），**不属于「重复文档/空目录」，本轮不做**。
   - 复现：设计文档附录 A.5；判定明细 §10。

---

## 3. 环境限制（重要，影响验收口径）

- 本轮**全程离线**：`ssh root@10.20.100.15` TCP 超时（node3/VPN 不可达），lead 已在任务中确认「主要文档盘点可离线做」。
- 代码基线用本机镜像 `~/Documents/hygon/tookit-skills`（`git clone` 自 GitHub，`fetch` 后 HEAD=`227e397`，与任务书给远程容器 HEAD 一致；工作树干净）。本轨产出从**独立 clone**（`p3b-work/tookit-skills`）提交，未污染共享镜像。
- **harness 引用**：`ssh`/容器不可达，用本机镜像 `~/Documents/hygon/toolkit-opbench`（HEAD `315b1b0`，2026-12-01）做 grep。该镜像**早于远程当前 harness**，设计文档 §4.3 已标「待远程复核」；4 个关键路径（`bench/hw/constants.py` 的 constants 路径、`arms/c.py` SKILL_ROOT+copytree、`verify.py` 的 `_common.py` glob、`launch.py` 的 `<卡>/runs/loop` 证据）按 P1/P2 交接判断是稳定契约，但**必须在恢复后复跑一次 grep**。
- 提交：显式路径 `git commit -- <路径>`，推 origin/main（GitHub 可达）；远程容器 `/workspace/tookit-skills` 未同步（待 node3 恢复后由 lead 侧 `git pull`）。

### 待恢复（node3 可达后必须执行）

| # | 项 | 命令 / 说明 |
|---|---|---|
| W1 | harness grep 复核 | `cd /workspace/toolkit-opbench && grep -rn "op-roofline/constants.yaml" bench/ harness/ && grep -n "copytree\|SKILL_ROOT" harness/arms/c.py && grep -rn "skills/\*/\|_common.py" harness/verify.py`，与设计文档 §4.3 对账 |
| W2 | 静态/单测基线 | `python3 -I scripts/run_evals.py`、`python3 -I Plugins/ops/op-atlas/validate.py --atlas Plugins/ops/op-atlas`、`python3 -I scripts/card_sync.py --check`、`python3 -m pytest Plugins/ops -q`（P3.2 施工前后各跑一次） |
| W3 | 真臂 A/B | P3.2 合并落地后，同题同卡 R1 轮验证 C 臂可发现性/交付不降（设计文档 §8.3 第 7 条、§7 R6） |
| W4 | 远程仓库同步 | 远程容器 `git pull` 到本轮 commit（或由 lead 决定 rebase 顺序，注意其他轨 WIP） |

---

## 4. 自证（提交前工作树状态）

```
$ git status --porcelain
?? docs/design/P3-SKILLS-CONSOLIDATION.md
?? updates/handoff/P3-B-NOTES.md
```

（提交后补：commit hash 见 §5；本轮无任何 modified/deleted 文件。）

---

## 5. 提交

- commit：`docs(design): P3-B skills 收敛方案（26→3 知识域+卡数据化，安全去重 0 删除）`（hash 见 git log；push origin/main）
- 显式路径：`docs/design/P3-SKILLS-CONSOLIDATION.md updates/handoff/P3-B-NOTES.md`

---

## 6. 给 P3-A / P3-C 与 lead 的接口

- **P3-A（拆 loop/nextstep/persist）**：本轨不动 engine；P3.3 的 `ledger.md`/`runs/` 迁 `state/` 依赖 `engine/paths.py` 的双读兼容（设计文档 §9 Q4）。`auto-iteration/loop.py` shim 在 P3.2 保留，删 shim 需与 P3-A 的 CLI 兼容层同批。
- **P3-C（StageSpec/scheduler）**：`hip-kernel`/`perf-roofline` 是知识域，不是 stage；`pipeline/knowledge/stages/<stage>.md ≤40 行` 的 stage 小知识不要塞进这 3 个域（设计文档 §10 约束）。
- **lead 需决策的 5 个问题**：见设计文档 §11（Q1 op-roofline 是否改名、Q2 两代 moe 卡是否合并、Q3 卡是否迁 `cards/`、Q4 ledger/runs 迁 state 的归属、Q5 3 域是否保留 evals）。
