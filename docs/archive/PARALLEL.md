# 并行推进登记表

> 业主指令：多个 agent 并行推进，但**写范围必须切干净**，否则互相覆盖。
> 每次开工前在这里登记；完工后更新状态。**写范围重叠 = 立刻停止并报告。**

版本：2026-11-23 第 1 批

---

## 当前批次

| agent | 写范围 | 开始 | 状态 |
|---|---|---|---|
| **主线程** | `docs/` · `scripts/atlas_query.py` · `Plugins/ops/op-atlas/validate.py` · `docs/PARALLEL.md` | 15:45 | 进行中 |
| agent-1 GEMM 卡重写 | `Plugins/ops/op-atlas/cards/gemm-bf16.yaml` · `gemm-fp8.yaml` · `gemm-int8.yaml` · `perf/gemm-*.json` | 15:45 | 待启动 |
| agent-2 融合算子 I1-I4 | `Plugins/ops/op-atlas/cards/fusion-*.yaml`（新建 4 张）· `perf/fusion-*.json` | 15:45 | 待启动 |
| agent-3 三个真缺 + FP8 链 | `cards/batched-gemm.yaml` · `dequant-fp8-w4.yaml` · `gemm-swiglu-epilogue.yaml` · `cards/quant-per-token.yaml` | 15:45 | 待启动 |
| agent-4 constants + 调优规则 | `Plugins/ops/skills/op-roofline/constants.yaml` · `docs/judgment/STANDARDS.md` | 15:45 | 进行中 |

## 第 2 批（16:20 起）—— 代码质量，与第 1 批**路径不重叠**

| agent | 写范围 | 开始 | 状态 |
|---|---|---|---|
| **主线程 P0-1** | `Plugins/ops/skills/op-rmsnorm-fused/tests/test_adapter.py` · `Plugins/ops/hooks/ops_gate.py` · `Plugins/ops/skills/auto-iteration/loop.py` | 16:20 | 进行中 |
| agent-Q2 except 分类 | `scripts/rank_impls.py` · `scripts/opcheck.py` · `Plugins/ops/op-atlas/validate.py` | 16:20 | 待启动 |

**第 2 批不许碰**（第 1 批在改）：`cards/*.yaml` · `perf/*.json` · `constants.yaml` · `docs/judgment/STANDARDS.md`

---

## 第 3 批（17:58 起）—— 借鉴 v7.1 的两件，**必须轻薄**

| agent | 写范围 | 状态 |
|---|---|---|
| **主线程** | `scripts/advance.py` · `scripts/forge_step.py` · `docs/PARALLEL.md` · 所有 git commit | 进行中 |
| agent-A 前置推理闸门 | `scripts/tools/check_means.py`（新建）· `Plugins/ops/tests/test_check_means.py`（新建）· `scripts/tools/check_expect.py` | 派发中 |
| agent-B 消融归因 | `scripts/tools/ablate.py`（新建）· `Plugins/ops/tests/test_ablate.py`（新建） | 派发中 |

**第 3 批不许碰**：`scripts/advance.py` · `scripts/forge_step.py` · `Plugins/ops/engine/loop.py`
· `Plugins/ops/skills/auto-iteration/references/surfaces.yaml` · `candidates.yaml` · `runs/`

**主线程实测的风险（18:02）**：11 个 pending 候选里 **0 个**写了 `means` /
`predicted_effect` / `expected_bottleneck`，直接强制闸门会 **100% 拒跑**。
所以接线必须分级（warn → 按卡逐步转 block），不能一刀切。
「约束不能卡住能力上限」——这是业主明确说过的。

**轻薄的三条硬约束（对两个 agent 都适用）**：
1. **不加状态机、不新建编排层**。SkillHub 的 `orchestrate.py`（881 行）/
   `state.json`（614 行）明确不借 —— 会和我们 `advance` + `progress` 打架。
2. **只做一件事**，脚本 ≤250 行，测试与实现同批交付。
3. **判据沿用我们的**：3×MAD、measure_mode、三层分母。不许引入
   `noise_threshold_pct = 2%` 这类固定阈值，也不许用 `min(ms)` 选赢家。

## 主线程独占（其他 agent 不许碰）

- `Plugins/ops/op-atlas/validate.py` —— 所有校验规则的唯一实现
- `Plugins/ops/op-atlas/INDEX.md` / `gaps.md` —— 生成物，只能由 `sync_index.py` / `gen_gaps.py` 生成
- `docs/PARALLEL.md` —— 本文件
- 任何 `git commit` / `git push` —— **只有主线程做**（避免并发 commit 冲突）

---

## GPU 互斥

只有一个 DCU，`claude-opbench` 也在跑。跑 bench 必须：

```bash
flock /tmp/opbench-gpu.lock -c "<bench 命令>"
```

开跑前 `hy-smi --showpids` 必须为空（连续 3 次采样，只有 PID 才算占用）。

---

## 已知阻塞（传给所有 agent）

### B1 · PANORAMA 的 fp8 579.7 TF 在本机无法复现

主线程实测（2026-11-23 15:39）：

| 项 | PANORAMA | 本机实测 |
|---|---|---|
| bf16 cublas(rocBLAS) | 175.7 TF | **248.9 TF** |
| bf16 hipblaslt | 188.5 TF | **187.0 TF** ✓ 吻合 |
| fp8 `_scaled_mm` | 579.7 TF | **`could not find valid hipblaslt solution`** |

- 已确认 `torch.backends.cuda.preferred_blas_library` 可用，切到 `hipblaslt` 后 bf16 到 187 TF（与 PANORAMA 吻合）
- 但**切后端后 fp8 依然报同一个错**
- `hipblaslt-bench` 存在，但**权限是 `-rw-r--r--`（没有可执行位）**，跑不起来

⇒ **agent-1 处理 gemm-fp8 时：不许照抄 579.7 写进 achievable。**
   写成「PANORAMA 记录 579.7 TF（来源 hbird-gemm/docs/perf.md §3），
   **本机未复现**（`_scaled_mm` 报 could not find valid hipblaslt solution，
   hipblaslt-bench 无可执行位）」，并标 `confidence: unverified`。

---

## 完成记录

（每完成一个 agent 在这里追加：agent 名 / commit / review 结论）

---

# 第 3 批（2026-11-24，本轮冲刺：E40 / G5 放置字段 / pmc_probe）

计划：`/root/atlas-handoff/SPRINT-PLAN.md`

| agent | 写范围（只能改这些） | 任务 | 状态 |
|---|---|---|---|
| **主线程** | `op-atlas/validate.py` · `scripts/scorecard.py` · `docs/` · `tests/test_floor_block.py` · **全部 git** | T1 = E40 | 进行中 |
| agent-P | `scripts/pmc_probe.py`(新) · `tests/test_pmc_probe.py`(新) · `op-profiling/references/counters.md`(新) | T3 = PMC 三态表 | 进行中 |
| agent-R | `scripts/results_schema.py`(新) · `tests/test_results_schema.py`(新) | T2 = placement schema | 进行中 |
| agent-B | `op-atlas/perf/*.json`（4 个已有文件，只加 placement 键） | T2 = 数据回填 | 进行中 |

**第 3 批不许碰**：`cards/*.yaml`（本轮不做卡片内容）· `scripts/floor.py` ·
`auto-iteration/loop.py` · `INDEX.md` · `gaps.md`（生成物）· 任何 `git` 命令。

**GPU**：三张 agent 都不许跑 bench；需要 GPU 的由主线程串行执行
（`flock /tmp/opbench-gpu.lock`）。

---

## 第 4 批（2026-11-25 13:00 起）—— v8 修订版：自演化闭环

**本批目标**：补齐「自主迭代能力」。依据 `updates/.../AGENT-SKILL-ROADMAP-v8.md`。

| agent | 写范围 | 状态 |
|---|---|---|
| **主线程** | `scripts/advance.py` · `scripts/self_evolve.py`（新建）· `docs/PARALLEL.md` · 所有 git commit | 进行中 |
| agent-E 课程化 | `curriculum.yaml`（新建）· `scripts/check_curriculum.py`（新建）· `Plugins/ops/tests/test_curriculum.py`（新建） | 待派发 |
| agent-F 机制沉淀 | `hw_kb/hip/gfx938/*.md`（新增条目）· `hw_kb/README.md` | 待派发 |
| agent-G PMC 采集 | `Plugins/ops/skills/op-fused-add-rmsnorm/**`（只读+results）· `scripts/pmc_collect.py`（新建） | 待派发 |

**第 4 批不许碰**：
- `Plugins/ops/engine/loop.py`（1,955 行，0 次故障，不动）
- `Plugins/ops/op-atlas/cards/*.yaml`（主线程在改 fused-add-rmsnorm）
- `data/ops/registry.json`（card_sync 独占）
- `scripts/tools/ablate.py` · `scripts/tools/check_means.py`（第 3 批的产物）

**GPU 互斥**：agent-G 要跑 bench，必须 `flock /tmp/opbench-gpu.lock`。
agent-E/F 纯文档+代码，不碰 GPU，可任意并行。

**写范围重叠 = 立刻停止并报告。**
