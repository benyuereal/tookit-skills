# 交接：让工作流跑完整（2026-12-05 通宵）

> 目标（业主睡前）：**把工作流修复好，让它跑得完整**。
> 做法：以真实 Claude 臂（`moe-layer-l1-opt`，2400s / $6）为验收，不通就继续改。

## 结论（先看这段）

工作流现在能**完整走到终点**且如实标记结果。真臂 attempt-17：

| 环节 | 结果 |
|---|---|
| 选卡 | ✅ 正确卡（有守卫，跑错卡会提醒 + 判 `invalid:wrong_card`） |
| 冠军复测 | ✅ `run impl-hip` **直接**按 `CALIBRATION_ONLY` 落账，零手工修补 |
| 方向 | ✅ `next` 首屏给全：`language→hip` / `evidence` / `structure`（结构上限已达）/ `perf` |
| 强制推进 | ✅ Stop 钩子拦满 **3 次**（计数式），agent 被迫又做 2 轮实验 |
| 实测 | ✅ 6 条（冠军 calibration ×2 + 结构候选 `auto-p2-occupancy` ×4 全 `REJECTED_NO_GAIN`） |
| 交付 | ✅ 0.16336 / 0.26816（vs impl-a −10.9% / −6.9%） |
| 验收 | ✅ `status = no_progress` + note 写明「达成率 41.9% / 目标 70%（差 28.1pt）」+ `perf_target` 带硬件上下文 |

**「交付 = 目标达成」现在三层同判据**：`claim`（无例外）→ Stop 钩子（计数式）
→ harness 验收（`short ⇒ no_progress`），三处都读同一个 `perf_targets.gate()`。

## 今晚的改动（12 个提交，按目标分组）

### A. 硬件上下文贯通（你提的「从硬件卡读数据走工作流」）

| commit | 内容 |
|---|---|
| `63fa45b` | `op-roofline/tools/hw_card.py`：从本机读（rocminfo/hy-smi/torch/probe_peak）→ 硬件卡（三层口径 + provenance + conflicts）；`derive.py`/`perf_targets` 接入（v1 只展示）；`hardware/` per-host 不入库；constants 冲突标 `resolved_by` |
| `041821b` | `next` 首屏 notes 上限 4→6（别把硬件上下文/结构升级路径吃掉） |
| `f6211d4` | `PERF-TARGETS.md` 补 §7 硬件上下文 / §8 退出与验收 |

**冲突已用机器数据解开**：nominal **330.3 TF @1.6GHz**（峰值档）／当前 DPM 1.2GHz 折算 247.7／实测 achievable **279 TF @1.35GHz**；
交叉验证 330.3×1.35/1.6 = 278.7 ≈ 279（偏差 **0.1%**）⇒ 你说的「300 多」成立，仓库缺的只是**时钟档**。

### B. 幂等与死点修复（D25 两半 + 冠军可测）

| commit | 内容 |
|---|---|
| `aa753e9` | `run`：已知变体（`_common.VARIANTS`）缺候选条目 → 自动按 calibration 登记；候选 == base（自比自）→ 拒跑并给可执行出路 |
| `b3871f7` | `persist`：回写冠军时**只追加**一条 calibration 候选（注释保留/幂等/dry-run/备份/写后 YAML 校验） |
| `ad02a33` | calibration 候选补 `class`（归因门：direction=baseline 不在 surfaces.yaml） |
| `4c60c36` | 老卡缺 class 的 calibration 条目**运行时回填** + 真卡条目补 class + `.gitignore` |
| `1fbfca6` | `.gitignore` 字面转义修复 + brief 自动区刷新入库 |
| `f6211d4` | D25 结案写入 `DEBT.md`（两半 + 机器判据） |

### C. 强制与防跑错

| commit | 内容 |
|---|---|
| `7f45364` | 删 `--allow-short` 例外通道；`next` 输出结构化 `required_actions`；Stop 钩子性能硬门（`short` 阻断 + 方向） |
| `1edafc9` | Stop 门**必须以交付物声明的卡为准**（臂内所有卡都带 runs/ → 旧实现选错卡放行，端到端仿真抓到的真 bug） |
| `d2a6c44` | 跑错卡：引擎侧从 `cwd/tasks/*/task.md` 读目标卡并 WARN |
| `9e31d91` | 撤销误扫进 `f6211d4` 的 silu-mul 半成品（见「事故」） |

### D. 验收层（harness 仓库 `toolkit-opbench`）

| commit | 内容 |
|---|---|
| `0ef81a6` | `enforce_perf_target`：`short ⇒ no_progress`（+ `perf_target` 快照含硬件上下文） |
| `12b308a` | `enforce_target_card`：交付卡 ≠ 题面卡 ⇒ `invalid:wrong_card` |

## 真臂时间线（同题同预算）

| 轮 | HEAD | 关键 | records | Stop 拦 | 交付 | status |
|---|---|---|---|---|---|---|
| 13 | `b3871f7` 前 | 旧口径对照：现场补候选 ~2min、自比自 INCONCLUSIVE、试 vendor（accuracy 失败） | 12 | **3** | 0.16304/0.26784 | ok（旧验收：只看 must_beat） |
| 16 | `d2a6c44` | 正确卡；冠军 calibration（手补 class 才过）；试 auto-p2-occupancy/grid-tail 均证伪 | 6 | **3** | 0.16304/0.26864 | **no_progress**（新验收） |
| 17 | `4c60c36` | 冠军 calibration **零手工**；结构候选 ×4 全证伪 | 6 | **3** | 0.16336/0.26816 | **no_progress** |

结论：门和流程都对，**卡点在 agent 能力**——它找不到能抬结构（grid 40<64 CU → 驻留）的实现；两次结构候选都被实测证伪。

## 测试基线（最终）

- 主仓 `pytest Plugins/ops/tests`：**1792 passed / 2 failed**
  - 两条红均为 `1846b61`（并行 agent 提交）里的 `op-silu-mul` 卡数据：
    `test_check_expect`（散文 expect）、`test_iterate_fixes`（无 pending 候选）
- harness `pytest tests`：**21 failed / 431 passed**
  - 21 条与干净 HEAD 基线**完全相同**（既有 test_data/test_ready 环境类），新增 8 条通过

## 事故与自罚（必须记）

1. `f6211d4` 的提交脚本里误用 `git commit -- .` → 扫进 5 个**没审过**的并行 WIP 文件，
   其中 `silu-mul.yaml` 是半成品（`baseline: torch-native` 触发 E27）→ 4 条仓库态测试红。
   已用 `9e31d91` 只回滚该文件修复。**这是「禁止 `-- .` / `-A`」纪律的第 2 次重犯**，
   以后提交前必须 `git diff --cached --stat` 人工核对 + 显式路径。
2. attempt-15 起臂被拒（杀父进程后 claude 子进程成孤儿占卡）→ 确认退出后 attempt-16 起跑；
   以后杀臂用 `guard_exclusive` 的等待或 `OPB_EXCLUSIVE` 说明，不要只 kill 父进程。

## 剩余风险 / 下一步建议

1. **agent 能力**是当前唯一瓶颈（见时间线）：结构方向给了、门也逼了，但两次结构候选均被证伪。
   若要继续提升：给「结构类候选」更具体的模板/参考（抬 CTA/CU 的 HIP 写法），或换更强模型。
2. `op-silu-mul` 两条红属于并行 agent 的卡数据（`1846b61`），建议由其收口。
3. 硬件卡目前 v1 **只展示不改判据**。确认口径后可考虑：`compute_util` 分母切到 nominal@当前 DPM
   （注意：会改变部分卡的判定，需单独一轮回归）。
4. `attempt-14` 是「跑错卡」样本（对照卡 op-moe-layer-l1-opt-nofeed），已被新守卫覆盖；
   其 `$` 花费可从 logs 核对。
