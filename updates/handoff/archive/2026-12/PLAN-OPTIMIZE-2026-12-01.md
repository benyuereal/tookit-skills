# PLAN-OPTIMIZE-2026-12-01 — 优化方案（交 work session 执行）

> 作者：lead。执行者：work session（`claude --resume`）。
> 读完先回一句「已读，从 P0-1 开始」，然后按 §3 顺序做。
> 本方案不含新功能。只做五件事：**消折返、证闭环、卡可比、修 Q、补盲点**。

---

## 0. 结论先行

我们 vs SkillHub 的证据结论（11-29 ~ 12-01 多轮实测）：

| 维度 | 我们 | SkillHub | 判断 |
|---|---|---|---|
| 单发速度（同口径修正后） | C 8.96 µs | D 8.88 µs / A 8.64 µs | **打平**（差值 <1%，在噪声内） |
| 可审计性 | claim 五项 + 五元组 + baseline_history | 无对应物 | **我们领先** |
| 闭环迭代 | 有架构，**从未兑现** | 无 | 唯一差异化，但空着 |
| 工程成熟度 | Q=3.0，折返 15+ 次 | 高 | **我们落后** |
| 测量可比性 | 五元组已落地，但**无人调用** | 无此概念 | 有工具没用 |

所以：**不要再去卷内核速度**（已打平，再压是边际收益），也不要去加新功能。
优化优先级 = 把「我们反复吃亏的三件事」变成机器可判：

| 优先级 | 项 | 打掉什么 | 预期分影响 | 工作量 |
|---|---|---|---|---|
| P0-1 | smoke_e2e 进 CI + mutation 自检 | 接线类折返（同一 bug 犯 5 次） | 折返 → 0；间接护 D | 0.5 天 |
| P0-2 | 首次 ≥6 轮同口径迭代证据 | 「从未证明能变好」 | D4 7→8；差异化成立 | 1 天（含 GPU 排队） |
| P0-3 | compare_bench 接进 adopt 判定 | 口径不同还拿来比（三臂翻车 3 次） | D1/D3 可信度 | 0.5 天 |
| P1-1 | Q 回退修复 | Q 3.0（except 239 / cmd_run 479 行） | Q → ≥4.5 | 1 天 |
| P1-2 | card_doctor 进 routine + selftest | 14/15 卡 FAIL 但没人知道 | 间接护 D1 | 0.5 天 |
| P2-1 | 补 M=128 / M=32 盲点 | 对比表缺档 | D1 分子 | 0.5 天 |
| P2-2 | 三臂统一口径重跑 | 现三臂表整体无效 | 结论可引用 | 0.5 天（要干净窗口） |

**终态目标**：`D 6.3 → ≥7.5`、`Q 3.0 → ≥4.5`、`pytest 0 failed` 不变、`ITER-EVIDENCE` 有 ≥1 条 comparable 的「rN 优于 r1」。

---

## 1. 为什么是这五项（判断依据，别跳过）

1. **折返是我们最大的隐性成本**。11-30 一天同一类错犯 4 次，之后又复发 5 次（orchestrator 不写 ledger / iterate 不写 / tolerance 不生成 / ledger 写进 workspace 副本 / atlas 没注册）。每次都是「grep 到函数存在」就报完成。**一个端到端冒烟就能全抓到**，但它写了之后**一次都没进 CI**（已核实：`smoke_e2e.py` 除 `gen_code_map.py` 的说明外无任何调用方）。
2. **「迭代能变好」是唯一 SkillHub 没有的东西**，而我们 D4=7 却没有一条「第 N 轮 > 第 N−1 轮」的记录。现有 iterate 记录**全部只有 3 轮**（`.artifacts/driver/*/records/iterate-*.jsonl` 最多 3 条）。这是最大的空洞。
3. **口径不可比是结论反复的根因**。三臂表翻车三次，每次都是「数字不同但口径也不同」。`compare_bench.py` 的 5 条拒绝规则已写好，**同样没有调用方**（已核实）。工具不接线 = 没有。
4. **Q 在倒退**。12-01 我们自己把 `except Exception` 从 202 加到 239、`cmd_run` 从 443 加到 479 行。Q 是 SkillHub 的拉分项，倒退等于送分。
5. **测量有盲区**。gemm-fp8 只有 tiny M=4 / decode-m32 M=32 / prefill-8k M=8192 三档，**没有 M=128**；SkillHub 对比也从未在 M=128 测过。对比表缺档，结论就不完整。

---

## 2. 逐项方案

### P0-1 接线一条命令，进 CI

**做什么**

1. `scripts/smoke_e2e.py` 现在 6 步：候选可派 → iterate 出数 → 记录有 `cand_ms` → 主仓 ledger 有该轮 → claim PASS → 计分器可见。
   加第 7 步 **atlas registration**：把卡注册进 `op-atlas`（`status: measured`）后，断言 D4 真的变化。现在第 6 步只断言「该卡 ledger 有轮」，atlas 是旁路断言，没走「注册 → D4 涨」这条真实链路。
2. 加 `--selftest`：**mutation 验证**。故意把 `ledger.py:append_round` 写成落到 workspace 副本（或在临时副本里 monkeypatch 记录目录），断言 smoke `rc=1` 且**指名断在第 4 步**；恢复后 `rc=0`。
   > 理由：ABBA 那个 `[ "0.0" -ge 20 ]` 静默失效 8 小时，就是因为没人做 mutation。凡是「门」，必须证明它会红。
3. `.github/workflows/ci.yml` 加一步：`python3 -I scripts/smoke_e2e.py --card <最薄的卡> --tag smoke --fake`。
   - `--fake` 用 `--agent-cmd true`，不调模型，CI 跑得动。
   - 选卡：**不要用 gemm-fp8**（GPU 依赖，CI runner 没有 DCU）。用 `op-moe-gating-curated`（正确算子、纯 Python 参考实现）。

**验收**（我会亲自重跑）

```bash
python3 -I scripts/smoke_e2e.py --card Plugins/ops/skills/op-moe-gating-curated --tag smoke --fake   # rc=0
python3 -I scripts/smoke_e2e.py --selftest                                                           # rc=0，且内部断言 mutation 版 rc=1
grep -q "smoke_e2e" .github/workflows/ci.yml && echo CI-OK
python3 -m pytest -q    # 1274 passed, 9 skipped, 0 failed 不变
```

**别做**：不要为了让 smoke 通过放宽任何断言；不要给 smoke 加 `|| true`。

---

### P0-2 第一次证明「迭代能变好」

**做什么**

1. 选 1 张 measured 卡跑 `iterate --max-rounds 6`。建议 `op-moe-gating-curated`（无 GPU 风险、13 轮 ledger 已有、正确算子）。
   ```bash
   python3 -I Plugins/ops/engine/iterate.py -C Plugins/ops/skills/op-moe-gating-curated \
       iterate --max-rounds 6
   ```
2. **每轮必须带五元组**（caliber / code / env / window / denominator）。跑完用 `scripts/compare_bench.py` 逐对比较 `r1` vs `rN`；**口径不同口径的轮次不许算进步**。
3. 产出 `updates/handoff/ITER-EVIDENCE-<date>.md`，表格列：
   `轮次 | 变体 | cand_ms | 五元组 sha256(前8位) | compare_bench 判定 | 决策(adopt/refute)`
4. 如果 6 轮内确实没变快：**如实记录 + 归因**（是 plateau？是候选空间不够？是测量噪声盖住真差异？）。「证明不能变好」比「假进步」有价值——但必须给出下一步该怎么改卡。

**验收**

- `ITER-EVIDENCE-*.md` 存在，含 ≥1 条 `comparable` 且 `rN 比 r1 快 ≥10%` 的行；或含明确归因说明为什么没有。
- ledger 对应轮次：`cand=<number>` 有数字、决策词齐全（`adopt|refute|stalled`；12-01 已改规则，SKIPPED 不再计数）。
- `git log` 有一条独立 commit，commit message 里写清 acceptance 命令。

**别做**：不要用「不同口径的数字」凑进步；不要手工改 ledger 里的 `cand` 值。

---

### P0-3 不可比即拒绝（把五元组变成门）

**做什么**

1. 把 `scripts/compare_bench.py` 接进 `iterate` 的 adopt 判定：候选要 `adopt`，必须 `compare_bench` 返回 comparable；否则标 `refute`，理由写「口径不可比：<具体字段>」。
   - 接线点：`Plugins/ops/engine/iterate.py` 里做 adopt 决策的地方（先 grep `adopt` 找到判定函数）。
2. 接进 `scorecard` 的 D1/D3 统计：不可比的测量**不计入** measured 计数，但**单独列一个 `uncomparable` 计数**（别静默丢——静默丢就是下一个 Goodhart 洞）。

**验收**

- **mutation 验证**：造两份 `bench_std`，把其中一份的 `env.sclk_mhz` 改 6%，`compare_bench` 必须拒绝；再把 `code.impl_sha256` 改一位，必须拒绝。把这两个 case 写成 `Plugins/ops/tests/test_compare_bench_gate.py`。
- 在 iterate 里注入一个「口径不一致的候选」，断言它被标 `refute` 且理由含具体字段名。

**别做**：不要「警告但继续」；不要只在文档里写规则。

---

### P1-1 Q 回退修复（3.0 → ≥4.5）

**现状**：`except Exception` = 239（12-01 从 202 涨上来的）；最长函数 `loop.py:cmd_run` = 479 行（从 443 涨上来的）。

**做什么**（**不删代码、不为拆而拆**——用户明确指示过）

1. `cmd_run` 479 → 目标 <300 行。只抽三类纯搬运：
   - CLI 参数归一化
   - 打印/报告格式化
   - 环境准备（路径、目录、preflight 调用）
   保留 `cmd_run` 作为**编排骨架**（谁调谁、顺序、失败处理留在原地）。
   > 用户原话：「gates/report/audit 这个感觉没必要拆，也并不一定拆的越多越好」。所以**不要**按语义拆成 gates.py / report.py / audit.py。
2. `except Exception` 239 → 目标 <180。只改**吞掉后继续**的（`pass` / `return None` / 无日志），改成：
   - 窄异常（`except (OSError, ValueError) as e`），或
   - 保留 `except Exception` 但**必须记日志**（`log.warning("...: %s", e)`）。
   > 判定标准：这个 except 会不会让一个真 bug 静默通过？会 → 必须记日志或收窄；不会（如顶层兜底打印 traceback）→ 留着。

**验收**

- 重跑 Q 分量：`except Exception` <180，`cmd_run` <300 行，Q ≥4.5。
- `git diff` 里**没有删除任何检查逻辑**（我会逐 hunk 看）。
- `pytest` 仍 0 failed。

**别做**：不许把 `except Exception` 改成裸 `except:` 来降数字；不许为了行数把逻辑挪到别的文件（`loop.py` 总行数不许涨）。

---

### P1-2 card_doctor 进 routine + selftest

**做什么**

1. `scripts/card_doctor.py` 加 `--selftest`：构造一张已知坏卡（缺 `variant` / 缺 vendor role / 无 `acc_probe`），断言 3 个缺陷都被指名报出。
2. 进 CI：先跑 **warn 模式**（不阻塞），只对「**新增** FAIL」阻塞（用基线文件记录当前 14/15 FAIL 的清单，新增才算红）。

**验收**

```bash
python3 -I scripts/card_doctor.py --selftest   # rc=0，指名 3 个缺陷
python3 -I scripts/card_doctor.py --json | python3 -c "import json,sys;d=json.load(sys.stdin);print(len(d))"  # 有输出
```

**别做**：不要为了让 14 张卡变绿去改判定标准——它们 FAIL 是**事实**，要修卡不是修尺子。

---

### P2-1 补 M=128 / M=32 盲点

**做什么**

1. `op-gemm-fp8` 的 shapes 加 `M=128, N=K=4096`（现在只有 tiny M=4 / decode-m32 M=32 / prefill-8k M=8192）。
2. 用**同一套五元组**测 deepgemm / hbird-gemm / hipBLASLt / aiter 四家，出表。

**验收**

- 四家在该 shape 都有 `cand_ms` + 完整五元组；
- `compare_bench` 判定 `comparable: true`；
- 表格进 `updates/handoff/`，每格带五元组 sha。

**别做**：不要用单次采样；每档至少 3 次取中位数，且窗口 HCU <20% ×3 连续。

---

### P2-2 三臂统一口径重跑

**背景**：现有三臂表**整体无效**——A 列是 `final_stats.json` 的常量（9.44–17.60 / 22.24–28.48 才是真值）、C 列是 wrapper 口径、D 列窗口不干净。**不要再引用它**。

**做什么**

1. 用 `scripts/bench_abba.sh`（`A→D→C→C→D→A`，3 轮）+ 统一 caliber stamp 重跑。
2. `compare_bench` 判可比才入表；不可比的格子标 `INVALID`（**别删行**，删了就看不出来哪里有问题）。

**验收**：表格每列带五元组 sha；INVALID 格子有原因。

---

## 3. 执行顺序与时间预算

| 时段 | 做什么 | 备注 |
|---|---|---|
| Day1 上午 | P0-1（smoke 第7步 + `--selftest` mutation + CI） | 纯本地，不占 GPU |
| Day1 下午 | P0-2 起跑（6 轮 iterate） | GPU 排队时并行做 P0-3 接线 |
| Day2 上午 | P0-3 接线 + mutation 测试 | |
| Day2 下午 | P1-1 Q 修复（cmd_run 拆分 + except 收窄） | 每改一块跑一次 pytest |
| Day3 上午 | P1-2 card_doctor、P2-1 M=128 测量 | |
| Day3 下午 | P2-2 三臂重跑 | **要干净窗口**，preflight 必须过 |

GPU 规则：跑测量前必须 3 次连续 HCU <20%（`scripts/bench_abba.sh` 的 preflight 已实现），否则等；记录 sclk。**永远不要用单次采样下结论。**

---

## 4. 终态验收（lead 会亲自重跑，只看输出不看结论）

1. `python3 -m pytest -q` → **0 failed**（当前基线 1274 passed / 9 skipped；任何新红都是回归）
2. `python3 -I scripts/smoke_e2e.py --card ... --tag ... --fake` → rc=0；`--selftest` → rc=0 且内部 mutation 断言 rc=1
3. `python3 -I scripts/scorecard.py --json` → **D ≥7.5**，**Q ≥4.5**
4. `updates/handoff/ITER-EVIDENCE-*.md` 存在，含 ≥1 条 comparable 的「rN 优于 r1」（或明确归因）
5. `python3 -I scripts/card_doctor.py --selftest` → rc=0
6. `git log --oneline` 每项优化一条独立 commit，message 里带 acceptance 命令

---

## 5. 禁止事项（违反任一条，整个方案作废重做）

1. **不许** xfail / skip / 放宽判定器来变绿。
2. **不许**删代码（用户明确指示「删除还需要谨慎」）；要改就改。
3. **不许**为拆而拆（`loop.py` 的 gates/report/audit 不必拆成独立文件）。
4. **不许**「grep 到函数存在」就报完成——每个新门必须 mutation 验证（故意弄坏 → 必须红）。
5. **不许**在口径不同的数字之间做结论。
6. 基线**可以向上换**（用户已授权），但必须同时满足：新基线显著更快 + claim PASS + 五元组完整。**不许**换成更慢的。
7. 汇报时**贴命令和原始输出**，不要只说「已完成」。

---

## 6. 交付物清单

- `scripts/smoke_e2e.py`（+第7步、+`--selftest`）
- `.github/workflows/ci.yml`（+smoke step）
- `Plugins/ops/engine/iterate.py`（compare_bench 接入 adopt 判定）
- `scripts/scorecard.py`（uncomparable 计数）
- `Plugins/ops/tests/test_compare_bench_gate.py`（新增）
- `Plugins/ops/engine/loop.py`（cmd_run 瘦身；总行数不许涨）
- `scripts/card_doctor.py`（+`--selftest`）+ CI 基线文件
- `Plugins/ops/skills/op-gemm-fp8/`（+M=128 shape）
- `updates/handoff/ITER-EVIDENCE-<date>.md`（新增）
- `updates/handoff/ABBA-<date>.md`（重跑结果，标注 INVALID 格）

---

## 7. 巡检追加（2026-12-01 15:40，lead）

### 7.1 【必须修】smoke 每跑一次就污染主仓 ledger

**现象**（实测）：`Plugins/ops/skills/op-moe-gating-curated/ledger.md` 现有 22 个轮标题，其中 **18 个都叫「### 轮 1」**，全部来自冒烟运行（候选 `triton-fused`、判定 `stalled`、`vs_base=None`）。今天下午跑了 5 次冒烟 → 5 条垃圾轮次，加上之前几次。

**后果**：

- 轮编号语义坏掉（本该 1..N 递增，现在 18 个并列的「轮 1」）；
- `scorecard.ledger_rounds()` 从真实的 13 虚增到 22 —— D3/D4 的「轮次」证据被垃圾稀释；
- P0-2 要产出 6 轮证据时，会和垃圾块混在一起，无法分辨哪条是真的。

**要求**：

1. 冒烟**必须**写主仓 ledger（第 4 步就是断言这个，不能改成写副本），但断言完必须**回滚**：跑前备份 `ledger.md`，断言通过后恢复原文件；或写入带 `smoke` 标记的块，并让 `ledger_rounds()` / `measured_count_of_rounds()` 显式排除。
2. 清理现有 18 条垃圾轮，保留真实轮次；清理方式写进 commit message（怎么区分真轮 vs 冒烟轮：候选名 `triton-fused` + `vs_base=None` + 无「改动」内容）。
3. **验收**：连续跑 3 次 `smoke_e2e --fake`，主仓 `ledger.md` 的 `^### 轮` 行数**不变**（清理前基数 4，清理后 13）。

### 7.2 5 个红是瞬态，不是回归 —— 验收必须在干净工作区跑

15:35 全量 pytest：`5 failed, 1269 passed`（`test_baseline_ref::test_validate_clean`、`test_depth_rules::test_current_repo_has_no_e28_errors`、`test_evidence` 三个）。
15:45 复跑这 5 个：**全部通过**。

原因：当时工作区里 `op-atlas/cards/moe-gating-curated.yaml`、`gaps.md`、`ledger.md` 三处正在改且未提交，validate 与 gen_gaps 处于半同步状态。

**要求**：§4 的终态验收命令一律**先确认 `git status --short` 无 ` M`** 再跑；有未提交改动时跑出来的红绿都不作数。

### 7.3 已确认落地（15:40 快照）

| 项 | 状态 |
|---|---|
| P0-1 | `c55de08` 已提交：smoke 第 7 步（atlas→D4）+ `--selftest` + CI 接线 |
| P0-3 | 工作区起手：`iterate.py` +5 行 / `loop.py` +12 行，未提交 |
| P0-2 | 未起跑（没有 >1 轮的真实 iterate 记录；现有单轮记录全是冒烟产物） |
| P1-1 | 未动：`except Exception` 240（239→240，新代码 +1）、`cmd_run` 479 行 |
| 当前分 | D=6.3 / C=7.4 / Q=3.0（Q1=5 Q2=12 Q3=4 Q4=240 Q5=479） |
