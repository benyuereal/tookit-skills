# ADR-001：冻结 roofline / denominator 口径（单一入口 `roofline_view`）

- **状态**：Accepted（P0-A，2026-12-06）
- **范围**：`Plugins/ops/engine/perf_targets.py`（唯一入口）、`scripts/brief.py`（渲染）、
  `tests/test_roofline_consistency.py`（断言）；不改 gate 语义、不改 `roofline.json` 业务数据。
- **关联**：`docs/design/2026-12-06-pipeline-blackboard-design.md` §5（RooflineSnapshot）、
  §8（gate 分层：S1 Profile 出口断言）、§12（P0 迁移）；`docs/design/2026-12-06-pipeline-blackboard-design.md` 附录 E（A 轨）。

---

## 1. 背景：同一张卡的同一条“算式”，一天里出现三个数

`op-moe-layer-l1` 的 `achieved_tf` 近期依次出现：

| 时刻/来源 | `achieved_tf` | `util = achieved/achievable` |
|---|---|---|
| 卡片 roofline 原始（同形状段实测） | 89.67 | 41.9% |
| 账本线性同步（`sync_achieved_from_ledger`） | 102.49 | 47.9% |
| 账本计数同步（`_sync_achieved_from_counts`） | **54.73** | 25.6% |

根因有两条，缺一不可：

1. **多源渲染**：`perf_targets.evaluate`、`nextstep`、`strategy.py`、`escalation.py`、
   `persist.py` 的 faststart、`brief.py` 各自读 `roofline.json` 的字段、各自相除；
   多源就一定会漂。
2. **分子分母的测量范围不一致**：模型 `flops = 8589934592` 是 **gemm1 段**的算力，
   而账本 `cand_ms = 0.156959` 是 **整层**耗时。拿“段 FLOPs ÷ 整层毫秒”算出来的
   54.73 TF 既不是段吞吐、也不是整层吞吐，却和 `ceiling.measured_tf = 89.67`
   （同范围硬记录）直接打架。

本 ADR 的决策：**一个函数、一份策略、一组断言**。所有消费方只解释 `roofline_view()`
的结果，不再自己挑字段做除法。

---

## 2. 决策

### 2.1 唯一入口

```python
from engine import perf_targets          # 或按路径 importlib 加载

view = perf_targets.roofline_view(card)  # card 可以是路径或卡名目录
view["achieved_tf"] / view["achievable_tf"] / view["ceiling_tf"] / view["util"] / view["binding"]
view["denominator"]  # 分母来源可追溯：source / path / quality / policy_rank
view["checks"]       # 一致性断言逐条结果（true/false/null=缺数据跳过）
view["consistent"]   # 没有任何断言为 False
view["status"]       # ok | partial | unknown
view["unknown"]      # 缺什么（人话）
```

`perf_targets.evaluate()` 内部已改为**只从 `roofline_view` 取**
achieved/achievable/ceiling/binding/util 与分母质量；`brief.py` 的
“可及率/差距”也只渲染该函数的结果。`denominator_policy()` 给出机器可读的
策略声明（测试与文档共用，防止两处漂移）。

### 2.2 分母（`achievable_tf`）来源优先级 —— 冻结

严格按顺序取**第一个满足机器判据**的；全缺 → `unknown`，**不猜、不回落到标称峰值/历史值**。

| rank | 来源 | 路径 | 机器判据 | quality |
|---|---|---|---|---|
| 1 | `roofline_inputs.kwargs.same_shape_measured` | `roofline_inputs.json:kwargs.achievable_tf` | 数值 > 0，且 `achievable_basis` 为空或含 `same_shape`/`measured`/`同形状` | `authoritative` |
| 2 | `achievable_tf_dense_reference` | `roofline.json:achievable_tf_dense_reference` | 数值 > 0 | `authoritative`（按 `achievable_source` 判） |
| 3 | 旧 schema `achievable_tf` | `roofline.json:achievable_tf` | `achievable_tf_dense_reference` 缺/为 null，**且**该值不是结构上限 | `authoritative` / `lower_bound` / `unknown` |
| 4 | `achievable_tf_pure_compute` | `roofline.json:achievable_tf_pure_compute` | 数值 > 0 | `pure_compute`（只受算力地板约束，偏乐观，仅兜底） |

两条**历史 bug 防护**写进了判据：

- **新 schema 的 `achievable_tf` 是结构上限（本卡 90.0），绝不许当分母**。
  attempt-19 拿它做 `89.67/90 = 99.6%` → 误判“物理触顶” → 整卡停止优化。
  判据：`achievable_tf_dense_reference` 有数值时一律取 dense_reference；否则若
  `achievable_tf` 自述含“同结构/structure”，或与 `ceiling.{max_tf_at_current_grid,
  occupancy_bound_tf, grid_bound_tf}` 在 2% 内相等 → 视为结构上限，跳过。
- **`[diag]`/torch matmul 等未调优下界当分母**（attempt-27：131.3 TF 下界把 44%
  做成 71%“达标”）→ 沿用 `opt_matrix._achievable_quality` 的质量判定；
  质量 `lower_bound` 时 `evaluate` 不得判 `met`。

### 2.3 分子（`achieved_tf`）：FLOPs 与 measured_us 必须同范围

```
achieved_tf = FLOPs(scope) / (measured_us(scope) / 1e6) / 1e12
            = FLOPs / measured_us / 1e6          # 单位 TF
```

`FLOPs` 取 `roofline.flops`（或 `result.mmas × 8192`）。
`measured_us` 只认**自我声明、与 FLOPs 同范围**的三个来源，按序：

1. `roofline_inputs.json:shapes.<shape>.measured_us`（derive 的声明输入，最可信）；
2. `roofline.json:t_actual_us / measured_us`（derive `--actual` 声明）；
3. `roofline.json:binding_evidence.measured_us`（模型列出段实测时）。

**账本整层耗时不再当段算力的分母**。没有同范围 measured_us 时，退到存量
`roofline.achieved_tf`，但必须先过一致性检查（与 `ceiling.measured_tf` 相对差
≤2%、且不超过 `achievable`）；过不了就 `unknown` 并**显式点名被拒的值**
（例如 54.73），绝不把它当结论发布。

同时给 `sync_achieved_from_ledger` 加范围守卫：卡片声明了 `measured_us` 而账本
耗时与它相差 >10% 时，返回 `scope-mismatch`、**不写盘**（不再生产 54.73 这类值）。

### 2.4 `binding`：合法枚举

```
BINDING_VALUES = (compute, memory, latency, occupancy,
                  grid_quantization, padding, gather, mixed, unknown)
```

`roofline.json:binding` 缺/非法 → 输出 `unknown`（合法枚举内）并记 warning；
**不与 `bound` 混用**（`bound` 是另一维度，S1 明确列为常见错误）。

### 2.5 一致性断言（S1 gate 的机器判据）

| id | 断言 | 级别 |
|---|---|---|
| `achieved_le_ceiling` | `achieved_tf ≤ ceiling.max_tf`（+2% 容差） | 硬（S1 出口） |
| `ceiling_le_achievable` | `ceiling.max_tf ≤ achievable_tf`（+2%） | 硬 |
| `util_in_0_1` | `0 ≤ util ≤ 1`；越界则 `util = None`（不发布不一致比值） | 硬 |
| `binding_legal` | `binding ∈ BINDING_VALUES` | 硬 |
| `denominator_traceable` | `denominator.source/path/quality` 非空 | 硬 |
| `achieved_traceable` | achieved 来源/scope 记录在案 | 硬 |
| `achieved_matches_ceiling_measured` | `achieved ≈ ceiling.measured_tf`（同范围硬记录） | 软（报告） |
| `achieved_matches_compute_gap` | `1 - achieved/achievable ≈ gaps.compute` | 软 |
| `gap_matches_roofline_gap` | `achievable/achieved ≈ roofline.gap` | 软 |

- 硬断言缺数据 → `ok=null`（跳过），`unknown` 写明缺哪个字段；
- 任一硬/软断言为 False → `consistent=False`、`status=partial`，并进 `warnings`；
- `achieved`/`achievable`/`util` 任一不可得 → `status=unknown`，**不等于达标**
  （与既有 gate 语义一致：`unknown` 允许收工、但文案写明“目标不可判定”）。

---

## 3. 示例（本仓真实数据）

### 3.1 `op-moe-layer-l1`（pub-2048）

```text
FLOPs = 8589934592（gemm1 段）
measured_us = 95.8（roofline_inputs.shapes.pub-2048.measured_us，同范围）
achieved_tf = 8589934592 / 95.8 / 1e6 ≈ 89.67 TF
achievable_tf = 213.9 TF（rank1：roofline_inputs.kwargs.same_shape_measured，authoritative）
ceiling.max_tf = 90.0（roofline.ceiling.max_tf_at_current_grid）
util = 89.67 / 213.9 = 41.9%        gap = 213.9 / 89.67 = 2.39×
binding = occupancy（合法枚举）
断言：89.67 ≤ 90.0 ≤ 213.9 ✓；util∈[0,1] ✓；分母可追溯 ✓
```

存量 `roofline.json:achieved_tf = 54.73`（账本整层耗时 ÷ 段 FLOPs）**被拒绝**，
仅以 warning 点名；`roofline.json` 数据本身不改（口径修复只在读取侧）。

### 3.2 `op-flash-mla`（memory bound，无 roofline_inputs）

```text
achieved_tf = 38.13（存量，模型/实测写入）
achievable_tf = 119.68 → rank3 旧 schema（derive: mmas×8192/max(mma_us, mem_us)，受瓶颈侧地板约束）
util = 31.9%      ceiling.max_tf = None（该卡只给 floor_us；status=partial 并告警“无法断言 ≤ ceiling”）
```

---

## 4. 兼容性 / 行为变化

- **旧 schema 行为不变**：`Plugins/ops/tests/test_achievable_schema.py`、
  `test_perf_targets.py`、`test_perf_stop_gate.py`、`test_stop_perf_gate.py`、
  `test_claim_perf_gate.py`、`test_dynamic_level.py`、`test_roofline_sync.py`
  全部保持绿（相关 83 项）。
- **gate 语义不变**：`pt.gate()` 仍是 `short→blocked`、`met/ceiling/unknown→放行`；
  变化只在“喂给判据的数”改成冻结口径（并在物理触顶判定里也用同一口径）。
- **不写业务数据**：不修改任何 `roofline.json`；只新增只读字段/注释与测试。
  存量漂移值继续留在文件里（可审计），但不再被任何渲染消费。
- **行为收紧**：`sync_achieved_from_ledger` 在“声明了 measured_us 且账本范围不同”时
  不再写 `achieved_tf`（返回 `scope-mismatch`）。这是有意的：宁可不追最新账本数，
  也不产出一个范围不明的 TF。若后续要恢复“账本→achieved”，必须先在卡里声明
  账本记录与模型的**同范围**关系（新的 `measured_scope` 约定），单独立项。

### 尚未迁移的消费方（本轨 scope 之外，已写 `updates/handoff/archive/2026-12/REFACTOR-P0-NOTES.md`）

`nextstep._perf_snapshot` / `_route_eval_hint`、`strategy.py` 的 `performance.util`、
`escalation.py::_bottleneck`、`persist.py` faststart 的 `util=`。它们目前仍读原始字段；
P0.5 集成时应逐处改为 `perf_targets.roofline_view(card)`（或吃 `evaluate()` 的输出）。
本 ADR 落地后，这些点一旦被渲染就是“旧口径残留”，应在 P0.5 清零。

---

## 5. 回滚

1. `git revert <本轨 commit>`（纯新增/替换，无数据迁移）；
2. `roofline_view` / `denominator_policy` 是纯只读函数，回滚不影响任何账本/卡数据；
3. 若要单独撤销“sync 范围守卫”：回滚 `perf_targets.py` 中
   `_sync_achieved_from_counts` 的 `scope-mismatch` 分支即可恢复旧同步行为；
4. `tests/test_roofline_consistency.py` 是新增文件，删除即回到无断言状态
   （不推荐：那等于重新允许口径漂移）。

---

## 6. 验证（本轨实测）

```bash
python3 -m pytest tests/test_roofline_consistency.py -q          # 16 passed
python3 -m pytest Plugins/ops/tests/test_perf_targets.py \
  Plugins/ops/tests/test_achievable_schema.py \
  Plugins/ops/tests/test_perf_stop_gate.py \
  Plugins/ops/tests/test_stop_perf_gate.py \
  Plugins/ops/tests/test_claim_perf_gate.py \
  Plugins/ops/tests/test_dynamic_level.py \
  Plugins/ops/tests/test_roofline_sync.py \
  Plugins/ops/tests/test_brief_digest.py \
  Plugins/ops/tests/test_pmc_snapshot.py \
  Plugins/ops/tests/test_perf_evidence.py -q                     # 83 passed
```

真卡输出（`roofline_view('Plugins/ops/skills/op-moe-layer-l1')`）：
`achieved=89.665 / achievable=213.9 / ceiling=90 / util=41.92% / gap=2.386 /
binding=occupancy / status=ok / consistent=True / denominator rank=1`。
