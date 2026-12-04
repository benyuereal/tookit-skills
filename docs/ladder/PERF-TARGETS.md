# 性能目标（perf targets）—— 「跑赢基线」不是交付判据

> 业主 2026-12-05 口径：
> **「把『跑赢基线就算完』改成『达到 roofline 指标才算完』。」**
>
> **代码**：`Plugins/ops/engine/perf_targets.py`
> **接线**：`nextstep.py`（收工门）、`loop.py next`（首屏一行）
> **判据来源**：`opt_matrix.py`（分档阈值 / 触顶）、`ceiling-by-m.yaml`、卡内 `roofline.json` / `contract.yaml` / `shapes.yaml`
> **测试**：`Plugins/ops/tests/test_perf_targets.py`

---

## 1. 为什么要有这一层（一次真实失败）

`op-moe-layer-l1` 第 7 轮（真实 Claude 臂）：

| 项 | 实际 |
|---|---|
| 预算 | 2400 s，**只用了 1232 s** 就停 |
| 对话 | 76 轮，只产生 **2 条引擎实测** |
| 成果 | impl-hip：pub-2048 **0.16272 ms**（基线 0.18480，**−11.95%**）|
| agent 的理由 | 「交付完成」「两档都由引擎实测记账…判定 ACCEPTED」「交付物 `results/bench_std.json` 已生成」|

同一张卡、同一份 `roofline.json`：

```
achieved_tf   = 89.67      同形状实测可达 achievable_tf = 213.9   → 只到 41.9%
gaps          = {compute: 0.5808, memory: 0.8089, latency: 0.0093}
ceiling       = {kind: cta_per_cu_bound, max_tf_at_current_grid: 90.0}
```

也就是说：**它把 41.9% 抬到约 47% 就宣布胜利了**，而引擎的 `next` 也同意 ——
因为「收工」判据当时只有「12 类产物链齐了 + roofline 比冠军记录新」，
**从没判过「性能够不够」**。

判据缺一层，agent 就会在最便宜的地方停下。本模块补的就是这一层。

---

## 2. 目标怎么推（不是拍脑袋）

目标全部从**该卡已有的数据**推。推不出来 → `unknown` + 写明缺哪个字段。

| 目标 | actual 取自 | target 取自 | 计入门禁 |
|---|---|---|---|
| `bw_util` | `roofline.bw_gbs / peak_bw_gbs`；缺峰值时用 `contract.floor.peak`；再缺则用 `gap_evidence.memory` 的 PMC 读带宽（**下界**）| `opt_matrix.bw_ceiling_for_m(M)`（M=1→95%、8→90%、32→85%、160→70%，档间线性插值）| 仅当 actual **不是下界**时计 |
| `compute_util` | `achieved_tf / peak_tf`（硬件峰值）| `opt_matrix._COMPUTE_CEILING`（业主口径 75%）| 仅当 roofline 给了 `peak_tf` 时计 |
| `achieved_ratio` | `achieved_tf / achievable_tf`（同形状实测可达）| `ACHIEVED_RATIO_TARGET` = **0.70** | ✅ **主判据** |
| `latency_tail` | `gaps.latency` / `gap_evidence.latency.value` | `LATENCY_TAIL_MAX` = **0.10** | ❌ 只显示 |

**M 从哪里来**：`opt_matrix.parse_m()`（唯一实现）。顺序是
`roofline.shape` 命中的 `shapes.yaml` 档位 → `shape` 名里的数字（`pub-2048` → 2048）。
多档 + roofline 没写形状名 = **有歧义 ⇒ M 未知**，不猜。

### 2.1 为什么 `compute_util` 有时不计数

本仓 roofline 的 `achieved_tf/achievable_tf` **就是** `utilizations()` 里的
`compute_util` —— 与 `achieved_ratio` 是同一个数。两个阈值卡同一个数，会把
「一项不达标」算成「两项」，是**虚报**。所以：

- roofline 有 `peak_tf`（真·硬件峰值）→ 算力与达成率分开算，两条都计；
- 没有 `peak_tf` → 算力只显示，由达成率代表（首屏会标「同口径」）。

### 2.2 为什么 `latency_tail` 只显示

`roofline.json` 自己写着 `gaps.gap_note`：

> 「只用于排序，**不用于宣布 bound / near_peak**；三轴都小也不许 early-stop」

把卡里明示「advisory，不是判据」的字段抬成收工判据，就是违背卡片自己的数据契约。
所以它只上首屏，不参与「能不能停」。

---

## 3. 四种收工结论（`perf_targets.gate()`）

| verdict | 条件 | 收工门 | stop 文案 |
|---|---|---|---|
| `ceiling` | `opt_matrix.at_physical_ceiling` 为真 | **允许** | 「已到物理极限，停止：…」|
| `met` | 计入门禁的目标全部达到（容差 0.5pt）| **允许** | 「达标：带宽 69.8%/70%、达成率 74.8%/70%」|
| `short` | 有目标未达标且未触顶 | **禁止** | 返回 `implement`（继续优化），文案给**具体差多少** |
| `unknown` | 计入门禁的目标**一个都算不出** | 允许 | 「目标不可判定（缺 …）—— 不拿未知当达标」|

**为什么 `unknown` 不拦**：拦了会把缺 `roofline.json` 字段的卡永久锁在 `next` 里
（引擎只会反复说「先补数据」，而数据要靠 `analyze` 才有，analyze 又在别的分支）。
所以：**不拿未知当未达标**（不锁死），也**不拿未知当达标**（文案写清缺什么）。

未达标时 `next` 返回的动作是 `implement`：

```
下一步：实现变体（implement）

为什么：冠军 'impl-hip' 已定（0.1627 ms，ACCEPTED_BITEXACT），12 类产物链已齐、
交付物齐 —— **不许收工**（判据是 roofline 目标，不是跑赢基线）：目标未达标 ——
还差：达成率 41.9% / 目标 70%（差 28.1pt）；另（只报告）带宽 19.1%（目标 70%）、
算力 41.9%（目标 75%）。按 manual_steps 换结构继续压，直到触顶或达标
```

**为什么复用 `implement` 而不新造 action**：继续压 = 写新实现（换结构 / 抬驻留 /
换指令），语义与 ⑨ `implement` 一致；新造 action 要同时改 12 类契约、
`ctx.TASK2PHASE`、账本写入和可达性用例，收益只是换个词。区别放在
`detail.perf_gate` / `detail.perf_gap` / `detail.perf_targets` 与 manual_steps 里。

`manual_steps` 全部来自卡片自己的数据（不写通用鸡汤）：

1. roofline 的 `ceiling.upgrade_path`（本次：降 VGPR 提高 CTA/CU 驻留）
2. 当前结构上限 `max_tf_at_current_grid` + 「换结构后必须重测，2 CTA/CU 档没有实测」
3. 传统矩阵当前该做的事（`opt_matrix.recommend_stage`，本次：P1 融合 / 消中间写回）
4. 往 `candidates.yaml` 加一条候选再 `loop.py run <tag>`

---

## 4. 首屏（`loop.py next`）

```
性能目标  带宽 19.1%/70%（下界）  算力 41.9%/75%  达成率 41.9%/70%  尾部 0.9%/10%  → 未达标，还有 1 项
          带宽 19.1% 是**下界** → 只报告，不作收工判据（来源：roofline.gap_evidence.memory（PMC 只计读，不含写））
          算力与达成率同口径（roofline 没给硬件峰值 peak_tf）→ 只按达成率计数，不重复算一项
          尾部开销来自 roofline.gaps（卡片自述 advisory）→ 只显示，不判收工
          roofline 当前结构上限 90 TF（cta_per_cu_bound，实测 89.67 TF）→ 要再上必须**换结构**：降 VGPR …
```

第一行是**给人/agent 一眼看的结论**，后四行只在需要解释时出现（缺什么、为什么不算）。

---

## 5. 判据纪律

1. 推不出来 → `unknown` + 写字缺哪个字段，**不猜**（不拿兜底常数糊过去）；
2. 容差 `TOL` = 0.5pt：噪声内的差距不算未达标，否则门禁在边界上抖动；
3. 阈值只有一份：带宽分档来自 `opt_matrix.bw_ceiling_for_m()`，算力上限来自
   `opt_matrix._COMPUTE_CEILING`，触顶来自 `opt_matrix.at_physical_ceiling()`；
4. 收工门的**唯一出口**是 `perf_targets.gate()` —— `nextstep` 里两处 `stop`
   （⑫ 链齐、③ 队列空收尾）都走它，不许各写一套。

---

## 6. 这套判据在什么情况下会误判（诚实边界）

1. **roofline 本身不准**：`achieved_tf` / `achievable_tf` 是 `derive` 算出来的，
   换形状/换卡/换精度必须重标。数据错 ⇒ 目标错，判据跟着错（这是**唯一输入**）。
2. **`achievable_tf` 的口径很关键**：它必须是「同形状实测可达」。若某张卡把它
   写成了型号标称峰值，`achieved_ratio` 会被系统性低估 → 永远「未达标」→
   agent 被逼着做无收益的改动。**这张卡的 `roofline.json` 里
   `achievable_source: null`，说明来源没有留痕** —— 这是当前最大的风险点。
3. **结构上限与可达上限混用**：本卡 `max_tf_at_current_grid = 90`（当前 grid 的上限），
   而 `achievable_tf = 213.9`（换结构后可达）。目标按后者定，所以「换结构」是
   唯一出路；如果将来有人拿 90 当 `achievable_tf`，判据会退化成「已达标」——
   正是这次失败的反面。
4. **下界当实测**：PMC 只计读，`bw_util` 是下界。本实现因此**不拿它判未达标**；
   代价是「带宽真的不够」这种情况只能靠 `achieved_ratio` 间接发现。
5. **低利用率但已到结构极限的算子**（例如被 occupancy / launch 固定开销压死）：
   判据会持续要求换结构，这对本卡正确；但对「结构已无改动空间、只能换算法族」
   的卡，需要有人判 `P4`，判据本身不会自动放行。
6. **`unknown` 放行**：缺数据的卡会被放过去。这是**故意的**（不锁死流程），
   代价是「缺数据 = 不判」——补数据靠 `analyze`，不靠这个门。

---

## 7. 接口

| 函数 | 作用 |
|---|---|
| `evaluate(card)` | 推 targets/actual/metrics，给 `verdict`（met/short/ceiling/unknown）|
| `gate(card)` | 收工门：`(blocked, why, ev)`；`blocked=True` ⇒ 不许 stop |
| `headline(ev)` / `notes(ev)` | 首屏一行 + 补充解释 |
| `gap_text(ev)` / `brief(ev)` | 「还差多少」/ 「达标 / 触顶 / 不可判定」一句话 |
| `describe(ev)` | 给测试/报告的稳定形状 |

`nextstep` 侧：`perf_targets_state(card)`（只读评估）与
`_perf_gate()` / `_perf_gate_plan()`（收工门与「继续优化」动作）。

---

## 7. 硬件上下文（2026-12-05 新增）

目标的分母必须知道**时钟**。同一天曾出现三个 bf16 峰值：`279`（1.35 GHz 实测）、
由 fp8 560÷2 推的 `280`（被标成 nominal）、业主口径「300 多」——
根因是常数手抄且没记时钟档。

`op-roofline/tools/hw_card.py` 从本机读出硬件卡（`hardware/<arch>-<did>.json`，
**per-host 不入库**），由本机 sclk 换算：

| 层 | 值 | 时钟 | 口径 |
|---|---|---|---|
| nominal（峰值档） | 330.3 TF | 1.6 GHz | derived（依赖 MFMA 标定） |
| 当前 DPM 折算 | 247.7 TF | 1.2 GHz | derived |
| 实测 achievable | 279 TF | 1.35 GHz | achievable（可复跑） |
| 业主口径 | 300+ TF | — | unverified（下界） |

交叉验证：330.3 × 1.35/1.6 = 278.7 ≈ 279（偏差 0.1%）⇒ 三个数自洽，
**差别只在时钟档**。

接线：
- `derive.py` 生成 roofline 时写 `roofline.json.hardware`（v1 只记录）；
- `perf_targets.hardware_context()` 读卡 → `next` 首屏多一行
  「硬件上下文：nominal 330.3 TF@1.6 GHz（当前 DPM 1.2 GHz 折算 247.7 TF）；
  实测 achievable 279 TF@1.35 GHz（达成率口径不变）」；
- **达成率口径不变**：仍用 achievable（本卡 213.9）；nominal 只回答「离硬件上限多远」。

## 8. 退出与验收（同一套判据）

| 环节 | 判据 | 不通过时 |
|---|---|---|
| `claim` | `perf_targets.gate()` | `short` → **FAIL**（**没有 `--allow-short` 例外**，2026-12-05 删除） |
| `next`/`Stop` 钩子 | 同上 + `required_actions` | `short` → **阻断收工**（最多 3 次防自锁），reason 带缺口 + 方向 |
| harness 验收 | 同上（`enforce_perf_target`） | `short` → `status = "no_progress"`，note 写缺口 |

三个环节读的是**同一个** `gate()`，不另写判据。

`next` 给的结构化方向（`detail.required_actions`）：
`implement{tag}` / `language{to}` / `evidence{tools}` / `structure{upgrade_path}` / `perf{why}`。
其中 `structure` 在「已贴当前结构上限（achieved ≥ 95% × ceiling）」时出现，
明确告诉 agent「再调参无效，要换结构（抬 grid/驻留/换语言）」。
