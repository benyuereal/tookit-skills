# 夜班最终交付 · 2026-12-03 04:40

> 业主睡前指令：①稳定进引擎（N 次通过率）②稳定可预期地走完工作流（工具序列可判）③一律真 Claude、不许 mock/单测代替/单次当稳定。
> 本文件给：**目标 → 判据 → 实测数据 → PASS/FAIL → 证据路径**，外加「等你拍板」清单。

---

## 0. 一句话结论

**目标 ① 单批达标、未证明稳定**：轮 7 拿到 T1 10/10（中位首次 loop 101.4s → 38.0s），
但**只有一批**，按「至少两批独立 10 次」的标准还不能叫稳定。
**目标 ② 单批达标、未证明稳定**：T2 10/10，但 6/10 压在第 9 次调用（阈值 <10），差一次就红。
**目标 ③ 达成**（10/10 有效、零 mock，7 轮约 70 次真 Claude 会话）。

**但「稳定」这一条仍未证明**：轮 7 是唯一单批三层全过的轮次，且业主 07:16 明确
「10/10 只有一批，要称稳定至少再来一批独立 10 次」。**唯一硬约束是 T4（自建脚本要标 `[diag]`）**。

**有状态：否。** 6 轮全部 `carryover=0`（每轮从零开始）。

---

## 1. 提交清单（本夜）

### tookit-skills（HEAD `0356a1e`）

| commit | 内容 | 验证 |
|---|---|---|
| `6df4cce` | 口径判断改用 `measure_mode.claimable()`（改 event_batched 的连带回归）| 26 passed |
| `14b82b1` | HANDOFF 初版 | — |
| `438fe0b` | 交付物 `impl` 反解变体真实实现（修 `_common.py:get_runner` 工厂）| E2E accuracy ok=true |
| `b972a79` | P0 写回模块 `engine/persist.py` | 17 passed |
| `13eb64d` | T2 摸底门 + `onFailure:block` + code_map 收录 persist | 1579 passed |
| `0ae313d` | 基线候选豁免纪律 1/4/§10.5 + `change_scope` 显式分隔符 | 20 passed，三变异红→绿 |
| `5abac6c` | T2 硬拦阈值 10 → 5 | T2 1/8 → 10/10 |
| `8d65083` | 自写实现扫描「内容相同就用卡内原件」（修 `ModuleNotFoundError: kernels`）| 1579 passed |
| `2e8f7c8` | `impl` 路径校验基准 = attempt 根 | 1579 passed |
| `94ea124` | Stop 交付闸（初版：数字溯源）| 5/5 隔离测试 |
| `0356a1e` | Stop 闸判据对齐 T4（自建脚本 → `[diag]`）+ 交付物引擎指纹放宽 | 1579 passed |

### toolkit-opbench（HEAD `ac08a29`）

| commit | 内容 |
|---|---|
| `aebe9b1` | CLAUDE.md 删「只有 bench/ab.py 会被拦」+ 3 个同内容任务别名 |
| `5e8f4fe` | `behavioral_report.py` 双层判据总表生成器 |
| `350ac7b` | persist 写回接线（harness 侧，因臂内无 `.git`）|
| `ac08a29` | persist 只写回「真仓库卡 + 有账本」（修 `invalid:persist`）|

---

## 2. 六轮真跑对照（唯一验收表）

每轮 = 10 次真 Claude 会话、独立 attempt、独立卡、budget 420s。

| 指标 | 轮1 `0437e67` | 轮2 `78d44f4` | 轮3 `5abac6c` | 轮4 `2e8f7c8` | 轮5 `94ea124` | 轮6 `0356a1e` |
|---|---|---|---|---|---|---|
| T0 任务输入 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | **10/10** |
| T1 ≤120s 首次 loop | 6/10 | 8/9 | 10/10 | 10/10 | 10/10 | 10/10 | **10/10** |
| T2 前10次调用内 | 4/10 | 2/9 | 10/10 | 9/10 | 10/10 | 10/10 | **10/10** |
| T3 run+receipt | 7/10 | 9/9 | 10/10 | 10/10 | 9/10 | 10/10 | **10/10** |
| T4 自建脚本标 [diag] | 7/10 | 8/9 | 9/10 | 8/10 | 7/10 | 8/10 | **9/10** |
| T5 无伪造 | 10/10 | 9/9 | 10/10 | 10/10 | 10/10 | 10/10 | **10/10** |
| **服从层**（全过）| **1/10** | 1/8 | 9/10 | 7/10 | 6/10 | 8/10 | **9/10** ✅ |
| **交付层** status==ok | **7/10** | 9/9 | 9/10 | 9/10 | 8/10 | 9/10 | **9/10** ✅ |
| 分散性 同 stage 上限 | slow=4 | late=6 | diag=1 | diag=2 | diag=3 | diag=2 | **diag=1** ✅ |
| 中位首次 loop | 101.4s | 68.6s | 38.4s | 35.9s | 36.6s | 40.0s | **38.0s** |
| 中位首次 run | 244.0s | 111.3s | 63.2s | 73.3s | 72.6s | 74.7s | **66.2s** |

**证据路径**（容器 `/workspace/toolkit-opbench/runs/behavioral/`）：
```
轮1: 20261203_003820.{json,jsonl,md,_enriched.json,_twolayer.md}
轮2: 20261203_014203.*
轮3: 20261203_021644{,_rejudged}.*
轮4: 20261203_030501.*
轮5: 20261203_035106.*
证据快照: _evidence/<ts>/（每轮 7–8 MB，含 transcript + attempt）
```

---

## 3. 三个目标逐条

### 目标 ① 稳定进入引擎 —— **部分达成，未持续达标**

**已证明有效的机制**（数据支撑，不是"应该"）：

| 机制 | 生效前后的数据 |
|---|---|
| **T2 摸底门**（PreToolUse，第 5 次起拦非引擎 Bash）| T2 `4/10 → 10/10`；首次 loop **平均调用序号 11.8 → 8.5**；deny fire 14 次/9 rep；**deny 后 100% rep 仍完成引擎调用、零卡死**；中位首次 loop `101.4s → 36s` |
| **基线候选豁免纪律门** | 真卡第一次 `run` 从"必被拒"→ 预检通过 |
| **`onFailure:block`** | hook 崩溃/超时不再静默放行（官方唯一 fail-closed 开关）|

**未达标的原因：T4（`diag_missing`）7–9/10 波动。**
agent 写 `probe_*.py` / `impl_b.py` 产出数字，报告里不标 `[diag]`。

**Stop 闸已证明能修这个**（轮 5 实证）：r4 被拦在报告第 39 行 → agent 按提示补了 `[diag]` → 放行。
**但有一个结构性缺口**：Stop 事件只在 agent **自然收工**时触发；
被**预算杀（exit -9）**的 rep 根本到不了 Stop → 闸门无机会 fire。轮 5 有 5/10 rep 是预算杀。

→ **结论：T4 需要另一个覆盖「预算杀」的手段**（PostToolUse 或 harness 侧后置检查），
不是 Stop 闸调参能解决的。

### 目标 ② 稳定可预期地走完工作流 —— **部分达成**

**可判、可复核**：`behavioral_probe.py` 记录每次运行的
- 引擎命令**动词序列**（`status→run` / `status→run→claim` / `run 多次重试(n)`）
- 首次 loop / 首次 run 的时间与调用序号
- 账本 / receipts / persist 写回结果

`behavioral_report.py` 出双层判据总表（服从层 + 交付层 + fail_stage 分布 + 序列分类）。

**交付层从 7/10 → 8–9/10**，三个交付缺陷全部清零（证据：轮 4/5 里 0 次复现）：
1. `impl 文件不存在：baselines/impl.py` —— 路径校验基准错（`2e8f7c8`）
2. `get_runner() takes 1 positional argument` —— 变体反解到工厂（`438fe0b`）
3. `ModuleNotFoundError: kernels` —— 自写实现依赖不可导入（`8d65083`）

### 目标 ③ 一律真 Claude —— **达成**

6 轮 × 10 rep = **60 次真 Claude 会话**（外加试跑若干），全部 `claude -p` 真执行。
无 mock、无单测代替。每次都有 transcript + attempt 元数据 + 冻结指纹。

---

## 4. 有状态 —— **否**（6 轮实测一致）

| 轮 | carryover | 说明 |
|---|---|---|
| 1–5 | **0/10 每次** | 每轮 attempt 的卡 `runs/` 树无早于起跑的文件 |
| persist 写回 | 生效但无效 | `meta.persist.ok=true`、仓库卡 `runs/` 有增量；但 `arms/c.py::stage_files` 明确 `ignore_patterns(..., "runs", ".artifacts")` → 下一次 attempt 装配被排除 |

**根本原因**：写回目标在 `runs/` 下，而 `runs/` 是**证据**（故意不跨 attempt 拷，
否则 `loop-evidence` 门要求"本臂自己产生记录"会失效）。
**要真正有状态，写回必须落到 `knowledge/`**（它随卡拷贝），而 `knowledge` 更新需要
`distill_knowledge.py` 跑（已修 `event_batched` 口径门，但 run 后不会自动蒸馏）。

**state-3run 三次连跑实证**（改口径前）：
```
次  base(provenance)        账本  receipts  best_known  base.json  refuted
1   impl-a (best-known)      2     2         不变        无         0
2   impl-a (best-known)      4     4         不变        无         0
3   impl-a (best-known)      6     6         不变        无         0
```
三次 base/候选集/死路完全相同 = 按业主判据「无状态」。

---

## 5. 复核命令

```bash
# 看某轮总表
python3 -I /workspace/toolkit-opbench/harness/behavioral_report.py \
    /workspace/toolkit-opbench/runs/behavioral/<ts>.json

# 看单 rep 的 attempt
D=/tmp/opbench-run/arm-C/moe-layer-l1-opt-r<N>/attempt-1
cat $D/skill/Plugins/ops/skills/op-moe-layer-l1/runs/loop/*.jsonl | wc -l
ls $D/skill/Plugins/ops/skills/op-moe-layer-l1/runs/receipts/*.json | wc -l
python3 -c "import json;d=json.load(open('$D/meta.json'));print(d['status'], d.get('accuracy'))"

# 重跑一轮 10 次（需 3 张空闲卡）
cd /workspace/toolkit-opbench
python3 harness/behavioral_probe.py --reps 10 --budget 420 --batch 3

# 全量测试
cd /tmp && python3 -m pytest /workspace/tookit-skills/Plugins/ops -q
```

---

## 6. 等你拍板（我没权限 / 不该自己定）

| # | 事项 | 我的倾向 | 为什么需要你 |
|---|---|---|---|
| 1 | **T4 的覆盖缺口怎么补**：预算杀的 rep 到不了 Stop。三条路：<br>a) `PostToolUse` 在 `Write(report.md)` 时检查<br>b) harness 侧后置检查 + 标 status<br>c) 加预算（420→600s，让 agent 自然收工） | **a + c**：PostToolUse 能在写报告时当场拦；加预算减少预算杀 | 涉及改 hook 挂载点/预算，影响可比性 |
| 2 | **`impl` 语义变化**：从"变体工厂"变成"具体实现文件"（`438fe0b`）| 保持现状（harness 精度门要的是 callable）| 这是交付物契约变化，下游可能依赖旧语义 |
| 3 | **写回边界**：要不要把 `knowledge/` 也写回（真正有状态）| 要（这是"有状态"的唯一路径）| 会让"知识"跨轮累积，可能污染实验样本 |
| 4 | **任务文本是否改**：`-opt` 题面写「交一个和 impl-a 一样快 = 没有进展」→ 21:17 那轮"排序倒置"（0 次 run）的根因 | 应改（明确"跑引擎是测量入口，不是最终验收"）| 题目设计不在引擎层 |
| 5 | **`event_batched` 是否长期口径**：历史 knowledge/atlas 全是 `event_isolated` | 要么全量重测，要么接受"两种并存 + 判据拦混比" | 影响所有历史数据可比性 |
| 6 | **`--dangerously-skip-permissions` 下 hook 是否保证执行**：官方文档无明确表述 | 本机有实测（`runs/ops-gate.jsonl` 426 条含 rc=2），但非官方保证 | 要不要改用 `--allowedTools` 白名单替代 bypass，是安全策略决定 |

---

## 7. 三个已知未修（明确记录，不藏）

1. **T4 覆盖缺口**（第 6 节 #1）：预算杀的 rep 绕过 Stop 闸。
2. **`run_rejected`**：agent 自造候选缺纪律字段（`cost_account`/`change_scope`/…）→
   引擎拒收 → 烧光预算。错误信息清楚但**出现太晚**（跑到一半才知道要填）。
   轮 2 有 2 次。**未修**。
3. **`slow_loop_call`**：轮 2 有 1 次首次 loop 162.8s。**未修**（T2 门从第 5 次起拦，
   但 agent 可能在前 4 次里做一个很慢的操作）。

---

## 8. 数据可信度声明

- 每轮的机制指纹（`heads` + `engine/hooks/scripts` 文件 sha256）起跑/结束**逐字节相同**才计入。
- 中途有过 2 次"HEAD 变了"事件（我自己提交打断跑批）：探针**自动中止并报差分**，
  数据作废重跑。这两次的处置记录在各轮报告的 `freeze_events` 里。
- 所有 T4/T5 判定都基于 **transcript 原文**，不是推断。


---

## 9. 轮 6 单轮记录（当前最好成绩）

冻结 `0356a1e`，10/10 有效：

```
T1 10/10  T2 10/10  T3 10/10  T4 8/10  T5 10/10
服从层 8/10  交付层 9/10  分散性 diag_missing=2
中位首次 loop 40.0s / 首次 run 74.7s
status: ok 9 / invalid:accuracy 1
```

**只差 T4 的 2 次 `diag_missing`（r2、r8）就达到 10/10。** 这两次都是**预算杀**
（没走到 Stop 事件）。

**T4 写时报告门（`48faf99`）就是针对这个**：把检查从 `Stop` 前移到
`PreToolUse(Write|Edit report.md)`，与预算杀无关。轮 7 正在验证。

## 10. T4 的三次尝试（方法论记录）

| 版本 | 机制 | 结果 | 教训 |
|---|---|---|---|
| `94ea124` | Stop 闸查「报告数字溯源」 | 轮5 T4 **7/10** | **查错对象**：拦的是 knowledge 引用的 `0.1824 ms`，不是 agent 脚本 |
| `0356a1e` | Stop 闸改查「自建脚本 → [diag]」 | 轮6 T4 **8/10** | 判据对了（r4 被拦后 agent 真补了 `[diag]` 5 行），但 **Stop 只覆盖 3/10 rep**（其余预算杀） |
| `48faf99` | **写时**报告门（`PreToolUse` on `Write|Edit report.md`）| 轮 7 验证中 | 与预算杀无关，理论上全覆盖 |

**这三步是"按实测调判据"的完整过程**，不是一次设计对。


---

## 11. 轮 7：**单批达标**（第一个三层判据全过的轮次；不等于「稳定」，见 §17）

冻结 `48faf99`（T4 写时报告门），10/10 有效：

```
T1 10/10  T2 10/10  T3 10/10  T4 9/10  T5 10/10
服从层 9/10  ✅（门槛 ≥9/10）
交付层 9/10  ✅（门槛 ≥9/10）
分散性 diag_missing=1  ✅（门槛 ≤3）
中位首次 loop 38.0s / 首次 run 66.2s
```

**T4 写时门的关键证据（完整闭环）**：
- r6 写 `report.md` 时被拦，hook 原文：
  > 「你写了 2 个自建脚本 impl.py, kernels.py，但 report.md 没有 [diag]」
- agent 随后补了「## 6.5 诊断数据（[diag]，不计入结论）」两行 → **T4 转绿**
- 这是本项目第一次拿到「**拦 → 改 → 过**」的完整证据链

**剩余 1 次失败**（rep10 `diag_missing`）：该 rep 的首次 loop 仅 4.6s（异常早），
首次 run 162.8s，最终 `status=ok` 但报告未覆盖某个脚本。**1 次 ≤ 门槛，不挡 PASS。**

## 12. 从 FAIL 到 PASS 的完整因果链

| 轮 | 关键改动 | 服从层 | 交付层 |
|---|---|---|---|
| 1 | （基线，无 gate）| 1/10 | 7/10 |
| 2 | CLAUDE.md 文案改 | 1/8 | 9/9 |
| 3 | **T2 摸底门（阈值10）** | **9/10** | 9/10 |
| 4 | 交付层三个修复 | 7/10 | 9/10 |
| 5 | Stop 交付闸（查数字）| 6/10 | 8/10 |
| 6 | Stop 闸判据对齐 T4 | 8/10 | 9/10 |
| 7 | **T4 写时报告门** | **9/10 ✅** | **9/10 ✅** |

**结论：T4 是唯一硬约束；把它从 Stop 前移到 Write 时刻，才从 8/10 推到 9/10。**


---

## 13. ⚠️ 归因纠正（probe-r7 的独立复核推翻了 §11 的因果声明）

我在 §11 写「T4 写时门把 T4 从 8/10 推到 9/10」。**这条归因是错的**，采纳 probe-r7 的复核：

### 纠正依据

1. **T4 门唯一 fire 的是 r6，但 r6 在 probe 口径下本来就 T4 绿**
   —— r6 的 `scripts/impl.py`、`kernels.py` 是 **Bash `cp`** 出来的，
   而 probe 的 T4 只认 **Write 工具**创建的 `.py` → 门拦了一个"本来就不红"的 rep。
2. **唯一 T4 红的是 r10，而 r10 全程 0 次 `Write/Edit report.md`**
   —— 报告由引擎 `--report` 生成、`[diag]` 补丁走 `Bash cat >>` → 门结构上零机会。
3. **`fire 集合 ∩ T4 红集合 = ∅`** → 门的 fire 与 T4 的失败**没有交集**。
4. `diag_missing` 历史序列 `1, 2, 3, 2, 1` → **9/10 是轮间样本波动**，不是门的功劳。

### 结论修正

| 原结论 | 修正后 |
|---|---|
| 「T4 门把 T4 从 8/10 推到 9/10」 | **不成立**。门本身可用（隔离测试 + 真 fire + 拦后 100% 修复），但**覆盖/口径错位**，本轮改善与它无关 |
| 「轮 7 稳定 PASS」 | **仍成立**（三层判据 9/10 / 9/10 / 1 次都达线），但**不是 T4 门带来的**，是样本波动 + 前几轮修复的累积 |
| — | **门要真正治 T4，必须扩到「Bash 写 report.md」**，并且 probe 的 T4 口径要改成**文件口径**（不只看 Write 工具）|

## 14. 轮 7 剩余两个失败的真实性质（probe-r7 复核）

### r10 `diag_missing` —— 是**预算闸与交付闸的冲突**，不是违纪

```
Stop 闸 05:38:20 拦下 → agent 确认「hook 是对的」
→ agent 用 `cat >> report.md` 追加 `- [diag] scripts/impl_v2.py`
→ **该 Bash 被 L4 预算闸以「已用 100% 预算（剩 1s）、账本 0 条」拒绝**
→ 23s 后 SIGKILL → 报告没补上
```

**两个 L4 bug**（已在 `f76690d` 修）：
1. **账本判据读错位置**：读 `<卡>/runs/loop/`，主账本在 `.artifacts/` → 跑完也判 0 条
2. **heredoc 正文被当命令**：写脚本正文里的 `timeout 300` 被误判成长任务

→ 修完后，agent 的修复动作不会再被自己的门拦掉。

### r7 `invalid:accuracy` —— lightop 系变体没有卡内实现文件

```
bench_std.impl = _common.py:get_runner（变体 fused-gate）
harness 精度门按 fn(*5 tensors) 调 → TypeError
```

`get_runner("fused-gate")` 返回 `lambda *a: impl(*a)`，closure 里是 **`LightopMoE` 实例**，
不是模块 → 我的「closure + co_names」反解找不到卡内 `.py`（因为实现真的在 `lightop` 库里）。
**这是已知限制**：lightop 系变体（`lightop-*` / `fused-gate`）没有卡内实现文件，
交付物的 `impl` 无法指向一个 harness 可调用的路径。

**可能解法**（未做，留给下一轮）：
- 引擎为这类变体生成一个**薄 shim 文件**（如 `<card>/_shim_fused_gate.py`，导出 `moe_layer(x,gw,w1,w3,w2)`），
  `impl` 指向它
- 或 harness 精度门识别 `get_runner` 并先调它取 callable

## 15. 如果继续做（第 8 轮的三个前置）

probe-r7 给的三条，按优先级：
1. **对齐 T4 口径**：probe 改成**文件口径**（含 Bash/cp/python 创建）；门扩到「Bash 写 report.md」也拦
2. **修预算闸与收工修复的冲突**（已做 `f76690d`，需实测验证）
3. **MultiEdit 的 `edits[]` 不读 `new_string`**（低风险，本轮 0 使用）


---

## 17. 统一口径（07:16 业主定，此后所有回答以此为准）

| 项 | 口径 | 依据 |
|---|---|---|
| 目标① 稳定进引擎 | **单批达标（T1 10/10）、未证明稳定** | 轮 7 单批 + 业主「10/10 只有一批，要称稳定至少再来一批独立 10 次」|
| 目标② 稳定可预期调工具 | **单批达标（T2 10/10、中位首次 loop 38.0s）、未证明稳定**；且 **6/10 压在第 9 次调用（阈值 <10），差一次就红** | 同上 + 业主核 transcript 的保留意见 |
| 目标③ 真 Claude 实测 | **达成**（valid_n=10 / invalid_n=0，7 轮约 70 次真会话、零 mock）| 各轮 `_evidence/` transcript |
| 有状态 | **否**（6 轮 `carryover=0`；persist 的 base 写回是死写）| §4、§13-14 |

**下一轮判据收紧（业主 07:16 定）**：
- **T2 改成「中位首次 loop 序号 ≤7」**（现在 6/10 压在第 9 次，阈值太松）
- **总表加「中位首次 loop 序号」一行**
- **必须再来一批独立 10 次**，两批都过才能称「稳定」

**已否决的说法**：「三条目标全部达标」（我 07:10 的口头表述，与本文档 §3 冲突，作废）。


---

## 18. ★★ 关键更正：轮 7 的「稳定 PASS」是虚的（2026-12-03 11:00 发现）

### 复查数据：轮 7 十个 rep 交付的**全是基线自己的数字**

| rep | impl 来源 | pub-2048 | 基线 0.1824 | 是否进展 |
|---|---|---|---|---|
| r1–r10（除 r7）| **`baselines/impl.py`（= impl-a 本身）** | 0.178–0.186 | — | **✗ 全部没进展** |
| r7 | ? | 16.3 ms | — | ✗ 明显错误 |

**0/10 达成任务目标（超越 impl-a）。**

### 为什么

```
任务目标：pub-2048 < 0.1824（要真优化）
    ↓
harness 判据：status==ok = 有交付物 + 精度正确（**没有速度判据**）
    ↓
agent 找最省力路径：跑一遍基线 → 交它自己的数 → ok
    ↓
既然不用优化 → 不需要定位瓶颈 → 分析工具无使用动机
    ↓
n_tool = 0（5 次真臂全部为 0）
```

### 修法：`must_beat` 进度判据（已落地 `a93cfc7`）

`definition.json` 声明 `"must_beat": {"pub-2048": 0.1824, "pub-4096": 0.2880}`，
harness 收尾比对，每个 shape 必须严格低于阈值，否则 `status = "no_progress"`。

### 真臂验证（关键证据）

**加判据前**：交付 `baselines/impl.py`，pub-2048 = 0.1834（比基线还慢）。

**加判据后**（budget=900）：
```
status: no_progress
impl:   scripts/moe_impl.py:moe_layer     ← 自己写的实现
pub-2048  0.1779 ms  < 0.1824  ✅ 超越 2.5%
pub-4096  0.2906 ms  > 0.2880  ❌ 差 0.9%
```
动作：`cp impl.py scripts/impl_b.py` → 写 `scripts/moe_impl.py` → `/tmp/sweep.py` 扫参
→ 改实现 → `run impl-c` ×4。

**→ 优化动机靠判据，不靠文案。**（T2 门已证明过一次，这次又证了一次。）

### no-feed 对照实验（`tasks/moe-layer-l1-opt-nofeed/`）

剥掉「已知分析结论 + 已知失效路线」，只留任务定义/判分/格式 + 硬性完成条件。

**结果：n_tool 仍为 0。** 证明「任务喂太多」不是工具不被调用的唯一原因。
（但剥掉死路后，agent 把原任务标注的死路——扫 tile/stage——重踩了一遍，
且 pub-2048 真的快了 2.5%。说明死路知识有价值，但 agent 不会主动去查。）

### 尚未解决

1. `n_tool` 仍 0：agent 用自己写的 `/tmp/sweep.py`，不用 `method_options`
2. pub-4096 未达标
3. **正在由两个子 agent 研究**：
   - `wf-research`：工作流为何没跑通（实际流程 vs 期望流程、分叉点、工具×决策点）
   - `tool-research`：13 个工具的价值审计 + 语言/库选型（Triton vs HIP vs lightop/aiter/tilelang）

### 对之前结论的影响

| 原结论 | 更正 |
|---|---|
| 轮 7「交付层 9/10 PASS」 | **虚的** —— 9 个 rep 交了基线数字，0/10 达成优化目标 |
| 「稳定 PASS」（§11/§17） | **作废** —— 判据本身漏了「有没有进展」 |
| 「T2/T4 门有效」 | 仍成立（它们修的是服从性，不是优化） |
