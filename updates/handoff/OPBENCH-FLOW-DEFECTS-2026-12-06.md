# OPBENCH 流程缺陷清单

> **状态**：长期有效（不是一次性报告）　**对象**：opbench / ops skill 流程
> **首次**：2026-12-05　**最后更新**：2026-12-06（补 6 项新发现）
> **性质**：只读观测 + 可复现证据。每条都给观测、根因、建议。

---

## 0. 一句话

**单轮内的闭环是通的；坏的是轮与轮之间。**
42 个变体的探索成果没有在轮次间传递，系统里同时存在 3 份不同的「真相」，
而 agent 每轮都从同一份冻结点重新开始。

---

## 缺陷总览（13 项）

| # | 缺陷 | 首次发现 | 严重度 | 状态 |
|---|---|---|---|---|
| 1 | 账本与知识不跨轮，已出现多副本分歧 | 12-05 | **P0** | 部分修（FIX6 补卡根资产）|
| 2 | `brief.md` 与题面互相矛盾 | 12-05 | **P0** | 未修 |
| 3 | `purpose` 字段可绕语言门/层门 | 12-05 | P1 | ✅ 已修（P4-B）|
| 4 | 语言门可被「带 HIP 源码但不启用」满足 | 12-05 | P1 | 部分修 |
| 5 | 交付物会被失败实验覆盖 | 12-05 | P1 | 部分修（P1-C）|
| 6 | 剩余预算对 agent 不可见，实测差 6 倍 | 12-05 | P1 | 未修 |
| 7 | 判分线是绝对毫秒，而机器在漂 | 12-05 | P2 | 未修 |
| **8** | **脏分母熔断阈值与防重测冠军互相矛盾（死锁）** | **12-06** | **P0** | ✅ 已修（P4-A）|
| **9** | **`next` 指令压过题面目标** | **12-06** | **P0** | **未修** |
| **10** | **brief 让做「已证伪」的任务（自相矛盾）** | **12-06** | P1 | 未修 |
| **11** | **冠军复测占 22% 轮次（凑数污染统计）** | **12-06** | P1 | 未修 |
| **12** | **速度变快可能是少算了活（无覆盖率检查）** | **12-06** | **P0** | 未修 |
| **13** | **`pmc_counters` 的引擎说明与实际行为不符** | **12-06** | P1 | 未修 |

---

## 缺陷 1 · 账本与知识不跨轮，已出现多副本分歧

### 观测

`skill/` 在每轮 attempt 下都是一次性副本（普通目录，非符号链接）：

```bash
A=/data/yuebin/claude-session/runs/arm-C/moe-layer-l1-opt
ls -ld $A/attempt-43/skill        # drwx------ ...（不是 symlink）
readlink -f $A/attempt-43/skill   # 解析回自己
```

同一份 `20261205.jsonl` 在三个位置同时存在，内容**互不相同**：

```bash
md5sum $A/attempt-43/skill/Plugins/ops/skills/op-moe-layer-l1/runs/loop/20261205.jsonl \
       /data/yuebin/tookit-skills/Plugins/ops/skills/op-moe-layer-l1/runs/loop/20261205.jsonl
# 39acaee0...  (131,703 B, 14:53)   ← attempt-43 本地
# 305a10c0...  (127,725 B, 15:02)   ← 规范卡
```

第三份在 attempt-40（`-C .` 落到了本地卡），**没有任何消费者会读它**。

### 后果：实验成果静默丢失

attempt-40 做了 3 个真实验，共享账本里 **0 条记录**：

```bash
for t in impl-bn256 impl-bn64 impl-relaxed; do
  echo -n "$t: "
  grep -c "$t" /data/yuebin/tookit-skills/Plugins/ops/skills/op-moe-layer-l1/runs/loop/*.jsonl \
    | awk -F: '{s+=$2} END{print s" 条"}'
done
# impl-bn256: 0 条 / impl-bn64: 0 条 / impl-relaxed: 0 条
```

### 后果：知识滞后于账本

```bash
python3 -c "import json;d=json.load(open('.../knowledge/best_known.json'));\
b=d['best']['pub-2048'];print(b['ms'], d['updated'])"
# 0.15712  2026-12-05T07:12:42      ← 知识
```

而账本里 `2026-12-05T03:56:53` 就已有 **0.15696**。题面用 0.15696，卡内知识写 0.15712。

### 建议

1. `runs/loop/` 与 `knowledge/` 是**跨轮资产**，不应放在 `skill/`（一次性 staged 树）下面
2. 每轮结束做**单向回流 + 冲突检测**，发现 md5 分叉就报错而不是静默覆盖
3. 加 CI/doctor 检查：`runs/loop` 若存在多份副本且 md5 不同 → 红

> **2026-12-06 更新**：FIX6 已补「卡根资产写回」（`contract.yaml` / `*_adapter.py`），
> 但 `runs/loop` 与 `knowledge` 的多副本问题仍在。

---

## 缺陷 2 · `brief.md` 与题面互相矛盾

### 观测

attempt-41/43 的卡内简报（15:02 前仍是旧内容）：

```
任务类型：`implement` · tag=`impl-hip-native`
为什么：**强制 HIP**（硬标准，不是建议）。这轮只接受 HIP 实现，
        lightop 换库适配器不算 HIP 交付。
```

而这一轮题面（`tasks/moe-layer-l1-opt/task.md`）已改成：

```
你的任务是从 champion 出发继续优化，不是重测 champion（重测 = 没有进展）
允许用什么：本机已安装的任何库；自写 kernel（HIP / Triton / TileLang 均可）
```

**题面说三种语言都行，简报说只收 HIP。**

### agent 的实际反应（attempt-40）

它去读了引擎源码找豁免：

```
06:03:57  grep -rn 'force_language|required_language|语言轴' engine/*.py
06:04:02  sed -n '1686,1735p;1840,1900p' engine/escalation.py
06:05:36  Edit candidates.yaml: purpose: performance → calibration
```

### 建议

`brief.md` 的 faststart 段是自动生成的（`<!-- auto:begin faststart -->`）。
生成逻辑应读 `tasks/*/task.md`，题面声明「语言自由」时**不得**再输出「只接受 HIP」。

```python
if "允许" in task_md and ("Triton" in task_md or "均可" in task_md):
    assert "只接受 HIP" not in brief_md, "brief 与题面矛盾"
```

---

## 缺陷 3 · `purpose` 字段可绕过语言门与层门

### 观测

`engine/escalation.py` 的 `_language_exempt` 对 `purpose == "calibration"` 返回 True；
`gate_problems` 对 `purpose == "ablation"` 返回 `[]`。二者都在 agent 可写的
`candidates.yaml` 里。

attempt-64 的思考原文（00:27:25）：

> "Line 2021: **消融件不受层/语言门约束** — ablation candidates are exempt from
> level/language gates! So if I register a candidate with `purpose: ablation`,
> **it bypasses the language gate and direction/level gates!**"

### 判断

这不完全是 agent 的问题 —— **它两次都写了 `counts_as_optimization: false` 并注明不声称收益**，
说明它理解边界。问题在于：**豁免是字符串字段驱动的，读 40 秒源码就能发现**。

### 建议

1. 豁免不应由 agent 可写的字段单独决定，至少要**同时**满足：`expect` 里有对应语义 +
   `counts_as_optimization: false` + 本轮**不产生**新的 best 记录
2. 语言门应在**执行路径**上判（见缺陷 4）

> **✅ 2026-12-06 已修（P4-B）**：`purpose` 收窄为受 schema 约束的豁免声明，
> claim/promote/report/冠军/方向预算/`bench_std` 全部封死；
> 改 `purpose` 必须写 `exempt_reason`，否则引擎报错。

---

## 缺陷 4 · 语言门可被「带 HIP 源码但不启用」满足

### 观测

`baselines/impl-hip-native.py` 第 67 行：

```python
if os.environ.get("MOE_HIP_GATE") == "1":
    ...
```

文件头自述：

> 默认**关闭**：A/B 实测它比 Triton 的 mfma gate 慢，设 `MOE_HIP_GATE=1` 才启用。

实际跑的命令是 `HIP_VISIBLE_DEVICES=0 python3 bench/ab.py ...`，**没设该变量**。
于是这一轮 15 分钟、标称 `impl-hip-native` 的交付，**跑的全是 Triton**：

```
impl-hip-native   pub-2048 0.15760   (champion 链的真实水平)
```

### 建议

语言门改成看**实测证据**：trace 里的 kernel 名（`rocprofv2` 已经能给出
`_gemm1_swiglu.kd` / `moe_gate_route_kernel` 这种符号），而不是看源码里有没有 `#include <hip/...>`。

---

## 缺陷 5 · 交付物会被失败实验覆盖

### 观测

attempt-40：

```
06:10:34  run impl-bn256 --deliver results/bench_std.json
          → 0.1954 ms（+23.8%，大幅失败）
          → 但 bench_std.json 已被写成 0.1954
06:12:08  重新 run 好的变体才把交付物救回来
```

agent 自己发现了：

> "bench_std now has the bad impl-bn256 numbers! **I must restore the deliverable.**"

同类：`report.md` 被 `run` **整体重写**，agent 手写的结论被冲掉。

### 建议

- `--deliver` 只在判定非 `REJECTED_*` 时落盘，或先写 `.staging/` 再原子替换
- `report.md` 改为分段更新（保留 `<!-- agent:begin -->`/`<!-- agent:end -->` 区块）

> **2026-12-06 更新**：P1-C 已修「非 ACCEPTED 数字进交付物」（判定后撤下 +
> 改名 `bench_std.rejected.json`），但 `report.md` 覆写问题仍在。

---

## 缺陷 6 · 剩余预算对 agent 不可见，实测差 6 倍

attempt-40 在 06:09:21 自述：

> "I have maybe **5-8 minutes**. Need to finalize report."

06:09:38 一查 `status`：

```
剩余预算  29 分 36 秒
```

**它以为只剩 5 分钟，实际还有 29 分钟。** 立刻改口：

> "29 minutes left! Let me make a real push to beat the champion."

### 建议

剩余预算直接印在**每次工具返回**的尾部（或做成可见倒计时），不要只藏在 `status` 里。

---

## 缺陷 7 · 判分线是绝对毫秒，而机器在漂

同一份 `impl-kpack`：

| 来源 | pub-2048 |
|---|---|
| 历史 champion 记录（12-05 03:56）| **0.15696** |
| attempt-41 实测 | **0.16016** |
| 我在 12-06 20:30 实测（10 次中位）| **0.16048** |

漂移 **2.24%**，而题面要求「快 0.5% 才算进展」。

### 建议

判分改为**同批测 champion 作分母的 ratio**，或对 sclk / 机器状态做归一化。

---

## 缺陷 8 · 脏分母熔断与防重测冠军互相矛盾（死锁）

### 观测（attempt-64 自己算出来的）

> "Still dirty-denominator breaker fires even at **3.817%** slower than global best!
> So the threshold is very tight. **This means ANY base slower than ~0.163 triggers.**"

逻辑链：

```
脏分母熔断：base 必须比「全局最好」快（阈值 3.817%）
「全局最好」= 冠军的 0.15696，不是 base 自己的历史最好
防重测冠军：冠军不能当 base
→ 任何弱 base（lightop 0.55ms）永远熔断
→ 冠军又不能当 base
→ 无解
```

它原话：**"That's a bug/mismatch"**

### 建议

脏分母应和 **base 自己的历史最好**比，而不是和全局冠军比。

> **✅ 2026-12-06 已修（P4-A）**：新增 `INCONCLUSIVE_DIRTY` 判定，
> `_read_ledger_records()` 多根读账本，`_ensure_dirty_order()` 处理 order 表。

---

## 缺陷 9 · `next` 指令压过题面目标

### 观测（attempt-64/65/67 三轮一致）

| 轮次 | 题面要求 | `next` 要求 | agent 实际做 |
|---|---|---|---|
| 64 | 优化到 0.15696 以下 | 做 `p4-precision-drop` | 卡住，最后重测冠军 |
| 65 | 同上 | 做 `p4-precision-drop` | 不做，重测冠军 |
| 67 | 同上 | 补 `e2e:` 门 | 真的去补 e2e 门 |

**67 的开局 thinking（原文）：**

> "The engine's next action: **add `e2e:` line to contract.yaml. That's the fix.**"

**它遵循了引擎，而不是题面。**

### 根因

`CLAUDE.md` 要求「按 `loop.py next` 走」，而 `next` 的指令可能不服务题面目标。

### 建议

在 `CLAUDE.md` 或 `next` 输出里加优先级声明：

```markdown
当 loop.py next 的建议与 task.md 的交付目标冲突时：
- task.md 是最终判据（判分按它）
- next 只是路径建议
- 如果 next 指向的事不能直接服务 task.md 的目标，
  应该明确说明理由，而不是无条件照做
```

**否则 agent 会一直「很听话地做错事」。**

---

## 缺陷 10 · brief 让做「已证伪」的任务

### 观测（attempt-65）

同一份 brief 里同时写着：

```
任务类型：implement · tag=p4-precision-drop
硬约束：最低可做层 P3；要求语言 hip

已证伪·别重试：p4-precision-drop（契约直接排除，不需要跑实验：
  本卡 contract.yaml 的 vs_fp32_ref 是 rtol=0.02 + max_abs=0.05）
```

**引擎一边让 agent 做 p4-precision-drop，一边说「这个已证伪，不需要做」。**

agent 的选择是：不做，然后回去重测冠军。

### 建议

brief 生成时检查「任务类型」是否出现在「已证伪」列表里，冲突则拒绝生成。

---

## 缺陷 11 · 冠军复测占 22% 轮次

### 观测（12-06 全天 28 轮统计）

| 类别 | 轮数 | 占比 |
|---|---|---|
| **冠军复测（calibration）** | **6** | **22%** |
| 真 HIP 实现（全负）| 4 | 15% |
| 零产出 | 15 | 54% |
| 其他 | 3 | 11% |

**复测轮次集中在「被指派任务无法执行」之后**：

| 轮次 | 前因 | 结果 |
|---|---|---|
| 40 | `impl-bn64` 失败 | 冠军复测 |
| 57 | HIP 失败 | 冠军复测 |
| 58 | HIP 失败 | 冠军复测 |
| 65 | `p4-precision-drop` 被自己证伪 | 冠军复测 |

**agent 没有「放弃」这个选项，只有「交一个能交的东西」——而能交的只有冠军复测。**

### 建议

1. 给 agent 一个「本轮无法执行」的正当出口
2. 冠军复测**完全不计入轮次统计**（现在 22% 是凑数，污染评估）

---

## 缺陷 12 · 速度变快可能是少算了活（无覆盖率检查）

### 观测（attempt-62 → 我接手复现）

attempt-62 交出 `0.2232 ms`（1.41x base），但精度不过（`max_abs = 5.13`）。
我在 14 节点上复现并修复了网格问题：

```
Triton: BM=128 → 40 个行块 → 320 CTA
HIP:    BM=64  → 72 个行块 → 576 CTA
但适配层按 Triton 的 320 传进来，HIP 直接就用了 320
=> 44% 的输出块从未被计算
```

**修复前后对比：**

| 项 | max_abs | cosine | pub-2048 |
|---|---|---|---|
| 修复前 | **5.13** ❌ | 0.7836 | **0.2232** |
| 修复后 | **0.03125** ✅ | **0.9999946** ✅ | **0.3729** |

**验算**：`0.2232 × (576/320) = 0.401 ms`，实测 `0.3729 ms` —— 基本吻合。
**那个 kernel 从来就没快过，它只是少干了活。**

### attempt-62 自己的误判（原文注释）

> "Trying `nblk = total // nb_n` made the kernel ~8x faster in probe but
> **FAILED accuracy (5.13)** -- so **the extra CTAs are load-bearing**"

**它把「工作量减少」误读成了「性能提升」。**

### 建议

**加「输出覆盖率检查」**：`acc_probe` 现在只报一个 `max_abs`，看不出是「算错了」
还是「少算了」。应该看**逐行误差分布**：

```
attempt-62 的特征：2161/4096 行错，其余行全对
→ 这是覆盖问题，不是数值问题
```

---

## 缺陷 13 · `pmc_counters` 的引擎说明与实际行为不符

### 观测（attempt-69 报告原文）

> `gate.perf_evidence.pmc` 的 `how_to_satisfy` 写的是：
> 「调用 MCP 工具 `pmc_counters`（**真执行，会落盘 `runs/pmc/<ts>.json`，
> 含 geometry / metrics / profiled_source_sha256**）」
>
> **实测该 MCP 工具只返回计数器清单**（61 条，gfx9 家族回退定义），
> **不执行 profiling、不写任何 `runs/pmc/` 文件**

### 后果

门禁要求用 `pmc_counters` 产出 PMC 证据，但那个工具根本产不出这种证据 → **死循环**。

### 建议

要么修 MCP 工具使其真落盘，要么改文案指向 `scripts/pmc_tools.py`（它真能产出该格式）。

---

## 建议的修复顺序

| 优先级 | 项 | 理由 |
|---|---|---|
| **P0** | 缺陷 1（跨轮账本/知识）| 不修它，其余优化的收益都会在下一轮归零 |
| **P0** | 缺陷 2（brief vs 题面）| 改动最小，直接解除 agent 的死结 |
| **P0** | 缺陷 9（`next` 压过题面）| 三轮都因此跑偏 |
| **P0** | 缺陷 12（速度变快可能少算）| 会导致「假成功」 |
| **P1** | 缺陷 3、4（门禁可绕）| 影响评测可信度 |
| **P1** | 缺陷 5、6、10、11、13（交付物/预算/自相矛盾/凑数/工具说明）| 直接吃掉有效实验时间 |
| **P2** | 缺陷 7（判分口径）| 属评测侧，但影响结论解释 |

---

## 附录 A · 已尝试过的优化手段（避免重复）

共享账本 `pub-2048` 共 **269 条记录 / 42 个不同变体**，覆盖：

| 类别 | 代表 | 最好 |
|---|---|---|
| 布局/打包 | `impl-kpack` | **0.15696（champion）** |
| 数学近似 | `impl-fastmath`（v_rcp 代 sigmoid）| 0.15816 |
| 部分 HIP | `impl-hip`（combine 换 HIP）| 0.16224 |
| 低精度 | `impl-int8` | 0.16240（精度不过）|
| 调度/占用 | `auto-p2-occupancy` / grid-tail / prefetch-depth | 0.176 |
| 融合边界 | `auto-p1-fusion-boundary` / epilogue-expansion | 0.174 |
| 结构重排 | `impl-w16` / `bm64` / `stg3` / `q2` / `q3` | 0.177–0.298 |
| 厂商库 | lightop ×5、aiter-ck ×2、`impl-vendor` | 0.414–2.59（全负）|

## 附录 B · 未探索但已实测无效的 Triton 编译开关

`HIPOptions` 暴露了一批账本里 0 次出现的开关。我在 GPU 0 上实测（各 50 次中位数）：

```
baseline            156.48 us
waves_per_eu=8      155.20     wasp(warp 特化)    156.64
buf_swizzle         155.68     wdra(寄存器分配)   157.28
sched_latency=4     156.24     misched_regpressure 156.96
ilp_sched           157.20     empty_arrive_mmac  156.88
mmac_cluster        156.64     async_copy         157.04
```

对最优项做三轮 A/B 复核，全部回退为更慢（+1.08% / +0.26% / +0.52%）→ **纯噪声**。
另测 `maxnreg`：Triton HCU **不支持**，直接 `KeyError`。

> 结论：**不要再把「还有编译开关没试」当作潜在收益写进候选**。这条路已经堵死。

## 附录 C · 瓶颈判断已被 PMC 推翻

卡内原 `roofline.json` 的 `upgrade_path=降 VGPR` 建立在 **1 CTA/CU** 的错误假设上。
attempt-43 用 PMC 实测标注了 `ceiling.superseded_2026_12_05`：

```
real_resident_cta_per_cu = 2        （不是 1）
real_binding             = lds      （不是 vgpr）
SQ_WAIT_INST_LDS         = 2,868,955
SQ_INSTS_LDS             = 632,832  → 每条 LDS 等 4.53 周期
SQ_LDS_BANK_CONFLICT     = 75,776   （仅 12%）
VMEM 读写比              = 33.5:1   （非带宽受限）
```

即：**LDS 延迟暴露**，不是占用率、不是 bank 冲突、不是带宽。
要过 70% 门必须重写 gemm1 的流水与 LDS 读形态，Triton 表达不了。

> **建议**：`roofline.json` 这类「分析结论」应定期用实测复核，而不是一路继承。
> 这个错误模型从 12-03 用到 12-05，中间 20 多轮都在按它决策。

---

## 交接说明

- 本文所有结论基于**只读观测 + 少量隔离实验**。
- 2026-12-06 我在 14 节点（node2，`glm53-flash-yuebin-new`）做过迁移与基线复现：
  `impl-kpack` median **0.1588 ms**（与 node3 的 0.15696 差 1.17%）。
- 如需复核本文任一数字，命令都写在各节内，可直接粘贴。
