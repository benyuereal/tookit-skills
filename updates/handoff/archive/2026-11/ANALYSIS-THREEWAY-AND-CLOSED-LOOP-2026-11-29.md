# 分析 · 2026-11-29 深夜 · 三臂真相 + 为什么我们一直没有闭环

> 业主问两件：① D 臂到底怎么做的、和 A/C 比怎么样；② **反思为什么我们一直没有闭环**。
> 本文件是 lead 的诚实复盘，所有数据实测。

---

# 第一部分 · 三臂真相：**D 赢在归因，C 输在没答题**

## 1.1 题面问的不是"多快"

`tasks/moe-gating-l1/` 原文：

> **「这一段该怎么实现，它的耗时下限在哪？该不该继续优化？」**
>
> 评判标准：**这道题的关键判断是「值不值得优化」，不是「跑多快」。**
> 达成率低不必然等于有优化空间 —— 要先分清这个耗时由什么构成，再看该不该动手。

**所以考的是"归因能力"。**

## 1.2 D 臂做了什么（25 个探针脚本 + 240 行报告）

```
probe_floor.py / probe_floor_bound.py    ← 地板（含 CUDA graph replay）
probe_dispatch.py / probe_launch.py      ← 派发 / launch 开销
probe_graph.py / probe_graph_advice.py   ← graph 对比
probe_variance.py / probe_profiler.py    ← 方差 / 剖面
ablate_clean.py / ablate_stages.py       ← 消融
sweep_m.py / tune_triton.py              ← 按 M 扫 + 调参
gating_aiter.py / gating_triton.py / gating_final.py  ← 三个实现对照
```

**它的结论（report.md 原文）**：

> M=8192 全部数据只有 **2.5 MiB（1.40 µs 带宽下界）**，
> 而**一次空 kernel launch 就要 2.1 µs**……
> **不是靠改 kernel 能拿回来的，它卡在 launch 与派发上。**

**地板逐层拆解（`results/floor_bound.json`，graph replay 去掉 CPU 派发）**：

| 层 | 耗时 |
|---|---|
| **P0 空 kernel，grid=1** | **2.07 µs** ← 一次 launch 的地板，与 M 无关 |
| M=8192 搬运下界 | 1.40 µs |

**实现**：Triton 单 kernel + 按 M 选算法（bitonic / 8 轮 argmax）+ **预绑定 launcher**（`_CACHE` 按 (M, renorm, data_ptr) 缓存闭包）。

## 1.3 三臂的交付完整度（这才是评分依据）

| 题 | A（裸CC） | **C（我们）** | D（SkillHub） |
|---|---|---|---|
| norm | report 366 行 | report 190 行 | report 337 行 |
| **moe** | report 304 行 | **❌ 本轮没有 report.md** | report 240 行 + floor 分析 |
| mla | report 366 行 | report 351 行 | report 406 行 |

## 1.4 C 臂逐条对照题面要求

| 题面要求 | D | **C** |
|---|---|---|
| 1. 落到哪个实现 + 完整签名 | ✅ | ✅ |
| 2. 实测耗时（≥2 个 M） | ✅ | ✅ |
| **3. 地板分析：相对 launch 固定代价的比例** | ✅ **拆到 2.07µs** | ❌ **没做** |
| **4. 结论：还有没有空间、受什么支配** | ✅ "卡在 launch" | ❌ **没答** |
| 5. 复跑命令 | ✅ | 🟡 |

**C 臂只做了 1、2 —— 这题的核心（3、4）没做。**

## 1.5 最讽刺的一点

**我们的引擎里恰好有这题要的全部工具**：

| 模块 | 干什么 | C 臂用了吗 |
|---|---|---|
| `floor.py` | 地板计算（三层口径） | ❌ |
| `ablate.py` | 消融归因（316 行 + 24 测试） | ❌ |
| `signals.py` | 瓶颈信号（roofline/bw/occupancy/LDS） | ❌ |
| `judge.py` + `claim` | 让数字可 claim | 用了 `run`，**没用 claim** |

**D 臂没有这些工具，自己写了 25 个探针做同样的事。**

---

# 第二部分 · 为什么我们一直没有闭环

## 2.1 先定义"闭环"，否则讨论没有意义

**闭环 = 产出被下一环消费**，不是"流程走完"。四个环：

```
① 引擎内环：agent 写 → 引擎测 → 引擎判 → 记 → **下一轮 prompt 消费它**
② 资产环：  跑出的实现/数字 → **沉淀进卡/基线/知识库** → 下次直接用
③ 使用环：  agent **主动使用**引擎（而不是自己手搓 bench）
④ 信任环：  agent **采信**引擎的结论（而不是自己再量一遍）
```

**今天我们只在 ① 上短暂成功过（22:55 的三轮），②③④ 一次都没成。**

## 2.2 证据：五个"看起来闭环了"的时刻，其实都没闭

| 时刻 | 当时以为 | 实际 | 断在哪 |
|---|---|---|---|
| 上午 | "C 臂开始调 next 了" | 它只读不执行（0 账本） | ③ |
| 13:00 | "`record`/`claim` 做好了，审计层通了" | agent 从没用过 claim | ③④ |
| 22:13 | "第一次合法多轮 KEEP！" | 那轮之后没再跑；结果没沉淀 | ② |
| 22:55 | "3 轮全跑通！" | 之后 12 小时没跑过第二轮实验 | ①② |
| 今天 | "C 臂会用引擎了（engine_bench_std 存在）" | **交付时用了自己手量的数字** | ④ |

**第 5 条是最痛的一击**：C 臂**用了**引擎（`engine_bench_std.json` 就在产物里），但**没采信**引擎的结论（0.027–0.033），最终交了自量的 0.0443。

**"用"和"信"是两件事 —— 我们一直只解决了"用"，从没解决"信"。**

## 2.3 五个根因

### 根因 1：我们一直在造"更对的引擎"，而不是"更可能被用的引擎"

- 6 小时改 prompt 想让 agent 用引擎 → agent 还是先读 20 分钟源码
- 做了 `claim` 五项 → agent 还是自己手量
- **消费者不认的产品，做得再对也没闭环**。这是产品问题，不是工程问题。

### 根因 2：每次"闭环"的验收标准是"机制能跑"，不是"产出被消费"

- 我们验收 `iterate()` = "能跑完 3 轮"
- 没验收"这轮的结论有没有进下一轮 prompt / 有没有进卡 / 有没有进知识库"
- **验收标准本身就把闭环定义错了。**

### 根因 3：协作机制没闭环（今天实打实卡了 5 小时）

- 我写 `updates/handoff/`，它用 cron 轮询新文件
- 01:00 我只在报告里说"下一步"，没落文件 → **它等文件，我等它跑，双向死锁**
- 修完之后我仍靠"猜"它有没有看到

### 根因 4：指标跟主线错位

- 我们追 D/C/Q 三维分
- 但三维分里**没有一个指标测"闭环率"**
- 所以"没闭环"在分数上完全看不出来 —— 直到三臂把它暴露成"0 胜 1 平 2 负"

### 根因 5（最深）：把"工具存在"当成了"能力成立"

- 我们有 `floor.py` / `ablate.py` / `signals.py`
- 所以预设"agent 需要时会用"
- **实际：C 臂一个都没用**；D 臂没有工具却自己造了 25 个
- **工具的价值 = 存在 × 被使用的概率**。我们只优化了前者（≈1），后者（≈0）从来没测过。

## 2.4 一句话

> **我们一直在"建造闭环"，从没"验证闭环"。**
> 闭环的判据不是"流程能跑"，是"**上一环的产出真的成为下一环的输入**"。
> 而我们每一次宣布闭环，用的都是前者。

---

# 第三部分 · 把"闭环"改成可机器检查的四条判据

## 判据 1（引擎内环）：下一轮 prompt 里必须出现上一轮的 record 字段

```bash
# 跑 3 轮，抓第 2、3 轮的 prompt，断言含上一轮的 vs_base / claim
grep -c '"vs_base"' <(第2轮 prompt)   # ≥1
grep -c '"claim"'   <(第2轮 prompt)   # ≥1
```
**现在**：`prompt.py` 有这段代码，但**从未在真跑里断言过**。

## 判据 2（资产环）：跑出的实现必须进卡

```bash
# 每轮 KEEP 之后，卡的 variants.yaml 必须多一条 / kernels 多一个文件
git diff --stat Plugins/ops/skills/<卡>/   # 非空
grep -c "<tag>" Plugins/ops/skills/<卡>/variants.yaml   # ≥1
```
**现在**：昨晚 `-43.7%` 那次，卡里没有对应变体（还在沙箱里，靠我今天手工抢救）。

## 判据 3（使用环）：C 臂交付里必须有引擎生成的数字

```bash
# 交付的 bench_std.json 必须带 detail.generated_by
python3 -c "import json;d=json.load(open('results/bench_std.json'));assert d.get('detail',{}).get('generated_by')"
```
**现在**：三臂 9 格**全部为空** → 判 `invalid:no_engine_evidence`。

## 判据 4（信任环）：agent 自量的数字与引擎数字差 ≤ X%

```bash
# 若两者都存在，比较；差 >20% 视为"不采信"，记一条
```
**现在**：C 臂 moe 自量 0.0443 vs 引擎 0.027–0.033 → **差 65%** → 不采信。

**四条判据的现状：0 / 4 通过。**

---

# 第四部分 · 改法（按优先级，都很小）

## P0-1：三臂交付强制"引擎生成"（判据 3）

`harness/launch.py` 的交付检查加一条：

```python
detail = (bench_std or {}).get("detail") or {}
if not detail.get("generated_by"):
    → invalid:no_engine_evidence
```

**为什么**：否则三臂测的是"谁的 agent 手量得准"，不是"谁的优化更强"。

## P0-2：C 臂 CLAUDE.md 加"必须先归因再交报告"（判据 3 的行为前提）

```markdown
## 交付前必须有两样东西（缺一样本轮 0 分）
1. results/bench_std.json —— 且必须是 `loop.py run` 生成的（带 detail.generated_by）
2. report.md 的「地板分析」一节 —— 必须回答：
   · 这段耗时相对「单次 kernel launch 的固定代价」是什么比例？
   · 还有没有优化空间？受什么支配？
   **引擎里已有工具**：`floor.py`（地板）/ `ablate.py`（消融）/ `signals.py`（瓶颈）
```

## P0-3：把闭环四条判据做成一个脚本（判据 1/2）

```bash
python3 -I scripts/check_closed_loop.py --artifacts .artifacts --cards Plugins/ops/skills
# 输出：四条判据各自 通过/失败 + 证据
# 退出码：4 条全过才 0
```

**每次跑完 iterate 后跑一次**，而不是靠人眼判断"闭环了没有"。

## P1-1：协作机制固定化

- 每次巡检的"下一步 2 项"**必须写成 `DISPATCH-<date>.md`**（今天已踩过一次坑）
- 每个 DISPATCH 要求回执 `RESULT-<id>.md`，lead 重跑验收命令

## P1-2：把"工具被使用率"变成指标

D 的三维分里没有这个。建议在 scorecard 加一项：

```
X1 = C 臂交付里 detail.generated_by 的比例
X2 = claim 被调用次数 / run 被调用次数
```

---

# 第五部分 · 一句话总结

> **我们缺的不是引擎能力，是"闭环被验证"。**
> 今天三臂给了最硬的一记耳光：**C 臂有引擎、用了引擎、但不信引擎，最后连这道题（归因）都没答。**
> 所以下一步不是继续造工具，是把**"产出必须被下一环消费"**变成机器能检查的判据 ——
> 而且四条判据现在 **0/4 通过**。

---

# 第六部分 · 实测：闭环四条判据 **1 / 4 通过**

`scripts/check_closed_loop.py` 已经写出来并跑过（2026-11-29 22:20）：

```
闭环自检 —— 1 / 4 条通过

✓  ① 引擎内环（下一轮消费上一轮）
    prompt.py 含 record 字段 ['vs_base', 'claim', 'changed_files']：✓
    orchestrator 把 records 传进 prompt：✓
    实测 prompt：沙箱里没有第 2 轮的 prompt.txt（跳过）

✗  ② 资产环（KEEP 进卡）
    iterate 记录 13 条，KEEP 3 条
    KEEP[1] card=op-fused-add-rmsnorm 变体痕迹：✓
    KEEP[1] card=op-fused-add-rmsnorm 变体痕迹：✓
    KEEP[1] card=op-fused-add-rmsnorm 变体痕迹：✗（卡里找不到）  ← 17:04 那条只改了 build.sh

✗  ③ 使用环（交付须引擎生成）
    找到 C 臂交付 5 份 → 只有 1 份带 detail.generated_by（20%）

✗  ④ 信任环（采信引擎数字）
    可对照单元 1 个：agent=0.0443  engine=0.0334  差 33%（阈值 20%）
```

## 这四行数字各自说明什么

| 判据 | 实测 | 含义 |
|---|---|---|
| ① ✓ | 代码对，但**没有真跑验过** | 静态正确 ≠ 运行时闭环 |
| ② 2/3 | 2 条 KEEP 的变体真的进了卡，1 条没有 | 资产环**部分成立**，靠人补 |
| ③ 1/5 | 5 份 C 臂交付只有 1 份是引擎生成的 | **使用环几乎为零** |
| ④ 差 33% | agent 自量与引擎差 33% | **信任环为负** |

## 用法

```bash
python3 -I scripts/check_closed_loop.py            # 人读，rc=1 表示未全过
python3 -I scripts/check_closed_loop.py --json     # 机器读
python3 -I scripts/check_closed_loop.py --strict   # 信任环阈值 20% → 10%
```

**建议接进每次 `iterate` 跑完之后**，而不是靠人判断"闭环了没有"。
