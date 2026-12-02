# DESIGN-OPTIMIZE-III · 引擎如何支撑「agent 自研一个顶尖 kernel」

> 2026-12-02。第三次修订。相比 II 版，本章新增 **自研层**（第四层）——
> 引擎不只驱动 A/B，还要能让 agent 真的写出超过卡内基线的 kernel。
>
> 证据来源：今天的实测（opt 独立验证 −4.52%/−6.57%）、hbird 源码精读、
> gemm-fp8 与 moe 卡对比、hygon-hip-kernel-optimizer 工具盘点。

---

## 0. 先回答一个关键问题：为什么 gemm-fp8 跑通了，moe 没有

不是引擎差异，是**优化类型差异**。

`op-gemm-fp8/candidates.yaml` 里有这么一条方向：

```yaml
- id: library-dispatch
  statement: 选型：比现成库（aiter / hipBLASLt / DeepGEMM）在本形状上谁最快；
    库实现的差距比自写 kernel 的调参空间大一个量级
```

它的账本 6 条记录，赢的那条是 `deepgemm 0.7080 → 0.5914，Δ=-16.5%，ACCEPTED`。
**换一个库，一道 A/B 做完，全程不写 kernel。**

moe 的 `candidates.yaml` 全文只有一行 bootstrap 注释：方向 0 条、候选 0 条。
8 个变体全是「调 lightop 的参数档」，没有一个"另一个实现"。
而库这边全撞墙（opt 实测）：

| 库 | 为什么不行 |
|---|---|
| `lightop.fused_moe` | 只支持 E≥128、topk∈{7,8,14,22}；**我们 E=8/topk=2** |
| `aiter.ck_grouped_gemm_moe` | 要每专家 tensor list → 打断单 graph |
| `aiter.gemm_a16w16_opus` | 默认参数 23.3 TF 且**数值错**（max_abs 1.0–263）|

**结论：引擎现在只做过「换库」这一类优化。MoE 需要的是「自研」，引擎不覆盖。**

---

## 1. 全景：五层

```
┌─ ① 分析层 ─────────────────────────────────────────────┐
│ derive.py + models/grouped_gemm.py → binding + evidence  │
│ 输出：慢在哪一类（compute / grid / padding / gather）     │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─ ② 判别层 ─────────────────────────────────────────────┐
│ 一组 cheap discriminant，一个 turn 跑完，排除大方向       │
│ 例：bmm vs grouped / M 对齐扫描 / 8 路串行 vs 1 次批量    │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─ ③ 参照层 ─────────────────────────────────────────────┐
│ implementations/registry.yaml：机器上谁解决过同类 binding │
│ 六字段结构提取 + STUDY-METHOD 五步法                     │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─ ④ 自研层 ◀━━━ 本次新增，这是"优化能力"本身 ━━━━━━━━━━━┐
│ 4.1 branch-explore  一次产出 K 个实现分支，并行编译、     │
│                     串行 bench、选冠军                    │
│ 4.2 ablate          逐改动回滚重测，算 attribution        │
│ 4.3 paired-measure  4 轮 AB/BA 配对，测准                 │
│ 4.4 isa-check       证明优化真的落在指令上                │
│ 4.5 method-schema   候选必须过 schema + 方向预算          │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─ ⑤ 验证层（已有）─────────────────────────────────────┐
│ loop.py run / claim / 五元组 / 账本 / 迭代下限门           │
└─────────────────────────────────────────────────────────┘
```

---

## 2. ④ 自研层：逐件说明

### 2.1 现状盘点：hygon skill 有 21 个脚本，我们缺 5 个

| hygon 工具 | 做什么 | 我们有吗 |
|---|---|---|
| `branch_explore.py` | **Branch-and-Select：编译 K 个候选 kernel，串行 bench，选冠军** | ❌ 缺 |
| `ablate.py` | **单方法消融归因：`attribution(m) = ms_without_m − ms_champion`** | ❌ 缺 |
| `paired_measurement.py` | **4 轮 AB/BA 交替配对，四轮全过噪声门才算 improved** | ❌ 缺（只有单次 3×MAD）|
| `sass_check.py` | **用 dccobjdump 验证声称的优化真的出现在 ISA 里** | ❌ 缺 |
| `validate_methods.py` | **校验 methods.json 对 registry / state / roofline 预算** | ❌ 缺（candidates.yaml 无 schema 校验）|
| `roofline.py` | 算 gap + **每轴方法预算** | 部分（`floor.py` 有 gap，无 per-axis budget）|
| `isa.py` | 保守的汇编发现，不做语义验证 | 部分（`isa-census.md`）|
| `profile_hipprof.py` / `analyze_sqtt.py` | hipprof/SQTT 采集 | 部分（`pmc_reference.py.md`）|
| `state.py` / `orchestrate.py` | 状态机 + 编排 | ✅ `loop.py` 已有 |
| `benchmark.py` / `experiment.py` | 通用 bench + 证据门 | ✅ `ab.py` + `loop.py` gate |
| `workload_suite.py` | 显式 workload 回归，形状不许静默缩放 | ❌ 缺 |

**这 5 个缺件，正好是「自研」的执行骨架。**

### 2.2 `branch-explore`（最重要）

**问题**：agent 一次改一个实现，改 3 次就用完预算。而且改错了不知道错在哪。
**做法**：一次产出 K 个变体（同方向、只变超参或结构选择），并行编译、串行 bench、按 `(ms, index)` 选冠军。

```yaml
# 用法
loop.py explore --card <卡> --direction <方向> --branches 4 \
    --template <impl 模板> --sweep "BM=128,256; BK=32,64"
```

引擎职责：
- 生成 K 个分支目录 `branches/b1..bK/`（**空槽预建**，agent 打开就看到待填）
- 并行编译（避免串行等待）
- **串行 bench**（并行 bench 会互相污染）
- 非冠军进 `frontier`（留证据，不丢）
- 冠军自动进 `candidates.yaml` 作为下一轮候选

**为什么这是"自研能力"**：一个人写 kernel 也是先想 3-4 个方案再试。现在 agent 只能试一个，
因为它每轮都要重新组织上下文。`branch-explore` 把"多方案并行试"变成**一次调用**。

### 2.3 `ablate`（归因）

**问题**：agent 改了 3 处，快了 5%，但**不知道是哪一处起的作用**。下次不知道该保留什么。
**做法**：从冠军出发，逐个回滚单个改动，重测，差值为该改动的 attribution。

```
attribution(m) = ms_without_m − ms_champion
  正数 = 该改动省了时间
  负数 = 该改动反而拖慢
  |值| < 3×MAD = inconclusive（不许记 0）
```

**为什么重要**：今天 opt 的 −4.52% 来自两个改动（gate BK 256 + 删 3 处 clone）。
**没有 ablate，我们只知道"合起来快 4.52%"，不知道各占多少。** 有 ablate 才能写进
`knowledge/best_known.json` 说清"哪条经验有效"。

### 2.4 `paired-measure`（测准）

**问题**：今天已经踩过——`event_isolated` 把 4MB clone 量成 35.2µs，真实 9.3µs。
**做法**：4 轮 AB/BA 交替，奇数轮 control→cand，偶数轮 cand→control，四轮**全部**过噪声门才算 improved。

我们已有的 `3×MAD` 是单次判据，够用但脆。补 paired 后：
- 探索期：单轮（快）
- **晋级前：4 轮配对（准）**

### 2.5 `isa-check`（防自欺）

**问题**：agent 说"我用了 LDS 双缓冲"，但编译器把它优化掉了 / 根本没编进去。
**做法**：`dccobjdump` 出 ISA，检查声称的指令真的出现；**匹配不到符号就不许扫描整文件当该 kernel**。

hygon 的 `sass_check.py` 已经写清了这条纪律，直接搬方法，换成 DCU 助记符
（`v_mmac` / `global_load_dwordx4` / `ds_read_*`）。

### 2.6 `method-schema`（候选准入）

**问题**：现在 `candidates.yaml` 的 `direction` 是自由文本，没有任何校验。
C 臂写的 `own` 候选天 `expect: 比 lightop 原生链快`（3 倍外的对手）也被接受。
**做法**：候选必须带结构化字段，进 `run` 前校验：

```yaml
- id: gemm1-grouped-single-launch
  direction: work-distribution        # 必须是 surfaces.yaml 里有的 id
  expect:
    metric: gemm1_us                  # 可测的指标名
    from: 95.8                        # 必须与账本里实测一致
    to: 70.0                          # 预测值
  evidence_ref: scratch/segments.json # 依据哪个实测
  impl_hint: "grid=(N/BN, G), blockIdx.y=expert"  # 从参照实现提取的改动
  falsifiable: "若端到端 > 90µs 则方向错误"
```

---

## 3. 三层配套（II 版已有，这里只列要点）

### ① 分析层：`op-roofline/models/grouped_gemm.py`

输出 `binding` + `binding_evidence` + `not_accounted`。
判定表：`compute` / `grid_quantization` / `padding` / `gather`（**gather 必须实测反证，不许算出来就认**）/ `unknown`。
硬纪律：`achievable_tf` 必须同形状实测；`not_accounted` 非空时输出 `withheld_bound`。

### ② 判别层：一组 cheap discriminant

今天手动跑的三组，**全部应该内建**（每组 1 个 turn，一次跑完）：

| 判别 | 判据 | 今天手动结论 |
|---|---|---|
| 组织方式：bmm vs grouped | 理想 M 下 bmm 138.9 TF（−22.9%），但真实不均路由 pad 后**全更慢** | 排除 bmm |
| M 对齐扫描 | 512 最快 61.8µs，537 崩到 91µs，640 又慢 | 必须对齐到 512 |
| 串行 8×mm vs 一次 bmm | 178.96 vs 61.28µs | 串行 destroy |

**关键：这些是"排除法"实验，成本低、结论硬。** 引擎内建后，agent 不用自己想"要不要试 bmm"。

### ③ 参照层：`implementations/registry.yaml` + `STUDY-METHOD.md`

六字段：`work_distribution` / `expert_parallel` / `gather_position` / `lds_staging` / `split_k` / `epilogue`。

**hbird 的教训（已精读源码，必须写进 registry）**：
- 它的 m-tile 是 **16 行**，源码注明「`M_e > 16` 会重复读 B，**不是 prefill shape**；那个场景要 dense 的 256 行 tile」
- 我们 `M_e = 512` → **正是它不支持的 regime**
- 它的收益来源是「消除 per-launch 13–15µs × 134 专家」；我们 launch 只占 10%
- 它 fused-A 的前提是 A 占 0.5–2% 字节；**我们 A 占 33%**

**→ registry 里 hbird 必须标 `not_for: [M_e > 16]`，否则下一个 agent 会再踩一遍。**

---

## 4. 端到端验收（6 级）

| 级 | 判据 | 谁验 |
|---|---|---|
| **L1** | `derive.py -C op-moe-layer-l1` 输出 binding + evidence，不崩；与 opt 实测误差 <10% | 直接跑 |
| **L2** | 判别实验一条命令跑完 3 组，输出结论表 | 跑新命令 |
| **L3** | registry ≥3 条 `study_status: done`，六字段全填，且带 `not_for` | `validate.py` |
| **L4** | `loop.py explore` 一次产出 K≥3 分支，编译+bench+选冠军全程跑通 | 跑真卡 |
| **L5** | `ablate` 对冠军的每个改动给出 attribution（含 inconclusive） | 跑真卡 |
| **L6** | **自研结果超过卡内基线 0.1824 ms**，且 `claim` 五项过、五元组齐、`impl_sha256` 指向自研实现 | 独立复测 |

**L6 的底线**：opt 已经用「删 clone + gate BK256」拿到 −4.52%（我独立复测真实）。
所以 L6 不是空想；但要证明的是**引擎驱动出的结果**，不是人手动跑出来的。

**诚实边界**：若一轮内自研没能超过 0.1824，但 L1–L5 全通且账本里有完整归因，
**也算通过**（说明能力建立了，只是这次没赢）。L6 作为加分项。

---

## 5. 并行分工（4 路 + 1 收尾）

| 路 | 任务 | 写作用域 |
|---|---|---|
| **A · 分析层** | `models/grouped_gemm.py` + 校准 + 模型卡 | `op-roofline/models/`、`references/cards.md` |
| **B · 参照层** | registry + STUDY-METHOD + 真读 hbird/DeepGEMM 填六字段（含 `not_for`）| `op-optimize/references/implementations/` |
| **C · 自研层** | `explore` / `ablate` / `paired-measure` / `isa-check` / `method-schema` 五个子命令 | `engine/loop.py`、新 `engine/branches.py`、`engine/ablate.py` |
| **D · 判别层** | 三组 cheap discriminant 内建 + 口径硬规则（<30µs 禁 event_isolated）| `engine/`、`op-profiling/references/` |
| **E · 端到端** | 按 L1–L6 验收，出 `RESULT-OPTIMIZE-III.md` | `updates/handoff/`，**依赖 A–D** |

**写作用域冲突处理**：C 和 D 都动 `engine/`，但 C 新建文件、D 改 `op-profiling/references/`
和 `loop.py` 的口径校验——**必须在 D 之前给 C 留好 `loop.py` 的插槽**，或 C 全部用新模块。
建议：C 全部新建 `engine/branches.py` / `engine/ablate.py` / `engine/paired.py` / `engine/isacheck.py`，
只在 `loop.py` 加 5 行子命令注册；D 改 `loop.py` 的口径校验（不同函数）。**先 A/B 并行，C/D 串行。**

---

## 6. 不在本次范围

- 手写 asm（opt 已判定超出本轮）
- 三臂重跑（等能力补齐后再跑才有意义）
- 我手动实现 MoE（用户明确：那是引擎的工作）
