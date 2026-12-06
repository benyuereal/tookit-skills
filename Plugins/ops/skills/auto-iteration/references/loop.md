# 循环的展开说明（从 SKILL.md 搬出的原文）

> 本文件保存 `../SKILL.md` 里为了保持入口可读而移出的**原文**，一字未改。
> 入口只留命令与判据一行一条；要看「为什么」和实测教训，读这里。
> 按 SKILL.md 的章节号对应。

---

## 二、为什么做成循环，而不是一次调优

这个项目里最贵的成本不是「想不到优化」，而是**相信自己的一次错误测量**：同一 session 出过 3 个互相矛盾的结论；微基准更快、上生产掉分；把「某段指令值 7.5%」读成「删掉能省 7.5%」，实测反而慢 1.1%；把 `SQ_LDS_BANK_CONFLICT` 当主因，标定后发现比厂商调优 matmul 还低。共同点是**模型对自己的读数过度自信**，所以循环的关键是**让「快了」这个判断不经过模型的嘴**。

---

## 三、循环（六步，一步一产物）

```
① 定口径 ──► ② 复现基线 ──► ③ 定位瓶颈 ──► ④ 列候选 ──► ⑤ 单实验 ──► ⑥ 记账
     ▲                                                              │
     └────────────────── 收敛？否 ─────────────────────────────────┘
```

| 步 | 产物 | 判据 |
|---|---|---|
| ① 定口径 | 一行口径字符串（形状/dtype/topk 有效数/卡） | 答不出 `op-bench` 的口径三问就先补口径 |
| ② 复现基线 | 基线数字 **现测**（不引用历史） | 与历史差 >5% 先查环境（频率/空闲卡）再继续 |
| ③ 定位瓶颈 | 一句话：「卡在 X，证据是 Y」 | 证据要能**区分**：换了它结果会变，不换不变 |
| ④ 列候选 | `candidates.yaml` 的 pending 队列，带 `direction` + priority | 每个候选写 `direction`（挂到哪条攻击面）和 `expect`（预期幅度）；缺 `direction` 脚本拒跑 |
| ⑤ 单实验 | `runs/loop/<日期>.jsonl` 一条记录 | **一次只跑一个假设**；先交一条可 claim 的数字，再谈归因 |
| ⑥ 记账 | ledger 一行 + candidates 状态更新 | 证伪要写**机制**，不写「试过，慢」 |

**收敛条件**（满足任一即停）：所有候选都判过且没有 ACCEPTED；剩下候选都需要「重构级」改动（先交付结论，再开新轮）；连续 3 个候选落在同一机制上 —— 说明瓶颈描述错了，回 ③。

---

## 四、单模型纪律（本 skill 的存在理由）

单模型（无子 agent 并行、上下文会丢）能跑完一轮优化，靠的是把下面几件事外置：

| 外置什么 | 落到哪 | 为什么 |
|---|---|---|
| **状态** | `<卡>/runs/loop/*.jsonl` + `candidates.yaml` | 上下文丢了 `loop.py status` 一跑就能接着干 |
| **判定** | `loop.py` 的 `decide()`，模型只读结论 | 「快了 12%」由脚本算，不由模型说 |
| **记忆** | `candidates.yaml:refuted`（已判死**唯一**落点） | 由脚本**强制**拒绝重跑，不靠模型记不记得；`ledger.md` §三 只是证据叙述，**不做判定** |
| **进度** | `priority` + `expect` | 中断后知道下一个该跑谁、预期多少 |
| **完成判定** | `done_when` + `loop.py verify --tag <id>` | 「做完了」由命令返回 0 裁决（§七） |

配套的三条行为判据：

0. **先交数字，再谈归因**：预算内先产出「一条能被 `loop.py` 判定的记录 + 一个可交付实现」，归因/消融/更漂亮的报告排在它后面。实测（2026-11-29 三臂）：把 90 分钟花在归因脚本上的实现，输给同期只做「缓存输出 buffer + 预绑定 launch」的实现 2×（见 `op-bench` 判据 0）。

1. **一次一个实验，跑完立刻记账。** 不要攒着「等全部跑完一起看」——中途上下文一压缩，攒的东西全丢。
2. **每 3 个实验回写一次 ledger。** ledger 是给「下一个模型」看的，不是给自己看的。
3. **想不出下一个候选时，回 ③ 补一个区分性实验**，不是把已有候选重跑一遍等奇迹。

**开跑前先写作战宪章**：按本文 §附录 A 填六项（口径 / 预算 / 停止条件 / 升级契约 / 记录纪律 / 开场检查清单）。宪章把「问人」提前到开场一次；没有宪章的循环会无限试错（本项目一轮做过 43 条判死只落地 1 个收益）。

---

## 五、候选从哪来（展开）

### 5.1 实现路线必须先分流（不要默认从 Triton 起步）

> 依据：opbench 三臂（2026-11-25）——裸 CC / 本 skill / SkillHub **都没写过一行 HIP**，
> 而本仓 `op-rmsnorm-fused/runs/forged/` 已有 4 个实测更快的 HIP kernel：缺的是**规则**，不是能力。

按这个顺序排除，**不要跳步**：

| 步 | 判据 | 动作 |
|---|---|---|
| 1 | 现成库实现已达 **>90%** 地板带宽/算力 | 用它。别写 kernel |
| 2 | 未达 90%，且 roofline 显示 **>1.2×** 空间 | **先评估手写 HIP**，再考虑 Triton |
| 3 | Triton 已试且未达标 | 走 `op-hip-compile` 调编译选项 |
| 4 | 被 launch 地板支配（`launch_us / t_actual > 0.30`） | 别优化 kernel：预绑定 launcher、输出 buffer 缓存复用（`op-bench` 判据 0） |

**为什么 2 排在 Triton 前面**：Triton 的优势是快速迭代，劣势是寄存器/向量化控制不如手写。
访存受限的 elementwise/归约类算子，手写 HIP 通常能多拿 15~25% 带宽
（本仓实测：rmsnorm 类 2 个算子上都是 40%+ 差距）。

**必须排除的反例**（写了也白写）：
- 纯 GEMM / 纯 attention：库实现已接近硬件上限
- 被 launch 地板支配的小算子：瓶颈不在 kernel 内部

**机器判据**（写在 `candidates.yaml` 里即可被 `check_means.py` 看到）：

```yaml
- id: hand-hip-vec
  direction: occupancy
  action_class: improve-locality     # 落在允许集合里才不会被 loop.py 拒跑
  means: 手写 HIP：中间结果留寄存器 + 16B 向量访存，不落 LDS
  predicted_effect: -20%~-40%
  expected_bottleneck: memory-bound
```

判据：当 `utilization < 0.90` 且 `remaining > 0.20` 时，**候选列表里必须有至少一条
`action_class: improve-locality` 且 `means` 提到寄存器/向量化的条目**，否则说明路线分流漏了。

---

## 八、判定口径（三层，别混）

```bash
python3 loop.py -C <卡> run <tag> [--skv ...] [--force]
```

1. **性能（硬门，MAD）**：`3 × max(MAD_base, MAD_cand)` 之内一律 INCONCLUSIVE（按噪声内处理，不写成收益）。base 每轮重测（漂移同时作用在两边）。
2. **精度主口径（硬门）**：生产 logit 尺度下对 **fp32 稠密参考**的 `max_abs ≤ contract 容差`，且 `nonfinite == 0`。
3. **精度压力档（只报警）**：更高 qscale 下判 **相对退化倍数** `cand_rel / base_rel`。**绝对容差不能用在压力档上** —— base 自己在 qscale=10 就有 1.55e-2，会把正确改动一起否掉（本 skill 第一次跑就栽在这，`maxn32` 因此被判死，而它在主口径下与 base 精度相同）。

判定输出四档：

| 判定 | 含义 | 下一步 |
|---|---|---|
| `ACCEPTED_BITEXACT` | 显著更快且逐位一致 | 直接落生产并复测 |
| `ACCEPTED_NUMERICS_PENDING_E2E` | 显著更快但非逐位 | **要**补端到端质量门（GPQA/HumanEval 一档），微基准通过不算数 |
| `INCONCLUSIVE` / `REJECTED_NO_GAIN` | 噪声内 / 更慢 | 按 §九 记一笔（实现坏 / 方向死），别重跑 |
| `REJECTED_ACCURACY` | 精度或 nonfinite 不过 | 同上，并且要记下是哪个 qscale |

> **压力档报警 ≠ 否决。** `maxn32` 在 qscale=10 退化 2.0×，主口径完全一致 —— 这类只有端到端能裁决，不要用微基准替它做决定。

---

## 附录 A · 作战宪章（原文：`references/charter.md`，2026-12-06 合并进本文件）

> 每轮优化开场必填。原 `references/charter.md` 已并入本文，内容一字未删、标题降一级。

> 为什么需要它：没有宪章的优化循环会**无限试错**——本项目一轮做过 43 条判死只落地 1 个已知收益，
> 其中 3 次实验的失败本可以用一次演算避免。
> 宪章的作用是**把「问人」提前到开场一次**，之后不再打断。

---

### 0. 一句话目标

> 例：把稀疏 MLA 在 S=128 / 320k 的 op_call 从 X µs 降到 Y µs

### 1. 口径（少写一行就不许开跑）

| 项 | 值 |
|---|---|
| 目标形状 / S / ctx | |
| H / topk / pool | |
| 测量单位 | `op_call`（单次调用）还是 `step`（含全部层） |
| 基线怎么来 | 每轮现测，还是引用某次 run 的产物（要写路径） |
| 精度判据 | contract 的哪一条（`vs_fp32_ref` / `variant_vs_variant`） |

> **口径不全时 `allowed = [gather_evidence]`**，任何优化动作都不许做。

### 2. 预算

- 最多 **N** 个实验（一次编译+一次测量算 1 个）
- 最多 **T** 小时
- 超出前必须先回演算，不许"再试一次看看"

### 3. 停止条件（命中任一条即停，写报告）

| 条件 | 判据 |
|---|---|
| **a. 方向封死** | 同一方向连续 **2 次结构性判死**（编译期不可行 / 资源预算必然爆 / 输出不 bit-exact） |
| **b. 局部最优** | 所有可试类别都有 ≥1 条判死，且**没有一条是「没测明白」** |
| **c. 预算耗尽** | 实验数或时间到上限 |
| **d. 空转熔断** | 连续 **3 轮**没有任何状态变化（没跑实验 / 没新增判死） |

命中后**必须**产出：`该设计点局部最优` 或 `需要人拍方向`，并附证据链（哪些判死、覆盖了哪些类别）。

### 4. 升级契约：只有这四件事要问人

1. **改目标形状 / 口径 / 精度判据**
2. **动生产文件、删公共产物、改 `contract.yaml`**
3. **预算超支**（要加实验或加时间）
4. **需要外部信息**（别的实现的源码、trace、别人的实测）

除此之外一律自主：选候选、写变体、跑测量、判死、记账。

### 5. 记录纪律

- 每条判死**必须写机制**（为什么不行、被什么挡住、什么条件下会反转）。只写「试过，慢」等于没写。
- 每条结论带 `verdict`（`confirmed` / `plausible`）与 `anchor`（`file:line` / run 目录 / trace id）。
- 硬件常数只有被**具名 probe** 复现过才算 `confirmed`。
- **完成判定不靠模型自述**：候选的 `done_when` 命令返回 0 才允许 `adopted`（见 `loop.py verify`）。

### 6. 开场检查清单（打印出来逐条打勾）

```
[ ] 口径 6 行填满
[ ] 预算写死
[ ] 停止条件确认
[ ] 已跑 pipeline.md 的四问（新设计必需）
[ ] 已查 isa-census.md 的指令面（选实现必需）
[ ] 基线本轮现测过（不是引用历史数字）
[ ] refuted 清单读过（避免重开）
```

> 这份宪章本身也可以写进 run 目录：`runs/auto-iteration/<run>/charter.md`，作为该轮的"前提"留档。

---

## 附录 B · ops 工具总览与选型（原文：`references/tooling.md`，2026-12-06 合并进本文件）

> 原文已并入本文，内容一字未删、标题降一级。

先读这张表再动手：为同一件事写第二套工具，会把老坑（首次 launch 虚高、噪声 kernel、CU 归一化）重踩一遍——本域真发生过。

| 我要干什么 | 用哪个 |
|---|---|
| 这个改动快了多少 | `scripts/opbench.py`（HIP event，中位数 + MAD，`\|Δ\| > 3×MAD`） |
| 我们和 flash_mla 谁快、交叉点在哪 | `op-sparse-mla/bench/bench_long.py`（`pool=full`，比值走 `significant()`） |
| 这个档位的索引池够不够大 | `op-sparse-mla/_common.build_inputs`（看 `pool_extent`/`pool_mb`，池 <64MB 告警） |
| 卡在算力、内存还是指令发射 | 跑 `scripts/pmc.py` 解析 PMC CSV（只出机械原值；三级证据按 `op-profiling/SKILL.md §四` 由人判） |
| 多个变体并排比 | 用 `scripts/pmc.py` 同一口径各算一遍再并排（**不要为它再维护一个解析器**） |
| 这个算子该往哪优化 | `op-roofline/derive.py`（shape + 设计 → 预测耗时 + 绑定约束；唯一天花板权威） |
| 编出来的 kernel 实际用了多少 VGPR / SGPR / LDS | `op-hip-compile/inspect_so.py <.so>`（走 `dccobjdump --extract-elf` + `llvm-readelf --notes`）。**不要猜 occupancy，读二进制** |
| 想反汇编看厂商实际用什么指令 | **本机做不到**：无 `llvm-objdump`；`dccobjdump --architecture` 只支持 gfx906/926/928，不含 gfx938。能拿到原始指令字节（`llvm-readelf -x .text`），但没有字节→助记符这一步 |
| 这个设计会不会寄存器溢出 | `op-roofline/tools/hipbudget.py`（活集合 vs 每线程 256）。**只作相对比较**：绝对 VGPR 判定实测不准（算 283 / 实际 256），不要拿它一票否决设计 |
| 只想隔离一个变量（occupancy / launch 配置 / 分配） | 改一个**不改变语义**的量做探针：动态 LDS 申请量（kernel 仍只读前 N 字节，输出必须 bit-identical）、launch 配置、分配策略；先证 bit-identical 再比耗时 |
| 是计算密集还是带宽密集 | `op-sparse-mla/bench/bench.py --mode workset`（行为级，不替代 PMC） |
| 这个改动精度够不够 | `scripts/opcheck.py correctness`（对 fp32 稠密参考，容差读 `contract.yaml`） |
| 改了这条指令能省多少 | `op-sparse-mla/bench/bench.py --mode workset\|config`（实测消融） |
| 下一步做什么 | `auto-iteration/loop.py`（`status`/`queue`；`refuted` 强制拒跑）。**本卡 `run` 不可用**（变体适配器已删），验证走 `bench/bench.py` + `scripts/opcheck.py` |
| 这个候选到底做完没有 | `auto-iteration/loop.py verify --tag <id>`：跑候选的 `done_when`，**rc=0 才写 adopted**；`adopt` 是它的旧名（等价，不跑命令就采纳的路已关掉） |
| 这个数到底合不合理 | `op-gate`（四道门 + 四档决策） |
| 这些门什么时候自己跑 | `Plugins/ops/hooks/ops_gate.py`（PreToolUse，只挂写源码/跑 bench/`git commit`） |
| 卡在哪一类瓶颈、该试哪类手法 | `op-roofline/derive.py` 出 `bound` → 查 `bound-to-class.yaml` 得允许的 class → `surfaces.yaml` 挑该 class 的手法。**`loop.py run` 没有 bottleneck 记录会拒跑** |
| 我们这个仓库优化得有多深 | `scripts/depth.py`（五维 DS 分：基线强度/达成率/跨形状/轮次/归因）。**只读，不阻断** |
| 上次那条结论/那个坑记在哪 | `dcu-orchestrator/scripts/kbq.py`（`index`/`search`，精确子串，不做语义打分） |

### 完成判定（`done_when`）的执行口径

- 命令在**仓库根**执行（`scripts/opcheck.py` 这类共享脚本按仓库根相对写）；卡目录用 `$OPS_CARD`、
  仓库根用 `$OPS_REPO_ROOT`。
- 超时上限 `VERIFY_TIMEOUT_S = 3600` 秒，是常量不是开关——「跑不完」按失败算（记 rc=124），
  不能读成通过。
- 失败**不改** YAML：保持原状态不是「降级」许可，而是「它本来就没完成」。
- 退出码是唯一判据：组合命令用 `&&` 串，任何一段失败都必须让整体非 0；日志里出现 "pass" 不算数。

### 已弃用（不要再用 / 不要重开）

- 为同一件事新建第二套工具（与现有工具重合就改那个）——**同一个数两处算必然漂**：今天的 87%/55%（标称 vs 实测峰值分母）与 38.9/77.9µs（pmc vs derive 两个天花板）都是这么来的。
- PMC 的五个坑（PMC 墙钟当 bench、取首行当稳态、`max(TA_*)/GRBM` 算占用率、`SQ_INSTS_VALU` 当纯向量、报 L1 命中率）——权威口径见 `op-profiling/SKILL.md §五`，本表不复述。
- 用型号标称 GB/s 当 DRAM 带宽（会算出物理不可能值）。
- 按「某段占比 7.5%」推算「删掉省 7.5%」（本项目实测反了 1.1%）。
- 缺输入时静默用默认值凑（必须 `null` + 缺口原因）。
- 口径只写在文档里、不写进代码（断言/默认值/输出字段名才算数）。
- `OPS_GATE=0` 之类环境变量后门（要停就改 `.claude/settings.json`）。
- 门禁内部异常 fail-open（必须 `exit 2`）。
- 靠 run 目录名认领 manifest / result.json（认文件里的 `op` 字段）。
