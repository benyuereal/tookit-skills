# DESIGN-V4.1 · 方法论吸收清单（opt 的 + hygon 的）

> 2026-12-02。业主问：「opt 能自主优化出来的方法论，和 hygon-hip-kernel-optimizer 的
> 优化策略，我们这次吸收了吗？设计吸收方案了吗？」
>
> 诚实回答：**工具吸收了 5 个，策略只吸收了 3 条（工具级纪律），方法论一条没系统吸收。**
> 本文档补上。

---

## 0. 先分清两件事

| | 是什么 | 现状 |
|---|---|---|
| **工具** | 可执行的脚本/子命令 | ✅ 吸收了 5 个（explore/ablate/paired/isa-check/method-schema）|
| **策略** | 决策规则：先算什么、什么时候停、什么不许做 | ❌ 只吸收了工具自带的 3 条纪律 |
| **方法论** | opt 这次实际怎么成功的（工作流） | ❌ **完全没吸收**（只吸收了它的结果）|

---

## 1. opt 的方法论：9 条，吸收了 0 条

从 opt 的 `REPORT.md` + 执行过程反推，它实际做的是：

| # | opt 实际做的 | 设计里有吗 | 后果（不吸收会怎样）|
|---|---|---|---|
| 1 | **不信账本，同窗口重测基线**（0.18528 vs 账本 0.1824）| ❌ | 用旧分母算 Δ，跨窗口比较 |
| 2 | **graph replay 扣空 graph 底**（6.2 µs）| ⚠️ 只在口径规则里提 | 分段数虚高 |
| 3 | **成本账先算再试**：combine 融 gemm2 靠流量账否掉，**一次实验都没浪费** | ❌ | 每个想法都真跑一遍，浪费轮次 |
| 4 | **一次只改一个**，50 iters | ❌ explore 的多分支反而相反 | 改了 3 处快 5%，不知谁起的作用 |
| 5 | **负结论也记录**（gather +0.8%、tile 全平）| ❌ 只说"负结论先验有效性" | 下一个 agent 重踩 |
| 6 | **环境指纹筛窗口**（gemm1 95.4–95.6 µs；被污染那轮 gemm1 326 µs）| ⚠️ 提了不是硬规则 | 拿脏窗口的数当结论 |
| 7 | **多轮干净窗口取中位**（三轮 0.17408/0.17560/0.17808，不是挑一次）| ⚠️ paired 有，但"取中位不挑最好"没写死 | 挑好数 |
| 8 | **发现口径造假就换口径重测**（event_isolated → graph）| ❌ | 沿假信号走到底 |
| 9 | **三分类交付**：确定的收益 / 负结论 / 未完成 | ❌ | 把"没做完"混进"成果" |

---

## 2. hygon 的策略层：12 条，吸收了 3 条

| # | 策略（原文位置）| 内容 | 设计里有吗 |
|---|---|---|---|
| 1 | `optimization-playbook.md:17` | **analysis 五段式**：当前输入与 kernel → 观察及原件 → **候选修改** → 预期变化 → **推翻假设的结果** | ❌ |
| 2 | `optimization-playbook.md:17` | **「无合适候选可停止，不为填满预算制造改动」** | ❌ |
| 3 | `performance-limits-and-fusion.md:67-75` | **fusion 5 问成本账**：能省什么 / 增加什么 / 放得下跑得满 / 保存还是重算 / 并发是否真实 | ❌ |
| 4 | `performance-limits-and-fusion.md:69` | 「多个消费者仍保留的数据不能全算作已消除」「缓存命中交接不能全按 HBM 定价」 | ❌ |
| 5 | `performance-limits-and-fusion.md:43-46` | **分母纪律**：理论物理上限 vs 同环境实测可达，后者更实用；**gap ≠ 可回收时间** | ✅（模型层 achievable_tf）|
| 6 | `performance-limits-and-fusion.md:18-25` | **分层成本模型**：算法必要工作 / 当前拆分接口 / 当前实现工作 / 实测时间 | ❌ |
| 7 | `architecture-search-and-experience.md:48-63` | **experience 四问**：测到了什么（观察 vs 机制假设**分开**）/ 什么条件 / 怎么复查 / 下次怎么用（含**重开条件**）| ❌ 只有 best_known.json 极简版 |
| 8 | `architecture-search-and-experience.md:62` | 「**不要把模型解释写成测量事实**」 | ❌ |
| 9 | `hcu-workflow-contract.md:135` | **记录链 10 项**，第 5 项是「**最小差异**」 | ❌ |
| 10 | `optimization-playbook.md:30`（GEMM 行）| **GEMM/grouped 三列表**：首先核对 M/N/K/transpose/batch-expert 分布/尾块/epilogue → 可试 tile/stage/LDS/split-K/epilogue 融合（**每次明确一个变化**）→ **必须保留的验证**：累加精度、alpha/beta、非整除 K、空任务、workspace/归约成本、VGPR/LDS/spill | ❌ |
| 11 | `performance-limits-and-fusion.md:75` | 「粗估用于**排序和排除前提明确不成立的方案**」| ❌ |
| 12 | `assembly-guided-optimization.md:18-24` | ISA 五步法（**只把有关窗口交给实现**，窗口大小由依赖决定不固定行数）| ⚠️ STUDY-METHOD 借了结构，细节没进 |

**吸收率：3/15（含 opt 的 9 条）。**

---

## 3. 吸收方案：12 条，逐条落到具体位置

### 3.1 成本账先算再试（最高价值，直接省实验轮次）

**策略来源**：opt #3 + hygon #3/#4/#11。

**设计**：`candidates.yaml` 每条候选增加**必填** `cost_account`，`loop.py run` 前置校验：
缺它 → 拒绝跑（和"候选必须声明 variant"同级）。

```yaml
cost_account:
  saves: {bytes_saved: null, kernels_removed: 1, traffic_pct: 0.0}
  adds:  {bytes_added: 4194304, kernels_added: 1, notes: "atomic RMW + zeros"}
  fits:  {lds_kb: 32, vgpr_est: 120, cta_per_cu: 2}
  verdict: "net_negative"      # net_positive | neutral | net_negative | unknown
  basis: "combine 现状 20.97MB；bf16 atomic = 清零4.19 + RMW16.78 = 20.97MB 持平，
          且 RMW 每字节代价 > 纯 store → 持平也输"
```

`verdict: neutral | net_negative` 的候选 → 引擎**直接判 refuted 并写明依据**，不消耗实验轮次。
（这正是 opt 否掉 combine 融 gemm2 的方式——**一次都没跑**。）

### 3.2 融合类候选必须过 5 问

**策略来源**：hygon `performance-limits-and-fusion.md:67-75`。

**设计**：候选若 `class: fusion`，`run` 校验 `fusion_check` 五问齐全：

```yaml
fusion_check:
  saves: "..."            # 实际能省什么（注意多个消费者的数据不能全算已消除）
  adds: "..."             # 消费者重算/布局交换/同步/地址计算
  fits: "..."             # 寄存器/LDS/workspace/grid/occupancy
  recompute_vs_store: "..."
  concurrency_real: "..." # 双 stream 只测竞争倾向，不算证据
```

缺任一问 → 拒绝跑。

### 3.3 基线必须同窗口重测

**策略来源**：opt #1 + hygon `experience:52`（历史计时不替代新鲜对照）。

**设计**：`loop.py run` 默认 `--retest-base on`：
- 每次 `run` 在同一进程同一窗口**重测基线**，写进记录的 `base_ms` 且带 `base_measured_at`
- 禁止把账本里的旧数当分母：记录里 `base_source: "retested" | "ledger"`，
  `ledger` 时 Δ 只作参考，**不许写进报告**

### 3.4 一次只改一个 + 事后归因

**策略来源**：opt #4 + hygon `optimization-playbook.md:30`（「每次明确一个变化」）。

**设计**：
- `candidates.yaml` 候选必须声明 `change_scope`（单个改动名）
- `explore` 的 K 个分支**必须是同方向的超参扫描**（如 BM/BN/BK），不许混不同改动
- 多改动合并后，必须用 `ablate` 逐个拆开算 attribution

### 3.5 负结论必须入账（唯一入口）

**策略来源**：opt #5 + 规则 B。

**设计**：`loop.py direction-refuted` 是**唯一合法**的负结论入口，必须带：
- `why`：机制解释（不是"没变快"）
- `validity`：**有效性自检**（口径对 / 入口对 / 无 JIT 重编译 / 窗口干净）
- `kills_which_family`：这条否掉之后连带否掉哪一族

缺 `validity` → 拒绝入账。**这是今天三条无效负结论的直接防护。**

### 3.6 analysis 五段式模板

**策略来源**：hygon `optimization-playbook.md:17`。

**设计**：新建 `Plugins/ops/engine/templates/analysis.md`：

```
## 1. 当前输入与 kernel
## 2. 观察及原件        ← 必须是实测，标来源（本轮实测/历史/源码/估算）
## 3. 候选修改          ← 具体到文件:行 + 最小差异
## 4. 预期变化          ← 可判真假的指标位移
## 5. 推翻假设的结果    ← 什么结果会证明我错了
```

`loop.py run --analysis analysis.md` 时校验五段齐全（软校验：缺则 WARN 并写进记录）。

### 3.7 experience 四问 → 卡的 `knowledge/experience.yaml`

**策略来源**：hygon `architecture-search-and-experience.md:48-63`。

**设计**：在已有 `knowledge/best_known.json` 之外，新增 `knowledge/experience.yaml`：

```yaml
- what: "删掉 3 处 y.clone()"                    # 测到了什么（观察值）
  observation: "GPU 侧 9.3 µs + 一次 host 发射"
  hypothesis: "clone 是纯浪费，不是必要同步"       # ← 与观察分开！
  source: measured                                # measured | history | source | estimated
  conditions:
    device: gfx938, 64 CU
    toolchain: {torch: 2.11, triton: 3.6}
    shape: pub-2048 / pub-4096
    dtype: bf16
    timing: graph_replay_minus_empty
  reproduce:
    command: "..."
    artifacts: ["runs/loop/20261202.jsonl#L27"]
  next_time:
    applies_when: "..."
    counterexamples: []
    open_questions: ["跨调用返回值别名是否需要保护"]
    reopen_if: "上层要求返回值跨调用有效"
```

**硬规则**：`observation` 和 `hypothesis` 必须是两个字段，**不许写在一起**（hygon:62「不要把模型解释写成测量事实」）。

### 3.8 记录链 10 项 / 最小差异 → report.md 模板

**策略来源**：hygon `hcu-workflow-contract.md:135`。

**设计**：`report.md` 模板强制这 10 项，第 5 项是**最小差异**（贴 diff 行数或 patch 路径）：
```
问题与环境 → 热点与瓶颈证据 → 为什么这样改 → 文件/符号与调用链
→ 最小差异 → 正确性矩阵 → 未采集性能 → 同口径 profile/ISA
→ 失败条件/回退
```

### 3.9 分层成本模型

**策略来源**：hygon `performance-limits-and-fusion.md:18-25`。

**设计**：分析层输出增加 `layer` 字段，指明瓶颈在**哪一层**：

| layer | 含义 | 动作 |
|---|---|---|
| `necessary_work` | 算法上的必要工作量 | 只能换算法 |
| `interface_split` | 当前拆分/接口造成的交接 | 融合/重排 |
| `implementation` | 当前实现多做了工作 | 改实现 |
| `measured` | 实测时间 | — |

「单 kernel 已忙但算子仍慢」→ 查 `interface_split`，不是加 occupancy。

### 3.10 GEMM 三列表 → 卡的 SKILL.md

**策略来源**：hygon `optimization-playbook.md:30`。

**设计**：`op-moe-layer-l1/SKILL.md` 加一节「GEMM1 三个列表」：

| 首先核对 | 可尝试（每次一个）| 必须保留的验证 |
|---|---|---|
| M/N/K、transpose/stride、batch/expert 分布、矩阵指令供数、尾块、epilogue | tile/stage、寄存器预取、LDS/MLS 布局、分组调度、split-K、epilogue 融合 | 累加精度、alpha/beta、非整除 K、空任务、workspace/归约成本、tile/stage 增加后的 VGPR/LDS/spill |

### 3.11 环境指纹硬规则

**策略来源**：opt #6。

**设计**：`write_bench_std` 已有 `env` 五元组，**增加同窗口微基准指纹**：
```json
"env": {"...": "...", "fingerprint": {"op": "gemm1", "us": 95.5, "clean_threshold_us": 120}}
```
`loop.py run` 起跑前测指纹；`us > clean_threshold` → **WARN 并在记录标 `contended: true`**，
该记录**不许进 `knowledge/`、不许写进 report 的结论**。

### 3.12 不为填满预算制造改动

**策略来源**：hygon `optimization-playbook.md:17`。

**设计**：
- `explore` 允许 `K < 4`（`--branches 2` 合法）
- `next` 在「无合适候选」时给 `action: stop --why "无合适候选，不为填满预算制造改动"`，
  而不是硬凑一个低价值方向
- 现有 `stop` 判据是「贴地板」，要加第二个合法理由：「没有前提成立的候选」

---

## 4. 落点汇总（谁写哪个文件）

| 项 | 文件 | 归属 |
|---|---|---|
| 3.1 cost_account | `loop.py` run 前置校验 + `candidates.yaml` schema | C 路 |
| 3.2 fusion_check | 同上 | C 路 |
| 3.3 retest-base | `loop.py run` | C 路 |
| 3.4 change_scope | `explore` 的 K 分支定义 | C 路 |
| 3.5 direction-refuted 有效性 | `loop.py` | D 路 |
| 3.6 analysis 模板 | `engine/templates/analysis.md` | C 路 |
| 3.7 experience.yaml | 卡 `knowledge/` + `distill_knowledge.py` | E 路（等 A/B 定稿）|
| 3.8 report 10 项 | `engine/templates/report.md` | C 路 |
| 3.9 layer 字段 | `models/grouped_gemm.py` 输出 | **A 路（进行中，需追加）** |
| 3.10 三列表 | moe 卡 `SKILL.md` | E 路 |
| 3.11 指纹硬规则 | `write_bench_std` 的 `env` | D 路 |
| 3.12 不为填满预算 | `nextstep.py` | C 路 |

**新增给 A 路的要求**（它正在跑，需要追一条消息）：模型输出加 `layer` 字段（3.9）。

---

## 5. 验收

吸收是否成功，看三件事：

1. **cost-before-try 真的省了实验**：E2E 里至少 1 条候选被 `cost_account` 判负而**没跑**，且依据写进账本
2. **experience 可复用**：新会话读 `experience.yaml`，能说出「上次什么条件下什么有效/无效」
3. **负结论带有效性自检**：`direction-refuted` 的记录里 `validity` 字段齐全

三条缺任一条 → 说明只是"文档写了"，没真接进引擎。
