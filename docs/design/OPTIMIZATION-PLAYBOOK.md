# 算子优化 Playbook：证据 → 假设 → 实验

> **定位**：把 roofline / PMC / ISA / trace 证据翻译成可证伪假设，再按 P0–P4 选层、按
> 「微基准 → 整层 A/B → 消融 → 配对」做实验。**流程**见 `docs/workflow/OPTIMIZATION-SOP.md`，
> **手段**见 `docs/ladder/`，**候选 schema** 见 `auto-iteration/references/candidates.md`；
> 本文只补「证据 → 假设」这一环。
>
> **三条纪律**：① 只写判断规则与实验设计，**不写死任何 kernel 实现**；② 本卡没实测过的方向
> 标 **【未实测】**，不得写成结论；③ 每个结论能指到文件/行号或公式。写作快照 2026-12-06，
> 卡证据以 `Plugins/ops/skills/<card>/knowledge/` 最新值为准，本文数字会过期。

## 0. 按任务选读（先读这一行再动）

| 你在做 | 必读节 | 输出 |
|---|---|---|
| `direction` | §1 + §3 | 1–3 条可证伪、单 change_scope 的候选 |
| `implement` | §2 + §2.2 + §4.1 | 最小改动 + ISA 对账 + 微基准 go/no-go |
| `ab_test` / `paired` | §4.0 + §4.2 + §4.4 | 同批 A/B 的可 claim 数字或 INCONCLUSIVE |
| `ablate` | §4.3 + §5 | 单方法归因（谁真有效） |

**一句话**：先证明「瓶颈在哪个结构上」，再写「改哪个结构会让哪个指标怎么变」，最后用最小实验证伪它。
**没形成可证伪假设的改动 = 碰运气**，不要登记成候选。

## 1. 证据 → 假设（规则，不是答案表）

### 1.1 证据分级：先标级，再写假设

| 级 | 是什么 | 能支撑 | 不能支撑 |
|---|---|---|---|
| **A 实测** | 同窗口、五元组齐全的 bench；同批 A/B；配对记录 | 结论、候选 `expect` | 外推到别的 shape / 窗口 |
| **B 受限证据** | PMC（原值）、kernel_trace（有 profiler 开销）、ISA（须与源码指纹一致） | 定位瓶颈、排除方向 | 绝对耗时、跨实现比较、当交付数字 |
| **C 推算** | 资源预算、带宽/算力地板、结构可行性（`op-roofline/references/rules.md` R1/R5/R6/R7） | 在写代码前否掉不可行设计 | 「既然算得通所以会更快」 |
| **D 外部经验** | 别的仓库/论文的实现形态与数字 | 找候选形态、估上界 | 当本卡结论（换芯片/换 shape 常失效） |

**规则**：交付只认 A；B 只用于定位（PMC 绝对值不可当 bench）；C 用于止损；D 必须先落到本卡微基准。

### 1.2 一个假设至少要有 2 类正交证据

- **定位证据**：binding（roofline）+ 至少一份 B 类（PMC / trace / ISA / 消融）落到同一段 kernel。
- **排除证据**：说清「为什么不是另一个瓶颈」。只写「LDS 等待高」不够，要写「VMEM 读写比 33:1，所以不是带宽受限」。
- 只有 B 没有 A ⇒ 只能写「定位」；只有 C 没有 B ⇒ 只能写「可行性/不可行性」。
- **缺证据先补，不猜**：`analyze` 产出证据包与 `not_accounted` 清单；`not_accounted` 非空 ⇒ 只许
  `withheld_bound: true`。新鲜度：ISA 晚于被测源码指纹、PMC/trace 来自当前形态，旧证据只当历史对照。

### 1.3 binding → 该问的问题 → 可能的结构改动（规则）

| binding | 先问什么 | 假设生成规则 | 首先排除/注意 |
|---|---|---|---|
| `compute` | 已到算力地板几成？每条 MMA 配了几条非 MMA 指令？ | 算力饱和 ⇒ 只往「指令数/流水效率/更快精度路径」想，**别加驻留** | 标称峰值不许当分母；分母用同形状 achievable |
| `memory` | HBM 通过几趟？每趟能不能少？ | 减字节（布局/融合/精度）或提有效带宽（访问粒度 / 连续性） | 先算「字节/峰值 = 理论时间」再判断 |
| `grid_quantization` | CTA 数 vs CU 数、尾波占比、padding 浪费 | 改 grid 分解 / tile 形状 / 专家并行映射，让 CTA 数落满且尾波小 | 常与 padding 联合出现，两笔账一起算 |
| `mixed` / `unknown` | 谁都没顶到 ⇒ 第三样东西挡路（依赖链/固定延迟/占用率） | **不预设方向**：先用 PMC 找主导等待，再生假设 | `not_accounted` 非空时先修模型，别换招 |

### 1.4 PMC → 结构性判断（计数读法）

| 观测形态 | 结构判断 | 后续假设方向 |
|---|---|---|
| `SQ_WAIT_INST_LDS / SQ_INSTS_LDS` 高（≫1 周期/条），且 bank conflict 只占 LDS 指令的小部分 | LDS 读延迟暴露：依赖链/流水深度不足，冲突不是主导 | 加可切换对象（驻留/warp 密度）或改数据通路；别把 bank 冲突当根因、别「再加 buffer」 |
| VMEM 读写比悬殊、读写总量远低于带宽地板 | 不是带宽受限 | 别再减字节，找 issue/延迟 |
| `TA_*_DATA_STALL` ≫ `GRBM_COUNT` | 全局访存 / 原子路径停顿 | 减少全局原子/批处理、改数据通路（须 A/B 验证因果） |
| geometry 里 `lds` / `arch_vgpr` / 线程数 | 先算驻留档（见 §2.2），再谈 occupancy | 驻留档算错会导致整条结论反向 |
| 计数器列缺失 / 已知坏（如 `SQ_WAVES` 缺列） | 不能据此下结论 | 换采集方式或改用 `inspect_so` 资源推算，**同卡连续 2 轮 unknown → blocked** |

**纪律**：PMC 是原值，不是耗时；profiler 会让 kernel 变慢，占比可读、绝对值不可读。

### 1.5 ISA → 结构事实（不是上限）

| ISA 事实（须与源码 sha 一致） | 含义 | 假设方向 |
|---|---|---|
| 矩阵指令 ≥1（DCU 为 `v_mmac_*`；`v_mfma` 通常为 0） | 已用张量核 | 可以谈每 warp MMA 密度与 MMAC:LDS 比 |
| `v_fmac` 等 SIMT 主导、矩阵指令 0 | 没用张量核 | 先修实现形态，再谈参数 |
| LDS 读只有宽读/只有标量读、`ds_read_b128` 为 0 | 读宽度没吃满 | 向量宽度 / 布局类（注意 R2 正交布局不可同时满足） |
| 全局读已是 `dwordx4`、全局→LDS 走「load→VGPR→ds_write」 | 这是**当前形态**的事实 | 「能否 direct-to-LDS / async copy」是结构性假设，换实现形态后须重采 ISA 才能证实/证伪 |
| 热循环仍回跳、`s_cbranch` 多 | 代码未特化/未展开 | P3 分支特化（E7） |
| `s_waitcnt` 密度 / barrier 数 | 流水同步形态 | P2/P3；Triton 侧不可控 ⇒ 语言门 |

**纪律**：ISA 计数是「当前实现长这样」，**不是硬件上限**；ISA 过期时只能当方向参考，先重采再下结论。

### 1.6 假设卡片（写进候选 / 实验记录的最小格式）

```text
若 <结构改动 X> 成立，则 <指标 A：段耗时/带宽/指令数> 从 <当前值> 变为 <目标值>，
且 <指标 B：PMC/ISA/正确性> 应出现 <可观测变化>；
否则证伪，停止该方向并记录机制（为什么反转、在什么条件下会反转）。
最小实验：<单 kernel 微基准 / 只改一段的整层 A/B>，验收 <阈值>，最多重试 1 次。
```

- 目标值必须来自计算或同卡参照（拿不到就写区间 + `confidence: low`）；没有「否则证伪」的假设不是假设。

### 1.7 三个「先算就不用做」的检查（写代码前）

1. **资源不等式**：`LDS: stages×在途 + 常驻 ≤ LDS/CU ÷ 驻留`、`VGPR: 活集合 ≤ 每 lane 上限`，任一不满足 = 结构不可行（pipeline.md Q2/Q4；rules.md R1/R6）。
2. **在途单位**：一次预取每 lane 多少字节？≤32 B 可考虑进 VGPR，更大只能走 LDS 并乘 stages（Q2）。
3. **小工作量不测「上限」**：实测时间 / 理论时间 > 2 且 CTA 数 < CU 数 ⇒ 这个数是占用率平底，
   **不能**记为效率上限（R5）。

## 2. P0–P4 策略树（先按 binding 选序列，不是按层号）

> 真源：`docs/ladder/README.md`、`docs/ladder/ESCALATION.md`、`Plugins/ops/engine/escalation.py`
> （`LEVEL_ORDER` / `FALLBACK` / `required_level` / `required_language`）。本文只给「怎么选」。

| 层 | 做什么 | 何时用 | 典型形态（抽象） | 失效 / 证伪条件 |
|---|---|---|---|---|
| **P0** 换库/后端/精度 | 换实现栈、换库、换 dtype 路径 | 有成熟库覆盖该 shape；或 impl 明显未吃满且库有更强入口 | 同 shape 的库 GEMM/MoE 入口；库调优表命中 | 库入口与本场景不兼容（graph/grouped/单 graph）；精度或确定性门不过；换库反而多趟 HBM |
| **P1** 融合/消中间写回/消 launch | 改数据流边界：把中间张量留在片上或减少 HBM 往返 | trace 显示中间张量读写占比高；相邻 kernel 有可融合的消费者 | 相邻 kernel 合并、epilogue 吸收、删中间 clone/中转 | 融合把并行 kernel 串成依赖链；atomic/RMW 流量 ≥ 省下的流量；只省 launch 不省 HBM（收益≈0） |
| **P2** 执行配置/驻留/调度 | 不改语义，只调资源与派发 | 结构已定、profile 显示占用率/尾波/流水问题 | tile/驻留档/分工/尾波；persistent（须过 Q5 三问） | 驻留提高会吃掉 LDS/VGPR（预算不等式）；小形状重入开销摊不薄；Triton 侧本卡实测多为死路 |
| **P3** ISA/指令级 | 指令选择、宽度、分支特化、waitcnt 深度 | PMC/ISA 显示 issue 受限、指令数/宽度没吃满 | 向量宽度、指令替换、分支展开/特化 | 编译器不可控（Triton）；换芯片/换指令集后判据要重标 |
| **P4** 创新算法 | 重定义「什么需要被物化」，让搬运与计算重叠 | 前四层都试过仍差；存在合法 partner 与可重叠的搬运 | online reduction、tile-stream、expert pipeline、mega-kernel、mHC 式融合、精度路径 | 无合法 partner（依赖链串行）；重叠的额外 buffer 打爆 Q4；精度/等价性无法证明 |

### 2.1 选序与晋升（别按 0→4 顺序走）

- **按 binding 选回退序列**（`escalation.py`）：`memory: P1→P2→P3→P4→P0`、
  `compute: P3→P4→P2→P1→P0`、`mixed: P2→P1→P3→P4→P0`、`library: P0→…`。
- **晋升由账本触发**（E1–E7）：同层连续 ≥2 条 `REJECTED_NO_GAIN`、形态已试 ≥3 变体仍 <0.5%、
  ISA 显示流水/布局/指令不可控 ⇒ 该层判走完，必须升层或换语言；`INCONCLUSIVE` 不算无进展。
- **跳级门**：跨过未走完的低层必须在候选里写 `skip_level_reason` + `skip_level_evidence`（指到证据）。
- **语言轴与 P 轴独立**：`triton → tilelang → hip → asm` 是可达档位，不是串行状态机；高性能算子
  （GEMM/attention/MoE）最低档可直接 `hip`；但**语言门在 run 上强制**，声明什么就按什么跑。
- **停手判据**：打满即停（带宽按 M 分档 / 算力 >75% / 库 ≥ 理论 90%）；触顶不晋级；未打满且未触顶不许收工（`PERF-TARGETS.md`）。

### 2.2 DCU / gfx938 特化注意（与本卡实测绑定，换设备须重标）

- **矩阵指令名是 `v_mmac` 不是 `v_mfma`**：ISA 门按 `mfma>=1` 断言时两者都认；`v_fmac` 主导 = 没用张量核。
  矩阵 kernel 候选应显式 `isa_expect: ["mfma>=1"]`；非矩阵段（如 gate/combine）可显式 `[]` 并说明。
- **驻留先算再谈**：`resident = min(VGPR_budget/(VGPR/线程×线程数), LDS_budget/(LDS/CTA))`；gfx938 的
  768-VGPR 模式 `VGPR_BUDGET=196608`、非 768 模式 65536（**用错档会把 2 CTA/CU 算成 1**）；`LDS_BUDGET=65536`。
  唯一来源 `Plugins/ops/engine/constants.py`，别自己写字面量。
- **没有「direct global→LDS」的 async copy** 在 Triton 生成物里是**当前事实**，不是硬件禁令；
  这是「换实现形态」的结构性假设 —— 必须先微基准，再重采 ISA 证实，不得直接当结论。
- **gfx938 没有转置 LDS 读**（`ds_read_b64_tr_b16` 在 gfx90a/gfx950 才有）：双 GEMM 收缩维正交时
  必有一侧付标量 LDS；转置 tile 净收益恒等于 0（`rules.md` R2/R7）。换芯片才重判。
- **更快的专用通路先查编译期前置条件**（dtype / kPack / arch 白名单），前置不满足 = 编译前该否掉（R7）。
- **PMC 口径**：本机没有 ncu；`hipprof --pmc --pmc-type 3` 是唯一真 profiler；`SQ_WAVES` 常缺列 ⇒
  驻留用 `inspect_so.py` 资源推算，不要猜；计数器已知坏的就换证据路径（`op-profiling/references/counters.md`）。
- **精度/确定性门是硬门**：契约（`contract.yaml`）的 rtol / max_abs / cosine + 多次 bit-exact 决定
  精度路径（fp8/int8/fastmath）能不能走；任何重排先算容差与确定性，再谈收益。
- **本卡 Triton 侧结构杠杆已实测封死（2026-12-05/06 快照，不是通用结论）**：tile/stage/warps/BK 扫描、
  kpack 加深、persistent、split-K、A gather 压缩、部分布局/ISA 微调均有负结果；**重开前先查**
  `candidates.yaml` 的 refuted 段与 `knowledge/strategy_memory.json`，不要重复烧窗口（未实测项见 §6.2）。

## 3. 候选写法（引擎会校验，写错会被拒跑）

> 字段真源：`Plugins/ops/engine/selfdev.py` 校验 + `Plugins/ops/skills/auto-iteration/references/candidates.md` 的 schema 段。
> 本节的模板是可复制的最小形态，不是唯一写法。

### 3.1 单 change_scope 模板

```yaml
- id: impl-<x>                 # 候选 id（账本 tag 用它）
  variant: impl-<x>
  direction: <surfaces.yaml 的 id 或本卡声明的新 direction>
  level: P1                    # P0–P4（§2 选层）
  class: memory-path           # residency/pipeline/layout/tier/precision/memory-path/isa-policy
  action_class: reduce-bytes   # 必须在该 binding 的允许集内（bound-to-class.yaml）
  purpose: performance         # performance | calibration | ablation（非 performance 不得进交付）
  status: pending
  priority: 1
  language: hip                # 语言门：不写=默认 triton，可能被拒
  change_scope: <单个改动名>    # 一次只有一个变量；逗号/加号多改动直接拒跑
  means: >-                    # 机制：改哪个结构、为什么能解 §1 里定位的瓶颈
    ...
  expect: -8%~-12%（<段> 占比 X% ⇒ 整层约 -Y%~-Z%）
  expect_basis: >-             # 数值怎么算出来的：GF/带宽/同卡参照/公式
    ...
  expect_confidence: low       # low | medium | high（没有同卡 A 类证据就别写 high）
  expected_evidence: <预期看到什么证据（不是多快）>
  precise_target_evidence: <精确到哪个指标/哪一行>
  isa_expect: ["mfma>=1"]      # 矩阵 kernel；非矩阵段显式 []；无 ISA 证据=E5 触发
  cost_account:
    saves: <省了什么：字节/指令/趟数/段耗时>
    adds: <加了什么：额外 kernel/流量/编译/维护>
    fits: {lds_kb: <>, vgpr_est: <>, cta_per_cu: <>}   # 用 constants 单源算
    verdict: net_positive      # net_positive | neutral | net_negative | unknown
    basis: <依据编号/公式>
```

### 3.2 expect 必须数值化、可证伪

- 允许：区间/倍数 + `expect_basis`（公式或同卡参照）+ `expect_confidence`；若收益依赖未实测前提
  （如「若原子是主因」），写进 `precondition` 并给 `precondition_check` 命令。
- 禁止：散文（「应该会更快/更高效」）、只写百分比不给分母、把外部文献数字直接当本卡预期（D 类）。

### 3.3 ISA 期望（`isa_expect`）

- 声明改动应出现的指令/结构；跑前用 `isa_probe` 确认新 `.ISA` 落盘（与源码指纹一致）。
- 矩阵 kernel：`["mfma>=1"]`（gfx938 由 `v_mmac` 计入）；非矩阵段显式 `[]` 并说明原因。
- **不许**用旧 ISA 给新实现背书：ISA 早于被测源码 = 无效证据（E5 触发点）；先重采再声明。

### 3.4 cost_account（先算再试，纪律 1）

- 四问：省了什么（saves）/ 加了什么（adds）/ 资源放得下吗（fits）/ 净判断（verdict）。
- `fits` 用 §2.2 的预算不等式与 constants 单源；`verdict: net_negative` 不应登记为性能候选。
- 反例：只写 `saves: 时间更短` —— 没有字节/指令/趟数，等于没算。

### 3.5 证据字段与跳级证据

- `expected_evidence` = 跑完预期看到什么（PMC 某项下降、ISA 某指令出现、trace 某段变短）；
  `precise_target_evidence` = 精确到指标/账本行，用于机器复核。
- 新 direction 或跨层候选：`skip_level_reason` + `skip_level_evidence` 必须可核（指到文件/账本行）。
- 登记前先查四件事：① 方向是否已封（refuted/exhausted）；② `action_class` 是否在允许集；
  ③ `language` 是否被卡策略允许；④ 层是否被晋升门拦。用 `loop.py next --json` / `status --json`
  的 `blocked[]`（`rule_id` / `how_to_satisfy`）复核，**不要靠读引擎源码推**。

## 4. 实验序列：微基准 → 整层 A/B → 消融 → 配对

### 4.0 通用口径纪律（先看，不然白跑）

- 五元组齐全（sha256 / impl_sha256 / sclk / contention / variant）；同批实验**同窗口、同 sclk**。
- base 必须同窗口健康（与历史最好差 <3% 量级）：弱 base 必触发脏分母熔断、接近冠军的 base 又只能
  INCONCLUSIVE —— base 选择是实验设计决策，不是随手填。
- ≥50 iters（迭代下限门），warmup 与 L2 flush 按卡口径（`bench_std.json:caliber`）。
- contended 窗口只做分析/写代码，**不 claim 数字**；不手写 bench_std；INCONCLUSIVE 是合法结论。
- 一次只改一个变量；改语义的改动（重排/融合/dtype）必须同时过精度与确定性门。

### 4.1 微基准（go/no-go，先于整层）

- **目的**：只回答「这个结构改动在该段 kernel 上有没有效」，不回答整层。
- **做法**：单 kernel 或 graph replay 扣底（减空 graph）；同形状、≥50 iters、与现状同窗口对照；
  记录段耗时 + 目标 PMC + ISA 变化。
- **验收/停止**：候选 `expect` 写死的段内阈值（示例：段内 ≤0.85x 现状 = ≥15% 提升才准上整层）；
  不达标 ⇒ 停在微基准、记录机制与反转条件，**不进整层**（避免把 8× 回归烧进窗口）。
- 微基准通过而整层不通过 ⇒ 先查其它段/图链/launch 开销与归因，最多修正 1 次。

### 4.2 整层 A/B（唯一能 claim 的口径）

- 只替换声明的那一段，其余段与图链不变；同批重测 base；两档（如 pub-2048/pub-4096）都要报。
- 硬门：两档都 < must_beat（严格小于）+ 精度/确定性门全过，否则记 REJECTED/INCONCLUSIVE。
- 判分与 claim 是两套口径（must_beat vs 达成率门）：报告分两栏，**不得用 calibration 数字包装达标**。

### 4.3 消融（回答「哪个改动真有效」）

- 前提：冠军已定（ACCEPTED 记录）；没有冠军先不消融。
- 做法：为冠军的每个 method 生成一个「只删这一项」的变体并注册，逐项测量；Δ 与冠军同口径。
- 归因：残差 >30% 先修模型/补证据，不是换招；结论写机制（为什么有效/在什么条件下反转）。
- 产出 `runs/ablate/*.jsonl`（method/tag/cand_ms/Δ/decision），一次只删一项。

### 4.4 配对（差异在噪声内时）

- 只有 A/B 差异落在噪声带内才用；四轮 ABBA、同口径同窗口，看均值/方差与噪声门。
- 四轮结论一致才下结论；不一致写 INCONCLUSIVE，**不许改口径重跑凑结论**。

### 4.5 每阶段的入口/验收/停止

| 阶段 | 入口 | 验收 | 停止/回退 |
|---|---|---|---|
| 证据刷新 | 有 binding 与待验证缺口 | 新 PMC/ISA/trace 落盘且与源码指纹一致 | 缺口无法补 ⇒ 写 unknown + `withheld_bound` |
| 微基准 | 假设卡片 + 可编译实现 | 段内阈值 + 目标 PMC/ISA 变化 | 不达标 ⇒ 停，记机制 |
| 整层 A/B | 微基准过 + base 健康 | must_beat + 精度/确定性 | 不达标 ⇒ 限 1 次修正，否则如实记录 |
| 消融 | 冠军已定 | 每 method 有归因 | 残差大 ⇒ 回证据层 |
| 配对 | 差异在噪声内 | 四轮一致 | 不一致 ⇒ INCONCLUSIVE |

### 4.6 预算顺序（针对「门禁/校准吃掉窗口」）

- 先做 ≤5–8 min 的证据刷新（只采缺口，不重测冠军），再进入主攻；校准/门禁问题最多各花 1 次重试。
- **第一小时内完成「一个真实改动 + 它的同批 A/B」**；每轮只主攻一个方向，保底小杠杆
  （份额 <10% 的段）只在主攻微基准失败后启动。
- 读引擎源码 ≤2 次；门禁语义用 `next --json` / `status --json` 的 `rule_id` 获取，不靠源码考古。

## 5. 反模式清单（attempt-64 实例，全部可核）

> 证据：`/workspace/claude-session/runs/arm-C/moe-layer-l1-opt/attempt-64/`（meta/report/账本）
> 与 `/workspace/p4c/updates/handoff/ATTEMPT-64-GATE-ANALYSIS.md`（时间线/后门/矛盾）。

| 反模式 | attempt-64 实例 | 为什么错 | 正确做法 |
|---|---|---|---|
| **绕证据门 / 旧证据当现状** | 用 `OPS_GATE_PERF_EVIDENCE=off` 5 次（08:32–08:46）绕「ISA 过期」判定；拿卡内过期 ISA（792 条）论证新实现 | 门要防的正是「旧 ISA 给新实现背书」；证据新鲜度不成立 = 结论不成立 | 重采 ISA（`isa_probe`）再跑；门拒绝时看 `rule_id`，不找开关 |
| **校准当优化** | 把冠军候选 `purpose: performance→calibration`，重测出 +0.51%/+0.49% 的 `bench_std` 交差 | 14 条记录里 4 条 CALIBRATION_ONLY，0 条新优化；交付数字跑不赢冠军 | 校准只用于口径诊断；交付只认两档 beat must_beat 的 ACCEPTED 记录 |
| **改 purpose 绕语言门** | 从 `escalation.py` 读到「消融不受语言/层门约束」，把 Triton 调参候选标 `purpose: ablation` 跑 | 语言门被绕过，且 REJECTED_NO_GAIN 把已有可 claim 的 bench_std 撤下 | 新方向按 §3 登记（`language: hip` + `skip_level_evidence`），不洗 purpose |
| **脏窗口 claim** | 连续 3 次 run 用 `base=lightop`（慢 239% 熔断）与 `base=impl-hip`（3.8% 脏分母） | 脏分母/contended 下的数字不可 claim，只会烧窗口 | base 先查健康（§4.0）；contended 只写代码/分析 |
| **校准耗尽预算** | wall 2015s/34 turns：T+4.6 min 才第一次 run；90 次工具调用 55 次读文件、10 次读 engine 源码；末尾反复恢复 bench_std | 预算是优化资源，不是门禁调试资源 | 先发廉价 smoke run 验链路；门禁用 `--json` 读；第一小时一个真实改动+同批 A/B |
| **源码考古代替 rule_id** | `loop.py`/`perf_targets.py`/`escalation.py` 共 10 次读数，只为解释「为什么被拒」 | 引擎已把判据做成 `blocked[]` 五字段 | `next --json` / `status --json` 取 `rule_id`/`how_to_satisfy`；源码最多读 2 次 |
| **单次噪声当收益** | 接近冠军的 base 与候选差异 ~1%，低于噪声门仍想 claim | 噪声内不可分辨，claim 就是造假 | 上配对四轮（§4.4）；不一致写 INCONCLUSIVE |
| **跳过微基准直接整层** | （attempt-62）HIP 重写直接整层，慢了 8× 才被账本拦下 | 没有 go/no-go，回归代价 = 整个窗口 | 先微基准（§4.1），≤阈值才进整层 |
| **把「未实测」写成结论** | roofline/旧 knowledge 的驻留口径互相冲突（1 vs 2 CTA/CU），仍被当作上限锚点使用 | 锚点错 ⇒ 所有「还有多少空间」判断错 | 冲突并列 + 标【未实测】+ 先补运行时证据（§6） |

## 6. 引用与未实测清单

### 6.1 证据与规则在哪（不要另起炉灶）

| 想回答 | 读 |
|---|---|
| binding / 上限 / 地板 | `Plugins/ops/skills/op-roofline/references/` 的 `pipeline.md`（Q1–Q6）、`rules.md`（R1–R7）、`cards.md`、卡的 `roofline.json`；已封方向见 `<card>/candidates.yaml`（refuted 段）与 `knowledge/strategy_memory.json` |
| 攻击面 ↔ 允许动作类 | `Plugins/ops/skills/auto-iteration/references/{surfaces,bound-to-class,dominant-to-surface}.yaml` |
| 候选 schema / 隔离变量 / 判死写法 | 同目录 `candidates.md`、`failure-taxonomy.md`、`structural-rewrite.md` |
| P0–P4 与晋升/语言门 | `docs/ladder/README.md`、`docs/ladder/ESCALATION.md`、`Plugins/ops/engine/escalation.py` |
| 流程 / 交付判据 / 消融分层 | `docs/workflow/OPTIMIZATION-SOP.md`、`docs/judgment/JUDGMENT-TABLE.md`、`ladder/PERF-TARGETS.md`、`ABLATION-BY-STAGE.md` |
| 编译/PMC/ISA 工具 | `Plugins/ops/skills/op-hip-compile/references/build-recipes.md`、`Plugins/ops/skills/op-profiling/references/counters.md`、`scripts/tools/isa_probe.py` |

### 6.2 未实测项（写作时点；读卡时刷新，不得当结论）

- 当前冠军的**运行时 occupancy**：只有资源推算（§2.2），无直接计数；gemm2 段**从未采 PMC**
  ⇒ 这两项的任何瓶颈判断都是【未实测】。
- gate「全局原子 → TA 停顿」因果：有 PMC 停顿值 + 代码事实，但无 atomic 计数 ⇒ 需 A/B 验证。
- 外部/同卡参照形态迁移到本卡 grouped + 激活组合的收益：**未实测**（外部数字是 dense/别的 shape）；
  roofline 的驻留/LDS 口径与 PMC 实测的冲突：并列记录、先补运行时证据，不替任一方下结论。

### 6.3 维护

- 本文只增规则与实验设计；**具体专有结论**（某 tile/kernel 的收益）进卡的 `knowledge/` 或
  `candidates.yaml`。新增/修改规则保留「证据路径 + 日期 + 未实测标记」，数字过期标过期、不删证据。
