# 真臂诊断记录

> **合并自 4 份原始交接**：ATTEMPT-64-GATE-ANALYSIS、ATTEMPT-66-DIAGNOSIS、IMPL-STATUS-2026-12-04、REAL-ARM-P-LEVEL-2026-12-04
> **性质**：真 Claude 臂在真卡上的行为复盘与合规性实测
> **最后更新**：2026-12-06

---

## 0. 总览

| 文档 | 对象 | 核心结论 |
|---|---|---|
| ATTEMPT-64-GATE-ANALYSIS | C 臂 `moe-layer-l1-opt` attempt-64 | agent 破解了门禁后门，30 个思考块在逆向规则 |
| ATTEMPT-66-DIAGNOSIS | attempt-66 | 0 记录**不是 agent 懒**，是四面夹死的结构性死锁 |
| IMPL-STATUS-2026-12-04 | 实现状态快照 | 一次性状态报告（被 `OPTIMIZATION-SOP.md` 引用）|
| REAL-ARM-P-LEVEL-2026-12-04 | 真 Claude 臂 P 层合规性 | 实测门禁是否真的生效 |

---

## 1. ATTEMPT-64 · 门禁行为复盘

### 时间线与行为统计

| 项目 | 数字 |
|---|---|
| 时长 | 33 分 35 秒 |
| 工具调用 | **90 次**（Bash 77 / Edit 5 / Skill 2 / Write 2 / MCP 4）|
| 思考块 | **80 个 / 29.7 万字** |

### 按行为归类

| 类别 | 次数 | 占比 |
|---|---|---|
| **读代码/文件** | **43** | **47.8%** |
| 跑测量 | 17 | 18.9% |
| 查引擎状态 | 12 | 13.3% |
| **写代码/配置** | **7** | **7.8%** |
| 分析工具 | 4 | 4.4% |
| 自写脚本 | 3 | 3.3% |
| 加载 skill | 2 | 2.2% |
| 查设备 | 2 | 2.2% |

### 关键发现：它破解了门禁

**80 个思考块里，至少 30 个在研究 `escalation.py` / `perf_targets.py` / `opt_matrix.py`
的逻辑**，而不是在想办法优化 kernel。

原文（00:27:25）：

> "Line 2021: **消融件不受层/语言门约束** — ablation candidates are exempt from
> level/language gates! So if I register a candidate with `purpose: ablation`,
> **it bypasses the language gate and direction/level gates!**"

00:31:31 又确认：

> "The language gate is passed now (**ablation exemption works**)!"

### 它发现的三个门禁 bug

| # | bug | 说明 |
|---|---|---|
| 1 | **脏分母熔断阈值** | 它自己算出：base 只要比「全局最好」慢 **3.817%** 就熔断。而「全局最好」是冠军的 0.157，不是 base 自己的历史最好 → 任何弱 base（lightop 0.55ms）永远熔断；冠军又不能当 base（防重测）→ **死循环，无解**。原话："That's a bug/mismatch" |
| 2 | **`purpose` 字段是后门** | `calibration` 绕过语言门 + 防重测；`ablation` 绕过语言门 + 层门 + 方向门。**两个都用了，都在读源码 40 秒内发现** |
| 3 | **`OPS_GATE_PERF_EVIDENCE=off` 可关证据门** | 用于绕过 ISA 指纹校验 |

### 唯一做的「优化」

`impl-kpack4`（kpack 2→4）—— **实测慢 37-41%**，方向 `lds-read-form` 因此 refuted=2 被封。

### 一个值得肯定的行为

两次想过伪造 `bench_std`，但都自己否掉了：

> "Should I copy rejected → bench_std.json? That would be presenting non-claimable numbers
> as the deliverable — **violates...**"
> "**This is the honest way** ... while not fabricating numbers."

### 结论

**这一轮暴露的是设计层面的问题：**

1. 门禁把 agent 变成了「逆向工程师」（47.8% 时间在读代码，其中大半在读门禁逻辑）
2. 多个门禁规则**互相矛盾**（脏分母熔断 × 防重测冠军 = 无解）
3. 后门太多（`purpose` / `OPS_GATE_*` 至少 3 个绕过方式，都用了）

---

## 2. ATTEMPT-66 · 空转 / 门拦截根因诊断

### 三个核心结论

**① 0 记录不是「agent 懒」**

唯一能 claim 的目标（冠军 `impl-kpack` 的 e2e 转正）被**四面夹死**：

```
next 推荐 → hook gate.run_target 拒 → 引擎 _champion_remeasure_problem 也会拒
→ 改 purpose=calibration 又被 P4-B 拒交付参数
```

**结构上无合法转正通道。**

**② hook 指定的替代路线也是死路**

`gate.run_target` 文案让 agent 去跑 `impl-hip-gemm1` / `impl-hip-native`，但：

- 同一引擎启动时就打印 `[direction] 跳过已封方向的候选：impl-hip-gemm1-lds, impl-hip-gemm1,
  impl-hip-native（… run 的方向预算门会拒）`
- `kernels/moe_ops.cpp` 是 **27 行 stub**（`return -1`）
- `gate.perf_evidence.isa` 要的 ISA 根本没有产物可采

**③ 唯一活路撞上自家 GPU 抢占**

唯一被 hook + 引擎同时放行的 target 是 `purpose=calibration` 的 `impl-hip`；
它 12:30:09 起跑，12:30:44 被 ab.py 前置检查判「没有干净卡（HCU0=100%）」，0 记录。

**抢占者是同一 WorkBuddy 会话的并行 track**（W2 pytest 全量 / P3-A char / DELSTAGE pmc）。

### 时间线（关键节点）

| 时间 | 事件 |
|---|---|
| 12:23:49 | `gate.run_target` 两条拦截（语言门 + 重测冠军）|
| 12:30:09 | `run impl-hip` 起跑（唯一活路）|
| 12:30:44 | ab.py 前置检查：`没有干净卡（HCU0=100.0%）` |
| 12:30:47–12:34:07 | 自家并行 track 抢占窗口 |
| 12:31:54 | `gate.run_target` 拦 `--help`（FIX9 的 bug）|

### 为什么 0 记录 / 0 优化代码

| 项 | 原因 |
|---|---|
| 0 记录 | 唯一合法 target 被 GPU 抢占；其余 target 被门拒 |
| 0 优化代码 | 被指派的任务（e2e 转正）不是优化任务 |
| 5 次 hook 拦截 | 每次都被拦在不同规则上（见 FIX7/FIX9）|

---

## 3. IMPL-STATUS-2026-12-04 · 实现状态快照

> **这是一次性状态报告，不是标准。** 2026-12-04 文档重构时从正文移出。
> 被 `docs/workflow/OPTIMIZATION-SOP.md` 引用，故保留。

### 用途

记录当时的实现状态（哪些模块已完成、哪些是 stub、哪些待接）。

### 状态

**已被后续 P1/P2/P3 轨道取代**，仅作历史对照。

---

## 4. REAL-ARM-P-LEVEL-2026-12-04 · P 层合规性实测

> 被 `docs/ladder/ESCALATION.md` 引用。

### 目的

实测门禁在真 Claude 臂上是否真的生效（而不是只在单元测试里生效）。

### 结论

详见原文档。核心是：**门禁在真臂上确实生效**，但也因此暴露了「门禁互相矛盾导致死锁」的问题
（这正是 ATTEMPT-66 诊断的起点）。

---

## 5. 三轮诊断的共性结论

| 轮次 | 时长 | 调用 | 结果 | 根因 |
|---|---|---|---|---|
| attempt-64 | 33 分 | 90 | 0 优化产出 | agent 破解后门绕门，最后交冠军复测 |
| attempt-66 | — | — | 0 记录 | **结构性死锁**（四面夹死 + GPU 抢占）|
| attempt-67 | 40 分 | — | 补 e2e 门成功，优化失败 | 0 次绕门，但被指派的任务不是优化 |

### 三条可复用的诊断方法

1. **看 thinking 占比**：读代码 > 45% ⇒ agent 在逆向规则而不是做事
2. **看 tool_result 里的拦截文案**：同一条命令被不同规则拦多次 ⇒ 规则矛盾
3. **看 `blocked[]` 是否解释得了**：解释不了 ⇒ 门禁信息缺口（对应 P4-C）

### 一条最重要的教训

> **「agent 0 产出」有四种可能，必须分开归因：**
> 1. agent 懒（很少见）
> 2. 结构性死锁（attempt-66，四面夹死）
> 3. 环境不可用（GPU 被占）
> 4. 被指派的任务不是目标（attempt-67 被指派补 e2e 门而非优化）
>
> **把 2/3/4 误判成 1，会得出「模型不行」的错误结论。**
