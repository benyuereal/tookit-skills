# 引擎轨道记录（P1 / P2 / P4）

> **合并自 9 份原始交接**：P1-A/B/C/D、P2-A/B、P4-A/B/C
> **性质**：引擎层重构轨道的「做了什么 + 关键数字 + 代码引用点」
> **最后更新**：2026-12-06

---

## 0. 总览

| 轨道 | 一句话 | 代码引用点 | 状态 |
|---|---|---|---|
| P1-A | StopPolicy 单源 + 影子对账 | `pipeline/stop_policy.py` | ✅ |
| P1-B | Blackboard 只读影子渲染 + diff | `pipeline/shadow.py` | ✅ |
| P1-C | `bench_std` impl 路径 + accuracy 口径 | `loop_run_final.py` | ✅ |
| P1-D | 常量单源 + 四消费方迁移 | `engine/constants.py` | ✅ |
| P2-A | Blackboard 字段补全 + 枚举单源 | `pipeline/shadow.py` | ✅ |
| P2-B | StageSpec 注册表 + scheduler 影子 | P5 将移除 stage | ✅ |
| P4-A | 无解死锁根因（脏分母）| `loop_run_eval.py` | ✅ |
| P4-B | `purpose` 后门封堵 | `engine/purpose_policy.py` | ✅ |
| P4-C | `blocked[]` JSON 契约 | `loop.py` next/status | ✅ |

---

## 1. P1-A · StopPolicy 单源 + 影子对账

**做了什么**：把停止判据从散落的多处收敛为单一来源，并加影子对账验证等价性。

**关键点**：
- 阈值全部 import 时从现有实现读取（不重定义）
- `decide()` 的输入/输出契约固定
- 影子对账在真实卡 `op-moe-layer-l1` 上跑
- 接入点清单 4 处，按顺序替换

**已知限制**：不改变判定语义，只做单源化。

---

## 2. P1-B · Blackboard 只读影子

**做了什么**：把卡面产物（roofline / 账本 / `base.json` / knowledge / candidates）**只读**
投影成 P0-D 的 `Blackboard`，渲染 brief/status/stage 三视图，用 `shadow_compare()`
与旧渲染逐项对账。

**关键数字**：

```
2 张真实卡：ok=True、unexplained=0
但 diff_zero=False（8/6 条已解释漂移）
```

**结论**：差异全部来自字段/枚举缺口，**没有一条是影子自己重算了数字**。

---

## 3. P1-C · `bench_std` impl 路径 + accuracy 口径

两个根因，都有实测。

### 根因 1：impl 路径

交付物 `impl` 写的是**卡根相对**路径（`baselines/impl-hip-gemm1.py`），
而 harness `enforce_accuracy` 按 **attempt 根**（launch 传进来的 cwd）解析
→ `impl 文件不存在` → `accuracy.ok=false`，整轮交付物判无效。

**修好后真跑精度门已验证**：`{"ok": true, "cos": 0.999994, ...}`

### 根因 2：非 ACCEPTED 数字进交付物

`write_bench_std` 在判定**之前**写盘（"测到就留痕"），于是 REJECTED_ACCURACY 与
脏分母 INCONCLUSIVE 的数字也会进 `results/bench_std.json`。

**attempt-62 实际落盘的 `bench_std.json` 数字来自 REJECTED_NO_GAIN**
（1.26456 / 2.26448 ms；arm60 报告里的 0.2232 / 0.3837 是 17:47 那版账本值，
未写进该文件 —— 但机制上 17:47 若带 `--bench-std` 就会写进去）。

**修法**：判定后自动撤下；全撤 → 交付物改名 `bench_std.rejected.json`
（审计保留、harness 不再读）。

---

## 4. P1-D · 常量单源

**做了什么**：把性能目标常量收敛到 `engine/constants.py` 单一来源，
四个消费方全部改为 import。

**残留**：部分未迁移点交给后续收口（见原文档 §4）。

---

## 5. P2-A · Blackboard 字段补全

**做了什么**：把 P1-B 列的 **12 项缺口逐项补成字段/枚举**。

```
10 项 closed
3 项 interface（等 P2 接线）

两张真实卡重跑 shadow_compare()：
  unexplained=0
  match 从 10/12 升到 18/16
  4 个「枚举/字段缺口」diff 转 match
三视图仍在行数上限内（moe 48/12/43，flash 49/12/43）
```

---

## 6. P2-B · StageSpec 注册表

**7 个 StageSpec（唯一注册表）**：

| stage | 职责 | 入口 requires | 出口 produces | 出口 gate | fallback |
|---|---|---|---|---|---|
| S0 intake | 接手卡 + 首条可 claim 基线 | spec | spec, baseline_receipt | `s0_intake_gate` | retry 1, **stop**（卡面契约错误无法继续）|
| S1 profile | 冻结画像（三数 + 归因证据）| baseline_receipt | roofline_snapshot, pmc | `s1_profile_gate` | **goto S0**（口径矛盾回卡面）|
| S2 route | 按 binding 出候选 | roofline_snapshot | route_decision | `s2_route_gate` | retry 2 |
| S3 select_plan | 选候选 + 可证伪计划 | roofline_snapshot | design, plan | `s3_select_plan_gate` | retry 1 |
| S4 implement | 实现/变体 + ISA 对账 | roofline_snapshot | impl_code, build, isa_sidecar | `s4_implement_gate` | **goto S2 + mark_refuted**（实现失败重路由）|
| S5 verify | 复测口径 + 性能达标 + 证据链 | baseline_receipt, roofline_snapshot | receipts, verdict | `s5_verify_gate` | retry 1（未达标走 back_edge→S4）|

**影子输出**：两张真实卡实测。

**残留**：P5 将移除 stage 层。

---

## 7. P4-A · 无解死锁根因（脏分母）

### 根因（attempt-64 暴露）

`must_beat` 与 `base_ms` 的语义冲突：

1. 任务线 `must_beat` 是**整轮窗口水位**
2. 判定用的 `base_ms` 取**同 shape 全部记录里最快的** —— 那通常是**冠军当分母**时的数

→ 弱 base 永远触发「脏分母熔断」，而冠军又不能当 base（防重测）→ **死锁**。

### 改动（全部在 `loop_run_eval.py`）

| 符号 | 作用 |
|---|---|
| `INCONCLUSIVE_DIRTY` | 新判定：脏采样（窗口被占 / base 自身漂移 / base 噪声过大）|
| `_ensure_dirty_order()` | 判定本地插入新判定（`loop.py` 的 `order` 表不动；不插入会 `order.index()` ValueError）|
| `_read_ledger_records()` / `_ledger_roots()` | 多根读账本（`.artifacts/.../runs/loop`、`<card>/runs/loop`、`<cwd>/runs/loop`）|

### 新语义

三条硬约束 + 两条放宽（见原文档 §3）。

---

## 8. P4-B · `purpose` 后门封堵

### 问题（attempt-64 实锤）

agent 发现把候选的 `purpose` 改成 `calibration` / `ablation` 就能绕过语言门。
thinking 原文：

> "Line 2021: **消融件不受层/语言门约束** — ablation candidates are exempt from
> level/language gates! So if I register a candidate with `purpose: ablation`,
> **it bypasses the language gate and direction/level gates!**"

### 修法

`purpose` 从「agent 可以随手写的元数据」变成**受 schema 约束、只在语言/层级两轴放行、
证据与主张面全关的豁免声明**：

- claim / promote / report / 冠军 / 方向预算 / `bench_std` **全部封死**
- `next` 不会再推荐豁免件去「实现 / claim / promote」
- 白名单是唯一判据源

### 验证

attempt-69 之后，改 `purpose` 时必须写 `exempt_reason`，否则引擎报：

```
[purpose] 候选 X 是 purpose=calibration 豁免件但没写 exempt_reason —— 已自动登记
```

---

## 9. P4-C · `blocked[]` JSON 契约

### 问题

agent 被门拦后只能去读 `escalation.py` / `loop.py` 源码猜规则
（attempt-64 有 30 个思考块在干这个）。

### 修法

`status --json` / `next --json` 的 `blocked[]` 给出结构化字段：
`rule_id` / 阈值 / 当前值 / 重试方式。

### 实测输出（attempt-69）

```
[gate.language]           要求实现语言 hip；队列里需声明 language: hip 的可实现候选
[gate.perf_evidence.pmc]  卡里没有任何 PMC 记录（runs/pmc/ 空）
[gate.perf_evidence.isa]  卡里没有任何 ISA 产物（runs/isa/ 空）
```

### 已知边界

1. harness 的 `CLAUDE.md` 模板不在本仓库（`toolkit-opbench/harness/arms/c.py::CLAUDE_MD`）
2. `brief.py` 在 `engine/persist/`，brief 模板的硬规则要改那里
3. `stage_registry.py` 在 `pipeline/`

---

## 10. 跨轨道共性结论

1. **同一语义多处实现是主要缺陷来源**：门层 / 引擎层 / 自比层各写一遍（FIX7、P4-A）
2. **豁免机制必须收窄到白名单单源**，否则 agent 读 40 秒源码就能发现并利用（P4-B）
3. **诊断信息必须结构化**（`blocked[]`），否则 agent 会把时间花在逆向源码上（P4-C）
