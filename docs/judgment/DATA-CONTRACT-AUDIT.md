# 数据契约审计 · 打架 / 缺失 / 结构化不良

> 目的：找出"同一个概念有多种表示"和"字段根本不存在"的地方。
> 这些是**结构性隐患**——不是某个 bug，而是每次改动都会踩的坑。
> 审计方式：全仓 grep + 288 条账本统计 + 读关键文件。

**目录**

- [一、打架（同一概念多处定义）· 7 处](#一打架同一概念多处定义-7-处)
- [二、缺失（字段根本不存在）· 6 处](#二缺失字段根本不存在-6-处)
- [三、结构化不良（有字段但形态差）· 5 处](#三结构化不良有字段但形态差-5-处)
- [四、修复优先级](#四修复优先级)
- [五、验收判据（数据契约层）](#五验收判据数据契约层)

---

## 一、打架（同一概念多处定义）· 7 处

### ① 阶段判定有两套

| 位置 | 实现 |
|---|---|
| `engine/ctx.py:250` | `derive_phase(card)` — 一套完整推导 |
| `engine/loop.py:3001` | `_stage_by_plan` + 三行三元表达式 |

**后果**：`status` 显示的阶段与 `toolbox.render(card, stage)` 用的 stage 可能不同 →
推荐的工具与实际阶段不匹配。

**修法**：只保留 `derive_phase`，loop 读它的结果。

---

### ② 基准有两个数

| 来源 | 值 |
|---|---|
| `baselines/base.json` | `ms = 0.1864`（impl-a） |
| `knowledge/best_known.json` | `0.1824`（event_isolated，50 iters） |

**后果**：判定用前者、沉淀用后者 → 39 条 `ACCEPTED_VS_TASK_BASELINE`。

**修法**：拆成 `task_baseline` / `current_champion` 两个字段，语义写进 schema。

---

### ③ roofline 有两种 schema

```
op-moe-layer-l1:   card / shape / flops / bytes / ai / ridge / bound / primary_metric / floors / t_floor_us
op-gemm-bf16:      op / family / status / bound_by_regime / peak_gbs / peak_tflops_bf16 / unknowns
op-mqa-logits:     op / family / status / note / peak_gbs / peak_source / bound_by_regime / unknowns
```

**数据**：8 张卡有 roofline.json，**只有 1 张有 `binding`**（method_options 靠它选方向）。

**后果**：7 张卡的"选方向"永远走不通。

**修法**：统一 schema（`binding` / `ceiling` / `layer` / `evidence` / `pmc_crosscheck`），
旧格式加 `schema_version` 并由 derive 迁移。

---

### ④ 候选"能不能跑"有两套判据

| 函数 | 检查 | 用途 |
|---|---|---|
| `premise_hard_problems(card, c)` | 硬前提 | ④ 之前剔除 |
| `preflight(card, c)` | 预检问题 | fix 分支 |

**后果**：坏候选被前者剔除后，后者永远看不到它 → `fix` 不可达（已修但两套仍在）。

**修法**：合并为 `candidate_blockers(card, c)`，返回 `{hard, soft}`，两处共用。

---

### ⑤ 工具描述有三处

| 位置 | 内容 |
|---|---|
| `CLAUDE.md` 工具表 | 18 个工具 + 优先级顺序 |
| `status` 的「工具」行 | 当前 stage 对应 1 个 |
| MCP `@mcp.tool()` docstring | 工具真实描述 |

**后果**：三处可以不同步（今天已经出现过 `engine_status` 抢位）。

**修法**：MCP docstring 为单一源，其余两处渲染自它。

---

### ⑥ shape 字段有四种写法

`loop.py:755` 注释自己承认：

```python
"""这个 run 对应哪个 shape（优先级：run.shape > ab.shape > shape_names[i]）"""
sh = run.get("shape") or run.get("shape_name") or run.get("uuid")
```

**后果**：跨档对比、按档聚合都可能取错。

**修法**：写入时统一 `shape.uuid` + `shape.name`，读取只认一个。

---

### ⑦ decision 用字符串前缀判断（11 处）

```bash
grep -c 'startswith("ACCEPTED")' → 11 处
```

**后果**：加一个新 `ACCEPTED_*` 就可能有 11 处漏改（`ACCEPTED_VS_TASK_BASELINE` 就是这么漏的）。

**修法**：decision 改枚举 + `decisions.py` 提供 `is_accepted()`，禁止裸 `startswith`。

---

## 二、缺失（字段根本不存在）· 6 处

| # | 缺什么 | 影响 | 证据 |
|---|---|---|---|
| 1 | 账本无 `level`（P0–P4） | 层覆盖无法统计 | 288 条全无 |
| 2 | 账本无 `backend`（triton/hip/vendor-lib） | 语言选择无法审计 | 同上 |
| 3 | `candidates.yaml` 无 `level` / `source` / `trigger_metric` | 候选无法追溯到方法选择 | 7 条候选只有 direction/priority |
| 4 | `surfaces.yaml` 无 `level` | 15 条手法无法按层归类 | grep `level:` = 0 |
| 5 | `must_beat` 无出处 | 门槛是拍出来的 | `ctx._must_beat` 读 candidates，但 pub-4096=0.288 全仓无源 |
| 6 | 无 `reason_code` | why 是自由文本，无法聚合/去重 | `nextstep.py` 无 reason_code |

---

## 三、结构化不良（有字段但形态差）· 5 处

### ① `why` 是长句散文

长度 100–200 字，混了"结论 + 理由 + 建议"。无法机读、无法统计"哪类原因最多"。

**修法**：`{code, detail}` 两段——`code` 枚举（如 `NO_CANDIDATE` / `BUDGET_LOW` / `ALL_PREMISE_REJECTED`），
`detail` 保留人读文本。

### ② `blocked_by` 混了三种语义

- 缺题面（"缺 definition.json"）
- 缺字段（"缺 roofline_inputs.json"）
- 不可达（"roofline 自相矛盾"）

**后果**：判断"能不能往下走"要看字符串内容。

**修法**：分 `blocking`（真阻塞）/ `missing`（缺什么）/ `warning`（可信度）。

### ③ stage 用字符串字面量散落

`"has_candidate"` / `"no_candidate"` / `"has_champion"` 硬编码在多处。

**修法**：常量类 + 单一枚举。

### ④ 账本记录字段不齐

288 条里 `class` / `action_class` 全空，`base_source` 有 70 条为 `?`。

**修法**：写入时 schema 校验，缺字段直接拒写（fail-closed）。

### ⑤ `impl` 字段可以指向任何 py

`impl-d` 曾指向 `bench/ab.py`（计时循环，不是算子实现），却通过了所有门。

**修法**：`impl` 必须解析到卡内 `impl_*.py` 且含算子入口函数；`promote` 硬门校验。

---

## 四、修复优先级

| 级别 | 项 | 理由 |
|---|---|---|
| **P0** | ①②④（基准、候选判据、roofline schema） | 直接决定"数可信不可信" |
| **P1** | 缺失 1-4（level/backend/source/trigger） | 不补则 P 层永远统计不出来 |
| **P1** | ⑦ decision 枚举 + ⑥ shape 统一 | 防止"加一个值漏 11 处" |
| **P2** | ①③⑤（why code、blocked_by 分层、stage 常量） | 可维护性 |
| **P3** | ⑤ 工具描述单一源 | 已经踩过一次，但不致命 |

---

## 五、验收判据（数据契约层）

| 项 | 判据 |
|---|---|
| 打架① | `grep -c "_stage_by_plan" loop.py` = 0 |
| 打架② | `base.json` 里同时有 `task_baseline` 和 `current_champion` 两个字段 |
| 打架③ | `8/8` 卡有 `binding` 且 `schema_version` 一致 |
| 打架④ | 全仓只有 1 个 `candidate_blockers` 定义，两处调用 |
| 打架⑥ | `grep -c "shape_name"` = 0（读路径） |
| 打架⑦ | `grep -rc 'startswith("ACCEPTED")'` = 0 |
| 缺失1-2 | 新账本记录 100% 含 `level` + `backend` |
| 缺失3-4 | `surfaces.yaml` 每条有 `level`；候选带 `source` |
| 缺失5 | 每个 `must_beat` 能指出出处（文件 + 行 + 生成时间） |
| 缺失6 | 每条 `why` 有 `code` |

---

*这份审计不涉及具体 bug 修复，只界定数据契约。改代码时按它收敛，不新增第二套表示。*
