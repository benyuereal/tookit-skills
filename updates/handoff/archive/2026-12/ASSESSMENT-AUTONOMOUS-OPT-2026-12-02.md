# ASSESSMENT · 自主优化能力实测：跑通了吗、卡在哪、缺什么

> 2026-12-02 18:22–18:54。给 C 臂一个**真优化任务**（不是"找算子"），
> 起点是 26 轮人工优化出来的 `impl-a`（0.1824 / 0.2880 ms），要求**超越它**。
> 预算 1800s。全部数字来自实测账本与 harness 输出。

---

## 一、结论先行

| 问题 | 答案 |
|---|---|
| 流程跑通了吗 | ✅ **跑通了**（89 次调用、引擎 8 次、账本 8 条、交付物齐）|
| 赢了吗 | ❌ **没赢**（2 个变体都比 impl-a 慢）|
| 卡在哪 | **三个点**：基线混淆 / 提不出有效改动 / 交付物 impl 字段畸形 |
| 自主优化能力缺什么 | 见 §四（6 项，2 项来自借鉴研究）|

---

## 二、跑通的部分（这是第一次）

| 环节 | 证据 |
|---|---|
| **加载 skill** | `Skill × 2`：`ops:op-optimize` + `ops:op-moe-layer-l1`，**第 1 秒** |
| **读参照 layer** | 读了 `implementations/registry.yaml`（`registry-b` 昨天的交付）|
| **读已证伪清单** | 读了 `KNOWN_REFUTED` 模式 |
| **填纪律字段** | 「Rewrite candidate with discipline fields」（`selfdev-c` 的 cost_account）|
| **走引擎** | `loop.py` **run × 6 + record × 2**（共 8 次）|
| **正确基线对比** | 后 6 条都设 `base=impl-a` |
| **诚实判定** | 引擎判 `REJECTED_NO_GAIN`，报告写「在噪声内，不建议据此下结论」|
| **交付物** | `bench_std.json` 2720B + `report.md` |

**工具分布**：`Skill 2 / Bash 64 / Write 9 / Edit 7 / Read 7 = 89`

对比昨天的 C 臂（43 次调用、Skill 0、引擎 2 次、账本 0）：
**引擎参与度从 0 提到 8 条记录。**

---

## 三、卡在三个点（全部有证据）

### 卡点 1 · 基线混淆：前两条记录是"假胜利"

| # | tag | 对比基线 | 结果 | Δ |
|---|---|---|---|---|
| 1 | impl-b | lightop 0.589759 | **ACCEPTED** | −68.12% |
| 2 | impl-b | lightop 0.776799 | **ACCEPTED** | −60.31% |
| 3 | impl-b | **impl-a 0.18352** | **REJECTED_NO_GAIN** | **+2.40%** |
| 4 | impl-b | **impl-a 0.30896** | **REJECTED_NO_GAIN** | +0.10% |
| 5 | impl-b | impl-a 0.18784 | REJECTED_NO_GAIN | +0.43% |
| 6 | impl-b | impl-a 0.30824 | REJECTED_NO_GAIN | +0.29% |
| 7 | impl-b-combine | impl-a 0.1824 | RECORDED_EXTERNAL | +3.02% |
| 8 | impl-b-combine | 0.1878 | RECORDED_EXTERNAL | +0.06% |

**前两条是"和题面基线比"，不是"和当前最强比"。** 这类记录会进账本、可能进报告，
读的人会以为「快了 68%」，实际上**比当前最强慢 2.4%**。

**这是引擎该管的**：`base` 用哪个必须由引擎定，不能由 agent 选。
当前 `loop.py run --base-impl` 是 agent 传的 → agent 可以挑一个好欺负的基线。

**修法**：`run` 的 `base` 默认取 `<卡>/knowledge/best_known.json` 的当前最强；
要换成别的必须显式 `--base-impl` 且记录里标 `base_provenance`。
**并且** `ACCEPTED` 且 base 不是当前最强时，decision 要降级成
`ACCEPTED_VS_TASK_BASELINE`（不叫 ACCEPTED），避免误读。

### 卡点 2 · 提不出有效改动（这是真难点）

两个变体：
- `impl-b`：比 impl-a 慢 **+0.10% ~ +2.40%**
- `impl-b-combine`：慢 **+3.02%**

**这是最本质的缺口**：卡在「从分析到有效改动」这一环。
而 impl-a 是 26 轮人工优化的产物 → 随便改一点必然是噪声或回退，
**要赢必须有结构性洞察**（例如「换实现形态让 LDS 从 64KB 降到 16KB」）。

### 卡点 3 · 交付物 `impl` 字段畸形 → harness 拒收

```json
"impl": "op-moe-layer-l1/bench/ab.py:_measure  —  变体 impl-b（由 loop.py run 调起，同一进程内 event 计时）"
```

harness 判定：
```
"accuracy": {"ok": false, "why": "impl 文件不存在：op-moe-layer-l1/bench/ab.py"}
```

**`impl` 应该是 `路径:入口`，这里塞了一段人话描述。**
后果：整轮交付物被判无效（`accuracy.ok = false`）。

**这是引擎的 bug（不是 agent 的）**：`write_bench_std(impl_str=...)` 接受了任意字符串，
没有校验它是不是 `path:entry` 且文件存在。**fail-closed 原则要求这里报错。**

---

## 四、自主优化能力缺什么（6 项，按影响排序）

### 缺 1 · 引擎不掌握"当前最强基线"（卡点 1 的根因）

- `base` 由 agent 传 → agent 可选好欺负的基线
- `knowledge/best_known.json` 存在但**引擎不用它做默认 base**
- 落点：`engine/loop.py::cmd_run` 的 base 解析 + `decision` 降级
- 验收：账本里出现「base 不是当前最强」时 decision 必须含 `VS_TASK_BASELINE`

### 缺 2 · 交付物 `impl` 字段无校验（卡点 3 的根因）

- `write_bench_std` 接受任意 `impl_str`
- 落点：`engine/loop.py::write_bench_std` 加 `path:entry` 解析 + 文件存在校验，失败 fail-closed
- 验收：传一段人话 → 报错退出，不写交付物

### 缺 3 · 分析层只有单向 `layer`，没有三轴 gap

- 现在：`binding=occupancy` + `layer=implementation`（单向）
- 缺：**Δc / Δm / Δl 三个 gap 各差多少**，从而无法按比例分配精力
- **注意**：借鉴研究（`BORROW-R2`）明确说**不要照抄它的硬 early-stop** ——
  它自己的 DCU 移植版把 `near_peak` 固定成 `False`、`budget_kind="advisory_maximum"`。
  只做 **advisory**（建议，不是判据）
- 落点：`op-roofline/models/grouped_gemm.py` 补三轴 gap 输出（advisory 字段）
- 验收：`roofline.json` 出现三维 gap，且消费方只用于排序不用于宣布结论

### 缺 4 · 没有"方法 → ISA 签名表"

- 现在：`isa_probe.py` 只有 14 条写死的"形态"，没有 method id / require_any / not_applicable
- 借鉴研究发现：**cuda-opt-skill 仓库里已有现成的 DCU 移植版**
  `skills/hygon-hip-kernel-optimizer/references/dcu_isa_signatures.json`（258 行，MIT）
- 落点：搬到 `Plugins/ops/references/` + `isa_probe.py` 消费
- 验收：声称某个优化后能匹配到对应签名；匹配不到标 `implementation_failed`

### 缺 5 · 测量物身份未绑定（可复现性缺口）

- 现在：`isa_probe` 拿任意 `.so` 都能跑；账本里只有 `tolerance_sha256`，
  `impl` 是描述串（正好也是卡点 3）
- 借鉴研究：`sass_check.py:291-301` 拿「源码 sha / 产物 sha」对比 bench 构建收据，
  不一致即 `measured_binary_missing_or_changed`
- 落点：`caliber` 五元组加「测量物 sha」；`isa_probe` 校验
- 验收：改了实现但没重测 → 报 identity mismatch

### 缺 6 · 三条断链（借鉴研究找出的最高性价比项）

| 断链 | 症状 |
|---|---|
| `isa_probe.py:573-589` | `--expect` 不带 `--kernel` 时**静默整文件分析**，claims 被忽略——传了也不检查 |
| `engine/selfdev.py:771-773` | 读 `ablation_evidence`/`paired_verified`，**全仓无生产者** → 三状态永远停在 `unverified_methods` |
| `scripts/advance.py:493-530` | K 变体败者**无 frontier 落盘** |

**这三条是"机制在但没接通"，修起来便宜（各几小时），收益立竿见影。**

### 不该抄的（借鉴研究明确说）

| 不抄 | 原因 |
|---|---|
| 三轴 gap 的**硬 early-stop** | 它自己的 DCU 移植版已废（`near_peak` 固定 False）|
| 新建 `engine/branches.py` | `advance.py:493-530` 已是"同模板枚举 K 组 + 批跑"，功能重叠 |
| `engine/isacheck.py` 只做符号作用域 | `isa_probe.py:262-340` 已有；只做符号作用域会变成又一个没人调的工具 |

---

## 五、本轮同时修好的（不是这次实验的成果，是并行修的）

| 修复 | 验证 |
|---|---|
| **Skill 注册三层** | skill 列表 21→31，含本题的卡；`check_skill_names.py` 进 CI |
| **Hook 单点化 + 真阻断** | `--debug=hooks` 证明 SessionStart/PreToolUse 都指向本臂副本；**直跑 `bench/ab.py` 被 status 2 阻断** |
| **`nextstep` 7→12 类** | `task_type` 落地，真卡 `next` 输出 `ablate`，`loop.py do` 可用 |
| **全量测试 0 failed** | 1450 passed / 9 skipped（原 9 failed）|
| **文档整合** | docs 24→17 份，8 份架构文档收敛成 6 份核心 |
| **死代码清理** | 删 10 个 0 引用函数（106 行）|

---

## 六、下一步优先级

| # | 做什么 | 为什么 | 工期 |
|---|---|---|---|
| 1 | **修 `impl` 字段校验**（缺 2 / 卡点 3）| 不修则所有交付物可能被判无效 | 2h |
| 2 | **引擎掌握当前最强基线**（缺 1 / 卡点 1）| 不修则 agent 可以报"假胜利" | 3h |
| 3 | 三条断链（缺 6）| 机制在但没接通，最便宜 | 各 2-3h |
| 4 | ISA 签名表移植（缺 4）| 现成 DCU 表，MIT 可搬 | 1d |
| 5 | 测量物身份绑定（缺 5）| 可复现性 | 1d |
| 6 | 三轴 gap advisory（缺 3）| 改善方向选择 | 1d |

**第 1、2 项必须最先做** —— 它们决定「引擎说的话可不可信」。
第 2 项做完，同样的实验会得到正确的 `ACCEPTED_VS_TASK_BASELINE` 而不是 `ACCEPTED`。

---

## 七、一句话

> **流程通了，引擎判得诚实，但 agent 赢不了 26 轮人工优化的基线。**
>
> 这正好说明引擎是"审计层"而不是"优化器"：它成功拦住了假进展（+2.4% 被判 REJECTED），
> 但它也暴露了两个自己的漏洞 —— **基线由 agent 选**、**交付物 impl 字段不校验**。
>
> 这两条比"再写一个优化技巧"重要得多。
