# Blackboard / Pipeline 契约 Schema（P0-D 骨架）

> 状态：**P0-D 已落地，纯新增，未接运行时**。
> 代码：`Plugins/ops/pipeline/contracts.py`、`Plugins/ops/pipeline/blackboard.py`
> 测试：`Plugins/ops/tests/test_pipeline_contracts.py`、`Plugins/ops/tests/test_blackboard_render.py`
> 设计依据：`docs/design/2026-12-06-pipeline-blackboard-design.md` §5/§6/§12；施工计划
> `docs/design/2026-12-06-pipeline-blackboard-design.md` 附录 E P0-D。
> 边界：P0-D **不 import engine、不读磁盘、不接 CLI、不修改** loop / nextstep / persist /
> hooks / brief。P0-A（roofline 口径）、P0-B（ToolRegistry）、P0-C（仓库卫生）各管各的文件，
> 本 schema 只定义形状。

---

## 1. 为什么要单一 Blackboard

现在跨轮状态散在 7 个来源：`brief` 人工区、`summary`、`stage_prompt` 模板、`loop.py status`、
`knowledge/best_known.json`、`baselines/base.json`、`roofline.json`。各自渲染、各自读数，
已经出现过同一个 `achieved_tf` 在 **89.67 → 102.49 → 54.73** 之间跳变（设计文档 §1.3 P1）。

P0-D 先钉死「状态长什么样、渲染怎么出」，P1 再把 `brief/status/stage_prompt` 改成
**只做 Blackboard → 文本**，用 `OPS_BB=0` 回旧路做双渲染 diff=0 对账。

数据流（P1 之后的目标，本阶段不实现）：

```
S0 Intake ──spec/baseline──▶ S1 Profile ──roofline+evidence──▶ S2 Route
     ▲                                                          │ route_decision
     │                                                          ▼
S6 Sediment ◀──verdict/knowledge── S5 Verify ◀──impl+receipts── S4 Implement ◀──plan── S3 Select/Plan
```

每一步：`requires 检查 → 注入 context → 执行 tools/actions → 校验 produces → stage gate →
blackboard.commit`；`stop_policy.tick()` 在每个 stage 后判定 继续 / 回退 / 结束。

---

## 2. 模块与依赖

| 模块 | 内容 | 依赖 |
|---|---|---|
| `pipeline/contracts.py` | `ArtifactKind` / `ArtifactRef` / `Freshness` / `ToolSpec` / `Fallback` / `StageSpec` / `Action` / `ActionKind` / `StageId` / `BlackboardView` + JSON 解析助手 | 仅标准库 |
| `pipeline/blackboard.py` | `Blackboard` + 子结构（`CardSpec` / `RooflineSnapshot` / `CandidateState` / `TrialRef` / `BestKnown` / `StopState`）+ `validate()` + `render()` | 仅 `pipeline.contracts` |
| `pipeline/__init__.py` | 包入口（导出 `contracts` / `blackboard` / `SCHEMA_VERSION`） | 同上 |

**三条纪律**（改动前先看）：

1. **不 import engine**：`contracts.py` 只允许 `json/re/dataclasses/enum/collections.abc/typing`，
   测试用 AST 静态扫描兜底。
2. **全部可 JSON 往返**：每个 dataclass 有 `to_dict()` / `from_dict()`；`from_dict` 拒绝
   未知枚举、未知字段、类型错误（fail-closed，不许静默吞 typo）。
3. **渲染是纯函数**：不读文件、不 print、不改入参；行数由 `clip_lines()` 硬截断。

---

## 3. Blackboard 顶层字段

`Blackboard` **可变**（引擎每步 commit 一次），但写盘前必须 `validate()`。
缺数据的字段用 `null` / 空列表，**不许编造**（渲染时显示 `—`）。

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `spec` | `CardSpec` | ✓ | 卡面数据（contract / shapes / bench / baselines）的指纹与路径 |
| `stage` | `StageId` 字符串 | ✓ | 当前阶段（唯一游标），`s0_intake`…`s6_sediment` |
| `iteration` | `int` | 否（默认 0） | 本卡第几轮优化（≥0） |
| `roofline` | `RooflineSnapshot \| null` | 否 | 瓶颈画像快照；没做 Profile 时为 `null` |
| `evidence` | `dict[ArtifactKind, ArtifactRef]` | 否（默认 {}） | 证据池；键必须与 `ref.kind` 一致，必须有 `sha256` + `producer` |
| `candidates` | `list[CandidateState]` | 否 | 候选池（candidates.yaml 的运行时投影），`id` 唯一 |
| `history` | `list[TrialRef]` | 否 | 最近 N 次 trial 摘要（**不是账本本体**；账本仍是 jsonl） |
| `best` | `BestKnown \| null` | 否 | 当前冠军；`null` = 尚无冠军 |
| `stop` | `StopState` | 否 | 停止判定的结果（默认 `should_stop=false, reason=none, action=continue`） |
| `next_action` | `Action \| null` | 否 | 引擎的**唯一输出**；`null` = 还没算 |
| `warnings` | `list[str]` | 否 | 单行警告（进 ≤60 行上下文，不许多行） |

**校验规则**（`Blackboard.validate() -> list[str]`，空列表=合法）：

- `iteration ≥ 0`；`stage` 必须是 `StageId`；
- `evidence` 的每个键必须是 `ArtifactKind`，且键与 `ref.kind` 一致；**必须有 `sha256`（没有指纹的"证据"不算证据）与 `producer`**；
- `candidates` 的 `id` 不许重复；每个候选的 `level/status/cost/isa_expect` 在枚举内；
- `history[*].decision ∈ {ACCEPTED, REJECTED, INCONCLUSIVE}`；`delta_ratio ∈ [-1, 10]`；
- `best.shape` 必须在 `spec.shapes` 里（冠军不能测在卡面没有的档位上）；
- `stop.should_stop=true` 时 `action` 不能是 `continue`，`reason` 不能是 `none`；
- `stop.should_stop` 与 `next_action.kind` 不许矛盾：停了只允许 `finish`/`blocked`，没停不许给 `finish`/`blocked`；
- `warnings[*]` 必须非空单行。

`validate()` **不抛异常**（一次报全）；需要 fail-fast 用 `raise_if_invalid()`。

---

## 4. 子结构字段

### 4.1 `CardSpec`

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `card` | `str` | ✓ | 卡名（小写字母/数字/`._-`，如 `op-moe-layer-l1`） |
| `shapes` | `list[str]` | ✓ | 档位（如 `pub-2048`），不许重复 |
| `sha256` | `str` | 否 | 卡面数据合并指纹（64 位小写 hex）；空 = 未指纹化 |
| `path` | `str` | 否 | 卡的仓库路径；不许含 `..` / NUL |

### 4.2 `RooflineSnapshot`

> **口径归 P0-A**（ADR-001 `perf_targets.py`）。本结构只承载字段，**不重算、不 fallback**；
> `achieved ≤ ceiling ≤ achievable` 的一致性断言在 `tests/test_roofline_consistency.py`。

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `binding` | `str` | ✓ | `compute / memory / latency / grid_quantization / padding / gather / dispatch / unknown` |
| `denominator_policy` | `str` | ✓ | `same_shape_measured / dense_reference / pure_compute / unknown` |
| `achieved_tf` | `float \| null` | 否 | 实测算力 |
| `achievable_tf` | `float \| null` | 否 | 可及算力（分母）；`policy != unknown` 时**必须非空** |
| `ceiling_tf` | `float \| null` | 否 | 天花板（如库实测） |
| `measured_ms` | `float \| null` | 否 | 实测耗时（ms，>0） |
| `artifact` | `ArtifactRef \| null` | 否 | 快照文件；`kind` 必须是 `roofline_snapshot` |

**禁止 fallback**：`denominator_policy=unknown` 时 `achievable_tf` 必须为 `null`；不许拿一个
历史不一致值充分母（近期 89.67/102.49/54.73 三变就是反面教材）。

### 4.3 `ArtifactRef` + `Freshness`

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `kind` | `ArtifactKind` | ✓ | 产物类型（见 §6） |
| `path` | `str` | ✓ | 产物路径（相对/绝对均可）；不许 `..` / NUL |
| `sha256` | `str` | 否 | 64 位小写 hex；**证据类必填**（Blackboard 校验） |
| `ts` | `str` | 否 | `YYYYmmddTHHMMSS` 或 ISO8601；空 = 未记录 |
| `producer` | `str` | 否 | 产出工具 id（snake_case） |

`Freshness`（`ToolSpec` 用）：`source_sha: bool = true`（产物必须绑源码/产物指纹）、
`ttl_s: int = 0`（0 = 不按时间过期；上限 7 天）。

### 4.4 `CandidateState`

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `id` | `str` | ✓ | 候选 id（snake_case / 卡内命名） |
| `level` | `str` | ✓ | `P0 / P1 / P2 / P3 / P4`（沿用 escalation 词表，不新造词） |
| `direction` | `str` | ✓ | 方向名（如 `hip-grouped-gemm1`），单行 |
| `status` | `str` | 否（默认 `todo`） | `todo / doing / accepted / refuted / stalled / dead` |
| `expect` | `str` | 否 | 预期收益的一句话，单行 |
| `cost` | `str` | 否（默认 `mid`） | `cheap / mid / expensive` |
| `isa_expect` | `list[str]` | 否 | ISA 断言（如 `mfma>=1`），与 `perf_evidence.isa_expect` 同词表 |

### 4.5 `TrialRef`

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `tag` | `str` | ✓ | 变体 tag（账本 `tag` 字段） |
| `decision` | `str` | ✓ | `ACCEPTED / REJECTED / INCONCLUSIVE` |
| `strategy` | `str` | 否 | 策略名（如 `kpack`） |
| `cand_ms` / `base_ms` | `float \| null` | 否 | 候选/基线耗时（ms，>0） |
| `delta_ratio` | `float \| null` | 否 | `(cand-base)/base`，范围 `[-1, 10]` |
| `shape` | `str` | 否 | 档位 |
| `ts` | `str` | 否 | 时间戳 |
| `candidate_id` | `str` | 否 | 对应的候选 id |

### 4.6 `BestKnown`

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `tag` | `str` | ✓ | 冠军 tag |
| `shape` | `str` | ✓ | 在哪个档位测得；必须在 `spec.shapes` 里 |
| `ms` | `float` | ✓ | 耗时（>0） |
| `iters` | `int` | 否（默认 0） | 迭代数（迭代下限门用；0 = 未记录） |
| `sha256` | `str` | 否 | 实现/收据指纹 |
| `source` | `str` | 否（默认 `loop`） | `loop / card-knowledge / receipt`；`card-knowledge` **不是本轮证据** |
| `ts` | `str` | 否 | 时间戳 |

### 4.7 `StopState`

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `should_stop` | `bool` | 否（默认 false） | 是否应停 |
| `reason` | `str` | 否（默认 `none`） | `none / achieved / budget / stagnation / all_directions_dead / blocked` |
| `action` | `str` | 否（默认 `continue`） | `continue / finish / goto_route / blocked` |
| `detail` | `str` | 否 | 一句话依据，单行 |

> 阈值与动作矩阵归 P1 的 `stop_policy.py`（设计文档 §9）；P0-D 只承载结果、校验一致性。
> **预算不在 v0 的 Blackboard 里**：渲染时显示 `—（由 harness 环境提供）`，不许编。

---

## 5. 契约对象（`contracts.py`）

### 5.1 `ToolSpec`

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | `str` | 工具 id（snake_case，如 `pmc_counters`） |
| `mcp_name` | `str` | MCP 工具名（归并后与 id 一致） |
| `stages` | `list[StageId]` | 归属阶段（可多，不许空） |
| `collects` | `ArtifactKind` | 产出什么证据 |
| `freshness` | `Freshness` | 新鲜度契约 |
| `cost` | `str` | `cheap / mid / expensive`（只排序，不当判据） |
| `prompt` | `str` | 一句话「什么时候该用它」（必填、单行） |
| `owner_gate` | `str` | 消费它的 gate id |

### 5.2 `Fallback`

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `retry_max` | `int` | 0 | 同 stage 内重试上限（0–5；>5 等于没有止损） |
| `goto` | `StageId \| null` | null | 失败回退到哪个 stage；不许指向自己 |
| `mark_refuted` | `bool` | false | 回退时是否记 refuted（防止下一轮重试已证伪方向） |
| `stop` | `bool` | false | 失败即停；与 `goto` 互斥 |

### 5.3 `StageSpec`

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | `StageId` | 阶段 |
| `purpose` | `str` | 一句话职责（≤120 字、单行） |
| `requires` | `list[ArtifactKind]` | 入口产物（不许空：缺证据不许进下一 stage） |
| `tools` | `list[str]` | 强制工具 id（必须能在 ToolSpec 注册表里查到） |
| `produces` | `list[ArtifactKind]` | 出口产物（不许空、不许重复） |
| `gate` | `str` | 出口硬门的 **id**（P0 不存 callable：不可 JSON 化，P2 由 gate 注册表解析） |
| `fallback` | `Fallback` | 失败回退契约 |
| `prompt_template` | `str` | 提示模板路径（`.md`，如 `prompts/stages/s4_implement.md`） |

跨对象校验（`validate_stage_specs(stages, tools)`）：stage id 唯一、`tools` 引用必须已注册、
`fallback.goto` 必须存在且不能指向自己。**拓扑（produces 覆盖下游 requires）归 P2 scheduler**，
不在这里查（真实流转允许跳级/回退）。

### 5.4 `Action`（引擎唯一输出）

| 字段 | 类型 | 说明 |
|---|---|---|
| `kind` | `ActionKind` | `run / measure / analyze / record / fallback / finish / blocked / wait` |
| `reason` | `str` | 为什么下一步是这个（必填、单行） |
| `stage` | `StageId \| null` | 在哪个 stage 执行 |
| `tool` | `str` | `analyze` 必填；其余可空 |
| `command` | `str` | `run/measure/record` 必填；单行、无前导空白 |
| `payload` | `object` | 纯 JSON 参数（tuple 自动归一成 list） |

示例（`s4_implement` 的下一步）：

```python
Action(
    kind="run",
    reason="impl-hip-gemm1 已实现但还没有可 claim 的实测",
    stage=StageId.S4_IMPLEMENT,
    command="python3 Plugins/ops/engine/loop.py run impl-hip-gemm1 "
            "--bench-std results/bench_std.json --report report.md",
    payload={"candidate": "impl-hip-gemm1", "shape": "pub-2048"},
)
```

---

## 6. 枚举

### 6.1 `ArtifactKind`（产物类型）

| 值 | 阶段 | 含义 |
|---|---|---|
| `spec` | S0 | 卡面：contract/shapes/bench/baselines |
| `baseline_receipt` | S0 | 基线可 claim 的实测 |
| `roofline_snapshot` | S1 | binding/achieved/achievable |
| `pmc` | S1 | PMC 计数 |
| `isa` | S1/S4 | ISA sidecar（带源码指纹） |
| `trace` | S1 | per-kernel 计时 |
| `design` | S2 | 设计空间/方案 |
| `calib` | S3 | 口径/校准 |
| `route_decision` | S2 | 方向决策 |
| `plan` | S3 | 实现计划（tile/ISA 期望/验收指标） |
| `impl_code` | S4 | 代码 |
| `build` | S4 | 构建产物 |
| `isa_sidecar` | S4 | ISA 对账证据 |
| `receipts` | S5 | 引擎收据 |
| `verdict` | S5 | ACCEPTED/REJECTED + 显著性 |
| `knowledge_update` | S6 | 知识沉淀 |
| `sediment` | S6 | 沉积物（brief/refuted 计数） |

> **只许新增，不许改名**：改名会让历史 blackboard 里所有 evidence 失效。

### 6.2 `StageId`

`s0_intake / s1_profile / s2_route / s3_select_plan / s4_implement / s5_verify / s6_sediment`
（顺序即 `STAGE_ORDER`；`StageId.S4_IMPLEMENT.short == "S4"`）。

### 6.3 `BlackboardView`

`brief / status / stage`；行数上限见 §7。

---

## 7. 渲染视图（`render(view)`，纯函数）

签名：

```python
render(bb: Blackboard, view: str | BlackboardView, *, stage_spec: StageSpec | None = None) -> str
Blackboard.render(view, *, stage_spec=None) -> str   # 等价便捷方法
```

- **纯函数**：只读入参，不读磁盘、不 print；测试在 `open/print` 被 patch 成抛错时仍要能渲染。
- **缺数据一律 `—`**，不编造；`stage` 视图的「本 stage 必需」块只在传入 `StageSpec` 时显示
  真实工具/产物（P0 不读注册表），未传时显示「未提供 StageSpec」。
- **行数硬上限**（`VIEW_LINE_LIMITS`）：`brief ≤ 60`、`status ≤ 40`、`stage ≤ 60`
  （`MAX_STAGE_CONTEXT_LINES = 60`，对应设计原则第 7 条）。超限由 `clip_lines()` 截断并追加
  `…（已截断）（N 行）` 标记 —— **不依赖模型自觉别读**。
- 视图内容：
  - `brief`：目标 / 当前最好 / 瓶颈画像 / 证据 / 候选与历史 / 下一步 / 警告；
  - `status`：单屏标签行（卡片/阶段/最好/瓶颈/证据/候选/历史/停止/下一步/警告）；
  - `stage`：6 块（目标 / 当前最好 / 瓶颈画像 / 本 stage 必需 / 历史摘要 / 预算与停止），
    有警告时追加「警告」块；**stage 行数恒 ≤60**。

固定 fixture 的渲染快照在 `tests/test_blackboard_render.py`（改渲染器必须同步改快照，
否则测试红）。

---

## 8. 示例 JSON（完整 Blackboard）

以下 JSON 可直接 `Blackboard.from_dict(json.loads(...))` 并通过 `validate()`；
`tests/test_blackboard_render.py::TestDocExample` 会解析本块，**文档漂移即测试红**。

```json
{
  "schema": 1,
  "kind": "blackboard",
  "spec": {
    "card": "op-moe-layer-l1",
    "shapes": [
      "pub-2048",
      "pub-4096"
    ],
    "sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
    "path": "Plugins/ops/skills/op-moe-layer-l1"
  },
  "stage": "s4_implement",
  "iteration": 3,
  "roofline": {
    "binding": "grid_quantization",
    "denominator_policy": "same_shape_measured",
    "achieved_tf": 89.7,
    "achievable_tf": 213.9,
    "ceiling_tf": 213.9,
    "measured_ms": 0.1872,
    "artifact": {
      "kind": "roofline_snapshot",
      "path": "runs/roofline/20261206T120000.json",
      "sha256": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
      "ts": "20261206T120000",
      "producer": "derive_roofline"
    }
  },
  "evidence": {
    "pmc": {
      "kind": "pmc",
      "path": "runs/pmc/20261206T120500.json",
      "sha256": "1111111111111111111111111111111111111111111111111111111111111111",
      "ts": "20261206T120500",
      "producer": "pmc_counters"
    },
    "isa": {
      "kind": "isa",
      "path": "runs/isa/20261206T120600.json",
      "sha256": "2222222222222222222222222222222222222222222222222222222222222222",
      "ts": "20261206T120600",
      "producer": "isa_probe"
    }
  },
  "candidates": [
    {
      "id": "impl-kpack",
      "level": "P2",
      "direction": "kpack-f16",
      "status": "accepted",
      "expect": "0.15 ms",
      "cost": "mid",
      "isa_expect": []
    },
    {
      "id": "impl-hip-gemm1",
      "level": "P3",
      "direction": "hip-grouped-gemm1",
      "status": "doing",
      "expect": "≤ 0.18 ms",
      "cost": "expensive",
      "isa_expect": [
        "mfma>=1"
      ]
    },
    {
      "id": "dense-8x",
      "level": "P1",
      "direction": "dense-8x",
      "status": "refuted",
      "expect": "不适用",
      "cost": "expensive",
      "isa_expect": []
    },
    {
      "id": "fuse-combine",
      "level": "P2",
      "direction": "combine-epilogue",
      "status": "todo",
      "expect": "~9 µs",
      "cost": "cheap",
      "isa_expect": []
    }
  ],
  "history": [
    {
      "tag": "impl-a",
      "decision": "ACCEPTED",
      "strategy": "baseline-ref",
      "cand_ms": 0.1824,
      "base_ms": 0.195,
      "delta_ratio": -0.0646,
      "shape": "pub-2048",
      "ts": "20261206T113000",
      "candidate_id": "impl-a"
    },
    {
      "tag": "impl-kpack",
      "decision": "ACCEPTED",
      "strategy": "kpack",
      "cand_ms": 0.15696,
      "base_ms": 0.1824,
      "delta_ratio": -0.1395,
      "shape": "pub-2048",
      "ts": "20261206T114500",
      "candidate_id": "impl-kpack"
    },
    {
      "tag": "dense-8x",
      "decision": "REJECTED",
      "strategy": "dense",
      "cand_ms": 0.216,
      "base_ms": 0.15696,
      "delta_ratio": 0.3762,
      "shape": "pub-2048",
      "ts": "20261206T115500",
      "candidate_id": "dense-8x"
    }
  ],
  "best": {
    "tag": "impl-kpack",
    "shape": "pub-2048",
    "ms": 0.15696,
    "iters": 50,
    "sha256": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
    "source": "loop",
    "ts": "20261206T114500"
  },
  "stop": {
    "should_stop": false,
    "reason": "none",
    "action": "continue",
    "detail": ""
  },
  "next_action": {
    "kind": "run",
    "reason": "impl-hip-gemm1 已实现但还没有可 claim 的实测",
    "stage": "s4_implement",
    "tool": "",
    "command": "python3 Plugins/ops/engine/loop.py run impl-hip-gemm1 --bench-std results/bench_std.json --report report.md",
    "payload": {
      "candidate": "impl-hip-gemm1",
      "shape": "pub-2048"
    }
  },
  "warnings": [
    "evidence[trace] 缺失：本轮没采 kernel_trace，S1 结论只能算半证",
    "roofline 读数采于 12:00，早于 impl 改动（best 是 11:45 的 kpack）"
  ]
}
```

---

## 9. 版本与演进

| 变更 | 规则 |
|---|---|
| 加可选字段 | 次版本（`SCHEMA_VERSION` / `Blackboard` 的 `schema` 同时 +1；`from_dict` 新字段给默认值） |
| 加枚举值 | 次版本；消费方必须容忍未知值（当前 `from_dict` 严格拒绝未知值，历史数据需先迁移） |
| 改名 / 删字段 / 改语义 | 主版本；写迁移脚本 + 保留一版兼容读取 |
| `schema` 不匹配 | `from_dict` 直接抛 `ContractError`（拒绝静默降级） |

当前：`SCHEMA_VERSION = 1`（`contracts.py` 与 `blackboard.py` 各自维护，互不耦合）。

---

## 10. 下一步（P1 接线契约）

1. `brief.py` / `loop.py status` / `stage_prompt.py` 改为 `Blackboard.render(view)` 渲染，
   同一 attempt 做「新旧双渲染 diff=0」对账；环境变量 `OPS_BB=0` 回旧路。
2. `blackboard.json` 落 `<卡>/state/<host>/…`（gitignored），跨轮稳定；`runs/` 仍是证据真源。
3. `stop_policy.py` 计算 `StopState`；阈值单源，**不许 LLM 自判 stop**。
4. `tools/registry.py`（P0-B）填 20 条 `ToolSpec`；`stage` 视图的必需工具由注册表生成。
5. `scheduler.py` 消费 `StageSpec` 做 requires/tools/produces/fallback 检查；gate 注册表把
   `StageSpec.gate` 解析成 `Callable[[Blackboard], list[str]]`。

P0-D **不做**：接线、写盘、CLI、改 hooks/loop/brief。P0-D 验收 = 新测试绿 + 不修改任何现有模块。
