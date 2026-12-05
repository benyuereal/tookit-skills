# 工作流修复方案（A/B/C 三层，2026-12-03）

> 依据：`docs/workflow/OPTIMIZATION-SOP.md` §4 差距表 + `wf2`/`tool-research` 真臂审计
> 目标：让「优化闭环」从「有节点没接电」变成「能自动走完一轮并留下证据」

---

## 0. 三层修复总览

| 层 | 修什么 | 为什么先做 | 工作量 |
|---|---|---|---|
| **A** | **入口自洽** —— status 不再自相矛盾、roofline 不再自欺、有路线分流门 | agent 读到的第一屏就是矛盾的，后面所有行为都在矛盾上滚雪球 | 1 天 |
| **B** | **策略记忆 + 冠军持久化** —— 负知识可读可写、冠军变体可运行 | 本轮实测：上一臂摸到的 impl-b(0.1755) 不可执行 → 这一臂重造轮子，pub-4096 只差 0.17% 却输 0.9% | 1–2 天 |
| **C** | **K-Branch 编排** —— 同方法 × K 超参，同口径选优 | agent 自写 `/tmp/sweep.py` 口径错（event_isolated 式）→ 得出「12 组全平」假象 | 2–4 天 |

**顺序 A → B → C**（B 是 C 的前置：不知道哪些方法死了，K-Branch 会成批造死路）。

---

## 1. A 层：入口自洽

### A1 · status 只有一条「下一步」

**问题**（真臂实测）：
```
下一步    ablate —— 冠军 'impl-b' 已定 …
下一步：
  [1] baseline-ref / [1] impl-a / [5] lightop-persist
可用工具（当前状态：有候选待跑 …）
```
两处"下一步"打架；`_stage` 被 `if runnable` 覆盖成 `has_candidate`，与 `ablate` 矛盾。

**改**（`engine/loop.py` status handler）：
1. `runnable` 排除**已跑过**的变体（用 `nextstep.implementable_variants` / `done_variants` 同源）
2. 删掉第二个"下一步"候选列表，只保留 `plan_next` 的唯一输出
3. `_stage` 只由 `plan_next` 的 action 反查 `toolbox.stage_for_tool`，**去掉** `if runnable: stage="has_candidate"` 覆盖

**判据**：`loop.py status` 输出里 `下一步` 字样只出现 1 次；`_stage` 与 plan action 一致。

### A2 · roofline 自洽门

**问题**：同一份 `roofline.json` 叙述写「LDS 64KB 卡驻留」，同文件 PMC 写 `lds_bytes_pmc=32768 / residency_by_lds=2 / likely_limiter="vgpr"`。agent 照叙述压 tile → 慢 63.7%/87.8%。

**改**（`engine/nextstep.py::roofline_state`）：
1. 读 `pmc_crosscheck`：
   - `residency_by_lds` / `residency_by_vgpr` 取 min → **真实 limiter**
   - `likely_limiter` 与叙述 `layer_why` 里的资源名对比
2. **不一致 → `blocked_by`**：`"roofline 自相矛盾（叙述说 X，PMC 说 Y），先修 derive/重跑分析"`
3. 输出 `real_limiter` 字段供 status 用

**判据**：喂一份 LDS/VGPR 矛盾的 roofline → `blocked_by` 非空；喂自洽的 → 空。

### A3 · status 显示 roofline 摘要

**改**（`engine/loop.py` status）：
加一行：`roofline <shape>: binding=… limiter=… gaps(m/c/l)=… generated_at=…`

### A4 · 路线分流门

**问题**：SKILL §5.1 写着「achieved/achievable < 0.90 且 gap > 1.2 → 先评估手写 HIP 再 Triton」，但**没有任何机器 gate**。本卡 achieved 42%、gap 2.39，agent 全程 Triton tile（P2 死路）。

**改**（`engine/nextstep.py`）：
`plan_next` 在生成候选前检查：若 `achieved_tf / achievable_tf < 0.90` 且 `gap > 1.2` 且当前 backend=triton → 候选列表**必须**含一条 `action_class: route-eval`（换库/换 HIP/tilelang），来源 `implementations/registry.yaml` + `surfaces.yaml:table-miss`。

**判据**：本卡 `next` 输出含 `route-eval`；且 `route-eval` 排在 tile 类候选之前。

---

## 2. B 层：策略记忆 + 冠军持久化

### B1 · Strategy Memory 数据层

**新建**：
- `<卡>/knowledge/refuted_methods.json` —— 负知识（哪些方法本卡已证死）
- `<卡>/knowledge/strategy_memory.json` —— 完整策略记忆

**Schema**：
```json
{
  "schema": 1,
  "entries": [
    {
      "scope": "card|global",
      "binding": "occupancy",
      "backend": "triton|hip|...",
      "method_id": "compute.launch_config_wave64",
      "params": {"note": "tile/stage/num_warps 6 组"},
      "verdict": "effective|ineffective|failed",
      "evidence": "runs/loop/20261202.jsonl#L12",
      "ts": "2026-12-02T..."
    }
  ]
}
```

**初始数据**（从 `method_catalog.md §八` + 实测迁移）：
| method_id | verdict | evidence |
|---|---|---|
| `compute.launch_config_wave64` | ineffective | tile/stage/num_warps 6 组全负，极差 39.7% |
| `compute.register_pressure_control` | ineffective | BK=32 反而慢 2.2% |
| `latency.persistent_scheduler` | ineffective | 慢 18.6% |
| `latency.split_k_streamk` | failed | K=1024 太短，三票否决 |
| `memory.fusion_combine` | ineffective | bf16 atomic 流量相等，RMW 更贵 → 持平也输 |
| `memory.gather_compress` | ineffective | 单 kernel −0.84%，端到端 +3.2% |
| `backend.triton_vgpr_limit` | failed | **Triton 无法压 VGPR<64**（waves_per_eu 1–4 恒 79，maxnreg 不支持）|
| `measure.event_isolated_claim` | failed | 小算子上 38.6µs vs 9.3µs，不可混比 |

### B2 · 写点：判定后自动 append

`loop.py run` / `loop.py branch` 在写账本后追加：
- `ACCEPTED*` + 显著 → `effective`
- `REJECTED_NO_GAIN` → `ineffective`
- 崩溃/精度失败/编译失败 → `failed`（沿用引擎现成 failure-taxonomy）

### B3 · 读点：`method_options` 输出 `blocked_by`

`scripts/tools/method_options.py` 现有的 `known_refuted` 读取代码已在，**只是文件不存在**。
喂真 `refuted_methods.json` → 输出 `blocked_by: "本卡已实测否掉"`。

### B4 · 冠军变体持久化

**问题**：`base.json` 写 impl-b 0.1755，但 `impl-b` 不在 `_common.VARIANTS`、源码没持久化 → 冠军不可执行 → agent 重造轮子。

**改**（`engine/persist.py`）：
`promote` 时把冠军变体**源码**复制进卡（`baselines/<tag>.py`）并写 `variants/<tag>.json` 注册。

### B5 · nextstep 校验冠军可运行

`plan_next` 在推 `ablate` 之前校验 `variant in implementable_variants`；不可用 → `task_type=implement`（"先恢复冠军 <tag>"），禁止推不可执行的 ablate。

---

## 3. C 层：K-Branch 编排

### C1 · `loop.py branch --space`

```bash
loop.py -C <卡> branch --tag <候选> \
  --space '{"g1.BM":[64,128,256],"g1.BK":[64,128],"backend":["triton","hip"],"threads":[128,256]}' \
  --max-branches 6
```

1. **空间声明**：`--space` 写进 `candidates.yaml::branch_space`（同方法参数轴 + **backend 维度**，backend 必须有，否则攻击不到 VGPR）
2. **生成**：复用 `forge_step.py`（`kernel_scaffold` 模板 → 编译 → `inspect_so` 体检 **private=0 / VGPR≤256 / `__launch_bounds__` 正确**；体检不过直接毙，不污染方向预算）
3. **选优**：**复用 `loop.py run` 同口径**（event_batched、同批 base 重测、50 iters、L2 flush 在 event 对之外、acc_probe、3×MAD），**不另写计时器**
4. **落盘**：`runs/branch/<ts>.jsonl`（K 条 + winner + 体检结果）
5. K 默认 4–6，编译超时/预算不足直接拒

**判据**：`runs/branch` ≥4 条、每条带五元组、winner 3×MAD 显著（或明确"该空间无显著差异"）。

---

## 4. 并行分工（避免写冲突）

**冲突点分析**：`engine/loop.py` 会被 A1/A3/B2/C1 同时改；`engine/nextstep.py` 被 A2/A4/B5 同时改。
→ **按文件切分，wave 1 只做独立文件，wave 2 由主线程集成 `loop.py`/`nextstep.py`。**

### Wave 1（4 个并行，文件互不重叠）

| Agent | 负责 | 写作用域 | 交付 |
|---|---|---|---|
| `fix-roofline` | **A2** roofline 自洽门 | `engine/nextstep.py`（仅 roofline_state 函数）| 自洽门函数 + 单测（喂矛盾/自洽两份 roofline）|
| `fix-memory` | **B1 + B3** 策略记忆数据层 + 读取 | 新建 `engine/strategy_memory.py`、`scripts/tools/method_options.py`（仅读数段）| 模块（schema/load/append/query）+ 初始 JSON + method_options 的 blocked_by |
| `fix-persist` | **B4** 冠军源码持久化 | `engine/persist.py` | promote 时复制源码 + 注册变体 + 单测 |
| `fix-branch` | **C1 骨架** branch runner | 新建 `scripts/branch.py`（**不碰 loop.py**）| branch runner 实现（space→生成→选优→落盘），CLI 可单跑 |

### Wave 2（主线程串行集成，避免 loop.py 冲突）

1. **A1 + A3**：`loop.py` status 自洽（runnable 排除已跑变体、删重复下一步、stage 由 plan 反查、显示 roofline 摘要）
2. **A4**：`nextstep.py` 路线分流门
3. **B2**：`loop.py run` → strategy_memory append
4. **B5**：`nextstep.py` 冠军可运行校验
5. **C1 接线**：`loop.py branch` handler 注册到 argparse + handler 表
6. 全量回归 + 提交

### Wave 3（真臂验证）

跑 3 个真臂，验四条：
1. `status` 只有一条下一步、且与工具区一致
2. roofline 矛盾被 `blocked_by`（若修好 derive 则显示正确 limiter=vgpr）
3. `next` 含 `route-eval`（路线分流门生效）
4. 冠军可运行（impl-b 从 0.1755 起跑，而不是重写）

**验收**：`status=ok`（pub-2048 < 0.1824 且 pub-4096 < 0.2880）≥2/3 次。

---

## 5. 不建议做的

| 做法 | 为什么 |
|---|---|
| 重画 14 节点 | 节点不缺，缺接线 |
| 改 SKILL.md 文案 | **已证明无效**（T2 那次：文案写了 agent 照样违反 27 分钟）|
| 继续扫 Triton tile | 卡历史 26 轮 + 本轮实测，已证死路 |
| 加更多工具 | 已有 13 个，0 次调用；先让现有的能跑 |
