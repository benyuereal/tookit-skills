# 强制晋升机制（P 层 + 换语言）

> 实现：`Plugins/ops/engine/escalation.py` · 门禁接线：`engine/loop.py cmd_run`
> · 动作接线：`engine/nextstep.py` · 测试：`Plugins/ops/tests/test_escalation.py`（21 个）
>
> 一句话：**P 层不再是可以忽略的建议。撞硬标准就必须升层或换语言，`run` 会拒绝跑。**

**目录**

- [0. 为什么必须有它（实测，不是推演）](#0-为什么必须有它实测不是推演)
- [1. 优化层级（低位先做，不可跳级）](#1-优化层级低位先做不可跳级)
- [2. 七条晋升硬标准](#2-七条晋升硬标准)
- [3. 层晋升语义（`required_level`）](#3-层晋升语义required_level)
- [4. 换语言（也是硬标准）](#4-换语言也是硬标准)
- [5. 三道强制门（`loop.py run`）](#5-三道强制门looppy-run)
- [6. `nextstep` 的强制动作](#6-nextstep-的强制动作)
- [7. 实测验证](#7-实测验证)
- [8. 待补（诚实清单）](#8-待补诚实清单)

---

## 0. 为什么必须有它（实测，不是推演）

真 arm（harness arm-C，`moe-layer-l1-opt`，72 turns / 1867s）：

| 指标 | 实测 |
|---|---|
| 引擎给出 P0 换库指令 | **10 次** |
| Claude 跑 `loop.py next` | 8 次 |
| Claude 跑 `scaffold_p0_variant` | **0 次** |
| Claude 实际做的 | 自造 `impl_i/j/k/l/m/n/o/p`（impl-a + CTA 数 / 去 clone = **P2 级**）|
| 结果 | pub-2048 `0.1824 → 0.1752`（-3.9%）；pub-4096 `+0.35%` → harness 判 `inconclusive` |

⇒ **`next` 说「该做 P0」没有任何约束力**。所以本机制的全部判据都落在
`loop.py run` 的**硬门**上，而不是靠提示词说服。

证据：`updates/handoff/REAL-ARM-P-LEVEL-2026-12-04.md`。

---

## 1. 优化层级（低位先做，不可跳级）

| 层 | 做什么 | 为什么在这个位置 |
|---|---|---|
| **P0** | 换库 / 换后端（aiter / lightop / hipblaslt…）| 不动 kernel，换实现栈，最便宜、天花板最高 |
| **P1** | 结构融合 / 布局（fusion-boundary / layout-pack / table-miss）| 改数据流边界 |
| **P2** | 执行配置（tile / 常驻 / 调度）| 不改语义，**最容易一头扎进来**的一层 |
| **P3** | ISA 级（矢量宽度 / 分支特化 / 指令选择）| 需要 SASS 验证 |
| **P4** | **创新性算法：数据加载与计算重叠**（FlashAttention / Mega-MoE / mHC 这类）+ 精度路径 | 换算法本身，上限最高 |

`LEVEL_ORDER = ("P0","P1","P2","P3","P4")` —— 单点定义在 `escalation.py`，
`nextstep` 的排序/判定全部委托它（两份实现曾经漂移过，见 `bound-to-class.yaml` 事故）。

### P4 = 创新性算法（不是「再调一轮参数」）

业主 2026-12-04：

> 「创新性算法 比如说 mhc / mega / mega moe / flash attn 这种
>  **用数据加载重叠计算**的算法创新思想，是我们一个很重要的手段。」

P0–P3 是「把现有实现调到硬件顶」；**P4 是换算法本身**，让搬运与计算在时间上重叠：

| P4 模式 | 代表 | 重叠什么 |
|---|---|---|
| `algo.overlap.tile-stream` | FlashAttention | 流式分块，不物化 N×N，边算边归约 |
| `algo.overlap.online-reduction` | online softmax / Welford | 消掉第二趟全量读 |
| `algo.overlap.async-double-buffer` | Mega / MegaMoE | 第 i+1 块加载与第 i 块计算交错 |
| `algo.overlap.mega-kernel` | Mega / MegaMoE | 层内多 kernel 合一，中间结果留片上 |
| `algo.overlap.expert-pipeline` | MegaMoE | expert 权重加载/通信与 GEMM 计算重叠 |
| `algo.overlap.hc-fuse` | mHC（本仓 `mhc-post-l1`）| 混合融进相邻算子 epilogue，消掉残差往返 |
| `algo.precision-path` | reduced-precision GEMM | 减总搬运量（与 overlap 正交）|

目录（机器可读）：`Plugins/ops/skills/auto-iteration/references/p4-algorithmic.yaml`
（每条 pattern 都要求候选写 `algorithm_change` / `equivalence` / `expect_basis` / `fallback`，
缺一条 → 候选有效性不成立）。

### ⚠️ 两条独立轴：**P 晋升** 与 **语言晋升** 不冲突

| 轴 | 是什么 | 档位 |
|---|---|---|
| **P 轴** | 方法/算法创新层级 | P0 → P1 → P2 → P3 → P4 |
| **语言轴** | 实现语言 | triton → tilelang → hip → asm |

- **P4 + triton 合法**（算法创新不一定要原生语言）
- **P2 + hip 合法**（结构天花板与 P 层无关）
- 任一轴晋升都**不"消耗"**另一轴；两轴判据独立计算
- 门禁消息带轴标签：`【P 轴】` / `【P 轴·跳级】` / `【语言轴】`，一眼能看出是哪条线在拒

---

## 2. 七条晋升硬标准

任一命中即触发，全部来自**机器可核的数据**（不来自散文）。

| 代号 | 名称 | 判据 | 数据来源 | 触发后果 |
|---|---|---|---|---|
| **E1** | 同层无进展 | 该层连续 ≥2 条 `REJECTED_NO_GAIN` | 账本 `level`+`decision` | 该层判走完 → 最低可做层上移 |
| **E2** | 流水线设计问题 | class=pipeline 无进展；或 SASS 里 `barrier` 密集 | 账本 + `runs/isa/` | 要求换 HIP（Triton 控不了 barrier/流水深度）|
| **E3** | 无法精细化排布 | class∈{layout,residency,isa-policy} 无进展；或 SASS 里 LDS 仍是 32-bit | 账本 + `runs/isa/` | 要求换 HIP（LDS swizzle / 寄存器 / 指令选择不可控）|
| **E4** | 实现形态到顶 | 同层已试 ≥3 个不同变体，最好进展 <0.5% | 账本 `delta_pct` | 该层判走完（不是某个点失败，是形态没空间）|
| **E5** | SASS 未验证 | 候选声明 `isa_expect` 但 `runs/isa/` 没有对应证据 | 候选 + `runs/isa/` | 声称的指令必须被反汇编证实，否则下一步就是补证据 |
| **E6** | 归因不成立 | `roofline.pmc_crosscheck.likely_limiter` 与已试候选 class 不匹配 | `roofline.json` | 攻错方向 → 回到 04 归因 |
| **E7** | 分支未优选 | SASS 热循环里仍有 `s_cbranch`（未展开/未按分支特化）| `runs/isa/` | 需要分支特化 → HIP |

### 判据纪律（很重要）

- **`INCONCLUSIVE` 不算无进展**：它是「没测准」，不是「试过没用」。
  否则一层只试 2 次没测准就被判死，等于用噪声关掉一整层。
- **没有 SASS 证据就不产 SASS 结论**：E2/E3/E7 只在 `runs/isa/*.json` 存在时触发。
  不编造（有测试守着）。
- **E1 只数 `REJECTED_NO_GAIN`**：`ACCEPTED_*` 说明该层有效，连击中断。

### SASS 信号从哪来

```bash
python3 -I scripts/tools/isa_probe.py kernels/<name>.so --json
```

输出里的 `patterns` 字段（`isa_probe.py` 的 `PATTERNS` 表）：
`branch` / `barrier` / `lds_b128` / `lds_scalar` / `waitcnt_vm` / `waitcnt_lgkm` /
`mma` / `global_load` / `slc` / `vmem_write_32` …

写进 `<卡>/runs/isa/<ts>.json`：
```json
{"tag": "impl-x", "patterns": {"branch": 0, "lds_b128": 12, "barrier": 2,
                               "waitcnt_vm": {"max_depth": 3}}}
```

---

## 3. 层晋升语义（`required_level`）

**= 第一个「有候选 且 尚未走完」的层**（`""` = 不强制）。

| 场景 | 返回 | 效果 |
|---|---|---|
| P0 有候选、未走完 | `""` | 正常做 P0，不额外限制 |
| P0 走完、P1 有候选 | `P1` | **P0 候选被 `run` 拒绝** |
| P0/P1 走完、P2 未走完 | `P2` | P0/P1 全拒 |
| 所有有候选的层都走完 | 最高层 +1 | 该造新层候选 / 换语言 |

> ⚠️ **不要写成「最高走完层的下一层」**。真实卡 `op-moe-layer-l1` 有 212 条历史记录
> （含旧 P2 的两连 NO_GAIN），那样写会返回 P3，**把从未试过的 P0/P1 静默跳过** ——
> 正是「不能一直停在 P0」要防的反面。第一版写错过，有测试守着。

---

## 4. 换语言（也是硬标准）

### Triton 的四个结构性天花板

| 天花板 | 对应 class | 后果 |
|---|---|---|
| barrier / 流水深度不可控 | `pipeline` | 换 HIP |
| LDS swizzle / 寄存器分配不可控 | `layout`, `residency` | 换 HIP |
| 指令选择不可控（矢量宽度 / 分支特化）| `isa-policy` | 换 HIP |
| fp8 细粒度缩放不可控 | `precision` | 换 HIP |

⇒ 这些类上「同层已判走完」= **必须换 HIP 原生实现**。

### 语言阶梯（四档，**非串行**）

```
triton  →  tilelang  →  cuda/hip  →  asm（仅在必要时）
```

业主 2026-12-04 的两句话要一起读：

> ① 「triton - tilelang - cuda/hip - asm（仅在必要的时候）」
> ② 「个别场景**可以直接 hip**，比如说 gemm 等高性能的场景，必须榨干硬件利用率，
>   这个晋升**不是串行的**」

| 档 | 语言 | 能控制什么 | 什么时候用 |
|---|---|---|---|
| 0 | `triton` | 高层 DSL，编译器全排 | 默认；memory-path / tier 类够用 |
| 1 | `tilelang` | 中间层：显式 layout / pipeline / swizzle | pipeline / layout / residency 类撞顶 |
| 2 | `cuda` / `hip` | 原生：barrier / 寄存器 / 指令 / fp8 全控 | tilelang 也撞顶；isa-policy / precision；**高性能算子直上** |
| 3 | `asm` | 手写汇编 | **仅当编译器被证明做不到**（E5/E7 + 已在 P3）|

**关键语义**

- `LANG_ORDER = ("triton", "tilelang", "hip", "asm")` 是**可达档位排序**，
  **不是「必须逐级走」的状态机**
- gate **只拒「档位不够」，不拒跳档** —— 直接声明 `language: hip`/`asm` 永远放行
- **高性能算子（GEMM / matmul / attention / MMA）最低档直接是 `hip`**
  （`is_high_perf_op()`）：这类算子的天花板在 DSL 表达力之外，先走 triton 只是浪费轮次
- `cuda` 与 `hip` **同一档**：本机 DCU gfx938 无 CUDA 原生路径（HIPIFY 纯搬运），
  `normalize_language` 把 cuda 归一成 hip —— 不构成一次「换语言」
- `asm` 只在 E5（声称指令 SASS 里没有）/ E7（热循环仍有分支）**且已到 P3** 时要求
- 到了 HIP 之后，继续推进的手段是**换层 / 换算法**（或必要时 asm），不是换语言

### 逐元素豁免（判据顺序很关键）

普通 elementwise（`silu` / `add` / `mul` / `rmsnorm` / `swiglu` / `rope` / `softmax` …）
**Triton 完全够用，不换语言** —— 换语言对逐元素没有结构性收益，该换方向/算法。

> 豁免必须在 E2/E3 **之前**判。顺序错了 `op-silu-mul` 会被误判要换 HIP（写过一次，测试抓到）。

### 全层走完

所有有候选的层都判走完 → 非逐元素强制 `hip`（「调参与换库到头，必须换实现形态」）。

### 编译配方

见 `Plugins/ops/skills/op-hip-compile/references/build-recipes.md`：
- 基础：`hipcc -O3 --offload-arch=gfx938 -fPIC -shared`
- 高端（借 `hbird-gemm`）：`/opt/dtk/bin/aicc` + `-mllvm` 调优 flag（逐个加、`inspect_so` 验证）
- 编后自检：`inspect_so.py` —— **private 段必须为 0**

---

## 5. 三道强制门（`loop.py run`）

在既有六道门（契约 / done_when / 预算 / 瓶颈归因 / 角色 / base 策略）之后加：

| 门 | 判据 | 拒绝信息 |
|---|---|---|
| **层晋升门** | 候选层 < `required_level` | 强制晋升：… 已走完的层不许再跑 |
| **语言门** | 候选语言 < `required_language`（`triton < tilelang < hip < asm`）| 强制换语言：… **可以直接跳档，不要求逐级** |
| **跳级门** | 候选层 > 最低未走完层，且低层还有未试候选 | 跳级未授权：先做 P0，或写 `skip_level_reason` |

### 跳级门为什么要存在

层晋升门只拦「走完了还回头」，**拦不住「跳过没走完的低层」** ——
而后者正是真臂实测的失败形态（P0 一条没试，直接 P2 调参收工）。

唯一逃生口：候选显式声明
```yaml
skip_level_reason: "aiter-ck-moe 在本机没有可用的整层入口（registry 已证）"
```
理由必须可核，不是散文。

### 语言声明

候选要跑在 HIP 上，必须显式声明：
```yaml
language: hip
```
不声明 = 默认 `triton` = 被语言门拒绝。

---

## 6. `nextstep` 的强制动作

硬标准命中、且没有对应语言的候选 → 直接给**换语言配方**（不是提示）：

```
task_type: implement
language: hip
why: **强制换语言**（硬标准命中，不是建议）：E1 同层无进展：P2 连续 2 次 …
manual_steps:
  ① 读 op-hip-compile/references/build-recipes.md
  ② 写 .hip 实现（barrier/流水深度、LDS swizzle、寄存器分配、指令选择）
  ③ 编译（hipcc -O3 --offload-arch=gfx938 -fPIC -shared）
  ④ 候选声明 language: hip，再跑 loop.py run
```

---

## 7. 实测验证

### 真实卡（`op-moe-layer-l1`，212 条历史账本）

```
required_level = P0                    # P0 有候选未走完
最低未走完层   = P0
p0-swap-aiter-ck-moe → 放行
p2-occupancy         → 拒绝：跳级未授权
p4-precision-drop    → 拒绝：跳级未授权
```

### 造 P0 两连 NO_GAIN

```
required_level = P2                    # P0 走完、P1 无候选 → 跳 P2
p0-a → 拒绝：强制晋升（已走完的层不许再跑）
p2-b → 放行
```

### 换语言端到端

```
P2 的 pipeline 类两连 NO_GAIN
→ escalation_reasons: E1 + E2
→ next: task_type=implement, language=hip, why=**强制换语言**（硬标准命中）
```

### 测试

`Plugins/ops/tests/test_escalation.py` —— **21 passed**，覆盖：
E1–E7 全部判据 · 三道门 · 逐元素豁免 · 判据顺序 · 无证据不编造 · 单点定义一致。

---

## 8. 待补（诚实清单）

| 项 | 状态 |
|---|---|
| `runs/isa/` 生产者 | ⚠️ 本仓卡里还没有人写 SASS 证据 → E2/E3/E7 目前**不会触发**（没有数据）。需要 `next` 在 P3/P4 时主动要求产 `runs/isa/` |
| K-Branch 编排（audit 节点 06/07）| ❌ 仍缺：`gen_level_candidates` 只做「按层出题」，不做「同层多分支生成 + 选优」|
| 策略记忆（audit 节点 11）| ❌ 仍空白 |
| 冠军可执行性（audit 节点 13 三源冲突）| ❌ 仍待做 |
