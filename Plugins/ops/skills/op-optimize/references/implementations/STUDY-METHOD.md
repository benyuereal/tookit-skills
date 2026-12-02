# STUDY-METHOD.md —— 参照实现研读法（五步）

> 用途：`derive.py` 给出 binding 之后，从 [`registry.yaml`](registry.yaml) 挑 1–2 个
> **同硬件**参照实现，**只读结构**填六字段，产出「原安排 → 预期安排」+ 可证伪预测。
> 不是把别人的 kernel 逐行读一遍，也不是看到签名就下"换库"的结论。
>
> 方法骨架借自 hygon 的 `assembly-guided-optimization.md:20-24`（五步窗口法）：
> 先定问题 → 画原安排→预期安排 → 只读相关窗口 → 放回完整实现验证。这里把
> "读自己 kernel 的汇编"换成"读别人的 kernel 结构"，三条内核不变：
> **先有分母、只读相关段、预测必须可证伪**。

---

## 0. 什么时候做这一步

**触发条件（满足任一）：**

- `derive.py` 的 binding 已出，但候选列表为空，或 `measured / floor` 残差 > 30%；
- 同一方向连续 2 次结构性判死（编译期不可行 / 资源预算必然爆 / 输出不 bit-exact）；
- 现有实现的结构本身被怀疑（如 grid 形态、LDS 驻留档），而不是参数没调对。

**不做的情况：** 已有候选能直接测 → 先测（测一次比读十个实现便宜）；
binding 缺失或 `not_accounted` 非空 → 只许 gather_evidence，不许挑参照动手。

**先修模型再换招：** 残差 > 30% 时先修 `derive.py` / `constants.yaml` / 分母，
而不是找一个更厉害的参照。模型错了，换什么参照都测不出归因。

---

## 1. 定 binding（来自分析层）

输入是 `op-roofline/derive.py` 的 `binding`（`compute` / `memory` /
`grid_quantization` / `padding` / `gather` / `launch` / `unknown`）与
`layer` 字段（`implementation` / `interface_split` / `necessary_work` /
`measured|unknown`，见 `EXECUTION-PLAN-2026-12-02.md:365-377` 的 diagnose 决策门）。

| binding | 含义 | 参照该看哪一类 |
|---|---|---|
| `compute` | 实测贴住有效算力地板 | 计算密集的 tile/pipeline（hbird prefill、DeepGEMM legacy） |
| `memory` | 实测贴住带宽地板 | 少搬字节 / 一次覆盖（hbird grouped、lightop 分段） |
| `grid_quantization` | CTA 数填不满 CU / grid 形状不匹配 | **一次 launch 覆盖多 tile/多专家**（hbird grouped 的 grid、DeepGEMM legacy 的 pid 数学） |
| `padding` | 每专家行数对不齐 tile，填充浪费 > 10% | 按 M 对齐/legacy 的 padding 处理 |
| `gather` | **必须连续 A vs 间接 A 对照实测才成立**，模型不许自己算出 | pre_compact（lightop align、aiter grouped 的 pre_compact） |
| `launch` | `launch_us / t_actual > 0.30` | 整层入口（aiter.ck_moe 的入口粒度） |
| `unknown` | 分母缺失 / `not_accounted` 非空 | 先采集证据，不选参照 |

**硬规则：** `layer == implementation` 只许 `tune`（删掉多做的工作）；
`layer == interface_split` 才许 `structure`（改结构，如"只改 grid 不改 tile"）；
`necessary_work` 要换算法，选参照没用。

---

## 2. 按 `solves_binding` 挑 1–2 个同硬件参照

**筛选顺序（严格按序，前一步能筛掉就不进入下一步）：**

1. `study_status == done` —— `todo` 只能当线索，**不能当依据**；`in_progress` 只能用来
   问"还缺哪个字段"，不能引用结论。
2. `solves_binding` 含当前 binding —— 不含就不解决这个问题，抄了也白抄。
3. `hardware_scope` 含本卡（`gfx938`）—— 不含就把它的收益数字从分母里去掉。
   `unknown` 的条目可以先读结构，但**不许把它的性能数当本卡分母**。
4. `readable`：`python` > `source` > `signature`。能读结构 > 只能读签名；
   `signature` 级只用来定调用契约（参数含义、是否 host 同步、是否要 per-expert tensor list）。
5. `priority == high` 优先（已被本项目验证过或收益来源与我们吻合）。

**一次最多 2 个参照。** 3 个以上会变成拼盘：测出收益分不清是谁的功劳，失败也归因不了。

**先读 `not_for`，命中就换。** 不是"读完再判断"，是**先排除**——
`not_for` 是这张 registry 存在的主要理由（例：hbird grouped 的 `M_e > 16`，
我们 M_e=512 命中后直接换，不用再读它的 kernel）。

---

## 3. 只读结构、不逐行读 kernel，填六字段

**读什么（六字段 + 契约）：**

| 字段 | 要回答的问题 | 去哪找 |
|---|---|---|
| `work_distribution` | 静态 grid / work-queue / persistent？ | host 入口的 grid 公式、kernel 里的 `blockIdx`/atomic 抢 tile |
| `expert_parallel` | 专家维在哪：一次 launch 展开 / 每专家一次 / blockIdx 维 | host 的 grid y/z、kernel 里 expert id 的来源 |
| `gather_position` | A 行 gather 在 GEMM 前（pre_compact）/ GEMM 内间接 / 融合读 / 无 | pack/align kernel 是否存在；GEMM 里是否有索引变换 |
| `lds_staging` | stages、BK、LDS 字节 → CTA/CU 档 | `__launch_bounds__`、动态 LDS 大小、双缓冲结构 |
| `split_k` | 无 / 显式（fp32 planes + reduce）/ stream-K | host plan 的 split 规则、epilogue 写不写 plane |
| `epilogue` | 独立 kernel / 融合 / decode 量化 | 有没有 act/weight/combine 的独立 kernel |

**不读什么：** mma 宏、寄存器排布、`s_waitcnt` 细节、autotune 内部。
除非**已经决定要改到那一行**——那时才读，且只读那一段（回到 hygon 五步法的
"只把有关窗口交给实现上下文"）。

**每字段的写法：**

- 结论必须带 `文件:行号`；一行不够就多行。
- 填不出写 `unknown`，`evidence` 写"未读到"以及卡在哪（哪一层没源码/没符号）。
- **禁止"看起来是…"**。如果只能从签名推断，写"从签名推断"并明确这不是源码证据。
- `n/a` 只用于"该实现不算 GEMM/该字段不适用"（如探测类入口、纯 DSL），不是"没读"。

**同步更新 `abandoned_routes`：** 读的时候最容易发现"为什么源码长这样"——
作者试过什么又放弃了（persistent、按需 tile list、16 行 tile 做 prefill …）。
把有证据的（实测数字 / 源码注释 / 决策记录）记进 registry 的 `abandoned_routes`，
`verdict` 写**为什么放弃**，不要只写"试过"。

---

## 4. 写「原安排 → 预期安排」+ 可证伪预测

照 hygon 五步法第 4 步：**在改动前**画出对照表，不许先改代码再补理由。

| 项 | 原安排（我们） | 参照安排（file:line） | 预期安排（改后） | 预测（可证伪） |
|---|---|---|---|---|
| grid | 例：1D 40 CTA | 例：`grid=(N/(32·NW), G)`，blockIdx.y=expert（`grouped_host.cpp:80`） | 例：expert 维进 grid，CTA 数 ≥ 2/CU | 例：gemm1 95.8 → ≤ 60 µs（−37%），判据=同 bench 50 iters、MAD 门 |
| LDS/stage | … | … | … | … |
| gather | … | … | … | … |
| epilogue | … | … | … | … |

**预测的三条硬要求：**

1. **带量级**（µs / TF / GB/s / CTA 数），不是"应该会快"；
2. **带判据**（哪个 bench、多少 iters、过不过 MAD 门、正确性用什么比）；
3. **带反例条件**（什么结果算预测失败、失败后说明模型的哪一项错了）。

只写方向不写量级 → 回 §1 补分母（floor）。预测失败时先修模型，再决定要不要换参照。

---

## 5. 适配 shape → 测 → 记 attribution

**适配清单（逐条写"改/不改/为什么"）：** 形状、布局（权重打包/transpose）、
精度、专家数、topk、padding 规则。区分**语义变化**（必须改，否则算错）与
**调参**（可以先不动）。

**测：** 走 `op-bench` 口径；一次只改一处；A/B 交替（ABBA）避免顺序偏置。

**归因：** `residual = measured - floor`。

- `residual > 30%` → **先修模型/分母**，不许把差异算成"这招的功劳"；
- `residual <= 30%` → 收益可以记给这次结构改动；
- 没测出收益也要记：写清"预期 X、实测 Y、差值归因到哪一项"。

**回写 registry：** 新的结论/纠正/证伪要更新对应 entry 的 `evidence` / `not_for` /
`abandoned_routes`；被实测证明"对我们无效"的参照，`not_for` 加一条带数字的，
**不删 entry**（防止下一个 agent 再踩）。

---

## 6. 读实现不止读源码：追 PR/MR 与 review

（hygon `SKILL.md` §1 的要求）把 HCU 案例追到 **PR/MR 描述、review 讨论、固定源码、
调用点和测试**；本地缺答案时主动查线上 PR/MR。

为什么：**"为什么放弃另一个方案"通常只写在 PR/MR / review / 决策记录里，不在代码里。**
代码只告诉你"现在是什么"，不告诉你"试过什么、为什么没选"。

在本卡可做的具体动作：

- `/workspace/hbird-gemm` 有 `.git`：`git log --oneline --all -- docs/w12/records/`、
  `git log -S "persistent" --oneline`、`git log -p --follow <file>` 找决策提交；
- 它的决策记录在 `docs/w12/records/2026-11-m160.md`（persistent：`:2592` +18.6%、
  `:2656-2662` 路线已删）——**这类"曾经试过又放弃"就是 registry 的 `abandoned_routes`**；
- aiter / DeepGEMM / hipBLASLt 是外部 repo：用 `git log` / 上游 PR 号 / CHANGELOG
  交叉验证（例：hipBLASLt 的 grouped 支持在 `CHANGELOG.md:212,:219-220`）。

**纪律：** 追到的 PR/MR/review 结论要与源码独立核对；引用的链接/commit hash 写进
`evidence`，不能只写"PR 里说的"。

---

## 7. 三类常见失败（2026-12-02 真实踩过）

| 失败 | 机制 | 正确做法 |
|---|---|---|
| 抄 hbird grouped 到 M_e=512 | 16 行 m-tile → B 重读 32 次，收益（省 402 次 launch）与我们无关 | 先读 `not_for`，命中就换参照 |
| 把 `ck_grouped_gemm_moe` 当 `ck_moe` | 基座 API 吃每专家 tensor list + host pad/slice → 打断单 graph | 区分"层入口"与"基座 API"两类 |
| 用 `-2`（grid<64 拒绝）推断 prefill | 该规则只在 decode/≤192 行分支；prefill 分支薄 grid 走 split-K | 证据要指到**真实分支**行号，不指到注释 |
| 只读签名就下"换库失败" | 都是 `moe` 名字，入口类不同（层入口 vs 基座） | 按 registry 的 `entry` 分类 + 读 C++ 实现确认 host 同步 |
| 抄 persistent | 本卡实测 +18.6% 更慢，路线已删 | 先看 `abandoned_routes` |

---

## 8. 维护规则（registry 怎么长大）

- **新增实现**：加 entry，六字段 + `not_for` + `evidence`；`done` 要真读且行号自洽。
- **结论变化**：改 `evidence`，不删历史；被证伪的方向进 `not_for` / `abandoned_routes`。
- **状态升级**：`todo`（只有签名/目录）→ `in_progress`（读了没读懂，写清卡在哪）→
  `done`（六字段齐全 + ≥3 处行号 + `not_for` 非空）。
- **别名**：同一 repo 的 symlink / 旧 checkout 记在 `aliases`，不重复登记
  （例：`/workspace/hornetgemm -> /workspace/hbird-gemm`）。
- **自己**：`our-impl` 永远在第一条，它是**冻结测速基线**而不是 oracle ——
  oracle 是 `_common.reference()`（fp32 逐专家），当前 best 不能替换 oracle 或重设容差
  （`EXECUTION-PLAN-2026-12-02.md:379-388` §10.4 四种起点角色）。
- **改词表**（binding/family/枚举）：同时改 `registry.yaml:vocab`、`validate.py`、
  `derive.py` 消费端，跑 `python3 validate.py --check-exists` 必须通过。
