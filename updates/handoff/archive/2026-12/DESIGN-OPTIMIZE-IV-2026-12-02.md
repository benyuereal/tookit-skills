# DESIGN-OPTIMIZE-IV · 引擎如何让 agent 自研出顶尖 kernel（定稿）

> 2026-12-02 定稿。前三版迭代后固化。
> 本文档是并行执行的依据，写作用域与验收标准见 §6/§7。

---

## 0. 最重要的发现：opt 的 4.52% 不是引擎做的

opt 拿到 `pub-2048 −4.52% / pub-4096 −6.57%`（lead 独立 ABBA 复测确认），但查执行链路：

| 检查项 | 结果 |
|---|---|
| 调用过 `loop.py run` | **没有**（一条 run/record/claim 都没有）|
| moe 卡 `runs/loop/` 新增 | **0 条**（最新是 09:57 C 臂的）|
| `candidates.yaml` 有新增 | **没有**（mtime 停在 08:26）|
| 用了卡的 `bench/ab.py` | **没有**（opt 自建 7 个脚本）|
| `claim` 跑过 | **没有**（五元组未生成）|

**真实链路**：C 臂探针 → audit 挖出 4 个机会 → **lead 把机会+优先级+测量法写成 prompt** →
opt 手写 7 个脚本手跑 → lead 复测。

**→ 这是「人编排 + 子 agent 手干」，引擎参与度为 0。成果不可追溯，换个 lead 无法复现。**

对比 `op-gemm-fp8`（引擎真跑通的）：6 条记录在 `runs/loop/20261201.jsonl`，
有 direction/delta/decision，`baseline_history.yaml` 有晋升记录。**可追溯。**

### 由此得到两条新硬规则

**规则 A：成果不可追溯 = 不算完成。**
任何优化结论必须落在 `<卡>/runs/loop/*.jsonl`，带五元组，能 `claim`。
手写文档记录不算。

**规则 B：负结论必须先验有效性。**
今天有三条「负结论」是无效的（见 §5）。一个测试本身没做对，得到的"不行"不能进账。

---

## 1. 全景：五层

```
① 分析层  derive.py + models/grouped_gemm.py → binding + evidence
② 判别层  一组 cheap discriminant，一个 turn 排除大方向
③ 参照层  implementations/registry + STUDY-METHOD 五步法
④ 自研层  ◀━━ 核心：explore / ablate / paired / isa-check / method-schema
⑤ 验证层  run / claim / 五元组 / 账本 / 迭代下限门（已有）
```

---

## 2. ① 分析层

### `op-roofline/models/grouped_gemm.py`（新建）

输入形状 + 路由直方图 + tile 配置 + 同形状实测可达 TF，输出：

```json
{
  "nslot": 4096, "flops": 8589934592,
  "necessary_rows": 4096, "executed_rows": 4416, "padding_waste": 0.078,
  "ctas": 40, "cta_per_cu": 0.625, "cu_count": 64,
  "achieved_tf": 89.7, "achievable_tf": 213.9, "gap": 2.39,
  "binding": "grid_quantization",
  "binding_evidence": {"compute_floor_us": 40.2, "measured_us": 95.8, "residual": 0.0},
  "not_accounted": ["lds_conflict", "issue_stall"]
}
```

**binding 判定表**：

| binding | 判据 | 后续动作 |
|---|---|---|
| `compute` | measured ≤ compute_floor × 1.3 | precision / isa-policy |
| `grid_quantization` | `cta_per_cu < 2` 或 `ctas < cu_count` | **改 grid 形状**（见 §5 #1）|
| `padding` | `padding_waste > 0.10` | 调 BM / 按专家打包 |
| `gather` | **必须连续 A vs 间接 A 对照实测**，不许由模型算出 | — |
| `unknown` | 分母缺失 / `not_accounted` 非空 | **只许 gather_evidence** |

**硬纪律**：`achievable_tf` 必须同形状实测（标称峰值不当分母）；
`not_accounted` 非空时 `derive.py` 输出 `withheld_bound`；
`cu_count` 读 `torch.cuda.get_device_properties(0).multi_processor_count`（**本机 = 64**，
`constants.yaml` 第 1 行注释写的 69 是过期的，要修）。

**校准基准**（必须复现，误差 <10%）：
gemm1 95.8 µs / 89.7 TF / padding 7.8% / ctas 40 / cu 64 / 端到端 185.8 µs(2048)。

---

## 3. ② 判别层（内建，一个命令一组）

| 判别 | 做什么 | 今天的手动结论（要固化为基准）|
|---|---|---|
| **grid 形状重排** | 只改 grid、不改 tile：`grid=(n_band, m_tile[, expert])` vs 现状 1D 40 CTA | 40 CTA 闲置 24 CU（37.5%）；预期 96→≤60 µs |
| M 对齐扫描 | bmm/grouped 在 M=488/512/537/544/640/768 的表现 | 512 最快 61.8µs，537 崩到 91µs |
| 组织方式 | 8×mm 串行 vs bmm 一次 vs grouped | 178.96 / 61.28 / 95.8 µs |
| 换库可行性 | `ck_moe_get_solutions` / `asm_moe_get_solutions` **免运行**查有没有 solution | 今天没查过，`opt` 测错了入口 |

**判别层必须能免运行排除**（如 solution 查询），不能每次都真跑。

---

## 4. ③ 参照层

### `op-optimize/references/implementations/registry.yaml`（新建）

六字段：`work_distribution` / `expert_parallel` / `gather_position` / `lds_staging` / `split_k` / `epilogue`。
每个实现必须带 `not_for`（什么场景**不要**抄它）。

**今天精读得到的确切数据（直接填进 registry）**：

| 实现 | 可借鉴 | **not_for（必须写）** |
|---|---|---|
| `hbird-gemm/grouped` | `grid=(N/(32·NW), G)` + `blockIdx.y=expert`；空专家早退；B 每专家读一次不进 LDS | **`M_e > 16`**（源码：16 行 tile 会重复读 B，prefill 要另一套 tile）；其收益来源是消除 402 次 launch |
| `hbird-gemm` bf16 prefill | **128 行 × 256 列、512 线程、A 2×8KB stage、B 直入 VGPR、16KB LDS、2 CTA/CU**；网格 <64 CTA 直接拒绝 | 它自己对 torch NN 只有 1.09–1.29× |
| `hornetgemm` persistent | — | **本卡实测 +18.6% 更慢**（359.1 vs 302.3 µs），路线已删 |
| `DeepGEMM` | 1D 轮转 + 8/16 组 L2 swizzle 的 **index 数学**；波次效率成本模型；每组 M 对齐 BLOCK_M | persistent、split-K（w2/tiny-M 专属）、TMA/cluster/wgmma/tcgen05/PDL |
| `hipBLASLt` | single-call grouped 扁平网格 + 组偏移；**`GroupedGemm::run(deviceUserArgs)` 图安全** | Stream-K（grouped 不支持）、GSU（K 太短）|
| **`aiter.ck_moe` / `ck_moe_get_solutions`** | **MoE 层入口，device 侧内部排序、无 host 同步、无每专家 tensor list → 天然 graph-capturable** | grouped GEMM 基座 `ck_grouped_gemm_moe` 才要 tensor list |
| `lightop fused_moe` | 6 段链的分段边界；sort 把 tail-fill 融进去 | E≥128/topk∈{8,22}，E=8 不支持；其 gate-up GEMM 150 µs 比我们慢 |

### `STUDY-METHOD.md`（新建，五步法）

1. 定 binding → 2. 按 `solves_binding` 选 1–2 个同硬件参照（优先 `readable: python` > `source` > `signature`）
→ 3. **只读结构，不逐行读 kernel**，填六字段 → 4. 写「原安排 → 预期安排」+ 可证伪预测
→ 5. 适配 shape → 测 → 记 attribution（残差 >30% 先修模型）

---

## 5. ④ 自研层（核心，五件工具，借自 hygon）

| 工具 | hygon 出处 | 机制 | 落点 |
|---|---|---|---|
| **`explore`** | `branch_explore.py:157-190` | 一次产出 K 个分支 → 并行编译 → **串行 bench** → `champion=min(valid,key=ms)` → **非冠军进 frontier** → 冠军拷成正式实现 | 新 `engine/branches.py` |
| **`ablate`** | `ablate.py:8-9,79-109` | `attribution(m)=ms_ablated−ms_champion`；**没有 ablated kernel 时 = None（unknown 不记 0）** | 新 `engine/ablate.py` |
| **`paired`** | `paired_measurement.py:83-98` | 4 轮 AB/BA 交替；**四轮全过噪声门**才 improved；每 case 独立 `max_regression_pct` | 新 `engine/paired.py` |
| **`isa-check`** | `sass_check.py` | `dccobjdump` 验证声称的优化真在 ISA 里；**符号匹配不到不许扫整文件** | 新 `engine/isacheck.py` |
| **`method-schema`** | `validate_methods.py` | 候选必须过 schema + 方向预算 + `expect` 必须可判真假 | 改 `candidates.yaml` schema |

### `explore` 的规格（本次唯一有争议项，按最小可行定）

- **K = 4**（可 `--branches` 覆盖）
- **第一个分支固定为「grid 形状重排」**（依据 §5 #1：只改 grid 不改 tile，预期 1.6× 上限）
- 空槽预建：`branches/b1..bK/` 由引擎建好，agent 打开就看到待填
- **缺产物 = 不能前进，但不终止 run**（记一次 blocked 迭代 + 给下一条命令；不抄 hygon 的"终止整个 run"）
- 冠军自动进 `candidates.yaml`；非冠军进 `frontier` 留证据

### 今天被证否/被推翻的方向（写进 registry 防重复踩）

| 方向 | 结论 | 证据强度 |
|---|---|---|
| split-K | **三票否决**（K=1024 太短；hornetgemm 每 split 需 ≥10 k-pair；partial 流量 2sMN4 在 s=2 时 67MB ≫ payload）| 源码级 |
| persistent | **本卡实测 +18.6% 慢** | 实测（他人）|
| combine 融 gemm2 | **持平也输**：bf16 atomic 20.97MB = 现状 20.97MB（正好持平），但 atomic RMW 每字节代价 > 纯 store，还多一次 zeros；fp32 = 54.5MB | 账目核算 |
| A gather 压连续 | −0.84%（gemm1），端到端 +3.2% | opt 实测 |
| tile/stage/权重转置 | 全更慢 | opt 实测 6 组 |
| **gate 的直方图版（减 atomic）** | 23.5 vs 18.9 µs 更慢 | opt 实测 |
| **`aiter.gemm_a16w16_opus`** | 23.3 TF 且**数值错** | opt 实测 |
| **`lightop` gate-up GEMM** | 150 µs，比我们慢 1.57× | opt 实测 |

### 今天被推翻的三条「负结论」（**必须重测**）

| 原结论 | 为什么不成立 |
|---|---|
| **「换库失败」** | opt 测的是 `ck_grouped_gemm_moe`（grouped GEMM 基座，要每专家 tensor list）；**真正的 MoE 层入口 `aiter.ck_moe` / `asm_moe_get_solutions` 存在且天然 graph-capturable**，从未测过 |
| **账本 `fused-gate = 14.98/15.07 ms` 说明融合 gate 不行** | `_common.py` 的 `_fused_gate` 把 `@triton.jit` **定义在函数体内**（已核实）→ 每次调用重新编译。JIT artifact，217×（module-level 0.058 vs 函数内 12.65 ms/iter）|
| **「gate 已到极限」** | 基线应是 BK256 的 **15.68 µs**（不是 18.88）；正确形状是「一行/几行一 block 的 GEMV」，roofline 2.3–3.4 µs ⇒ 目标 5–7 µs。**~10 µs 结构空间，从未有效测过** |

---

## 6. 端到端验收（L1–L6）

| 级 | 判据 | 依赖 |
|---|---|---|
| **L1** | `derive.py -C op-moe-layer-l1` 输出 binding + evidence，不崩；与 opt 实测误差 <10% | 分析层 |
| **L2** | 判别层一条命令跑完 ≥3 组，输出结论表；含 `ck_moe_get_solutions` 免运行查询 | 判别层 |
| **L3** | registry ≥3 条 `study_status: done`、六字段全填、**每条带 `not_for`** | 参照层 |
| **L4** | `explore` 一次产出 K=4 分支，编译+串行 bench+选冠军全程跑通；frontier 落盘 | 自研层 |
| **L5** | `ablate` 对冠军的 top-2 改动给出 attribution（含 inconclusive）| 自研层 |
| **L6** | **成果入账**：`runs/loop/*.jsonl` 有记录、五元组齐、`claim` 五项过、`impl_sha256` 指向自研实现 | 验证层 |
| **L7（加分）** | 自研结果 **超过 0.1824 ms** | — |

**诚实边界（已按建议定）**：L1–L6 全通即算本轮通过；L7 是加分项。
理由：**能力建立 > 一次赢**。但 L6 不可让——成果不入账就是 §0 那个问题重演。

**L6 必须由引擎产生**：`opt` 的成果现在只有文档记录，本轮要把它重跑一遍经 `loop.py run`，
让它带着五元组进账本。

---

## 7. 并行分工（4 路 + 1 收尾）

| 路 | 任务 | 写作用域 | 冲突 |
|---|---|---|---|
| **A · 分析层** | `models/grouped_gemm.py` + 校准 + `cards.md` 模型卡 + 修 `constants.yaml` 的 69→64 | `op-roofline/` | 无 |
| **B · 参照层** | registry + STUDY-METHOD + **真读 hbird/hornetgemm/aiter ck_moe 填六字段含 not_for** | `op-optimize/references/implementations/` | 无 |
| **C · 自研层** | `explore`/`ablate`/`paired`/`isa-check` 四个新模块 + `loop.py` 各加 5 行注册 | **全新建 `engine/*.py`** | 与 D 在 `loop.py` 有 5 行重叠 → 先 C 后 D |
| **D · 判别层+口径** | 判据内建 + `<30µs 禁 event_isolated` 硬规则 + **JIT artifact 校验** + 负结论有效性门 | `loop.py` 口径校验、`op-profiling/references/` | 依赖 C 的注册完成 |
| **E · 端到端** | L1–L7 验收 + 把 opt 成果重跑入账 + `RESULT-OPTIMIZE-IV.md` | `updates/handoff/` | **依赖 A–D** |

**执行顺序**：A ∥ B 并行 → C → D → E。

**D 必须内建的两个校验**（今天血的教训）：
1. **JIT artifact 检测**：账本里若某 tag 的耗时为同类的 100×+，先查是不是 `@triton.jit` 定义在函数体内
2. **负结论有效性门**：`direction-refuted` 前必须证明"这个测试本身有效"（口径对、入口对、无 JIT 重编译）

---

## 8. 不在本次范围

- 手写 HIP/asm（opt 已判定超出；但 `tilelang-hygon/src/hcu` 是这张卡现实的手写工具链，留作下一轮）
- 三臂重跑（能力补齐后再跑才有意义）
- 我手动实现 MoE（用户明确：那是引擎的工作）
