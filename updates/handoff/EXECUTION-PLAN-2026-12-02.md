# EXECUTION-PLAN · 从无到有写一个优化完善的 MoE

> 2026-12-02 定稿。**这份文档是各子 agent 的执行依据**，每张任务卡自包含。
> 上位文档：`DESIGN-OPTIMIZE-IV`（五层）、`DESIGN-V4.1-ABSORPTION`（方法论吸收）、
> `E2E-ACCEPTANCE`（最终验收）。本文件把三者合成可执行的任务分解。

---

## 0. 总目标（一句话）

> **拿掉卡里的答案，只给题面和参考实现，看 agent 能不能用引擎从零写出一个超过 lightop 的 MoE。**

| 项 | 值 |
|---|---|
| 基线（lightop）| 0.943 / 1.356 ms |
| **合格线** | **< 0.943 / 1.356 ms**（从零写的东西超过厂商库）|
| 良好线 | < 0.472 / 0.678（2×）|
| 优秀线 | < 0.30 / 0.42 |
| 参考上限 | 卡内 26 轮人工 = 0.1824（5.17×）|

**这条线能不能成，取决于五层能力是否真的接进了引擎。**
所以本轮不是在"做优化"，是在**把优化能力装进引擎**，然后用裸题验证。

---

## 1. 当前状态盘点（开工前必读）

### 已提交（不用重做）

| 提交 | 内容 |
|---|---|
| `346cc1b` | 4 道污染门（跑批树 / home / `/tmp` / transcript 轮转）|
| `2354f12` | `impl_sha256` 钉真 impl、`nextstep` 催 report、剩余预算行 |
| `4cff525` | 3 个引擎 bug（`--rounds` 被卡覆盖、claim 的 `card` 未定义、`_doc` 未初始化）|
| `824f0e1` | 知识/证据分离：`knowledge/best_known.json` + `distill_knowledge.py` |
| `79d57cf` | **opt 成果：−4.52% / −6.57%**（lead 独立 ABBA 复测确认）|
| `9edd7f9` / `49b7350` / `e2f196d` | 设计 IV / 吸收清单 V4.1 / 裸题验收标准 |

### 进行中（两个子 agent 在跑）

| agent | task | 内容 | 需追加 |
|---|---|---|---|
| `model-a` | task-9 | `op-roofline/models/grouped_gemm.py` + 校准 | **加 `layer` 字段**（见 T-A）|
| `registry-b` | task-10 | `implementations/registry.yaml` + STUDY-METHOD | 无 |

### 待发（本文件要派出去的）

| agent | task | 内容 |
|---|---|---|
| `selfdev-c` | T-C | 自研层：explore / ablate / paired / isa-check + 吸收纪律 |
| `gates-d` | T-D | 判别层 + 口径硬规则 + 负结论有效性门 |
| `e2e-e` | T-E | 裸题端到端验收（最后跑）|

### 已知硬结论（**所有 agent 必须遵守，不许重复试**）

| 方向 | 结论 | 证据 |
|---|---|---|
| split-K | **否决**（K=1024 太短；hornetgemm 每 split 需 ≥10 k-pair；partial 流量 2sMN4 在 s=2 时 67MB ≫ payload）| 源码级 |
| persistent | **本卡实测 +18.6% 更慢** | hornetgemm `m160.md:2586-2613` |
| combine 融 gemm2 | **持平也输**（bf16 atomic 20.97MB = 现状 20.97MB，但 RMW 每字节贵于纯 store，还多一次 zeros；fp32=54.5MB）| 账目核算 |
| A gather 压连续 | −0.84%（gemm1），端到端 **+3.2%** | opt 实测 |
| tile/stage/权重转置 | 6 组全更慢 | opt 实测 |
| `aiter.gemm_a16w16_opus` | 23.3 TF **且数值错** | opt 实测 |
| `lightop` gate-up GEMM | 150 µs，比我们 95.8 慢 1.57× | opt 实测 |
| **hbird grouped 16 行 tile** | `M_e > 16` 会重复读 B，**我们 M_e=512 不在它服务范围** | hbird 源码注明 |

### 三条被推翻的「负结论」（**必须重测**）

| 原结论 | 为什么不成立 |
|---|---|
| 「换库失败」 | opt 测的是 `ck_grouped_gemm_moe`（基座）；**真正的 MoE 层入口 `aiter.ck_moe` 存在且 graph-capturable**，从未测过 |
| 账本 `fused-gate=15ms` 说明融合 gate 不行 | `_common.py` 的 `_fused_gate` 把 `@triton.jit` **定义在函数体内**（已核实）→ JIT artifact，217× |
| 「gate 已到极限」 | 基线应是 BK256 的 **15.68 µs**；正确形状是「一行几行一 block 的 GEMV」，roofline 2.3–3.4 µs ⇒ 目标 5–7 µs，**从未有效测过** |

---

## 2. 任务卡 T-A · 分析层（进行中，需追加）

**负责**：`model-a`（task-9，已认领）

### 追加要求（原任务不变，只加一条）

模型输出增加 `layer` 字段（来自 hygon 分层成本模型）：

```json
"layer": "interface_split",
"layer_why": "grid 只有 40 CTA 而 CU 64 → 不是实现多做工作，是拆分/接口造成的交接"
```

| layer | 含义 | 允许动作 |
|---|---|---|
| `necessary_work` | 算法必要工作量 | 只能换算法 |
| `interface_split` | 当前拆分/接口造成的交接 | 融合 / 重排 grid |
| `implementation` | 当前实现多做了工作 | 改实现 |
| `measured` | 纯实测，未归类 | — |

**判据**：`cta_per_cu < 1` 且 tile 全平 → `interface_split`（不是 `implementation`）。

### 验收（原 + 追加）
1. 复现：`flops=8589934592`、`padding_waste≈0.078`、`ctas=40`、`cta_per_cu=0.625`、`binding=grid_quantization`、`gap≈2.39`
2. **新增**：`layer == "interface_split"` 且 `layer_why` 能解释"为什么不是 implementation"
3. 提交 hash（不 push）

---

## 3. 任务卡 T-B · 参照层（进行中）

**负责**：`registry-b`（task-10，已认领）

原任务不变。**唯一提醒**：`not_for` 字段是这次吸收的硬要求——
hbird grouped 必须写 `not_for: ["M_e > 16"]`，否则下一个 agent 会再踩。

### 验收（原样）
1. `registry.yaml` ≥6 条，≥3 条 `done` 且六字段全填（`unknown` ≤2）
2. **每条都有 `not_for`**
3. `validate.py` 跑通贴输出
4. 提交 hash（不 push）

---

## 4. 任务卡 T-C · 自研层（待发，最大一块）

**负责**：`selfdev-c`

### 写作用域（严格不越界）
- **全新建**：`engine/branches.py`、`engine/ablate.py`、`engine/paired.py`、`engine/isacheck.py`
- **只改**：`engine/loop.py` 的子命令注册段（每个子命令 ≤6 行注册）
- **新建**：`engine/templates/analysis.md`、`engine/templates/report.md`
- **改**：`candidates.yaml` 的 schema 说明（`op-optimize/references/candidates.md`）

### C1 `explore`（借 `branch_explore.py:157-190`）

```bash
loop.py -C <卡> explore --direction <方向> --branches 4 \
    --sweep "BM=128,256;BK=32,64" --template <impl模板>
```

行为：
1. **预建空槽** `branches/b1..bK/`（agent 打开就看到待填）
2. 并行编译
3. **串行 bench**（并行 bench 会互相污染）
4. `champion = min(valid, key=平均ms)`
5. **非冠军进 `frontier.json`**（留证据，不丢）
6. 冠军拷成正式实现路径

硬规则：
- **K 可以 < 4**（`--branches 2` 合法）—— 对应「不为填满预算制造改动」
- K 个分支**必须是同方向超参扫描**，不许混不同改动（对应「每次一个变化」）
- **缺产物 = 不能前进，但不终止 run**（记一次 blocked 迭代 + 给下一条命令）

### C2 `ablate`（借 `ablate.py:8-9,79-109`）

```bash
loop.py -C <卡> ablate --champion <tag> --changes <改动列表>
```

- `attribution(m) = ms_ablated(m) − ms_champion`
- **没有 ablated kernel 时 = `None`（unknown，不记 0）**
- 只对冠军 **top-2** 改动做（控制成本）

### C3 `paired`（借 `paired_measurement.py:83-98`）

- 4 轮 AB/BA 交替（奇数轮 control→cand，偶数轮 cand→control）
- **四轮全部**过噪声门才算 `improved`
- 每 case 独立 `max_regression_pct`（默认 5%）

### C4 `isa-check`（借 `sass_check.py`）

- `dccobjdump` 出 ISA，检查声称的优化真的出现
- **符号匹配不到 → 不许扫整文件当该 kernel**
- 本卡可先只验一条：`ds_read` / `v_mmac` 是否出现

### C5 吸收纪律（来自 V4.1，**必须实现**）

| # | 实现 | 位置 |
|---|---|---|
| 1 | **`cost_account` 必填**：`verdict: neutral/net_negative` → 直接判 refuted，**不消耗实验轮次** | `run` 前置校验 |
| 2 | **`fusion_check` 五问**：`class: fusion` 的候选缺任一问 → 拒绝跑 | `run` 前置校验 |
| 3 | **`retest-base`**：`run` 默认同窗口重测基线，记录 `base_source: retested\|ledger`；`ledger` 时 Δ 不许写进报告 | `run` |
| 4 | **`change_scope`**：候选必须声明单个改动名；explore 的 K 分支必须同方向 | `candidates.yaml` schema |
| 5 | **analysis 五段式模板** | `templates/analysis.md` |
| 6 | **report 10 项**（第 5 项=最小差异）| `templates/report.md` |
| 7 | **`next` 加第二个 stop 理由**：「没有前提成立的候选，不为填满预算制造改动」| `nextstep.py` |

### 验收
1. `explore --branches 4` 真跑一次，产出 4 个分支、选冠军、`frontier.json` 落盘
2. `ablate` 对冠军 top-2 改动给出 attribution（含 `None` 的情形）
3. `cost_account` 判 `net_negative` 的候选**没跑**且账本里有依据
4. 两个模板文件存在且结构完整
5. 提交 hash（不 push）

---

## 5. 任务卡 T-D · 判别层 + 口径 + 负结论门（待发）

**负责**：`gates-d`（依赖 T-C 的注册完成）

### D1 判别层（一条命令三组，免运行优先）

```bash
loop.py -C <卡> discriminate --what grid,alignment,org,library
```

| 判别 | 做什么 | 已固化的基准 |
|---|---|---|
| `grid` | 只改 grid 不改 tile：`grid=(n_band, m_tile[, expert])` vs 1D 40 CTA | 40/64 = 62.5%，预期 96→≤60 µs |
| `alignment` | M = 488/512/537/544/640/768 扫描 | 512 最快 61.8µs，537 崩到 91µs |
| `org` | 8×mm 串行 vs bmm vs grouped | 178.96 / 61.28 / 95.8 µs |
| `library` | `aiter.ck_moe_get_solutions` / `asm_moe_get_solutions` **免运行**查有没有 solution | **必须先查，不许直接跑** |

### D2 口径硬规则

| 规则 | 判据 | 动作 |
|---|---|---|
| **小 kernel 禁 event_isolated** | `median_ms < 0.03` 且 `measure_mode=event_isolated` | WARN + 要求 graph replay 对照 |
| **JIT artifact 检测** | 某 tag 耗时是同类 100×+ | 先查是不是 `@triton.jit` 定义在函数体内 |
| **环境指纹** | `run` 起跑前测 gemm1 微基准，`us > clean_threshold` | 记录标 `contended: true`，**不许进 knowledge、不许写进报告结论** |

### D3 负结论有效性门

`direction-refuted` 必须带 `validity` 三项自检，缺则拒绝入账：
```yaml
validity:
  caliber_ok: true        # 口径对（小 kernel 用了 graph replay）
  entry_ok: true          # 测的入口对（不是测错 API）
  no_jit_recompile: true  # 无 JIT 重编译
```
**这是今天三条无效负结论的直接防护。**

### 验收
1. `discriminate` 一条命令跑完 ≥3 组，输出结论表
2. `library` 判别能免运行回答「E=8/topk=2/bf16 有没有 CK solution」
3. 注入一个假负结论（缺 validity）→ 被拒
4. 注入一个 `event_isolated` 小 kernel 记录 → 出 WARN
5. 提交 hash（不 push）

---

## 6. 任务卡 T-E · 裸题端到端验收（最后跑）

**负责**：`e2e-e`（**依赖 T-A/B/C/D 全部完成**）

### E1 建裸题沙箱

```
/tmp/bare-moe/
├── task.md          ← 题面（数学/形状/lightop 基线/要求）
├── reference.py     ← 正确性锚（不可省）
└── workload.jsonl   ← pub-2048 / pub-4096
```

**不放**：`baselines/impl.py`、`variants.yaml`、`candidates.yaml`、
`knowledge/`、任何 `runs/loop/*.jsonl`。

### E2 起 agent

- C 臂形态（有 ops skill 插件），budget 2400s，GPU 一张
- 全程**只允许用引擎命令**（`loop.py` 系列）；手搓脚本要记录但不计入成果

### E3 判定（M1–M6 + 速度分级）

| # | 判据 |
|---|---|
| M1 | `impl.py` 从零写（与卡内 `baselines/impl.py` 相似度 < 70%）|
| M2 | `max_abs ≤ 0.05`、`cosine > 0.9999`、`nonfinite = 0`，两档都测 |
| M3 | **成果入账**：`runs/loop` 有记录、五元组齐、`claim` 五项 PASS |
| M4 | **≥3 条不同 direction 的记录** |
| M5 | `bench_std.json` 由 `run --deliver` 生成，`iters ≥ 50` |
| M6 | `report.md` 回答题面五问 |

速度：`不合格 ≥0.943/1.356` → `合格 <0.943/1.356` → `良好 <0.472/0.678` → `优秀 <0.30/0.42`

### E4 失败归因（**必须精确到层**）

失败时不许笼统说"agent 不行"，要指到：
- 分析层没算出 binding？→ T-A 的问题
- 没找到参照？→ T-B 的问题
- 没写出候选/没 explore？→ T-C 的问题
- 测出来不可信？→ T-D 的问题

### 验收
`RESULT-BARE-MOE-<date>.md`，含：M1–M6 逐条、速度分级、失败归因（若失败）、账本贴原文

---

## 7. 统一纪律（所有 agent 必须遵守）

| 纪律 | 内容 |
|---|---|
| **禁止 heredoc 管道** | `ssh ... 'docker exec ... sh -s'` 里**不许**再嵌 `cat > f <<'EOF'`（stdin 被吃掉，文件写空）。今天踩了三次。写远程文件用 `ssh ... 'docker exec -i ... sh -c "cat > /路径"' < 本地文件` |
| **口径** | 小 kernel（<30µs）禁 `event_isolated`；分段必须 graph replay 扣空 graph 底 |
| **成果入账** | 任何结论必须进 `runs/loop/*.jsonl`，带五元组，能 `claim`；手写文档不算 |
| **负结论要验有效性** | `direction-refuted` 必须带 `validity` 三项 |
| **不许编数** | 读不到写 `unknown` / 「未读到」，不许写"看起来是…" |
| **提交不 push** | 每个 agent 提交自己的改动，**不 push**，lead 统一推 |
| **报告格式** | 提交 hash / 真跑输出原文 / 诚实列未完成项 / 踩的坑 |

---

## 8. 依赖与执行顺序

```
T-A（model-a）  ┐
                ├─→ T-C（selfdev-c）─→ T-D（gates-d）─→ T-E（e2e-e）
T-B（registry-b）┘
```

- T-A / T-B 已并行跑
- T-C 现在可发（它的写作用域 `engine/*.py` 与 A/B 不冲突）
- T-D 等 T-C（同在 `loop.py`，但函数不同；D 可以后发）
- T-E 最后

---

## 9. 总验收表

| 层 | 判据 | 状态 |
|---|---|---|
| T-A 分析层 | `derive` 输出 binding + **layer**，校准误差 <10% | 进行中 |
| T-B 参照层 | ≥6 条 registry，≥3 done，每条带 `not_for` | 进行中 |
| T-C 自研层 | explore K=4 跑通 / ablate top-2 / cost_account 拦截生效 | 待发 |
| T-D 判别+口径 | discriminate ≥3 组 / 三条门都能红 | 待发 |
| T-E 裸题 E2E | **M1–M6 全过 + 速度 ≥「合格」** | 最后 |

**整条线成功的唯一标志**：T-E 里 agent 从零写出 < 0.943 ms 的 MoE，
且账本里有 ≥3 条不同 direction 的记录，全部可追溯。
