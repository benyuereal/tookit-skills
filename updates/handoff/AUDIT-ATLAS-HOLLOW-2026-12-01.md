# AUDIT · atlas 空卡底账 — 2026-12-01

> 作者：lead。全部数字由 `scripts/` 现场扫描得出，非手工整理。
> 触发：MoE 三臂 C 臂判 `invalid`，追查发现「该有的卡其实有，但跑不了」。
> 关联：`ANALYSIS-MOE-THREEARM-2026-12-01.md`、`DISPATCH27-2026-12-01.md`。

---

## 0. 一句话

**atlas 说有 57 张卡，`loop.py -C` 能跑的只有 15 张（26%）。**
`moe-pipeline-fusion`（整层 MoE 的那张卡）**就在跑不了的那 42 张里**，而且标着 `status: measured`。

```
atlas=57 skills=24 hollow=42
A=27
B=9
C=5
D=1
```

| 口径 | 数量 |
|---|---|
| atlas 卡（`op-atlas/cards/*.yaml`） | **57** |
| 有 `skills/op-*/` 实现目录的 | 24（含 9 个工具目录，真算子卡 **15**） |
| **有卡无实现（`loop.py -C` 跑不了）** | **42** |
| 空卡占比 | **74%** |

---

## 1. 为什么这次会翻车（机械原因）

`harness/arms/c.py` 生成的 CLAUDE.md 让 agent 从 `op-atlas/INDEX.md` 找卡：

```
## 找哪张卡
Plugins/ops/op-atlas/INDEX.md 是按场景/族列的一览。
```

INDEX.md 列 **57** 张，**没有一列说明「这张能不能跑」**。逐行长这样：

```
| moe-pipeline-fusion | moe | measured | — | mixed | M/exp<32 用部分融合… |
| moe-gating-curated  | moe | measured | — | latency | accuracy 门通过…     |
```

**这两行看起来完全同级。** 第一行点进去没有实现目录，第二行能跑。
agent 只能靠试 —— 试错成本是分钟级，而它的时间盒是 20 分钟。

> 所以它不是「选了名字最像的卡」，是**在 12 张 moe 卡里，只有 4 张能跑，
> 而覆盖「整层」的那张恰好是一个空壳**。

---

## 2. `measured` 这个词现在同时指两件事

| 情况 | 例子 | `status` |
|---|---|---|
| 有实现、能量、有复跑命令 | `op-gemm-fp8` | `measured` |
| **有历史测量数字，但没有实现，跑不了** | `moe-grouped-gemm-bf16` | `measured` |
| **只有一份 case 研究记录** | `moe-pipeline-fusion` | `measured` |

`moe-grouped-gemm-bf16` 的 INDEX 备注是「grouped BF16 GEMM 达 80 TFLOPS」，
`t_actual_us: 320.5` —— 数字是真的，但**你没法在今天重跑它**，因为 `skills/` 下没有这个目录。

`moe-pipeline-fusion` 更典型：它的证据在
`Plugins/ops/skills/op-optimize/cases/002-moe-pipeline/results/stage2b-ladder.json` ——
那是**一份人工实验记录**，不是一张能跑 20 分钟出数的卡。

**⇒ `measured` 应该拆成 `evidence`（量过没）与 `runnable`（能跑没）两个字段。**

---

## 3. 42 张空卡分类

判据：

- **A 类**：`draft` + 无 `floor_inputs` + 无 case → 纯索引，从没量过
- **B 类**：`measured` + 有 `floor_inputs` + 无 case → **有数字但追不到出处**
- **C 类**：有 `op-optimize/cases/` 目录 → 证据是案例，不是卡
- **D 类**：`measured` 但连 `floor_inputs` 都没有 → 标签错

A 类 · 纯索引卡

| 卡 | family | status | floor_inputs | t_actual | case 证据 | 更新 |
|---|---|---|---|---|---|---|
| `batched-gemm` | gemm | draft | — | — | — | 2026-11-23 |
| `gemm-int8` | gemm | draft | — | — | — | 2026-11-22 |
| `gemm-swiglu-epilogue` | gemm | draft | — | — | — | 2026-11-23 |
| `lm-head-with-sampling` | gemm | draft | — | — | — | 2026-11-22 |
| `kv-cache-paged-write` | kv | draft | — | — | — | 2026-11-22 |
| `mla-kv-cache` | kv | draft | — | — | — | 2026-11-22 |
| `mla-kv-cache-layout` | kv | draft | — | — | — | 2026-11-22 |
| `causal-conv1d` | linear-attn | draft | — | — | — | 2026-11-22 |
| `chunked-scan` | linear-attn | draft | — | — | — | 2026-11-22 |
| `gated-linear-attn` | linear-attn | draft | — | — | — | 2026-11-22 |
| `hadamard-transform` | linear-attn | draft | — | — | — | 2026-11-22 |
| `hc-split-sinkhorn` | linear-attn | draft | — | — | — | 2026-11-22 |
| `mhc-fused` | linear-attn | draft | — | — | — | 2026-11-22 |
| `embedding-lookup` | memory | draft | — | — | — | 2026-11-22 |
| `moe-combine-reduce` | moe | draft | — | — | — | 2026-11-22 |
| `moe-dispatch-combine` | moe | draft | — | — | — | 2026-11-22 |
| `moe-grouped-gemm` | moe | draft | — | — | — | 2026-11-22 |
| `moe-shared-expert` | moe | draft | — | — | — | 2026-11-22 |
| `moe-w4a16` | moe | draft | — | — | — | 2026-11-22 |
| `layernorm` | norm | draft | — | — | — | 2026-11-22 |
| `qk-norm` | norm | draft | — | — | — | 2026-11-22 |
| `dequant-fp8-w4` | quant | draft | — | — | — | 2026-11-23 |
| `quant-per-token` | quant | draft | — | — | — | 2026-11-23 |
| `weight-prepack` | quant | draft | — | — | — | 2026-11-22 |
| `mtp-draft` | sampling | draft | — | — | — | 2026-11-22 |
| `sampling-topk-topp` | sampling | draft | — | — | — | 2026-11-22 |
| `verify-accept` | sampling | draft | — | — | — | 2026-11-22 |

B 类 · 有地板、无实现、无案例

| 卡 | family | status | floor_inputs | t_actual | case 证据 | 更新 |
|---|---|---|---|---|---|---|
| `fusion-silu-mul-quant` | activation | measured | ✅ | 678.7 µs | — | 2026-11-23 |
| `mlp-swiglu` | activation | measured | ✅ | 1517.4 µs | — | 2026-11-22 |
| `flash-attention-fwd` | attention | measured | ✅ | 1780.0 µs | — | 2026-11-22 |
| `mla-absorb` | attention | measured | ✅ | 539.0 µs | — | 2026-11-22 |
| `paged-attention-decode` | attention | measured | ✅ | 3160.6 µs | — | 2026-11-22 |
| `fusion-rope-kv-write` | kv | measured | ✅ | 112.7 µs | — | 2026-11-23 |
| `moe-grouped-gemm-bf16` | moe | measured | ✅ | 320.5 µs | — | 2026-11-22 |
| `moe-swiglu-fused` | moe | measured | ✅ | 84.5 µs | — | 2026-11-22 |
| `rope-mla` | rope | measured | ✅ | 179.2 µs | — | 2026-11-22 |

**B 类最值得警惕**：9 张卡带着精确到 0.1 µs 的 `t_actual`，但没有实现、没有 case、
`evidence` 字段为空。**这些数字现在无法追溯是怎么来的。**

C 类 · 有 case 证据、无实现

| 卡 | family | status | floor_inputs | t_actual | case 证据 | 更新 |
|---|---|---|---|---|---|---|
| `mha-prefill` | attention | measured | ✅ | 11454.1 µs | `004-mha-prefill-ceiling` | 2026-11-22 |
| `mla-full` | attention | measured | — | 7749.8 µs | `007-mla-full-vs-absorb` | 2026-11-22 |
| `topk-block-index` | attention | measured | ✅ | 34.2 µs | `009-topk-block-index` | 2026-11-22 |
| `moe-pipeline-fusion` | moe | measured | ✅ | 201.4 µs | `002-moe-pipeline` | 2026-11-23 |
| `rope` | rope | measured | ✅ | 772.8 µs | `003-rope-bandwidth` | 2026-11-22 |

C 类的处理很明确：**它们是案例，不是卡**。案例有分析价值（`002-moe-pipeline` 里
「L1 部分融合比 L0 快 1.70×，>64 后 L0 反超」是有用的结论），
但不该以「卡」的身份出现在 INDEX 里让 agent 扑空。
建议建 `op-atlas/cases/` 索引，把 C 类移过去，`status` 改成 `case-only`。

D 类 · 标了 measured 但没有地板

| 卡 | family | status | floor_inputs | t_actual | case 证据 | 更新 |
|---|---|---|---|---|---|---|
| `mlp-gelu-geglu` | activation | measured | — | — | — | 2026-11-22 |

---

## 4. 顺带查出的第二个洞：`card_doctor` 对 75% 的仓库失明

`scripts/card_doctor.py:200`：

```python
# 只体检「算子卡」：有 contract.yaml 的才算
cards = sorted(p for p in SKILLS.glob("op-*")
               if p.is_dir() and (p / "contract.yaml").is_file())
```

空卡没有 `contract.yaml` → **永远不进分母**。

所以 `card_doctor` 一直报的「14/15 张卡 FAIL」，**分母是 14，atlas 里有 57**。
那 42 张空壳从来没被任何体检碰过。`moe-pipeline-fusion` 就在里面。

> 我前几轮一直拿「14/15 FAIL」当工程质量指标汇报。
> **那个数字只描述 25% 的仓库，另外 75% 从来没有被检查过。**

---

## 5. roofline 覆盖率（修正上一轮的错话）

我上一轮说「7/14 张卡有 roofline」，那只算了有实现目录的卡（实际是 7/15）。全量口径：

| 制品 | 覆盖 |
|---|---|
| `roofline.json`（skill 目录内文件） | **7 / 15** 张真卡 |
| `floor_inputs`（atlas yaml 内字段） | 42 张空卡里 **13 张有** |
| 有明确 case 支撑的 floor | **5 张** |

而且 `op_bootstrap.py` **不生成 `roofline.json`**（它生成 contract/candidates/shapes/
SKILL/variants/_common/bench 共 8 个文件）。它自己的注释写着：

```
4. 跑一次基线拿到 t_actual，再 floor.py 出 roofline。
5. lang_select.py 判语言路线（**它需要 roofline，所以第 4 步不能省**）。
```

**「不能省」的那一步，没有任何门禁保证它被做。**
`validate.py` 的 `CEIL_KINDS` 里 **`"missing"` 是合法值** —— 这就是「可选」的代码化。

---

## 6. 建议（R1–R4）

| | 改什么 | 改哪儿 | 大小 |
|---|---|---|---|
| **R1** | `status` 拆成 `evidence` + `runnable`；INDEX 按 `runnable` 排序并单列一列 | `op-atlas/cards/*.yaml` + `sync_index.py` | 中 |
| **R2** | `card_doctor` 分母改成全部 57 张，空卡单列 `HOLLOW` 档（不 FAIL，但不许消失） | `card_doctor.py:200` | **小** |
| **R3** | roofline 二选一：`op_bootstrap` 直接生成（哪怕 `status: missing` + TODO），或从流程删除。**删掉 `CEIL_KINDS` 里的 `"missing"`** | `op_bootstrap.py` + `validate.py` | 小 |
| **R4** | C 类（5 张）从 `cards/` 移到 `cases/` 索引，`status: case-only` | 5 个 yaml + INDEX | 小 |

R2/R3/R4 都是几十行，且都能 mutation 验证（造一张空卡 → doctor 必须报 HOLLOW；
造一张无 roofline 的卡 → validate 必须红）。

---

## 7. 复现

```bash
cd /workspace/tookit-skills
python3 - <<'EOF'
import glob, os
atlas={os.path.basename(p)[:-5] for p in glob.glob("Plugins/ops/op-atlas/cards/*.yaml")}
sk={os.path.basename(p)[3:] for p in glob.glob("Plugins/ops/skills/op-*") if os.path.isdir(p)}
print("atlas",len(atlas),"可跑",len(atlas&sk),"空卡",len(atlas-sk))
EOF
```

## 8. 局限（必须说明）

- 本审计只判「有没有 `skills/` 实现目录」，**不判实现质量**。
  有 `contract.yaml` 的 15 张里，已知：
  `op-moe-topk-gating` 已 `deprecated: true`（算子都错）、
  `op-gated-add` / `op-silu-mul` 是 bootstrap 自测卡、
  `op-flash-mla` 从未产出过有效测量。
  **真正健康、有可信数据的卡大约 11 张。**
- B 类那 9 个 `t_actual` 我没有去追出处（追起来要逐个翻 git 历史），
  所以本文只标「无 case 证据」，不断言「数字是假的」。
- case 匹配用的是名字模糊匹配，可能有漏（例如 case 名与卡名完全对不上的）。
  已人工核对 C 类 5 张，其余未逐条核。
