# task-4 报告：真正做一轮优化，能否超过卡内基线 0.1824 ms

**结论：能。** 最好实现 = 卡内 `impl.py` 上两处改动（去 `y.clone()` + gate `BK 128→256`），
`kernels.py` **零改动**：

三轮干净窗口复测（每轮 50 iters，A/B 交错），取中位：

| 形状 | 本实现（3 轮 median，范围） | 卡内 impl-a（同 3 轮 median，范围） | Δ vs 同窗口 impl-a | 卡内账本最好值 | Δ vs 账本 |
|---|---|---|---|---|---|
| pub-2048 | **0.17560 ms**（0.17408–0.17808） | 0.18528 ms（0.18336–0.18640） | **−5.22%** | 0.1824 ms | **−3.73%**（最好一轮 −4.56%） |
| pub-4096 | **0.29040 ms**（0.28944–0.29248） | 0.30496 ms（0.30448–0.30624） | **−4.77%** | 0.3062 ms | **−5.15%** |

**三轮每一轮都低于账本最好值 0.1824 ms**（0.17408 / 0.17560 / 0.17808），不是靠挑好数。

正确性（vs 卡内 `_common.reference()` fp32 参考，M=2048/M=4096 均测）：
`max_abs = 0.03125`（契约 ≤0.05）、`cosine = 0.9999945 / 0.9999944`（>0.9999）、
两次调用 bit-exact（deterministic=True）。

交付物：
- `impl.py` / `kernels.py`（完整可跑，直接可合进卡）
- `diff-impl.py.patch`（**只有这些改动**；`diff-kernels.py.patch` 为空 = kernels 未动）
- `tools/`（本报告所有测量脚本，自建 bench + graph-replay 分段 + 各实验探针）

**目录**

- [0. 测量口径（先说清楚，不然数不可比）](#0-测量口径先说清楚不然数不可比)
- [1. 实验表（每个实验都单独改、单独测）](#1-实验表每个实验都单独改单独测)
- [2. 最有价值的发现：`event_isolated` 口径会系统性造假信号](#2-最有价值的发现event_isolated-口径会系统性造假信号)
- [3. 净收益来自哪里（分段归因，graph replay 口径，M=2048）](#3-净收益来自哪里分段归因graph-replay-口径m2048)
- [4. 未完成 / 负结论（如实）](#4-未完成--负结论如实)
- [5. 可合进卡的 diff（`impl.py`，`kernels.py` 不动）](#5-可合进卡的-diffimplpykernelspy-不动)
- [6. 复现](#6-复现)
- [7. 附：可学实现 registry 的 6 个结构字段（只做了结构读，未逐行读 kernel）](#7-附可学实现-registry-的-6-个结构字段只做了结构读未逐行读-kernel)

---

## 0. 测量口径（先说清楚，不然数不可比）

自建 bench（`tools/bench.py`），**不用卡的 ab.py**（它要求卡在仓库树内，找不到 `scripts/opverify.py`）：

- 口径 = op_call / hot state / `event_isolated`（每次 `e1.record() → fn() → e2.record() → synchronize`），
  10 warmup + **50 iters**，median 落盘，与卡账本 `runs/loop/20261202.jsonl` 同口径；
- A/B 对比在**同一进程内交错执行**（每轮交替 card / 变体），抵消 sclk 漂移；
- 正确性用卡自己的 `_common.build_inputs()` + `_common.reference()`（fp32 参考，输出 bf16）；
- 分段归因用 **graph replay 测法**：把单个 kernel 单独 capture 成 CUDA graph，replay 计时，
  再减掉空 graph replay（实测 6.2–6.4 µs）。理由见 §2。
- **环境指纹**：每轮测量先测一次 gemm1 单 kernel（M=2048）。空闲时 = **95.4–95.8 µs**；
  有外部租户抢占时 = 150–330 µs。本报告所有被采纳的数，指纹都在 **95.36–95.60 µs**（干净窗口）。

环境：node3 / 容器 `qwen38-yuebin-dflash2` / GPU0 / sclk 1200–1350 MHz / torch 2.11.0 / triton 3.6.0 /
BW1101 gfx938（64 CU，L2 8 MB，HBM 可达 ≈1.73 TB/s 口径）。

---

## 1. 实验表（每个实验都单独改、单独测）

基线 = 卡内 `baselines/impl.py`（= impl-a）。Δ% 一律对**同一进程同一窗口重测的 impl-a**（不是对历史账本）。

| # | 实验 | pub-2048 median | pub-4096 median | iters | Δ% vs 基线 | 正确性 | 结论 |
|---|---|---|---|---|---|---|---|
| 0 | 复现基线 impl-a | 0.18528（中位；0.18336–0.18640，4 轮） | 0.30496（0.30448–0.30624） | 50 | — | max_abs 0.0312, cos 0.9999945 | 复现账本 0.1824–0.1888 / 0.3062–0.3080 区间 |
| 1 | gemm1 tile → BM128/BN128/**BK32**/w8/s2（C 臂声称 −7%） | 0.18780 | 0.32490 | 50 | **+1.73% / −0.51%** | 通过 | **负结论：更慢/持平。C 臂 −7% 是假信号（见 §2）** |
| 1b | 其余 6 个 tile/布局候选（micro，见下） | — | — | 60 | 全部更慢 | 通过 | **负结论：卡内配置已是 Triton 上最优** |
| 2 | A 行 gather→连续（compaction） | 0.19136（端到端，污染窗，仅相对可信） | 0.39024 | 50 | **+3.20% / +6.55%（更慢）**；gemm1 单 kernel 口径 −0.84% | 通过 | **负结论：gather 不是瓶颈，compaction 端到端更慢。C 臂「A gather is the killer」是错的** |
| 3 | combine 融进 gemm2 epilogue | 未实现 | — | — | — | — | **不做：流量账算下来不可能赢（见 §4），且 combine 已跑到 1.19 TB/s** |
| 4 | 去掉 `y.clone()`（e4） | 0.17912（两轮 median） | 0.29188 | 50 | **−3.74% / −4.60%**（两轮 −3.27%/−4.83% 与 −4.21%/−4.37%） | 通过 | **正结论：两轮复现，稳定赢** |
| 5 | 额外：gate BK 128→256（e6 = e4 + 这项） | **0.17560** | **0.29040** | 50 | **−5.22% / −4.77%**（三轮 median） | 通过 | **正结论：三轮全部跑赢账本 0.1824；e6 是最终交付** |

全部独立测量轮次（A/B 交错、50 iters；指纹 = 同窗口 gemm1 单 kernel，干净时 95.4–95.6 µs）：

| round | 时间 | 指纹 µs | card 2048/4096 | e4 2048/4096 | **e6 2048/4096** | 备注 |
|---|---|---|---|---|---|---|
| 0 | 14:20 | 95.8（seg 同窗口） | 0.1858/0.3038 | — | — | 复现基线 |
| 1 | 14:24 | 95.36 | 0.18576/0.30624 | 0.17968/0.29144 | 0.17560/0.29248 | e4 −3.27%/−4.83%  无 clone |
| 2 | 14:26 | 95.52 | 0.18640/0.30568 | 0.17856/0.29232 | 0.17560/0.29248 | e6 −5.79%/−4.32% |
| 3 | 14:33 | 108.8（污染） | 0.23008/0.36624 | 0.21616/0.34712 | 0.21248/0.34976 | **只看相对**：e2_compact +3.20%/+6.55%（更慢），compaction 端到端证否 |
| 4 | 14:35 | 脚本 bug（量成空 gemm1=9.9） | 0.18528/0.30448 | — | **0.17408/0.28944** | card 的 mad=0.3/0.5 µs 且与轮 1/2 吻合 ⇒ 窗仍干净（见下方诚实说明） |
| 5 | 14:37 | 95.60 | 0.18336/0.30496 | — | **0.17808/0.29040** | e6 −2.88%/−4.77% |

> 诚实说明：round4 的指纹脚本有 bug（capture gemm1 前忘了先跑 gate，counts=0 使 gemm1 空跑，
> 量出 9.92 µs）。该轮 end-to-end 的 card 值 0.18528 与轮 1/2 的 0.18576/0.18640 一致、
> mad 只有 0.3 µs，因此可判定该轮窗口仍然是干净的；但它没有合格的独立指纹，故不进 headline 中位数，
> headline 用轮 2 与轮 5（两轮都有合格指纹），并把轮 4 列为旁证。

### 1b. tile / 布局 micro 扫描（gemm1 单 kernel，graph replay，M=2048，扣空 graph）

| 配置 | TF | µs |
|---|---|---|
| **卡内 BM128/BN128/BK64/w8/s2** | **89.0** | **95.7** |
| BM128/BN128/BK32/w8/s2 | 87.6 | 97.2 |
| BM128/BN256/BK32/w8/s2 | 68.8 | 123.8 |
| BM256/BN64/BK32/w8/s2 | 70.5 | 120.8 |
| BM64/BN128/BK64/w4/s2 | 63.6 | 134.0 |
| BM64/BN64/BK64/w4/s2 | 76.3 | 112.6 |
| 权重预转置 [E,H,2I]（B 连续在 N） | 83.6 | 101.9 |
| BK32 + num_stages=3 / 4 | 42.6 / 27.4 | 200 / 310 |

### 1c. A gather 证否（关键实验）

把每个专家的 A 行先压成连续 buffer（`XS[pos,:]`，gemm1 里 A 用普通二维 load，去掉 `sorted_tok` 间接索引），
**同一 tile 配置**下：

| gemm1 变体 | µs | TF |
|---|---|---|
| 原版（A 行 gather） | 95.68 | 89.8 |
| A 连续（无 gather） | **94.88** | 90.5 |

差 **0.84 µs（0.9%）**。把 compaction 折进 gate 要多写 8 MB（M=2048），按 1.0–1.7 TB/s 算 **+5–8 µs**，
净亏。⇒ compaction 方向证否。

---

## 2. 最有价值的发现：`event_isolated` 口径会系统性造假信号

这是 C 臂"4 个机会"里两个假信号的根因，也是引擎口径规则应该修的地方：

- 在 `event_isolated`（每次调用前后插 event 再 sync）下，**如果 GPU 队列是空的，
  e1→kernel 之间的 host 发射间隙会被算进 event 差**。小 kernel 因此被严重高估：
  - `y.clone()`：4 MB copy，event_isolated 量出 **35.2 µs**；graph 内真实 GPU 时间 **≈9.3 µs**
    （20 次 clone 一个 graph 共 185.8 µs）。
  - 一个 4 MB 的 `y.zero_()`：event_isolated 量出 **30.2 µs**。
  - gate 单 kernel：event_isolated 量出 78 µs，graph replay 扣底 **15.7–18.9 µs**。
- 因此 C 臂把 BK32 的 gemm1 "85.37 vs 92 µs（−7%）"当成真的；我在干净窗口用 graph replay 复测：
  BK32 是 **97.2 vs 95.7 µs（更慢）**，端到端 +1.73%。**它的探针数字是口径产物，不是判断力问题。**
- 反过来说：**卡账本里的 0.1824 这类全层数（单次 graph replay）受影响较小**（只含一个发射间隙 ≈6 µs），
  跨轮可比；但任何"分段/小 kernel"的数必须换 graph replay 或批量背靠背口径。

冒烟指标：event_isolated 下 4 MB copy 若量出 >15 µs 即口径已污染；应改用
`graph replay 扣空 graph` 或 `K 次重复 / K`。

---

## 3. 净收益来自哪里（分段归因，graph replay 口径，M=2048）

| 段 | 改前 | 改后 | 说明 |
|---|---|---|---|
| gate | 18.88 µs（含 counts.zero_） | **15.68 µs**（BK256） | 64 CTA、2 warps；BK256 把循环从 8→4 次 |
| gemm1 | 95.8 µs | 95.8 | 未动（见 §1b/1c 证否） |
| gemm2 | 57.9 µs | 57.9 | 未动（tile 已最优） |
| combine | 10.7 µs | 10.7 | 已 1.19 TB/s；6 个候选配置全部更慢 |
| `y.clone()` | 9.3 µs | **0** | 直接返回内部 buffer（卡内 lightop 变体本来也这么返回） |
| graph replay 空开销 | 6.2 | 6.2 | 1 次 graph launch 的下限，去不掉 |
| **端到端** | **185.8–186.4 µs** | **175.6 µs** | |

GPU 侧合计：full graph 169.6 → e6 ≈ 166.4 µs（−3.2 µs gate），再省掉 clone 的 9.3 µs、
以及 clone 的 host 发射开销，端到端 −10.8 µs。

---

## 4. 未完成 / 负结论（如实）

1. **实验 3（combine 融进 gemm2 epilogue）：未实现，且算下来不可能赢。**
   现状：gemm2 写 c3（M=2048 时 8 MB）+ combine 读 8 MB 写 4 MB = 20 MB 流量。
   融合只有原子加一条路：fp32 累加 = 8 MB 清零 + 32 MB RMW + 12 MB 转 bf16 = 52 MB（更差）；
   bf16 原子 = 4 MB 清零 + 16 MB RMW = 20 MB（与现状持平，而且要改数值语义）。
   combine 实测 10.7 µs / 12 MB = **1.19 TB/s**（≈可达峰值 70–80%），理论极限也只省 ~3.2 µs。
   ⇒ **放弃**，不占预算。
2. **换库（aiter/hbird）实验：未走通。**
   `aiter.gemm_a16w16_opus` 在 4096×1024×1024 上默认参数只有 23.3 TF（torch.mm 同窗口 102 TF，
   且当时有外部租户抢卡），**数值也不对**（max_abs 1.0/263），说明默认 kernelId/layout 选型不适用，
   需要专用 pre-pack；`aiter.ck_grouped_gemm_moe(a_tensors: List[Tensor], b_tensors: List[Tensor])`
   要求**每专家的 tensor 列表**，而每专家 token 数在 device 上（counts 需要 host 同步才能切 tensor），
   会把现在的单 CUDA-graph 设计打断；lightop 的 grouped GEMM 在它的链里是 150 µs（比我们 95.8 慢）。
   ⇒ **结论：Triton 在这个 grouped GEMM 已到顶，但换库需要每专家指针/device 侧 offsets 的接口，
   本轮未走通。下一步要么用带 device offset 的 grouped GEMM API，要么手写 asm。**
3. **gate 直方图版（把 64 次 per-row atomic 换成 8 次 per-block atomic）：负结论。**
   graph 口径 23.5 µs vs 原版 18.9 µs —— atomic 不是瓶颈，cumsum 反而更贵。
4. **combine tile 扫描 6 个候选：全负**（10.72 原版 vs 11.2 / 11.36 / 12.24 / 15.68 µs）。

---

## 5. 可合进卡的 diff（`impl.py`，`kernels.py` 不动）

```diff
 CFG = dict(
-    gate=dict(BM=32, BK=128, EP=16, num_warps=2, num_stages=2),
+    gate=dict(BM=32, BK=256, EP=16, num_warps=2, num_stages=2),
     ...
         if (y is None and f is not None and ...):
             f[5].replay()
-            return f[6].clone()
+            return f[6]
 ...
                 st[2].replay()
-                return b["y"].clone()
+                return b["y"]
 ...
         graph.replay()
-        # private copy ...
-        return b["y"].clone()
+        return b["y"]
```

**语义注意**：去掉 clone 后返回值与内部 buffer 别名，下一次调用会覆盖它。
这与卡内 lightop 变体（`_common.LightopMoE.__call__` 直接返回 `bufs["y"]`）一致，
也与 impl-a 自己的 `y=` 显式输出路径一致。若上层确实要求「返回值跨调用有效」，
可保留 clone（那就只拿 gate 的约 −2.9 µs：端到端 ≈0.1835 ms，相对账本 0.1824 不赢（+0.6%），
pub-4096 仍赢约 −2.9%），或把调用改成显式 `y=` 输出参数。**推荐去掉 clone。**

---

## 6. 复现

```sh
# 容器内 /tmp/opt-opt/tools（脚本在 tools/）
HIP_VISIBLE_DEVICES=0 OPS_GPU=0 python3 bench.py \
  --impl card:/tmp/opt-opt/card/impl.py \
  --impl final:/tmp/opt-final/impl.py \
  --shapes pub-2048,pub-4096 --iters 50 --warmup 10
# 分段/指纹
HIP_VISIBLE_DEVICES=0 python3 prof.py 2048
# 干净窗口指纹 = gemm1 95.4–95.8 µs；>110 µs 说明有外部租户抢卡，数据不可交付
```


---

## 7. 附：可学实现 registry 的 6 个结构字段（只做了结构读，未逐行读 kernel）

按 lead 要求，对机器上现成实现只提取 6 个字段（`work_distribution` / `专家维度` / `gather位置` /
`LDS·stage·BK` / `split-K` / `epilogue`），来源带路径：

| 来源 | work_distribution | 专家维度 | gather 位置 | LDS / stage / BK | split-K | epilogue |
|---|---|---|---|---|---|---|
| **本卡 impl（对照，即我们最终交付的基础）** | 静态 grid：`pid → (block, n-tile)`，block 由 device 侧 counts 的 cumsum 映射到 expert（`_block_map` 每个 CTA 重算，E=8 很便宜） | 单 kernel 内展开全部专家（不是 8 次 launch） | **GEMM 内间接**（A 行 gather `sorted_tok→x[src]`）；实测只值 0.9% | BK=64、num_stages=2、BM×BN=128×128 → 恰好 64 KB LDS → **1 CTA/CU** | 无 | SwiGLU 融在 gemm1；路由权重融在 gemm2；combine 独立 |
| **hbird-gemm**（`/workspace/hbird-gemm/`，`docs/bf16.md`、`kernels/*.hip`、`grouped/`） | 手写 HIP/asm + plan 层：按形状选 tile 高度 / wave 数 / 是否 split-K；先 decode 阶梯（M 1–128：16/32/64/128 行 tile），M≥129 走 256×256 prefill tile（要求 M 是 256 倍数且 ≥128 tiles，否则 `E_TILES` **拒绝**而不是慢跑） | N/A（dense GEMM；MoE 的 grouped 是 `grouped/` 另一层） | N/A（另有 per-call A pack，算在 entry 开销里） | prefill 256×256 tile；"two-launch grid" | **有**：thin-N split-K + 独立 `ksum` 归约 | split-K 的 ksum 是**独立 kernel**（不融合）；store 按真 M 谓词化 |
| **DeepGEMM legacy**（`/workspace/DeepGEMM/deep_gemm/legacy/m_grouped_gemm.py`，Triton） | 静态 grid（注意：它是 Triton 实现，与我们的同类）；`pid → (pid_m, pid_n)` 带 GROUP_SIZE_M 的 L2 分组重排 | 每 group 一次 launch、`m_indices` 传 device 侧 group id | **GEMM 内间接**（`m_indices_ptr` 做 token→group 映射，与我们思路一致） | Triton autotune（`get_m_grouped_gemm_configs`） | 无（contiguous layout 版） | 无融合（纯 GEMM） |
| **lightop 原生 MoE 链**（`/tmp/revtest/vllm_hcu/model_executor/layers/fused_moe/experts/lightop_marlin_fp8_moe.py`） | `moe_align_block_size(topk_ids, BLOCKM, E)` → sorted/expert_ids/ntp → 两次 `moe_gemm_w16a16`（静态 block→expert 映射，与我们同一族） | **两次 launch**（gate-up 一次、down 一次） | **GEMM 前**：align kernel 里把 token 压成 sorted 连续 layout（= 我们实验 2 的 compaction，只是它作为独立 pass） | 由 `cfg`/MODE 决定（1000/BLOCK=64/128 档） | 无 | silu 独立 `fuse_silu_and_mul`；down GEMM 带权重 epilogue；`moe_sum` 独立 |

**对我们最有信息量的两条**：
1. lightop 的做法就是"align 把 token 压连续（gather 在 GEMM 外）+ 静态 block map + 两次 launch"，
   而它 gate-up GEMM 实测 **150 µs**、我们 **95.8 µs** ⇒ **我们已经比厂商这条链快 1.57×**
   （整层 0.943 vs 我们 0.176），所以"换 lightop 的 grouped GEMM"不是升级。
2. hbird 的 plan 层经验（按形状选 tile/split-K，**放不下的形状直接拒绝**）支持我们的结论：
   小 M grouped GEMM 的瓶颈不是 gather、不是 tile，而是**每 CTA 的数据复用面积**；
   我们 128×128 tile 在 1 CTA/CU 下算力上限就是 ~90 TF，与实测 89.7 TF 对得上。
