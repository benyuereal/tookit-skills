# op-roofline/derive.py 的注释段（迁出 .py，COMP-SKILLS）

### line 1

#!/usr/bin/env python3

### line 100

#: 各模型「内存地板 / 算力地板 / 字节量」的字段名（逐模型不同！）。

### line 101

#: sparse-mla 用 mem_us/mma_us/kv_mb；matmul 用 t_memory_us/t_compute_us/bytes；

### line 102

#: reduce-lastdim 只有 t_memory_us/bytes（纯访存，无算力地板）。

### line 103

#: 2026-12-03（P0-B）：emit_json 原来**写死 sparse-mla 的键**，于是

### line 104

#: `derive.py matmul ... --json` 在 `r["mem_us"]` 上 KeyError（rc=1、无产物）。

### line 166

# 唯一可信的 ceiling：单来源（derive），带自己的字节分母

### line 180

# ── 性能目标门的字段（2026-12-05）

### line 181

#

### line 182

# `engine/perf_targets.py` 读的是顶层 `bw_gbs` / `peak_bw_gbs` /

### line 183

# `achieved_tf` / `achievable_tf`，而本函数此前只写 `bandwidth_gbs`（名字不同）

### line 184

# 且把模型的 `achieved_gbs` 留在 `result` 里不外提。

### line 185

# 后果：**四张卡的 perf gate 全部 status=unknown（目标不可判定）⇒ 一律放行收工**

### line 186

# （实测 op-silu-mul 只跑到 R2W1 的 52.6% 却被判"链齐即可收工"）。

### line 187

# 判据本身没写错，是**产出端没喂数据** —— 这里补齐，缺就是 None，不构造。

### line 188

# ⚠️ **只提分母，不提分子**。

### line 189

#

### line 190

# 模型里的 `achieved_gbs = bytes_total / total_us`，而 `total_us` 是

### line 191

# **模型预测**，不是实测。把它当"达成率"分子会变成循环论证：

### line 192

# 拿模型预测自己比自己的预测，`util` 恒等于模型设定的 `UTIL_CEILING`。

### line 193

# 所以这里只写分母（峰值/同形状可达），`achieved_*` 留给**引擎从账本实测取**。

### line 196

# sparse_mla 等模型不直接写 peak_gbs，而是给 (bytes, mem_us) 对；

### line 197

# 峰值 = bytes / mem_us。这是**同一份分母**，不引入新假设。

### line 203

# 模型自带的 util 是**预测值**，改名入库，别让下游误当实测。

### line 205

# achievable 只能由同形状实测给出；模型没有就是 None（缺 = 未知，不是 0）。

### line 208

# sparse_mla 等模型不写 achievable_tf，但给了 (mmas, mma_us) ——

### line 209

# 每条 MFMA 8192 FLOP，两者相除就是「算力地板对应的 TF」。

### line 210

# 不补的话 `achieved_ratio` 这一项永远是 unknown ⇒ perf gate 拿不到

### line 211

# 主判据，只剩 bw_util 一个指标拦着（实测 op-flash-mla）。

### line 216

# ★ 分母必须取 **max(算力地板, 内存地板)**，不能只用算力地板。

### line 217

#

### line 218

# 用纯算力地板（36.2µs）当分母 ⇒ achievable=237.4 TF ⇒ 达成率 16.1%；

### line 219

# 但对 memory-bound 的卡（内存地板 71.8µs > 算力地板），真实可达

### line 220

# 上限是 119.7 TF ⇒ 达成率 31.9%。

### line 221

#

### line 222

# 差别不是小数点：拿 237.4 当分母时，**70% 目标对应 51.7µs，

### line 223

# 比内存地板 71.8 还快** —— 要求一个物理不可能的数，卡会被永久锁死

### line 224

# （与上轮修的 bw_util 85% 是同一个病：分母口径不对）。

### line 230

# 本实现的算力：同样从墙钟推（实测 us 优先，否则用模型预测）。

### line 231

#

### line 232

# ★ 2026-12-05：**保留旧文件里已同步的 achieved_tf / achieved_synced_at**。

### line 233

# `achieved_tf` 是 `sync_achieved_from_ledger` 从账本实测算出来回写的，

### line 234

# 而 derive 是纯模型、算不出它。每次重跑 derive 都把它清成 None ⇒

### line 235

# perf gate 的主判据 `achieved_ratio` 又变 unknown ⇒ 卡在 stop/implement

### line 236

# 之间反复横跳（实测 op-flash-mla 连跑两次 analyze 就复现）。

### line 252

# **统一几何口径**（2026-12-03 P0-B）：各模型对 launch 的叫法不同 ——

### line 253

#   matmul / reduce : r["grid"] + r["resources"]["ctas_per_cu"/"waves_per_cta"]

### line 254

#   sparse_mla      : r["ctas"] + r["cta_per_cu"] + r["waves_per_cu"]

### line 255

# `selfdev.derive_layer()` 只认 `launch_ctas / resident_cta_per_cu /

### line 256

# waves / cu_count`，喂不进去就判 layer=measured → analyze 永远"没做完"。

### line 257

# 这里按模型口径归一到那四个键（**不发明数字**：缺就是 None）。

### line 340

# 来源标注：命令行优先，其次 inputs 文件里自带的（kwargs 里）

### line 349

# inputs 文件里可以带 *_source 之类的**元数据**键；模型签名不吃的键不进模型，

### line 350

# 但要保留进 roofline.json 的 input_provenance（来源不许丢）。

### line 379

# 硬件上下文（本机读出的硬件卡；v1 只记录，不改判据）

### line 416

#: 通用 CLI 能填的「模型参数名 → argparse 属性名」。**逐模型不同**，

### line 417

#: 所以不按 op 硬编码调用，而是按 MODEL_SPEC['args'] 里的名字逐个查这张表。

### line 418

#: 表外的名字（`measured_us` / `route_counts` / `achievable_tf` / `tile` …）

### line 419

#: 通用 CLI 提供不了 —— 那些模型必须走 `-C <卡>`（读 roofline_inputs.json）

### line 420

#: 或 `--model-args`，这也是 derive.py 明写的两条取参方式。

### line 494

#: 最近一次通用调用实际喂给模型的 kwargs（人读打印/JSON 的 design 段要用）。

### line 503

# 签名参数名归一表（`S`/`s`、`TOPK`/`topk` 都认）

### line 521

# **形状参数**（MODEL_SPEC['shape_args'] 声明的，或 shapes.yaml 里

### line 522

# 真有的键）只能用「用户真的在命令行写了」的 CLI 值。

### line 523

# argparse 的 default=（如 --h 的 64）不是「显式传参」：把它当优先级①

### line 524

# 会让 shapes.yaml 的 params 永远被盖掉（2026-12-04 实测 elementwise

### line 525

# 模型拿到 H=64 而不是卡里的 4096，分母因此算错）。

### line 526

# 非形状参数（d/bm/thr/bi/split 这类调优旋钮）保持原行为：

### line 527

# 卡的形状不描述它们，argparse 默认值就是模型的正常默认。

### line 541

# 可选参数：签名里有默认值的，用 CLI 显式给了才覆盖

### line 591

# 诊断要用的几何提到顶层（`selfdev.launch_geometry()` 读顶层或 context：

### line 592

# 埋在 result 里它读不到 → 会判 layer=measured → "分析没做完" →

### line 593

# analyze 永远 done=False。实测：只有 result 时 --json 虽 rc=0，

### line 594

# 下游仍判 missing/layer 不可用）。

### line 613

# emit_json 已经把这些键**归一到统一口径**（launch_ctas /

### line 614

# resident_ctas_per_cu / waves / cu_count / binding / ceiling）。

### line 615

# 必须原样搬到顶层：少一个，`derive_layer()` 就退化成 layer=measured，

### line 616

# analyze 永远 done=False（实测 sparse-mla 的 resident/waves 漏搬 →

### line 617

# 产物 rc=0 但下游判"分析没做完"）。

### line 618

# ★ 2026-12-05：`peak_bw_gbs` / `achievable_tf` / `predicted_bw_util`

### line 619

#   / `achieved_tf` 必须一起搬。这个白名单是**重建**对象的入口，

### line 620

#   不在名单里的顶层字段会被静默丢弃 —— 实测四张卡的 roofline.json

### line 621

#   里一个性能字段都没有，perf gate 因此恒判 unknown ⇒ 一律放行收工。

### line 632

# context 也补一份（launch_geometry 两个位置都读）

### line 711

# --- 时钟口径（D12）----------------------------------------------------

### line 712

# 算力地板 = MMAs / (31.6 条/cyc × sclk)。sclk 是唯一一个会在两次测量之间

### line 713

# 自己变的常数（DPM 档位，未锁频），不显式钉住就可能把「算力受限」判成「内存受限」。

### line 738

# 动态分发：模型自己声明参数签名（MODEL_SPEC），derive 只负责喂常数与打印。

### line 739

# 旧版硬编码 `if a.op not in ("sparse-mla","mqa-logits")`，

### line 740

# 新增模型必须改 derive.py 本身 —— 这违背「模型是数据，derive 是引擎」的分层。

### line 759

# 分母必须来自 constants，且**不许有静默 fallback**。

### line 760

# 旧版写 `...get("fp8_gemm_peak_tf"), 540`，但 constants.yaml 里根本没有这个键

### line 761

# （只有 fp8_peak_layers），于是永远用 540 这个过时常数，

### line 762

# 而业主口径是 nominal 560 / achievable 579.7 —— 天花板算低 4~7% 且无人察觉。

### line 763

# 这与 tooling.md「缺常数不许静默用默认值」直接冲突。

### line 778

# --- 非通用 CLI 形状的算子（MODEL_SPEC['fn'] != analyze）：走 roofline.json 契约路径

### line 782

# --- 通用 CLI 路径：**按模型签名筛 kwargs**，不硬编码 sparse-mla 的参数名。

### line 783

#

### line 784

# 2026-12-03（fix-orphan, P0-B）：这里原来是

### line 785

#   `model.analyze(a.s, a.h, a.topk, ..., replicate_h=..., lds_bytes=...)`

### line 786

# —— 那是 sparse-mla 的形状。matmul 的签名是 (m, n, k, bm, bn, bk, ...)，

### line 787

# 于是 `derive.py matmul -C <卡>` 必然

### line 788

#   TypeError: analyze() got an unexpected keyword argument 'replicate_h'

### line 789

# 实测：op-gemm-bf16 就是这样 rc=1、不产 roofline.json。**引擎推荐的命令

### line 790

# 不许保证失败** —— 模型吃什么由 MODEL_SPEC['args'] 声明，这里照着喂。

### line 796

# **`-C` 必须落盘**（2026-12-03 P0-B）：原来 `--json` 只 print 不写文件，

### line 797

# 于是 `derive.py ... -C <卡> --json` 的输出**看起来成功**（rc=0、有地板数字），

### line 798

# 但 `<卡>/roofline.json` 根本不存在 → analyze 永远判 missing_file

### line 799

# （实测 op-flash-mla 就是「只打地板不落盘」）。

### line 803

# 人读打印：**逐模型取键**，不写死 sparse-mla 的字段名。

### line 804

# 2026-12-03（P0-B）：原来这段硬编码 `r["h_per_block"] / r["mem_us"] ...`，

### line 805

# matmul/reduce 一跑到这里就 KeyError —— 而且 `-C <卡>` 不带 --json 时

### line 806

# 走的正是这段，于是「补分析命令」在人类可读路径上也 100% 崩溃。

### line 839

# **`-C` 一律落盘**（2026-12-03 P0-B）：不带 --json 时原来只 print，

### line 840

# `<卡>/roofline.json` 永远不存在 → analyze 永远判 missing_file。

### line 841

# 而 analyze_cmd 生成的就是不带 --json 的形式，所以这条必须是无条件的。

