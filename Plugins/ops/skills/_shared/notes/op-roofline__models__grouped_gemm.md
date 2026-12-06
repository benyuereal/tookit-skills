# op-roofline/models/grouped_gemm.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-roofline/models/grouped_gemm.py:1

grouped GEMM（MoE gate/up）的机器模型：形状 + 路由直方图 + tile → 绑定约束与分层归因。

本文件回答三个问题（机器可判，不靠 agent 灵光一现）：
  1. **binding**：这次实测的耗时先撞哪一类上限
     （compute / grid_quantization / padding / unknown；gather 只能由对照实测给出）。
  2. **layer**：撞的是「算法必要工作 / 当前拆分接口 / 当前实现多做工作」哪一层
     —— 决定下游该「换算法」「融合 / 重排 grid」还是「改实现」。
  3. **withheld_bound**：模型有没有资格发布定量上界（有未建模项就没有）。

形状（校准点，2026-12-02 真实实测，node3 / BW1101 / 64 CU / sclk 1200 MHz）：
  nslot = M×TOPK = 4096, H(K)=1024, 2I(N)=1024, E=8
  flops = 2×nslot×H×2I = 8589934592
  当前 Triton gemm1：BM128/BN128/BK64/w8/s2 → 单 kernel graph replay 实测 95.8 µs → 89.7 TF
  同形状 dense bf16 GEMM 实测可达 213.9 TF（**不是**大形状峰值 279 TF）
  路由直方图实测 [488,522,524,537,515,504,483,523]（和 = 4096，无空专家）

**三条硬纪律（代码里有断言/闸门，不是口号）**：
  ① `achievable_tf` 必须是**同形状实测**值，标称峰值 / 大形状峰值不许当分母。
     代码保障：`achievable_tf` 是必填位置参数（无默认值 —— 缺了 TypeError 而不是静默回退）；
     `achievable_basis` 显式声明 nominal / large_shape_measured 时直接判 unknown 并 withhold；
     数值超过本机大形状可达峰值（constants.yaml:compute.bf16_gemm_peak_tf）也直接判 unknown。
  ② `not_accounted` 非空时输出 `withheld_bound: true`，消费方只许 `gather_evidence`
     （`consumer_actions=["gather_evidence"]`）。**withhold 的是定量上界，不是定性判据**：
     binding / layer 仍可用于选方向，但不许引用「grid 量化解释了 X 倍」这类定量说法。
  ③ `gather` **不许由模型算出来**：结构性 binding 枚举 `_STRUCTURAL_BINDINGS` 里没有 gather，
     只有调用方传入「连续 A vs 间接 A」同内核同形状对照实测（`a_layout_probe`）且
     间接 A 慢 >10% 时才可能判 gather；无对照实测时 gather.attributable 恒为 False。

口径陷阱（本模型显式分两个口径，别混）：
  * **`ctas` 只是 M-block 维，不是真实 launch 的 CTA 数**（2026-12-02 核实更正）。
    现状 Triton：`nbm = cdiv(nslot, BM) + E` = 40 是 blk 维；grid 是
    `nbm × (2I//BN)` = 40×8 = **320 CTA**（64 CU、resident=1 ⇒ 5 波）。
    因此判据一律用 `launch_ctas` / `resident_ctas_per_cu`：
    `launch_ctas ≥ CU` ⇒ grid 够，问题不在「机器闲置」，而在 **occupancy**（每 CU 只驻 1 个 CTA，
    8 个 wave 藏不住延迟）；`ctas`（block 维）只留作对账，**不再用于判 grid_quantization**。
  * `padding_waste` 是**登记口径 64 行**（与 opt 的历史数对账）；当前 tile.BM=128 的
    **块级口径**（真浪费）是 `padding_waste_block`（同一组直方图下 7.8% vs 15.6%）。
    binding 判据用 block 口径，但 `occupancy` 的判断排在 `padding` 之前
    （驻留 1 CTA/CU 的影响约 2×，远大于 15.6% padding）。

**ceiling（算力上限）由本模型给**，不是事后拿实测填：
    ceiling = min(achievable_tf × min(cta_per_cu, 1.0),  occupancy_ceiling_tf(resident))
  · 第一项 = 「网格只填了 cta_per_cu 份 CU」的上界（网格地板）；
  · 第二项 = 「每 CU 只驻 resident 个 CTA」的占空上界 —— 本卡 1 CTA/CU 的实测锚点是 ~90 TF
    （opt 2026-12-02 从 128×128 tile 反推，与 89.7 TF 实测对得上），2 CTA/CU 锚点是同形状
    dense 实测可达 213.9 TF。它把「为什么只能跑 89.7 TF」量化成一句可复算的话 ⇒
    下游才知道**改 tile 没用、要改 grid / 驻留**，而不是继续扫 tile。

**警告（EXECUTION-PLAN §1 已修正的硬结论）**：「tile/stage 扫参全平」**仅在 grid < CU 前提下成立**。
grid < CU 时机器被钉在 ctas/cu 的占空上，换 tile 不改变能驻留的 CTA 数 ⇒ 全平是**结构决定**的，
不是 tile 决定的。**不能把扫参饱和直接当作硬件极限**（hygon 原话）；要判 tile 是不是杠杆，
必须先把 grid 抬到 ≥ CU 再重扫。

**三轴 gap（compute / memory / latency）—— 只做 advisory 排序，不做判据**：
  借鉴 cuda-optimized-skill 的 Δc/Δm/Δl（`roofline.py:84-162`）与它的 DCU 移植版
  `hygon/scripts/roofline.py:19-46` 的 `compute_deltas`，**但不抄它的硬 early-stop**：
  该移植版自己已把 near_peak 废掉（同文件 :100-102 固定 `near_peak:False`、
  `budget_kind:"advisory_maximum"`），且本仓 OP-GATE-001 规定「当前结构到顶 ≠ 物理到顶」。
  因此本模型**不输出 near_peak 布尔、不 early-stop**；`gaps` 只回答「建议先看哪一轴」，
  消费方只能拿它排序（`advisory_axis_order()`），三轴都小也**不许**据此停。
  语义：Δ = 该轴上未达成比例 ∈ [0,1]，大 = 该轴越没被利用 ⇒ 建议先查；缺度量 ⇒ None
  （`gaps_degraded=True`，**未知不是 0**）。Δm/Δl 有 PMC 证据时走实测计数器
  （TCC_MISS×128B 读带宽比 / TCP_TCP_TA_DATA_STALL_CYCLES÷(CU×GRBM_COUNT) stall fraction），
  没 PMC 时 Δm 退回「必要字节下限 ÷ 实测」的建模口径、Δl 直接 None。

不预测绝对耗时。它给的是「先撞哪个上限 + 撞在哪一层」，这足以决定下一刀往哪切，
且每个输入都能用可数的量复核（FLOPs / 直方图 / tile / 实测耗时 / 同形状可达分母）。


### Plugins/ops/skills/op-roofline/models/grouped_gemm.py:218

按行粒度 align 把每专家 token 槽数向上取整，返回 (executed_rows, padding_waste)。

    **口径说明（重要，别把两个数混用）**：
      * align = 64：登记口径。2026-12-02 opt 的 diag 探针（tools/diag.py）按
        BM∈{64,128,256} 各算一遍 `sum(ceil(c/BM)*BM)/nslot - 1`；任务卡登记的
        `padding_waste=7.8%` / `executed_rows=4416` 对应的是 **BM=64 那一档**。
      * align = tile["BM"]（现状 128）：当前 kernel 真实块级口径 ——
        `_block_map` 按 `ceil(c/BM)` 走块，同一组直方图下是 4736 行 / 15.6%。

    两个口径都输出；binding 判据用登记口径（与历史数据、任务卡一致），
    `padding_waste_block` 供 op-opt 按当前 tile 复核。
    

### Plugins/ops/skills/op-roofline/models/grouped_gemm.py:237

现状 Triton kernel 的 launch 几何：blk 维 × N-tile 展开。

    证据（卡内 kernels.py / impl.py）：`nbm1 = cdiv(M*TOPK, BM) + E`，
    `grid = nbm1 * ((2*I)//BN)`；kernel 里 `blk = pid // nb_n`。M=2048 时 40×8 = 320 CTA。
    

### Plugins/ops/skills/op-roofline/models/grouped_gemm.py:259

四个地板 + 残差。时间单位 µs。

    compute_floor   : 按**同形状实测可达**算的算力地板
    padding_floor   : 把行 padding 的额外工作也算进去（必要工作量 × executed/necessary）
    grid_floor      : 只驻 min(launch_ctas, cu_count) 个 CTA 时的地板（真实 launch 口径）
    occupancy_floor : 按**占空上限**（1 CTA/CU 的实测锚点）折算的算力地板 —— occupancy 受限时
                      这才是能解释实测的那个上限（本卡 8.59 GFLOP / 90 TF ≈ 95.4 µs ≈ 实测 95.8）
    残差 = measured - max(以上四者)（负 = 实测低于任何阈值，判据需重查）
    

### Plugins/ops/skills/op-roofline/models/grouped_gemm.py:293

判断「换 tile 是不是杠杆」。返回 (tile_flat, basis, best_cfg, spread)。

    flat = 最好的一组其它配置相对当前也拿不到 >10% 收益。
    没有扫描证据时：真实 launch < CU 则结构性推断 flat（grid 已小于 CU 时，换 tile 不改变
    能驻留的 CTA 数）；否则返回 None（不知道，不硬猜）。
    

### Plugins/ops/skills/op-roofline/models/grouped_gemm.py:326

每 CU 驻留 resident 个 CTA 时的占空算力上限（TF）。**只对 1 CTA/CU 有锚点。**

    锚点（2026-12-02 本卡实测/反推，见 OCCUPANCY_RATIO_1_CTA 注释）：
      1 CTA/CU  → achievable_tf × 0.42 ≈ 90 TF（opt 反推，89.7 TF 实测验证）
      ≥2 CTA/CU → **None（unknown）**：本形状没有 2 CTA/CU 的实测，
                  不许线性外推（「预算是建议，不能据此宣布 bound」）。
    

### Plugins/ops/skills/op-roofline/models/grouped_gemm.py:341

算力上限推导（把「为什么只能跑 89.7 TF」量化）。

    grid_bound_tf      = achievable_tf × min(cta_per_cu, 1.0)   （网格只填了这么多份 CU）
    occupancy_bound_tf = 每 CU 只驻 resident 个 CTA 的占空上界（1 CTA/CU ≈ 90 TF）
    max_tf_at_current_grid = min(上面两个)  —— 当前 grid + 当前驻留能到的上限
    residual_pct = (实测 TF - 上限)/上限；接近 0 说明这个上限解释住了实测。
    

### Plugins/ops/skills/op-roofline/models/grouped_gemm.py:389

binding 判定表（2026-12-02 口径更正后）：

      compute            measured ≤ compute_floor × 1.3
      occupancy          **真实 launch grid 够**（launch_ctas ≥ CU）**且** resident < 2 CTA/CU
                         ⇒ 不是「机器闲置」，是每 CU 只驻 1 个 CTA、延迟掩盖不住
      grid_quantization  真实 launch grid 不够（launch_ctas < CU）—— 只有这种情况才叫 grid 量化
      padding            block 级真浪费 padding_waste_block > 10%（**排在 occupancy 之后**：
                         1 CTA/CU 的影响约 2×，远大于 15.6% 的 padding）
      gather             **只能**由 a_layout_probe 对照实测提升（见主函数）
      unknown            分母缺失 / 缺实测 / 其它都不成立

    注意：block 维 `ctas_block_dim`（=40）**不再**参与判据 —— 它不是 launch 的 CTA 数。
    

### Plugins/ops/skills/op-roofline/models/grouped_gemm.py:426

把本模型的 binding 映射成 op 引擎（loop.py / bound-to-class.yaml）认的 bound。

    引擎的口径只有 compute / memory / mixed 三值：
      binding=compute                 → compute
      binding=occupancy/grid_quantization/padding/unknown/gather → mixed
        （compute 与 memory 两个地板都没顶到 = 挡路的是第三样东西：占用率/拆分/延迟）
    

### Plugins/ops/skills/op-roofline/models/grouped_gemm.py:440

layer 判定（hygon 分层成本模型，2026-12-02 口径更正后）：

      necessary_work  : measured ≈ compute_floor（贴着算力地板，只能换算法）
      implementation  : **occupancy 受限**（launch grid 够但 resident=1 CTA/CU，LDS 把驻留卡住）
                        或 cta_per_cu(block)=≥2 却仍到不了 compute_floor、tile 还有 >10% 可挖
                        —— 当前实现多做了工作 / 资源没配好，改实现
      interface_split : 真实 launch grid < CU（launch_ctas < CU）且换 tile 不改变驻留 CTA 数
                        —— 这才是「重排 grid / 融合」的场景
      measured        : 分母缺失 / 判据都不成立，未归类

    分界是**真实 launch 几何**：`launch_ctas < CU` ⇒ interface_split；grid 够但驻留不足
    （resident < 2）⇒ implementation。**不许再拿 block 维 cta_per_cu 判 interface_split**
    （2026-12-02 更正：block 维 40 不是 launch CTA 数）。
    

### Plugins/ops/skills/op-roofline/models/grouped_gemm.py:508

从结构化 PMC 证据里取一个计数器的**原值**；取不到返回 None。

    兼容两种形状：
      · 证据 JSON（`<卡>/runs/pmc/<ts>.json`）的 `counters: {key: {value: …}}`
      · `scripts/pmc.py` 的返回值（同上形状）
    缺失/空/非数 ⇒ None。**不许把「没采到」当 0**（op-profiling §五 的硬事实）。
    

### Plugins/ops/skills/op-roofline/models/grouped_gemm.py:530

本形状的**必要内存字节下限**（不是实测流量，是下限口径）。

    读：A（被 gather 的 token 行）nslot×H×2B + 权重 B（每专家 H×2I）E×H×2I×2B
    写：输出 C nslot×2I×2B
    **只算必要量**：没有计 padding 重复读、L2 未命中放大、epilogue 额外写。
    因此 memory floor 是**下限**，由它算出的 Δm 是「内存侧最多还有多少头寸」的上界。
    

### Plugins/ops/skills/op-roofline/models/grouped_gemm.py:544

算三轴 gap。返回 (gaps, meta)。**advisory：只给排序方向，不是判据。**

    参数口径见 GAP_AXIS_DOC；pmc 给了就用实测计数器（否则该轴可能 None）。

    **分母纪律（hbird-gemm DESIGN.md:2142-2148 / op-profiling §八）**：
    带宽利用率的分母必须与访问模式同口径，且**分母要与数字一起报** ——
    纯读 1870 / 纯写 1692 是两档不同实测值，混用会虚高约 11%。
    所以每轴 evidence 里都带 `denominator`，不给「一个数没有分母」的机会。
    

### Plugins/ops/skills/op-roofline/models/grouped_gemm.py:674

PMC 实测的放置条件 vs 模型假设的交叉核对（**证据，不是结论**）。

    本模型按 `(BM*BK + BK*BN) × 2B × stages` 估每 CTA 的 LDS，再判驻留。真实编译器
    的分配可能与公式不一致（Triton 可能复用/压缩 buffer），而**驻留上限的短板也可能
    是 VGPR 而不是 LDS**。PMC CSV 自带 `lds / wgr / arch_vgpr / wave_size` 真值，
    所以这里把两边并排记录下来：`lds_match=False` 是要回去复核模型的信号，
    **不许**在这里偷偷改 resident 判据（那会变成第二套真值源）。
    

### Plugins/ops/skills/op-roofline/models/grouped_gemm.py:723

按 gap 从大到小给出**建议排查顺序** —— 只排序，不判停、不阻断。

    消费方（nextstep / diagnose 的建议段）只能拿它决定「先看哪一轴」。
    **三轴都小也不构成 early-stop 依据**：本函数返回里没有 block/stop/near_peak
    任何判据字段（`blocks` 恒为 False）；到顶必须走 op-gate 的两级天花板门，
    且四个分母（FLOPs / DRAM 字节 / 同 SoC 实测峰值 / CU 数）齐全才允许说。
    

### Plugins/ops/skills/op-roofline/models/grouped_gemm.py:752

grouped GEMM（gate/up）的 binding + layer 判定。返回 dict（JSON 可序列化）。

    参数
    ----
    E, H, I, M, TOPK : 形状。nslot = M×TOPK，K = H，N = 2I。
    route_counts     : 每专家 token 槽数（bincount 实测值）；None = 均匀路由假设。
    tile             : {"BM","BN","BK","warps","stages"}。
    cu_count         : CU 数；None 时走设备查询（退化路径会打来源）。
    achievable_tf    : **同形状实测**可达算力（TF）。必填、无默认值 —— 这是 discipline ①
                       的代码保障：缺了直接 TypeError，标称峰值没有机会被静默塞进来。
    measured_us      : 本次实测耗时（µs）。

    可选
    ----
    achievable_basis : 分母口径声明："same_shape_measured"（推荐）/
                       "large_shape_measured" / "nominal"。后两者直接判 unknown + withhold。
    a_layout_probe   : {"contiguous_us":…, "indirect_us":…} 连续 A vs 间接 A 对照实测。
                       **不给就永远不会判 gather**（discipline ③）。
    tile_sweep       : [{"cfg":…,"measured_us":…}, …] tile/stage 扫描实测，用于判 tile 是否全平。
    pad_granularity  : 行 padding 粒度；缺省用登记口径 PAD_CALIBER_ALIGN=64。
    not_accounted    : 未建模项，缺省 ["lds_conflict","issue_stall"]；非空 ⇒ withheld_bound=True。
    pmc              : `<卡>/runs/pmc/<ts>.json` 的结构化证据（dict，可含
                       counters/tool/wall_ns）。给了 ⇒ Δm 走实测 DRAM 读带宽、
                       Δl 走有分母的 stall fraction；不给 ⇒ 该轴按模型口径或 None。
                       **只影响 gaps（advisory 排序），不影响 binding/layer/consumer_actions**。
    

### Plugins/ops/skills/op-roofline/models/grouped_gemm.py:1087

把模型结果包成 <卡>/roofline.json 的契约格式（schema=1）。

    **null = 未知，不是 0**；`not_accounted` 非空时 `withheld_bound=true` 原样带出，
    消费方（diagnose）看到 withheld_bound 会拒绝 explore。
    `measured_source` / `achievable_source` 必须从调用方带过来（不许把构造数写成实测）。
    

### Plugins/ops/skills/op-roofline/models/grouped_gemm.py:1189

derive.py 通用入口的兼容垫片。

    derive.py 现有 CLI 只给 sparse-mla / mqa-logits 提供了参数，没有
    `--route-counts / --tile / --achievable-tf`；grouped-gemm 需要这些，
    所以从 CLI 直接调会得到一条明确的 SystemExit（而不是 AttributeError）。
    
