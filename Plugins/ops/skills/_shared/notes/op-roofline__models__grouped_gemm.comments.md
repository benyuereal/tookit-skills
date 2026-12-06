# op-roofline/models/grouped_gemm.py 的注释段（迁出 .py，COMP-SKILLS）

### line 5

# ---- 机器常数单源（P2-D，2026-12-06）：CU 数 / LDS·VGPR 预算 / wave 宽度 / 带宽档 只在

### line 6

# `Plugins/ops/engine/constants.py` 定义（它从 op-roofline/constants.yaml、

### line 7

# op-atlas/bw-ladder.yaml、op-hip-compile/inspect_so.py 读权威值）。

### line 8

# models/ 以文件路径被 derive.py 加载（不是包），所以按路径把 engine/ 挂上

### line 9

# sys.path 后按仓库约定导入；本文件不再写第二份字面量。

### line 23

# derive.py 的动态分发契约：模型自己声明函数名与参数。

### line 24

# 注意 fn 不是 analyze —— grouped GEMM 需要 route_counts / tile / achievable_tf 这类

### line 25

# 通用 CLI 没有的输入；derive.py 要调它须走「按 MODEL_SPEC['fn'] 传 kwargs」的路径。

### line 29

# peak 故意留空：discipline ① 禁止 derive.py 自动把任何峰值注入当分母，

### line 30

# 分母只能由调用方以「同形状实测值」显式传入。

### line 35

#: 设备查询失败时的回退（设备查询优先，见 `_cu_count`）；权威源见 constants。

### line 42

# constants.yaml:compute.bf16_gemm_peak_tf：N=6144 大 GEMM 实测（achievable 口径，279 TF）。

### line 43

# 只当 sanity 上限，**不许当同形状分母** —— 同形状（M=4096,N=1024,K=1024）实测可达是 213.9 TF。

### line 45

# 行 padding 的登记口径：见 _row_padding()（与 opt/diag.py 的 padding_BM64 同口径）。

### line 48

# ---- 占空上限锚点（1 CTA/CU vs 2 CTA/CU，2026-12-02 本卡实测两点）------------

### line 49

# opt 报告 §7：128×128 tile 在 1 CTA/CU 下算力上限 ~90 TF，与实测 89.7 TF 对得上；

### line 50

# 同形状 dense（2 CTA/CU 级驻留）实测可达 213.9 TF。两者比值即 1-CTA 占空系数：

### line 51

#   occupancy_ceiling(1 CTA/CU)  = achievable_tf × OCCUPANCY_RATIO_1_CTA  ≈ 90 TF

### line 52

#   occupancy_ceiling(≥2 CTA/CU) = achievable_tf                         ≈ 213.9 TF

### line 53

# **这是本卡两点的经验式，不是物理定律**：换 tile / 换卡 / 换精度必须重测这两个锚点。

### line 54

# 1 CTA/CU 时的 ALU/MFMA 占空比经验锚点：opt 2026-12-02 反推 1 CTA/CU 下 ~90 TF，

### line 55

# 同形状 dense 实测可达 213.9 TF ⇒ 90/213.9 ≈ 0.42。**只对 1 CTA/CU 这一档成立**；

### line 56

# 2 CTA/CU 档本形状**没有实测**，本模型不给上限、不线性外推（discipline：预算不是结论）。

### line 59

# ---- 三轴 gap（advisory）用的带宽/颗粒常数 ----------------------------------

### line 60

# 与 constants.yaml / op-atlas/bw-ladder.yaml 同源；出处写在 gap_evidence 的 source 里。

### line 61

# 纪律：**达标率/利用率的分母只能是同口径实测值，不许用型号标称 1100 GB/s**。

### line 72

# 结构性 binding 枚举 —— **故意不含 gather**：gather 只能由对照实测给出，不许模型算。

### line 77

# layer 枚举（hygon 分层成本模型 performance-limits-and-fusion.md:18-25）

### line 87

# 未建模项：显式列出来，**不当 0**。binding 为结构性判定时这些项仍然存在，

### line 88

# 所以 withheld_bound 依旧为 True（见 discipline ②）。

### line 230

# grid_bound 用 **block 维打包** 的 cta_per_cu（ctas_block_dim/CU）：它回答「一个 M-block 的

### line 231

# N-tile 打包能榨出多少并行」。**不是 launch grid 上界**——真实 launch_ctas 已 ≥ CU，

### line 232

# 所以 grid 不是本卡的短板（见 binding=occupancy）。

### line 330

# --------------------------------------------------------------------------- #

### line 331

# 三轴 gap（compute / memory / latency）—— **advisory only**

### line 332

# --------------------------------------------------------------------------- #

### line 333

# 借鉴来源：cuda-optimized-skill 的 Δc/Δm/Δl（roofline.py:84-162）+ 它的 DCU 移植版

### line 334

# `skills/hygon-hip-kernel-optimizer/scripts/roofline.py:19-46`（compute_deltas）。

### line 335

# **只借语义，不借硬 early-stop**：该移植版自己已经废掉了 near_peak

### line 336

# （同上 :100-102 固定 `near_peak:False` / `budget_kind:"advisory_maximum"`），

### line 337

# 且本仓 OP-GATE-001 明文规定「当前结构到顶 ≠ 物理到顶」。

### line 338

# ⇒ 本模型只输出「建议先看哪一轴」的排序输入，**不输出任何布尔到顶判据、

### line 339

#    不产出 early-stop、不许消费方据此 block**。

### line 340

#

### line 341

# 语义（与移植版一致）：Δ = 该轴上**未达成比例**，落在 [0,1]；越大 = 该轴越没被利用。

### line 342

#   缺度量 ⇒ 该轴 None 且 gaps_degraded=True（**未知不是 0**，移植版 degraded 同义）。

### line 378

# ---- Δc：算力轴（分母=同形状实测可达，已被 discipline ① 闸门检查过）---------

### line 392

# ---- Δm：内存轴 ---------------------------------------------------------

### line 393

# 优先用 PMC 实测（TCC_MISS×128B / 时间 / **纯读**峰值）；没有 PMC 就用必要字节下限。

### line 438

# ---- Δl：延迟轴（有分母的 stall fraction，只认 PMC 实测）-------------------

### line 446

# 辅助观察（**不是 fraction，不许当绝对值**）：SQ_WAIT_INST_LDS 是 wave 级等待事件，

### line 447

# 分母口径不同（hbird-gemm DESIGN.md 用它估 barrier/LDS 读的代价）。

### line 590

# ---- 分母闸门（discipline ①）---------------------------------------

### line 617

# ---- 吞吐与地板 ------------------------------------------------------

### line 654

# ---- gather：只认对照实测（discipline ③）-----------------------------

### line 675

# ---- layer（hygon 四层）---------------------------------------------

### line 684

# ---- 一致性硬约束：binding 与 layer 不许矛盾 -------------------------

### line 685

# grid 受限 ⇒ interface_split；occupancy 受限 ⇒ implementation。

### line 695

# ---- ceiling（算力上限推导）------------------------------------------

### line 699

# ---- 三轴 gap（advisory）---------------------------------------------

### line 700

# **只影响 sorting，不影响 binding / layer / consumer_actions / withheld**

### line 701

# （测试 test_gaps_used_only_for_ordering 会验证：给不给 pmc，下游判定完全一致）。

### line 709

# ---- 发布纪律（discipline ②）----------------------------------------

### line 719

# diagnose 的放行规则（2026-12-02 lead）：withheld=true + layer 已知 ⇒ 可以走但标 low；

### line 720

# withheld=true + layer unknown/measured ⇒ 拒绝 explore。模型只负责给出这两个量。

### line 729

# --- 形状与 tile

### line 732

# --- 行 padding（两个口径都出）

### line 735

# padding 两个口径：64 行登记口径（对历史数）+ BM 块级口径（真浪费，判据用它）

### line 744

# --- 网格：block 维（仅对账）vs 真实 launch（判据用后者）

### line 755

# --- 吞吐与 gap

### line 759

# --- 算力上限推导（把「为什么只能跑 X TF」量化）

### line 761

# --- 三轴 gap（advisory：只排序，不是判据；无 near_peak 布尔）

### line 770

# --- PMC 实测放置条件 vs 模型假设（证据，不是结论）

### line 772

# --- 判定

### line 774

# 引擎（loop.py 的 bound-to-class.yaml）只认 compute/memory/mixed，这里给它可消费的别名

### line 786

# --- 未建模项与发布纪律

### line 793

# --- gather（只登记，不由模型算）

### line 801

# --- 口径与模型边界

### line 836

# --------------------------------------------------------------------------- #

### line 837

# roofline.json 落盘（跨任务契约：derive.py 写 <卡>/roofline.json，diagnose 从文件读 layer）

### line 838

# --------------------------------------------------------------------------- #

### line 847

# 三轴 gap（advisory）：只用于排序方向，**不是 bound 判据、没有 near_peak**

### line 866

# 诊断要用的其余上下文（不替代上面契约字段）

