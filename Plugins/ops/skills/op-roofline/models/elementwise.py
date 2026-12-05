"""elementwise 的 tile 级模型：纯访存算子，问题不在带宽而在固定开销。

为什么要这个模型
----------------
`templates.py` 的 elementwise 是**流量级**——只算 bytes（k 读 1 写）。
但 2026-12-04 在 op-silu-mul 上真跑发现：**按流量倒推的带宽是假的**。

反例（本模型就是被这个反例逼出来的）：

    M=4096   163.4 us   616 GB/s    payload 100.7 MB
    M=8192   223.5 us   901 GB/s    payload 201.3 MB
    M=16384  368.5 us  1093 GB/s    payload 402.7 MB

看着像「带宽随规模爬升」，实际是**固定开销被摊薄**。三点拟合：

    T = 90.9 + 0.016835 * M        (us, H=4096, bf16, 2 读 1 写)

  · 固定项 90.9 us —— 其中空 kernel 同 grid(4096) 实测 54.08 us，
    余下 36.8 us 是斜坡与尾块；
  · 边际 0.0246 MB/行 对应 **1460 GB/s**，才是这个算子真实的数据流速率。

所以 elementwise 的正确判据是**两条线**：
  ① 固定开销占比 = 固定项 / 总时间 —— 它决定小规模时还值不值得动访存；
  ② 边际带宽 / 峰值 —— 它决定大规模时还有没有余量。

预测公式从哪来（不许拍脑袋）
---------------------------
三个实测点，同一张卡、同一窗口、triton 实现、bf16、H=4096。
固定项与空 kernel 做了交叉验证（90.9 vs 54.08+36.8）。
边际带宽用斜率反算，不拿单点的「总字节/总时间」当分母。

**这不是物理定律。** 它只在一种实现（triton）、一个 H、一种 dtype 上验证过。
输出必带 `model_limit`。
"""

import sys as _sys
from pathlib import Path as _Path

# ---- 机器常数单源（P2-D，2026-12-06）：CU 数 / 带宽档 / 每 CU 寄存器预算 只在
# `Plugins/ops/engine/constants.py` 定义（它从 op-roofline/constants.yaml、
# op-atlas/bw-ladder.yaml、op-hip-compile/inspect_so.py 读权威值）。
# models/ 以文件路径被 derive.py 加载（不是包），所以按路径把 engine/ 挂上
# sys.path 后按仓库约定导入；本文件不再写第二份字面量。
_ENGINE = _Path(__file__).resolve().parents[3] / "engine"
if str(_ENGINE) not in _sys.path:
    _sys.path.insert(0, str(_ENGINE))
from constants import (  # noqa: E402
    CU_COUNT,
    VGPR_BUDGET,
    bw_peak_gbs,
)

MODEL_SPEC = {
    "fn": "analyze",
    "args": ["M", "H", "reads", "dtype_bytes", "impl"],
    #: 这两个来自卡片形状，不是调优旋钮 —— 不许被 argparse 默认值盖掉
    "shape_args": ["M", "H"],
    "peak": "bf16",
    "bound": "memory",
}

PEAK_BW_GBS = bw_peak_gbs("rw_2to1")   # contract.floor.peak（与其它模型同一分母）
BLOCK = 256                      # 每 CTA 线程数（triton 默认展开后的实际值）
ELEMS_PER_THREAD = 8             # 每线程处理 8 个元素（BLOCK=8192 那档）

# ---- 实测锚点（op-silu-mul，2026-12-04，triton，GPU0）
ANCHOR_H = 4096
ANCHOR_DTYPE_BYTES = 2        # bf16
#: 固定项 = 拟合截距。拆成两块，来源不同、可分别验证。
LAUNCH_US = 54.08             # 空 kernel 同 grid(4096) 实测
RAMP_US = 36.82               # 截距 90.9 - 空 kernel
FIXED_US = LAUNCH_US + RAMP_US

#: 边际带宽（GB/s），由斜率反算：0.0246 MB/行 ÷ 0.016835 us/行
ANCHOR_MARGINAL_GBS = 1460.0

#: 多趟（融合边界消融）的实测惩罚：split-2 比单趟多 96.5 us
#: 机制是中间张量多 2 趟 HBM 往返，所以按「多出来的读写趟数」线性估
SPLIT_PENALTY_US_PER_PASS = 48.25   # 96.5 / 2 趟

# 修正指数（都很小，锚点已吸收主要差异）
H_EXP = 0.05
READS_EXP = 0.10
UTIL_CEILING = 0.95


def _canon_impl(impl):
    s = str(impl or "").strip().lower()
    return {"triton": "triton", "hip": "hip", "torch": "torch",
            "tilelang": "tilelang"}.get(s, s or "unknown")


def _model_limit():
    return ("只在 triton + H=4096 + bf16 + M=4096/8192/16384 上验证；"
            "H 变化靠小幅指数外推，未在其它 H 复测。固定项拆分依赖"
            "空 kernel 与同一 grid，换 grid 形状需重测。")


def analyze(M, H, reads=2, dtype_bytes=2, impl="triton", **kw):
    """返回该形状的预测：固定项、边际项、预测耗时与两条判据。"""
    M = int(M)
    H = int(H)
    reads = int(reads)
    dtype_bytes = int(dtype_bytes)

    passes = reads + 1                       # 读 + 写
    bytes_total = M * H * passes * dtype_bytes

    # 边际时间：按锚点带宽折到本形状
    marginal_us = bytes_total / (ANCHOR_MARGINAL_GBS * 1e3)
    # H 偏离锚点的修正（小幅）
    if H != ANCHOR_H and ANCHOR_H > 0:
        marginal_us *= (float(ANCHOR_H) / H) ** H_EXP

    fixed_us = FIXED_US
    if reads != 2:
        # 每多/少一趟读，固定段的斜坡也略有变化（保守按 5% 计）
        fixed_us *= 1.0 + 0.05 * (reads - 2)

    total_us = fixed_us + marginal_us
    fixed_share = fixed_us / total_us if total_us > 0 else 0.0
    achieved_gbs = bytes_total / total_us / 1e3 if total_us > 0 else 0.0
    util = min(UTIL_CEILING, achieved_gbs / PEAK_BW_GBS)

    # 两条判据
    if fixed_share >= 0.25:
        verdict = "fixed-cost-bound"
        advice = ("固定开销占 %.0f%%（%.1f us），先把 launch/斜坡压下去；"
                  "此时调访存宽度几乎不动总时间" % (fixed_share * 100, fixed_us))
    elif util >= 0.85:
        verdict = "bandwidth-bound"
        advice = "已达 %.0f%% 峰值带宽，访存微调到顶；要再快只能减少字节（融合）" % (util * 100)
    else:
        verdict = "memory-bound"
        advice = ("边际带宽 %.0f GB/s 对峰值 %.0f（%.0f%%），还有余量"
                  % (ANCHOR_MARGINAL_GBS, PEAK_BW_GBS, util * 100))

    # ---- launch 几何：**由规则算出，不靠实测** --------------------------
    # grid 就是 ceil(线程数 / block)。CUDA/triton 的 block 是常量，
    # 所以 launch_ctas 是可推导量；waves 是它和 CU 数的比值。
    # derived_layer 需要这三个字段，缺一个就只能落「measured」→ 断流
    # （2026-12-04 实测：context 写 null 导致 layer_not_explorable）。
    threads_per_elem = 1                 # 每线程 8 个元素 → 见 BLOCK 与 vec
    elems = M * H
    threads = (elems + ELEMS_PER_THREAD - 1) // ELEMS_PER_THREAD
    launch_ctas = (threads + BLOCK - 1) // BLOCK
    waves = round(launch_ctas / float(CU_COUNT), 2)

    # ---- resident：纯资源算式（与 matmul.py 同一口径，不实测） ----------
    # elementwise 不用 LDS，常住只受寄存器与线程数限制。
    # 每线程 ~40 个 VGPR（8 个 bf16 输入 2 路 + 8 个中间量 + 地址/循环），
    # 这是编译产物的常见量级，**取整到 8 的倍数**避免伪精度。
    vgpr_per_thread = 40
    # 预算必须用 constants.VGPR_BUDGET（768-VGPR 模式 = 196608 = 4 SIMD×64 lane×768）。
    # 2026-12-06 P2-D 更正：旧值 262144 是「64 CU × 65536 × 4 lane」的错误推导 ——
    # 把 CU 数乘进了**每 CU** 的寄存器堆，不是任何模式的预算。本形状下 resident
    # 仍由线程上限（2048/BLOCK=8）封顶，所以 cta_per_cu 预测不变；只有诊断量
    # resources.by_vgpr 由 25 纠正为 19。
    by_vgpr = VGPR_BUDGET // (vgpr_per_thread * BLOCK) if BLOCK else 0
    # 硬件每 CU 最多 2048 线程（gfx9 的 wave 上限），也算一道约束
    by_threads = 2048 // BLOCK if BLOCK else 0
    resident = max(1, min(x for x in (by_vgpr, by_threads) if x > 0))

    return {
        "op": "elementwise",
        "shape": {"M": M, "H": H, "reads": reads, "dtype_bytes": dtype_bytes},
        "impl": _canon_impl(impl),
        "predicted_us": round(total_us, 2),
        "fixed_us": round(fixed_us, 2),
        "fixed_share": round(fixed_share, 4),
        "launch_us": LAUNCH_US,
        "ramp_us": RAMP_US,
        "marginal_us": round(marginal_us, 2),
        "bytes_total": bytes_total,
        "achieved_gbs": round(achieved_gbs, 1),
        "marginal_gbs": ANCHOR_MARGINAL_GBS,
        "peak_gbs": PEAK_BW_GBS,
        "util": round(util, 4),
        "bound": "memory",
        "verdict": verdict,
        "advice": advice,
        # launch 几何（规则算出）。键名按 derive.py::emit_json 的口径：
        #   grid = 真实 CTA 数；waves_per_cu = grid / CU。
        # 缺这三个键 → selfdev.derive_layer 判 measured → analyze 永远没做完。
        "grid": int(launch_ctas),
        "waves_per_cu": waves,
        "cta_per_cu": resident,          # 每 CU 同时驻留几个 CTA（资源算式）
        "resources": {"ctas_per_cu": resident,
                      "vgpr_per_thread": vgpr_per_thread,
                      "by_vgpr": by_vgpr, "by_threads": by_threads},
        "model_limit": _model_limit(),
    }
