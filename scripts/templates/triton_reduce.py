# 由 kernel_scaffold.py 生成 —— 行内归约的 Triton 起点
#
# Triton 的优势：迭代快、autotune 便宜。
# Triton 的劣势：**控不了 LDS bank / 寄存器排布**。
#   ⇒ 若瓶颈是这两个，本模板改到头也到不了厂商水平，该换 HIP。
#   （依据：rmsnorm 上 triton 比 lightop 慢约 20%，而 tilelang 只差 12%）
#
# 已做对的：
#   - 单 kernel 内完成读→归约→写，不落中间态
#   - 用 tl.float32 累加
# 已知可改：
#   1. num_warps（当前 4）——用 autotune 扫
#   2. BLOCK 是否等于 H（当前是）——H 大时考虑分块 + 两趟
#   3. 若 H 不是 2 的幂，需要 mask（本模板假定是）
import torch
import triton
import triton.language as tl


@triton.jit
def rmsnorm_k(X, W, Y, stride, H: tl.constexpr, eps: tl.constexpr,
              BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    x = tl.load(X + row * stride + c).to(tl.float32)
    inv = tl.math.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    w = tl.load(W + c).to(tl.float32)
    tl.store(Y + row * stride + c, (x * inv * w).to(Y.dtype.element_ty))


def run(x, w, eps=1e-6, num_warps=4):
    M, H = x.shape
    y = torch.empty_like(x)
    rmsnorm_k[(M,)](x, w, y, x.stride(0), H, eps, H, num_warps=num_warps)
    return y


if __name__ == "__main__":
    import statistics
    M, H = 8192, 4096
    x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(H, dtype=torch.bfloat16, device="cuda")
    for _ in range(5):
        run(x, w)
    torch.cuda.synchronize()
    ts = []
    for _ in range(21):
        e1, e2 = torch.cuda.Event(True), torch.cuda.Event(True)
        e1.record(); run(x, w); e2.record(); torch.cuda.synchronize()
        ts.append(e1.elapsed_time(e2))
    med = statistics.median(ts)
    byts = M * H * 2 * 2
    print("median_ms=%.4f  GB/s=%.0f" % (med, byts / (med * 1e-3) / 1e9))
