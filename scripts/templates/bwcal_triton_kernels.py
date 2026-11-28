
@triton.jit
def k_read(X, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(X + off, mask=off < N, other=0.0)
    s = tl.sum(v.to(tl.float32), axis=0)
    if s == 12345.678:
        tl.store(OUT, s)

@triton.jit
def k_write(Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + off, tl.zeros([BLOCK], dtype=Y.dtype.element_ty), mask=off < N)

@triton.jit
def k_copy(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    m = off < N
    tl.store(Y + off, tl.load(X + off, mask=m), mask=m)

@triton.jit
def k_add2(X, Z, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    m = off < N
    tl.store(Y + off, tl.load(X + off, mask=m) + tl.load(Z + off, mask=m), mask=m)
