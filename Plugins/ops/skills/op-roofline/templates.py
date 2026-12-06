import sys
DTYPE_BYTES = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int8": 1}
def _b(p):
    """参数取字节宽度，默认 bf16。"""
    return float(p.get("dtype_bytes") or DTYPE_BYTES.get(str(p.get("dtype") or "bf16"), 2))
def _elementwise_unary(p):
    n = p["N"]
    d = _b(p)
    return {"flops": 0, "bytes": 2 * n * d, "note": "1读1写"}
def _elementwise_binary(p):
    n = p["N"]
    d = _b(p)
    return {"flops": 0, "bytes": 3 * n * d, "note": "2读1写"}
def _reduce_lastdim(p):
    M, H = p["M"], p["H"]
    d = _b(p)
    return {"flops": 0, "bytes": 2 * M * H * d, "note": "1读1写（含行内归约）"}
def _reduce_lastdim_2out(p):
    """融合残差版：2读2写（含 residual_out）。rmsnorm-fused 属这类。"""
    M, H = p["M"], p["H"]
    d = _b(p)
    return {"flops": 0, "bytes": 4 * M * H * d, "note": "2读2写（含 residual_out）"}
def _matmul(p):
    M, N, K = p["M"], p["N"], p["K"]
    d = _b(p)
    return {"flops": 2 * M * N * K,
            "bytes": (M * K + K * N + M * N) * d, "note": "标准 GEMM"}
def _batched_matmul(p):
    B, M, N, K = p["B"], p["M"], p["N"], p["K"]
    d = _b(p)
    return {"flops": B * 2 * M * N * K,
            "bytes": B * (M * K + K * N + M * N) * d, "note": "B 个独立 GEMM"}
def _attention_prefill(p):
    B, S, h, dim = p["B"], p["S"], p["h"], p["D"]
    d = _b(p)
    flops = 4 * B * h * S * S * dim
    byts = 3 * B * S * h * dim * d          # q/k/v 全读 + out 写
    return {"flops": flops, "bytes": byts, "note": "满阵口径（causal 约一半）"}
def _attention_decode(p):
    B, S, h, dim = p["B"], p["S"], p["h"], p["D"]
    d = _b(p)
    flops = 4 * B * h * S * dim
    byts = 2 * B * S * h * dim * d          # KV 读 + out 写
    return {"flops": flops, "bytes": byts, "note": "1 query 读全 KV"}
def _gather_scatter(p):
    moved = p["moved"]
    d = _b(p)
    return {"flops": 0, "bytes": 2 * moved * d, "note": "gather 读 + scatter 写"}
def _topk_reduce(p):
    N, k = p["N"], p.get("k", 1)
    d = _b(p)
    return {"flops": 0, "bytes": (N + k) * d, "note": "读 N 选 k"}
def _matvec(p):
    N, K = p["N"], p["K"]
    d = _b(p)
    return {"flops": 2 * N * K, "bytes": (N + 1) * K * d, "note": "1 个向量乘矩阵"}
TEMPLATES = {
    "elementwise-unary": (_elementwise_unary, ["rope", "quant", "gelu"]),
    "elementwise-binary": (_elementwise_binary, ["silu×mul", "add", "combine"]),
    "reduce-lastdim": (_reduce_lastdim,
                       ["rmsnorm", "layernorm", "qk-norm", "fused-add-rmsnorm"]),
    "reduce-lastdim-2out": (_reduce_lastdim_2out, ["rmsnorm-fused"]),
    "matmul": (_matmul, ["gemm-bf16", "gemm-fp8", "gemm-int8", "qkv", "o_proj"]),
    "batched-matmul": (_batched_matmul, ["bmm", "grouped-gemm"]),
    "attention-prefill": (_attention_prefill, ["flash-attention-fwd", "mha-prefill"]),
    "attention-decode": (_attention_decode, ["paged-decode", "mla-full", "mla-absorb"]),
    "gather-scatter": (_gather_scatter, ["moe-permute", "embedding-lookup"]),
    "topk-reduce": (_topk_reduce, ["topk-gating", "sampling", "mqa-logits"]),
    "matvec": (_matvec, ["lm-head"]),
}
def by_name(name):
    return TEMPLATES.get(str(name))
def evaluate(name, params):
    """算一个模板的 flops / bytes / ai。**缺参数就报错，不猜。**"""
    t = by_name(name)
    if t is None:
        return {"error": "未知模板 %r（可选 %s）" % (name, sorted(TEMPLATES))}
    fn = t[0]
    try:
        r = fn(params)
    except KeyError as e:
        return {"error": "模板 %s 缺参数 %s（需要 %s）"
                         % (name, e, _required(name))}
    if not r.get("bytes"):
        return {"error": "模板 %s 算出 bytes=0，无法判 AI" % name}
    r["ai"] = (r["flops"] / r["bytes"]) if r["flops"] else 0.0
    r["template"] = name
    return r
def _required(name):
    """每个模板必需的参数，用于报错时提示。"""
    return {
        "elementwise-unary": ["N"], "elementwise-binary": ["N"],
        "reduce-lastdim": ["M", "H"], "reduce-lastdim-2out": ["M", "H"],
        "matmul": ["M", "N", "K"], "batched-matmul": ["B", "M", "N", "K"],
        "attention-prefill": ["B", "S", "h", "D"],
        "attention-decode": ["B", "S", "h", "D"],
        "gather-scatter": ["moved"], "topk-reduce": ["N"], "matvec": ["N", "K"],
    }.get(name, [])
def selftest():
    r = evaluate("reduce-lastdim-2out", {"M": 8192, "H": 4096, "dtype_bytes": 2})
    assert abs(r["bytes"] - 268435456) < 1, r
    print("[ok] reduce-lastdim-2out：M=8192 H=4096 bf16 → 268.4MB（与卡片一致）")
    r = evaluate("matmul", {"M": 8192, "N": 8192, "K": 8192, "dtype_bytes": 2})
    assert r["flops"] == 2 * 8192 ** 3, r
    assert abs(r["ai"] - 8192 / 3) < 1, r["ai"]
    r8 = evaluate("matmul", {"M": 8192, "N": 8192, "K": 8192, "dtype_bytes": 1})
    assert abs(r8["ai"] - 2 * 8192 / 3) < 1, r8["ai"]
    print("[ok] matmul 8192³：bf16 AI=%.0f / fp8 AI=%.0f（都判 compute，但绝对值差 2×）"
          % (r["ai"], r8["ai"]))
    r = evaluate("matmul", {"M": 4})
    assert "error" in r and "缺参数" in r["error"], r
    print("[ok] 缺参数 → 明确报错：%s" % r["error"][:40])
    r = evaluate("not-a-template", {})
    assert "error" in r
    print("[ok] 未知模板 → 报错")
    assert len(TEMPLATES) >= 10, len(TEMPLATES)
    print("[ok] 模板数 %d（目标 ≥10）" % len(TEMPLATES))
    bad = [k for k, v in TEMPLATES.items() if not v[1]]
    assert not bad, bad
    print("[ok] 每个模板都有覆盖算子")
    print("\nselftest PASS（6 项）")
    return 0
def main(argv=None):
    argv = argv or sys.argv[1:]
    if "--selftest" in argv:
        return selftest()
    if "--list" in argv:
        for k, (_, ops) in sorted(TEMPLATES.items()):
            print("%-24s %s" % (k, " / ".join(ops)))
        return 0
    print("用法：--list 或 --selftest")
    return 0
if __name__ == "__main__":
    sys.exit(main())