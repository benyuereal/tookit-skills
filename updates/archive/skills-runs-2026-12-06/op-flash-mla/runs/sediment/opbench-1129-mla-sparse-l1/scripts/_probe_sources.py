"""Enumerate candidate entry points for sparse MLA forward on this box."""
import importlib, inspect, traceback

CANDIDATES = [
    ("flash_mla (AOT asm .so)", "flash_mla", "flash_mla_sparse_fwd"),
    ("boltops triton", "boltops.mla", "flash_mla_sparse_fwd"),
]

def main():
    for label, mod, fn in CANDIDATES:
        try:
            m = importlib.import_module(mod)
            f = getattr(m, fn)
            print("OK  ", label, "->", inspect.getsourcefile(f))
            print("     sig:", inspect.signature(f))
        except Exception as e:
            print("FAIL", label, type(e).__name__, e)

    # raw CUDA/asm entry, bypassing the python wrapper
    try:
        import flash_mla.cuda as fc
        print("OK   raw", "sparse_prefill_fwd", getattr(fc, "sparse_prefill_fwd").__doc__)
    except Exception as e:
        print("FAIL raw", e)

    # tilelang: installed but /workspace/tilelang-hygon unreadable -> check
    try:
        import tilelang
        print("OK   tilelang", tilelang.__version__)
    except Exception as e:
        print("FAIL tilelang", type(e).__name__, e)

    # vLLM deepseek_v4 path: which impl does it dispatch to?
    try:
        from vllm.v1.attention.backends.mla import flashmla_sparse as fms
        src = inspect.getsource(fms)
        print("vllm flashmla_sparse uses:", "flash_mla_sparse_fwd" in src)
    except Exception as e:
        print("FAIL vllm backend", type(e).__name__, e)

if __name__ == "__main__":
    main()
