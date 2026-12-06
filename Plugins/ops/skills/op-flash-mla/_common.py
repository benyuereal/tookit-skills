import importlib.util
import math
import os
import sys
from pathlib import Path
VARIANTS = ("tilelang", "tilelang-prefetch", "flash_mla", "hip-glm",
            "hip-glm-maxn32", "fp8-bh64", "fp8-bh64-qonly")
CARD_DIR = Path(__file__).resolve().parent
DQK = 576
DV = 512
TAIL = DQK - DV
SM_SCALE = 1.0 / math.sqrt(DQK + TAIL)   # MLA 惯例：1/sqrt(576+64)
def dims_from_params(params):
    d_v = int(params.get("d_v", DV))
    tail = int(params.get("tail_dim", TAIL))
    d_qk = int(params.get("d_qk", d_v + tail))
    return d_qk, d_v, tail
def sm_scale_for(params):
    d_qk, d_v, tail = dims_from_params(params)
    return 1.0 / math.sqrt(d_qk + tail)
def find_scripts_dir():
    """定位仓库/shared 层的 scripts 目录（opbench.py / opverify.py 所在处）。"""
    cands = []
    env = os.environ.get("DCU_TOOLKIT_SHARED")
    if env:
        cands.append(Path(env) / "scripts")
    cands.append(CARD_DIR.parents[3] / "scripts")          # <repo>/Plugins/ops/skills/<card> -> <repo>/scripts
    cands.append(CARD_DIR.parent / "_dcu-toolkit-shared" / "scripts")  # 安装态
    for c in cands:
        if (c / "opbench.py").exists():
            return c
    raise SystemExit(
        "找不到 scripts/opbench.py。请设置 DCU_TOOLKIT_SHARED 指向共享层根目录，"
        "或从仓库内运行（<repo>/Plugins/ops/skills/op-flash-mla）。候选：%s"
        % [str(c) for c in cands]
    )
sys.path.insert(0, str(find_scripts_dir()))
from opbench import bench_fn, significant, floor_status, emit_metric, dump_json  # noqa: E402
from opverify import parse_yaml  # noqa: E402

import sys as _sys
from pathlib import Path as _Path
_SHARED = _Path(__file__).resolve().parents[1] / "_shared"
if str(_SHARED) not in _sys.path:
    _sys.path.insert(0, str(_SHARED))
try:
    from cardkit import (load_shape_for, compare, _compare,
                         _run_isolated, _run_isolated_impl)
except ImportError:  # 单卡拷贝（没有 skills/_shared/）兜底：卡必须仍能独立 bootstrap
    import os as _os
    from pathlib import Path as _P
    def load_shape_for(_f, arg=None):
        p = _P(_f).resolve().parent
        for q in (p,) + tuple(p.parents):
            sp = q / "scripts"
            if _os.path.isfile(str(sp / "opverify.py")):
                if str(sp) not in _sys.path: _sys.path.insert(0, str(sp))
                break
        from opverify import parse_yaml
        t = (p / arg) if (arg and (p / arg).is_file()) else (p / "shapes.yaml")
        d = parse_yaml(t.read_text(encoding="utf-8")); k = arg if arg in d else next(iter(d))
        n = dict(d[k]); n.setdefault("_name", k); return n
    def compare(a, b):
        import torch
        if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
            if len(a) != len(b): raise ValueError("输出份数不一致：%d vs %d" % (len(a), len(b)))
            ms = [compare(x, y) for x, y in zip(a, b)]
            return {"max_abs": max(m["max_abs"] for m in ms), "mean_abs": max(m["mean_abs"] for m in ms), "cosine": min(m["cosine"] for m in ms)}
        af, bf = a.float(), b.float(); d = (af - bf).abs(); den = af.norm() * bf.norm()
        return {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "cosine": float((af.flatten() @ bf.flatten()) / den) if den > 0 else 1.0}
    _compare = compare
    def _run_isolated_impl(fn, inputs, names):
        import torch
        cs = [t.clone() if torch.is_tensor(t) else t for t in inputs]
        out = fn(*cs)
        _cl = lambda v: v.clone() if torch.is_tensor(v) else (type(v)(_cl(x) for x in v) if isinstance(v, (tuple, list)) else v)
        return _cl(out), [n for n, b, a in zip(names, inputs, cs) if torch.is_tensor(b) and torch.is_tensor(a) and not torch.equal(b, a)]
    _run_isolated = _run_isolated_impl
def load_shape(arg=None):
    """本卡 shapes.yaml 的档位（实现见 `skills/_shared/cardkit.py`：原来 17 份拷贝）。"""
    return load_shape_for(__file__, arg)
def build_inputs(params, seed=0, device=None):
    import torch
    S = int(params.get("S", 128))
    H = int(params.get("H", 16))
    SKV = int(params.get("SKV", 65536))
    G = int(params.get("kv_group", 1))
    topk = int(params.get("topk", 2048))
    q_start = int(params.get("q_start_s_index", 4096))
    pad_pos = str(params.get("pad_position", "tail"))
    eff_ratio = float(params.get("effective_ratio", 1.0))
    pool = str(params.get("pool", "window"))
    if pad_pos not in ("tail", "head"):
        raise SystemExit("pad_position 只能是 tail 或 head，收到 %r" % pad_pos)
    if pool not in ("window", "full"):
        raise SystemExit("pool 只能是 window 或 full，收到 %r" % pool)
    if pool == "full" and SKV < topk:
        raise SystemExit(
            "pool=full 要求 SKV(%d) >= topk(%d)，否则无法从全池取满" % (SKV, topk))
    torch.manual_seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    d_qk, d_v, tail = dims_from_params(params)
    q = torch.randn((S, H, d_qk), dtype=torch.bfloat16, device=dev)
    kv = torch.randn((SKV, G, d_qk), dtype=torch.bfloat16, device=dev)
    idx = torch.full((S, G, topk), -1, dtype=torch.int32, device=dev)
    for t in range(S):
        n = SKV if pool == "full" else min(max(1, t + q_start), SKV)
        k = min(topk, n, max(1, int(round(topk * eff_ratio))))
        pick = torch.randperm(n, device=dev)[:k]
        for g in range(G):
            if pad_pos == "head":
                idx[t, g, topk - k:] = pick
            else:
                idx[t, g, :k] = pick
    eff = float((idx >= 0).float().mean().item())
    pool_extent = SKV if pool == "full" else min(SKV, S + q_start)
    pool_mb = pool_extent * d_qk * 2 / 2 ** 20
    touched_mb = S * topk * d_qk * 2 / 2 ** 20
    meta = {"S": S, "H": H, "SKV": SKV, "kv_group": G, "topk": topk,
            "d_qk": d_qk, "d_v": d_v, "tail_dim": tail,
            "q_start_s_index": q_start, "pad_position": pad_pos,
            "pool": pool, "pool_extent": pool_extent, "pool_mb": pool_mb,
            "touched_mb": touched_mb,
            "effective_ratio": eff, "device": str(dev)}
    if pool_mb < 64:
        meta["warning"] = (
            "池只有 %.1f MB（索引只可能指向这么多），几乎必然整份驻留 L2 ⇒ 跨实现比值"
            "系统性低估 tilelang；比站位请把 pool 改 full 或加大 q_start" % pool_mb)
    return q, kv, idx, meta
def ref_fp32_chunked(q, kv, idx, sm_scale=None, chunk=4, d_v=None):
    import torch
    d_qk = int(q.shape[-1])
    dv = int(d_v) if d_v is not None else min(DV, d_qk)
    sm_scale = (1.0 / math.sqrt(d_qk + (d_qk - dv))) if sm_scale is None else sm_scale
    S, H, _ = q.shape
    SKV, G, _ = kv.shape
    assert G == 1, "参考实现仅支持 kv_group=1"
    out = torch.empty((S, H, dv), dtype=torch.float32, device=q.device)
    kf = kv[:, 0, :].float()                                   # [SKV, d_qk]
    pad = torch.zeros((1, d_qk), dtype=torch.float32, device=q.device)
    kf_pad = torch.cat([kf, pad], dim=0)                       # 末行作 -1 的落点
    for s0 in range(0, S, chunk):
        s1 = min(S, s0 + chunk)
        ii = idx[s0:s1, 0, :].long()                           # [n, topk]
        valid = ii >= 0
        ii = torch.where(valid, ii, torch.full_like(ii, SKV))
        qf = q[s0:s1].float()                                  # [n, H, 576]
        score = torch.einsum("nhd,ntd->nht", qf, kf_pad[ii]) * sm_scale
        score = score.masked_fill(~valid.unsqueeze(1), float("-inf"))
        score = torch.nan_to_num(score, neginf=-1e30)
        prob = torch.softmax(score, dim=-1)
        out[s0:s1] = torch.einsum("nht,ntd->nhd", prob, kf_pad[ii][..., :dv])
    return out
def compare(a, b):
    """a/b 均为 [S,H,512]；返回误差指标（以 b 为参考）。"""
    import torch
    af = a.reshape(-1, a.shape[-1]).float()
    bf = b.reshape(-1, b.shape[-1]).float()
    d = (af - bf).abs()
    cos = torch.nn.functional.cosine_similarity(af.flatten(), bf.flatten(), dim=0).item()
    return {"max_abs": float(d.max().item()), "mean_abs": float(d.mean().item()), "cosine": float(cos)}
def _load_tilelang_module(root):
    p = Path(root) / "perf" / "sparse_mla" / "sparse_mla_fwd.py"
    if not p.exists():
        raise SystemExit("tilelang 变体路径不存在: %s（用 --tilelang-root 指定）" % p)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("op_sparse_mla_tilelang", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
_PREFETCH_CACHE = {}
def _load_prefetch_module(root):
    """把 `bench/prefetch.py` 的改写结果落到临时目录再当模块导入（同 root 只生成一次）。"""
    root = str(Path(root).resolve())
    if root in _PREFETCH_CACHE:
        return _PREFETCH_CACHE[root]
    import tempfile
    _pp = Path(__file__).resolve().parent / "bench" / "prefetch.py"
    _spec = importlib.util.spec_from_file_location("op_sparse_mla_prefetch_gen", _pp)
    _gen = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_gen)
    transform = _gen.transform
    src_path = Path(root) / "perf" / "sparse_mla" / "sparse_mla_fwd.py"
    if not src_path.exists():
        raise SystemExit("tilelang 变体路径不存在: %s（用 --tilelang-root 指定）" % src_path)
    new_src, n = transform(src_path.read_text(encoding="utf-8"))
    if not n:
        raise SystemExit("预取改写没匹配到任何主循环，厂商文件结构可能已变")
    if root not in sys.path:
        sys.path.insert(0, root)
    tmp = Path(tempfile.mkdtemp(prefix="sparse_mla_prefetch_")) / "sparse_mla_prefetch_fwd.py"
    tmp.write_text(new_src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("op_sparse_mla_tilelang_prefetch", tmp)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    _PREFETCH_CACHE[root] = m
    return m
def poison_output(shape, dtype, device):
    import torch
    z = torch.full(tuple(shape), float("nan"),
                   dtype=dtype if dtype.is_floating_point else torch.float32, device=device)
    del z
    torch.cuda.synchronize() if torch.cuda.is_available() else None
def run_isolated(run, q, kv, idx, poison=True, d_v=None):
    import torch
    qs, kvs, ixs = q.clone(), kv.clone(), idx.clone()
    if poison:
        poison_output((q.shape[0], q.shape[1], int(d_v) if d_v is not None else DV), q.dtype, q.device)
    out = run(qs, kvs, ixs)
    mutated = []
    if not torch.equal(qs, q):
        mutated.append("q")
    if not torch.equal(kvs, kv):
        mutated.append("kv")
    if not torch.equal(ixs, idx):
        mutated.append("indices")
    return out, mutated
_LOADED_MODULES = {}
def so_snapshot():
    """/proc/self/maps 里当前已映射的 .so 绝对路径。取不到返回 None（不是空集）。"""
    import os
    try:
        paths = set()
        with open("/proc/self/maps", "r") as f:
            for line in f:
                parts = line.split(None, 5)
                if len(parts) >= 6 and parts[5].startswith("/"):
                    p = parts[5].strip()
                    if ".so" in p:
                        paths.add(p)
        return paths
    except OSError:
        return None
def _kernel_libpath(kernel):
    """从一个 tilelang JITKernel 上取出它实际加载的 .so（取不到返回 None）。"""
    import os
    for holder in (kernel, getattr(kernel, "adapter", None)):
        if holder is None:
            continue
        for attr in ("libpath", "lib_path", "so_path"):
            v = getattr(holder, attr, None)
            if isinstance(v, str) and v and os.path.isfile(v):
                return v
    return None
def runtime_artifacts(name, maps_before=None):
    import os
    m = _LOADED_MODULES.get(name)
    src = getattr(m, "__file__", None) if m is not None else None
    libs = []
    if m is not None:
        for attr in dir(m):
            obj = getattr(m, attr, None)
            cache = getattr(obj, "_kernel_cache", None)
            if isinstance(cache, dict):
                for k in cache.values():
                    p = _kernel_libpath(k)
                    if p:
                        libs.append(p)
    out = {"source": [src] if src else [], "loaded": sorted(set(libs))}
    if out["loaded"]:
        out["loaded_from"] = "tilelang JITImpl._kernel_cache[].adapter.libpath"
        return out
    if maps_before is not None:
        after = so_snapshot()
        if after is not None:
            cache_dirs = [d for d in (os.environ.get("TILELANG_CACHE_DIR"),
                                      os.path.expanduser("~/.tilelang")) if d]
            new = [p for p in (after - maps_before)
                   if any(p.startswith(d) for d in cache_dirs) and p.endswith(".so")]
            if new:
                out["loaded"] = sorted(new)
                out["loaded_from"] = "/proc/self/maps 增量（限于 tilelang 缓存目录）"
                return out
    out["loaded_note"] = "运行时没取到加载产物路径；不许事后猜，manifest 会因缺 role=loaded 被拒"
    return out
def get_runner(name, tilelang_root=None, d_v=None, sm_scale=None):
    dv = int(d_v) if d_v is not None else DV
    scale = SM_SCALE if sm_scale is None else float(sm_scale)
    if name == "tilelang":
        root = tilelang_root or os.environ.get("TILELANG_HYGON_ROOT")
        if not root:
            raise RuntimeError("未指定 tilelang 根目录（--tilelang-root 或 TILELANG_HYGON_ROOT）")
        m = _load_tilelang_module(root)
        _LOADED_MODULES[name] = m
        def run(q, kv, idx):
            out = m.tilelang_sparse_fwd(q, kv, idx, scale, d_v=dv)
            return out.reshape(q.shape[0], q.shape[1], dv)
        return run
    if name == "tilelang-prefetch":
        root = tilelang_root or os.environ.get("TILELANG_HYGON_ROOT")
        if not root:
            raise RuntimeError("未指定 tilelang 根目录（--tilelang-root 或 TILELANG_HYGON_ROOT）")
        m = _load_prefetch_module(root)
        _LOADED_MODULES[name] = m
        def run(q, kv, idx):
            out = m.tilelang_sparse_fwd(q, kv, idx, scale, d_v=dv)
            return out.reshape(q.shape[0], q.shape[1], dv)
        return run
    if name == "flash_mla":
        import flash_mla
        def run(q, kv, idx):
            res = flash_mla.flash_mla_sparse_fwd(q, kv, idx, scale, d_v=dv)
            return res[0] if isinstance(res, (tuple, list)) else res
        return run
    if name == "hip-glm-maxn32":
        import ctypes
        import torch
        so = CARD_DIR / "dev" / "libsparse_mla_hip_glm_maxn32.so"
        if not so.exists():
            raise RuntimeError("未找到 %s（先 aicc 编译 dev/sparse_mla_hip_glm_maxn32.hip）" % so)
        lib = ctypes.CDLL(str(so))
        lib.hip_sparse_mla_fwd.restype = None
        lib.hip_sparse_mla_fwd.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
        def _run_maxn(q, kv, idx):
            S, H, d_qk = q.shape
            topk = idx.shape[-1]
            if not (H == 64 and d_qk == 512 and dv == 512 and topk == 2048):
                raise SystemExit(
                    "hip-glm-maxn32 只支持 H=64/d_qk=512/d_v=512/topk=2048"
                    "（收到 H=%d d_qk=%d d_v=%d topk=%d）" % (H, d_qk, dv, topk))
            out = torch.empty((S, H, dv), dtype=q.dtype, device=q.device)
            lib.hip_sparse_mla_fwd(
                q.data_ptr(), kv.data_ptr(), idx.data_ptr(), out.data_ptr(),
                S, int(kv.shape[0]), ctypes.c_float(scale),
                ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
            return out
        return _run_maxn
    if name == "hip-glm":
        import ctypes
        import torch
        so = CARD_DIR / "dev" / "libsparse_mla_hip_glm.so"
        if not so.exists():
            raise RuntimeError("未找到 %s（先 aicc 编译 dev/sparse_mla_hip_glm.hip）" % so)
        lib = ctypes.CDLL(str(so))
        lib.hip_sparse_mla_fwd.restype = None
        lib.hip_sparse_mla_fwd.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
        def run(q, kv, idx):
            S, H, d_qk = q.shape
            topk = idx.shape[-1]
            if not (H == 64 and d_qk == 512 and dv == 512 and topk == 2048):
                raise SystemExit(
                    "hip-glm 变体当前只支持 H=64/d_qk=512/d_v=512/topk=2048"
                    "（收到 H=%d d_qk=%d d_v=%d topk=%d）" % (H, d_qk, dv, topk))
            out = torch.empty((S, H, dv), dtype=q.dtype, device=q.device)
            stream = torch.cuda.current_stream().cuda_stream
            lib.hip_sparse_mla_fwd(
                q.data_ptr(), kv.data_ptr(), idx.data_ptr(), out.data_ptr(),
                S, int(kv.shape[0]), ctypes.c_float(scale),
                ctypes.c_void_p(stream))
            return out
        return run
    if name in ("fp8-bh64", "fp8-bh64-qonly"):
        root = os.environ.get("FLASHMLA_FP8_ROOT", "/workspace/fp8_mla/flashmla-fp8")
        if not Path(root).is_dir():
            raise RuntimeError("未找到 fp8 树：%s（设 FLASHMLA_FP8_ROOT）" % root)
        bench_dir = os.environ.get("FP8_BENCH_DIR", "/workspace/fp8_mla/bench")
        for _p in (root, bench_dir):
            if _p not in sys.path:
                sys.path.insert(0, _p)
        import fused_quant  # /workspace/fp8_mla/bench/fused_quant.py
        import importlib.util as _ilu
        import glob as _glob
        cand = sorted(_glob.glob(str(Path(root) / "flash_mla" / "cuda*.so")))
        if not cand:
            raise RuntimeError("树里找不到 cuda 扩展：%s/flash_mla/cuda*.so（先编译）" % root)
        _spec = _ilu.spec_from_file_location("cuda", cand[0])  # .so 导出的就是 PyInit_cuda
        fc = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(fc)
        if not hasattr(fc, "sparse_prefill_fwd_fp8"):
            raise RuntimeError("%s 里没有 sparse_prefill_fwd_fp8（树没编到这一版？）" % cand[0])
        qquant_in_timed = name == "fp8-bh64"
        state = {}
        def run(q, kv, idx):
            S, H, d_qk = q.shape
            topk = idx.shape[-1]
            if not (d_qk == 512 and dv == 512):
                raise SystemExit("fp8-bh64 只支持 d_qk=d_v=512（收到 %d/%d）" % (d_qk, dv))
            if H > 64:
                raise SystemExit("fp8-bh64 的 B_H=64，H>64 需先扩实例（收到 H=%d）" % H)
            key = (S, H, int(kv.shape[0]), topk, q.dtype, q.data_ptr(), kv.data_ptr())
            if key not in state:
                kvf, kvs = fused_quant.quant_per_row(kv.reshape(-1, d_qk), 8)
                state.clear()
                state[key] = (kvf, kvs.reshape(-1))
            kvf, kvs = state[key]
            def _call(qf, qs):
                return fc.sparse_prefill_fwd_fp8(qf, qs, kvf, kvs, kv, idx, scale, dv, None)
            def _quant_q():
                qf, qs = fused_quant.quant_per_row(q.reshape(-1, d_qk), 8)
                return qf.reshape(S, H, d_qk), qs.reshape(S, H)
            if qquant_in_timed:
                def timed():
                    qf, qs = _quant_q()
                    return _call(qf, qs)
                return timed()
            qk = ("q", key)
            if qk not in state:
                state[qk] = _quant_q()
            qf, qs = state[qk]
            return _call(qf, qs)
        return run
    raise SystemExit(
        "未知变体: %s（可选 tilelang / tilelang-prefetch / flash_mla / hip-glm / "
        "fp8-bh64 / fp8-bh64-qonly）" % name)
def tilelang_split_runner(tilelang_root, num_split, num_split_tail=0, d_v=None, tail_dim=None, sm_scale=None):
    import torch
    dv = int(d_v) if d_v is not None else DV
    tail = int(tail_dim) if tail_dim is not None else TAIL
    scale = SM_SCALE if sm_scale is None else float(sm_scale)
    m = _load_tilelang_module(tilelang_root)
    cache = {}
    def run(q, kv, idx):
        S, H, _ = q.shape
        topk = idx.shape[-1]
        key = (H, topk)
        if key not in cache:
            kernel = m._get_sparse_mla_fwd_kernel(
                H, dv, tail, topk, int(kv.shape[1]), scale,
                32, 256, 0, num_split, num_split_tail, 1, "bfloat16")
            cache[key] = kernel
        kernel = cache[key]
        out = torch.empty((1, S, H, dv), dtype=q.dtype, device=q.device)
        glse = torch.empty((1, S, num_split, H), dtype=torch.float16, device=q.device)
        partial = torch.empty((1, S, num_split, H, dv), dtype=torch.float16, device=q.device)
        kernel(q.unsqueeze(0), kv.unsqueeze(0), idx.unsqueeze(0), glse, partial, out)
        return out.reshape(S, H, dv)
    return run
def reference(q, kv, idx, params, chunk=4):
    """高精度 oracle：fp32 分块，d_v 与 sm_scale 都从档位参数推。"""
    _d_qk, d_v, _tail = dims_from_params(params)
    return ref_fp32_chunked(q, kv, idx, sm_scale=sm_scale_for(params), chunk=chunk, d_v=d_v)
def runner_kwargs(params):
    """get_runner 需要的形状参数（宽度换了 sm_scale 就换，别在测试里另算一份）。"""
    _d_qk, d_v, _tail = dims_from_params(params)
    return {"d_v": d_v, "sm_scale": sm_scale_for(params)}
def split_runner(tilelang_root, params, num_split):
    """split_invariance 探针：强制 num_split 直调内核。"""
    _d_qk, d_v, tail = dims_from_params(params)
    return tilelang_split_runner(tilelang_root, num_split=num_split, d_v=d_v,
                                 tail_dim=tail, sm_scale=sm_scale_for(params))
def permute_valid(idx, seed=1234):
    """乱序每一行的有效索引（`-1` 槽位保持不动）。"""
    import torch
    g = torch.Generator(device=idx.device)
    g.manual_seed(seed)
    out = idx.clone()
    S, G, _topk = idx.shape
    for s in range(S):
        for gg in range(G):
            v = idx[s, gg][idx[s, gg] >= 0]
            if v.numel() <= 1:
                continue
            perm = torch.randperm(v.numel(), device=idx.device, generator=g)
            out[s, gg, : v.numel()] = v[perm]
    return out
def head_layout(idx):
    """把每一行的有效索引整体挪到队尾（无效槽位变前缀），有效集合与顺序不变。"""
    import torch
    S, G, topk = idx.shape
    out = torch.full_like(idx, -1)
    for s in range(S):
        for g in range(G):
            v = idx[s, g][idx[s, g] >= 0]
            if v.numel():
                out[s, g, topk - v.numel():] = v
    return out
def make_report(op, variant, shape, stats, meta, extra=None):
    rep = {
        "op": op, "variant": variant, "shape": shape,
        "caliber": stats.get("caliber"),
        "metrics": {
            "median_ms": stats.get("median_ms"),
            "mad_ms": stats.get("mad_ms"),
            "min_ms": stats.get("min_ms"),
            "max_ms": stats.get("max_ms"),
            "repeats": stats.get("n"),
        },
        "params": {k: v for k, v in meta.items() if k != "device"},
    }
    if extra:
        rep.update(extra)
    return rep
def _probe_clock():
    import subprocess
    out = {}
    try:
        import re
        import subprocess
        r = subprocess.run(["hy-smi", "-c"], capture_output=True, text=True, timeout=5)
        txt = r.stdout or ""
        sclk = [int(m) for m in re.findall(r"sclk clock level:[^(]*\((\d+)\s*Mhz", txt, re.I)]
        mclk = [int(m) for m in re.findall(r"mclk clock level:[^(]*\((\d+)\s*Mhz", txt, re.I)]
        if sclk:
            out["sclk_mhz_per_card"] = sclk
            out["sclk_source"] = "hy-smi -c 逐卡运行档位（未锁频，采集时刻）"
            try:
                import torch
                dev = torch.cuda.current_device() if torch.cuda.is_available() else 0
            except Exception:  # noqa: BLE001
                dev = 0
            out["sclk_device_index"] = dev
            out["sclk_mhz"] = sclk[dev] if dev < len(sclk) else None
            if out["sclk_mhz"] is None:
                out["sclk_unavailable"] = "device %d 超出逐卡列表长度 %d" % (dev, len(sclk))
            if len(set(sclk)) > 1:
                out["sclk_spread"] = {"min": min(sclk), "max": max(sclk),
                                      "note": "卡间档位不一致，跨卡比较只能用比值"}
        if mclk:
            out["mclk_mhz"] = max(mclk)
        if not sclk:
            out["sclk_unavailable"] = "hy-smi -c 输出里没有 sclk 行"
    except Exception as e:  # noqa: BLE001
        out["sclk_unavailable"] = "%s: %s" % (type(e).__name__, e)
    try:
        import torch
        if torch.cuda.is_available():
            out["cu_count"] = torch.cuda.get_device_properties(0).multi_processor_count
    except Exception as e:  # noqa: BLE001
        out["cu_count_unavailable"] = str(e)
    return out
def env_fingerprint():
    import platform
    fp = {"torch": None, "python": platform.python_version(), "device": "cpu"}
    try:
        import torch
        fp["torch"] = torch.__version__
        if torch.cuda.is_available():
            fp["device"] = torch.cuda.get_device_name(0)
            fp["gfx"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "unavailable")
    except Exception as e:  # noqa: BLE001
        fp["device_error"] = str(e)
    for k, cmd in (("dtk", "hipconfig --version 2>/dev/null"),
                   ("rocminfo_gfx", "rocminfo 2>/dev/null | grep -m1 gcnArchName")):
        try:
            import subprocess
            v = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                               timeout=5).stdout.strip()
            fp[k] = v or "unavailable"
        except Exception as e:  # noqa: BLE001
            fp[k] = "unavailable(%s)" % type(e).__name__
    fp.update(_probe_clock())
    return fp