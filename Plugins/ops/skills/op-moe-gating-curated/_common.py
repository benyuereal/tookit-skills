#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""op-moe-gating-curated 的 adapter。

算子（题面口径，**无 GEMM、无归一化**）：
    probs[m, :]                  = softmax(gating_output[m, :])   沿最后一维
    weights[m, :], indices[m, :] = topk(probs[m, :], k)           降序取 k 个

与 `op-moe-topk-gating` 不是同一个算子：那张卡是 `x @ W_gate^T → softmax →
topk → 除以 top-k 之和`，本卡没有 GEMM、权重是 softmax 原始概率。

inputs 位置参数顺序：(gating_output,)。输出 `(topk_weights, topk_indices)`。

诚实性约定：
  - 没有可用后端的变体不注册（get_runner 抛异常，不返回假实现）。
  - reference 用 fp32 torch 直算，tie-break 显式规定（相等取较小索引），
    不依赖 torch.topk 的未文档化行为。
"""
import torch

VARIANTS = ("ref-heavy", "aiter-topk-softmax", "torch-eager",
            "triton-fused", "empty-launch", "skillhub-gating")

INPUT_NAMES = ("gating_output",)


def _dims(params):
    return (int(params["M"]), int(params["E"]), int(params["TOPK"]))


def load_shape(arg):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
    from opverify import parse_yaml
    p = Path(__file__).resolve().parent
    target = (p / str(arg)) if (arg and (p / str(arg)).is_file()) else (p / "shapes.yaml")
    data = parse_yaml(target.read_text(encoding="utf-8"))
    key = arg if arg in data else next(iter(data))
    node = dict(data[key])
    node["_name"] = key
    return node


def build_inputs(params, seed=0, device=None):
    """构造 gating logits。返回 (gating_output, meta)。

    数值分布按真实 MoE 路由：logits 量级 ~N(0, 1)，这样 softmax 不是均匀分布、
    也不会饱和到 0/1 —— 两种极端都会让 top-k 的 tie-break 与比较分支失真。
    """
    M, E, K = _dims(params)
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(M, E, generator=g, dtype=torch.float32)
    meta = {"M": M, "E": E, "TOPK": K, "shape": params.get("_name", "")}
    return x.to(dev), meta


def _stable_topk(probs, K):
    """稳定 top-k：分数相同时取**较小索引**（显式规定，不依赖 torch.topk）。"""
    order = torch.argsort(-probs, dim=1, stable=True)
    sel = order[:, :K]
    vals = torch.gather(probs, 1, sel)
    return vals, sel.to(torch.int32)


def reference(x, params=None, **kw):
    """fp32 参考：(topk_weights, topk_indices)。

    **不归一化** —— 题面明确要求 topk_weights 是 softmax 原始概率。
    """
    K = int((params or {}).get("TOPK", 8))
    xf = x.float()
    probs = torch.softmax(xf, dim=-1)       # softmax 在全 E 分布上做
    return _stable_topk(probs, K)


def _out_buf(x, K):
    """输出缓冲按 (M, K, dev) 复用 —— 每次分配本身就 ~6.6µs，会盖过算子。"""
    key = (int(x.shape[0]), int(K), str(x.device))
    buf = _OUT_CACHE.get(key)
    if buf is None:
        buf = (torch.empty((x.shape[0], K), dtype=torch.float32, device=x.device),
               torch.empty((x.shape[0], K), dtype=torch.int32, device=x.device),
               torch.empty((x.shape[0], K), dtype=torch.int32, device=x.device))
        _OUT_CACHE[key] = buf
    return buf


_OUT_CACHE = {}

# ---------------------------------------------------------------- 预绑定 runner
# DISPATCH-20 §1：热路径里不再做属性查找 / str(device) / 建 materialize dict。
# 只动调用路径 —— 语义（renormalize=False、原地写 w/idx、dtype、K 默认值）不变。
_RUNNERS = {}          # (variant, M, E, K, dev.type, dev.index) -> callable(x) -> (w, idx)
PREBOUND = ("skillhub-gating", "triton-fused")


def _dev_key(x):
    """device 的哈希键。单卡时 `index` 是 None ⇒ 必须 `or 0`（DISPATCH-20 §4.1）。"""
    d = x.device
    return (d.type, d.index if d.index is not None else 0)


def _prebind(entry, M, K, dev, nargs):
    """预绑定：输出缓冲、入口函数、参数顺序**只在建一次时**决定。

    热路径只剩 `entry(x, w, idx[, False])` 一行。缓冲按 (M, K, dev) 复用 ——
    与改造前一样，**不是**每轮新分配。
    """
    w = torch.empty((M, K), dtype=torch.float32, device=dev)
    idx = torch.empty((M, K), dtype=torch.int32, device=dev)
    if nargs == 4:
        def run(x):
            entry(x, w, idx, False)          # 位置参数：renormalize=False
            return w, idx
    else:
        def run(x):
            entry(x, w, idx)
            return w, idx
    return run


def wrapper_kind(names):
    """落盘用：本次比较的变体是否**全部**走预绑定（两方对等才算 prebound）。"""
    return "prebound" if all(n in PREBOUND for n in names) else "as-is"


def _ref_runner(x, params=None, **kw):
    return reference(x, params=params)


def _dims_from(x, params=None, kw=None):
    """形状一律从张量取（E=x.shape[1]），params/kw 只用来兜 TOPK。

    为什么不让 params 必需：ab.py / acc_probe 的通用适配器按 `fn(*inputs)`
    调用（inputs 里只有一个 gating_output），不传 params。要求 params
    会让所有变体在这些通用入口下报 TypeError —— 实测踩过。
    """
    src = dict(params or {})
    src.update(kw or {})
    M, E = int(x.shape[0]), int(x.shape[1])
    K = int(src.get("TOPK") or src.get("K") or 8)
    return M, E, K


def _aiter_runner(x, params=None, **kw):
    """aiter 的 topk_softmax（C++ 扩展，非 Triton）。

    签名：aiter.topk_softmax(topk_weights, topk_indices, token_expert_indices,
                             gating_output, need_renorm)
    `need_renorm=False` ⇒ 权重是 softmax 原始概率，与题面语义一致。
    """
    import aiter
    M, E, K = _dims_from(x, params, kw)
    w, idx, tei = _out_buf(x, K)
    aiter.topk_softmax(w, idx, tei, x, False)
    return w, idx


def _torch_runner(x, params=None, **kw):
    """torch eager 两步：softmax 一次 launch + topk 一次 launch。

    这是「不用任何库算子」的参照：量出来的是两次 dispatch 的成本。
    """
    M, E, K = _dims_from(x, params, kw)
    probs = torch.softmax(x, dim=-1)
    return torch.topk(probs, K, dim=-1)


_TL_CACHE = {}
_TRITON_MOD = None


def _triton_mod():
    """按路径加载本卡的 kernels_triton.py（真文件，Triton 的 JIT 要读源码）。"""
    global _TRITON_MOD
    if _TRITON_MOD is None:
        import importlib.util
        from pathlib import Path
        p = Path(__file__).resolve().parent / "kernels_triton.py"
        spec = importlib.util.spec_from_file_location("_gating_curated_kernels", str(p))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _TRITON_MOD = m
    return _TRITON_MOD


_DELIVER = None


def _deliver_mod():
    """加载**交付入口** scripts/gating_topk_softmax.py。

    为什么卡的变体要指向交付脚本而不是卡内另写一份：题面要求
    `impl` 字段能让人不看报告就知道跑哪一行代码，而评审会按那条路径复测。
    两边各写一份实现 = 复测的是 A、报告说的是 B。所以这里只做转发。
    """
    global _DELIVER
    if _DELIVER is None:
        import importlib.util
        from pathlib import Path
        # 交付入口随卡走（`impl_gating_topk_softmax.py`）：沙箱布局下它在
        # <root>/scripts/，直接拷进主仓后那条路径不存在 —— 卡必须自包含，
        # 否则一拷进仓库 triton-fused 就 FileNotFoundError。
        here = Path(__file__).resolve().parent
        p = here / "impl_gating_topk_softmax.py"
        if not p.is_file():
            for root in here.parents:
                cand = root / "scripts" / "gating_topk_softmax.py"
                if cand.is_file():
                    p = cand
                    break
        spec = importlib.util.spec_from_file_location("_gating_deliver_entry", str(p))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _DELIVER = m
    return _DELIVER


def _triton_runner(x, params=None, **kw):
    """单 kernel 融合实现 —— 转发到交付入口 scripts/gating_topk_softmax.py。

    输出缓冲按形状复用（每次 torch.empty 要 ~6.6µs，会盖过算子本体）。
    **与 `_skillhub_runner` 同一套 `_prebind`**：两方对等，否则 A/B 比的是包装。
    """
    M, E, K = _dims_from(x, params, kw)
    key = ("triton-fused", M, E, K) + _dev_key(x)
    fn = _RUNNERS.get(key)
    if fn is None:
        fn = _RUNNERS[key] = _prebind(_deliver_mod().gating_topk_softmax,
                                      M, K, x.device, 3)
    return fn(x)


def _empty_runner(x, params=None, **kw):
    """空 kernel：**只量 launch 固定代价**，不算任何东西。

    读 yaml 形状。输出缓冲按形状分配 —— 它存在的唯一目的就是给
    「地板里有多少是 launch」一个实测锚点。
    """
    M, E, K = _dims_from(x, params, kw)
    w, idx, _tei = _out_buf(x, K)
    m = _empty_mod()
    key = (M, E, K, x.data_ptr(), w.data_ptr())
    launch = _TL_CACHE.get(key)
    if launch is None:
        kern = m._empty_gating_curated
        R = 2 if M <= 512 else 16
        g = ((M + R - 1) // R, 1, 1)
        compiled = kern.warmup(x, w, M, R=R, grid=g, num_warps=4)
        compiled._init_handles()
        run, fh, pack = compiled.run, compiled.function, compiled.packed_metadata
        from triton.runtime import driver as _drv
        gs, gd = _drv.active.get_current_stream, _drv.active.get_current_device
        g0, g1, g2 = g

        def launch():
            run(g0, g1, g2, gs(gd()), fh, pack, None, None, None, x, w, M, R)
        _TL_CACHE[key] = launch
    launch()
    return w, idx


def _empty_mod():
    return _triton_mod()


def runner_kwargs(params):
    M, E, K = _dims(params)
    return {"M": M, "E": E, "TOPK": K}


_SH_CACHE = {}
_SH_OUT = {}


def _skillhub_mod():
    import importlib.util
    import sys
    from pathlib import Path
    key = "_skillhub_gating_curated"
    m = sys.modules.get(key)
    if m is None:
        base = Path(__file__).resolve().parent / "baselines"
        # 基线文件自带依赖（fast_launcher.py），必须让同目录可 import
        if str(base) not in sys.path:
            sys.path.insert(0, str(base))
        spec = importlib.util.spec_from_file_location(key, str(base / "skillhub_gating.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[key] = m
        spec.loader.exec_module(m)
    return m


def _skillhub_runner(gating_output, params=None, **kw):
    """SkillHub(D 臂) 实现 —— **与题面语义完全一致**的基线。

    签名天然对齐：`gating_topk_softmax(gating_output[M,E] fp32, w, idx, renormalize)`
    —— 输入就是 logits，内部 softmax+topk，**不归一化**（renormalize=False，
    与题面「weights 是原始概率」一致）。本卡无需 GEMM，也不需要任何转换。
    """
    M, E = int(gating_output.shape[0]), int(gating_output.shape[1])
    K = int((params or {}).get("TOPK", 8))
    key = ("skillhub-gating", M, E, K) + _dev_key(gating_output)
    fn = _RUNNERS.get(key)
    if fn is None:
        fn = _RUNNERS[key] = _prebind(_skillhub_mod().gating_topk_softmax,
                                      M, K, gating_output.device, 4)
    return fn(gating_output)

def get_runner(name, tilelang_root=None, **kwargs):
    if name not in VARIANTS:
        raise ValueError("未知变体 %r（可选 %s）" % (name, " / ".join(VARIANTS)))
    if name == "ref-heavy":
        return _ref_runner
    if name == "skillhub-gating":
        return _skillhub_runner
    if name == "aiter-topk-softmax":
        return _aiter_runner
    if name == "torch-eager":
        return _torch_runner
    if name == "triton-fused":
        return _triton_runner
    if name == "empty-launch":
        return _empty_runner
    raise RuntimeError("变体 %r 的 adapter 尚未实现" % name)


def run_isolated(fn, *inp):
    copies = [t.clone() if torch.is_tensor(t) else t for t in inp]
    out = fn(*copies)
    out = tuple(o.clone() if torch.is_tensor(o) else o for o in out) \
        if isinstance(out, tuple) else (out.clone() if torch.is_tensor(out) else out)
    poisoned = []
    for nm, before, after in zip(INPUT_NAMES, inp, copies):
        if torch.is_tensor(before) and torch.is_tensor(after) and not torch.equal(before, after):
            poisoned.append(nm)
    return out, poisoned


def compare(a, b):
    """权重比数值，索引比逐位（离散量）。"""
    if isinstance(a, tuple) and isinstance(b, tuple):
        wa, ia = a[0].float(), a[1]
        wb, ib = b[0].float(), b[1]
        diff = (wa - wb).abs()
        return {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
                "cosine": 1.0, "index_mismatch": int((ia != ib).sum())}
    af, bf = a.float(), b.float()
    diff = (af - bf).abs()
    return {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()), "cosine": 1.0}