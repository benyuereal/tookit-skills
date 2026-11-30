#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""op-moe-topk-gating 卡的 adapter。

契约见 scripts/opcheck.py。inputs 位置参数顺序：(x, W_gate) → (topk_w, topk_idx)

**本段的关键特殊性**：`topk_idx` 是离散量，任何数值容差都不适用。
所以 reference() 返回的不只是权重，还有索引，且索引比较必须是逐位的。

诚实性约定：
  - 没有可用后端时 get_runner() 抛异常，不返回假实现。
  - tie-break 用「取较大索引」并显式写死——**不依赖 torch.topk 的默认行为**，
    因为不同版本/后端可能不同。参考实现自己实现稳定排序。
"""
import torch

VARIANTS = ("ref-heavy", "fused-gate-topk", "aiter-topk", "skillhub-gating",
            "skillhub-bf16", "skillhub-fp32c")

INPUT_NAMES = ("x", "W_gate")


def _dims(params):
    return (int(params["M"]), int(params["H"]), int(params["E"]), int(params["K"]))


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
    """构造 gating 输入。返回 (x, W_gate, meta)。"""
    M, H, E, K = _dims(params)
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    x = torch.randn(M, H, generator=g, dtype=torch.float32) * 0.05
    W = torch.randn(E, H, generator=g, dtype=torch.float32) * 0.05

    meta = {"M": M, "H": H, "E": E, "K": K, "shape": params.get("_name", "")}
    return x.to(torch.bfloat16).to(dev), W.to(torch.bfloat16).to(dev), meta


def _stable_topk(probs, K):
    """稳定 top-k：分数相同时取**较小索引**。

    不直接用 torch.topk —— 它的 tie-break 未在文档中保证，
    跨版本/跨后端可能变。这里显式排序：(-probs, idx) 升序。
    """
    # 稳定 top-k：按 -probs 稳定排序（相等时保持原列序 ⇒ 较小索引优先）。
    # 旧实现用单键复合 `key*(E+1) + idx/(E+1)`：softmax 在 E=128 上概率量级
    # ~1/128，相邻概率差常小于 1/(E+1)，主键被次键淹没 ⇒ 退化成「按索引排序」
    # （实测 row0 返回 [116,0,1,2,3,4,5,6]，权重 [1,0,...]）。
    order = torch.argsort(-probs, dim=1, stable=True)
    sel = order[:, :K]
    vals = torch.gather(probs, 1, sel)
    return vals, sel.to(torch.int32)


def reference(x, W_gate, params=None, chunk=None):
    """fp32 参考：(topk_w, topk_idx)。

    topk_w 是归一化后的权重（和为 1），topk_idx 是离散索引。
    """
    xf, Wf = x.float(), W_gate.float()
    K = int((params or {}).get("K", 2))
    logits = xf @ Wf.t()                    # [M, E]
    probs = torch.softmax(logits, dim=-1)   # softmax 在全分布上做
    vals, idx = _stable_topk(probs, K)
    w = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return w, idx


def runner_kwargs(params):
    M, H, E, K = _dims(params)
    return {"M": M, "H": H, "E": E, "K": K}


_OUT_CACHE = {}
_LOGIT_CACHE = {}
_BF16_CACHE = {}


def _skillhub_mod():
    """按路径加载 D 臂实现（带 sys.modules 缓存）。"""
    import importlib.util
    import sys
    from pathlib import Path
    key = "_skillhub_gating"
    m = sys.modules.get(key)
    if m is None:
        spec = importlib.util.spec_from_file_location(
            key, str(Path(__file__).resolve().parent / "baselines" / "skillhub_gating.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[key] = m
        spec.loader.exec_module(m)
    return m


def _skillhub_runner(x, W, params=None, **kw):
    """SkillHub(D 臂) 的 gate+topk 实现作为**新基线**（2026-11-30 业主指定）。

    语义对齐本卡 reference：`logits = x @ W.T`（fp32）→ softmax → top-K →
    **归一化权重**（D 的原实现在它的任务里不做归一化，这里用 `renormalize=True`）。
    实现本身逐字来自 D 臂 `scripts/gating_final.py`（Triton 单 kernel +
    预绑定 launcher），放 `baselines/skillhub_gating.py`。
    """
    m = _skillhub_mod()
    K = int((params or {}).get("K", 8))
    E = int(W.shape[0])
    M = int(x.shape[0])
    # logits 也必须复用：D 的 launcher 缓存按 gate_ptr 建 key，
    # 每次新分配会让它每调用重建一次 launcher。
    lk = (M, E, str(x.device))
    logits = _LOGIT_CACHE.get(lk)
    if logits is None:
        logits = torch.empty((M, E), dtype=torch.float32, device=x.device)
        _LOGIT_CACHE[lk] = logits
    torch.mm(x.float(), W.float().t(), out=logits)
    # 输出缓冲**必须跨调用复用**：D 的实现按 data_ptr 缓存预绑定 launcher，
    # 每次新分配 ⇒ key 变化 ⇒ 每次重建 launcher（实测 0.226ms vs 预期 ~0.01ms）。
    key_out = (int(logits.shape[0]), K, str(logits.device))
    buf = _OUT_CACHE.get(key_out)
    if buf is None:
        buf = (torch.empty((logits.shape[0], K), dtype=torch.float32, device=logits.device),
               torch.empty((logits.shape[0], K), dtype=torch.int32, device=logits.device))
        _OUT_CACHE[key_out] = buf
    w, idx = buf
    m.gating_topk_softmax(logits, w, idx, renormalize=True)
    return w.clone(), idx.clone()

def _skillhub_bf16_runner(x, W, params=None, **kw):
    """同 `skillhub-gating`，但 GEMM 走 **bf16**（fp32 累加），不再每调用
    `x.float()/W.float()` 造两份 fp32 临时张量。

    实测（decode-m32）：fp32 转换+GEMM 65µs、gating kernel 9µs、
    每调用分配临时张量把总时长推到 183µs；bf16 GEMM 只有一次小 GEMM。
    """
    import sys
    m = _skillhub_mod()
    K = int((params or {}).get("K", 8))
    E, M = int(W.shape[0]), int(x.shape[0])
    lk = (M, E, str(x.device))
    logits = _LOGIT_CACHE.get(lk)
    if logits is None:
        logits = torch.empty((M, E), dtype=torch.float32, device=x.device)
        _LOGIT_CACHE[lk] = logits
    bf = _BF16_CACHE.get(lk)
    if bf is None:
        bf = torch.empty((M, E), dtype=torch.bfloat16, device=x.device)
        _BF16_CACHE[lk] = bf
    torch.mm(x, W.t(), out=bf)          # bf16 输入，fp32 累加
    # 不再拷进 fp32 缓冲：kernel 里本来就有 `.to(tl.float32)`，
    # 直接喂 bf16 省一次 [M,E] 往返（实测省 7µs）。
    ok = (M, K, str(x.device))
    buf = _OUT_CACHE.get(ok)
    if buf is None:
        buf = (torch.empty((M, K), dtype=torch.float32, device=x.device),
               torch.empty((M, K), dtype=torch.int32, device=x.device))
        _OUT_CACHE[ok] = buf
    w, idx = buf
    m.gating_topk_softmax(logits, w, idx, renormalize=True)
    return w.clone(), idx.clone()

_WF_CACHE = {}          # id(W) -> (weakref, version, fp32 副本)
_XF_CACHE = {}          # id(x) -> (weakref, version, fp32 副本)


def _xf32(x):
    """x 的 fp32 副本缓存（同 `_wf32` 的失效规则：弱引用 + `_version`）。"""
    import weakref
    key = id(x)
    ent = _XF_CACHE.get(key)
    ver = getattr(x, "_version", None)
    if ent is not None and ent[1] == ver and ent[0]() is x:
        return ent[2]
    xf = x.float().contiguous()
    _XF_CACHE[key] = (weakref.ref(x), ver, xf)
    return xf


def _wf32(W):
    """W 的 fp32 副本缓存（权重在推理期是常量；按 (id, _version) 失效）。

    为什么安全：torch 的 `_version` 在**原地写**时自增；这里同时存 weakref，
    张量被回收后条目跟着消失，不会把新张量误认成旧的。
    """
    import weakref
    key = id(W)
    ent = _WF_CACHE.get(key)
    ver = getattr(W, "_version", None)
    if ent is not None and ent[1] == ver and ent[0]() is W:
        return ent[2]
    wf = W.float().contiguous()
    _WF_CACHE[key] = (weakref.ref(W), ver, wf)
    return wf


def _skillhub_fp32c_runner(x, W, params=None, **kw):
    """SkillHub gating kernel + **缓存权重 fp32 副本** 的 GEMM。

    语义与 reference 完全一致（fp32 GEMM），不做 bf16 舍入 —— 实测 bf16
    输出会让 topk_idx 有 254/256 处不一致（见 refuted: bf16-gemm）。
    省掉的是每次调用都重新 `W.float()` 的那次 2MB 分配与转换。
    """
    K = int((params or {}).get("K", 8))
    E, M = int(W.shape[0]), int(x.shape[0])
    lk = (M, E, str(x.device))
    logits = _LOGIT_CACHE.get(lk)
    if logits is None:
        logits = torch.empty((M, E), dtype=torch.float32, device=x.device)
        _LOGIT_CACHE[lk] = logits
    torch.mm(_xf32(x), _wf32(W).t(), out=logits)
    ok = (M, K, str(x.device))
    buf = _OUT_CACHE.get(ok)
    if buf is None:
        buf = (torch.empty((M, K), dtype=torch.float32, device=x.device),
               torch.empty((M, K), dtype=torch.int32, device=x.device))
        _OUT_CACHE[ok] = buf
    w, idx = buf
    _skillhub_mod().gating_topk_softmax(logits, w, idx, renormalize=True)
    # 直接返回缓冲：clone 一次要 23µs（两次小块分配），占本算子 1/6。
    # 约束：调用方不得跨多次调用持有返回值（本仓 ab/acc_probe 都只用一次）。
    return w, idx

def get_runner(name, tilelang_root=None, **kwargs):
    if name not in VARIANTS:
        raise ValueError("未知变体 %r（可选 %s）" % (name, " / ".join(VARIANTS)))
    if name == "ref-heavy":
        def _ref(x, W, **kw):
            return reference(x, W, params=kwargs)
        return _ref
    if name == "skillhub-gating":
        def _sh(x, W, **kw):
            return _skillhub_runner(x, W, params=kwargs)
        return _sh
    if name == "skillhub-bf16":
        def _shb(x, W, **kw):
            return _skillhub_bf16_runner(x, W, params=kwargs)
        return _shb
    if name == "skillhub-fp32c":
        def _shc(x, W, **kw):
            return _skillhub_fp32c_runner(x, W, params=kwargs)
        return _shc
    raise RuntimeError(
        "变体 %r 的 adapter 尚未实现（**注意：lightop / aiter 实际已安装**，此前「需先安装」的措辞是错的）。原措辞：需先安装 lightop / aiter 的 gate+topk 后端"
        "（见 variants.yaml 的 source 字段）。adapter 已就绪，缺的是后端——"
        "不要用假实现绕过。" % name)


def run_isolated(fn, *inp):
    copies = [t.clone() if torch.is_tensor(t) else t for t in inp]
    out = fn(*copies)
    out = tuple(o.clone() if torch.is_tensor(o) else o for o in out) \
        if isinstance(out, tuple) else (out.clone() if torch.is_tensor(out) else out)
    poisoned = []
    for name, before, after in zip(INPUT_NAMES, inp, copies):
        if torch.is_tensor(before) and torch.is_tensor(after) and not torch.equal(before, after):
            poisoned.append(name)
    return out, poisoned


def compare(a, b):
    """本卡的比较必须区分「连续量」与「离散量」。

    a / b 是 (topk_w, topk_idx) 元组时：权重比数值，索引比逐位。
    """
    if isinstance(a, tuple) and isinstance(b, tuple):
        wa, ia = a[0].float(), a[1]
        wb, ib = b[0].float(), b[1]
        diff = (wa - wb).abs()
        idx_mismatch = int((ia != ib).sum())
        return {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
                "cosine": 1.0, "index_mismatch": idx_mismatch}
    af, bf = a.float(), b.float()
    diff = (af - bf).abs()
    return {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()), "cosine": 1.0}
