import os
import sys
from pathlib import Path
def find_repo_root(start):
    q = Path(start).resolve()
    for p in (q,) + tuple(q.parents):
        if os.path.isfile(os.path.join(str(p), "scripts", "opverify.py")):
            return p
    return None
def scripts_path(start):
    """把 `<repo>/scripts` 放进 sys.path（opverify.parse_yaml 等），返回所在 row。"""
    root = find_repo_root(start)
    if root is None:
        raise RuntimeError(
            "卡必须在仓库树内（找不到 <repo>/scripts/opverify.py）：%s" % Path(start))
    sp = root / "scripts"
    if str(sp) not in sys.path:
        sys.path.insert(0, str(sp))
    return root
def card_dir_of(module_file):
    return Path(module_file).resolve().parent
def load_shape_for(module_file, arg=None):
    scripts_path(card_dir_of(module_file))
    from opverify import parse_yaml
    p = card_dir_of(module_file)
    target = (p / str(arg)) if (arg and (p / str(arg)).is_file()) else (p / "shapes.yaml")
    data = parse_yaml(target.read_text(encoding="utf-8"))
    key = arg if arg in data else next(iter(data))
    node = dict(data[key])
    node.setdefault("_name", key)
    return node
def params_of(shape):
    return dict((shape or {}).get("params") or {})
def median_mad(xs):
    """返回 (median, MAD)。空输入返回 (0,0)。"""
    xs = sorted(xs)
    n = len(xs)
    if not n:
        return 0.0, 0.0
    med = xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])
    mad = sorted(abs(x - med) for x in xs)[n // 2]
    return med, mad
def clone_out(out):
    """递归 clone 全部输出。少一份输出 = 少干一份活，不能只 clone 第一个。"""
    import torch
    if torch.is_tensor(out):
        return out.clone()
    if isinstance(out, (tuple, list)):
        return type(out)(clone_out(x) for x in out)
    return out
def compare(a, b):
    """误差指标；多输出取最差那份（一份合格掩盖不了另一份不合格）。"""
    import torch
    if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
        na = len(a) if isinstance(a, (tuple, list)) else 1
        nb = len(b) if isinstance(b, (tuple, list)) else 1
        if na != nb:
            raise ValueError("输出份数不一致：%d vs %d（不可比，先对齐 semantics.outputs）"
                             % (na, nb))
        pairs = list(zip(a, b)) if na > 1 else [(a, b)]
        worst = {"max_abs": 0.0, "mean_abs": 0.0, "cosine": 1.0}
        for x, y in pairs:
            m = compare(x, y)
            worst["max_abs"] = max(worst["max_abs"], m["max_abs"])
            worst["mean_abs"] = max(worst["mean_abs"], m["mean_abs"])
            worst["cosine"] = min(worst["cosine"], m["cosine"])
        return worst
    af, bf = a.float(), b.float()
    diff = (af - bf).abs()
    denom = af.norm() * bf.norm()
    cos = float((af.flatten() @ bf.flatten()) / denom) if denom > 0 else 1.0
    return {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()), "cosine": cos}
def run_isolated(fn, inputs, input_names):
    import torch
    copies = [t.clone() if torch.is_tensor(t) else t for t in inputs]
    out = clone_out(fn(*copies))
    poisoned = []
    for name, before, after in zip(input_names, inputs, copies):
        if torch.is_tensor(before) and torch.is_tensor(after) and not torch.equal(before, after):
            poisoned.append(name)
    return out, poisoned
def achieved_bandwidth(median_ms, nbytes, peak_gbs):
    gbs = nbytes / (median_ms * 1e-3) / 1e9
    return {"achieved_gbs": gbs, "peak_gbs": peak_gbs, "ratio": gbs / peak_gbs}
def forged_variants(card):
    """已生成的变体名（runs/forged/*.py 的 stem）。"""
    d = Path(card) / "runs" / "forged"
    if not d.is_dir():
        return []
    return sorted(p.stem for p in d.glob("*.py") if not p.name.startswith("_"))
def load_forged(card, name):
    """加载 runs/forged/<name>.py 里的 run(...)；文件不存在返回 None。"""
    import importlib.util
    p = Path(card) / "runs" / "forged" / ("%s.py" % name)
    if not p.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_forged_%s" % name, str(p))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    fn = getattr(m, "run", None)
    if not callable(fn):
        raise ValueError("生成变体 %s 没有 run(...)" % name)
    return fn
def require_variant(name, variants, card=""):
    if name not in variants:
        raise ValueError("未知变体 %r（可选 %s）%s"
                         % (name, " / ".join(variants), (" @ " + card) if card else ""))