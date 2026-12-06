import argparse
import importlib.util
import json
import os
import re
import sys
import tempfile
from pathlib import Path
CARD_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CARD_DIR))
LOOP_RE = re.compile(r"^(?P<ind>[ \t]*)for i_i in T\.Pipelined\(valid_NI\[0\], num_stages=num_stages\):\n", re.M)
def _body_span(src, m):
    """返回 (body_start, body_end, indent)：循环体在源码里 [start, end) 的跨度与语句缩进。"""
    head_end = m.end()
    ind = len(m.group("ind"))
    body_ind = None
    pos = head_end
    end = len(src)
    for line in src[head_end:].splitlines(keepends=True):
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            cur = len(line) - len(line.lstrip())
            if body_ind is None:
                body_ind = cur
            elif cur <= ind:
                end = pos
                break
        pos += len(line)
    return head_end, end, (body_ind if body_ind is not None else ind + 4)
def _dedent(text, n):
    return "".join(l[n:] if l[:n].strip() == "" else l for l in text.splitlines(keepends=True))
def _reindent(text, n):
    pad = " " * n
    return "".join(pad + l if l.strip() else l for l in text.splitlines(keepends=True))
FORMS = (
    dict(cur="i_i * BI + bi_i", first="bi_i",
         nxt="T.min(i_i + 1, valid_NI[0] - 1) * BI + bi_i"),
    dict(cur="idx_in_split + bi_i", first="split_idx * BI + bi_i",
         nxt="T.min(i_i + 1, valid_NI[0] - 1) * split_stride + split_idx * BI + bi_i"),
)
def _transform_body(body):
    """body 已 dedent 到语句 0 缩进。返回 (改写后的 body, prologue 的块 0 索引) 或 None。"""
    copy0 = ("T.copy(KV_spilt0_local, KV_spilt0_shared)\n"
             "T.copy(KV_spilt1_local, KV_spilt1_shared)\n"
             "T.copy(KV_spilt2_local, KV_spilt2_shared)\n")
    if copy0 not in body or "KV_spilt3_local[bi_i, d_i]" not in body:
        return None
    key = "KV_spilt0_local[bi_i, d_i]"
    seg_beg = body.rindex("for bi_i, d_i in T.Parallel(BI, D_spilt):", 0, body.index(key))
    nxt_beg = body.rindex("for bi_i, d_i in T.Parallel(BI, D_spilt):",
                          0, body.index("KV_spilt3_local[bi_i, d_i]"))
    seg = body[seg_beg:nxt_beg]
    form = next((f for f in FORMS if f["cur"] in seg), None)
    if form is None:
        return None
    body = body[:seg_beg] + seg.replace(form["cur"], form["nxt"]) + body[nxt_beg:]
    body = copy0 + body.replace(copy0, "", 1)
    return body, form["first"]
def _prologue(indent, first):
    """循环前把 block 0 取到寄存器（缩进 = 主循环头缩进）。"""
    pad = " " * indent
    out = pad + "# --- 预取 prologue: block 0 先取到寄存器 ---\n"
    out += pad + "for bi_i, d_i in T.Parallel(BI, D_spilt):\n"
    for j, off in enumerate(("d_i", "D_spilt + d_i", "2 * D_spilt + d_i")):
        out += pad + "    KV_spilt%d_local[bi_i, d_i] = T.if_then_else(\n" % j
        out += pad + "        Indices[b_i, s_i, g_i, %s] >= 0, KV[b_i, Indices[b_i, s_i, g_i, %s], g_i, %s], 0\n" % (first, first, off)
        out += pad + "    )\n"
    return out
def transform(src):
    """对源码里所有主循环做预取改写；返回 (新源码, 改写个数)。"""
    n = 0
    spans = []
    for m in LOOP_RE.finditer(src):
        body_start, body_end, body_ind = _body_span(src, m)
        spans.append((m.start(), m.group("ind"), body_start, body_end, body_ind))
    for loop_start, ind, s, e, bi in reversed(spans):
        body = _dedent(src[s:e], bi)
        got = _transform_body(body)
        if got is None:
            continue
        new_body, first = got
        src = src[:loop_start] + _prologue(len(ind), first) + src[loop_start:s] \
            + _reindent(new_body, bi) + src[e:]
        n += 1
    return src, n
def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
def main(argv=None):
    p = argparse.ArgumentParser(description="sparse-mla gather 预取改写 + A/B")
    p.add_argument("--vendor", required=True, help="tilelang-hygon 仓库根目录")
    p.add_argument("--shape", default=None, help="不给就只做源码改写，不跑 GPU")
    p.add_argument("--emit", default=None, help="把改写后的模块写到这个路径")
    p.add_argument("--json", default=None)
    p.add_argument("--device", default=None)
    a = p.parse_args(argv)
    vendor = Path(a.vendor).resolve()
    src_path = vendor / "perf/sparse_mla/sparse_mla_fwd.py"
    sys.path.insert(0, str(vendor))
    src = src_path.read_text(encoding="utf-8")
    new_src, n = transform(src)
    print("# 改写主循环 %d 处" % n)
    if not n:
        print("# verdict=fail（没有匹配到主循环，厂商文件结构可能已变）")
        return 1
    if a.emit:
        Path(a.emit).write_text(new_src, encoding="utf-8")
        print("# wrote %s" % a.emit)
    if not a.shape:
        return 0
    import torch  # noqa: F401
    from _common import DV, SM_SCALE, build_inputs, compare, load_shape, _load_tilelang_module  # noqa: E402
    from opbench import bench_fn  # noqa: E402
    base = _load_tilelang_module(str(vendor))
    tmp = tempfile.mkdtemp(prefix="sparse_mla_prefetch_")
    patched_path = os.path.join(tmp, "sparse_mla_prefetch_fwd.py")
    Path(patched_path).write_text(new_src, encoding="utf-8")
    patched = _load(patched_path, "sparse_mla_prefetch_fwd")
    shape = load_shape(a.shape)
    params = dict(shape.get("params") or {})
    q, kv, idx, meta = build_inputs(params, seed=0, device=a.device)
    out = {}
    ref = None
    for tag, mod in (("tilelang", base), ("tilelang-prefetch", patched)):
        o = mod.tilelang_sparse_fwd(q, kv, idx, SM_SCALE, d_v=DV)
        torch.cuda.synchronize()
        o = o.reshape(q.shape[0], q.shape[1], DV) if hasattr(o, "reshape") else o
        if ref is None:
            ref = o.clone()
            ok = {"max_abs": 0.0, "cosine": 1.0}
        else:
            ok = compare(o, ref)
        ms = bench_fn(lambda: mod.tilelang_sparse_fwd(q, kv, idx, SM_SCALE, d_v=DV),
                      warmup_ms=25.0, rep_ms=150.0, repeats=3)["median_ms"]
        out[tag] = {"median_ms": ms, "vs_tilelang": ok}
        print("%-20s %.4f ms  vs tilelang max_abs=%.3e cos=%.7f" % (tag, ms, ok["max_abs"], ok["cosine"]))
    r = out["tilelang-prefetch"]["median_ms"] / out["tilelang"]["median_ms"]
    print("# 预取版/原版 = %.4f  (%.1f%%)" % (r, (r - 1) * 100))
    if a.json:
        Path(a.json).write_text(json.dumps({"op": "sparse-mla", "shape": shape.get("shape"),
                                            "params": meta, "result": out, "ratio": r},
                                           ensure_ascii=False, indent=2), encoding="utf-8")
        print("# wrote %s" % a.json)
    return 0
if __name__ == "__main__":
    sys.exit(main())