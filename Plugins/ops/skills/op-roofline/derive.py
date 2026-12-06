import argparse
import glob
import importlib.util
import json
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
def _fp8_peak(const):
    layers = (const.get("compute") or {}).get("fp8_peak_layers") or {}
    v = layers.get("achievable_tf")
    if v is None:
        raise SystemExit(
            "constants.yaml 缺 compute.fp8_peak_layers.achievable_tf —— "
            "分母不可猜。旧版静默用 540 导致天花板算低 4~7%。")
    return float(v)
HW_DIR = os.path.join(HERE, "hardware")
def _load_hardware_card():
    try:
        files = sorted(glob.glob(os.path.join(HW_DIR, "*.json")),
                       key=os.path.getmtime, reverse=True)
    except OSError:
        return None
    for p in files:
        try:
            with open(p, encoding="utf-8") as f:
                card = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(card, dict) and card.get("kind") == "hardware_card":
            card["_file"] = os.path.relpath(p, os.path.dirname(HERE))
            return card
    return None
def _hardware_context(card):
    if not card:
        return None
    return {
        "card_file": card.get("_file"),
        "device": card.get("device"),
        "clock": card.get("clock"),
        "compute_tiers": card.get("compute_tiers"),
        "conflicts": card.get("conflicts") or [],
        "note": ("硬件上下文（tools/hw_card.py 从本机读出）。"
                 "v1 只记录，不参与判据 —— 峰值分母仍按 constants/模型口径；"
                 "核对后再决定是否切换。"),
    }
def _load_constants():
    """极简 YAML 子集读取（只认 key: value / 二级缩进），避免依赖 pyyaml。"""
    path = os.path.join(HERE, "constants.yaml")
    out, stack = {}, []
    for raw in open(path, encoding="utf-8"):
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        key, _, val = line.strip().partition(":")
        val = val.strip()
        if not val:
            stack = stack[: indent // 2]
            stack.append(key)
            d = out
            for k in stack:
                d = d.setdefault(k, {})
            continue
        d = out
        for k in stack[: max(0, indent // 2 - 0)]:
            d = d.setdefault(k, {})
        try:
            d[key] = float(val) if val.replace(".", "", 1).replace("-", "", 1).isdigit() else val
        except Exception:
            d[key] = val
    return out
def _load_model(name):
    p = os.path.join(MODELS, name.replace("-", "_") + ".py")
    if not os.path.exists(p):
        raise SystemExit("没有模型：%s（现有：%s）" % (p, ", ".join(
            f[:-3] for f in os.listdir(MODELS) if f.endswith(".py") and not f.startswith("_"))))
    spec = importlib.util.spec_from_file_location("m_" + name.replace("-", "_"), p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
def _num(node, default):
    """常数既可能是裸值，也可能是 {value: ...} 结构。"""
    if isinstance(node, dict):
        node = node.get("value", default)
    try:
        return float(node)
    except (TypeError, ValueError):
        return float(default)
_FLOOR_KEYS = {
    "mem": ("mem_us", "t_memory_us"),
    "mma": ("mma_us", "t_compute_us"),
    "mb": ("kv_mb",),
}
def _cu_count():
    global _CU_CACHE
    if _CU_CACHE is not None:
        return _CU_CACHE
    _CU_CACHE = None
    try:
        c = _load_constants()
        node = (c.get("compute") or {}).get("cu_count")
        v = node.get("value") if isinstance(node, dict) else node
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            _CU_CACHE = int(v)
    except Exception:                                       # noqa: BLE001
        _CU_CACHE = None
    return _CU_CACHE
_CU_CACHE = None
def _pick(d, names):
    for n in names:
        v = (d or {}).get(n)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None
def emit_json(a, r, model, clock, probed, clock_note, bw, kwargs=None, quiet=False):
    import json
    mem = _pick(r, _FLOOR_KEYS["mem"])
    mma = _pick(r, _FLOOR_KEYS["mma"])
    mb = _pick(r, _FLOOR_KEYS["mb"])
    if mb is None:
        b = _pick(r, ("bytes",))
        mb = (b / 1e6) if b is not None else None
    floors = [x for x in (mem, mma) if x is not None]
    ceiling = max(floors) if floors else None
    design = dict(kwargs or {})
    for k, v in (("S", getattr(a, "s", None)), ("H", getattr(a, "h", None)),
                 ("topk", getattr(a, "topk", None)), ("d", getattr(a, "d", None)),
                 ("bm", getattr(a, "bm", None)), ("bi", getattr(a, "bi", None)),
                 ("thr", getattr(a, "thr", None)), ("split", getattr(a, "split", None))):
        design.setdefault(k, v)
    geo = {k: r[k] for k in (
        "blocks", "ctas", "grid", "mmas", "kv_mb", "cta_per_cu", "rounds",
        "lds_kb", "lds_ratio", "lds_ok", "serial_chain", "h_per_block",
        "split", "combine_us", "combine_mb") if k in (r or {})}
    out = {
        "tool": "op-roofline/derive.py",
        "model": "sparse-mla" if a.op == "sparse-mla" else a.op,
        "design": design,
        "floors_us": {
            "memory": mem,
            "compute": mma,
            "overlap": ceiling,
            "serial": (mem + mma) if (mem is not None and mma is not None) else None,
        },
        "cost_bound": (r or {}).get("bound"),
        "ceiling_us": ceiling,
        "ceiling_basis": "derive 重叠地板 = max(内存地板, 算力地板)",
        "bytes_denominator_mb": mb,
        "bytes_denominator_note": "derive 模型的块重读量；pooled touched 量是另一个分母，不可混用",
        "bandwidth_gbs": bw,
        "clock_ghz": clock,
        "clock_source": ("--clock-ghz 显式指定" if a.clock_ghz
                         else "constants.yaml"),
        "probed_clock_ghz": probed,
        "clock_notes": clock_note,
        "geometry": geo,
        "result": r,
    }
    _pg = _pick(r, ("peak_gbs",))
    if _pg is None:
        _kb = _pick(r, ("kv_mb",))
        _mu = _pick(r, ("mem_us",))
        if _kb and _mu:
            _pg = float(_kb) / float(_mu) * 1e3      # MB / µs × 1e3 = GB/s
    out["peak_bw_gbs"] = _pg
    out["predicted_bw_util"] = _pick(r, ("util",))
    out["achievable_tf"] = _pick(r, ("achievable_tf", "achievable_tf_measured"))
    if out["achievable_tf"] is None:
        _mm2 = _pick(r, ("mmas",))
        _mu2 = _pick(r, ("mma_us",))
        _mem2 = _pick(r, ("mem_us",))
        if _mm2 and _mu2:
            _floor_us = max(float(_mu2), float(_mem2 or 0.0))
            out["achievable_tf"] = float(_mm2) * 8192.0 / (_floor_us * 1e6)
            out["achievable_tf_basis"] = (
                "mmas×8192 / max(mma_us, mem_us) —— 受**瓶颈侧地板**约束")
            out["achievable_tf_pure_compute"] = float(_mm2) * 8192.0 / (float(_mu2) * 1e6)
    try:
        import json as _js
        _pre = _js.loads(Path(str(getattr(a, "card", "") or "")).joinpath(
            "roofline.json").read_text(encoding="utf-8"))
        for _k in ("achieved_tf", "achieved_synced_at", "achieved_ref"):
            if _pre.get(_k) is not None:
                out[_k] = _pre[_k]
    except Exception:                                  # noqa: BLE001
        pass
    out.setdefault("achieved_tf", _pick(r, ("achieved_tf",)))
    if out["achieved_tf"] is None:
        _mm3 = _pick(r, ("mmas",))
        _ta = _pick(r, ("t_actual_us", "measured_us"))
        if _mm3 and _ta:
            out["achieved_tf"] = float(_mm3) * 8192.0 / (float(_ta) * 1e6)
    res = (r or {}).get("resources") or {}
    launch_ctas = (r or {}).get("grid")
    if launch_ctas is None:
        launch_ctas = (r or {}).get("ctas")
    resident = res.get("ctas_per_cu")
    if resident is None:
        resident = (r or {}).get("cta_per_cu")
    waves = res.get("waves_per_cta")
    if waves is None:
        waves = (r or {}).get("waves_per_cu")
    cu_count = _cu_count()
    out["launch_ctas"] = launch_ctas
    out["resident_ctas_per_cu"] = resident
    out["waves"] = waves
    out["cu_count"] = cu_count
    out["cta_per_cu"] = (round(float(launch_ctas) / float(cu_count), 3)
                         if (launch_ctas and cu_count) else None)
    if (r or {}).get("bound") is not None:
        out["binding"] = (r or {}).get("bound")
    if (r or {}).get("t_floor_us") is not None:
        out["t_floor_us"] = (r or {}).get("t_floor_us")
    if ceiling is not None:
        out["ceiling"] = {"kind": "floor_us", "us": ceiling,
                          "basis": "derive 重叠地板 = max(内存地板, 算力地板)"}
    if a.measured_ms and ceiling:
        m = a.measured_ms * 1000
        out["measured_us"] = m
        out["measured_source"] = "--measured-ms %.6g" % a.measured_ms
        out["floor_attainment"] = ceiling / m
        out["slowdown_vs_floor"] = m / ceiling
        out["level2_limit_us"] = ceiling * 1.5
        out["level2_within_1_5x_floor"] = m <= ceiling * 1.5
        if probed and clock and abs(probed - clock) / clock > 0.10:
            out["clock_caliber_gap"] = {
                "model_clock_ghz": clock, "probed_clock_ghz": probed,
                "floors_at_probed_us": {
                    "memory": mem,
                    "compute": (mma * clock / probed) if mma is not None else None},
                "binding_may_flip": True,
            }
    if not quiet:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    return out
def _read_card_inputs(card_dir, shape):
    import json
    path = os.path.join(card_dir, "roofline_inputs.json")
    if not os.path.isfile(path):
        return None, None
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    kwargs = dict(cfg.get("kwargs") or {})
    for k in ("measured_source", "achievable_source"):
        if cfg.get(k) is not None:
            kwargs.setdefault(k, cfg[k])
    shapes = cfg.get("shapes") or {}
    if shape and shape in shapes:
        for k, v in shapes[shape].items():
            kwargs[k] = v
    return kwargs, cfg.get("model")
def _roofline_dispatch(a, model, spec_):
    import json
    kwargs = None
    if a.model_args is not None:
        try:
            kwargs = json.loads(a.model_args)
        except ValueError as exc:
            raise SystemExit("--model-args 不是合法 JSON：%s" % exc)
        if not isinstance(kwargs, dict):
            raise SystemExit("--model-args 必须是 JSON object（kwargs）")
    elif a.card:
        kwargs, _ = _read_card_inputs(a.card, a.shape)
        if kwargs is None:
            raise SystemExit(
                "卡 %s 里没有 roofline_inputs.json —— 这个 op 的参数必须显式给："
                "用 --model-args '{...}'，或在卡里加 roofline_inputs.json" % a.card)
    else:
        raise SystemExit(
            "op=%s 的模型 fn=%r 需要具名参数：给 --model-args JSON，或 -C <卡> --shape <shape> "
            "读 <卡>/roofline_inputs.json" % (a.op, spec_.get("fn")))
    if a.measured_source is not None:
        kwargs.setdefault("measured_source", a.measured_source)
    if a.achievable_source is not None:
        kwargs.setdefault("achievable_source", a.achievable_source)
    fn_name = spec_.get("fn") or "analyze"
    fn = getattr(model, fn_name, None)
    if not callable(fn):
        raise SystemExit("模型 %s 缺可调用的 MODEL_SPEC['fn']=%r" % (a.op, fn_name))
    import inspect
    sig = inspect.signature(fn)
    accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
    dropped = {}
    if not accepts_kwargs:
        dropped = {k: v for k, v in kwargs.items() if k not in sig.parameters}
        if dropped:
            kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
    try:
        r = fn(**kwargs)
    except TypeError as exc:
        raise SystemExit("模型 %s.%s 参数不匹配：%s（kwargs=%s）"
                         % (a.op, fn_name, exc, sorted(kwargs)))
    card_name = os.path.basename(os.path.abspath(a.card)) if a.card else None
    if hasattr(model, "to_roofline_json"):
        obj = model.to_roofline_json(
            r, card_name, a.shape,
            generated_by="op-roofline/derive.py + models/%s.py" % a.op.replace("-", "_"))
    else:
        import datetime
        obj = {"schema": 1, "card": card_name, "shape": a.shape,
               "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
               "generated_by": "op-roofline/derive.py + models/%s.py" % a.op.replace("-", "_"),
               "result": r}
    if dropped:
        obj.setdefault("input_provenance", {}).update(dropped)
    try:
        _hw = _hardware_context(_load_hardware_card())
        if _hw:
            obj["hardware"] = _hw
    except Exception:                                    # noqa: BLE001
        pass
    out_path = a.out
    if out_path is None and a.card:
        out_path = os.path.join(a.card, "roofline.json")
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    if out_path:
        d = os.path.dirname(os.path.abspath(out_path))
        if d:
            os.makedirs(d, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(text)
        print("\nroofline.json 已写出: %s" % os.path.abspath(out_path))
        _hw = obj.get("hardware") or {}
        if _hw:
            _c = _hw.get("compute_tiers") or {}
            _clk = _hw.get("clock") or {}
            print("硬件上下文: %s %s｜sclk %s/%s GHz｜bf16 matrix nominal %s TF@%s GHz"
                  "（当前档折算 %s TF）｜实测 achievable %s TF@%s GHz"
                  % ((_hw.get("device") or {}).get("product_torch"),
                     (_hw.get("device") or {}).get("arch"),
                     _clk.get("sclk_ghz_current"), _clk.get("sclk_peak_ghz"),
                     (_c.get("nominal_matrix_peak") or {}).get("tf"),
                     (_c.get("nominal_matrix_peak") or {}).get("at_clock_ghz"),
                     (_c.get("at_current_clock") or {}).get("tf"),
                     (_c.get("achievable_measured") or {}).get("tf"),
                     (_c.get("achievable_measured") or {}).get("at_clock_ghz")))
    else:
        print(text)
    return 0
_CLI_ARGVALUE = {
    "s": ("s",), "S": ("s",),
    "h": ("h",), "H": ("h",),
    "topk": ("topk",), "TOPK": ("topk",),
    "d": ("d",), "D": ("d",),
    "skv": ("skv",), "SKV": ("skv",),
    "bm": ("bm",), "BM": ("bm",),
    "bi": ("bi",), "BI": ("bi",),
    "thr": ("thr",), "THR": ("thr",),
    "split": ("split",),
    "m": ("m",), "M": ("m",),
    "n": ("n",), "N": ("n",),
    "k": ("k",), "K": ("k",),
}
def _read_shape_params(card_dir, shape):
    path = os.path.join(card_dir, "shapes.yaml")
    if not os.path.isfile(path):
        return {}
    out, cur, in_params = {}, None, False
    try:
        with open(path, encoding="utf-8") as f:
            for raw in f:
                line = raw.split("#", 1)[0].rstrip()
                if not line.strip():
                    continue
                indent = len(line) - len(line.lstrip())
                key, _, val = line.strip().partition(":")
                val = val.strip()
                if indent == 0:
                    cur, in_params = key, False
                    continue
                if key == "params":
                    in_params = (cur is not None)
                    continue
                if in_params and cur is not None and val:
                    if shape and cur != shape:
                        continue
                    out[key] = _coerce_scalar(val)
    except OSError:
        return {}
    return out
def _coerce_scalar(v):
    """YAML 标量 → int/float/str（模型参数都是数值，字符串原样返回）。"""
    t = str(v).strip().strip('"').strip("'")
    for cast in (int, float):
        try:
            return cast(t)
        except (TypeError, ValueError):
            continue
    return t
def _shape_args(model):
    """模型声明「这些参数来自卡片的形状，不是调优旋钮」。"""
    spec = getattr(model, "MODEL_SPEC", {}) or {}
    return set(spec.get("shape_args") or ())
def _cli_explicit(a, attr):
    import sys as _sys
    flag = "--" + str(attr).replace("_", "-")
    flat = "--" + str(attr)
    for tok in _sys.argv[1:]:
        if tok == flag or tok == flat:
            return True
        if tok.startswith(flag + "=") or tok.startswith(flat + "="):
            return True
    return False
def _norm_param_name(n):
    """参数名归一：小写、去掉尾部 `_`（`split_k` → `splitk`）。"""
    return str(n).strip().lower().rstrip("_")
_CALL_KWARGS = {"last": {}}
def _call_generic(a, model, spec_, *, clock=None, bw=None):
    import inspect
    fn = getattr(model, "analyze", None)
    if not callable(fn):
        raise SystemExit("模型 %s 缺 analyze()，通用 CLI 路径走不了" % a.op)
    sig = inspect.signature(fn)
    by_norm = {_norm_param_name(k): k for k in sig.parameters}
    wanted = list(getattr(model, "MODEL_SPEC", {}).get("args") or [])
    if not wanted:
        raise SystemExit("模型 %s 的 MODEL_SPEC 没声明 args —— 不知道通用 CLI 能喂什么"
                         % a.op)
    shape_params = (_read_shape_params(a.card, a.shape) if a.card else {})
    by_norm_shape = {_norm_param_name(k): v for k, v in shape_params.items()}
    kwargs, missing = {}, []
    for name in wanted:
        sig_name = by_norm.get(_norm_param_name(name))
        if sig_name is None:
            continue                   # 模型声明了但签名不收（别名/元数据）
        got = None
        shape_key = _norm_param_name(name) in by_norm_shape
        for attr in _CLI_ARGVALUE.get(name, _CLI_ARGVALUE.get(sig_name, ())):
            if not hasattr(a, attr):
                continue
            if shape_key or name in _shape_args(model):
                if _cli_explicit(a, attr):
                    got = getattr(a, attr)
            else:
                got = getattr(a, attr)
            break
        if got is None:
            got = by_norm_shape.get(_norm_param_name(name),
                                    by_norm_shape.get(_norm_param_name(sig_name)))
        if got is not None:
            kwargs[sig_name] = got
        elif sig.parameters[sig_name].default is inspect.Parameter.empty:
            missing.append(name)
    if "clock_ghz" in sig.parameters and clock is not None:
        kwargs["clock_ghz"] = clock
    if "bw_gbs" in sig.parameters and bw is not None:
        kwargs["bw_gbs"] = bw
    if missing:
        raise SystemExit(
            "模型 %s 需要参数 %s，但 CLI 与 %s/shapes.yaml 的档位 %r 都没有。"
            "补法（二选一，都是 derive.py 明写的取参方式）：① shapes.yaml 该档位"
            "的 params 里加这些轴；② 在卡里加 roofline_inputs.json / 用 "
            "--model-args '<json>'。**不在这里静默填构造数**。"
            % (a.op, missing, getattr(a, "card", "<卡>"), getattr(a, "shape", None)))
    try:
        _res = fn(**kwargs)
    except TypeError as exc:
        raise SystemExit("模型 %s.analyze 参数不匹配：%s（kwargs=%s）"
                         % (a.op, exc, sorted(kwargs)))
    _CALL_KWARGS["last"] = dict(kwargs)
    return _res
def _write_card_artifact(a, out, model=None):
    import datetime
    import json
    card = getattr(a, "card", None)
    out_path = getattr(a, "out", None)
    if out_path is None and card:
        out_path = os.path.join(card, "roofline.json")
    if not out_path:
        return None                        # 没给卡也没给 --out：只打 stdout
    r = (out or {}).get("result")
    obj = None
    if isinstance(r, dict) and model is not None and hasattr(model, "to_roofline_json"):
        try:
            obj = model.to_roofline_json(
                r, os.path.basename(os.path.abspath(card)) if card else None,
                getattr(a, "shape", None),
                generated_by="op-roofline/derive.py + %s" % getattr(
                    model, "__name__", getattr(a, "op", "?")))
        except Exception:                                  # noqa: BLE001
            obj = None
    if obj is None:
        obj = {
            "schema": 1,
            "card": os.path.basename(os.path.abspath(card)) if card else None,
            "shape": getattr(a, "shape", None),
            "generated_at": datetime.datetime.now().astimezone().isoformat(
                timespec="seconds"),
            "generated_by": "op-roofline/derive.py + %s" % a.op,
            "result": r if r is not None else out,
        }
    _rr = (out or {}).get("result") if isinstance(out, dict) else None
    if isinstance(_rr, dict):
        res = _rr.get("resources") or {}
        lc = {
            "launch_ctas": _rr.get("grid") if _rr.get("grid") is not None
                           else _rr.get("launch_ctas"),
            "resident_cta_per_cu": (res.get("ctas_per_cu")
                                    if res.get("ctas_per_cu") is not None
                                    else _rr.get("resident_ctas_per_cu")),
            "waves": (res.get("waves_per_cta")
                      if res.get("waves_per_cta") is not None
                      else _rr.get("waves")),
        }
        ctx = obj.setdefault("context", {})
        for k, v in lc.items():
            ctx.setdefault(k, v)
            if v is not None:
                obj.setdefault(k, v)
        for k in ("bound", "binding", "ceiling", "cu_count", "t_floor_us",
                  "launch_ctas", "resident_ctas_per_cu", "waves",
                  "cost_bound", "ceiling_basis",
                  "peak_bw_gbs", "achievable_tf", "achieved_tf",
                  "achievable_tf_basis", "achievable_tf_pure_compute",
                  "predicted_bw_util", "bandwidth_gbs", "bytes_denominator_mb"):
            if (out or {}).get(k) is not None:
                obj[k] = out.get(k)
            elif _rr.get(k) is not None:
                obj.setdefault(k, _rr.get(k))
        for k, ck in (("launch_ctas", "launch_ctas"),
                      ("resident_ctas_per_cu", "resident_cta_per_cu"),
                      ("waves", "waves")):
            if (out or {}).get(k) is not None:
                ctx[ck] = out.get(k)
    d = os.path.dirname(os.path.abspath(out_path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("\nroofline.json 已写出: %s" % os.path.abspath(out_path))
    return out_path
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("op", nargs="?", help="稀疏 MLA 传 sparse-mla")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--s", type=int, default=128)
    ap.add_argument("--h", type=int, default=64)
    ap.add_argument("--topk", type=int, default=2048)
    ap.add_argument("--nvalid", type=int, default=None, help="有效索引数（-1 填充前）")
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--bm", type=int, default=32)
    ap.add_argument("--bi", type=int, default=32)
    ap.add_argument("--thr", type=int, default=256)
    ap.add_argument("--split", type=int, default=1)
    ap.add_argument("--skv", type=int, default=333012, help="mqa: KV 总长（320k 上下文实测 333012）")
    ap.add_argument("--kv-bytes", type=int, default=1, help="mqa: KV/Q 每元素字节（fp8=1, bf16=2）")
    ap.add_argument("--fuse-topk", action="store_true", help="mqa: 假设 logits 不物化")
    ap.add_argument("--next-n", type=int, default=1,
                    help="mqa: 投机深度（生产 next_n=4）。未 fold 时不影响，fold 时 K 少读 next_n 倍")
    ap.add_argument("--q-per-ktile", type=int, default=None,
                    help="mqa: 多少条 query 共享一份 K（现成 decode 内核=1，prefill tile=BM，fold 路径=next_n）。"
                         "缺省按档位推断：给了 --fold-nextn 用 next_n，否则 1")
    ap.add_argument("--fold-nextn", action="store_true",
                    help="mqa: 假设 next_n 已并入 GEMM 的 N 维（生产 fold 路径）。"
                         "不加这个开关 = 现成内核，K 每条 query 读一遍 ⇒ 判访存受限")
    ap.add_argument("--replicate-h", type=int, default=None)
    ap.add_argument("--lds-bytes", type=int, default=None)
    ap.add_argument("--measured-ms", type=float, default=None)
    ap.add_argument("--clock-ghz", type=float, default=None,
                    help="实测耗时当时的 sclk 档位。缺省用 constants.yaml 的值，"
                         "但与当场探测值不一致时会警告——算力地板 ∝ 1/sclk，"
                         "0.6 vs 1.15 GHz 差 1.9×，足以让 cost_bound 从 memory 翻到 compute")
    ap.add_argument("--no-probe-clock", action="store_true", help="跳过当场 sclk 探测")
    ap.add_argument("--json", action="store_true",
                    help="输出机器可读 JSON（roofline 节点的 result.json 必须由此生成，不得手写）")
    ap.add_argument("-C", "--card", default=None,
                    help="卡目录。给了它：默认把结果写 <卡>/roofline.json（跨任务契约，diagnose 读它）；"
                         "没有 --model-args 时会读 <卡>/roofline_inputs.json 取模型参数")
    ap.add_argument("--shape", default=None,
                    help="形状标签，写进 roofline.json（如 pub-2048）")
    ap.add_argument("--out", default=None,
                    help="roofline.json 输出路径；缺省 = <卡>/roofline.json（需 --card）")
    ap.add_argument("--model-args", default=None,
                    help="JSON dict：按 MODEL_SPEC['fn'] 调模型函数的具名参数。"
                         "给非通用 CLI 形状的算子（如 grouped-gemm）用")
    ap.add_argument("--measured-source", default=None,
                    help="measured_us 的来源标注（实测/报告名），写进 roofline.json")
    ap.add_argument("--achievable-source", default=None,
                    help="achievable_tf 的来源标注（同形状实测/报告名），写进 roofline.json")
    a = ap.parse_args()
    if a.list:
        print("可用模型：", ", ".join(f[:-3] for f in sorted(os.listdir(MODELS))
                                    if f.endswith(".py") and not f.startswith("_")))
        return
    if not a.op:
        ap.error("要么给算子名，要么 --list")
    const = _load_constants()
    clock_cfg = _num(const.get("compute", {}).get("clock_ghz"), 1.15)
    bw = _num(const.get("memory", {}).get("stream_read_peak"), 1724)
    mma_peak = _num(const.get("compute", {}).get("mma_issue_peak"), 31.6)
    model = _load_model(a.op)
    clock = a.clock_ghz if a.clock_ghz else clock_cfg
    clock_note = []
    probed = None
    if a.clock_ghz:
        clock_note.append("时钟来自 --clock-ghz=%.3f GHz" % a.clock_ghz)
    else:
        clock_note.append("时钟来自 constants.yaml clock_ghz=%.3f GHz" % clock_cfg)
        if not a.no_probe_clock:
            try:
                import re as _re
                import subprocess
                txt = subprocess.run(["hy-smi", "-c"], capture_output=True,
                                     text=True, timeout=5).stdout or ""
                s = [int(m) for m in _re.findall(
                    r"sclk clock level:[^(]*\((\d+)\s*Mhz", txt, _re.I)]
                if s:
                    probed = s[0] / 1000.0
            except Exception:  # noqa: BLE001
                probed = None
        if probed:
            clock_note.append("当场探测卡0 sclk=%.3f GHz" % probed)
        else:
            clock_note.append("未能探测当前 sclk")
    spec_ = getattr(model, "MODEL_SPEC", None)
    if spec_ is None:
        raise SystemExit(
            "模型 %s 缺 MODEL_SPEC —— 必须声明 analyze 的参数签名。"
            "示例：MODEL_SPEC = {'fn': 'analyze', 'args': ['s','h','skv','d'], "
            "'peak': 'fp8'} 或 {'peak': 'bf16', 'bound': 'memory'}" % a.op)
    peak_kind = spec_.get("peak")
    peak = None
    if peak_kind == "fp8":
        peak = _fp8_peak(const)
    elif peak_kind == "bf16":
        node = (const.get("compute") or {}).get("bf16_gemm_peak_tf") or {}
        peak = node.get("value") if isinstance(node, dict) else node
        if peak is None:
            raise SystemExit("constants.yaml 缺 compute.bf16_gemm_peak_tf")
    if spec_.get("legacy") == "mqa-logits":
        peak = _fp8_peak(const)
        r = model.analyze(a.s, a.h, a.skv, a.d, BM=a.bm, BN=a.bi,
                          kv_bytes=a.kv_bytes, q_bytes=a.kv_bytes,
                          peak_tf=peak, bw_gbs=bw, fuse_topk=a.fuse_topk,
                          next_n=a.next_n, fold_nextn=a.fold_nextn,
                          **({"q_per_ktile": a.q_per_ktile} if a.q_per_ktile else {}))
        print("mqa_logits S=%d H=%d SKV=%d D=%d | kv=%dB/元素 topk融合=%s "
              "q_per_ktile=%d p=%d"
              % (a.s, a.h, a.skv, a.d, a.kv_bytes, a.fuse_topk,
                 r["q_per_ktile"], r["k_passes"]))
        print()
        print(model.verdict(r, a.measured_ms * 1000 if a.measured_ms else None))
        return
    if (a.model_args is not None) or (a.card and spec_.get("fn") not in (None, "analyze")):
        return _roofline_dispatch(a, model, spec_)
    r = _call_generic(a, model, spec_, clock=clock, bw=bw)
    kwargs_all = dict(_CALL_KWARGS.get("last") or {})
    if a.json:
        out = emit_json(a, r, model, clock, probed, clock_note, bw)
        _write_card_artifact(a, out, model=model)
        return 0
    mem = _pick(r, _FLOOR_KEYS["mem"])
    mma = _pick(r, _FLOOR_KEYS["mma"])
    mb = _pick(r, _FLOOR_KEYS["mb"])
    if mb is None:
        _b = _pick(r, ("bytes",))
        mb = (_b / 1e6) if _b is not None else None
    print("模型 %s | design=%s" % (a.op, json.dumps(
        {k: v for k, v in (kwargs_all or {}).items()}, ensure_ascii=False, default=str)))
    if mem is not None:
        print("  内存地板 %8.1f µs%s" % (mem, ("  ( %.1f MB / 峰值 %.0f GB/s )" % (mb, bw))
                                        if mb is not None else ""))
    if mma is not None:
        print("  算力地板 %8.1f µs" % mma)
    if mem is None and mma is None:
        print("  地板：null（模型没给内存/算力地板 —— null = 未知，不是 0）")
    if (r or {}).get("bound"):
        print("  绑定约束：%s" % r.get("bound"))
    if probed and clock and abs(probed - clock) / clock > 0.10:
        print("  caveat 时钟口径不一致：本表按 %.3f GHz 算，当场探测卡0 是 %.3f GHz。"
              % (clock, probed))
    if a.measured_ms:
        _fl = [x for x in (mem, mma) if x is not None]
        pred = max(_fl) if _fl else None
        if pred:
            res = (pred - a.measured_ms * 1000) / (a.measured_ms * 1000) * 100
            print()
            print("  ── 对账 ──")
            print("  下界预测 %.1f µs vs 实测 %.1f µs ⇒ 残差 %+.0f%%"
                  "（负 = 实测高于任何吞吐地板）"
                  % (pred, a.measured_ms * 1000, res))
            if res < -30:
                print("  结论：数据一致 —— 没有单元被打满，耗时由依赖链/并发决定。")
    if a.card or a.out:
        _write_card_artifact(a, emit_json(
            a, r, model, clock, probed, clock_note, bw, kwargs=kwargs_all,
            quiet=True), model=model)
    return 0
if __name__ == "__main__":
    sys.exit(main())