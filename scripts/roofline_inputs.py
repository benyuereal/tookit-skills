#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""roofline_inputs —— 给「逐卡参数」型 derive 模型补 `<卡>/roofline_inputs.json`。

## 为什么需要（2026-12-04 业主指令）

业主：「不要强依赖卡里面的测试的性能数据。没有性能数据我们可以测试一下，
千万不要让我们流程走不动。比如说 pmc、isa 等数据，可以被测量出来的，
都不要被强依赖，没有就测量。」

现状：`grouped_gemm` 模型的 `MODEL_SPEC['args']` 里大多数字段（E/H/I/M/TOPK/
tile/cu_count）在卡里**本来就写着**（shapes.yaml / roofline_inputs.json 的
同类卡 / baselines 的 config），只有 `achievable_tf` / `measured_us` /
`route_counts` 是「实测类」。原来 `nextstep.analyze_cmd` 见缺
`roofline_inputs.json` 就给**空命令** + need，于是 op-moe-topk-gating /
op-moe-w8a8 这类卡在 analyze 一步**走不动**（实测）。

本脚本把「能推导的字段」从卡里读出来，把「能测量的字段」标成**测法命令**：

  · 能从卡里抄的：E/H/I/M/TOPK（shapes.yaml params / definition.json axes）、
    tile（baselines 的 config 或同族卡已登记值）、cu_count（constants.yaml）、
    pattern（contract.yaml 的 shapes 推访存模式）、bytes_mb（op_bootstrap 的
    access-pattern 算法）
  · 需要实测的：measured_us（→ 跑一次基线，runs/loop 里已有就取最好）、
    achievable_tf（→ calibrate_bf16_peak.py，同形状 dense 实测）、
    route_counts（→ 跑一遍 build_inputs + gate 读 bincount）

## 两种模式

    python3 -I scripts/roofline_inputs.py --card <卡>              # 只打印推导结果 + 缺什么
    python3 -I scripts/roofline_inputs.py --card <卡> --write      # 写 <卡>/roofline_inputs.json
    python3 -I scripts/roofline_inputs.py --card <卡> --write --from-ledger  # measured_us 取账本最好

`--write` 写出来的 `measured_us` / `achievable_tf` / `route_counts` 为 **null**
（= 未知，不是 0）—— 这是 derive 明确要求的「没测就写 null」。这样命令能跑、
产物能出，只是 binding 会判 unknown、layer 判 measured，**如实反映「还没测」**，
而不是让整条链停住。

**不编数**：本脚本只填「从卡里读得到的」与「从其它登记处抄得到的」，
任何需要测的量一律写 null 并打印测法。想填实测值就走 `--from-ledger` / 手填。
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENGINE = REPO / "Plugins/ops/engine"
SKILLS = REPO / "Plugins/ops/skills"
CONSTANTS = SKILLS / "op-roofline" / "constants.yaml"

if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))


def _engine(name):
    """按路径加载 engine/<name>.py（与 scripts/tools/explore.py 同一方式）。"""
    key = "_ops_engine_" + name
    if key in sys.modules:
        return sys.modules[key]
    import importlib.util
    spec = importlib.util.spec_from_file_location(key, str(ENGINE / (name + ".py")))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


card_io = _engine("card")


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _cu_count():
    """constants.yaml:compute.cu_count.value；读不到返回 None（不猜）。"""
    d = card_io.read_yaml(CONSTANTS, {})
    node = (d.get("compute") or {}).get("cu_count") or {}
    return _num(node.get("value"))


def _best_measured_us(card_dir, shape):
    """runs/loop 里该档位可 claim 的最小耗时（µs），没有返回 None。

    复用 `engine/signals.achieved_us`（口径唯一：只认 event_isolated 类记录）。
    """
    try:
        sigs = _engine("signals")
        return sigs.achieved_us(card_dir, shape)
    except Exception:                                    # noqa: BLE001
        return None


#: 卡内**已经登记过**的 derive 逐卡参数，按算子族找一张「同族已填好」的卡抄。
#: 只抄**结构性**字段（E/H/I/TOPK/tile/cu_count），实测类一律不抄。
_SUFFIX_SOURCES = {
    "grouped-gemm": ("op-moe-layer-l1",),
}


def _sibling_inputs(model):
    """同族卡的 roofline_inputs.json（只取结构性字段）。"""
    for name in _SUFFIX_SOURCES.get(model, ()):
        p = SKILLS / name / "roofline_inputs.json"
        d = card_io.read_json(p, {})
        if isinstance(d, dict) and d.get("kwargs"):
            return d
    return {}


def _tile_from_baselines(card_dir):
    """从卡的 baselines/*.py 里找 gemm1 的 tile（BM/BN/BK/num_warps/num_stages）。

    只认 `g1=dict(BM=…, BN=…, BK=…, num_warps=…, num_stages=…)` 这种显式 cfg。
    找不到返回 None（不猜一个「差不多」的 tile —— tile 决定 LDS 与驻留，
    猜错的 tile 会让 binding 判反）。
    """
    import re
    base = Path(card_dir) / "baselines"
    if not base.is_dir():
        return None
    for f in sorted(base.glob("*.py")):
        try:
            src = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        m = re.search(
            r"\bg1\s*=\s*dict\(\s*BM\s*=\s*(\d+)\s*,\s*BN\s*=\s*(\d+)\s*,"
            r"\s*BK\s*=\s*(\d+)\s*,\s*num_warps\s*=\s*(\d+)\s*,"
            r"\s*num_stages\s*=\s*(\d+)", src)
        if m:
            bm, bn, bk, w, s = (int(x) for x in m.groups())
            return {"BM": bm, "BN": bn, "BK": bk, "warps": w, "stages": s}
    return None


def _pattern_from_contract(card_dir):
    """contract.yaml 的 `shapes:` 张量形状 → 访存模式（供 floor.py 的 pattern 用）。

    只做**保守**映射：
      · 有 `gate_w: [E,H]` + `w1: [E,I,H]` → MoE 层（layer，混合读写）
      · 有 `w1/w3/w2` → 同上
      · 只有单个输入/输出同形状 → rw_1to1
    返回 (pattern, reason) 或 (None, why)。
    """
    c = card_io.load_contract(card_dir) or {}
    shp = c.get("shapes") or {}
    if not isinstance(shp, dict) or not shp:
        return None, "contract.yaml 没有 shapes 段 —— 推不出访存模式"
    names = {str(k) for k in shp}
    if {"w1", "w2"} & names:
        return "layer", "契约里有 MoE 权重张量（w1/w2/w3）⇒ 层算子"
    if len(shp) >= 2:
        return "rw_1to1", "契约里有多张量 ⇒ 按 1:1 读写（**保守**，可用 --actual 校正）"
    return None, "单张量契约，推不出访问模式"


def build(card_dir, shape=None, from_ledger=False):
    """推导 `roofline_inputs.json` 的内容。返回 (doc, notes)。

    doc 里**实测类字段一律 None**，除非 `from_ledger` 且账本里真有该档位的实测。
    notes 是逐字段的「从哪来 / 缺什么 / 怎么测」，给人和 agent 看。
    """
    card_dir = Path(card_dir)
    notes = []
    shapes = card_io.load_shapes(card_dir) or {}
    if not shapes:
        return None, (["缺 shapes.yaml —— derive 需要档位形状，推不出来"], [])
    # ★ 档位选择：**跳过 CI 自检档**（`tiny` / `smoke` / `ci`）。
    # shapes.yaml 里 tiny 是「同 topk 语义、规模缩小到几秒跑完，不用于性能结论」，
    # 拿它推 roofline 会用错的分母（实测 op-moe-w8a8 tiny 的 I=1024，
    # 真实 I=14336 —— 差 14 倍，binding 会判反）。
    # 优先 decode 档（工作量最大、信号最易暴露），其次第一个非自检档。
    _SHAPES_SKIP = ("tiny", "smoke", "ci", "selfcheck")
    if shape is None:
        cand = [s for s in shapes
                if not any(t in s.lower() for t in _SHAPES_SKIP)]
        cand = cand or list(shapes)
        decode = [s for s in cand if s.lower().startswith("decode")]
        shape = (decode or cand)[0]
        if any(t in shape.lower() for t in _SHAPES_SKIP):
            notes.append("⚠ 只找到 CI 自检档（%s），推出来的形状**不用于性能结论**" % shape)
        else:
            notes.append("档位取 %s（跳过 CI 自检档 %s）"
                         % (shape, ",".join(sorted(set(shapes) - set(cand))) or "无"))
    params = dict((shapes.get(shape) or {}).get("params") or {})
    if not params:
        return None, (["shapes.yaml 的档位 %r 没有 params" % shape], [])

    sib = _sibling_inputs("grouped-gemm")
    skw = dict(sib.get("kwargs") or {})

    # ---- 结构性字段：优先卡内 shapes.yaml，其次同族卡登记 ----
    kw = {}
    for k in ("E", "H", "I", "M", "TOPK"):
        v = params.get(k)
        if v is None:
            v = skw.get(k)
            if v is not None:
                notes.append("%s 取自同族卡 roofline_inputs.json（本卡 shapes.yaml 没有）" % k)
        else:
            notes.append("%s=%s 取自 shapes.yaml[%s].params" % (k, v, shape))
        if v is not None:
            kw[k] = v
    # TOPK 在 shapes.yaml 里有时叫 K
    if "TOPK" not in kw and params.get("K") is not None:
        kw["TOPK"] = params["K"]
        notes.append("TOPK 取自 shapes.yaml 的 K=%s" % params["K"])
    if "I" not in kw and params.get("N") is not None:
        kw["I"] = int(params["N"]) // 2
        notes.append("I 取自 shapes.yaml 的 N//2=%s" % kw["I"])

    # ---- tile ----
    _own_tile = _tile_from_baselines(card_dir)
    tile = _own_tile or None
    if _own_tile:
        notes.append("tile 取自本卡 baselines 的 g1 config")
    elif skw.get("tile"):
        # ★ 同族卡的 tile **只在形状同尺度时才抄**：tile 决定 LDS 与驻留，
        # 抄一张 M=2048 / 2I=1024 的 tile 到 M=1 / 2I=28672 的卡上，
        # binding 会判反（本仓已多次踩过「分母/tile 跨形状混用」）。
        # 只有 H 相同才认为是同算子（H 是 K 维，决定 BK 的整除关系）。
        if skw.get("H") == kw.get("H"):
            tile = dict(skw["tile"])
            notes.append("tile 取自同族卡（H 相同 ⇒ 同算子，可借用）")
        else:
            notes.append("同族卡的 tile 不抄（H 不同 ⇒ 跨形状借用会把 binding 判反）")
    if tile:
        kw["tile"] = tile
    else:
        notes.append("缺 tile（baselines 里没有 `g1=dict(BM=…,BN=…,BK=…,num_warps=…,"
                     "num_stages=…)`，也没有 H 相同的同族卡）—— 必须人填："
                     "tile 决定 LDS/驻留，猜错会把 binding 判反")

    # ---- cu_count ----
    cu = _cu_count()
    if cu:
        kw["cu_count"] = cu
        notes.append("cu_count=%s 取自 constants.yaml:compute.cu_count" % cu)

    # ---- 实测类（默认 null = 未知） ----
    measured = _best_measured_us(card_dir, shape) if from_ledger else None
    if measured is not None:
        notes.append("measured_us=%.2f 取自 runs/loop（可 claim 的最小值）" % measured)
    else:
        notes.append("measured_us=null（未知，不是 0）—— 测法：跑一次基线 "
                     "`loop.py -C <卡> run <tag>` 后加 --from-ledger 重生成")
    kw["measured_us"] = round(measured, 2) if measured else None
    kw["achievable_tf"] = None
    kw["achievable_basis"] = "unknown"
    kw.setdefault("route_counts", None)
    notes.append("achievable_tf=null —— 测法：`python3 -I "
                 "Plugins/ops/skills/op-roofline/tools/calibrate_bf16_peak.py`"
                 "（同形状 dense 实测可达；标称峰值不许当分母）")
    notes.append("route_counts=null —— 测法：跑一遍卡内 build_inputs + gate，"
                 "对 expert id 做 bincount；不给则模型按均匀路由假设（会标注）")

    doc = {
        "schema": 1,
        "model": "grouped-gemm",
        "card": card_dir.name,
        "note": "由 scripts/roofline_inputs.py 从卡内登记推导。实测类字段为 null = 未知，"
                "不是 0；补实测后重跑 derive.py 才发布定量上限。",
        "kwargs": {
            "E": kw.get("E"), "H": kw.get("H"), "I": kw.get("I"),
            "M": kw.get("M"), "TOPK": kw.get("TOPK"),
            "route_counts": kw.get("route_counts"),
            "tile": kw.get("tile"), "cu_count": kw.get("cu_count"),
            "achievable_tf": kw.get("achievable_tf"),
            "achievable_basis": kw.get("achievable_basis"),
            "measured_us": kw.get("measured_us"),
            "measured_source": ("runs/loop best（scripts/roofline_inputs.py --from-ledger）"
                                if measured else None),
        },
        "shapes": {shape: {"M": kw.get("M"), "measured_us": kw.get("measured_us")}},
    }
    return doc, notes


def missing_required(doc):
    """模型**必填**且当前为 null 的字段（derive 会 TypeError/SystemExit 的那些）。"""
    kw = (doc or {}).get("kwargs") or {}
    req = ("E", "H", "I", "M", "TOPK", "tile", "cu_count")
    return [k for k in req if kw.get(k) in (None, "", {})]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--card", required=True)
    ap.add_argument("--shape", default=None, help="shapes.yaml 的档位名；缺省第一个")
    ap.add_argument("--write", action="store_true", help="写 <卡>/roofline_inputs.json")
    ap.add_argument("--from-ledger", action="store_true",
                    help="measured_us 取 runs/loop 里可 claim 的最小实测")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    doc, notes = build(a.card, a.shape, from_ledger=a.from_ledger)
    if doc is None:
        for n in notes:
            print("✗ %s" % n, file=sys.stderr)
        return 1
    miss = missing_required(doc)
    if a.json:
        print(json.dumps({"doc": doc, "notes": notes, "missing_required": miss},
                         ensure_ascii=False, indent=2))
    else:
        print("推导结果（%s）：" % a.card)
        for n in notes:
            print("  · %s" % n)
        if miss:
            print("\n✗ 仍缺必填字段：%s —— 这些推不出来，必须人补"
                  % ", ".join(miss))
        else:
            print("\n✓ 必填字段齐了")
        if a.write and not miss:
            print("\n将写入 %s" % (Path(a.card) / "roofline_inputs.json"))
    if a.write:
        if miss:
            print("✗ 缺必填字段 %s，拒写（写出来 derive 照样 rc=1）" % ", ".join(miss),
                  file=sys.stderr)
            return 1
        p = Path(a.card) / "roofline_inputs.json"
        p.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                     encoding="utf-8")
        print("\n已写 %s" % p)
        print("下一步：python3 -I %s grouped_gemm -C %s --shape %s"
              % (SKILLS / "op-roofline" / "derive.py", a.card,
                 (doc.get("shapes") and next(iter(doc["shapes"]))) or "<shape>"))
    return 0 if not miss else 1


if __name__ == "__main__":
    sys.exit(main())
