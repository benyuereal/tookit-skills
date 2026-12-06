import argparse
import json
import sys
from pathlib import Path

import yaml
DEFAULT_HW = {
    "vgpr_per_cu": 65536,        # 32-bit VGPR 预算/CU；768-VGPR 模式另算（见 note）
    "wave_size": 64,
    "max_vgpr_per_thread": 256,
    "lds_per_cu_kb": 64,
}
def _load_json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
def _ceil_div(a, b):
    return -(-int(a) // int(b))
def derive(card: Path) -> dict:
    roof = _load_json(card / "roofline.json")
    consts = {}
    for f in (card / "constants.yaml", card / "contract.yaml"):
        try:
            consts.update(yaml.safe_load(f.read_text(encoding="utf-8")) or {})
        except (OSError, ValueError):
            pass
    hw = dict(DEFAULT_HW)
    for k in hw:
        v = consts.get(k)
        if isinstance(v, (int, float)):
            hw[k] = v
    ctx = (roof.get("context") or {})
    launch = ctx.get("launch") or {}
    tile = ctx.get("tile") or {}
    pmc = roof.get("pmc_crosscheck") or {}
    warps = int(tile.get("warps") or 8)
    threads = warps * int(hw["wave_size"])
    measured_us = (roof.get("measured_us")
                   or ((roof.get("binding_evidence") or {}).get("measured_us"))
                   or ((roof.get("ceiling") or {}).get("measured_us")))
    achieved_tf = roof.get("achieved_tf")
    grid_bound_tf = ((roof.get("ceiling") or {}).get("grid_bound_tf")
                     or (roof.get("gaps") or {}).get("compute", {}).get("no"))
    notes = []
    targets = []
    for n in (1, 2, 4):
        budget = int(hw["vgpr_per_cu"]) * 1.0 / (n * threads)
        cap = min(int(budget), int(hw["max_vgpr_per_thread"]))
        targets.append({"cta_per_cu": n,
                        "vgpr_per_thread_max": int(cap),
                        "formula": "vgpr_per_cu/(%d*threads)、上限 %d"
                                   % (n, int(hw["max_vgpr_per_thread"]))})
    cur_vgpr = pmc.get("arch_vgpr_pmc")
    cur_cta = launch.get("resident_cta_per_cu") or launch.get("cta_per_cu")
    notes.append("PMC arch_vgpr=%s；当前 launch cta_per_cu=%s。要达到 2 CTA/CU，"
                 "每线程 VGPR 需 ≤%d（当前 %s）"
                 % (cur_vgpr, cur_cta, int(targets[1]["vgpr_per_thread_max"]),
                    cur_vgpr))
    expected = {}
    if isinstance(measured_us, (int, float)) and isinstance(cur_cta, (int, float)) and cur_cta > 0:
        for n in (2,):
            ideal_us = float(measured_us) * float(cur_cta) / n
            expected["residency_%d" % n] = {
                "ideal_us": round(ideal_us, 2),
                "ideal_speedup": round(float(measured_us) / ideal_us, 3),
                "formula": "measured_us*cta_per_cu/%d（假设线性于驻留，未计流水/带宽饱和）" % n,
            }
        notes.append("占用率模型只是**上限**：实际会被带宽/流水/指令吞吐截断，"
                     "所以候选 expect 取保守值（见的 expected 字段）")
    combos = []
    for bm in (64, 128, 256):
        for bn in (64, 128, 256):
            for w in (4, 8, 16):
                th = w * int(hw["wave_size"])
                acc = bm * bn / th
                est_vgpr = int(acc * 1.5) + 24
                ok2 = est_vgpr <= targets[1]["vgpr_per_thread_max"]
                combos.append({"BM": bm, "BN": bn, "warps": w,
                               "threads": th,
                               "estimated_vgpr_per_thread": est_vgpr,
                               "fits_2_cta_per_cu": bool(ok2)})
    combos = [c for c in combos if c["fits_2_cta_per_cu"]]
    combos.sort(key=lambda c: (c["BM"] * c["BN"], c["warps"]))
    return {
        "card": card.name,
        "hardware": hw,
        "measured": {"achieved_tf": achieved_tf, "measured_us": measured_us,
                     "grid_bound_tf": grid_bound_tf,
                     "arch_vgpr": cur_vgpr, "resident_cta_per_cu": cur_cta,
                     "tile": tile},
        "residency_targets": targets,
        "tile_candidates": combos[:12],
        "expected": expected,
        "notes": notes,
        "discipline": ("参数由公式推导；kernel 代码由 agent 按模板填充。"
                       "本脚本不产出优化实现，也不预置答案"),
    }
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", required=True)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    card = Path(a.card)
    plan = derive(card)
    if a.json:
        print(json.dumps(plan, ensure_ascii=False, indent=1))
        return 0
    print("HIP 参数计划（公式推导，不是优化答案）")
    print("  measured:", json.dumps(plan["measured"], ensure_ascii=False)[:220])
    print("  驻留目标（每线程 VGPR 上限）:")
    for t in plan["residency_targets"]:
        print("    %d CTA/CU → VGPR ≤ %d  (%s)"
              % (t["cta_per_cu"], t["vgpr_per_thread_max"], t["formula"]))
    print("  可行 tile/warps 组合（满足 2 CTA/CU）:")
    for c in plan["tile_candidates"][:8]:
        print("    BM%s/BN%s warps%s threads%d est_vgpr%d"
              % (c["BM"], c["BN"], c["warps"], c["threads"],
                 c["estimated_vgpr_per_thread"]))
    print("  理论上限:", json.dumps(plan["expected"], ensure_ascii=False))
    for n in plan["notes"]:
        print("  note:", n)
    return 0
if __name__ == "__main__":
    sys.exit(main())