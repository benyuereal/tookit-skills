#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""grouped_gemm 模型校准脚本 —— 用**真实实测输入**复现任务卡的 8 项验收。

用法（无需 GPU；输入是 2026-12-02 在 node3 上真实测到的数）：
    python3 -I models/_calibrate_grouped_gemm.py            # 跑校准，逐项 PASS/FAIL
    python3 -I models/_calibrate_grouped_gemm.py --json     # 额外打印完整模型输出
    python3 -I models/_calibrate_grouped_gemm.py --write-card  # 写 <卡>/roofline.json

输入来源（每个数都带 provenance，构造数不许写成实测）：
  * 形状        : op-moe-layer-l1 卡 pub-2048，E=8 H=1024 I=512 M=2048 TOPK=2
  * route_counts: 2026-12-02 实测（node3/GPU0，_common.build_inputs(seed=0) + 卡内
                  _gate_route 跑一遍后读 counts；和=4096，实测值见下方常量）
  * gemm1 耗时  : 95.8 µs（opt task-4 报告 graph replay，moe-layer-l1 gemm1 单 kernel）
  * 同形状 dense: 213.9 TF（opt task-4 报告 graph replay 自测；**不是**大形状峰值 279）
  * tile/stage 全平: opt task-4 的 6 组扫描 + model-a 复核（4 组，batch 均值中最好的一组
                  也只比当前快 2.2%，没有 >10% 的赢家）
  * A gather    : opt 实测「连续 A 只快 0.84%」⇒ 对照实测（本脚本把它喂给模型做反证）
"""
import argparse
import json
import os
import sys
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "grouped_gemm.py")
REPO_CARD = os.path.normpath(os.path.join(HERE, "..", "..", "op-moe-layer-l1"))

# ---- 真实实测输入（带来源；改数必须重测，不许为了凑验收改）--------------------
SHAPE = dict(E=8, H=1024, I=512, M=2048, TOPK=2)
ROUTE_COUNTS = [488, 522, 524, 537, 515, 504, 483, 523]      # 实测 bincount（和=4096）
TILE = dict(BM=128, BN=128, BK=64, warps=8, stages=2)
CU_COUNT = 64                                                 # multi_processor_count 实测
ACHIEVABLE_TF = 213.9         # 同形状 dense bf16 实测可达（opt 报告，graph replay）
MEASURED_US = 95.8            # gemm1 单 kernel 实测（opt 报告，graph replay）
MEASURED_SOURCE = "opt-report-2026-12-02"
ACHIEVABLE_SOURCE = "opt-report-2026-12-02 (same-shape dense bf16, graph replay)"
# 4 组 tile/stage 扫描（model-a 复核，fresh-process graph batch 均值，含 ~3.7 µs graph 开销）
TILE_SWEEP = [
    {"cfg": "BM128_BN128_BK64_w8_s2(当前)", "measured_us": 95.65},
    {"cfg": "BM128_BN128_BK32_w8_s2", "measured_us": 97.77},
    {"cfg": "BM64_BN128_BK64_w4_s2", "measured_us": 133.61},
    {"cfg": "BM256_BN128_BK32_w8_s2", "measured_us": 108.54},
]
# opt 实测：连续 A 只快 0.84% ⇒ 间接 A = 95.8，连续 A = 95.8×(1-0.0084)
A_LAYOUT_PROBE = {"contiguous_us": round(MEASURED_US * (1 - 0.0084), 4),
                  "indirect_us": MEASURED_US}

EXPECTED = {
    "flops": 8589934592,
    "padding_waste_range": (0.07, 0.09),
    "ctas": 40,
    "cta_per_cu": 0.625,
    "binding": "occupancy",
    "achieved_tf": 89.7,
    "achieved_tf_tol": 0.05,
    "gap": 2.39,
    "gap_tol": 0.10,
    "layer": "implementation",
    "ceiling_tf_range": (85.0, 95.0),
    "launch_ctas": 320,
    "resident_ctas_per_cu": 1,
    "ctas_block_dim": 40,
}


def load_model():
    spec = importlib.util.spec_from_file_location("grouped_gemm_cal", MODEL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def base_kwargs():
    return dict(
        **SHAPE,
        route_counts=ROUTE_COUNTS,
        tile=TILE,
        cu_count=CU_COUNT,
        achievable_tf=ACHIEVABLE_TF,
        measured_us=MEASURED_US,
        achievable_basis="same_shape_measured",
        tile_sweep=TILE_SWEEP,
        a_layout_probe=A_LAYOUT_PROBE,
        measured_source=MEASURED_SOURCE,
        achievable_source=ACHIEVABLE_SOURCE,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="打印完整模型输出")
    ap.add_argument("--write-card", action="store_true",
                    help="把结果写成 <卡>/roofline.json（跨任务契约）")
    ap.add_argument("--card", default=REPO_CARD, help="卡目录（默认 moe-layer-l1）")
    a = ap.parse_args()

    M = load_model()
    r = M.derive_grouped_gemm(**base_kwargs())

    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
        print()

    checks = []

    def chk(name, ok, expected, actual):
        checks.append((name, bool(ok), expected, actual))

    chk("flops == 8589934592", r["flops"] == EXPECTED["flops"],
        EXPECTED["flops"], r["flops"])
    lo, hi = EXPECTED["padding_waste_range"]
    chk("padding_waste ∈ [0.07,0.09]", lo <= r["padding_waste"] <= hi,
        "[%.3f, %.3f]" % (lo, hi), r["padding_waste"])
    chk("ctas == 40", r["ctas"] == EXPECTED["ctas"], EXPECTED["ctas"], r["ctas"])
    chk("cta_per_cu == 0.625", abs(r["cta_per_cu"] - EXPECTED["cta_per_cu"]) < 1e-9,
        EXPECTED["cta_per_cu"], r["cta_per_cu"])
    chk("binding == occupancy", r["binding"] == EXPECTED["binding"],
        EXPECTED["binding"], r["binding"])
    chk("launch_ctas == 320 且 ≥ CU", r["launch_ctas"] == EXPECTED["launch_ctas"]
        and r["launch_ctas"] >= r["cu_count"], EXPECTED["launch_ctas"], r["launch_ctas"])
    chk("resident_ctas_per_cu == 1 < 2", r["resident_ctas_per_cu"] == EXPECTED["resident_ctas_per_cu"],
        EXPECTED["resident_ctas_per_cu"], r["resident_ctas_per_cu"])
    chk("ctas_block_dim == 40（仅对账，不参与判据）", r["ctas_block_dim"] == EXPECTED["ctas_block_dim"],
        EXPECTED["ctas_block_dim"], r["ctas_block_dim"])
    dev = abs(r["achieved_tf"] - EXPECTED["achieved_tf"]) / EXPECTED["achieved_tf"]
    chk("achieved_tf ≈ 89.7 (±5%)", dev <= EXPECTED["achieved_tf_tol"],
        "%.1f±%.0f%%" % (EXPECTED["achieved_tf"], EXPECTED["achieved_tf_tol"] * 100),
        "%.2f" % r["achieved_tf"])
    gdev = abs(r["gap"] - EXPECTED["gap"]) / EXPECTED["gap"]
    chk("gap ≈ 2.39 (±10%)", gdev <= EXPECTED["gap_tol"],
        "%.2f±%.0f%%" % (EXPECTED["gap"], EXPECTED["gap_tol"] * 100), r["gap"])
    chk("layer == implementation", r["layer"] == EXPECTED["layer"],
        EXPECTED["layer"], r["layer"])
    chk("binding/layer 一致：occupancy ⇒ implementation",
        r["binding"] == "occupancy" and r["layer"] == "implementation",
        "occupancy/implementation", "%s/%s" % (r["binding"], r["layer"]))
    ceil_tf = (r.get("ceiling") or {}).get("max_tf_at_current_grid")
    clo, chi = EXPECTED["ceiling_tf_range"]
    chk("ceiling.max_tf_at_current_grid ∈ [90±5]", ceil_tf is not None and clo <= ceil_tf <= chi,
        "[%.1f, %.1f]" % (clo, chi), ceil_tf)
    chk("ceiling.measured_tf == achieved_tf",
        (r.get("ceiling") or {}).get("measured_tf") is not None
        and abs(r["ceiling"]["measured_tf"] - r["achieved_tf"]) < 0.005,
        r["achieved_tf"], (r.get("ceiling") or {}).get("measured_tf"))
    chk("occupancy_floor ≈ 实测（自洽）",
        abs(r["binding_evidence"]["occupancy_floor_us"] - r["binding_evidence"]["measured_us"])
        / r["binding_evidence"]["measured_us"] < 0.05,
        "±5%", "occ_floor=%.2f vs measured=%.2f"
        % (r["binding_evidence"]["occupancy_floor_us"], r["binding_evidence"]["measured_us"]))
    chk("gather 不被模型自己算出", r["gather"]["attributable"] is False,
        False, r["gather"]["attributable"])
    chk("not_accounted 非空 ⇒ withheld_bound", r["withheld_bound"] is True,
        True, r["withheld_bound"])

    # ---- 三条硬纪律的负向自检（证明闸门真的会关，而不是摆设）------------
    nominal = dict(base_kwargs())
    nominal["achievable_basis"] = "nominal"
    rn = M.derive_grouped_gemm(**nominal)
    chk("[纪律1] achievable_basis=nominal ⇒ unknown+withhold",
        rn["binding"] == "unknown" and rn["withheld_bound"] is True,
        "unknown/True", "%s/%s" % (rn["binding"], rn["withheld_bound"]))

    missing = dict(base_kwargs())
    missing["achievable_tf"] = None
    rm = M.derive_grouped_gemm(**missing)
    chk("[纪律1] achievable_tf=None ⇒ unknown 且不回退分母",
        rm["binding"] == "unknown" and rm["achievable_tf"] is None,
        "unknown/None", "%s/%s" % (rm["binding"], rm["achievable_tf"]))
    try:
        M.derive_grouped_gemm(SHAPE["E"], SHAPE["H"], SHAPE["I"], SHAPE["M"],
                              SHAPE["TOPK"], ROUTE_COUNTS, TILE, CU_COUNT,
                              ACHIEVABLE_TF)          # 少传 measured_us
        typed = False
    except TypeError:
        typed = True
    chk("[纪律1] 少传 measured_us ⇒ TypeError（无静默默认）", typed, True, typed)
    chk("[纪律3] gather 不在结构性枚举里",
        "gather" not in getattr(M, "_STRUCTURAL_BINDINGS"),
        "not in _STRUCTURAL_BINDINGS", str(getattr(M, "_STRUCTURAL_BINDINGS")))

    # data caliber (不是验收项，但必须可见)
    chk("route_counts 和 == nslot", sum(ROUTE_COUNTS) == r["nslot"],
        r["nslot"], sum(ROUTE_COUNTS))
    chk("padding 两口径分离（64row 0.078 / block 0.156）",
        abs(r["padding_waste_64row"] - 0.078125) < 1e-6
        and abs(r["padding_waste_block"] - 0.15625) < 1e-6,
        "0.078125 / 0.15625",
        "%s / %s" % (r["padding_waste_64row"], r["padding_waste_block"]))

    print("=" * 96)
    print("grouped_gemm 模型校准 · 真实实测输入 · %s" % os.path.basename(MODEL))
    print("=" * 96)
    print("形状: E=%d H=%d I=%d M=%d TOPK=%d  tile=%s  cu=%d"
          % (SHAPE["E"], SHAPE["H"], SHAPE["I"], SHAPE["M"], SHAPE["TOPK"], TILE, CU_COUNT))
    print("输入: route_counts=%s (和=%d)" % (ROUTE_COUNTS, sum(ROUTE_COUNTS)))
    print("      measured_us=%.1f [%s]  achievable_tf=%.1f [%s]"
          % (MEASURED_US, MEASURED_SOURCE, ACHIEVABLE_TF, ACHIEVABLE_SOURCE))
    print()
    print("关键输出: nslot=%d flops=%d necessary_rows=%d executed_rows=%d"
          % (r["nslot"], r["flops"], r["necessary_rows"], r["executed_rows"]))
    print("          padding_waste=%.6f (块级 %.6f)  ctas=%d  cta_per_cu=%.3f  cu=%d  rounds=%d"
          % (r["padding_waste"], r["padding_waste_block"], r["ctas"],
             r["cta_per_cu"], r["cu_count"], r["rounds"]))
    print("          launch: n_n_tiles=%d launch_ctas=%d resident=%d waves=%d"
          % (r["launch"]["n_n_tiles"], r["launch"]["launch_ctas"],
             r["launch"]["resident_cta_per_cu"], r["launch"]["waves"]))
    print("          achieved_tf=%.2f  achievable_tf=%.2f  gap=%.2f"
          % (r["achieved_tf"], r["achievable_tf"], r["gap"]))
    ce = r["ceiling"]
    print("          ceiling(%s): max_tf_at_current_grid=%.1f  (grid_bound=%.1f / occupancy_bound=%.1f)"
          % (ce["kind"], ce["max_tf_at_current_grid"], ce["grid_bound_tf"],
             ce["occupancy_bound_tf"]))
    print("          formula = %s" % ce["formula"])
    print("          ceiling.measured_tf=%.2f  residual=%.1f%%"
          % (ce["measured_tf"], ce["residual_pct"]))
    print("          upgrade: %s" % ce["upgrade_path"])
    ev = r["binding_evidence"]
    print("          floors: compute=%.2f  padding=%.2f  grid=%.2f µs  measured=%.2f  residual=%.2f"
          % (ev["compute_floor_us"], ev["padding_floor_us"], ev["grid_floor_us"],
             ev["measured_us"], ev["residual"]))
    print("          launch_ctas=%d resident=%d waves=%d | ctas_block_dim=%d（仅对账）"
          % (r["launch_ctas"], r["resident_ctas_per_cu"], r["waves"], r["ctas_block_dim"]))
    print("          binding=%s (%s)  layer=%s" % (r["binding"], r["binding_confidence"],
                                                   r["layer"]))
    print("          binding_reason=%s" % r["binding_reason"])
    print("          layer_why=%s" % r["layer_why"])
    print("          tile_flat=%s  basis=%s" % (r["tile_flat"], r["tile_flat_basis"]))
    print("          gather=%s  withheld_bound=%s  consumer_actions=%s"
          % (r["gather"]["verdict"], r["withheld_bound"], r["consumer_actions"]))
    print()
    print("-" * 96)
    print("%-4s %-52s %-22s %s" % ("", "检查项", "期望", "实际"))
    print("-" * 96)
    nfail = 0
    for name, ok, exp, act in checks:
        if not ok:
            nfail += 1
        print("%-4s %-52s %-22s %s" % ("PASS" if ok else "FAIL", name, str(exp), str(act)))
    print("-" * 96)
    print("%d/%d PASS" % (len(checks) - nfail, len(checks)))

    if a.write_card:
        path = M.write_roofline_json(
            r, a.card, "pub-2048",
            generated_by="op-roofline/models/grouped_gemm.py (calibrate --write-card)")
        print("\nroofline.json 已写出: %s" % path)
        print(open(path, encoding="utf-8").read())

    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
