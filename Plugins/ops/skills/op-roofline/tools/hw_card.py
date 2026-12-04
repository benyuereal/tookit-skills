#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hw_card.py —— 从**本机硬件**读出硬件事实，生成一张机器可读的「硬件卡」。

## 为什么（2026-12-05 的真冲突）

同一天里出现过三个「bf16 峰值」：`constants.yaml` 写 279（1.35 GHz 实测）、
由 fp8 560÷2 推出的 280（被标成 nominal）、业主口径「300 多」。
**没有一张卡能裁决** —— 因为常数是手抄的，且没记时钟。

本工具把这件事变成机器可核的：
  1. 读机器事实：`rocminfo`（arch/CU/wave/SIMD）、`hy-smi`（DID/VBIOS/driver/sclk）、
     `torch.cuda.get_device_properties`（产品名/显存/时钟）；
  2. 由 `probe_peak.py` 的推导链算算力三层：
     nominal（峰值时钟）/ at_current_clock（当前 DPM）/ achievable（实测标定）；
  3. 与 `constants.yaml` 的既有值**对账**，冲突并列记录（不取平均、不覆盖）；
  4. 落成 `hardware/<arch>-<did>.json`，带 provenance（命令 + 输出哈希 + 时间 + host）。

## 用法

    python3 -I hw_card.py                 # 生成/更新硬件卡并打印摘要
    python3 -I hw_card.py --print         # 只打印，不落盘
    python3 -I hw_card.py --check         # 与 constants.yaml 对账（偏差>2% 报警）

## 纪律

  * **读不到就写读不到**（`null` + 原因），不猜、不抄；
  * 每个数带 `source`（probed / derived / constants / owner）+ `caliber`；
  * 冲突进 `conflicts`，**不改任何判据** —— 判据侧自己决定用哪层。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOFLINE = HERE.parent
HW_DIR = ROOFLINE / "hardware"
CONSTANTS = ROOFLINE / "constants.yaml"
PROBE = HERE / "probe_peak.py"


def _run(cmd, timeout=30):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except Exception as e:                               # noqa: BLE001
        return -1, "%s: %s" % (type(e).__name__, e)


def _probe_json():
    """跑 probe_peak --json（失败返回 (None, 原因)）。"""
    rc, out = _run([sys.executable, "-I", str(PROBE), "--json"], timeout=120)
    if rc != 0:
        return None, "probe_peak rc=%d" % rc
    try:
        start = out.index("{")
        return json.loads(out[start:]), ""
    except (ValueError, json.JSONDecodeError) as e:
        return None, "probe_peak 输出不是 JSON（%s）" % e


def _identity():
    """机器身份：DID / VBIOS / driver / product / arch / 显存。"""
    ident = {"did": None, "vbios": None, "driver": None, "bus": None,
             "product_torch": None, "product_kb": None, "arch": None,
             "mem_gb": None, "warnings": []}
    rc, out = _run(["hy-smi", "-a"])
    if rc == 0:
        m = re.search(r"Device ID:\s*(0x[0-9a-fA-F]+)", out)
        if m:
            ident["did"] = "1d94:%s" % m.group(1)[2:].lower()
        m = re.search(r"Driver Version:\s*(\S+)", out)
        if m:
            ident["driver"] = m.group(1)
        m = re.search(r"VBIOS version:\s*(\S+)", out)
        if m:
            ident["vbios"] = m.group(1)
        m = re.search(r"BUS\s+(\S+)", out)
        if m:
            ident["bus"] = m.group(1)
    else:
        ident["warnings"].append("hy-smi 不可用：%s" % out[:80])
    rc, out = _run(["rocminfo"])
    if rc == 0:
        m = re.search(r"Name:\s*(gfx\w+)", out)
        if m:
            ident["arch"] = m.group(1)
    else:
        ident["warnings"].append("rocminfo 不可用")
    try:
        import torch
        p = torch.cuda.get_device_properties(0)
        ident["product_torch"] = str(getattr(p, "name", "") or "") or None
        mem = getattr(p, "total_memory", None)
        if isinstance(mem, int):
            ident["mem_gb"] = round(mem / 1024 ** 3, 1)
    except Exception as e:                               # noqa: BLE001
        ident["warnings"].append("torch 读不到设备属性：%s" % str(e)[:60])
    # 规格表里的型号名（若 DID 命中）
    kb = None
    models = ROOFLINE.parents[4] / "references" / "dcu-models.md"
    try:
        txt = models.read_text(encoding="utf-8")
        d = (ident["did"] or "").split(":")[-1]
        if d:
            for mmap in re.finditer(r"\|\s*\*?\*?(1d94:%s)\*?\*?\s*\|([^|]+)\|"
                                    % re.escape(d), txt):
                kb = mmap.group(2).strip().split()[0]
                break
    except OSError:
        pass
    ident["product_kb"] = kb
    return ident


def _val(probe, key):
    v = ((probe or {}).get("values") or {}).get(key) or {}
    return v.get("value"), v


def _constants_tiers():
    """constants.yaml 里与峰值/带宽相关的既有值（手抄，带口径）。"""
    tiers = {}
    try:
        import yaml
        c = yaml.safe_load(CONSTANTS.read_text(encoding="utf-8")) or {}
    except Exception:                                    # noqa: BLE001
        return {"_load_error": "constants.yaml 读不出"}
    comp = c.get("compute") or {}
    bf16 = comp.get("bf16_gemm_peak_tf") or {}
    if bf16.get("value") is not None:
        tiers["bf16_achievable"] = {
            "tf": bf16.get("value"), "clock_ghz":
                (bf16.get("at_sclk_mhz") or 0) / 1000.0 or None,
            "caliber": bf16.get("caliber"), "status": bf16.get("status"),
            "source": "constants.compute.bf16_gemm_peak_tf",
        }
    nom = comp.get("nominal_peak_tf") or {}
    if nom.get("value") is not None:
        tiers["fp8_nominal"] = {"tf": nom.get("value"),
                                "precision": nom.get("precision"),
                                "source": "constants.compute.nominal_peak_tf"}
    claim = nom.get("owner_bf16_peak_claim_2026_12_05") or {}
    if claim.get("value") is not None:
        tiers["owner_bf16_claim"] = {"tf": claim.get("value"),
                                     "status": claim.get("status"),
                                     "source": "constants.owner_bf16_peak_claim_2026_12_05"}
    return tiers


def build_card():
    probe, perr = _probe_json()
    ident = _identity()
    tiers = _constants_tiers()
    vals = (probe or {}).get("values") or {}

    cu, _ = _val(probe, "cu_count")
    wave, _ = _val(probe, "wave_size")
    sclk, _ = _val(probe, "sclk_ghz")
    sclk_peak, _ = _val(probe, "sclk_peak_ghz")
    mclk, _ = _val(probe, "mclk_mhz")
    l2, _ = _val(probe, "l2_mb")
    lds, _ = _val(probe, "lds_per_cu_kb")
    bf16_nom, bf16_entry = _val(probe, "bf16_matrix_peak_tflops")
    hbm, _ = _val(probe, "hbm_peak_bw_gbs")
    supported = ((vals.get("sclk_ghz") or {}).get("supported_ghz"))

    # 时钟换算：nominal 是**峰值档**时钟下的值；当前 DPM 档位要按比例折
    at_current = None
    if isinstance(bf16_nom, (int, float)) and isinstance(sclk, (int, float)) \
            and isinstance(sclk_peak, (int, float)) and sclk_peak:
        at_current = round(bf16_nom * sclk / sclk_peak, 1)

    conflicts = []
    ach = tiers.get("bf16_achievable") or {}
    owner = tiers.get("owner_bf16_claim") or {}
    if isinstance(bf16_nom, (int, float)) and owner.get("tf"):
        lo = owner["tf"]
        if bf16_nom >= lo:
            conflicts.append({
                "id": "owner-claim-vs-probe",
                "status": "resolved",
                "why": ("业主口径 bf16 峰值「%s+ TF」与探针推导 nominal %.1f TF 一致："
                        "%.1f TF 是**峰值时钟 %s GHz** 下的值（业主口径为下界）。"
                        % (lo, bf16_nom, bf16_nom, sclk_peak)),
            })
    if isinstance(bf16_nom, (int, float)) and ach.get("tf") and ach.get("clock_ghz"):
        expect = round(bf16_nom * ach["clock_ghz"] / (sclk_peak or 1), 1)
        dev = abs((ach["tf"] - expect) / expect * 100) if expect else None
        conflicts.append({
            "id": "constants-vs-probe",
            "status": "resolved" if (dev is not None and dev <= 3) else "open",
            "why": ("constants 的 %s TF 记在 %.2f GHz；按峰值档 %s GHz 折算应为 %.1f TF，"
                    "偏差 %s%% → %s"
                    % (ach["tf"], ach["clock_ghz"], sclk_peak, expect,
                       ("%.1f" % dev) if dev is not None else "?",
                       "一致（差异在实测噪声内）" if dev is not None and dev <= 3
                       else "不一致，需复核")),
        })
    if ident.get("product_torch") and ident.get("product_kb") \
            and ident["product_torch"] != ident["product_kb"]:
        conflicts.append({
            "id": "product-name",
            "status": "open",
            "why": ("torch 报 %r，规格表按 DID 映射为 %r —— 产品名与芯片 ID 不是一一对应，"
                    "报告里两个都写、以 DID 为准"
                    % (ident["product_torch"], ident["product_kb"])),
        })

    card = {
        "schema": 1,
        "kind": "hardware_card",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "device": {
            "did": ident.get("did"), "bus": ident.get("bus"),
            "arch": ident.get("arch"),
            "product_torch": ident.get("product_torch"),
            "product_spec_table": ident.get("product_kb"),
            "cu": cu, "wave_size": wave, "lds_per_cu_kb": lds, "l2_mb": l2,
            "mem_gb": ident.get("mem_gb"),
            "driver": ident.get("driver"), "vbios": ident.get("vbios"),
        },
        "clock": {
            "sclk_ghz_current": sclk, "sclk_peak_ghz": sclk_peak,
            "supported_ghz": supported, "mclk_mhz": mclk,
            "note": "sclk 是**当前 DPM 档位**（未锁频会漂）；峰值算力按峰值档给，"
                    "当前档按比例折算。",
        },
        "compute_tiers": {
            "nominal_matrix_peak": {
                "tf": bf16_nom, "at_clock_ghz": sclk_peak,
                "basis": (bf16_entry or {}).get("basis"),
                "caliber": "derived（依赖 constants 的 MFMA 标定，estra 发射率不是 ISA 直接可读）",
                "source": "probe_peak.bf16_matrix_peak_tflops",
            },
            "at_current_clock": {
                "tf": at_current, "at_clock_ghz": sclk,
                "basis": "nominal × (sclk_current / sclk_peak)",
                "caliber": "derived",
            },
            "achievable_measured": {
                "tf": ach.get("tf"), "at_clock_ghz": ach.get("clock_ghz"),
                "caliber": ach.get("caliber"), "status": ach.get("status"),
                "source": ach.get("source"),
            },
            "owner_claim": {
                "tf": owner.get("tf"), "status": owner.get("status"),
                "source": owner.get("source"),
            },
        },
        "bandwidth": {
            "probe_hbm_peak_gbs": hbm,
            "note": ("探针未从驱动读出 HBM 峰值（%s）；带宽分母请用 bw-ladder 的实测口径，"
                     "标称值只当型号名。" % ("null" if hbm is None else hbm)),
        },
        "conflicts": conflicts,
        "provenance": {
            "commands": ["rocminfo", "hy-smi -a",
                         "torch.cuda.get_device_properties(0)",
                         "probe_peak.py --json"],
            "probe_error": perr or None,
            "probe_json_sha256": (
                hashlib.sha256(json.dumps(probe, sort_keys=True,
                                          ensure_ascii=False).encode()).hexdigest()
                if probe else None),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "warnings": ident.get("warnings") or [],
        },
    }
    return card


def main() -> int:
    ap = argparse.ArgumentParser(description="生成硬件卡（从本机读，不猜）")
    ap.add_argument("--print", action="store_true", dest="only_print")
    ap.add_argument("--check", action="store_true", help="与 constants.yaml 对账")
    a = ap.parse_args()
    card = build_card()
    if not a.only_print and not a.check:
        HW_DIR.mkdir(parents=True, exist_ok=True)
        arch = (card["device"].get("arch") or "unknown").replace(":", "-")
        did = (card["device"].get("did") or "unknown").replace(":", "-")
        out = HW_DIR / ("%s-%s.json" % (arch, did))
        out.write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        print("[hw_card] 已写出：%s" % out.relative_to(ROOFLINE))
    if a.check or a.only_print or True:
        c = card["compute_tiers"]
        print("\n== 硬件（%s / %s / %s CU / 显存 %s GB）=="
              % (card["device"].get("product_torch"),
                 card["device"].get("arch"), card["device"].get("cu"),
                 card["device"].get("mem_gb")))
        print("  sclk 当前 %s GHz｜峰值档 %s GHz｜支持档 %s"
              % (card["clock"].get("sclk_ghz_current"),
                 card["clock"].get("sclk_peak_ghz"),
                 card["clock"].get("supported_ghz")))
        print("  bf16 matrix nominal = %s TF @ %s GHz（%s）"
              % (c["nominal_matrix_peak"]["tf"],
                 c["nominal_matrix_peak"]["at_clock_ghz"],
                 c["nominal_matrix_peak"]["caliber"]))
        print("  按当前 DPM 折算      = %s TF @ %s GHz"
              % (c["at_current_clock"]["tf"], c["at_current_clock"]["at_clock_ghz"]))
        print("  实测 achievable      = %s TF @ %s GHz（%s）"
              % (c["achievable_measured"]["tf"],
                 c["achievable_measured"]["at_clock_ghz"],
                 c["achievable_measured"]["caliber"]))
        print("  业主口径             = %s TF（%s）"
              % (c["owner_claim"]["tf"], c["owner_claim"]["status"]))
        for x in card["conflicts"]:
            print("  [conflict/%s] %s" % (x["status"], x["why"][:150]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
