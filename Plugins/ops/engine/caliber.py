#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""五元组（caliber stamp）—— 让「这个数能不能和那个数比」变成可判定的。

为什么要有它
------------
2026-12-01 一天里 4 个数据伪影，每个都缺五元组里的一元：

    uuid 撞车            → 缺「口径」        （同一个 door 两条数，分不清是哪档）
    note 与字段矛盾      → 缺「口径」        （写死 event_isolated，实际 event_batched）
    iters=rounds(5)      → 缺「口径」        （分母未知，置信度无法判断）
    A 臂被 final_stats 覆盖 → 缺「代码 md5」  （跑的是两份不同文件，一对 md5 就露馅）

核心原则：**缺字段 = 不可比较 = 拒收**，不是警告。比较器 `scripts/compare_bench.py`
只认 `caliber.sha256`，而指纹只覆盖影响可比性的字段（不含时间/sclk）。
"""
from __future__ import annotations

import hashlib
import json
import re
import socket
import subprocess
from datetime import datetime
from pathlib import Path

#: 指纹覆盖的字段。**改这里等于改口径定义** —— 必须同步改比较器与测试。
FINGERPRINT_KEYS = ("mode", "iters", "warmup", "flush", "sync", "wrapper", "time_source")

#: HCU 超过这个百分比就算「窗口不干净」（与 DISPATCH-19 §2 同阈值）
CONTENTION_PCT = 20


def _run(cmd, timeout=15):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else ""
    except Exception:                                  # noqa: BLE001
        return ""


def sclk_mhz(device="0"):
    """实测 sclk（MHz）。读不到返回 None —— **不猜**。"""
    out = _run(["hy-smi", "-a", "-d", str(device)])
    m = re.search(r"sclk clock level:\s*\d+\s*\((\d+)Mhz\)", out)
    return int(m.group(1)) if m else None


def hcu_sample(device="0"):
    """一次 HCU 占用率（整数 %）。读不到返回 None。"""
    out = _run(["hy-smi"])
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 7 and parts[0] == str(device):
            try:
                return int(float(parts[6].rstrip("%")))
            except ValueError:
                return None
    return None


def file_sha256(p):
    """文件内容的 sha256；不存在返回 None。"""
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except OSError:
        return None


def caliber_fingerprint(cal):
    """口径指纹：**只**对影响可比性的字段做 sha，不含时间/sclk/机器。"""
    body = {k: cal.get(k) for k in FINGERPRINT_KEYS}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def make_stamp(*, mode, iters, warmup=10, flush="outside_event_pair",
               sync="end_only", wrapper="as-is", time_source="cuda_event",
               impl_path=None, bench_path=None, impl_sha256=None,
               variant=None, base_value_us=None, base_stamp_sha=None,
               host=None, device="0", t0=None, t1=None, hcu_samples=None):
    """按 PLAN-CALIBER-STAMP §1 组装五元组。

    `impl_sha256` 可直接给（调用方已经算过），否则从 `impl_path` 现算。
    """
    demo = datetime.now().astimezone()

    def _iso(t):
        if t is None:
            return None
        return (t if isinstance(t, str) else t.astimezone().isoformat())

    cal = {
        "mode": str(mode or "unknown"),
        "iters": int(iters or 0),
        "warmup": int(warmup or 0),
        "flush": str(flush),
        "sync": str(sync),
        "wrapper": str(wrapper),
        "time_source": str(time_source),
    }
    cal["sha256"] = caliber_fingerprint(cal)

    if impl_sha256 is None:
        impl_sha256 = file_sha256(impl_path) if impl_path else None

    samples = list(hcu_samples or [])
    dirty = any(s is not None and s > CONTENTION_PCT for s in samples)
    t_end = t1 or demo
    dur = None
    if t0 is not None and t1 is not None:
        try:
            dur = max(0, int((t1 - t0).total_seconds())) if not isinstance(t0, str) else None
        except Exception:                              # noqa: BLE001
            dur = None

    return {
        "caliber": cal,
        "code": {
            "impl_file": Path(impl_path).name if impl_path else None,
            "impl_sha256": impl_sha256,
            "bench_sha256": file_sha256(bench_path) if bench_path else None,
        },
        "env": {
            "host": host or socket.gethostname(),
            "device": str(device),
            "sclk_mhz": sclk_mhz(device),
            "sclk_source": "hy-smi",
            "hcu_samples": samples,
            "torch": _version("torch"),
            "hip": _hip_version(),
        },
        "window": {
            "start": _iso(t0),
            "end": _iso(t_end),
            "duration_s": dur,
            "contention": "dirty" if dirty else "clean",
            "reason": ("采样 %d 次，最大 HCU=%s%%"
                       % (len(samples), max([s for s in samples if s is not None], default="?"))),
        },
        "denominator": {
            "variant": variant,
            "value_us": base_value_us,
            "stamp_sha256": base_stamp_sha,
        },
    }


def _version(mod):
    try:
        m = __import__(mod)
        return getattr(m, "__version__", None)
    except Exception:                                  # noqa: BLE001
        return None


def _hip_version():
    out = _run(["hipcc", "--version"], timeout=10)
    m = re.search(r"HIP version:\s*([\w.]+)", out)
    return m.group(1) if m else None


# ------------------------------------------------------------------ 检查

REQUIRED = ("caliber", "code", "env", "window", "denominator")


def missing_stamp(doc):
    """返回缺失的五元组块（空列表 = 齐全）。"""
    return [k for k in REQUIRED if not isinstance((doc or {}).get(k), dict)]


def stamp_problems(doc):
    """五元组内部的必填字段检查（比 missing_stamp 细一层）。"""
    probs = []
    if not isinstance(doc, dict):
        return ["不是 JSON 对象"]
    for k in missing_stamp(doc):
        probs.append("缺 %s" % k)
        return probs                            # 缺块就不往细里查了
    cal = doc.get("caliber") or {}
    for k in ("mode", "iters", "sha256"):
        if not cal.get(k):
            probs.append("caliber.%s 缺" % k)
    if not (doc.get("code") or {}).get("impl_sha256"):
        probs.append("缺 code.impl_sha256")
    if (doc.get("env") or {}).get("sclk_mhz") is None:
        probs.append("缺 env.sclk_mhz")
    if (doc.get("window") or {}).get("contention") not in ("clean", "dirty"):
        probs.append("缺 window.contention")
    if not (doc.get("denominator") or {}).get("variant"):
        probs.append("缺 denominator.variant")
    return probs
