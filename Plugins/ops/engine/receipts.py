#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""receipts —— 测量收据（receipt）的**唯一实现**：写 / 读 / 校验。

## 它解决什么问题

「允许 agent 自由写脚本」和「任何测量必须走引擎记账」之间的界，**不能划在脚本上**
（黑名单永远漏一个名字：`probe_*.py` 就能绕过 `guard.py` 的 `_EXEC_TARGETS`）。
划在**数字的身份**上：

| 数字 | 来源 | 能否进结论 |
|---|---|---|
| **diagnostic** | 任意脚本、任意工具 | ❌ 不计入 |
| **claimable** | **本模块发的收据** | ✅ |

一句话：**不限制 agent 写什么脚本，限制的是「哪些数字可以变成结论」。**

## 与 PMC 的 `tool_signature` 同构

`hipprof` 那条硬闸门不是"禁止采集"，是"禁止**没有采集痕迹却声称采集过**"。
收据是同一件事：有收据 = 可信；没收据 = 不可信，但**不禁止采集**。

## 收据长什么样

```json
{"schema": 1,
 "receipt_id": "20261202T211724-ab12cd34",
 "issued_by": "loop.py::run",           // 或 "opbench.timeit"
 "card": "op-moe-layer-l1",
 "measure_mode": "event_batched",       // 口径：与参照不同即不可混比
 "shape": "pub-2048",
 "base_variant": "impl-a", "cand_variant": "impl-b",
 "base_ms": 0.1521, "cand_ms": 0.1483,
 "iters": 70, "warmup": 10,
 "env": {"sclk_mhz": 1200, "hcu_pct": 0.0, "device": 6},
 "run_stdout_sha256": "…",              // 与当次测量输出绑定，防"借别人的收据"
 "ts": "2026-12-02T21:17:24"}
```

## 三条不可绕过的性质

1. **只有引擎写得出**：`<卡>/runs/receipts/` 在 `guard.py` 的写权边界里（agent 不能写）。
2. **收据与当次测量绑定**：`run_stdout_sha256` 把收据钉到那次 stdout；
   拿一张旧收据去证一个新的数，对不上。
3. **口径写在收据里**：`measure_mode` 不同 → 消费方必须拒（`caliber_mismatch`）。

## 失败语义（消费方统一用）

| reason | 含义 |
|---|---|
| `receipts_missing` | 整条测量链路从没跑过（`runs/receipts/` 不存在或空）|
| `unbacked_number` | 这个数找不到任何收据（可能来自自建脚本）|
| `caliber_mismatch` | 找到了收据但 `measure_mode` 不一致 |
| `receipt_corrupt` | 收据读不出来 / 缺必需字段 |
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from pathlib import Path

SCHEMA = 1
RECEIPTS_REL = ("runs", "receipts")
#: 收据目录（相对卡根）
REQUIRED_FIELDS = ("schema", "receipt_id", "issued_by", "card", "measure_mode",
                   "base_ms", "cand_ms", "iters", "ts")
#: 数值匹配的相对容差（默认 0.5%）
DEFAULT_TOL = 0.005


# ────────────────────────────────────────────────────────────── 路径
def receipts_dir(card) -> Path:
    return Path(card) / Path(*RECEIPTS_REL)


def _ensure_dir(card) -> Path:
    d = receipts_dir(card)
    d.mkdir(parents=True, exist_ok=True)
    return d


# ────────────────────────────────────────────────────────────── 写
def _new_id() -> str:
    return "%s-%06x" % (time.strftime("%Y%m%dT%H%M%S"), random.randrange(16 ** 6))


def build(*, issued_by: str, card: str, measure_mode: str,
          base_ms=None, cand_ms=None, iters=None, warmup=None,
          shape=None, base_variant=None, cand_variant=None,
          env=None, decision=None, run_stdout: str | None = None,
          extra: dict | None = None) -> dict:
    """构造一张收据（**不落盘**；落盘用 `write`）。纯函数，便于单测。"""
    r = {
        "schema": SCHEMA,
        "receipt_id": _new_id(),
        "issued_by": str(issued_by),
        "card": str(card),
        "measure_mode": str(measure_mode),
        "shape": shape,
        "base_variant": base_variant,
        "cand_variant": cand_variant,
        "base_ms": base_ms,
        "cand_ms": cand_ms,
        "iters": iters,
        "warmup": warmup,
        "env": dict(env or {}),
        "decision": decision,
        # 把收据钉到当次测量输出：借旧收据证新数会对不上
        "run_stdout_sha256": (hashlib.sha256(run_stdout.encode("utf-8", "replace"))
                              .hexdigest() if run_stdout is not None else None),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if extra:
        r["extra"] = extra
    return r


def write(card, receipt: dict) -> Path:
    """落盘一张收据。**调用者只能是引擎**（guard 的写权边界保证）。

    返回收据路径。写失败抛异常（fail-closed：没有收据就没有 claimable 数）。
    """
    missing = [f for f in REQUIRED_FIELDS if f not in receipt]
    if missing:
        raise ValueError("收据缺必需字段：%s" % ", ".join(missing))
    d = _ensure_dir(card)
    p = d / ("%s.json" % receipt["receipt_id"])
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    os.replace(tmp, p)                 # 原子落盘，防读到半个文件
    return p


# ────────────────────────────────────────────────────────────── 读
def paths(card) -> list:
    d = receipts_dir(card)
    if not d.is_dir():
        return []
    return sorted(d.glob("*.json"))


def load_all(card) -> tuple:
    """读全部收据。返回 (receipts, problems)。

    坏收据**不静默跳过** —— 记进 problems，消费方据此拒绝。
    """
    out, problems = [], []
    for p in paths(card):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            problems.append({"path": str(p), "reason": "receipt_corrupt",
                             "reason_detail": "%s: %s" % (type(e).__name__, e)})
            continue
        miss = [f for f in REQUIRED_FIELDS if f not in d]
        if miss:
            problems.append({"path": str(p), "reason": "receipt_corrupt",
                             "reason_detail": "缺字段 %s" % ", ".join(miss)})
            continue
        if d.get("schema") != SCHEMA:
            problems.append({"path": str(p), "reason": "receipt_corrupt",
                             "reason_detail": "schema=%r（期望 %d）" % (d.get("schema"), SCHEMA)})
            continue
        out.append(d)
    return out, problems


# ────────────────────────────────────────────────────────────── 校验
def _close(a, b, tol) -> bool:
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    if b == 0:
        return abs(a) <= tol
    return abs(a - b) / abs(b) <= tol


def find_for_number(card, value_ms, *, tol=DEFAULT_TOL,
                    measure_mode=None, issues=None) -> list:
    """找能支撑 `value_ms` 的收据。返回匹配的收据列表（空 = 无支撑）。

    `measure_mode` 给了就**只认同口径**的收据；不一致的收据会被记进 issues
    （reason=`caliber_mismatch`），从而让消费方区分"没测过"和"测过但口径不同"。
    """
    recs, problems = load_all(card)
    if issues is not None:
        issues.extend(problems)
    hits = []
    for r in recs:
        vals = [r.get("base_ms"), r.get("cand_ms")]
        matched = any(_close(value_ms, v, tol) for v in vals if v is not None)
        if not matched:
            continue
        if measure_mode and str(r.get("measure_mode")) != str(measure_mode):
            if issues is not None:
                issues.append({"path": r.get("receipt_id"), "reason": "caliber_mismatch",
                               "reason_detail": "收据 measure_mode=%r，本次=%r"
                                      % (r.get("measure_mode"), measure_mode),
                               "value_ms": value_ms})
            continue
        hits.append(r)
    return hits


def check_number(card, value_ms, *, tol=DEFAULT_TOL, measure_mode=None,
                 what="") -> dict:
    """一个数能不能 claim。返回 `{ok, reason, why, receipts}`。

    reason ∈ ok / receipts_missing / unbacked_number / caliber_mismatch
    """
    issues = []
    hits = find_for_number(card, value_ms, tol=tol,
                           measure_mode=measure_mode, issues=issues)
    if hits:
        return {"ok": True, "reason": "ok", "reason_detail": "", "receipts": hits,
                "value_ms": value_ms}
    # 有没有"口径不同因此被排除"的收据？有就报 caliber_mismatch（更准确）
    cal = [i for i in issues if i.get("reason") == "caliber_mismatch"]
    if cal:
        return {"ok": False, "reason": "caliber_mismatch",
                "reason_detail": "该数只找到口径不一致的收据：%s" % cal[0]["reason"],
                "receipts": [], "value_ms": value_ms}
    if not paths(card):
        return {"ok": False, "reason": "receipts_missing",
                "reason_detail": "runs/receipts/ 不存在或为空 —— 这条测量链路从没跑过引擎",
                "receipts": [], "value_ms": value_ms}
    return {"ok": False, "reason": "unbacked_number",
            "reason_detail": "找不到任何收据支撑这个数（±%.2f%%）%s"
                   % (tol * 100, ("；上下文：" + what) if what else ""),
            "receipts": [], "value_ms": value_ms}


def directory_digest(card) -> dict:
    """收据目录的指纹：给"删收据目录"这类破坏一个可机检的记录。"""
    d = receipts_dir(card)
    if not d.is_dir():
        return {"exists": False, "count": 0, "sha256": None}
    h = hashlib.sha256()
    n = 0
    for p in sorted(d.glob("*.json")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
        n += 1
    return {"exists": True, "count": n, "sha256": h.hexdigest()}


# ────────────────────────────────────────────────────────────── 报告数字抽取
_NUM_UNIT = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*"
    r"(ms|µs|us|微秒|毫秒|GB/s|GBps|TFLOPS|TF|%|倍)")
#: 这些单位换算成 ms（用于统一比较）
_TO_MS = {"ms": 1.0, "毫秒": 1.0, "µs": 1e-3, "us": 1e-3, "微秒": 1e-3}


def extract_timing_numbers(text: str) -> list:
    """从报告正文抽「带时间单位的数字」，返回 [(原文, 换算后ms, 行号)]。

    **只抽时间类**（ms/µs）：带宽/算力/百分比不是"测量结论"的等价物，
    它们的溯源自有一套（ROOFLINE/PMC 证据），这里不混。
    标了 `[diag]` 的行跳过（诊断数允许无收据）。
    """
    out = []
    for i, line in enumerate((text or "").splitlines(), 1):
        if "[diag]" in line or "diagnostic" in line.lower():
            continue
        for m in _NUM_UNIT.finditer(line):
            v, unit = float(m.group(1)), m.group(2)
            if unit not in _TO_MS:
                continue
            out.append((m.group(0), v * _TO_MS[unit], i))
    return out


__all__ = [
    "SCHEMA", "RECEIPTS_REL", "REQUIRED_FIELDS", "DEFAULT_TOL",
    "receipts_dir", "build", "write", "paths", "load_all",
    "find_for_number", "check_number", "directory_digest",
    "extract_timing_numbers",
]
