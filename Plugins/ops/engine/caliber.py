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

核心原则：**缺字段 = 不可比较 = 拒收**，不是警告。比较器 `scripts/tools/compare_bench.py`
只认 `caliber.sha256`，而指纹只覆盖影响可比性的字段（不含时间/sclk）。

测量物身份（2026-12-02 补）
--------------------------
五元组回答「这个数能不能和那个数比」，但**不回答「这份 ISA/二进制是不是量过的那份」**。
hygon `sass_check.py:291-301` 的纪律：源码 sha / 产物 sha 必须与 bench 构建收据一致，
否则 `measured_binary_missing_or_changed`（「旁边同名 .so 不是被采集代码的证据」）。

所以 `code` 块除 `impl_sha256` 外，增加可选 `artifact_sha256`（编译产物 .so/.co 的 sha）。
**它是可选字段**：存量账本没有它，`stamp_problems()` 默认不强制；
需要身份门的调用方显式传 `require_artifact=True`（fail-closed，而不是默认放水）。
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

#: 测量物身份不符的唯一理由码（对齐 hygon sass_check.py:291-301）
ARTIFACT_FAIL = "measured_binary_missing_or_changed"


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
               artifact_path=None, artifact_sha256=None, isa_evidence=None,
               variant=None, base_value_us=None, base_stamp_sha=None,
               host=None, device="0", t0=None, t1=None, hcu_samples=None):
    """按 PLAN-CALIBER-STAMP §1 组装五元组。

    `impl_sha256` 可直接给（调用方已经算过），否则从 `impl_path` 现算。
    `artifact_sha256` / `artifact_path` 是**编译产物身份**（.so/.co），可选；
    给了就进 `code.artifact_sha256` —— ISA 证据必须绑「量过的那份产物」。
    `isa_evidence` 可塞 isa_probe 的 identity/method 摘要（只记录，不参与口径指纹）。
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
    if artifact_sha256 is None:
        artifact_sha256 = file_sha256(artifact_path) if artifact_path else None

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
            # 编译产物身份（可选）：ISA 证据/二进制分析只接受这一份
            "artifact_file": Path(artifact_path).name if artifact_path else None,
            "artifact_sha256": artifact_sha256,
            "isa_evidence": isa_evidence,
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


# ------------------------------------------------------------------ 记录行

#: 记录行里的五元组字段 ← 交付物（bench_std.json）里的取值路径
DOC_PATHS = {
    "caliber_sha256": ("caliber", "sha256"),
    "impl_sha256": ("code", "impl_sha256"),
    "sclk_mhz": ("env", "sclk_mhz"),
    "contention": ("window", "contention"),
    "denominator_variant": ("denominator", "variant"),
    "iters": ("caliber", "iters"),
}


def _nested(d, path):
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _impl_sha256(card):
    """卡内实现文件的 sha256（第一个存在的候选）。"""
    for pat in ("_common.py", "baselines/*.py", "kernels/*"):
        for f in sorted(Path(str(card)).glob(pat)):
            if f.is_file():
                return file_sha256(f)
    return None


def _contention(ab):
    """测量窗口是否无争用。preflight 被跳过或没判空闲 ⇒ None（不猜 clean）。"""
    if not isinstance(ab, dict) or ab.get("preflight_skipped") is True:
        return None
    pf = ab.get("preflight")
    return "clean" if isinstance(pf, dict) and pf.get("idle") is True else None


class FiveTuple:
    """一条 run 记录里的五元组行。

    分工：**交付物优先，缺的由引擎就地补 —— 只补引擎有资格作保的**。
    `caliber_sha256` / `denominator_variant` 只能来自交付物（它们是
    「这份数按什么口径量的」的正式承诺），缺就保持 None。

    为什么需要就地补（2026-12-05）：原先六项全部取自交付物，而交付物只在
    「带 --bench-std 且 cwd 有 results/」时生成 ⇒ 普通 run 五元组恒空 ⇒
    `nextstep.is_first_champion()` 判 False ⇒ champ=None ⇒ 冠军链永久断。
    """

    #: 交付物缺该字段时用的派生器
    DERIVE = {
        "impl_sha256": lambda card, ab: _impl_sha256(card),
        "sclk_mhz": lambda card, ab: sclk_mhz(),
        "contention": lambda card, ab: _contention(ab),
    }

    def __init__(self, card, doc=None, ab=None):
        self.card = card
        self.doc = doc if isinstance(doc, dict) else {}
        self.ab = ab

    def _derive(self, key):
        fn = self.DERIVE.get(key)
        if fn is None:
            return None
        try:
            return fn(self.card, self.ab)
        except Exception:                              # noqa: BLE001
            return None

    def row(self) -> dict:
        out = {}
        for key, path in DOC_PATHS.items():
            v = _nested(self.doc, path)
            out[key] = v if v is not None else self._derive(key)
        return out

    @classmethod
    def of(cls, card, doc=None, ab=None) -> dict:
        return cls(card, doc, ab).row()


# ------------------------------------------------------------------ 检查

REQUIRED = ("caliber", "code", "env", "window", "denominator")


def missing_stamp(doc):
    """返回缺失的五元组块（空列表 = 齐全）。"""
    return [k for k in REQUIRED if not isinstance((doc or {}).get(k), dict)]


def stamp_problems(doc, require_artifact=False):
    """五元组内部的必填字段检查（比 missing_stamp 细一层）。

    `require_artifact=True` 时把「产物身份」也纳入必填：没有 `code.artifact_sha256`
    就判缺 —— 用于「ISA/二进制证据必须绑定量过的那份产物」的调用方。
    默认 False，保持存量账本（裸 impl 五元组）可读。
    """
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
    if require_artifact and not (doc.get("code") or {}).get("artifact_sha256"):
        probs.append("缺 code.artifact_sha256（ISA/二进制证据必须绑定被测产物）")
    if (doc.get("env") or {}).get("sclk_mhz") is None:
        probs.append("缺 env.sclk_mhz")
    if (doc.get("window") or {}).get("contention") not in ("clean", "dirty"):
        probs.append("缺 window.contention")
    if not (doc.get("denominator") or {}).get("variant"):
        probs.append("缺 denominator.variant")
    return probs


def verify_artifact_identity(*, source_path=None, expect_source_sha=None,
                             artifact_path=None, expect_artifact_sha=None):
    """测量物身份门：源码 sha / 产物 sha 必须与构建收据一致。

    返回 `(ok, problems, record)`：
      · ok=False 时 problems 里必含 ``measured_binary_missing_or_changed``；
      · record 是可写进五元组 `code.artifact_sha256` / `code.impl_sha256` 的实测值。
    **fail-closed**：既没给 expect_source_sha 也没给 expect_artifact_sha → 直接 False
    （否则等于没验，和「静默忽略」同类）。
    """
    record = {
        "source_path": str(source_path) if source_path else None,
        "source_sha256": file_sha256(source_path) if source_path else None,
        "artifact_path": str(artifact_path) if artifact_path else None,
        "artifact_sha256": file_sha256(artifact_path) if artifact_path else None,
        "reason": None,
    }
    if not expect_source_sha and not expect_artifact_sha:
        record["reason"] = "用法错误：没有期望 sha，身份门等于没验（fail-closed）"
        return False, [record["reason"]], record

    problems = []
    if expect_source_sha:
        if record["source_sha256"] is None:
            problems.append("源码缺失/读不到：%s" % source_path)
        elif record["source_sha256"] != str(expect_source_sha):
            problems.append("源码 sha 不符：期望 %s… 实际 %s…（改了源码没重编？）"
                            % (str(expect_source_sha)[:12],
                               record["source_sha256"][:12]))
    if expect_artifact_sha:
        if record["artifact_sha256"] is None:
            problems.append("被测产物缺失/读不到：%s（旁边同名 .so 不算证据）"
                            % artifact_path)
        elif record["artifact_sha256"] != str(expect_artifact_sha):
            problems.append("产物 sha 不符：期望 %s… 实际 %s…（被测物不是收据里那个"
                            "构建产物；旁边同名 .so 不算证据）"
                            % (str(expect_artifact_sha)[:12],
                               record["artifact_sha256"][:12]))
    if problems:
        record["reason"] = "%s: %s" % (ARTIFACT_FAIL, "；".join(problems))
        return False, [record["reason"]], record
    return True, [], record
