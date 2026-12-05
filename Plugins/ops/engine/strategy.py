#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""优化策略分情况路由：先看 **baseline 是什么**，再决定要不要换 HIP。

业主 2026-12-05：
  「如果源码是 CUDA 已经性能很高，或者 hipBLAS，那就没必要换 HIP；
   比如 flash-mla 当然以 flash-mla 为基础去优化，不可能再用 HIP 重写。
   我们得分情况制定优化策略。」

因此「强制 HIP」不能是全局规则，而是**按 baseline 后端分情况**：

| baseline 后端 | 策略 | 做法 |
|---|---|---|
| triton | `hip-rewrite` | Triton 有结构性天花板 → 分段替换/重写为 HIP（本卡） |
| cuda | `port-then-optimize` | 先 hipify 到 DCU，**保持原算法结构**再按 ISA/PMC 优化 |
| hip | `native-tune` | 已经是 HIP → 直接 tile/ISA/PMC 调优 |
| vendor（hipBLASLt/lightop/aiter/rocBLAS…） | `vendor-tune` | 围绕库优化（调用参数/fusion/边界），**不重写 kernel** |

**再加一条性能等级判据（业主 2026-12-05）**：
「如果源码本身是和 hip 一个性能等级的，那就不需要换语言」。
用 achieved/achievable（同形状高质量实现实测可达）衡量：
  · util ≥ 0.7 → 认为已在高性能档（CUDA/HIP/native 优化过的实现）→ **不强制换语言**
  · util < 0.7 且 backend=triton → Triton 结构性天花板 → `hip-rewrite`
  · 阈值可用 `defaults.strategy_threshold` 覆盖（默认 0.7）

读取顺序：卡 `defaults.strategy`（auto 或显式）→ 性能等级（roofline）→ baseline 实现链推断。

"""
import ast
import json
import re
from pathlib import Path

_BACKEND_RULES = (
    ("vendor", ("lightop", "hipblaslt", "hipblas", "aiter", "rocblas",
                "ck_", "marlin")),
    ("triton", ("import triton", "triton.language", "@triton.jit")),
    ("cuda", ("cuda_runtime", "#include <cuda", "cudamalloc", "__global__",
              "cudaMalloc", "cudaLaunch")),
    ("hip", ("hip_runtime", "#include <hip", "hipLaunch", "hipMalloc",
             "__hip_bfloat16")),
)

_STRATEGY_OF = {
    "triton": "hip-rewrite",
    "cuda": "port-then-optimize",
    "hip": "native-tune",
    "vendor": "vendor-tune",
    "unknown": "auto",
}

_STRATEGY_DOC = {
    "hip-rewrite": "Triton 实现有结构性天花板：分段替换/重写为 HIP（先小段后 GEMM），"
                   "并按 ISA/PMC 迭代",
    "port-then-optimize": "CUDA 源码已高性：先 hipify 到 DCU（保持原结构/算法），"
                          "再按 ISA/PMC 做定向优化；**不重写**",
    "native-tune": "已是 HIP 原生实现：直接在 tile/驻留/指令调度上调优（ISA/PMC 驱动）",
    "vendor-tune": "基线是 vendor 库（hipBLASLt/lightop/aiter 等）：围绕库优化"
                   "（调用参数/fusion/边界/组合），**不重写 kernel**",
    "auto": "未判定",
}


def _read(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _impl_chain(card: Path, tag: str, depth: int = 3) -> list:
    """baseline 的实现链：`baselines/<tag>.py` 以及它 import/load 的 .py（最多 depth 跳）。"""
    out, seen = [], set()
    cur = [str(tag)]
    while cur and depth >= 0:
        nxt = []
        for name in cur:
            p = card / "baselines" / (("%s.py" % name) if not name.endswith(".py") else name)
            key = str(p)
            if key in seen or not p.is_file():
                continue
            seen.add(key)
            out.append(p)
            text = _read(p)
            for m in re.finditer(r'["\']([A-Za-z0-9_\-]+)\.py["\']', text):
                nxt.append(m.group(1))
            for m in re.finditer(r'^\s*import\s+([A-Za-z0-9_]+)', text, re.M):
                nxt.append(m.group(1))
        cur = nxt
        depth -= 1
    return out


def _backend_of(texts) -> str:
    """按**代码证据强度**判后端（避免 docstring 里提到 lightop/库名就误判）。

    真臂实测：moe 卡的 impl.py 注释里对比过 lightop 基线 → 旧规则把它判成
    vendor-tune；实际它是 Triton 实现（kernels.py 有多个 @triton.jit）。
    """
    t = "\n".join(texts)
    low = t.lower()
    score = {
        "triton": low.count("@triton.jit") * 3 + low.count("triton.language") * 2,
        "cuda": (low.count("#include <cuda") * 3 + low.count("cudamalloc") * 2
                 + low.count("cudalaunch") * 2),
        "hip": (low.count("#include <hip") * 3 + low.count("hiplaunchkernel") * 2
                + low.count("hipmalloc") * 2),
        "vendor": (low.count("import lightop") * 3 + low.count("lightop.")
                   + low.count("hipblaslt") * 2 + low.count("import aiter") * 3
                   + low.count("aiter.") + low.count("rocblas")),
    }
    # 优先级：triton 结构性证据 > vendor > cuda > hip（triton 主导时请求 HIP 重写）
    for backend in ("triton", "vendor", "cuda", "hip"):
        if score.get(backend, 0) >= 3:
            return backend
    if any(v > 0 for v in score.values()):
        return max(score, key=lambda k: score[k])
    return "unknown"


def detect(card) -> dict:
    """判定本卡的优化策略。返回 {backend, strategy, why, baseline}。"""
    card = Path(str(card))
    doc = {}
    try:
        import yaml
        doc = yaml.safe_load(_read(card / "candidates.yaml")) or {}
    except Exception:                                    # noqa: BLE001
        doc = {}
    defaults = doc.get("defaults") or {}
    decl = str(defaults.get("strategy") or "auto").strip()
    base = {}
    try:
        base = json.loads(_read(card / "baselines" / "base.json") or "{}")
    except ValueError:
        base = {}
    tag = str(base.get("base") or "")
    files = _impl_chain(card, tag) if tag else []
    texts = [_read(p) for p in files] + [
        _read(card / "baselines" / "impl.py"),
        _read(card / "baselines" / "kernels.py"),
        _read(card / "_common.py"), _read(card / "variants.yaml")]
    backend = _backend_of(texts)
    # 回退 1：base tag 名字（如 hip-glm-maxn32 → hip；cuda-* → cuda；triton-* → triton）
    if backend == "unknown" and tag:
        tl = tag.lower()
        for key, be in (("hip", "hip"), ("cuda", "cuda"), ("triton", "triton"),
                        ("lightop", "vendor"), ("hipblas", "vendor"),
                        ("aiter", "vendor")):
            if key in tl:
                backend = be
                break
    # 回退 2：baseline 的证据种类（vendor_library → vendor）
    if backend == "unknown":
        ek = str(base.get("evidence_kind") or "")
        if ek == "vendor_library":
            backend = "vendor"
    # 性能等级（同形状 achievable 口径）：决定「要不要换语言」的硬判据
    perf = {}
    util = None
    try:
        roof = json.loads(_read(card / "roofline.json") or "{}")
        achieved = roof.get("achieved_tf")
        achievable = roof.get("achievable_tf")
        if not achievable:
            # 新 schema：dense reference 优先（与 opt_matrix.achievable_reference 同口径）
            achievable = roof.get("achievable_tf_dense_reference")
        if not achieved:
            achieved = (roof.get("ceiling") or {}).get("measured_tf")
        if isinstance(achieved, (int, float)) and isinstance(achievable, (int, float)) \
                and achievable > 0:
            util = float(achieved) / float(achievable)
        perf = {"achieved_tf": achieved, "achievable_tf": achievable,
                "util": round(util, 3) if util is not None else None,
                "ceiling": (roof.get("ceiling") or {}).get("upgrade_path")}
    except (OSError, ValueError, TypeError):
        pass
    try:
        thr = float(defaults.get("strategy_threshold") or 0.7)
    except (TypeError, ValueError):
        thr = 0.7
    if decl != "auto":
        strategy = decl
    elif backend in ("cuda", "hip", "vendor"):
        strategy = _STRATEGY_OF.get(backend, "auto")
    elif backend == "triton":
        # 源码已在高性能档（≥阈值）→ 不换语言；否则 Triton 结构性天花板 → hip-rewrite
        if util is not None and util >= thr:
            strategy = "native-tune"
        else:
            strategy = "hip-rewrite"
    else:
        strategy = _STRATEGY_OF.get(backend, "auto")
    if util is not None and backend == "triton" and util >= thr \
            and strategy == "hip-rewrite":
        strategy = "native-tune"
    return {
        "backend": backend,
        "strategy": strategy,
        "why": _STRATEGY_DOC.get(strategy, ""),
        "baseline": {"tag": tag, "files": [str(p.name) for p in files]},
        "performance": perf,
        "threshold": thr,
        "declared": decl,
        "means": {
            "hip-rewrite": "分段替换/重写为 HIP",
            "port-then-optimize": "hipify 后按原结构优化",
            "native-tune": "ISA/PMC 调优",
            "vendor-tune": "围绕库优化（调用/fusion/边界）",
            "auto": "需人工指定 defaults.strategy",
        }.get(strategy, ""),
    }


def force_hip(card) -> bool:
    """只有 `hip-rewrite` 策略才强制语言为 hip。"""
    return detect(card).get("strategy") == "hip-rewrite"


def summary(card) -> str:
    d = detect(card)
    return ("策略=%s（baseline 后端 %s：%s）—— %s"
            % (d["strategy"], d["backend"],
               (d.get("baseline") or {}).get("tag") or "?", d.get("why") or ""))
