#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""守卫：**执行自由，伪造不自由**。

## 2026-12-02 改版：黑名单 → 写权边界

旧版是黑名单，且只拦两个名字：

    _EXEC_TARGETS = ("ab.py", "acc_probe.py")   # ← 已删

它有两个洞（业主核过 transcript）：
1. **黑名单天生被新名字绕过**：agent 新建 `scripts/probe_kernels.py`、
   `scripts/probe_b2b.py` 一跑就是 4 次测量，`guard` 一次没响。
2. **拦错了东西**：模型自己写分析脚本是**正当需求**（per-kernel 归因、PMC 复现、
   扫参都得写）。一刀切把正当工作也拦死。

所以判据不再绑在**文件身份**上，改绑在**产物**上：

| 动作 | 允许？ |
|---|---|
| 写自己的分析脚本、跑它 | ✅ 随便 |
| 跑 `ab.py` / `acc_probe.py` | ✅ 也允许（但跑出来的数**没有收据**，不可 claim）|
| **写引擎产物**（账本 / 交付物 / 基线 / 知识 / 收据）| ❌ 拒绝 |

一句话：**不限制 agent 写什么脚本，限制的是「哪些数字可以变成结论」。**
没有收据的数字是 diagnostic（可以看、可以说，不能计入结论）；有收据的才 claimable。
收据只能引擎发（见 `engine/receipts.py`）。

## 谁在用

- `Plugin/ops/hooks/ops_gate.py`（PreToolUse，Write/Edit 路径）
- 单测 `Plugins/ops/tests/test_guard.py`
"""
from __future__ import annotations

import re
from pathlib import Path

#: 引擎产物：(相对卡根的目录, 文件名模式)
#: 「文件名模式」为 None 表示该目录下**任何**文件都不许 agent 写。
ENGINE_ARTIFACTS = (
    (("runs", "loop"), "*.jsonl"),        # 账本：只能引擎 append
    (("results",), "bench_std.json"),     # 交付物：只能引擎生成
    (("baselines",), "base.json"),        # 基线：只能 promote 写
    (("knowledge",), "best_known.json"),  # 知识：只能 distill 写
    (("runs", "receipts"), None),         # 收据：只能引擎发
)


class GuardViolation(RuntimeError):
    """命令试图绕过 loop.py 直接测量（**旧语义，已不再拦；保留类型兼容**）。"""


class ArtifactWriteViolation(RuntimeError):
    """agent 试图写引擎产物（伪造账本/交付物/收据）。"""


def _norm(p) -> str:
    """归一化路径：消 `.`/`..`/重复斜杠，统一分隔符。**不解析符号链接**。"""
    s = str(p or "").replace("\\", "/")
    s = re.sub(r"/+", "/", s)
    # 纯文本归一化：折叠 `x/../y`（不碰盘，防 `./runs/loop/../loop/a.jsonl` 绕过）
    parts = []
    for seg in s.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            if parts:
                parts.pop()
            continue
        parts.append(seg)
    return "/" + "/".join(parts)


def find_card_root(path) -> Path | None:
    """从 path 向上找最近的含 `candidates.yaml` 的目录。"""
    try:
        p = Path(path)
        if p.is_file():
            p = p.parent
        p = p.resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    for cand in [p] + list(p.parents):
        try:
            if (cand / "candidates.yaml").is_file():
                return cand
        except OSError:
            continue
    return None


def engine_artifact_reason(path) -> str:
    """这条写入路径是不是引擎产物？是则返回原因（非空），否则返回 ""。

    **双路径判定**：先按词法（挡 `..`），再按 realpath（挡符号链接）。
    只做前者会漏掉 `ln -s runs/loop runs_alias; 写 runs_alias/x.jsonl`。
    """
    why = _artifact_reason_one(path)
    if why:
        return why
    # ---- 第二判：解析符号链接后再判一次 ----
    try:
        rp = Path(str(path)).resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return ""
    lex = _norm(path)
    if _norm(rp) != lex:                       # 解析后有变化 ⇒ 可能走了链接
        return _artifact_reason_one(rp)
    return ""


def _artifact_reason_one(path) -> str:
    """单一（未解析链接的）路径判定。"""
    target = _norm(path)
    card = find_card_root(path)
    # 收据/账本等都在卡内；找不到卡时按"路径里是否出现这些片段"兜底判
    if card is not None:
        card_n = _norm(card)
        if not target.startswith(card_n + "/") and target != card_n:
            return ""                       # 不在卡内 → 不是引擎产物
        rel = target[len(card_n) + 1:] if target != card_n else ""
        rel_parts = rel.split("/") if rel else []
        name = rel_parts[-1] if rel_parts else ""
        parent_rels = ["/".join(rel_parts[:i]) for i in range(1, len(rel_parts))]
        for subdir, pattern in ENGINE_ARTIFACTS:
            sub = "/".join(subdir)
            # 命中该目录（或其子目录）
            hit_dir = any(pr == sub or pr.startswith(sub + "/") for pr in parent_rels) \
                or (rel == sub)
            if not hit_dir:
                continue
            if pattern is None:
                return "engine_artifact_write: %s 是引擎产物目录（%s/），agent 不能写" \
                       % (rel, sub)
            if _fnmatch(name, pattern):
                return "engine_artifact_write: %s 是引擎产物（%s/%s），agent 不能写" \
                       % (rel, sub, pattern)
        return ""
    # 兜底：绝对路径里出现这些片段
    for subdir, pattern in ENGINE_ARTIFACTS:
        sub = "/".join(subdir)
        if "/" + sub + "/" not in target:
            continue
        if pattern is None:
            return "engine_artifact_write: 路径含 %s/（引擎产物目录），agent 不能写" % sub
        if _fnmatch(target.rsplit("/", 1)[-1], pattern):
            return "engine_artifact_write: 路径含 %s/%s（引擎产物）" % (sub, pattern)
    return ""


_HINT = (
    "\n\n这不是「禁止跑」，是「不许伪造」：\n"
    "  · 账本只能由 loop.py run 追加（它会发收据）\n"
    "  · 交付物只能由 loop.py run --deliver 生成\n"
    "  · 收据只能由引擎发（没有收据的数字不能 claim，标 [diag] 即可）\n"
    "你要记的结论请走 loop.py record / run。"
)


def guard_artifact_write(path, *, hint: bool = True) -> None:
    """命中「写引擎产物」时抛 `ArtifactWriteViolation`。**调用方：PreToolUse hook。**"""
    why = engine_artifact_reason(path)
    if why:
        raise ArtifactWriteViolation(why + (_HINT if hint else ""))


# ---------------------------------------------------------------- 旧接口（deprecated）
def guard_no_bench(cmd) -> None:
    """**已废弃，不再拦任何命令**（保留函数只为旧测试/调用点不炸）。

    旧语义是"拦直接跑 bench"，已被证伪：
    - 黑名单绕得过（`probe_*.py`）
    - 且它拦的是执行，而真正该拦的是**伪造产物**
    → 现在由 `guard_artifact_write()` + `engine/receipts.py` 负责。
    """
    return None


def _fnmatch(name, pattern) -> bool:
    """极小的 fnmatch 子集（只支持 `*.ext` 和 `*`），避免 import fnmatch 的意外语义。"""
    if pattern in ("*", None):
        return True
    if pattern.startswith("*."):
        return name.lower().endswith(pattern[1:].lower())
    return name == pattern
