#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""判定字符串的**唯一解释处**。

## 为什么要有这个模块

判定名以 `ACCEPTED` 开头的有好几种，但**不是所有都能当「赢了」用**：

| 判定 | 含义 | 能当冠军/晋升依据吗 |
|---|---|---|
| `ACCEPTED_BITEXACT` | 显著加速且逐位一致 | ✅ |
| `ACCEPTED_NUMERICS` | 显著加速、非逐位 → 须过端到端 | ✅ |
| `ACCEPTED_NUMERICS_PENDING_E2E` | 数对了，端到端未测 | ✅（claim/promote 会继续卡）|
| `ACCEPTED_NO_NUMERICS` | 快了但缺精度证据 | ✅（同上）|
| **`ACCEPTED_VS_TASK_BASELINE`** | **只赢了题目基线，没赢当前最强** | ❌ **不能** |

最后一条由 `loop.py::_downgrade_decision` 产生（2026-12-02 修「假胜利」时加）。

## 为什么要单独一个模块

2026-12-02 实测：`ACCEPTED_VS_TASK_BASELINE` 以 `ACCEPTED` 开头，而全仓有 8 处
`startswith("ACCEPTED")`。其中 `nextstep.py` 的**冠军选择**会把它当真是接受 ——
「假胜利」从判定层堵住了，却从冠军层又漏回来。

**把解释权收在一处**：以后再加 `ACCEPTED_VS_*` 降级判定，只改这个文件。

## 用法

    from decisions import is_accepted, is_weak_baseline
    # loop.py 里：_engine("decisions")
    # nextstep.py 里：_load("decisions")
    # selfdev.py 里：sibling("decisions")
"""

from __future__ import annotations

#: 宽前缀：所有「接受了」类判定的公共前缀
ACCEPTED_PREFIX = "ACCEPTED"

#: 「只赢了题目基线，没赢当前最强」——**不算接受**
WEAK_BASELINE_DECISION = "ACCEPTED_VS_TASK_BASELINE"

#: 明确不算接受的判定（将来加了新的降级判定，加到这里）
NOT_REALLY_ACCEPTED = frozenset({WEAK_BASELINE_DECISION})


def is_weak_baseline(decision) -> bool:
    """`ACCEPTED_VS_TASK_BASELINE`：赢了题目基线，但不是当前最强。"""
    return str(decision or "") == WEAK_BASELINE_DECISION


def is_accepted(decision) -> bool:
    """**真接受**：以 ACCEPTED 开头，且不是弱基线降级判定。

    用于：冠军选择、晋升、atlas 记录、方法状态、batch_standings。
    **不要**用于：`_downgrade_decision` 的输入（那里输入还没降级过）。
    """
    d = str(decision or "")
    if d in NOT_REALLY_ACCEPTED:
        return False
    return d.startswith(ACCEPTED_PREFIX)


def is_accepted_or_calibration(decision) -> bool:
    """`nextstep` 的「这条记录能不能当可用候选」：真接受 或 仅校准。"""
    return is_accepted(decision) or str(decision or "") == "CALIBRATION_ONLY"


__all__ = [
    "ACCEPTED_PREFIX", "WEAK_BASELINE_DECISION", "NOT_REALLY_ACCEPTED",
    "is_weak_baseline", "is_accepted", "is_accepted_or_calibration",
]
