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


#: 「首轮冠军」的判定名白名单（★ 死锁 C 修复，2026-12-03）。
#:
#: ## 它回答什么问题
#:
#: **全新卡**（knowledge/best_known.json 为空、只有题面基线）第一次赢了题面基线时，
#: `loop.py::_downgrade_decision` 会把它降级成 `ACCEPTED_VS_TASK_BASELINE` —— 这是
#: 「防假胜利」的正确设计（只赢题面基线不等于赢当前最强）。副作用是
#: `champion_of()` 永远返回 None ⇒ ablate/isa/promote/deliver/sediment 全部不可达，
#: 而全新卡**根本不存在**「当前最强」可比 —— 于是它永远拿不到第一个冠军。
#:
#: 所以需要一个显式的合法口径：「还没有真正冠军时，哪些弱基线判定可以当首轮冠军」。
#:
#: ## 为什么不是放松 `is_accepted()`
#:
#: **`is_accepted()` 的返回值一个字都不变**（仍然排除 `ACCEPTED_VS_TASK_BASELINE`）。
#: 冠军选择、晋升、atlas 记录、方法状态、batch_standings 的判据因此全部保持原样：
#: 弱基线记录**不会**因为本白名单变成「真接受」，也不会成为晋升依据。
#:
#: 本白名单只给 nextstep 的「冠军链入口」用，且真正生效还要过记录级的四道判据
#: （五元组完整 / significant / acc_ok / 比题面基线快）—— 见
#: `nextstep.is_first_champion()`。**判据名这一层与记录内容那一层分开**，
#: 是因为将来若再加 `ACCEPTED_VS_*` 降级判定，它必须**默认不能**当首轮冠军；
#: 加进来要显式改这里（一处告示、一处评审）。
FIRST_CHAMPION_DECISIONS = frozenset({WEAK_BASELINE_DECISION})


def is_first_champion_decision(decision) -> bool:
    """这条**弱基线**判定能否在「没有真正冠军」时充当首轮冠军（只判判定名）。

    记录内容层面的四道判据在 `nextstep.is_first_champion()` —— 这里只管
    「判定名在不在白名单」。未知/新加的 `ACCEPTED_VS_*` 一律 False（fail-closed）。
    """
    return str(decision or "") in FIRST_CHAMPION_DECISIONS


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


#: 「数对了，但端到端还没测」——晋升前必须先转正。
#: 交接文档 A1：`ACCEPTED_NUMERICS_PENDING_E2E` 没有下一步（没有 e2e 命令，
#: 没有状态机推进）→ 永远停在「疑似赢了」。实测漏洞：冠军是这个判定 +
#: claim PASS 时，`plan_next` 直接返回 `promote`，而 promote 会把一个
#: 「端到端没测」的实现写成新基线。
PENDING_E2E = "ACCEPTED_NUMERICS_PENDING_E2E"


def is_pending_e2e(decision) -> bool:
    """这条记录是不是「等端到端验证」。晋升前必须为 False。"""
    return str(decision or "") == PENDING_E2E


#: 「数对了 + 端到端已验证」—— A1 的转正产物。
#:
#: ## 它和另外两个 ACCEPTED 的区别
#:   · `ACCEPTED_NUMERICS_PENDING_E2E`：微基准数对了，端到端**还没测** → 不许晋升
#:   · `ACCEPTED`（本常量）       ：微基准数对了 **且** 端到端质量门 rc=0 → 可晋升
#:   · `ACCEPTED_BITEXACT`        ：还额外逐位一致（比本常量更强）
#:
#: 为什么不用 `ACCEPTED_BITEXACT` 冒充：MoE 三 kernel + fp32 参考的实现几乎不可能
#: 逐位一致，要求 bitexact 等于让 e2e 通道永远走不通（实测 293/293 条记录
#: 无一条 bitexact）。
#:
#: ## 转正路径（唯一一条）
#: `loop.py run <tag> --e2e <cmd>`：微基准跑完后执行端到端命令
#:   · rc=0 → `ACCEPTED_NUMERICS_PENDING_E2E` 转成本常量
#:   · rc≠0 → 转成 `REJECTED_ACCURACY`
#: 没有 `--e2e` 时**绝不自动转正**（不许把「没测」读成「过了」）。
E2E_VERIFIED = "ACCEPTED"


def is_e2e_verified(decision) -> bool:
    """这条记录是不是「端到端已验证」的正式接受（可晋升）。"""
    return str(decision or "") == E2E_VERIFIED


__all__ = [
    "ACCEPTED_PREFIX", "WEAK_BASELINE_DECISION", "NOT_REALLY_ACCEPTED",
    "FIRST_CHAMPION_DECISIONS", "PENDING_E2E", "E2E_VERIFIED",
    "is_weak_baseline", "is_accepted", "is_pending_e2e", "is_e2e_verified",
    "is_accepted_or_calibration", "is_first_champion_decision",
]
