# -*- coding: utf-8 -*-
"""文案工具：`_knowledge_note`（只进 why，不参与判定）。

P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。
"""
from __future__ import annotations


from plan.state import (knowledge_best,
    knowledge_ms,
    rec_shape_name)



def _knowledge_note(card, know, calib) -> str:
    """「本轮 vs 卡内已知」的一句话。只进 why，不改变任何判定（原逻辑搬过来）。

    知识层（`knowledge/best_known.json`）只用于提示/排序，**不是证据**。
    """
    known = knowledge_best(know)
    if not known:
        return ""
    best_round = None
    for r in calib:
        _ms = r.get("cand_ms")
        if isinstance(_ms, bool) or not isinstance(_ms, (int, float)):
            continue
        if best_round is None or _ms < best_round["cand_ms"]:
            best_round = r
    if best_round is not None:
        shape = rec_shape_name(best_round)
        kms = knowledge_ms(know, shape)
        cur = best_round.get("cand_ms")
        if kms is None or not isinstance(cur, (int, float)):
            return ""
        if float(cur) <= kms:
            return ""
        e = known.get(shape) or {}
        return ("本轮最好 %.4f ms 还不如卡内已知 %.4f ms（%s）—— 别把它当成起点"
                % (float(cur), kms, e.get("variant") or "历史实现"))
    for _s, _e in known.items():
        if knowledge_ms(know, _s) is not None:
            return ("本轮还没有可 claim 的实测，但卡内已知最好 %s = %.4f ms（%s），"
                    "别从零建基线" % (_s, knowledge_ms(know, _s),
                                     _e.get("variant") or "历史实现"))
    return ""
