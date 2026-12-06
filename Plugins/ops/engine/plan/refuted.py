# -*- coding: utf-8 -*-
"""FIX18：`next` 不得把**已判死**的候选当实现/实测动作派出去。

## 为什么（attempt-69 实测）

`loop.py next` 当时的唯一动作是 `implement p4-precision-drop`（expect −200%），
而这张卡 `candidates.yaml:refuted` 里早有一条方向级判死：

    - id: p4-precision-drop
      kind: direction
      direction: precision-drop
      reason: 契约直接排除…fp8-e4m3 rel_err 2.18% > rtol 0.02 …

contract 已经排除了这个方向（fp8 的量化误差越界），agent 照 `next` 去写实现
= 白烧一次 GPU 轮次。**这是「引擎给出的指令被自己的门拒绝」的又一形态**：
`run` 有 refuted 判死门（FIX12），`next` 的候选选择却只看
`escalation.sealed_direction_ids`（exhausted/refutes≥2）—— 方向没封（refutes=1）
但**这个候选本身已被判死**时，`next` 照样点名它。

## 判据：全部复用 FIX12，本模块**不新增阈值**

真源只有 `engine/loop.py` 里的两个函数（FIX12 的结论：裁决只此一份）：

  · `refuted_verdicts(refuted, declared, tags, dir_table=…, direction_ids=…)`
    —— 已判死的裁决（实现级 `kind=impl` + reason / 方向级且 `change_scope`
    逐字相同 / 方向预算 exhausted 由 `budget_problems` 单一实现）；
  · `direction_refuted_index(refuted, direction_ids)`
    —— `direction → [方向级条目]` 的反查索引（**refuted 条目的 id 是被证伪的
    候选 id，不是方向 id** —— FIX12 的核心坑）。

本模块只做一件 FIX12 没做的事：**把「被方向级条目点名的那个候选」判成
「不可再派」**。理由是可核的：

| 形状 | 处置 | 为什么 |
|---|---|---|
| `refuted_verdicts` 给出 block | 判死，不派 | 判据就是 FIX12 的裁定 |
| 方向级条目 `id` == 候选 `id`、reason 非空、**没有 change_scope 记录** | 判死，不派 | 无法证明「本次改动与已证伪对象不同」（FIX12 放行的前提就是这条证据），fail-closed |
| 方向级条目 `id` == 候选 `id`、且 `change_scope` 与条目逐字不同 | 放行（带 caveat） | FIX12 语义：同方向**新改动**仍可试 |
| 方向级条目 `id` ≠ 候选 `id`（同方向新候选） | 放行（带 caveat） | 正是 FIX12 修掉的 impl-gate32 误判，**不许**回退 |
| 方向 `exhausted` / `refutes≥MAX` | 判死，不派 | 已由 `sealed_direction_ids` 过滤；这里只补「`id` 命中 refuted」的漏网 |

## 边界

* **只影响 `next` 的候选选择**（implement/ab_test 不点名它们），不改 `run` 的
  判死门语义 —— `run` 仍由 `precheck` → `refuted_verdicts` 裁决，`--force` 仍可覆盖。
* 不改卡数据、不改任何阈值；`refuted` 条目原样使用。
* 纯读、无缓存副作用：`next` 冷启动时间不变（loop.py 已在多处 `_load("loop")`）。
"""
from __future__ import annotations

from plan.common import _load


def _loop():
    """加载 engine/loop.py（FIX12 判据的唯一真源）。"""
    try:
        return _load("loop")
    except Exception:                                    # noqa: BLE001
        return None


def _norm_scope(mod, raw) -> str:
    """`change_scope` 归一 —— 直接复用 loop.py 的唯一实现（不写第二份）。"""
    if mod is not None and hasattr(mod, "_norm_scope"):
        return mod._norm_scope(raw)
    if isinstance(raw, (list, tuple)):
        return "；".join(" ".join(str(x).split()) for x in raw if str(x).strip())
    return " ".join(str(raw or "").split())


def _kind_of(entry) -> str:
    """refuted 条目的 kind（缺省 = impl，与 FIX12 同口径）。"""
    if not isinstance(entry, dict):
        return ""
    return str(entry.get("kind") or "impl").strip().lower() or "impl"


def refuted_candidate_index(doc, candidates=None) -> dict:
    """`{candidate_id: 判死原因}` —— 已判死**候选**的反查表（判据复用 FIX12）。

    `doc` 是 `candidates.yaml` 的 dict（含 `refuted`/`directions`）；传 list 也接受
    （只有候选列表时按「无 refuted」处理，返回空 —— 调用方别把空表当判据）。
    """
    if not isinstance(doc, dict):
        return {}
    mod = _loop()
    if mod is None:                                       # 判据缺失 → 不判（fail-open）
        return {}
    refuted = {str(r.get("id")): r for r in (doc.get("refuted") or [])
               if isinstance(r, dict) and str(r.get("id") or "").strip()}
    if not refuted:
        return {}
    _declared_src = candidates if candidates is not None else (doc.get("candidates") or [])
    declared = {str(c.get("id")): c for c in (_declared_src or [])
                if isinstance(c, dict) and str(c.get("id") or "").strip()}
    if not declared:
        return {}
    dir_ids = {str(d.get("id")) for d in (doc.get("directions") or [])
               if isinstance(d, dict) and str(d.get("id") or "").strip()}
    try:
        dir_table = mod.direction_table(doc) or {}
    except Exception:                                    # noqa: BLE001
        dir_table = {}
    try:
        dir_ref = mod.direction_refuted_index(refuted, dir_ids)
    except Exception:                                    # noqa: BLE001
        dir_ref = {}
    out = {}
    for cid, cand in declared.items():
        # 只对**可能被裁定**的候选跑裁决（id 命中 refuted，或方向有方向级条目）：
        # 老卡 / 大卡的 declared 可能有几十条，逐条跑裁决会让 next 变慢，
        # 而判据本身只跟这两个集合有关。
        _cdir = str(cand.get("direction") or "").strip()
        if cid not in refuted and not (_cdir and _cdir in dir_ref):
            continue
        # ① FIX12 裁决：阻塞文案非空 = 已判死（实现级 / 同改动重跑 / 方向预算）。
        try:
            blocks, _forced, _caveats = mod.refuted_verdicts(
                refuted, declared, [cid], force=False,
                dir_table=dir_table, direction_ids=dir_ids)
        except Exception:                                # noqa: BLE001
            blocks = []
        if blocks:
            out[cid] = str(blocks[0])
            continue
        # ② 方向级条目**点名了这个候选 id**：没有 change_scope 证据就无法证明
        #    「本次改动与已证伪对象不同」⇒ 不能再派它跑（fail-closed）。
        entry = refuted.get(cid)
        if _kind_of(entry) != "direction":
            continue
        why = str((entry or {}).get("reason") or "").strip()
        if not why:
            continue                                     # reason 空 = 不是判据（FIX12）
        _d = str((entry or {}).get("direction") or "").strip()
        _cand_dir = str(cand.get("direction") or "").strip()
        if _d and _cand_dir and _d != _cand_dir:
            continue                                     # 方向都对不上：交给其它门
        _scope = _norm_scope(mod, (entry or {}).get("change_scope"))
        _cur = _norm_scope(mod, cand.get("change_scope"))
        if _scope and _cur and _scope != _cur:
            continue                                     # FIX12：同方向**新改动**放行
        _hits = [str(x.get("id")) for x in (dir_ref.get(_d or _cand_dir) or [])
                 if isinstance(x, dict)]
        out[cid] = ("候选 %s 已被方向级判死（direction=%s%s）；refuted 条目就叫这个 id"
                    "且没有可区分的 change_scope ⇒ 不派实现/实测：%s"
                    % (cid, _d or _cand_dir or "?",
                       ("，同方向历史条目：" + "、".join(_hits[:3])) if _hits else "",
                       why[:200]))
    return out


def refuted_ids(doc, candidates=None) -> set:
    """已判死候选 id 集合（`run`/`next` 两侧共用的口径）。"""
    return set(refuted_candidate_index(doc, candidates))


def pool_exhausted_note(doc, candidates=None) -> str:
    """`next` 的「候选池耗尽」文案；没有已判死候选时返回空串（不改旧输出）。

    只在**队列真的被 refuted 判死清空**时给：否则每张空卡都会多一句与它无关的
    话，且历史快照会全线漂移（FIX15 首屏行数上限也不允许）。
    """
    dead = refuted_candidate_index(doc, candidates)
    if not dead:
        return ""
    ids = sorted(dead)
    return ("候选池耗尽（%d 条待做/拟做已被 refuted 判死：%s）—— "
            "需 op-constrain 重开方向或新登记候选；不要再派这些已死候选"
            % (len(ids), "、".join(ids[:3]) + (" 等" if len(ids) > 3 else "")))
