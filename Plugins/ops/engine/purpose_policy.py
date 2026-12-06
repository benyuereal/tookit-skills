#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""purpose 豁免策略的**唯一实现**（P4-B，2026-12-06）。

## 封的是什么（attempt-64 实测）

agent 在某轮真臂里发现「消融件（`purpose: ablation`）不受层/语言门约束」，
随后把想做的实现挂到 `purpose: ablation` / `purpose: calibration` 上：
  · 绕过语言门（强制 HIP 不拦）、层门（跳级/走完的层不拦）、方向预算门；
  · 跑出来的 ACCEPTED 记录还能被 champion_of/claim/promote 当成真胜利。

豁免的初衷不是「绕过门禁的通道」，而是：
  · `ablation`    —— 给**已有冠军**做归因的对照组（删掉某个改动，看慢多少）；
  · `calibration` —— 认证复测（已知变体/弱基线校准），**不声称收益**。
所以豁免只允许发生在「语言/层级」两轴，**证据与主张面一个口子都没有**。

## 白名单（schema 层，加载期校验）

| purpose | 语义 | 参与 claim/promote/冠军链 |
|---|---|---|
| （缺省）/ `performance` / `normal` | 正常优化候选 | ✅ |
| `ablation` | 消融对照，只产出 attribution | ❌ |
| `calibration` | 校准复测，只产出认证数据 | ❌ |
| 其它任何值 | **schema 错误**：load 期 fail-closed | —— |

`normal` 是 `performance` 的别名（归一成 `performance`）。缺省 = `performance`。

## 豁免件必须满足（本模块强制）

1. 加载期**强制记录** `exempt_reason`：作者没写就自动登记
   `engine:auto(...)` 并（在门层）提示补写；`purpose` 也随候选与账本记录落盘。
2. 账本记录由 `annotate_record()` 写入 `purpose` / `exempt_reason`，并把判定
   **归一成不可主张的名字**（`ablation` → `ABLATION_ONLY`；`calibration` →
   `CALIBRATION_ONLY`），同时 `falsified=None`（不消耗方向证伪）。
3. `claim_gate()` 对 `purpose ∈ 豁免集` 记录直接判负（reason `purpose_exempt`）。
4. `cmd_claim` / `cmd_report` / `cmd_promote` / `promote_base` / `verify(adopt)`
   对豁免 purpose 硬拒。
5. `run` 对豁免 purpose 的交付参数：`ablation` 一律硬拒（无合法交付）；
   `calibration` 允许写 `--bench-std`（认证链的一环），但 `finalize_bench_std`
   按 purpose 对账成**不可 claim**（shapes 清空 + claimable=false）—— 不进
   `bench_std` 可 claim 列表、不写 best/冠军。
6. `next` 不得把豁免 purpose 的候选推荐成「实现/claim/promote」动作。
7. 补登提示**先登记、后投递**：读卡层只调 `warn_once()`（零 I/O），真实运行
   路径结束前调 `flush_warnings()`；`OPS_PURPOSE_WARN=0` 只静音**输出**，
   不影响判据与自动登记。

## 纪律

判据、白名单、文案、decision 归一**只在本模块**。其它模块只 import 这里的函数，
不许再写第二份 `== "ablation"` / `== "calibration"` 判断（本仓最贵的一类 bug
就是两份判据漂移）。
"""
from __future__ import annotations

import os
import sys

# ------------------------------------------------------------------ 常量
#: 正常用途的规范值（卡里 `purpose: performance` 就是它）
NORMAL_PURPOSE = "performance"

#: 白名单（加载期只接受这些值；缺省按 normal 处理）
PURPOSE_WHITELIST = ("performance", "normal", "ablation", "calibration")

#: 别名 → 规范值
PURPOSE_ALIASES = {"": NORMAL_PURPOSE, "normal": NORMAL_PURPOSE}

#: 豁免集：可以跳过**语言/层级**门，但证据与主张面全部关闭
EXEMPT_PURPOSES = frozenset({"ablation", "calibration"})

#: 豁免记录的判定名（不可主张；不参与冠军/晋升/bench_std 可 claim 列表）
ABLATION_ONLY = "ABLATION_ONLY"
CALIBRATION_ONLY = "CALIBRATION_ONLY"

#: 作者没写 exempt_reason 时的自动登记值（可见、可审计；门层会提示补写）
AUTO_EXEMPT_REASON = (
    "engine:auto —— 作者未写 exempt_reason；豁免用途只允许语言/层级门放行，"
    "不参与 claim/promote/冠军，请补写为什么需要豁免")

#: 交付类参数（run 的子集）：豁免 purpose 的处置见模块说明第 5 条
DELIVERY_ARGS = ("bench_std", "deliver", "report", "e2e", "promote_to_card")

#: calibration 允许写 bench_std（认证链），但**不许**这些「写 best / 主张」参数：
#: report（交付表）/ e2e（转正 ACCEPTED）/ promote-to-card（写回卡内基线）。
CALIBRATION_DENIED_ARGS = ("report", "e2e", "promote_to_card")


class PurposePolicyError(ValueError):
    """purpose schema 不合法 —— 加载期 fail-closed（不许静默放行）。"""


# ------------------------------------------------------------------ 归一 / 判断
def raw_purpose(cand) -> str:
    """候选/记录里的原始 purpose 值（不猜；缺失返回空串）。"""
    if not isinstance(cand, dict):
        return ""
    return str(cand.get("purpose") or "").strip().lower()


def purpose_of(cand) -> str:
    """归一化 purpose：缺失/空/`normal` → `performance`；其它原样小写。

    注意：**不校验合法性**（校验见 `document_problems()` / `normalize_document()`）；
    这个函数给「读」用，非法值由加载期先拦掉。
    """
    p = raw_purpose(cand)
    return PURPOSE_ALIASES.get(p, p) or NORMAL_PURPOSE


def is_exempt_purpose(purpose) -> bool:
    """purpose（字符串或候选 dict）是否属于豁免集。"""
    p = purpose_of(purpose) if isinstance(purpose, dict) else (
        PURPOSE_ALIASES.get(str(purpose or "").strip().lower())
        or str(purpose or "").strip().lower())
    return p in EXEMPT_PURPOSES


def is_normal_purpose(purpose) -> bool:
    """purpose 是否 normal（`performance`/`normal`/缺省）。"""
    return not is_exempt_purpose(purpose)


def exempt_reason_of(cand) -> str:
    """豁免原因：作者写了就用作者的；没写返回自动登记值（**永远不空**）。"""
    if not isinstance(cand, dict):
        return ""
    r = str(cand.get("exempt_reason") or "").strip()
    if r:
        return r
    return AUTO_EXEMPT_REASON if is_exempt_purpose(cand) else ""


#: 判定串 → 豁免记录应使用的判定名（None = 不需要归一）
def exempt_decision(decision, purpose) -> str | None:
    """豁免记录的最终判定名。

    · ablation：**任何**判定都归一成 `ABLATION_ONLY` —— 消融件自身不追求更快
      （卡片明写「自身不追求更快，产出 attribution」），ACCEPTED/REJECTED 都会
      污染冠军链、方向预算与层统计；
    · calibration：`ACCEPTED*` 归一成 `CALIBRATION_ONLY`（其余保持，避免把
      校准测量伪装成结论）；
    · 非豁免：返回 None（调用方不归一）。
    """
    d = str(decision or "")
    p = PURPOSE_ALIASES.get(raw_purpose(purpose), raw_purpose(purpose)) \
        if isinstance(purpose, dict) else str(purpose or "").strip().lower()
    if p == "ablation":
        return ABLATION_ONLY
    if p == "calibration":
        if d.startswith("ACCEPTED"):
            return CALIBRATION_ONLY
        return None
    return None


# ------------------------------------------------------------------ 候选定位
def candidate_by_tag(cands, tag):
    """按「候选 id → 变体名」两层查候选（找不到返回 None，不猜）。

    账本记录的 `tag` 是**变体名**，`candidate` 才是候选 id；两者都可能被当成
    `tag` 传进来，所以两层都认。与 `loop_base._cid_of` 同一语义。
    """
    t = str(tag or "").strip()
    if not t or not isinstance(cands, dict):
        return None
    cs = [c for c in (cands.get("candidates") or []) if isinstance(c, dict)]
    for c in cs:
        if str(c.get("id") or "") == t:
            return c
    for c in cs:
        if str(c.get("variant") or "") == t:
            return c
    return None


def candidate_for_record(cands, rec):
    """记录 → 它的候选。先按 `candidate`（候选 id）再按 `tag`（变体名）。"""
    if not isinstance(rec, dict):
        return None
    for key in ("candidate", "tag"):
        c = candidate_by_tag(cands, rec.get(key))
        if c is not None:
            return c
    return None


# ------------------------------------------------------------------ 加载期 schema
def purpose_problem(cand) -> str:
    """单个候选的 purpose schema 问题文案；空 = 合法。"""
    p = raw_purpose(cand)
    # 缺省 = normal（历史卡大面积不写 purpose；把「没写」当成合法缺省）
    if p and p not in PURPOSE_WHITELIST:
        return ("purpose=%r 不在白名单 %s 内 —— 豁免只认 ablation/calibration，"
                "正常候选写 performance（或省略）"
                % (p, "/".join(PURPOSE_WHITELIST)))
    if is_exempt_purpose(p):
        st = str((cand or {}).get("status") or "").strip().lower()
        if st in ("accepted", "adopted", "verified"):
            return ("purpose=%r 是豁免用途，status 不能是 %r —— 豁免件不参与"
                    "完成判定/交付主张（adopted 只能给 performance 候选）"
                    % (p, st))
    return ""


def document_problems(doc) -> list:
    """整份 candidates 文档的 purpose 问题清单（空 = 合法）。"""
    probs = []
    for c in (doc or {}).get("candidates") or []:
        if not isinstance(c, dict):
            continue
        p = purpose_problem(c)
        if p:
            probs.append("候选 %r：%s" % (str(c.get("id") or "?"), p))
    return probs


def normalize_document(doc, where="<candidates>"):
    """加载期归一 + 校验（`card.normalize_candidates` 的唯一调用点）。

    做三件事：
      ① 校验 purpose 白名单 / 豁免候选的 status 约束（不合法 → 抛
         `PurposePolicyError`，由读卡层转成 fail-closed 的 SystemExit）；
      ② 豁免候选**强制记录** `exempt_reason`（缺就自动登记，不空着）；
      ③ 豁免候选强制 `counts_as_optimization=false`（就算卡里写成 true 也纠正）。
    返回 `(doc, warnings)`：warnings 是给人看的补登提示。**本函数不打印**
    （纯）：读卡层用 :func:`warn_once` 登记，真实运行路径结束前用
    :func:`flush_warnings` 投递一次 —— 见文件末尾「提示投递」一节。
    """
    if not isinstance(doc, dict):
        return doc, []
    probs = document_problems(doc)
    if probs:
        raise PurposePolicyError(
            "%s 的 purpose schema 不合法：%s" % (where, "；".join(probs)))
    warns = []
    for c in (doc.get("candidates") or []):
        if not isinstance(c, dict):
            continue
        p = purpose_of(c)
        if not p:
            continue
        if p != raw_purpose(c) and raw_purpose(c):
            c["purpose"] = p                       # normal → performance 归一
        if p in EXEMPT_PURPOSES:
            r = str(c.get("exempt_reason") or "").strip()
            if not r:
                c["exempt_reason"] = AUTO_EXEMPT_REASON
                warns.append(
                    "候选 %r 是 purpose=%s 豁免件但没写 exempt_reason —— "
                    "已自动登记（请补写为什么需要豁免）"
                    % (str(c.get("id") or "?"), p))
            if c.get("counts_as_optimization") is not False:
                c["counts_as_optimization"] = False
    return doc, warns


# ------------------------------------------------------------------ 账本记录
def annotate_record(rec, cands_doc):
    """把 purpose / exempt_reason 强制写进账本记录（原地改，返回 rec）。

    由 `loop_ledger.append_record()` 在**落盘前**调用 —— 它是所有记录的
    唯一写入口，也是唯一能保证「每条记录都带 purpose」的地方。
    `_recs_by_tag` 与落盘记录是同一个 dict，所以 finalize 的晋升/交付对账
    也能看到这些字段。

    对豁免 purpose：
      · `purpose` / `exempt_reason` / `counts_as_optimization=false` 落盘；
      · 判定归一（见 `exempt_decision`），原判定留在 `decision_pre_exempt`；
      · `falsified=None`（豁免件不消耗方向证伪）；
      · 若判定被改过，`purpose_defaulted_decision=True` 留痕。
    """
    if not isinstance(rec, dict):
        return rec
    cand = candidate_for_record(cands_doc, rec)
    purpose = purpose_of(cand) if cand is not None else purpose_of(rec)
    rec["purpose"] = purpose
    if purpose in EXEMPT_PURPOSES:
        rec["exempt"] = True
        rec["exempt_reason"] = exempt_reason_of(cand if cand is not None else rec)
        rec["counts_as_optimization"] = False
        raw = rec.get("decision")
        new = exempt_decision(raw, purpose)
        if new and new != raw:
            # 保留原判定：审计要看得出「引擎把它降级了」
            rec.setdefault("decision_pre_exempt", raw)
            rec["decision"] = new
            rec["purpose_defaulted_decision"] = True
        if rec.get("falsified"):
            rec["falsified"] = None
            rec["purpose_defaulted_falsified"] = True
    else:
        rec.setdefault("exempt", False)
    return rec


# ------------------------------------------------------------------ 门层文案
def claim_block_reason(cand_or_rec) -> str:
    """豁免 purpose 不可 claim 的原因文案；空 = 不拦。"""
    p = purpose_of(cand_or_rec) if isinstance(cand_or_rec, dict) else (
        str(cand_or_rec or "").strip().lower())
    if p not in EXEMPT_PURPOSES:
        return ""
    why = exempt_reason_of(cand_or_rec) if isinstance(cand_or_rec, dict) else ""
    return ("purpose=%s 是豁免用途（%s）：只允许语言/层级门放行，"
            "不参与 claim/promote/冠军/可 claim 交付物" % (p, why or "未记录原因"))


def delivery_block_reason(tags, declared) -> str:
    """`run` 带交付类参数时的**硬拒**文案；空 = 放行。

    · `ablation`：归因对照**没有任何合法交付**（它测的是「删掉某改动会多慢」，
      不是候选收益）⇒ 带交付类参数一律拒跑，少写一份会在崩溃时残留的可 claim
      数字。
    · `calibration`：认证复测要写交付物（`--bench-std` 是认证链的一环），
      **允许写**；由 `finalize_bench_std` 按 purpose 对账成不可 claim
      （shapes 清空 + claimable=false + 审计段），不进 best/交付主张。
      提示文案见 `delivery_notice()`。
    """
    bad = []
    for t in tags or ():
        c = (declared or {}).get(str(t))
        if c is None:
            continue
        if purpose_of(c) == "ablation":
            bad.append("%s(purpose=ablation)" % str(t))
    if not bad:
        return ""
    return ("purpose=ablation 的消融对照不允许交付：%s —— 豁免用途可以跳过语言/层级门"
            "执行，但**不参与 claim/promote、不写 best、不进 bench_std 可 claim 列表**。"
            "要交付请把它登记成 purpose: performance 的候选" % "、".join(bad))


def delivery_notice(tags, declared) -> str:
    """`run` 带交付类参数且含 calibration 时的提示（允许写、但会被对账成非 claim）。"""
    cal = [str(t) for t in tags or ()
           if (declared or {}).get(str(t)) is not None
           and purpose_of((declared or {}).get(str(t))) == "calibration"]
    if not cal:
        return ""
    return ("[purpose] %s 是 calibration 豁免件：允许写交付物，但 finalize 会按 purpose "
            "对账成**不可 claim**（shapes 清空 + claimable=false）—— 认证数字不进"
            "best/交付主张列表" % "、".join(cal))


def delivery_denied(tags, declared, requested) -> list:
    """本次 run 带了的交付参数里，**必须拒掉**的那些（返回参数名列表；空 = 放行）。

    · ablation：任何交付参数都拒（无合法交付）；
    · calibration：只拒「写 best / 主张」的三项（report/e2e/promote-to-card），
      `--bench-std/--deliver` 允许写（后续由 finalize 对账成不可 claim）。
    """
    req = [k for k in (requested or ())
           if k in DELIVERY_ARGS]
    if not req:
        return []
    purposes = {purpose_of((declared or {}).get(str(t)))
                for t in (tags or ()) if (declared or {}).get(str(t)) is not None}
    if "ablation" in purposes:
        return list(req)
    if "calibration" in purposes:
        return [k for k in req if k in CALIBRATION_DENIED_ARGS]
    return []


def run_exempt_notice(tag, cand) -> str:
    """`run` 对豁免候选的提示（强制把 purpose/exempt_reason 打给 agent 看）。"""
    return ("[purpose] %s：purpose=%s（豁免语言/层级门），exempt_reason=%s —— "
            "本次只产出%s，**不参与 claim/promote/冠军/可 claim 交付物**"
            % (str(tag), purpose_of(cand),
               exempt_reason_of(cand),
               "归因对照" if purpose_of(cand) == "ablation" else "校准认证"))


# ------------------------------------------------------------------ 提示投递
# 补登提示（exempt_reason 缺失自动登记）以前由读卡层直接 print(stderr)。
# 读卡层会被 shadow/decision/render 这些「纯函数、不许有输出」的调用链调用，
# 于是提示是否出现取决于「这张卡是否已被更早的用例加载过」—— INT-1 实测
# 顺序依赖（test_decision_table 单文件 3 failed / 全量不触发）。
# 现在拆成两段，职责单一：
#   ① warn_once()        —— 读卡层调用：只**登记**（去重），零 I/O；
#   ② flush_warnings()   —— 真实运行路径（loop.py CLI）调用：唯一打印口。
# 这样「纯函数无输出」不靠测试顺序、也不靠放宽断言，而是本模块的硬保证。
#
#: 提示开关：默认输出；`OPS_PURPOSE_WARN=0/off/false/no` 关闭**输出**。
#: 注意只管提示投递，不影响判据/自动登记（关掉它们也照旧发生）。
WARN_ENV = "OPS_PURPOSE_WARN"

#: 进程级待发提示（去重）。只在内存里排队，不落盘、不打印。
_PENDING_WARNINGS = []
_PENDING_SEEN = set()


def warn_enabled() -> bool:
    """提示开关是否打开（只看显式关闭值；未设置 = 开）。"""
    raw = os.environ.get(WARN_ENV)
    if raw is None:
        return True
    return str(raw).strip().lower() not in ("0", "off", "false", "no")


def warn_once(warns) -> list:
    """登记补登提示（去重；**不打印**），返回本次新登记的消息。

    这是提示的**唯一登记口**：调用本函数不会产生任何 I/O，所以 shadow /
    decision / render 等纯函数调用链可以安全经过读卡层。
    """
    new = []
    for w in warns or ():
        msg = str(w)
        if msg in _PENDING_SEEN:
            continue
        _PENDING_SEEN.add(msg)
        _PENDING_WARNINGS.append(msg)
        new.append(msg)
    return new


def pending_warnings() -> list:
    """尚未投递的提示（副本；测试/审计用，不打印）。"""
    return list(_PENDING_WARNINGS)


def drain_warnings() -> list:
    """取出并清空待发提示（不打印；测试用）。"""
    out = list(_PENDING_WARNINGS)
    del _PENDING_WARNINGS[:]
    _PENDING_SEEN.clear()
    return out


def flush_warnings(stream=None) -> int:
    """真实运行路径的**唯一打印入口**：待发提示写到 stream（默认 stderr）。

    `OPS_PURPOSE_WARN=0` 时静音（队列照常清空，避免同进程后续重复登记）。
    返回写出的条数。
    """
    msgs = drain_warnings()
    if not msgs or not warn_enabled():
        return 0
    out = stream if stream is not None else sys.stderr
    for m in msgs:
        print("[purpose] " + m, file=out)
    return len(msgs)


__all__ = [
    "NORMAL_PURPOSE", "PURPOSE_WHITELIST", "PURPOSE_ALIASES", "EXEMPT_PURPOSES",
    "ABLATION_ONLY", "CALIBRATION_ONLY", "AUTO_EXEMPT_REASON", "DELIVERY_ARGS",
    "CALIBRATION_DENIED_ARGS", "WARN_ENV",
    "PurposePolicyError",
    "raw_purpose", "purpose_of", "is_exempt_purpose", "is_normal_purpose",
    "exempt_reason_of", "exempt_decision", "candidate_by_tag",
    "candidate_for_record", "purpose_problem", "document_problems",
    "normalize_document", "annotate_record", "claim_block_reason",
    "delivery_block_reason", "delivery_notice", "delivery_denied",
    "run_exempt_notice",
    "warn_enabled", "warn_once", "pending_warnings", "drain_warnings",
    "flush_warnings",
]
