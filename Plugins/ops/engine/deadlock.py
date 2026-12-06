#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FIX16 —— 「强制 HIP」×「方向预算耗尽」死锁的**唯一出口实现**。

## 死锁是什么（attempt-68 实测，agent 报告原文）

| rule_id | 拦住了什么 |
|---|---|
| `gate.language` | 新候选 `impl-g2bk32`（gemm2 BK=32，Triton）—— 卡声明 `force_language=hip`，Triton 候选一律拒跑 |
| `gate.run_target` | `run impl-kpack`（冠军）—— 重测 champion 不产生新结论 |
| `gate.run_target` | `run impl-hip-native` —— 禁止整层重写，只许分段 `impl-hip-gemm1` |
| `gpu.busy` | 最终 calibration（唯一引擎放行的 run）—— 8 卡被外部占满 HCU 62–100% |

HIP 侧方向全 exhausted（refutes≥2）、`precision-drop` 被 contract 排除、Triton 新候选被
语言门拒、冠军重测被 run_target 拒、calibration 撞 GPU 忙 ⇒ **agent 无路可走，
但它没有绕门**（流程规范是好的，缺的是规则出口）。

## 本模块干什么

把「没有合法下一步」变成**三条可执行出路**（判据全在本模块，其它模块只消费）：

1. **分段 HIP**（`branch=segment`）：HIP 侧还有未试的分段（如 gemm2）→ 点名候选 +
   模板 + 构建/运行命令。这是最便宜的合法 HIP 动作。
2. **诊断通道**（`branch=diagnostic`）：HIP 方向**全部** exhausted 时，允许非 HIP
   候选以 `purpose: calibration` + `diagnostic_only: true` 跑
   `loop.py run --diagnostic`：只产诊断数，**不进 claim/bench_std/best**。
   rule_id `gate.language.diagnostic_optin`（复用 P4-B 豁免机制，不新开后门）。
3. **方向重开**（`branch=swap_library` / `reopen`）：exhausted 方向可用**新机制证据**
   （PMC/ISA/profile/source 推翻旧证伪前提）走 `loop.py direction-reopen`，**不自动重开**。

## 纪律

判据、文案、CLI 拼法只在这里。`escalation.py`（run 拒绝文案）、`plan/blocked.py`
（next/status 的 blocked[]）、`plan/plans.py`（next 的计划 detail）、`loop.py`
（`--diagnostic` / `--recalibrate` / `direction-reopen`）都只调用本模块，
**不许各写一份 `== "hip"` 分支**（本仓最贵的一类 bug 就是两份判据漂移）。
"""
from __future__ import annotations

import json
from pathlib import Path

#: 诊断通道的 rule_id（不在 loop.py 的 RULE_* 里：那组常量有「恰好 16 个」的
#: AST 契约测试守着，新规则号统一放本模块，避免动那条契约）。
RULE_LANGUAGE_DIAGNOSTIC = "gate.language.diagnostic_optin"
#: 方向重开的 rule_id
RULE_DIRECTION_REOPEN = "gate.direction_reopen"
#: 冠军重测（--force/--recalibrate）的标记
CALIBRATION_ONLY = "CALIBRATION_ONLY"

#: 三条出路的枚举（测试与 next --json 都按这三个值断言）。
BRANCH_SEGMENT = "segment"
BRANCH_DIAGNOSTIC = "diagnostic"
BRANCH_SWAP = "swap_library"
BRANCHES = (BRANCH_SEGMENT, BRANCH_DIAGNOSTIC, BRANCH_SWAP)

#: 「新机制证据」的合法口径：能推翻旧证伪**前提**的客观数据（不是「再慢一次」）。
#: 与 selfdev.EVIDENCE_TYPES 的交集：pmc / isa / profile / source / cost_account。
NEW_MECHANISM_TYPES = ("pmc", "isa", "profile", "source", "cost_account")

#: 分段候选的命名形态：`impl-hip-<segment>`，native/整层不算分段。
_SEGMENT_RE = ("gemm1", "gemm2", "epilogue", "gate-route", "combine", "gemm")

#: `run --diagnostic` 对交付参数的硬拒（诊断件不许产交付物）。
DIAGNOSTIC_DENIED_ARGS = ("bench_std", "deliver", "report", "e2e",
                          "promote_to_card")


# ------------------------------------------------------------------ 卡读取
def _card_mod():
    """`engine/card.py`（读卡容错口径的唯一实现；缺失返回 None）。"""
    try:
        from _loader import load_module
        return load_module("_ops_engine_card",
                           Path(__file__).resolve().parent / "card.py")
    except Exception:                                    # noqa: BLE001
        return None


def _load_doc(card) -> dict:
    """读 candidates.yaml（走 card 的统一入口，容错口径只有一份）。"""
    if isinstance(card, dict):
        return card
    m = _card_mod()
    if m is None:
        return {}
    try:
        doc = m.load_candidates(card)
        return doc if isinstance(doc, dict) else {}
    except SystemExit:
        raise                                         # purpose schema 错要透传
    except Exception:                                    # noqa: BLE001
        return {}


def _records(card) -> list:
    """读 `<卡>/runs/loop/*.jsonl`（不判定，只取 tag/variant/decision）。"""
    out = []
    p = Path(str(card)) / "runs" / "loop"
    try:
        files = sorted(p.glob("*.jsonl"))
    except OSError:
        return out
    for f in files:
        try:
            for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
                ln = ln.strip()
                if ln.startswith("{"):
                    try:
                        out.append(json.loads(ln))
                    except ValueError:
                        continue
        except OSError:
            continue
    return out


def _cands(doc) -> list:
    return [c for c in (doc.get("candidates") or []) if isinstance(c, dict)]


def _directions(doc) -> dict:
    out = {}
    for d in (doc.get("directions") or []):
        if isinstance(d, dict) and d.get("id"):
            out[str(d["id"])] = d
    return out


def _lang_of(c) -> str:
    return str((c or {}).get("language") or "").strip().lower()


def _cid(c) -> str:
    return str((c or {}).get("id") or (c or {}).get("variant") or "")


def _is_exhausted(d) -> bool:
    """方向是否已封（与 loop.budget_problems 同判据：status=exhausted 或 refutes≥2）。"""
    if not isinstance(d, dict):
        return False
    try:
        refutes = int(d.get("refutes") or 0)
    except (TypeError, ValueError):
        refutes = 0
    return str(d.get("status") or "open") == "exhausted" or refutes >= 2


def _ran_tags(recs) -> set:
    """账本里出现过的 tag / variant / candidate 三套名字（判「试过没有」）。"""
    out = set()
    for r in recs or []:
        if not isinstance(r, dict):
            continue
        for k in ("tag", "candidate", "variant"):
            v = str(r.get(k) or "").strip()
            if v:
                out.add(v)
    return out


# ------------------------------------------------------------------ 卡状态判据
def hip_directions(card) -> list:
    """HIP 侧方向 = **声明了 hip/asm 的候选所属方向**（+ swap-library 兜底）。

    ## 为什么不是「所有 class 属于 pipeline/layout/residency 的方向」

    那个口径会把 moe 卡上根本没走 HIP 的 `grid-tail` / `slc-policy` 等
    `open` 方向也算进「HIP 侧」，于是永远判不出「HIP 路已封」——
    attempt-68 的死锁正是「5 个 HIP 方向全 exhausted」，而 agent 报的 5 个
    方向（barrier-width / native-kernel / native-kernel-segment /
    structure-residency / swap-library）就是**有 HIP 候选的那几个**。

    返回 `[{"id","status","refutes","exhausted","class","level"}, ...]`。
    """
    doc = _load_doc(card)
    dirs = _directions(doc)
    out, seen = [], set()
    for c in _cands(doc):
        if _lang_of(c) not in ("hip", "asm"):
            continue
        d = str(c.get("direction") or "").strip()
        if not d or d in seen:
            continue
        seen.add(d)
        info = dirs.get(d) or {}
        out.append({
            "id": d,
            "status": str(info.get("status") or "open"),
            "refutes": int(info.get("refutes") or 0),
            "exhausted": _is_exhausted(info) or not info,
            "class": str(info.get("class") or c.get("class") or ""),
            "level": str(info.get("level") or c.get("level") or ""),
        })
    # swap-library（P0 换实现栈 = HIP 栈，业主明确算 HIP 路线）：只在该方向存在时列
    if "swap-library" in dirs and "swap-library" not in seen:
        info = dirs["swap-library"]
        out.append({"id": "swap-library",
                    "status": str(info.get("status") or "open"),
                    "refutes": int(info.get("refutes") or 0),
                    "exhausted": _is_exhausted(info),
                    "class": str(info.get("class") or ""),
                    "level": "P0"})
    return out


def hip_exhausted(card) -> tuple:
    """HIP 侧方向是否**全部** exhausted。返回 `(bool, [方向 id])`。

    没有 HIP 方向（卡没声明 force_language / 没有 hip 候选）→ `(False, [])`：
    「没有路」不等于「路都走完了」，不许据此给诊断出口。
    """
    dirs = hip_directions(card)
    if not dirs:
        return False, []
    return all(d["exhausted"] for d in dirs), [d["id"] for d in dirs]


def _is_segment_id(name: str) -> bool:
    """`impl-hip-gemm1` 是分段；`impl-hip-native` 是整层（不算分段）。"""
    n = str(name or "").lower()
    if not n.startswith("impl-hip"):
        return False
    if "native" in n:
        return False
    return any(tok in n for tok in _SEGMENT_RE)


def untried_segments(card, runnable_only: bool = True) -> list:
    """**未试**的 HIP 分段候选（pending + 无账本记录）→ `[{"tag","segment",...}]`。

    「未试」= 该候选 id/variant 在账本里一条记录都没有（不是「没成功」——
    跑过并被证伪的分段不再算未试，那条路已经试过了）。

    ★ `runnable_only=True`（默认）**再筛一层「真的跑得动」**：候选所属 direction
    若已 `exhausted`，`run` 的方向预算门（`loop.budget_problems`）仍会拒它 ——
    把它列为出路等于给一条**引擎自己会拒绝**的命令（attempt-66 的老毛病）。
    这类「未试但方向已封」的分段单独放 `blocked_segments`：它们要先
    `direction-reopen` 才可跑，属于出路三而不是出路一。
    """
    doc = _load_doc(card)
    recs = _records(card)
    dirs = _directions(doc)
    ran = _ran_tags(recs)
    out = []
    for c in _cands(doc):
        cid = _cid(c)
        if not cid or _lang_of(c) not in ("hip", "asm"):
            continue
        if not _is_segment_id(cid):
            continue
        if str(c.get("status") or "pending") != "pending":
            continue
        if cid in ran or str(c.get("variant") or "") in ran:
            continue
        d = str(c.get("direction") or "")
        _de = _is_exhausted(dirs.get(d)) if d else False
        item = {"tag": cid,
                "segment": _segment_of(cid),
                "level": str(c.get("level") or "P3"),
                "direction": d,
                "direction_exhausted": bool(_de),
                "runnable": (not _de) or not d}
        if runnable_only and not item["runnable"]:
            continue
        out.append(item)
    return out


def blocked_segments(card) -> list:
    """未试、但所属方向已封的 HIP 分段（必须先重开方向才可跑）。"""
    return [s for s in untried_segments(card, runnable_only=False)
            if not s.get("runnable")]


def _segment_of(name: str) -> str:
    n = str(name or "").lower()
    for tok in ("gemm1", "gemm2", "epilogue", "gate-route", "combine"):
        if tok in n:
            return tok
    return "segment"


def kernel_scaffold(card) -> dict:
    """卡的 HIP 脚手架（kernel 文件 / 构建 / 计划文档）—— 只报存在的东西。"""
    card = Path(str(card))
    out = {"kernel_file": "", "build": "", "plan_doc": "", "has_scaffold": False}
    for rel, key in (("kernels/moe_ops.cpp", "kernel_file"),
                     ("kernels/build.sh", "build"),
                     ("kernels/GEMM1-HIP-PLAN.md", "plan_doc")):
        if (card / rel).is_file():
            out[key] = rel
    out["has_scaffold"] = bool(out["kernel_file"] and out["build"])
    return out


# ------------------------------------------------------------------ 出路一：三段
def _cli_run(tag: str) -> str:
    return "python3 -I Plugins/ops/engine/loop.py -C . run %s" % tag


def _cli_diagnostic(tag: str) -> str:
    return ("python3 -I Plugins/ops/engine/loop.py -C . run %s --diagnostic"
            % (tag or "<triton-tag>"))


def _cli_reopen(direction: str) -> str:
    return ("python3 -I Plugins/ops/engine/loop.py -C . direction-reopen "
            "--direction %s --reason '<旧前提为何不成立>' "
            "--evidence pmc:<实测> --evidence isa:<实测>" % (direction or "<方向>"))


def _reopen_conditions(direction: str = "") -> dict:
    """换库 / 方向重开的**条件式**出口（c）：不自动重开，必须交新机制证据。"""
    return {
        "rule_id": RULE_DIRECTION_REOPEN,
        "cli": _cli_reopen(direction),
        "requires": ("`--evidence` ≥1 条**新机制**证据（%s）指出旧证伪的前提不成立"
                     "（如 PMC 显示当时判死的 limiter 已换、ISA 显示指令族其实可用）"
                     % "/".join(NEW_MECHANISM_TYPES)),
        "not_automatic": "引擎不会自动重开；`direction-refuted` 的旧结论保留在账本里",
    }


def language_exit(card, tag: str = "") -> dict:
    """`gate.language` 拒绝时的**可执行三选一**。返回结构化出口（永不返回 None）。

    判据顺序（顺序错了会给错出路）：
      ① 还有**未试且跑得动**的 HIP 分段（方向未封）→ `segment` —— 最便宜的
         合法 HIP 动作，先做它（`run` 的方向预算门不会拒）；
      ② HIP 侧方向**全部** exhausted → `diagnostic`（带三条子出路明细：
         方向已封的未试分段 / 诊断通道 / 新机制重开）；
      ③ 其余（HIP 侧没有可做实现）→ `swap_library`（给重开条件）。

    ★ 为什么 ① 在 ② 之前：attempt-68 的卡上 `impl-hip-gemm1-lds` 确实没跑过，
    但它的 direction `native-kernel-segment` 已 exhausted —— 直接派 `run` 会被
    方向预算门拒。所以「未试」和「跑得动」必须分开：只有可跑的才进分支 ①，
    方向已封的进分支 ② 的明细（要走 `direction-reopen`）。

    返回：
        branch            三选一（见 BRANCHES）
        rule_id           该出路的机器规则号
        how_to_satisfy    压进 blocked[] 的短文案（≤400 字，可执行）
        retry_hint        重试指引
        options           三条子出路明细（诊断/分段/重开，含可直接复制的 CLI）
        hip_directions    HIP 侧方向快照
        hip_exhausted     是否全部 exhausted
        untried_segments  未试分段
        scaffold          HIP 脚手架存在情况
    """
    doc = _load_doc(card)
    _all, _dir_ids = hip_exhausted(card)
    hip_dirs = hip_directions(card)                # 结构化快照（含 class/level）
    segs = untried_segments(card)                  # 只含「跑得动」的
    blocked = blocked_segments(card)               # 未试但方向已封
    scaf = kernel_scaffold(card)
    seg = segs[0] if segs else {}
    seg_tag = str(seg.get("tag") or "")
    # 诊断通道的分母：给一个**具体的** Triton 候选名（没有就用占位符）
    triton_tag = ""
    for c in _cands(doc):
        if _lang_of(c) in ("", "triton") and str(c.get("status") or "") == "pending":
            triton_tag = _cid(c)
            break
    diag_tag = triton_tag or "<triton-tag>"
    reopen = _reopen_conditions(_dir_ids[0] if len(_dir_ids) == 1 else "")
    options = {
        "segment": {
            "tag": seg_tag,
            "segment": str(seg.get("segment") or ""),
            "template": (scaf.get("plan_doc")
                         or "kernels/GEMM1-HIP-PLAN.md（分段模板/参数推导）"),
            "steps": [
                "python3 -I kernels/derive_hip_plan.py --card .",
                "python3 -I kernels/gen_hip_kernel.py --card . --out kernels/gen/hip_seg.cpp",
                "填 %s 的 %s 段（按 %s 的双缓冲/BM/BN/BK 参数）"
                % (scaf.get("kernel_file") or "kernels/moe_ops.cpp",
                   str(seg.get("segment") or "分段"), scaf.get("plan_doc") or "分段计划"),
                "bash %s" % (scaf.get("build") or "kernels/build.sh"),
                _cli_run(seg_tag or "impl-hip-gemm1"),
            ],
            "why": "分段替换是最便宜的合法 HIP 动作：只换一段，其余保持冠军链",
        },
        "segment_blocked": {
            "items": blocked,
            "note": ("这些分段没跑过，但所属 direction 已 exhausted —— `run` 会被"
                     "方向预算门拒。先用 `direction-reopen` 交新机制证据重开方向，"
                     "再跑它们（rule_id=%s）" % RULE_DIRECTION_REOPEN),
        },
        "diagnostic": {
            "rule_id": RULE_LANGUAGE_DIAGNOSTIC,
            "cli": _cli_diagnostic(diag_tag),
            "candidate_fields": {
                "purpose": "calibration",
                "diagnostic_only": True,
                "exempt_reason": "HIP 方向全 exhausted，需要 Triton 对照数字定位瓶颈",
            },
            "effect": ("只产诊断数：判定归一成 CALIBRATION_ONLY，不进 claim/promote/"
                       "冠军/bench_std 可 claim 列表，不消耗方向 refute"),
        },
        "reopen": reopen,
    }
    # 三条分支按「还能做什么」分，不是按「谁 exhausted」分：
    #   segment     —— 有**可跑**的未试 HIP 分段（最便宜的合法 HIP 动作）
    #   diagnostic  —— HIP 全封，但有非 HIP 候选可作**诊断对照**
    #   swap_library—— 连诊断对照都没有（或 swap-library 本身也封）⇒ 只剩
    #                  「交新机制证据重开」这一条路，给的是重开条件而不是动作
    _has_diag_cand = bool(triton_tag)
    branch = BRANCH_SWAP
    if segs:
        branch = BRANCH_SEGMENT
    elif _all and _has_diag_cand:
        branch = BRANCH_DIAGNOSTIC
    if branch == BRANCH_DIAGNOSTIC:
        _blk = ("、".join(str(x.get("tag")) for x in blocked[:3]) or "无")
        how = ("HIP 路已封（方向 %s 全 exhausted）。三选一：① 未试分段但方向已封"
               "（%s）→ 先 `direction-reopen` 交新机制证据 ② Triton 候选挂 "
               "`purpose: calibration`+`diagnostic_only: true` 跑 `run --diagnostic`"
               "（只产诊断数、不 claim；rule_id=%s）③ 换库方向重开条件：新机制证据 + "
               "`op-constrain` 重定约束"
               % ("/".join(_dir_ids[:3]) or "—", _blk,
                  RULE_LANGUAGE_DIAGNOSTIC))
        retry = ("① 重开：`direction-reopen --direction <d> --evidence pmc:... "
                 "--evidence isa:...` 后再 `run <segment-tag>`（%s）；"
                 "② 诊断：`run <triton-tag> --diagnostic`（判定只到 CALIBRATION_ONLY）；"
                 "③ 换库：按 op-constrain 重新登记 swap-library 候选"
                 % (_blk if blocked else "本卡没有未试分段"))
        rid = RULE_LANGUAGE_DIAGNOSTIC
    elif branch == BRANCH_SEGMENT:
        how = ("HIP 仍有未试分段：做 `%s`（%s 段）—— 按 %s 推参数/填 compute，"
               "`bash %s` 后 `run %s`。**不要整层重写**（整层 dense 版已证伪 7.1x 慢）"
               % (seg_tag, seg.get("segment") or "分段",
                  scaf.get("plan_doc") or "分段模板",
                  scaf.get("build") or "kernels/build.sh", seg_tag))
        retry = ("① derive_hip_plan ② gen_hip_kernel ③ 填 %s ④ build ⑤ `run %s`；"
                 "失败记 impl-broken（不耗方向预算）"
                 % (scaf.get("kernel_file") or "kernel", seg_tag))
        rid = "gate.language"
    else:
        how = ("HIP 侧没有可直接做的新实现了（无未试分段、方向未封但也无 HIP 候选）。"
               "两条合法出路：① **换库方向重开条件**：用新机制证据（%s）指出旧证伪"
               "前提不成立 → `direction-reopen`（不自动重开；swap-library 走 "
               "`op-constrain` 重定约束后登记）；② 非 HIP 候选挂 "
               "`purpose: calibration`+`diagnostic_only: true` 跑 `run --diagnostic`"
               "（只产诊断数、不 claim）" % "/".join(NEW_MECHANISM_TYPES))
        retry = ("① `direction-reopen --direction <d> --evidence pmc:... --evidence isa:...`；"
                 "② `run <tag> --diagnostic`；两者都进不了 claim/冠军")
        rid = RULE_DIRECTION_REOPEN
    return {
        "branch": branch,
        "rule_id": rid,
        "how_to_satisfy": how,
        "retry_hint": retry,
        "options": options,
        "hip_directions": hip_dirs,
        "hip_exhausted": bool(_all),
        "untried_segments": segs,
        "blocked_segments": blocked,
        "scaffold": scaf,
    }


# ------------------------------------------------------------------ 诊断通道
def diagnostic_problems(cand) -> str:
    """`run --diagnostic` 对候选的准入检查；空 = 允许作为诊断件。

    必须同时满足（两条缺一不可，防「随手挂个 purpose 就绕过语言门」）：
      · `purpose: calibration`（复用 P4-B 豁免集 —— 不新开豁免类）
      · `diagnostic_only: true`（显式 opt-in；缺它说明作者没打算只产诊断数）
    """
    if not isinstance(cand, dict):
        return "候选不存在（诊断通道要求候选在 candidates.yaml 队列里）"
    purpose = str(cand.get("purpose") or "").strip().lower()
    if purpose not in ("calibration",):
        return ("诊断通道要求候选显式写 `purpose: calibration`（当前 = %r）—— "
                "诊断件复用 P4-B 豁免集，不新开豁免类别" % (purpose or "缺省"))
    if cand.get("diagnostic_only") is not True:
        return ("诊断通道要求候选显式写 `diagnostic_only: true`（当前 = %r）—— "
                "没有这个字段说明作者没打算只产诊断数，引擎不能替你降级"
                % (cand.get("diagnostic_only"),))
    return ""


def diagnostic_arg_problems(requested) -> list:
    """诊断模式下被硬拒的 `run` 参数（诊断件不许产交付物/主张）。"""
    return [k for k in (requested or ()) if k in DIAGNOSTIC_DENIED_ARGS]


def diagnostic_notice(tag, cand) -> str:
    """诊断模式的可见提示（把「不可 claim」打到 stdout，不能只写在记录里）。"""
    return ("[%s] %s：诊断通道（purpose=%s, diagnostic_only=true）—— "
            "本次只产诊断数字：判定归一成 %s，**不进 claim/promote/冠军/"
            "bench_std 可 claim 列表**，不消耗方向 refute"
            % (RULE_LANGUAGE_DIAGNOSTIC, str(tag),
               str((cand or {}).get("purpose") or "calibration"), CALIBRATION_ONLY))


# ------------------------------------------------------------------ 方向重开
def reopen_problems(evidence) -> list:
    """重开方向的证据要求；空 = 允许重开。

    「新机制证据」= 推翻**旧证伪前提**的客观数据，不是「再慢一次」：
      · `pmc:` PMC 计数显示当时判死的 limiter 已经不成立（如 VGPR 实际可 ≤64）
      · `isa:` 反汇编显示指令族其实可用（旧结论说编译器吐不出来）
      · `profile:` / `source:` 同类客观口径
      · `cost_account:` 流量账重算推翻旧账

    单一口径的「这次或许会更快」不算 —— 本仓已因这类结论浪费过多次预算。
    """
    from_selfdev = _parse_evidence(evidence)
    bad = [x for t, x in from_selfdev if t == "invalid"]
    if bad:
        return ["--evidence 格式必须是 `type:text`，收到：%s（合法 type：%s）"
                % ("; ".join(bad), "/".join(NEW_MECHANISM_TYPES))]
    if not from_selfdev:
        return ["方向重开必须带 `--evidence`：至少 1 条**新机制**证据"
                "（%s）指出旧证伪的前提不成立 —— 「再试一次/或许会更快」不是证据"
                % "/".join(NEW_MECHANISM_TYPES)]
    unknown = [t for t, _ in from_selfdev if t not in NEW_MECHANISM_TYPES]
    if unknown:
        return ["--evidence 的 type 不合法：%s —— 方向重开只认新机制证据（%s）；"
                "「kernel:慢/没收益」这类旧口径不能重开已封方向"
                % (", ".join(unknown), "/".join(NEW_MECHANISM_TYPES))]
    empty = [t for t, x in from_selfdev if not x]
    if empty:
        return ["--evidence 的 %s 条内容为空 —— 证据必须指到具体数/行/文件"
                % ", ".join(empty)]
    return []


def _parse_evidence(items) -> list:
    out = []
    for it in items or []:
        s = str(it)
        if ":" not in s:
            out.append(("invalid", s.strip()))
            continue
        typ, _, text = s.partition(":")
        out.append((typ.strip().lower(), text.strip()))
    return out


def reopen_notice(direction, evidence) -> str:
    """重开成功的人读文案（强调「这是人工举证，不是引擎自动放行」）。"""
    ev = "；".join("%s:%s" % (t, x) for t, x in _parse_evidence(evidence))
    return ("[%s] 方向 %s 已重开（refutes 归零、status=open）—— 依据：%s。"
            "旧证伪结论仍保留在账本里（DIRECTION_REFUTED 记录不删），"
            "新证伪会从 0 重新累计。"
            % (RULE_DIRECTION_REOPEN, str(direction), ev))
