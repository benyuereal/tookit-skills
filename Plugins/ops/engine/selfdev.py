#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
selfdev —— 自研层的共享纪律（四角色 + 纪律 1/2/4 + 三状态 + 两证据 + 冠军派生）。
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

_ENGINE_DIR = Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))     # `-I` 时脚本目录不在 sys.path

from _loader import REPO_ROOT, sibling  # noqa: E402


def _decisions():
    return sibling("decisions")


# ---------------------------------------------------------------- 决策门

LAYERS = ("implementation", "interface_split", "necessary_work", "measured")

MODE_BY_LAYER = {
    "implementation": "tune",           # 实现多做了工作 → 删掉/调小即可
    "interface_split": "structure",     # 拆分/接口造成 → 改结构（如 grid 形状）
    "necessary_work": None,             # 算法必要工作 → 换算法，explore 帮不上
    "measured": None,                   # 只有实测数 → 先补分析
}

MODE_MEANING = {
    "tune": "同方法、超参不同：批跑并排比，冠军即结论，ablate 拆单项",
    "structure": "不同结构路线：每条路线单独归因，不许混算；候选标 `forge: manual` 由 agent 手写",
}

#: `next_move`：同一 layer 下**下一步该做什么**（§10.3 修正版）。
#: retune=继续调超参（tile/stage/LDS 配比）；restructure=改拆分/接口（如 grid 形状）；
#: change_impl=换实现形态；change_algorithm=换算法。
NEXT_MOVES = ("retune", "restructure", "change_impl", "change_algorithm")

ADVANCE_CMD = "python3 -I <skill>/scripts/advance.py --card <卡> --max-rounds 3"  # 模板；真命令用 _agent_cmd()
_DERIVE_CMD = ("python3 -I <skill>/Plugins/ops/skills/op-roofline/derive.py -C <卡> "
               "→ 产出 <卡>/roofline.json（含 binding/layer）")


def _agent_cmd(rel_script, args=""):
    root = next((p for p in Path(__file__).resolve().parents if (p / ".git").exists()),
                Path(__file__).resolve().parents[3])
    return ("python3 -I %s %s" % (root / str(rel_script), str(args or "").strip())).strip()


def roofline_path(card) -> Path:
    return Path(card) / "roofline.json"


def load_roofline(card) -> dict:
    """读 `<卡>/roofline.json`。缺失/坏 JSON → {}（不猜默认值）。"""
    d = sibling("card").read_json(roofline_path(card), {})
    return d if isinstance(d, dict) else {}


def launch_geometry(roof: dict) -> dict:
    """
        从 roofline.json 取**真实 launch 几何**。
    """
    roof = roof or {}
    ctx = roof.get("context") or {}
    lc = ctx.get("launch") or {}

    def pick(key, *alts):
        v = lc.get(key)
        if v is not None:
            return v
        for a in alts:
            v = roof.get(a)
            if v is not None:
                return v
        return None

    return {
        "cu_count": roof.get("cu_count"),
        "launch_ctas": pick("launch_ctas", "launch_ctas"),
        "launch_cta_per_cu": pick("launch_cta_per_cu", "launch_cta_per_cu"),
        "resident_cta_per_cu": pick("resident_cta_per_cu", "resident_ctas_per_cu"),
        "waves": pick("waves", "waves"),
        "lds_per_cta_kb": lc.get("lds_per_cta_kb"),
        "tile_flat": (ctx["tile_flat"] if "tile_flat" in ctx else roof.get("tile_flat")),
        "tile_flat_basis": (ctx.get("tile_flat_basis")
                            or roof.get("tile_flat_basis") or ""),
        "block_ctas": roof.get("ctas"),
    }


def _num_or_none(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _roof_binding(roof):
    return str(roof.get("binding") or roof.get("bound")
               or roof.get("cost_bound") or "").strip().lower()


def derive_layer(roof: dict) -> tuple:
    """
        按**真实 launch 几何**推 layer（§10.3 修正后的判据）。返回 (layer, why)。
    """
    g = launch_geometry(roof)
    ev = roof.get("binding_evidence") or {}
    measured = roof.get("measured_us") or ev.get("measured_us")
    floor_us = ev.get("compute_floor_us")
    cu = g.get("cu_count")
    try:
        if measured is not None and floor_us and float(measured) <= float(floor_us) * 1.3:
            return "necessary_work", (
                "measured %.2f µs ≈ compute_floor %.2f µs（≤1.3×）⇒ 剩下的是"
                "算法必要工作量（换实现/调参到不了更低）"
                % (float(measured), float(floor_us)))
    except (TypeError, ValueError):
        pass
    launch_ctas = g.get("launch_ctas")
    try:
        if launch_ctas is not None and cu and int(launch_ctas) < int(cu):
            return "interface_split", (
                "launch_ctas=%s < CU=%s —— 真实 launch 没填满机器（拆分/网格问题）"
                % (launch_ctas, cu))
    except (TypeError, ValueError):
        pass
    try:
        res = _num_or_none(g.get("resident_cta_per_cu"))
        if res is not None:
            waves = float(g.get("waves") or 0)
            if res < 2 and waves >= 2:
                return "implementation", (
                    "launch_ctas=%s ≥ CU=%s（machine 填满，%s waves），但 resident="
                    "%.2f CTA/CU < 2 —— LDS/寄存器把驻留卡住，延迟掩盖不足 ⇒ 当前"
                    "**实现**的资源配比问题（不是拆分/接口）"
                    % (launch_ctas, cu, g.get("waves"), res))
    except (TypeError, ValueError):
        pass
    # 3b. **纯访存算子**：上面三条是 GEMM 口径（resident<2 = LDS 卡住驻留）。
    #     elementwise/norm 每 CTA 只有几百线程，resident 常有 8-32，那三条永远不成立
    #     → 落 measured → analyze 做不完 → 流程断在第二环。
    #     补一条：binding 是访存、且机器已填满 ⇒ 问题在**实现**的访存效率。
    binding = _roof_binding(roof)
    filled = (launch_ctas is not None and cu and int(launch_ctas) >= int(cu))
    if binding == "memory" and filled:
        util = roof.get("util") or (roof.get("result") or {}).get("util")
        fixed_share = (roof.get("fixed_share")
                       or (roof.get("result") or {}).get("fixed_share"))
        detail = "binding=memory"
        if util is not None:
            detail += "、util=%.1f%%" % (float(util) * 100)
        if fixed_share is not None:
            detail += "、固定开销 %.0f%%" % (float(fixed_share) * 100)
        if fixed_share is not None and float(fixed_share) >= 0.25:
            return "implementation", (
                "%s，launch 已填满机器（%s CTA / %s CU）⇒ 时间被**固定开销**"
                "（发射/斜坡）主导，是当前实现的成本结构问题" % (detail, launch_ctas, cu))
        return "implementation", (
            "%s，launch 已填满机器（%s CTA / %s CU）⇒ 实现层的访存效率问题"
            "（合并/向量宽度/缓存策略）" % (detail, launch_ctas, cu))
    return "measured", "没有可判定的 launch 几何（launch_ctas/resident/waves 缺失或矛盾）"


def derive_next_move(layer: str, roof: dict) -> tuple:
    """
        layer → next_move。返回 (next_move, why)。
    """
    if layer == "necessary_work":
        return "change_algorithm", "贴着算力地板：只能换算法"
    if layer == "interface_split":
        return "restructure", "真实 launch < CU：改 grid 形状/减少拆分交接"
    if layer == "implementation":
        g = launch_geometry(roof)
        if g.get("tile_flat"):
            return "change_impl", (
                "tile/stage/布局已扫平（%s）⇒ 继续调 tile 不会抬驻留；换实现形态（降 LDS/换流水）"
                % (g.get("tile_flat_basis") or "roofline.context.tile_flat=true"))
        return "retune", "实现层还没扫饱和：先调 tile/stage/LDS 配比"
    return None, "layer=measured：先补分析"


#: change_impl 的参照（registry 知识，不是发明）：换形态的方向比「继续降 LDS」更宽。
CHANGE_IMPL_REF = ("参照 registry：hbird 的形态是 **B 直入 VGPR 不进 LDS**、"
                   "LDS 只装 A（16KB）⇒ 可 2-4 CTA/CU；不是把 Triton 的 BK 调小。")


def tried_and_failed(roof: dict) -> list:
    """
    本卡**已试并失败**的方向（diagnose 最有价值的一段：挡住已死路线）。
    """
    out = []
    g = launch_geometry(roof)
    if g.get("tile_flat_basis"):
        out.append("tile/stage/布局：" + str(g["tile_flat_basis"]))
    try:
        text = json.dumps(roof, ensure_ascii=False)
    except (TypeError, ValueError):
        text = ""
    if re.search(r"BK\s*=?\s*32|BK32", text) and "2.2" in text:
        out.append("BK32（LDS 32KB，按 LDS 模型**应该**能驻 2 CTA/CU）"
                   "**实测反而慢 2.2%** —— 「只降 LDS 抬驻留」这条已被本卡否定")
    return out


_DIAG_EXTRA = {
    "change_impl": ("下一步**不是**继续扫 tile，是换实现形态让 LDS 降下来。" + CHANGE_IMPL_REF,
                    ADVANCE_CMD + "  （先手写结构路线候选并标 `forge: manual`，"
                    "再让 advance 批跑；不要用 forge 再去扫超参）"),
    "retune": ("调 tile/stage/LDS 配比（一次一个变化，批跑并排比）", None),
    "restructure": ("改 grid 形状/减少拆分交接（结构路线单独归因）", None),
}


def diagnose(card) -> dict:
    """
        layer → 编排方式决策门（EXECUTION-PLAN §10.3 修正版 / REVIEW-3 §3）。
    """
    p = roofline_path(card)

    def fail(code, detail, cmd):
        return {"ok": False, "reason": code, "layer": None, "binding": None,
                "mode": None, "next_move": None, "explore_allowed": False,
                "reason_detail": detail, "next_cmd": cmd}

    if not p.is_file():
        return fail("missing_file",
                    "缺 %s —— 分析层没产出，禁止 explore（分母和 layer 都是空的）" % p.name,
                    _DERIVE_CMD)
    d = load_roofline(card)
    if not d:
        return fail("bad_json", "%s 读不出 JSON 对象 —— 先修文件再 explore" % p.name,
                    "cat %s" % p)
    g = launch_geometry(d)
    derived, derived_why = derive_layer(d)
    declared = d.get("layer")
    declared = None if declared in (None, "", "null", "unknown") else str(declared)
    layer_used, mismatch = declared, None
    if declared is None:
        layer_used = derived
    elif derived != "measured" and declared != derived:
        layer_used = derived
        mismatch = ("roofline.json 的 layer=%s 与真实 launch 几何推出的 %s 矛盾"
                    "（%s）—— 以 launch 几何为准" % (declared, derived, derived_why))
    base = {"layer": layer_used, "layer_declared": declared,
            "layer_derived": derived, "layer_why": d.get("layer_why") or derived_why,
            "layer_mismatch": mismatch,
            "binding": d.get("binding") or d.get("bound"),
            "binding_confidence": d.get("binding_confidence"),
            "roofline": str(p),
            "source": d.get("generated_by") or d.get("source") or "roofline.json",
            "measured_us": d.get("measured_us")
            or (d.get("binding_evidence") or {}).get("measured_us"),
            "launch": g, "cta_per_cu": g.get("launch_cta_per_cu"),
            "already_tried": ([g.get("tile_flat_basis")] if g.get("tile_flat") else [])}
    if layer_used in (None, "", "null", "unknown"):
        base.update(fail("layer_unknown",
                         "roofline.json 的 layer 为空/unknown —— 未知不许猜，先补分析",
                         _DERIVE_CMD))
        return base
    if layer_used not in LAYERS:
        base.update(fail("layer_unrecognized",
                         "layer=%r 不在四值里（%s）—— 先修分析层输出"
                         % (layer_used, "/".join(LAYERS)), _DERIVE_CMD))
        return base
    next_move, nm_why = derive_next_move(layer_used, d)
    mode = MODE_BY_LAYER.get(layer_used)
    base.update(next_move=next_move, next_move_why=nm_why,
                tried_and_failed=tried_and_failed(d),
                binding_confidence=d.get("binding_confidence"),
                withheld_bound=d.get("withheld_bound"))
    if mode is None:
        base.update(fail("layer_not_explorable", nm_why, _DERIVE_CMD))
        return base
    why = ("layer=%s / next_move=%s ⇒ mode=%s（%s）；%s"
           % (layer_used, next_move, mode, MODE_MEANING[mode], nm_why))
    if d.get("binding_confidence"):
        why += "；binding_confidence=%s" % d["binding_confidence"]
    if d.get("withheld_bound"):
        why += "；not_accounted 非空 ⇒ withheld_bound=true（模型只给方向，不给定量预测）"
    base.update(ok=True, reason="ok", mode=mode, explore_allowed=True,
                reason_detail=why, next_cmd=ADVANCE_CMD)
    if next_move in _DIAG_EXTRA:
        guidance, cmd = _DIAG_EXTRA[next_move]
        base["next_move_guidance"] = guidance
        if cmd:
            base["next_cmd"] = cmd
    return base


# ---------------------------------------------------------------- 四种起点角色

ROLE_ORACLE = "oracle"                     # 数学 oracle：_common.reference()，永不变化
ROLE_BASELINE = "frozen_baseline"          # 冻结测速基线：baselines/impl.py
ROLE_BEST = "confirmed_best"               # 当前已确认 best：账本 ACCEPTED + claim PASS
ROLE_EXPLORING = "exploring_impl"          # 探索中实现：未验证，不进交付

RULE_ORACLE = "永不变化，正确性唯一锚；候选不许替换它，也不许拿 best 当 oracle 去比正确性"
RULE_BASELINE = "冻结；改 benchmark 也要重测基线，不许用候选替换基线后拿新基线算 Δ"

ROLES = {
    ROLE_ORACLE: {"what": "数学 oracle（_common.reference()，fp32 逐专家）",
                  "mutable": False, "rule": RULE_ORACLE},
    ROLE_BASELINE: {"what": "冻结测速基线（baselines/impl.py / impl-a）",
                    "mutable": False, "rule": RULE_BASELINE},
    ROLE_BEST: {"what": "当前已确认 best（账本 ACCEPTED + claim PASS 的最好实现）",
                "mutable": True,
                "rule": "可作下一轮起点；只能来自账本，不能由 explore/forge 直接写入"},
    ROLE_EXPLORING: {"what": "探索中实现（未验证候选）",
                     "mutable": True,
                     "rule": "不进交付、不进 best；冠军先落这里，跑完 run/claim 才可能升级"},
}

_ROLE_FILES = {
    ROLE_ORACLE: ("_common.py",),
    ROLE_BASELINE: ("baselines/impl.py", "baselines/kernels.py"),
}
_ROLE_LABEL = {ROLE_ORACLE: "数学 oracle", ROLE_BASELINE: "冻结测速基线",
               ROLE_BEST: "当前 best", ROLE_EXPLORING: "探索中实现"}


def role_of_path(card, path) -> str:
    try:
        rel = str(Path(path).resolve().relative_to(Path(card).resolve()))
    except (ValueError, OSError):
        return "outside_card"
    rel = rel.replace("\\", "/")
    for role, files in _ROLE_FILES.items():
        for f in files:
            if rel == f or rel.startswith(f.rstrip("/") + "/"):
                return role
    if rel.startswith("best/") or rel.startswith("explore/"):
        return ROLE_EXPLORING
    return "other"


def guard_role_write(card, path) -> list:
    """
        写路径的角色门。返回问题清单；空 = 可以写。
    """
    role = role_of_path(card, path)
    if role in (ROLE_ORACLE, ROLE_BASELINE):
        return ["拒绝写 %s：该路径属于「%s」角色（%s）。%s"
                % (path, _ROLE_LABEL[role], role, ROLES[role]["rule"])]
    return []


# ---------------------------------------------------------------- 已知硬结论

KNOWN_REFUTED = (
    {"keyword": "split-k", "match": r"split[-_]?k",
     "reason": "split-K 三票否决：K=1024 太短；每 split 需 ≥10 k-pair；"
               "partial 流量 2sMN4 在 s=2 时 67MB ≫ payload"},
    {"keyword": "persistent", "match": r"persistent",
     "reason": "persistent 在本卡实测 +18.6% 更慢（359.1 vs 302.3 µs），路线已删"},
    {"keyword": "combine-fusion",
     "match": r"(combine|gemm2).*(融|fuse|fusion|epilogue)|(fuse|fusion).*(combine|gemm2)",
     "reason": "combine 融 gemm2 持平也输：bf16 atomic 20.97MB = 现状 20.97MB（正向持平），"
               "但 atomic RMW 每字节代价 > 纯 store，且多一次 zeros；fp32 = 54.5MB"},
    {"keyword": "gather-compact",
     "match": r"gather.*(compact|连续|contiguous)|(compact|连续).*gather",
     "reason": "A gather 压连续：gemm1 只快 0.84%、端到端 +3.2%（两条独立证据）"},
    {"keyword": "tile-transpose",
     "match": r"(tile|stage|transpose|转置).*(tune|扫|sweep)|(weight|权重).*transpose",
     "reason": "tile/stage/权重转置 6 组全更慢 —— 但只在 grid=40(<1 CTA/CU) 前提下；"
               "先修 grid 再重扫（§10.1）", "guard": "grid>=2cta"},
    {"keyword": "opus", "match": r"\bopus\b",
     "reason": "aiter.gemm_a16w16_opus：23.3 TF 且数值错"},
    {"keyword": "lightop-gate-up", "match": r"lightop.*gate[-_]?up|gate[-_]?up.*lightop",
     "reason": "lightop gate-up GEMM 150 µs，比我们慢 1.57×"},
    {"keyword": "hbird-grouped-large-me", "match": r"hbird.*grouped",
     "reason": "hbird grouped 的 M_e > 16 不适用（16 行 tile 会重复读 B）"},
)


def _cta_per_cu(card):
    if not card:
        return None
    d = load_roofline(card)
    v = launch_geometry(d).get("launch_cta_per_cu")
    if v is None:
        v = d.get("cta_per_cu")
    return _num_or_none(v)


def known_refuted_problems(cand, card=None) -> list:
    """候选是否撞上已知硬结论。tile 类带 guard：grid 未 ≥2 CTA/CU 时不许重扫。"""
    if not isinstance(cand, dict):
        return []
    text = " ".join(str(cand.get(k) or "") for k in
                    ("id", "direction", "change_scope", "hypothesis", "note",
                     "expected_evidence"))
    out = []
    for k in KNOWN_REFUTED:
        if not re.search(k["match"], text, re.I):
            continue
        if k.get("guard") == "grid>=2cta":
            cta = _cta_per_cu(card) if card else None
            if cta is None:
                out.append("候选撞已知硬结论「%s」：%s；且 roofline.json 没有 cta_per_cu，"
                           "无法证明 grid 已 ≥2 CTA/CU ⇒ 不许重扫" % (k["keyword"], k["reason"]))
            elif cta < 2.0:
                out.append("候选撞已知硬结论「%s」：%s（当前 cta_per_cu=%.2f < 2）"
                           % (k["keyword"], k["reason"], cta))
            continue
        out.append("候选撞已知硬结论「%s」：%s —— 不许重复试" % (k["keyword"], k["reason"]))
    return out


# ---------------------------------------------------------------- 纪律 1/2/4 校验

COST_VERDICTS = ("net_positive", "neutral", "net_negative", "unknown")
COST_KEYS = ("saves", "adds", "fits", "verdict", "basis")
FUSION_QUESTIONS = {
    "saves": "实际能省什么（多个消费者的数据不能全算已消除）",
    "adds": "消费者重算/布局交换/同步/地址计算",
    "fits": "寄存器/LDS/workspace/grid/occupancy 放得下吗",
    "recompute_vs_store": "保存还是重算",
    "concurrency_real": "并发是否真实（双 stream 只测竞争倾向，不算证据）",
}
SKIPPED_REASONS = ("already_selected", "arch_incompatible", "no_trigger",
                   "insufficient_evidence")
STATES = {
    "unconfirmed": "没有新鲜对照（用了历史/账本数）",
    "not_improved": "重复结果落入噪声",
    "unverified_methods": "缺少消融/机制证据",
    # 断链1 接通后新增：ACCEPTED + 可解读的消融/配对证据 ⇒ 方法级结论。
    # 证据不具决定性（缺件 / INCONCLUSIVE）时**仍**回 unverified_methods，
    # 绝不把「没测」升级成「有效」或「无效」。
    "effective": "消融/配对证据判该方法有正贡献",
    "ineffective": "消融/配对证据判该方法无正贡献",
}
# 改动个数的判定：**只认显式列表或分号**（业主 2026-12-02 规格）。
# 句内逗号不拆；`+`/`和` 这类自然语言连接词也不拆。
_CHANGE_SPLIT = re.compile(r"[;；]")


def _declared(cands) -> dict:
    return {c.get("id"): c for c in (cands.get("candidates") or [])
            if isinstance(c, dict) and c.get("id")}


def _is_baseline(cand) -> bool:
    c = cand or {}
    return (str(c.get("direction") or "") == "baseline"
            or str(c.get("action_class") or "") == "baseline")


def _is_calibration(cand) -> bool:
    return str((cand or {}).get("purpose") or "") == "calibration"


def _change_scope_parts(raw_scope) -> list:
    if isinstance(raw_scope, (list, tuple)):
        return [str(p).strip() for p in raw_scope if str(p).strip()]
    text = str(raw_scope or "").strip()
    return [p.strip() for p in _CHANGE_SPLIT.split(text) if p.strip()] if text else []


def _is_forge(cand) -> bool:
    return bool((cand or {}).get("forge") or (cand or {}).get("forge_evidence"))


def _is_fusion(cand) -> bool:
    kind = " ".join(str((cand or {}).get(k) or "") for k in
                    ("class", "kind", "action_class", "change_scope", "id"))
    return bool(re.search(r"fusion|融", kind, re.I))


def _auto_cost_account(basis, saves, adds, fits) -> dict:
    return {"saves": saves, "adds": adds, "fits": fits,
            "verdict": "unknown", "basis": basis, "_auto": True}


_DERIVED_KEYS = ["cost_account", "change_scope", "expected_evidence",
                 "precise_target_evidence"]


def derive_forge_disciplines(cand) -> dict:
    """
        为 forge 生成的**同方法超参变体**派生纪律字段（lead 批准的 (i)，三条约束）。
    """
    if not _is_forge(cand):
        # 手工候选也能派生（业主：新卡不该靠人补四个字段）：三项本来就能从候选
        # 自身的登记信息推出来。保持同样的三条约束，只是把覆盖面放大。
        #
        # fusion 仍然不派生：成本账依赖「融了哪几个 kernel、省几趟 HBM」，必须人算。
        # **声称要拿收益的候选不许派生**：purpose 不是 calibration 时这条候选就是
        if _is_fusion(cand):
            return {}
        purpose = str(cand.get("purpose") or "").strip().lower()
        if purpose and purpose != "calibration":
            return {}
        return _derive_generic_disciplines(cand)
    if _is_fusion(cand):
        return {"error": "forge 生成了 fusion 类候选 %r —— 超参扫描不可能产生融合类，"
                         "forge 有问题；拒绝自动派生纪律字段" % cand.get("id")}
    spec = cand.get("forge") or {}
    patch = spec.get("patch") if isinstance(spec, dict) else None
    patch_txt = json.dumps(patch, ensure_ascii=False, sort_keys=True) if patch else "未声明 patch"
    patch_keys = ",".join(sorted(patch)) if isinstance(patch, dict) else ""
    return {
        "cost_account": _auto_cost_account(
            "forge 派生（_auto）：仅改超参 %s，不改字节量/kernel 数；"
            "LDS/VGPR 由 forge 体检给出，不是人工核算" % patch_txt,
            {"bytes_saved": None, "kernels_removed": 0, "traffic_pct": 0.0},
            {"bytes_added": None, "kernels_added": 0,
             "notes": "同方法超参变体，不改数据流量与 kernel 数"},
            {"lds_kb": None, "vgpr_est": None, "cta_per_cu": None}),
        "change_scope": "forge:%s" % (patch_keys or str(cand.get("id"))),
        "expected_evidence": "K 组并排、expect=0%（未实测）",
        "precise_target_evidence": "同一批 runs/loop 记录里各变体的 cand_ms 并排列"
                                   "（base 只测一次，同口径可比）",
        "_derived": list(_DERIVED_KEYS),
    }


def _derive_generic_disciplines(cand) -> dict:
    cid = str(cand.get("id") or "")
    scope = str(cand.get("change_scope") or "").strip() or (
        "单方向改动：候选 %s（实施时收窄到一处）" % (cid or "?"))
    expect = str(cand.get("expect") or "").strip()
    return {
        "cost_account": _auto_cost_account(
            "派生（_auto）：只描述候选登记里写明的改动形态，未做任何流量/资源核算",
            "（未核算）本方向的收益形态：%s" % scope,
            "（未核算）预期新增开销：见 change_scope",
            "（未核算）资源是否放得下：未验"),
        "change_scope": scope,
        "expected_evidence": (
            "（未实测）runs/loop 里 tag=%s 的 cand_ms%s"
            % (cid, ("（候选声明 expect=%s）" % expect) if expect else "")),
        "precise_target_evidence": (
            "runs/loop/*.jsonl 里 tag=%s 的 cand_ms 与 base_ms 两列，"
            "且同一行 sig=true / acc_ok=true" % cid),
        "_derived": list(_DERIVED_KEYS),
    }


def _effective_cand(cand) -> tuple:
    derived = derive_forge_disciplines(cand)
    if derived.get("error") or not derived:
        return cand, derived
    merged = dict(cand)
    for k, v in derived.items():
        merged.setdefault(k, v)          # 人工已写的字段优先，派生只补缺
    return merged, derived


#: 三门共享的候选遍历：跳过派生报错的候选、把 error 当 problem、返回 (cand, tag)。
def _iter_effective(cands, tags):
    declared = _declared(cands)
    for tag in tags:
        cand, drv = _effective_cand(declared.get(tag) or {})
        yield tag, cand, drv


def cost_account_problems(cands, tags) -> tuple:
    """
        纪律 1：`cost_account` 必填；neutral/net_negative → 直接 refuted，**不跑实验**。
    """
    problems, refutations = [], []
    for tag, cand, drv in _iter_effective(cands, tags):
        if drv.get("error"):
            problems.append(drv["error"])
            continue
        if _is_calibration(cand) or _is_baseline(cand):
            continue      # 校准不声称收益；基线是参照物（不是改动）—— 都不需要成本账
        ca = cand.get("cost_account")
        if not isinstance(ca, dict):
            problems.append("候选 %s 缺 `cost_account`（纪律 1：先算成本账再试；"
                            "verdict=neutral/net_negative 的候选不消耗实验轮次）" % tag)
            continue
        miss = [k for k in COST_KEYS if k not in ca]
        if miss:
            problems.append("候选 %s 的 cost_account 缺字段 %s（必须有 %s）"
                            % (tag, ", ".join(miss), ", ".join(COST_KEYS)))
            continue
        verdict = str(ca.get("verdict") or "")
        if verdict not in COST_VERDICTS:
            problems.append("候选 %s 的 cost_account.verdict=%r 不合法（只允许 %s）"
                            % (tag, verdict, "/".join(COST_VERDICTS)))
            continue
        if ca.get("_auto") and verdict != "unknown":
            problems.append("候选 %s 的 cost_account 是机器派生（_auto），"
                            "verdict 只能是 unknown —— 派生判断不许有判 refuted 的权力"
                            % tag)
            continue
        basis = str(ca.get("basis") or "").strip()
        if not basis:
            problems.append("候选 %s 的 cost_account.basis 为空 —— 账不能只有结论没有依据"
                            % tag)
            continue
        if verdict in ("neutral", "net_negative"):
            refutations.append({"tag": tag, "verdict": verdict, "reason": basis,
                                "direction": cand.get("direction"),
                                "cost_account": ca})
    return problems, refutations


def fusion_check_problems(cands, tags) -> list:
    """纪律 2：`class: fusion` 的候选，五问缺任一 → 拒绝跑。"""
    problems = []
    for tag, cand, drv in _iter_effective(cands, tags):
        if drv.get("error"):
            problems.append(drv["error"])
            continue
        if not _is_fusion(cand):
            continue
        fc = cand.get("fusion_check")
        if not isinstance(fc, dict):
            problems.append("候选 %s 是融合类，但缺 `fusion_check` 五问：%s"
                            % (tag, " / ".join(FUSION_QUESTIONS)))
            continue
        miss = [k for k in FUSION_QUESTIONS if not str(fc.get(k) or "").strip()]
        if miss:
            problems.append("候选 %s 的融合五问缺 %s（每一问都必须写实，不许留空）"
                            % (tag, ", ".join(miss)))
    return problems


def change_scope_problems(cands, tags) -> list:
    """
        纪律 4：候选必须声明**单个**改动名（「每次一个变化」）。
    """
    problems = []
    for tag, cand, drv in _iter_effective(cands, tags):
        if drv.get("error"):
            problems.append(drv["error"])
            continue
        if _is_calibration(cand) or _is_baseline(cand):
            continue                          # 基线/校准没有"改了哪一处"
        parts = _change_scope_parts(cand.get("change_scope"))
        scope = " / ".join(parts)
        if not scope:
            problems.append(
                "候选 %s 缺 `change_scope`（纪律 4：一次只改一个）。\n"
                "  照抄这个形状（写**一处**改动，路径 + 改的是什么）：\n"
                "    - id: %s\n"
                "      change_scope: \"kernels/moe_gemm1.hip：gemm1 的 HIP 原生实现"
                "（BM128/BN128/BK32 双缓冲）\"\n"
                "  写「改了 kernel」这种没有路径的描述会被判缺失 —— "
                "必须能让人定位到具体文件与那一段。" % (tag, tag))
            continue
        if len(parts) > 1:
            # 拒绝信息必须给「怎么填」，不只是「不行」：实测 attempt-52 四道门各拒
            # 一次，agent 每次补一个字段再试，约 10 分钟耗在猜字段上。
            problems.append(
                "候选 %s 的 change_scope=%r 声明了 %d 个改动 —— 一次只许一个变化。\n"
                "  怎么改：拆成 %d 个独立候选，各写一行（ablate 会逐个归因）：\n"
                "    - id: %s-a\n"
                "      change_scope: \"kernels/moe_gemm1.hip：gemm1 的 HIP 原生实现\"\n"
                "    - id: %s-b\n"
                "      change_scope: \"baselines/impl-hip-gemm1.py：ctypes 接入冠军链\"\n"
                "  判据：`_change_scope_parts` 只认**显式列表或分号**（句内逗号不拆）。\n"
                "  想保留「一起改」的效果 → 先各自跑通，再用 ablate 归因，"
                "不要在一个候选里写两处。"
                % (tag, scope, len(parts), len(parts), tag, tag))
    return problems


#: §10.5 两字段的写法示例与区别（拒门里直接给可照抄的 YAML）。
_FIELD_HINTS = {
    "expected_evidence": (
        "      expected_evidence: \"PMC 的 SQ_WAIT_INST_LDS 下降、"
        "geometry.ctas 从 320 提到 >=640（每 CU 驻留 >=2 CTA）\"",
        "  `expected_evidence` = **预期看到什么现象**（机制层面，可证伪）。"
        "不要写「快 20%」——那是结果不是现象。"),
    "precise_target_evidence": (
        "      precise_target_evidence: \"runs/loop/*.jsonl 里 tag=impl-hip-gemm1 的 "
        "cand_ms 对比 base_ms；验收线 gemm1 <=0.75x 或整层 <0.15696 ms\"",
        "  `precise_target_evidence` = **精确到哪个指标哪一行**（可核对的坐标）。"
        "不要写「变快」——那是形容词。"),
}


def field_problems(cands, tags) -> list:
    """§10.5 四字段：expected_evidence / precise_target_evidence 必填；
    skipped_reason（跳过更高优先项）与 retry_reason（重试失败方法）条件必填。"""
    problems = []
    for tag, cand, drv in _iter_effective(cands, tags):
        if drv.get("error"):
            problems.append(drv["error"])
            continue
        if _is_calibration(cand) or _is_baseline(cand):
            continue      # 基线不声称收益，也就没有"预期看到什么证据"
        for key in ("expected_evidence", "precise_target_evidence"):
            if not str(cand.get(key) or "").strip():
                eg, why = _FIELD_HINTS[key]
                problems.append("候选 %s 缺 `%s`（§10.5）。\n%s\n  照抄这个形状：\n"
                                "    - id: %s\n%s" % (tag, key, why, tag, eg))
        skipped = cand.get("skipped") or cand.get("skipped_id") or cand.get("skipped_priority")
        if skipped and not str(cand.get("skipped_reason") or "").strip():
            problems.append("候选 %s 跳过了更高优先项 %r，但没写 `skipped_reason`"
                            "（枚举：%s）" % (tag, skipped, "/".join(SKIPPED_REASONS)))
        sr = cand.get("skipped_reason")
        if sr and str(sr) not in SKIPPED_REASONS:
            problems.append("候选 %s 的 skipped_reason=%r 不在枚举里（%s）"
                            % (tag, sr, "/".join(SKIPPED_REASONS)))
        retry = cand.get("retry") or cand.get("retry_of")
        if retry and not str(cand.get("retry_reason") or "").strip():
            problems.append("候选 %s 是重试（retry_of=%r），但没写 `retry_reason` —— "
                            "重试之前失败的方法必须说清这次为什么不一样" % (tag, retry))
    return problems


def precheck_run(card, cands, tags, forced=()) -> dict:
    """
    `loop.py run` 的纪律前置校验。返回 {problems, refutations, derived}。
    """
    global _EVIDENCE_CARD
    try:
        _EVIDENCE_CARD = Path(card)
    except (TypeError, ValueError):
        _EVIDENCE_CARD = None
    tags = [t for t in tags if t not in set(forced or ())]
    problems, refutations = [], []
    p, r = cost_account_problems(cands, tags)
    problems += p
    refutations += r
    problems += fusion_check_problems(cands, tags)
    problems += change_scope_problems(cands, tags)
    problems += field_problems(cands, tags)
    declared = _declared(cands)
    derived = {}
    for tag in tags:
        cand = declared.get(tag) or {}
        problems += known_refuted_problems(cand, card)
        d = derive_forge_disciplines(cand)
        if d and not d.get("error"):
            derived[tag] = sorted(k for k in d if not k.startswith("_") and k not in cand)
    return {"problems": problems, "refutations": refutations, "derived": derived}


# ---------------------------------------------------------------- 证据生产（断链1）

# 断链：`candidate_state` 读 `ablation_evidence` / `paired_verified`，但全仓没有
# 生产者 —— 三状态永远停在 `unverified_methods`。生产者必须由 `candidate_state`
# **就地**调用：账本是 loop.py 一次 `append_record(card, _rec)` 落盘的，证据要在
# 判定发生的那一点生产并回填到同一个 dict 里，否则「生产者」又成了没人调的函数。
#
# 判据不在本模块复制：ablate 的 delta/significant/claimable 来自
# `engine/ablate.py`（其判据又是 `scripts/tools/ablate.py` 的 3×MAD 唯一实现）；
_EVIDENCE_CARD = None


def _jsonl_evidence(card, sub):
    d = Path(card) / "runs" / sub
    if not d.is_dir():
        return []
    out = []
    for f in sorted(d.glob("*.jsonl")) + sorted(d.glob("*.json")):
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rows = []
        if f.suffix == ".json":
            try:
                doc = json.loads(text)
            except ValueError:
                continue
            rows = doc if isinstance(doc, list) else [doc]
        else:
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
        out.extend((f, r) for r in rows if isinstance(r, dict))
    return out


def _rel_to_card(path, card) -> str:
    try:
        return str(Path(path).relative_to(Path(card)))
    except ValueError:
        return str(path)


def derive_ablation_evidence(card, tag) -> dict | None:
    """
        生产者①：从 `<卡>/runs/ablate/*.jsonl` 派生 `ablation_evidence`。
    """
    tag = str(tag or "")
    if not tag:
        return None
    hits = [(p, r) for p, r in _jsonl_evidence(card, "ablate")
            if str(r.get("champion") or r.get("tag") or "") == tag]
    if not hits:
        return None
    path, rec = hits[-1]                     # 文件序 = append-only，后者更新
    changes = [c for c in (rec.get("changes") or []) if isinstance(c, dict)]
    measured = [c for c in changes
                if c.get("attribution_ms") is not None
                and c.get("claimable") is True and c.get("significant") is True]
    contributed = [c for c in measured if c.get("contributed") is True]
    not_contributed = [c for c in measured if c.get("contributed") is False]
    if contributed:
        best = max(contributed, key=lambda c: float(c.get("attribution_ms") or 0.0))
        verdict = "effective"
    elif not_contributed:
        best = not_contributed[0]
        verdict = "ineffective"
    else:
        return None
    return {
        "method_id": str(best.get("id") or best.get("tag") or ""),
        "attribution_ms": float(best.get("attribution_ms") or 0.0),
        "noise_floor_ms": None,
        "verdict": verdict,
        "significant": bool(best.get("significant")),
        "claimable": bool(best.get("claimable")),
        "champion_tag": tag,
        "champion_ms": rec.get("champion_ms"),
        "script_status": rec.get("status"),
        "measured_n": len(measured),
        "missing_n": rec.get("missing_n"),
        "changes": [{"id": c.get("id"), "attribution_ms": c.get("attribution_ms"),
                     "contributed": c.get("contributed")} for c in changes],
        "source": _rel_to_card(path, card),
        "ts": rec.get("ts"),
        "note": "" if verdict == "effective"
                else "消融可测但无正贡献（contributed=False）",
    }


def derive_paired_verified(card, tag) -> dict | None:
    """
        生产者②：从 `<卡>/runs/paired/*.jsonl` 派生 `paired_verified`。
    """
    tag = str(tag or "")
    if not tag:
        return None
    hits = [(p, r) for p, r in _jsonl_evidence(card, "paired")
            if tag in (str(r.get("candidate") or ""),
                       str(r.get("candidate_variant") or ""))]
    if not hits:
        return None
    path, rec = hits[-1]
    ass = rec.get("assessment") if isinstance(rec.get("assessment"), dict) else {}
    rounds = int(ass.get("rounds_run") or len(rec.get("rounds") or []) or 0)
    status = str(ass.get("status") or "")
    if rounds < 4:
        return None                          # paired.py 自己也拒绝 <4 轮
    if status not in ("improved", "harmful"):
        return None                          # 未过配对门 ≠ 验证过
    all_passed = bool(ass.get("improved"))
    return {
        "variants": [rec.get("control_variant"), rec.get("candidate_variant")],
        "rounds": rounds,
        "all_passed": all_passed,
        "status": status,
        "verdict": "effective" if all_passed else "ineffective",
        "round_speedups": ass.get("round_speedups"),
        "noise_gate_speedup": ass.get("noise_gate_speedup"),
        "control": rec.get("control"),
        "candidate": rec.get("candidate"),
        "source": _rel_to_card(path, card),
        "ts": rec.get("ts"),
    }


def collect_evidence(card, rec) -> dict:
    """把两个证据生产者合起来：返回要回填的字段（没证据就不出现，不写空值）。"""
    if card is None or not isinstance(rec, dict):
        return {}
    tag = str(rec.get("tag") or "")
    out = {}
    if not rec.get("ablation_evidence"):
        ev = derive_ablation_evidence(card, tag)
        if ev:
            out["ablation_evidence"] = ev
    if not rec.get("paired_verified"):
        pv = derive_paired_verified(card, tag)
        if pv:
            out["paired_verified"] = pv
    return out


_DECISIVE = ("effective", "ineffective")


def evidence_state(rec) -> str | None:
    """
        消费端：把回填的证据映射成方法级状态（effective / ineffective）。
    """
    pv = rec.get("paired_verified")
    if isinstance(pv, dict) and pv.get("verdict") in _DECISIVE:
        return str(pv["verdict"])
    av = rec.get("ablation_evidence")
    if isinstance(av, dict) and av.get("verdict") in _DECISIVE:
        return str(av["verdict"])
    return None


def _card_of_record(rec, card=None) -> Path | None:
    if card is not None:
        return Path(card)
    ctx = _EVIDENCE_CARD
    if ctx is None:
        return None
    want = str((rec or {}).get("card") or "")
    if want and Path(ctx).name != want:
        return None
    return Path(ctx)


# ---------------------------------------------------------------- 三状态

def candidate_state(rec, card=None) -> str | None:
    """
    §10.7 三个正式状态 + 断链1接通后的方法级两态。
    """
    if not isinstance(rec, dict):
        return None
    _card = _card_of_record(rec, card)
    if _card is not None:
        rec.update(collect_evidence(_card, rec))
    if str(rec.get("base_source") or "") == "ledger":
        return "unconfirmed"
    dec = str(rec.get("decision") or "")
    if dec in ("INCONCLUSIVE", "REJECTED_NO_GAIN"):
        return "not_improved"
    if _decisions().is_accepted(dec):
        return evidence_state(rec) or "unverified_methods"
    return None


def state_note(state) -> str:
    return STATES.get(str(state or ""), "")


# ---------------------------------------------------------------- 两证据门

EVIDENCE_TYPES = ("kernel", "e2e", "cost_account", "pmc", "isa", "profile", "source")


def parse_evidence(items) -> list:
    out = []
    for it in items or []:
        s = str(it)
        if ":" not in s:
            out.append(("invalid", s.strip()))
            continue
        typ, _, text = s.partition(":")
        out.append((typ.strip().lower(), text.strip()))
    return out


def refutation_evidence_problems(evidence) -> list:
    """
    §10.8.1：证否要两条**独立**证据；单一口径的「更慢」不足以 direction-refuted。
    """
    ev = parse_evidence(evidence)
    bad = [x for t, x in ev if t == "invalid"]
    if bad:
        return ["--evidence 格式必须是 `type:text`，收到：%s（合法 type：%s）"
                % ("; ".join(bad), "/".join(EVIDENCE_TYPES))]
    unknown = [t for t, _ in ev if t not in EVIDENCE_TYPES]
    if unknown:
        return ["--evidence 的 type 不合法：%s（合法 type：%s）"
                % (", ".join(unknown), "/".join(EVIDENCE_TYPES))]
    empty = [t for t, x in ev if not x]
    if empty:
        return ["--evidence 的 %s 条内容为空 —— 证据必须能指到具体数/行" % ", ".join(empty)]
    types = {t for t, _ in ev}
    if "cost_account" in types:
        return []
    if len(types) >= 2:
        return []
    if not ev:
        return ["证否必须带 `--evidence`（≥2 条独立证据，或 1 条 cost_account 流量账）。"
                "单一口径的「更慢」不足以否掉一个方向（今天三条无效负结论的直接防护）"]
    # 注意：这段文字里含字面百分号（「单 kernel −0.84%」），与 `%`-格式化冲突 ⇒
    # 原先直接 % 会 TypeError，导致 `direction-refuted` 这条命令**永远抛异常**。
    # 改用 f-string，字面 % 不再参与格式化。
    return [f"证否只有 {len(ev)} 条证据（type={'/'.join(sorted(types))}）"
            "—— 需要 ≥2 条**不同口径**的独立证据"
            "（如 kernel:单 kernel −0.84% + e2e:端到端 +3.2%），或一条 cost_account"
            " 流量账；单一口径的「更慢」不足以 direction-refuted"]


# ---------------------------------------------------------------- 冠军 / frontier 派生

def _significant_fn():
    fn = getattr(sys.modules.get("__main__"), "_significant", None)
    if fn is not None:
        return fn
    try:
        return sibling("loop")._significant
    except Exception:                              # noqa: BLE001
        return None


def _sig(base, cand) -> tuple:
    fn = _significant_fn()
    if fn is None:
        return False, "加载不到 loop._significant —— 判据缺失时不出结论"
    res = fn({"median_ms": base.get("cand_ms"), "mad_ms": base.get("mad") or 0.0},
             {"median_ms": cand.get("cand_ms"), "mad_ms": cand.get("mad") or 0.0})
    if isinstance(res, tuple) and len(res) >= 2:
        return bool(res[0]), (res[2] if len(res) > 2 else "")
    return bool(res), ""


def batch_standings(records, tags) -> dict:
    """
        从账本派生「本批冠军 + frontier」（REVIEW-3 §3）。
    """
    tags = [str(t) for t in (tags or [])]
    latest = {}
    for r in records or []:
        if not isinstance(r, dict) or str(r.get("tag")) not in tags:
            continue
        if r.get("cand_ms") is not None:
            latest[str(r["tag"])] = r        # 记录按文件顺序，后者覆盖前者 = 最新
    if not latest:
        return {"status": "no_records", "tags": tags, "champion": None,
                "frontier": [], "reason": "本批没有任何带 cand_ms 的记录"}

    def row(t, r):
        return {"tag": t, "ms": r.get("cand_ms"), "decision": r.get("decision"),
                "state": r.get("candidate_state"), "delta_vs_champion_ms": None}

    accepted = {t: r for t, r in latest.items()
                if _decisions().is_accepted(r.get("decision"))}
    if not accepted:
        frontier = [row(t, r) for t, r in sorted(latest.items(),
                                                 key=lambda kv: kv[1]["cand_ms"])]
        return {"status": "no_accepted", "champion": None, "frontier": frontier,
                "reason": "本批 %d 条记录里没有 ACCEPTED（判定：%s）"
                          % (len(latest), ", ".join("%s=%s" % (t, r.get("decision"))
                                                    for t, r in sorted(latest.items())))}
    ranked = sorted(accepted.items(), key=lambda kv: kv[1]["cand_ms"])
    champ_tag, champ = ranked[0]
    tied = [{"tag": t, "ms": r.get("cand_ms"), "reason": why}
            for t, r in ranked[1:] for sig, why in [_sig(champ, r)] if not sig]
    frontier = []
    for t, r in sorted(latest.items(), key=lambda kv: kv[1]["cand_ms"]):
        if t == champ_tag:
            continue
        item = row(t, r)
        item["delta_vs_champion_ms"] = (r["cand_ms"] - champ["cand_ms"]
                                        if r.get("cand_ms") is not None else None)
        frontier.append(item)
    out = {"status": "champion",
           "champion": {"tag": champ_tag, "ms": champ.get("cand_ms"),
                        "mad": champ.get("mad"), "decision": champ.get("decision"),
                        "base_source": champ.get("base_source"),
                        "candidate_state": champ.get("candidate_state")},
           "frontier": frontier, "tags": tags,
           "note": "冠军=本批 ACCEPTED 且 cand_ms 最小；frontier=同批其余记录（都已入账）"}
    if tied:
        # 差异在噪声内 ≠ 冠军确定。要求用 paired.py 复测，而不是挑一个数报出去。
        out.update(status="noise_tie", tied=tied,
                   paired_cmd=("python3 -I Plugins/ops/engine/loop.py -C <卡> paired "
                               "--control %s --candidate %s"
                               % (champ_tag, tied[0]["tag"])),
                   reason=("前两名 %s=%.5fms 与 %s=%.5fms 的差异未过 3×MAD 噪声门 ⇒ "
                           "冠军未定；用 paired.py 做 4 轮 AB/BA 复测"
                           % (champ_tag, champ["cand_ms"], tied[0]["tag"], tied[0]["ms"])))
    return out


# ---------------------------------------------------------------- 记录发现（CLI 用）

def discover_records(card) -> list:
    """
    为 CLI 发现账本记录：卡内 runs/loop → `.artifacts` 下的运行账本。
    """
    card = Path(card)

    def load(paths):
        out = []
        for p in paths:
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return out

    return (load(sorted((card / "runs" / "loop").glob("*.jsonl")))
            or load(sorted((REPO_ROOT / ".artifacts").glob(
                "*/%s_*/runs/loop/*.jsonl" % card.name))))


# ---------------------------------------------------------------- 模板校验

ANALYSIS_SECTIONS = ("当前输入与 kernel", "观察及原件", "候选修改", "预期变化",
                     "推翻假设的结果")
REPORT_ITEMS = ("问题与环境", "热点与瓶颈证据", "为什么这样改", "文件/符号与调用链",
                "最小差异", "正确性矩阵", "未采集性能", "同口径 profile/ISA",
                "失败条件/回退", "三分类交付")


def template_problems(path, kind) -> list:
    """模板结构校验（analysis 五段式 / report 10 项）。缺段 = 结构不完整。"""
    p = Path(path)
    if not p.is_file():
        return ["模板文件不存在：%s" % p]
    text = p.read_text(encoding="utf-8", errors="replace")
    if kind == "report":
        return ["report 模板缺第 %d 项「%s」" % (i, item)
                for i, item in enumerate(REPORT_ITEMS, 1)
                if not re.search(r"(?m)^\s*(?:#+\s*)?%d[.、) ]" % i, text)
                and item not in text]
    return [("analysis 模板缺「%s」段" % s) for s in ANALYSIS_SECTIONS if s not in text]


# ---------------------------------------------------------------- 命令实现

def _json_flag(a) -> bool:
    return bool(getattr(a, "json_out", False) or getattr(a, "json", False))


def _emit_contract(payload) -> None:
    line = json.dumps(payload, ensure_ascii=False, default=str)
    jl = getattr(sys.modules.get("__main__"), "_json_line", None)
    if jl is not None:
        jl(line)
    else:
        print(line)


def cmd_diagnose(a) -> int:
    """`loop.py -C <卡> diagnose` —— explore/advance 之前的决策门。"""
    card = Path(a.card)
    diag = diagnose(card)
    if _json_flag(a):
        _emit_contract({"ok": bool(diag.get("ok")), "action": "diagnose",
                        "diagnose": diag})
        return 0 if diag.get("ok") else 2
    print("卡片 %s" % card)
    print("  binding   %s%s" % (diag.get("binding") or "unknown",
                                ("（confidence=%s）" % diag["binding_confidence"])
                                if diag.get("binding_confidence") else ""))
    print("  layer     %s" % (diag.get("layer") or "unknown"))
    if diag.get("layer_why"):
        print("  layer_why %s" % diag["layer_why"])
    if diag.get("layer_mismatch"):
        print("  ⚠ %s" % diag["layer_mismatch"])
    g = diag.get("launch") or {}
    if g:
        print("  launch    launch_ctas=%s / CU=%s（%.2f CTA/CU）/ resident=%s / waves=%s"
              % (g.get("launch_ctas"), g.get("cu_count"),
                 g.get("launch_cta_per_cu") or 0, g.get("resident_cta_per_cu"),
                 g.get("waves")))
        if g.get("block_ctas") is not None:
            print("            （block 维 ctas=%s 只作对账，不是 launch 事实）"
                  % g["block_ctas"])
    if diag.get("measured_us") is not None:
        print("  measured  %.2f µs" % diag["measured_us"])
    print("  source    %s" % diag.get("source"))
    if diag.get("withheld_bound"):
        print("  withheld_bound=true（not_accounted 非空：模型只给方向，不给定量预测）")
    _tried = diag.get("tried_and_failed") or diag.get("already_tried") or []
    if _tried:
        print("  已试并失败（**别再走一遍**）")
        for t in _tried:
            print("    · %s" % t)
    print()
    if diag.get("ok"):
        print("决策：layer=%s → mode=%s（%s）" % (
            diag.get("layer"), diag["mode"], MODE_MEANING[diag["mode"]]))
        print("      next_move=%s" % diag.get("next_move"))
        print("理由：%s" % diag.get("next_move_why", ""))
        if diag.get("next_move_guidance"):
            print("下一步：%s" % diag["next_move_guidance"])
        print("命令：%s" % diag.get("next_cmd"))
        return 0
    print("拒绝跑：%s" % diag.get("reason"))
    print("下一步：%s" % diag.get("next_cmd"))
    return 2


__all__ = [
    "LAYERS", "MODE_BY_LAYER", "MODE_MEANING", "ROLES", "ROLE_ORACLE",
    "ROLE_BASELINE", "ROLE_BEST", "ROLE_EXPLORING", "KNOWN_REFUTED",
    "COST_VERDICTS", "FUSION_QUESTIONS", "SKIPPED_REASONS", "STATES",
    "load_roofline", "diagnose", "launch_geometry", "derive_layer",
    "derive_next_move", "tried_and_failed", "CHANGE_IMPL_REF",
    "NEXT_MOVES", "role_of_path", "guard_role_write", "known_refuted_problems",
    "cost_account_problems", "fusion_check_problems", "change_scope_problems",
    "field_problems", "derive_forge_disciplines", "precheck_run",
    "candidate_state", "state_note", "parse_evidence",
    "derive_ablation_evidence", "derive_paired_verified", "collect_evidence",
    "evidence_state", "refutation_evidence_problems", "batch_standings",
    "discover_records", "template_problems", "ANALYSIS_SECTIONS", "REPORT_ITEMS",
    "cmd_diagnose",
]
