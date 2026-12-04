#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""innovate —— 算法级重写候选：传统优化（P0–P3）全部失效后的最后手段。

## 为什么需要它

`roofline.json` 说卡在哪个轴，`method_options.py` 从 31 个方法里挑「怎么把同一份
计算组织得更快」。但有一类情况两个工具都覆盖不到：**P0–P3 全被证据否掉之后**，
剩下的唯一杠杆是「换算法」——online softmax、IO-aware 重写、dropless MoE、
块稀疏跳过……这些改的不是 tile / stage / occupancy，是「计算本身写出什么、读写多少」。

没有这一步，agent 只能：
- 把已经判死的 tile 参数再扫一遍（本仓实测全平）；
- 或者凭印象写一个「快了但结果变了」的实现（创新算法最大的风险）。

## 它做什么

    输入：一张算子卡（skill 卡目录，或 atlas 卡 id）+ 可选 roofline / binding 覆盖
    输出：按适用性排序的算法级重写候选，每条带：
          · gate 状态（P0–P3 是否逐级有证据否掉）
          · 逐条 precondition 的三态判定（✓ 满足 / ✗ 不满足 / ? 证据不足）
          · math_equivalence（严格等价 / 容差内）与 verification
          · 本卡已实测否掉的关联方法（blocked_by 风格）

**只做排序，不做判定** —— 它不会说「换个算法一定快」，只说「按本卡证据，
这些重写的适用前提是否成立」。收益与正确性结论仍归 `loop.py run`。

## 纪律（写在输出里，不是注释）

1. **gate first**：P0–P3 没有逐级否证 ⇒ 只输出候选清单，`禁止进入实现`。
   仍会排序（帮人准备），但首屏必须打警告；`--strict-gate` 时退出码 2。
2. **等价性优先**：每条候选都带 `math_equivalence` 与 `verification`；
   没有这些字段的条目直接判 `malformed`（配置错误要显式，不许静默跳过）。
3. **unknown ≠ pass**：证据不足标 `?`，硬前提（`on_missing: reject`）的 unknown
   按「不适用」处理——这是防止「不知道就上」的关键。
4. **不跑基准**：本工具只读卡与静态配置，不启动任何 GPU 工作。

## 用法

    python3 -I scripts/innovate.py --card Plugins/ops/skills/op-moe-layer-l1
    python3 -I scripts/innovate.py --card flash-attention-fwd --binding memory
    python3 -I scripts/innovate.py --card op-moe-layer-l1 --roofline /tmp/fake.json
    python3 -I scripts/innovate.py --card op-moe-layer-l1 --gate-evidence /tmp/gate.json
    python3 -I scripts/innovate.py --card op-moe-layer-l1 --json

退出码：0 = 有候选（gate 是否通过不影响退出码，除非 --strict-gate）；
        1 = 没有候选 / 输入错误；2 = --strict-gate 且 gate 未通过。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "Plugins" / "ops" / "op-atlas" / "algorithmic-innovations.yaml"
CARDS_DIR = ROOT / "Plugins" / "ops" / "op-atlas" / "cards"
SKILLS_DIR = ROOT / "Plugins" / "ops" / "skills"
REGISTRY = ROOT / "Plugins" / "ops" / "references" / "method_registry.json"

BINDINGS = ("memory", "compute", "latency", "occupancy", "mixed")

#: gate 里「已经试过并记录」的 verdict；其余（pending/unknown）不算否证。
GATE_TERMINAL = {"done", "refuted", "ineffective", "failed"}

#: P0–P3 里每一档对应的 method_registry id（gate 推断用；YAML 里也写了一份）。
P2_MIN_REFUTED = 3


# ────────────────────────────── 读文件（容错） ──────────────────────────────

def _read_yaml(path: Path, default=None):
    """容错读 YAML。缺文件/坏文件都返回 default —— 卡缺文件是常态。"""
    try:
        import yaml
    except ImportError:                                    # pragma: no cover
        raise SystemExit(
            "缺 PyYAML：本工具读 algorithmic-innovations.yaml 需要 yaml。"
            "装法：python3 -m pip install pyyaml（或复用环境里已有的）")
    try:
        d = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {} if default is None else default
    if d is None:
        return {} if default is None else default
    return d


def _read_json(path: Path, default=None):
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {} if default is None else default
    return d if isinstance(d, (dict, list)) else ({} if default is None else default)


# ────────────────────────────── 卡解析 ──────────────────────────────

def _atlas_id(skill_dir_name: str) -> str:
    """skill 目录名 → atlas 卡 id（`op-moe-layer-l1` → `moe-layer-l1`）。

    与 engine/card.py::atlas_id 同一约定；本脚本不 import engine（-I 下不可靠），
    但约定只有一处，改的时候两边一起改。
    """
    return skill_dir_name[3:] if skill_dir_name.startswith("op-") else skill_dir_name


def _looks_like_card_dir(p: Path) -> bool:
    return p.is_dir() and any((p / f).is_file()
                              for f in ("contract.yaml", "shapes.yaml", "roofline.json"))


def resolve_card(spec: str) -> Dict[str, Any]:
    """把 `--card` 的几种写法归一成 {kind, skill_dir, atlas_path}。

    支持：
      · skill 卡目录路径（绝对 / 相对 repo 根 / 相对 cwd）
      · atlas 卡 yaml 路径
      · 卡名：`moe-layer-l1` / `op-moe-layer-l1` / `flash-attention-fwd`
    """
    raw = str(spec).strip()
    if not raw:
        raise SystemExit("--card 为空：需要卡目录或卡 id")
    p = Path(raw)
    tried: List[str] = []

    # ① 路径（绝对 / 相对 cwd / 相对 repo 根）
    path_cands = [p] if p.is_absolute() else [Path.cwd() / p, ROOT / p]
    for c in path_cands:
        tried.append(str(c))
        if _looks_like_card_dir(c):
            return {"kind": "skill", "skill_dir": c.resolve(), "atlas_path": None}
        if c.is_file() and c.suffix in (".yaml", ".yml"):
            return {"kind": "atlas", "skill_dir": None, "atlas_path": c.resolve()}

    # ② 卡名 / atlas id
    name = p.name
    atlas = CARDS_DIR / ("%s.yaml" % name)
    if atlas.is_file():
        skill = SKILLS_DIR / ("op-%s" % name)
        return {"kind": "skill" if _looks_like_card_dir(skill) else "atlas",
                "skill_dir": skill.resolve() if _looks_like_card_dir(skill) else None,
                "atlas_path": atlas.resolve()}
    for n in (name, "op-%s" % name):
        skill = SKILLS_DIR / n
        tried.append(str(skill))
        if _looks_like_card_dir(skill):
            aid = _atlas_id(n)
            ap = CARDS_DIR / ("%s.yaml" % aid)
            return {"kind": "skill", "skill_dir": skill.resolve(),
                    "atlas_path": ap.resolve() if ap.is_file() else None}

    raise SystemExit(
        "--card 解析失败：%r\n  试过：\n    %s\n  可选写法：skill 卡目录 / atlas 卡 id"
        "（如 flash-attention-fwd）/ op-<name>" % (raw, "\n    ".join(tried)))


def _load_knowledge(card_dir: Optional[Path]) -> Tuple[Dict[str, str], List[dict], bool, str]:
    """读卡内负知识 / 策略记忆 / route-eval 证据。

    返回 (refuted: {method_id: reason}, entries: [...], route_eval_done, source)。
    数据源（后者覆盖前者）：
      ① knowledge/refuted_methods.json ② knowledge/strategy_memory.json
      ③ candidates.yaml 里出现 route_eval / 换库结论
    """
    refuted: Dict[str, str] = {}
    entries: List[dict] = []
    route_done = False
    sources: List[str] = []
    if card_dir is None:
        return refuted, entries, route_done, ""

    rf = card_dir / "knowledge" / "refuted_methods.json"
    if rf.is_file():
        d = _read_json(rf, {})
        sources.append("knowledge/refuted_methods.json")
        for e in (d.get("entries") or []):
            if isinstance(e, dict) and e.get("method_id"):
                entries.append(e)
                refuted[str(e["method_id"])] = "%s（%s）" % (
                    e.get("evidence") or "", e.get("verdict") or "?")
        for mid in (d.get("methods") or []):
            if isinstance(mid, str):
                refuted.setdefault(mid, "本卡已实测否掉")

    sm = card_dir / "knowledge" / "strategy_memory.json"
    if sm.is_file():
        d = _read_json(sm, {})
        sources.append("knowledge/strategy_memory.json")
        for e in (d.get("entries") or []):
            if not isinstance(e, dict):
                continue
            entries.append(e)
            mid = str(e.get("method_id") or "")
            if mid:
                refuted[mid] = "%s（%s）" % (
                    e.get("evidence") or "", e.get("verdict") or "?")
            blob = (mid + " " + str(e.get("evidence") or "")).lower()
            if e.get("verdict") in GATE_TERMINAL and (
                    "route" in blob or "换库" in blob or "tilelang" in blob
                    or "hipblaslt" in blob or "lightop" in blob or "aiter" in blob):
                route_done = True

    # route-eval：卡内自带结论（nextstep 的 A4 门要求把它写进 candidates.yaml）
    for fn in ("knowledge/route_eval.json", "route_eval.json"):
        f = card_dir / fn
        if f.is_file():
            route_done = True
            sources.append(fn)
    cand = card_dir / "candidates.yaml"
    if cand.is_file():
        try:
            txt = cand.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            txt = ""
        if re.search(r"(?m)^\s*route_eval\s*:", txt):
            route_done = True
            sources.append("candidates.yaml:route_eval")
    return refuted, entries, route_done, " + ".join(sources)


# ────────────────────────────── 事实抽取 ──────────────────────────────

def _deep_get(d, *path, default=None):
    cur = d
    for k in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
        if cur is None:
            return default
    return cur


def _flatten_text(*chunks) -> str:
    out = []
    for c in chunks:
        if isinstance(c, str):
            out.append(c)
        elif isinstance(c, (list, tuple)):
            out.extend(str(x) for x in c)
        elif isinstance(c, dict):
            out.extend(str(v) for v in c.values() if isinstance(v, (str, int, float)))
    return " ".join(out).lower()


def _guess_family(math: str, name: str) -> Optional[str]:
    blob = ("%s %s" % (math, name)).lower()
    for fam, kws in (
            ("attention", ("attention", "flash", "mla", "softmax(qk", "mha", "mqa")),
            ("moe", ("moe", "expert", "router", "topk")),
            ("gemm", ("gemm", "matmul", "mm", "bmm")),
            ("norm", ("rmsnorm", "layernorm", "norm")),
            ("kv", ("kv", "paged")),
            ("linear-attn", ("linear-attn", "gdn", "recurrent", "chunked scan")),
            ("elementwise", ("elementwise", "add", "mul")),
            ("activation", ("silu", "gelu", "swiglu", "gelu")),
    ):
        if any(k in blob for k in kws):
            return fam
    return None


def load_card(spec: str) -> Dict[str, Any]:
    """读卡 → 统一的事实 dict（只做 I/O 与归一化，不做判定）。"""
    res = resolve_card(spec)
    skill_dir: Optional[Path] = res.get("skill_dir")
    atlas_path: Optional[Path] = res.get("atlas_path")
    if atlas_path is None and skill_dir is not None:
        # 已经按 skill 路径进来：回填 atlas 卡（名字约定 op-<atlas id>）
        ap = CARDS_DIR / ("%s.yaml" % _atlas_id(skill_dir.name))
        atlas_path = ap if ap.is_file() else None

    atlas = _read_yaml(atlas_path, {}) if atlas_path else {}
    if not isinstance(atlas, dict):
        atlas = {}
    contract = _read_yaml(skill_dir / "contract.yaml", {}) if skill_dir else {}
    shapes = _read_yaml(skill_dir / "shapes.yaml", {}) if skill_dir else {}
    roofline = _read_json(skill_dir / "roofline.json", {}) if skill_dir else {}
    if not isinstance(contract, dict):
        contract = {}
    if not isinstance(shapes, dict):
        shapes = {}
    if not isinstance(roofline, dict):
        roofline = {}

    refuted, strategy_entries, route_done, knowledge_src = _load_knowledge(skill_dir)

    card_id = atlas.get("id") or (skill_dir.name if skill_dir else None) \
        or (atlas_path.stem if atlas_path else "?")
    math = str(contract.get("math") or atlas.get("math") or "")
    formula = str(_deep_get(atlas, "semantics", "formula", default="") or "")
    layer = str(atlas.get("layer") or roofline.get("layer") or "")
    family = atlas.get("family") or _guess_family(math, str(card_id))
    surfaces = atlas.get("surfaces") or []

    # binding：CLI 覆盖 > roofline > atlas floor > atlas regimes > roofline regimes
    binding, binding_src = (None, "未定")
    if roofline.get("binding") in BINDINGS:
        binding, binding_src = roofline["binding"], "roofline.json:binding"
    elif roofline.get("bound") in BINDINGS:
        binding, binding_src = roofline["bound"], "roofline.json:bound"
    elif _deep_get(atlas, "floor", "binding") in BINDINGS:
        binding = _deep_get(atlas, "floor", "binding")
        binding_src = "atlas:%s.floor.binding" % card_id
    elif _deep_get(atlas, "last_verdict", "floor", "binding") in BINDINGS:
        # flash-attention-fwd 这类卡的 floor 在 last_verdict 里（schema 两版并存）
        binding = _deep_get(atlas, "last_verdict", "floor", "binding")
        binding_src = "atlas:%s.last_verdict.floor.binding" % card_id
    else:
        regimes = _deep_get(atlas, "last_verdict", "regimes", default={}) or {}
        bounds = {str(v.get("bound")) for v in regimes.values()
                  if isinstance(v, dict) and v.get("bound") in BINDINGS}
        if len(bounds) == 1:
            binding = bounds.pop()
            binding_src = "atlas:last_verdict.regimes"
        elif len(bounds) > 1:
            binding, binding_src = "mixed", "atlas:last_verdict.regimes(多种)"
        else:
            by_regime = roofline.get("bound_by_regime")
            if isinstance(by_regime, dict):
                vals = {str(v) for v in by_regime.values() if v in BINDINGS}
                if len(vals) == 1:
                    binding = vals.pop()
                    binding_src = "roofline.json:bound_by_regime"
                elif len(vals) > 1:
                    binding, binding_src = "mixed", "roofline.json:bound_by_regime(多种)"

    gaps = roofline.get("gaps") if isinstance(roofline.get("gaps"), dict) else {}

    tol = contract.get("tolerance") or {}
    vs = tol.get("vs_fp32_ref") if isinstance(tol, dict) else None
    vs = vs if isinstance(vs, dict) else {}
    tol_mode = vs.get("mode") or (tol.get("mode") if isinstance(tol, dict) else None)
    dtypes = sorted({str(v) for v in (contract.get("dtypes") or {}).values()})

    notes = _flatten_text(
        roofline.get("layer_why"), roofline.get("binding_evidence"),
        roofline.get("gap_evidence"), roofline.get("gap_note"),
        _deep_get(atlas, "floor", "note", default=""),
        _deep_get(atlas, "semantics", "formula", default=""),
        surfaces,
    )
    padding = roofline.get("padding_waste")
    if not isinstance(padding, (int, float)):
        padding = None

    return {
        "card_id": str(card_id),
        "kind": res.get("kind"),
        "skill_dir": str(skill_dir) if skill_dir else None,
        "atlas_path": str(atlas_path) if atlas_path else None,
        "atlas": atlas,
        "contract": contract,
        "shapes": shapes,
        "roofline": roofline,
        "family": family,
        "math": math,
        "formula": formula,
        "layer": layer,
        "status": atlas.get("status"),
        "surfaces": surfaces,
        "binding": binding,
        "binding_source": binding_src,
        "gaps": gaps,
        "gap": roofline.get("gap") if isinstance(roofline.get("gap"), (int, float)) else None,
        "padding_waste": padding,
        "dtypes": dtypes,
        "tolerance": {"mode": tol_mode, "max_abs": vs.get("max_abs"),
                      "rtol": vs.get("rtol"), "cosine": vs.get("cosine")},
        "has_contract": bool(contract),
        "has_roofline": bool(roofline),
        "refuted_methods": refuted,
        "strategy_entries": strategy_entries,
        "route_eval_done": route_done,
        "knowledge_source": knowledge_src,
        "notes": notes,
        "variants": atlas.get("variants") or [],
        "baseline_ref": atlas.get("baseline_ref") or {},
        "blueprint": len(str(shapes)),
    }


# ────────────────────────────── 信号推断（三态） ──────────────────────────────

def _sig(value, source: str) -> Dict[str, Any]:
    return {"value": value, "source": source}


def _shapes_reduction(contract: Dict[str, Any]) -> Tuple[Optional[bool], str]:
    """从 contract.shapes 推断「降维归约」：输出形状是某个输入形状的严格子集。

    例：rmsnorm 的 `y: [M, H]` 与 `x: [M, H]` 同维（行内归约看不出来）；
    softmax / sum 类若写 `y: [M]` 对 `x: [M, N]` 就能直接判出归约。
    形状没写清时返回 unknown，不猜。
    """
    cs = contract.get("shapes") if isinstance(contract.get("shapes"), dict) else {}
    outs = [(k, v) for k, v in cs.items()
            if isinstance(v, list) and k in ("y", "out", "output", "o")]
    ins = [(k, v) for k, v in cs.items()
           if isinstance(v, list) and k not in ("y", "out", "output", "o")]
    for ok_, o in outs:
        for ik, i in ins:
            if len(o) < len(i) and set(map(str, o)) <= set(map(str, i)):
                return True, "contract.shapes: %s%s 比 %s%s 少一维（降维归约）" % (
                    ok_, o, ik, i)
    return None, ""


def build_signals(f: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """把卡事实推断成信号三态。

    设计原则：**宁可 unknown，不许猜成 true**。unknown 在硬前提上等于「不适用」，
    这正是本模块防「不知道就上」的机制。每条 source 写清「从哪个字段推的」。
    """
    math = f["math"].lower()
    formula = f["formula"].lower()
    family = (f["family"] or "").lower()
    notes = f["notes"]
    blob = " ".join((math, formula, notes, " ".join(map(str, f["surfaces"]))))
    layer = f["layer"].lower()
    binding = f["binding"]
    tol_mode = (f["tolerance"].get("mode") or "").lower()
    dtypes = " ".join(f["dtypes"]).lower()
    variant_blob = _flatten_text(
        [v.get("import_path", "") for v in f["variants"] if isinstance(v, dict)],
        [v.get("repo", "") for v in f["variants"] if isinstance(v, dict)],
        _deep_get(f["baseline_ref"], "impl", default=""),
    )
    s: Dict[str, Dict[str, Any]] = {}

    # ---- 语义识别 -----------------------------------------------------------------
    has_softmax = ("softmax" in blob) or (family == "attention")
    s["has_softmax"] = _sig(has_softmax, "math/formula/family 含 softmax" if has_softmax
                            else "math/formula 未出现 softmax")

    is_moe = family == "moe" or "expert" in blob or "moe" in math
    is_attn = family == "attention"
    is_gemm = family == "gemm" or "gemm" in math or "matmul" in blob
    is_norm = family == "norm" or "norm" in math

    shapes_red, shapes_red_src = _shapes_reduction(f["contract"])
    if has_softmax or is_norm or is_moe or family == "sampling" or shapes_red is True:
        red_val, red_src = True, (shapes_red_src or "归约类族：%s" % (family or "softmax"))
    elif is_gemm or family in ("elementwise", "activation"):
        red_val, red_src = False, "非归约族（%s）" % family
    else:
        red_val, red_src = None, "契约/形状里未识别出归约"
    s["has_reduction"] = _sig(red_val, red_src)

    s["running_stat_needed"] = _sig(
        True if has_softmax else
        (True if "layernorm" in math else
         (False if is_moe or is_gemm else (False if is_norm else None))),
        "softmax/layernorm 需要 running max/均值" if has_softmax
        else ("moe/gemm 是纯求和，不需要 running max" if (is_moe or is_gemm) else
              ("norm 单次平方和即可" if is_norm else "证据不足")))

    s["intermediate_needs_two_pass"] = _sig(
        True if has_softmax else
        (True if "layernorm" in math else None),
        "softmax/layernorm 的两遍形态（max→归一化）" if has_softmax
        else "未识别出两遍形态")

    # ---- 流量 / 中间态 -------------------------------------------------------------
    has_bytes = isinstance(f["roofline"].get("bytes"), (int, float)) or \
        isinstance(_deep_get(f["atlas"], "floor_inputs", "bytes_mb"), (int, float))
    if has_bytes:
        s["traffic_enumerable"] = _sig(True, "roofline.bytes 或 atlas.floor_inputs.bytes_mb 有值")
    else:
        s["traffic_enumerable"] = _sig(
            None, "既无 roofline.bytes 也无 floor_inputs.bytes_mb ⇒ 字节账要手算（todo）")

    materialized = None
    m_src = "未识别出可消除的中间态物化"
    if is_attn or has_softmax:
        materialized, m_src = True, "attention 的 S×S logits 在朴素实现里物化"
    if is_moe:
        materialized, m_src = True, "MoE 的展开 token / 专家权重中转"
    if re.search(r"中间态|物化|materializ|写回|workspace|intermediate", blob):
        materialized, m_src = True, "卡内叙述出现「中间态/物化/写回」"
    s["intermediate_materialized"] = _sig(materialized, m_src)

    # 参考实现是否已经做过「同一条算法级优化」（io-aware / online 等）
    already = None
    a_src = "无证据表明参考已做同一条优化"
    if re.search(r"flash[_-]?attn|flash[_-]?mla|flashmla", variant_blob):
        already, a_src = False, "baseline/变体里已是 flash-attn 系（已 IO-aware）：%s" % \
            _deep_get(f["baseline_ref"], "impl", default="variants")
    elif re.search(r"在线\s*softmax|online\s*softmax", blob) and not has_softmax:
        already, a_src = False, "卡面 math 已写「在线 softmax」"
    elif f.get("kind") == "skill" or f.get("baseline_ref"):
        # 本卡实现（triton/hip 自研）不是 flash-attn/FlashMLA 这类已知 IO-aware 库
        impl = _deep_get(f["baseline_ref"], "impl", default="")
        already, a_src = True, "参考是本卡实现%s，不是已知 IO-aware 库" % (
            "（%s）" % impl if impl else "")
    s["reference_not_already_optimized"] = _sig(already, a_src)

    # ---- 容差 ---------------------------------------------------------------------
    if tol_mode in ("tolerance", "rtol", "approx", "mixed"):
        s["tolerance_allows_reorder"] = _sig(
            True, "contract.tolerance.vs_fp32_ref.mode=%s" % tol_mode)
    elif tol_mode in ("bit_exact", "bitwise", "exact"):
        s["tolerance_allows_reorder"] = _sig(
            False, "契约是 bitwise（mode=%s）⇒ 重排类禁用" % tol_mode)
    else:
        s["tolerance_allows_reorder"] = _sig(
            None, "卡内没写容差（contract.tolerance.vs_fp32_ref 缺）⇒ 先补容差再谈等价")

    # ---- 结构 / 工作集 -------------------------------------------------------------
    chunkable = True if (family or f["shapes"] or formula) else None
    s["chunkable_computation"] = _sig(
        chunkable, ("族=%s，可按块分解" % family) if chunkable else "无形状/公式信息")

    s["sram_fits"] = _sig(None, "未算 LDS/VGPR 预算 ⇒ 必须用 inspect_so + 块大小先算（todo）")

    sparse = None
    sp_src = "未识别出可跳过的工作"
    if is_moe or "topk" in blob or "top-k" in blob:
        sparse, sp_src = True, "MoE 路由 / top-k ⇒ 存在空专家与空块"
    if re.search(r"mask|causal|sliding|window|稀疏|sparse", blob):
        sparse, sp_src = True, "语义含 mask/causal/稀疏 ⇒ 存在可跳过块"
    if isinstance(f["padding_waste"], (int, float)) and f["padding_waste"] >= 0.05:
        sparse = True
        sp_src = "roofline.padding_waste=%.3f ≥ 0.05 ⇒ 有 padding 可省" % f["padding_waste"]
    if sparse is None and (is_gemm or is_norm or family in ("elementwise", "activation")):
        sparse, sp_src = False, "dense 计算且无 mask/padding 证据"
    s["has_sparse_structure"] = _sig(sparse, sp_src)

    if isinstance(f["padding_waste"], (int, float)):
        hi = f["padding_waste"] >= 0.20
        s["sparsity_rate_high"] = _sig(
            True if hi else None,
            "padding_waste=%.3f（%s 0.20 经验门槛）" % (
                f["padding_waste"], "超过" if hi else "未超过"))
    else:
        s["sparsity_rate_high"] = _sig(None, "无 padding_waste / 路由分布实测 ⇒ 稀疏率未知")

    s["load_balance_handled"] = _sig(
        None, "dropless 的容量因子/负载均衡需在实现里保证；当前无证据（todo）")

    # ---- 显存 / 重算 --------------------------------------------------------------
    has_backward = None
    b_src = "没有反向/训练证据"
    if re.search(r"backward|反向|grad|training|训练", blob):
        has_backward, b_src = True, "语义出现反向/训练"
    elif layer == "kernel":
        has_backward, b_src = False, "atlas/layer=kernel ⇒ 纯前向 kernel，无反向图"
    s["has_backward"] = _sig(has_backward, b_src)

    s["memory_pressure_evidenced"] = _sig(
        (True if binding == "memory" else (False if binding in ("compute", "latency") else None)),
        ("binding=%s" % binding) if binding else "binding 未定")

    # ---- 并行 / 归约成本 -----------------------------------------------------------
    s["parallel_gain_available"] = _sig(
        (True if binding in ("latency", "occupancy") else None),
        ("binding=%s ⇒ 并行度可能是杠杆" % binding) if binding in ("latency", "occupancy")
        else "binding 不是 latency/occupancy，先证明 grid 欠填")
    s["reduction_cost_accounted"] = _sig(
        None, "部分和物化/原子争用成本未计 ⇒ 需在 candidates.yaml 写 cost_account（todo）")

    # ---- 精度 ---------------------------------------------------------------------
    has_fp8 = any(k in dtypes for k in ("fp8", "e4m3", "e5m2", "float8"))
    s["low_precision_path_available"] = _sig(
        True if has_fp8 else None,
        "contract dtypes 已含 fp8" if has_fp8
        else "contract 未含 fp8；目标机是否有低精度 MMA 需 target probe（todo）")
    s["error_budget_provable"] = _sig(None, "误差预算未逐项写（todo：累加/存储/传输各自上界）")

    # ---- 恒等式 -------------------------------------------------------------------
    identity = None
    i_src = "未发现可落地的恒等式"
    if has_softmax:
        identity, i_src = True, "softmax 平移不变性（max-shift）"
    elif is_gemm:
        identity, i_src = True, "分配律/结合律可用于消去重复子表达式"
    elif is_norm or family == "activation":
        identity, i_src = True, "norm/激活函数的恒等变形候选"
    elif is_moe:
        identity, i_src = False, "MoE 的 combine 是求和，未发现减少操作的恒等式"
    s["identity_candidate_found"] = _sig(identity, i_src)
    s["strict_equivalence_provable"] = _sig(
        True if identity else None,
        "恒等式可代数证明" if identity else "无恒等式候选")
    s["numerical_stability_checked"] = _sig(
        True if has_softmax else None,
        "max-shift 在浮点上更稳" if has_softmax else "需逐条检查是否引入舍入灾难")
    return s


# ────────────────────────────── gate ──────────────────────────────

def load_gate_evidence(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        raise SystemExit("--gate-evidence 文件不存在：%s" % p)
    d = _read_json(p, None)
    if not isinstance(d, dict):
        raise SystemExit("--gate-evidence 不是 JSON 对象：%s" % p)
    return d


def check_gate(f: Dict[str, Any], catalog: Dict[str, Any],
               explicit: Dict[str, Any]) -> Dict[str, Any]:
    """P0–P3 逐级检查。unknown ≠ pass：没有证据的级一律 missing。"""
    gate = catalog.get("gate") or {}
    levels_spec = gate.get("levels") or []
    ev_levels = (explicit.get("levels") or {}) if isinstance(explicit, dict) else {}
    refuted = f.get("refuted_methods") or {}
    refuted_ids = set(refuted)

    out_levels: List[dict] = []
    missing: List[str] = []
    for lv in levels_spec:
        lv_id = lv.get("level")
        items_out = []
        for item in (lv.get("items") or []):
            iid = item.get("id")
            status, detail = "pending", ""
            ex = (ev_levels.get(lv_id) or {}).get(iid) if isinstance(
                ev_levels.get(lv_id), dict) else None
            if isinstance(ex, dict):
                verdict = str(ex.get("verdict") or "").lower()
                if verdict in GATE_TERMINAL:
                    status = "pass"
                    detail = str(ex.get("evidence") or "外部证据（--gate-evidence）")
                else:
                    detail = "外部证据 verdict=%r（未构成否证）" % (ex.get("verdict"),)
            if status != "pass":
                if lv_id == "P0" and iid == "roofline":
                    if f.get("binding"):
                        status, detail = "pass", "binding=%s（来源 %s）" % (
                            f["binding"], f["binding_source"])
                    else:
                        detail = "roofline.json 无 binding，且未用 --binding 覆盖"
                elif lv_id == "P0" and iid == "library-swap":
                    if f.get("route_eval_done"):
                        status, detail = "pass", "卡内已有 route-eval/换库结论（%s）" % (
                            f.get("knowledge_source") or "knowledge")
                    else:
                        detail = "缺 route-eval 证据：换库/换后端评估没做或没记录"
                else:
                    related = set(item.get("related_methods") or [])
                    need = int(item.get("min_refuted") or 1)
                    hit = sorted(related & refuted_ids)
                    if len(hit) >= need:
                        status = "pass"
                        detail = "已否掉 %d 条：%s" % (len(hit), ", ".join(hit))
                    else:
                        detail = "已否掉 %d/%d 条（%s）%s" % (
                            len(hit), need, ", ".join(hit) or "无",
                            "；其余缺证据" if hit else "；该级没做过或没记录")
            items_out.append({"id": iid, "what": item.get("what"),
                              "status": status, "detail": detail})
            if status != "pass":
                missing.append("%s.%s" % (lv_id, iid))
        out_levels.append({
            "level": lv_id,
            "name": lv.get("name"),
            "status": "pass" if all(i["status"] == "pass" for i in items_out) else "missing",
            "items": items_out,
        })
    ok = not missing
    return {
        "id": gate.get("id") or "p0-p3-exhausted",
        "ok": ok,
        "verdict": "open" if ok else "blocked",
        "statement": gate.get("statement"),
        "reject_policy": gate.get("reject_policy"),
        "levels": out_levels,
        "missing": missing,
        "evidence_source": ("--gate-evidence" if explicit else "卡内 knowledge + roofline"),
    }


# ────────────────────────────── 候选评估 ──────────────────────────────

VERDICT_LABEL = {"applicable": "✓", "conditional": "?", "blocked": "✗"}


def evaluate(innov: Dict[str, Any], signals: Dict[str, Dict[str, Any]],
             refuted: Dict[str, str]) -> Dict[str, Any]:
    """一条创新算法 × 一张卡 → 判定行（纯函数）。"""
    checks: List[dict] = []
    blocked_by: List[str] = []
    gaps: List[str] = []
    for pc in (innov.get("preconditions") or []):
        sid = pc.get("signal")
        hit = signals.get(sid) or {
            "value": None, "source": "信号词表里没有 %r（CLI 未实现）" % sid}
        val = hit.get("value")
        how = pc.get("on_missing") or "conditional"
        if val is True:
            st = "pass"
        elif val is False:
            st = "fail"
        else:
            st = "unknown"
        why = hit.get("source") or ""
        checks.append({
            "id": pc.get("id"), "statement": pc.get("statement"),
            "signal": sid, "value": val, "status": st,
            "on_missing": how, "reason": why,
        })
        if st == "fail":
            blocked_by.append("%s：%s —— %s" % (pc.get("id"), pc.get("statement"), why))
        elif st == "unknown":
            if how == "conditional":
                gaps.append("%s：%s —— %s" % (pc.get("id"), pc.get("statement"), why))
            else:
                blocked_by.append(
                    "%s：%s —— 证据不足且属硬前提（%s）" % (
                        pc.get("id"), pc.get("statement"), why))

    # 本卡已实测否掉的关联方法（method_options 的 blocked_by 风格：显式说 why）
    related_hits = []
    for mid in (innov.get("related_methods") or []):
        if mid in refuted:
            related_hits.append({"method_id": mid, "evidence": refuted[mid]})

    if blocked_by:
        verdict = "blocked"
    elif gaps:
        verdict = "conditional"
    else:
        verdict = "applicable"

    warnings: List[str] = []
    for h in related_hits:
        warnings.append("本卡已实测否掉关联方法 %s：%s —— 除非本创新的形态与那次不同，"
                        "否则先写 retry_reason 再重试" % (h["method_id"], h["evidence"]))

    return {
        "innovation_id": innov.get("id"),
        "name": innov.get("name"),
        "priority": innov.get("priority", 99),
        "verdict": verdict,
        "applicable": verdict == "applicable",
        "target_bindings": innov.get("target_bindings") or [],
        "target_families": innov.get("target_families") or [],
        "statement": innov.get("statement"),
        "criterion": innov.get("criterion"),
        "math_equivalence": innov.get("math_equivalence") or {},
        "verification": innov.get("verification") or [],
        "expected_gain": innov.get("expected_gain"),
        "risks": innov.get("risks") or [],
        "refuted": innov.get("refuted") or [],
        "exemplars": innov.get("exemplars") or [],
        "related_methods": innov.get("related_methods") or [],
        "preconditions": checks,
        "blocked_by": blocked_by,
        "evidence_gaps": gaps,
        "refuted_in_card": related_hits,
        "warnings": warnings,
    }


def rank(rows: List[dict], binding: Optional[str], family: Optional[str]) -> List[dict]:
    """排序：不适用沉底 → binding 命中优先 → 前提全过优先 → 族命中 → priority → id。

    **binding 命中放在「前提是否全过」之前**是刻意的：roofline 已经给出 binding 时，
    先看「这类创新治不治这个 binding」，再看次要前提（sram_fits / cost_account 这类
    需要额外算账的 unknown 不该把整类挤到后面）。
    """
    def key(r):
        blocked = 0 if r["verdict"] != "blocked" else 1
        bmatch = 0 if (binding and binding in r["target_bindings"]) else 1
        app = {"applicable": 0, "conditional": 1, "blocked": 2}[r["verdict"]]
        fmatch = 0 if (family and family in r["target_families"]) else 1
        return (blocked, bmatch, app, fmatch, r["priority"], r["innovation_id"])
    return sorted(rows, key=key)


# ────────────────────────────── 渲染 ──────────────────────────────

def _short(text, n=160) -> str:
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    return t if len(t) <= n else t[:n - 1] + "…"


def render_text(card: Dict[str, Any], catalog: Dict[str, Any], gate: dict,
                signals: Dict[str, Dict[str, Any]], rows: List[dict],
                binding: Optional[str], limit: int = 0) -> str:
    out: List[str] = []
    out.append("算法级重写候选（module=algorithmic-innovations, v%s）"
               % catalog.get("version", "?"))
    out.append("card=%s  kind=%s" % (card["card_id"], card["kind"]))
    if binding:
        gaps = card.get("gaps") or {}
        gaps_s = " ".join("%s=%.2f" % (k, v) for k, v in sorted(gaps.items())
                          if isinstance(v, (int, float)))
        out.append("binding=%s（来源：%s）%s" % (
            binding, card["binding_source"],
            ("  gaps(%s)" % gaps_s) if gaps_s else ""))
    else:
        out.append("binding=未定（roofline.json 没有 binding；可用 --binding 覆盖）")

    if gate["ok"]:
        out.append("gate: ✓ P0–P3 已逐级否证（%s）" % gate["evidence_source"])
    else:
        out.append("gate: ⛔ P0–P3 未全部否掉 —— **本输出只许看，不许进实现**"
                   "（--strict-gate 会返回 2）")
    for lv in gate["levels"]:
        flag = "✓" if lv["status"] == "pass" else "✗"
        out.append("  %s %-2s %s" % (flag, lv["level"], lv.get("name") or ""))
        for it in lv["items"]:
            if it["status"] != "pass":
                out.append("      - %s: %s" % (it["id"], _short(it["detail"], 140)))
    if gate["missing"]:
        out.append("  gate 缺失证据：%s" % ", ".join(gate["missing"]))

    # 信号摘要：只打与候选相关的（全打会淹没输出）
    used = []
    for r in rows:
        for c in r["preconditions"]:
            if c["signal"] and c["signal"] not in used:
                used.append(c["signal"])
    sig_s = []
    for sid in used:
        v = (signals.get(sid) or {}).get("value")
        sig_s.append("%s=%s" % (sid, {True: "✓", False: "✗", None: "?"}[v]))
    if sig_s:
        out.append("signals: " + "  ".join(sig_s))

    shown = rows if limit <= 0 else rows[:limit] + [
        r for r in rows[limit:] if r["verdict"] != "blocked"]
    out.append("候选（按适用性排序；✓=前提全过 / ?=证据不足 / ✗=不适用）：")
    for i, r in enumerate(shown, 1):
        mark = VERDICT_LABEL.get(r["verdict"], "?")
        out.append("  %2d. [%s] %s —— %s" % (i, mark, r["innovation_id"], r["name"]))
        out.append("        适用 binding=%s  %s" % (
            ",".join(r["target_bindings"]) or "-", _short(r["statement"], 110)))
        for c in r["preconditions"]:
            if c["status"] == "pass":
                out.append("        前提 ✓ %s：%s" % (c["id"], _short(c["reason"], 90)))
            elif c["status"] == "fail":
                out.append("        前提 ✗ %s：%s（%s）" % (
                    c["id"], _short(c["statement"], 70), _short(c["reason"], 90)))
            else:
                out.append("        前提 ? %s：%s（缺证据）" % (c["id"], _short(c["reason"], 100)))
        me = r["math_equivalence"] or {}
        out.append("        等价性=%s：%s" % (
            me.get("mode") or "未写", _short(me.get("statement"), 120)))
        if r["verification"]:
            out.append("        验证：%s" % " / ".join(
                "%s(%s)" % (v.get("kind"), _short(v.get("pass"), 60))
                for v in r["verification"]))
        out.append("        预期收益：%s" % _short(r["expected_gain"], 150))
        for b in r["blocked_by"]:
            out.append("        ⛔ %s" % _short(b, 170))
        for g in r["evidence_gaps"]:
            out.append("        ? 待核实 %s" % _short(g, 160))
        for w in r["warnings"]:
            out.append("        ⚠ %s" % _short(w, 170))
        if r["refuted"]:
            x = r["refuted"][0]
            out.append("        ✗ 已知失败：%s —— %s" % (
                _short(x.get("case"), 80), _short(x.get("mechanism"), 120)))
    if not rows:
        out.append("（没有候选；检查 catalog 是否为空）")
    return "\n".join(out)


# ────────────────────────────── CLI ──────────────────────────────

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--card", required=True,
                    help="skill 卡目录路径，或 atlas 卡 id（如 flash-attention-fwd）")
    ap.add_argument("--binding", default=None, choices=BINDINGS,
                    help="覆盖 roofline 的 binding（memory/compute/latency/occupancy/mixed）")
    ap.add_argument("--roofline", default=None,
                    help="覆盖 <卡>/roofline.json（假的/手工的 roofline 也接受）")
    ap.add_argument("--gate-evidence", default=None,
                    help="P0–P3 否证证据 JSON（schema 见 algorithmic-innovations.yaml gate.evidence_schema）")
    ap.add_argument("--catalog", default=None, help="覆盖 algorithmic-innovations.yaml 路径")
    ap.add_argument("--limit", type=int, default=0,
                    help="最多显示几条候选（默认 0=全部；blocked 不占名额）")
    ap.add_argument("--json", action="store_true", dest="json_out")
    ap.add_argument("--strict-gate", action="store_true",
                    help="gate 未通过时以退出码 2 拒绝（默认仍输出候选，只打警告）")
    a = ap.parse_args(argv)

    catalog_path = Path(a.catalog) if a.catalog else CATALOG
    catalog = _read_yaml(catalog_path, None)
    if not isinstance(catalog, dict) or "innovations" not in catalog:
        raise SystemExit("catalog 读不出来或缺 innovations 字段：%s" % catalog_path)
    innovations = catalog.get("innovations") or []
    if not isinstance(innovations, list) or not innovations:
        raise SystemExit("catalog 的 innovations 为空：%s" % catalog_path)

    card = load_card(a.card)

    # --roofline 覆盖（假的 roofline 也接受；只取 binding/gaps/bytes 等已知字段）
    if a.roofline:
        rp = Path(a.roofline)
        if not rp.is_file():
            raise SystemExit("--roofline 文件不存在：%s" % rp)
        fake = _read_json(rp, {})
        if not isinstance(fake, dict) or not fake:
            raise SystemExit("--roofline 不是有效 JSON 对象：%s" % rp)
        merged = dict(card["roofline"] or {})
        merged.update(fake)
        card["roofline"] = merged
        if isinstance(fake.get("gaps"), dict):
            card["gaps"] = fake["gaps"]
        if isinstance(fake.get("binding"), str):
            card["binding"] = fake["binding"]
            card["binding_source"] = "--roofline 覆盖（%s）" % rp
        elif isinstance(fake.get("bound"), str) and fake["bound"] in BINDINGS:
            card["binding"] = fake["bound"]
            card["binding_source"] = "--roofline 覆盖（%s:bound）" % rp
        if isinstance(fake.get("padding_waste"), (int, float)):
            card["padding_waste"] = fake["padding_waste"]
    if a.binding:
        card["binding"] = a.binding
        card["binding_source"] = "--binding 覆盖（CLI）"

    signals = build_signals(card)
    explicit = load_gate_evidence(a.gate_evidence)
    gate = check_gate(card, catalog, explicit)

    rows = [evaluate(innov, signals, card.get("refuted_methods") or {})
            for innov in innovations if isinstance(innov, dict)]
    # 配置错误要显式：缺必需字段的条目直接报错，不许静默跳过
    bad = [r for r in rows if not r.get("math_equivalence") or not r.get("verification")]
    if bad:
        raise SystemExit("catalog 配置错误：以下条目缺 math_equivalence/verification：%s"
                         % ", ".join(str(r["innovation_id"]) for r in bad))
    rows = rank(rows, card.get("binding"), card.get("family"))

    if a.json_out:
        payload = {
            "ok": bool(rows),
            "module": "algorithmic-innovations",
            "catalog_version": catalog.get("version"),
            "card": {
                "id": card["card_id"], "kind": card["kind"],
                "path": card["skill_dir"] or card["atlas_path"],
                "family": card.get("family"), "layer": card.get("layer"),
                "math": card.get("math"),
            },
            "binding": card.get("binding"),
            "binding_source": card.get("binding_source"),
            "gaps": card.get("gaps") or {},
            "gate": gate,
            "signals": signals,
            "rows": rows,
        }
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(render_text(card, catalog, gate, signals, rows,
                          card.get("binding"), a.limit))

    if a.strict_gate and not gate["ok"]:
        return 2
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
