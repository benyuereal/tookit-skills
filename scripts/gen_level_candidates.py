#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_level_candidates —— 按 P1/P2/P3/P4 层级从 surfaces.yaml 生成候选。

## 为什么需要它（P 层「跑通」的前提）

现状盘点（2026-12-04）：
  · `surfaces.yaml` 有 17 条手法，带 `level`（P1=4 / P2=9 / P3=3 / P4=1）
  · 但**全仓候选的 level 分布是 `{None: 75, P0: 5}`** —— 没有一条 P1/P2/P3/P4
  · `signals.load_surfaces()` 只返回 id 列表，**把 level 丢了**
    → 引擎连「这条手法是哪层」都不知道，谈不上按层调度

本脚本补上生成侧：把 surface 变成**带 level 的可执行候选**，
字段与 `gen_p0_candidates.py` 对齐（id/level/direction/status/priority/
change_scope/means/expect/evidence/precondition/transform/legality）。

## P4 特别说明

P4（`precision-drop`，降精度）**会改数值**，所以它不是「随便试」：
  · 合法性来自 surface 的 `transform[].legality`：`max_abs <= <容差>`、`非 finite == 0`
  · 候选里原样保存这条 legality，跑失败时 why 能直接说「卡在哪条约束」
  · `loop.py run` 的精度硬门仍是 contract.yaml 的容差 —— **不放宽**
    （放宽容差等于把「降精度」变成「偷偷改题」，那是造假）

## 用法

    python3 -I scripts/gen_level_candidates.py --card <卡>                 # 预览
    python3 -I scripts/gen_level_candidates.py --card <卡> --apply         # 写入
    python3 -I scripts/gen_level_candidates.py --card <卡> --level P4      # 只生成 P4
    python3 -I scripts/gen_level_candidates.py --card <卡> --level all --apply

退出码：0 = 正常；1 = 数据/参数问题。
"""
import argparse
import re
import sys
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[1]
_SURFACES = _REPO / "Plugins/ops/skills/auto-iteration/references/surfaces.yaml"

LEVELS = ("P1", "P2", "P3", "P4")

#: 各层的默认 priority（同层内越小越先）。
#: 低层先做已由 nextstep 的 LEVEL_ORDER 保证；这里只避免同层内乱序。
_PRIORITY = {"P1": 10, "P2": 20, "P3": 30, "P4": 40}


def _slug(text: str) -> str:
    out = re.sub(r"[^0-9a-zA-Z]+", "_", str(text or "")).strip("_").lower()
    return out or "x"


def _load_surfaces() -> list:
    if not _SURFACES.is_file():
        raise SystemExit("✗ 找不到 surfaces.yaml：%s" % _SURFACES)
    d = yaml.safe_load(_SURFACES.read_text(encoding="utf-8")) or []
    items = d if isinstance(d, list) else (d.get("surfaces") or [])
    return [it for it in items if isinstance(it, dict) and it.get("id")]


def _expect_pct(surface: dict) -> str:
    """把 `expected_gain`（「15~40%」「约 2×」「≤8%」）归一成 `-N%` 形式。

    为什么要归一：`check_expect` 只认 `-?\\d+(\\.\\d+)?%`。
    原文案进 `expect_basis` 保留（不丢信息）。
    """
    raw = str(surface.get("expected_gain") or "").strip()
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", raw)]
    if not nums:
        return "-3%"
    pct = max(nums) if "%" in raw else nums[0]
    # 约 2× → 100% 量级；收敛到「至少 3%」这个可判定下限
    if "×" in raw or "x" in raw.lower() or pct > 100:
        pct = min(pct * 100.0 if pct < 100 else pct, 200.0)
    pct = max(3.0, min(float(pct), 200.0))
    return "-%g%%" % round(pct, 2)


#: surface transform 文本里出现的指令/位宽 token → 期望的 SASS 证据。
#: **只认文本里明确写了的**，不做语义推断。
ISA_TOKEN_HINTS = (
    ("dwordx4", "ds_read_b128"),
    ("dwordx2", "ds_read_b64"),
    ("bpermute", "ds_bpermute_b32"),
    ("s_cbranch", "no_scbranch_in_hot_loop"),
    ("双缓冲", "no_barrier_in_inner_loop"),
    ("barrier", "no_barrier_in_inner_loop"),
)


def _isa_expect(surface: dict) -> str:
    """从 transform 文本提取 `isa_expect`。提不到返回 ""（**不猜**）。"""
    blob = str(surface.get("transform") or "")
    for tok, expect in ISA_TOKEN_HINTS:
        if tok in blob:
            return expect
    return ""


def _legality(surface: dict) -> list:
    out = []
    for t in surface.get("transform") or []:
        if isinstance(t, dict) and t.get("legality"):
            out.append(str(t["legality"]))
    return out


def _candidate_of(surface: dict) -> dict:
    lv = str(surface.get("level") or "").strip().upper()
    sid = str(surface.get("id"))
    exp = _expect_pct(surface)
    trans = [t for t in (surface.get("transform") or []) if isinstance(t, dict)]
    cands_txt = "; ".join(
        str(t.get("candidates"))[:160] for t in trans if t.get("candidates"))
    return {
        "id": "p%d-%s" % (int(lv[1]), sid),
        "level": lv,
        "direction": sid,
        "status": "pending",
        "priority": _PRIORITY.get(lv, 40),
        "change_scope": str(surface.get("class") or sid),
        "means": str(surface.get("statement") or sid)[:200],
        # variant 留空：由 agent 实现（loop.py 会拒 run，nextstep 会推 implement）
        "variant": None,
        "expect": exp,
        "expect_basis": str(surface.get("expected_gain") or ""),
        "expect_confidence": "low",
        "evidence": ("%s | check: %s"
                     % (str(surface.get("law") or "-"),
                        str(surface.get("check") or "-")))[:400],
        "precondition": str(surface.get("precondition") or ""),
        "precondition_check": str(surface.get("precondition_check") or ""),
        "transform": cands_txt[:400] or None,
        "legality": _legality(surface),
        "cost": str(surface.get("cost") or ""),
        "source": "surfaces.yaml",
        # 只有 surface 文本里明确出现指令/位宽 token 才声明（E5 靠它判 SASS 验证）
        **({"isa_expect": _isa_expect(surface)} if _isa_expect(surface) else {}),
    }


_P4_CATALOG = _REPO / "Plugins/ops/skills/auto-iteration/references/p4-algorithmic.yaml"

#: 算子族 → 适用哪些 P4 pattern（`applies_to` 里出现该族就适用）。
_OP_FAMILY_HINTS = {
    "attention": ("attn", "attention", "mla", "flash", "gqa", "mha"),
    "softmax": ("softmax", "logits"),
    "matmul": ("gemm", "matmul"),
    "moe": ("moe", "fmoe", "expert", "grouped"),
    "rmsnorm": ("rmsnorm", "norm"),
    "layernorm": ("layernorm", "norm"),
    "reduce": ("reduce", "sum", "mhc"),
    "mhc": ("mhc", "hyper-connection", "hc"),
    "elementwise": ("silu", "mul", "add", "swiglu", "rope", "gated"),
    "fusion": ("fused", "fusion"),
}


def _op_families(card: Path) -> set:
    """从卡名猜算子族（只匹配已知 token，不猜具体语义）。"""
    name = (card.name + " " + str(_load_card_op(card) or "")).lower()
    out = set()
    for fam, toks in _OP_FAMILY_HINTS.items():
        if any(t in name for t in toks):
            out.add(fam)
    return out


def _load_card_op(card: Path) -> str:
    """卡的算子名。**优先 contract.yaml::op**（权威），其次 candidates.yaml::op。

    只靠卡目录名不行：复制/改名后的卡（测试夹具、临时卡）名字会变，
    算子族就判不出来了 —— 实测复制到 `/tmp/.../card` 后 P4 pattern 全被过滤掉。
    """
    import yaml as _y
    for rel in ("contract.yaml", "candidates.yaml"):
        p = card / rel
        if not p.is_file():
            continue
        try:
            d = _y.safe_load(p.read_text(encoding="utf-8")) or {}
        except Exception:                                    # noqa: BLE001
            continue
        if isinstance(d, dict) and d.get("op"):
            return str(d["op"])
    return ""


def _load_p4_catalog() -> list:
    """读 P4 算法目录。**顶层可以是 list 或 {patterns: [...]}**（v2 是 list）。"""
    if not _P4_CATALOG.is_file():
        return []
    import yaml as _y
    d = _y.safe_load(_P4_CATALOG.read_text(encoding="utf-8")) or {}
    items = d if isinstance(d, list) else (d.get("patterns") or [])
    # v3：`in_repo: false` 的 pattern 是「知识登记」，本仓做不了 → 不产候选
    return [p for p in items
            if isinstance(p, dict) and p.get("id")
            and p.get("in_repo") is not False]


def _p4_candidate_of(pattern: dict, families: set) -> dict:
    """把 P4 pattern 变成候选。**算法细节与等价性论证必须 agent 填**（引擎不代写）。

    三条核心思想（目录 v2）：①数学等价变换（结果不变）②加载与计算重叠
    ③减少中间数据落地。
    """
    pid = str(pattern["id"])
    short = pid.split(".")[-1]
    eq = pattern.get("equivalence") or {}
    return {
        "id": "p4-algo-" + short,
        "level": "P4",
        "direction": pid,
        "status": "pending",
        "priority": _PRIORITY.get("P4", 40),
        "change_scope": "algorithm",
        "idea": str(pattern.get("idea") or ""),          # ①②③ 哪条思想
        # v3：改哪一层的物化边界 + 推导扮演什么角色（写候选时必须说清）
        "boundary_layer": str(pattern.get("boundary_layer") or ""),
        "boundary_redefined": str(pattern.get("boundary_redefined") or "")[:300],
        "derivation_role": str(pattern.get("derivation_role") or ""),
        "derivation_note": str(pattern.get("derivation_note") or "")[:300],
        "means": str(pattern.get("name") or "")[:200],
        "variant": None,
        "expect": "-5%",
        "expect_basis": str(pattern.get("core_claim") or "")[:300],
        "expect_confidence": "low",
        "algorithm_change": "",          # ← agent 必须填：从什么算法换成什么
        "equivalence": str(eq.get("mode") or ""),
        "equivalence_arg": "",           # ← agent 必须填：等价性论证
        "fallback": "",                  # ← agent 必须填：回退到哪个已验实现
        "validation": pattern.get("validation") or [],
        "risk": str(pattern.get("risk") or ""),
        "evidence": str(pattern.get("exemplar") or ""),
        "source": str(pattern.get("source") or "p4-algorithmic.yaml"),
        "applies_to": pattern.get("applies_to") or [],
    }


def _load_candidates_file(card: Path):
    p = card / "candidates.yaml"
    if not p.is_file():
        raise SystemExit("✗ 卡里没有 candidates.yaml：%s" % card)
    d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if isinstance(d, list):
        d = {"candidates": d}
    d.setdefault("candidates", [])
    return p, d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", required=True)
    ap.add_argument("--level", default="all",
                    help="all | P1 | P2 | P3 | P4（默认 all）")
    ap.add_argument("--apply", action="store_true", help="写入 candidates.yaml")
    ap.add_argument("--force", action="store_true", help="覆盖同 id 候选")
    a = ap.parse_args(argv)

    card = Path(a.card).expanduser().resolve()
    if not card.is_dir():
        print("✗ 卡目录不存在：%s" % card, file=sys.stderr)
        return 1
    want = ("P1", "P2", "P3", "P4") if a.level.lower() == "all" else (a.level.upper(),)
    bad = [x for x in want if x not in LEVELS]
    if bad:
        print("✗ 非法 level：%s（可选 all/P1/P2/P3/P4）" % bad, file=sys.stderr)
        return 1

    surfaces = [s for s in _load_surfaces()
                if str(s.get("level") or "").upper() in want]
    # P4 算法创新：surfaces 里只有 precision-drop，真正的算法模式在 p4-algorithmic.yaml
    p4_patterns = []
    if "P4" in want:
        _fams = _op_families(card)
        for _p in _load_p4_catalog():
            _ap = _p.get("applies_to") or []
            # 族能对上，或 pattern 是通用的（applies_to 含 elementwise/fusion 等）
            if not _ap or (_fams & set(_ap)):
                p4_patterns.append(_p)
    if not surfaces:
        print("✗ surfaces.yaml 里没有 %s 层的手法" % "/".join(want), file=sys.stderr)
        return 1

    path, doc = _load_candidates_file(card)
    # 方向预算（`directions:` 段）按 direction 计数：surface id 是合法方向，
    # 不登记的话候选会被判「direction 不在 directions 段里，预算计不了」。
    dirs = [d for d in (doc.get("directions") or []) if isinstance(d, dict)]
    known_dirs = {str(d.get("id")) for d in dirs}
    existing = {str(c.get("id")): c for c in doc["candidates"]
                if isinstance(c, dict)}
    added, skipped = [], []
    for _pat in p4_patterns:
        _c = _p4_candidate_of(_pat, _op_families(card))
        if _c["id"] in existing and not a.force:
            skipped.append(_c["id"])
            continue
        if _c["id"] in existing:
            existing[_c["id"]].update(_c)
        else:
            doc["candidates"].append(_c)
        added.append(_c["id"])
    for s in surfaces:
        c = _candidate_of(s)
        sid = str(s.get("id"))
        if sid not in known_dirs:
            dirs.append({"id": sid,
                         "statement": str(s.get("statement") or sid)[:200],
                         "class": str(s.get("class") or ""),
                         "level": str(s.get("level") or ""),
                         "status": "open", "refutes": 0})
            known_dirs.add(sid)
        if c["id"] in existing and not a.force:
            skipped.append(c["id"])
            continue
        if c["id"] in existing:
            existing[c["id"]].update(c)
        else:
            doc["candidates"].append(c)
        added.append(c["id"])

    print("卡：%s" % card.name)
    print("层：%s" % "/".join(want))
    print("新增 %d 条，跳过已在 %d 条" % (len(added), len(skipped)))
    for cid in added:
        print("  + %s" % cid)
    if skipped:
        print("  已存在：%s" % ", ".join(skipped))

    if not a.apply:
        print()
        print("（预览模式，未写入。加 --apply 写入 %s）" % path.name)
        return 0
    doc["directions"] = dirs
    path.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False),
                    encoding="utf-8")
    print()
    print("✓ 已写入 %s（候选共 %d 条）" % (path, len(doc["candidates"])))
    print("下一步：`python3 -I Plugins/ops/engine/nextstep.py --card %s` "
          "看引擎按 P0→P4 推哪条" % card)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
