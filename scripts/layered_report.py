# -*- coding: utf-8 -*-
"""P5: 分层报表 + 跳级检测。

## 业主判据
· 生成候选前：该卡 P0 无「已试/已排除」记录，却要生成 P2/P3 候选
  → 允许，但 why 里必须写「跳过 P0，理由：___」
· 同层连续 2 次 NO_GAIN → 强制提一层
· 报表按层输出：候选数 / 跑过数 / ACCEPTED 数
· 五层各一行，数字能从 candidates.yaml + 账本复算
"""
import io, json, sys
from collections import defaultdict
from pathlib import Path

import yaml

REPO = Path("/workspace/tookit-skills")
LEVELS = ("P0", "P1", "P2", "P3", "P4")


def _read_records(card):
    recs = []
    roots = [card / "runs" / "loop"]
    try:
        art = REPO / ".artifacts"
        if art.is_dir():
            roots += list(art.glob("*/*/runs/loop"))
    except OSError:
        pass
    seen = set()
    for rd in roots:
        if not rd.is_dir():
            continue
        for f in sorted(rd.glob("*.jsonl")):
            try:
                lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for ln in lines:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    d = json.loads(ln)
                except ValueError:
                    continue
                k = (str(d.get("ts")), str(d.get("tag")), str(d.get("shape")))
                if k in seen:
                    continue
                seen.add(k)
                recs.append(d)
    return recs


def layered(card):
    """按层统计：候选数 / 跑过数 / ACCEPTED 数。"""
    doc = yaml.safe_load((card / "candidates.yaml").read_text(encoding="utf-8")) or {}
    cands = [c for c in (doc.get("candidates") or []) if isinstance(c, dict)]
    recs = _read_records(card)

    #: 旧候选没有 level 时按 direction/class 推断（2026-12-04）
    #:
    #: 为什么需要：仓库里 200+ 条历史候选都没 level 字段，报表若只认显式 level
    #: 会显示 P1/P2 全 0，看不出真实的「P2 独大」（业主判据要求一眼看出）。
    _INFER = (
        ("P0", ("换库", "swap", "backend", "library", "vendor")),
        ("P1", ("融合", "fusion", "layout", "pack", "table-miss", "epilogue",
                "boundary")),
        ("P3", ("isa", "vector", "lane", "instruction", "vmem")),
        ("P4", ("precision", "quant", "drop")),
        ("P2", ("tiling", "occupancy", "grid", "split-k", "gather", "slc",
                "mls", "lds", "prefetch", "barrier", "residency", "pipeline",
                "config", "param")),
    )

    def _infer_level(cand):
        v = str(cand.get("level") or "").upper()
        if v in LEVELS:
            return v
        text = " ".join(str(cand.get(k) or "") for k in
                        ("direction", "change_scope", "means", "note", "id"))
        low = text.lower()
        for lv, keys in _INFER:
            if any(k in low for k in keys):
                return lv
        return "P2"          # 默认执行配置层（surfaces 里 9/17 是 P2）

    # 变体 → 层（候选声明的 level）
    lv_of = {}
    for c in cands:
        lv = _infer_level(c)
        for key in (str(c.get("id")), str(c.get("variant"))):
            if key and key != "None":
                lv_of[key] = lv

    stats = {lv: {"cands": 0, "ran": set(), "accepted": set()} for lv in LEVELS}
    for c in cands:
        lv = _infer_level(c)
        if lv in stats:
            stats[lv]["cands"] += 1
    for r in recs:
        tag = str(r.get("tag") or "")
        lv = lv_of.get(tag)
        if not lv:
            continue
        stats[lv]["ran"].add(tag)
        if str(r.get("decision") or "").startswith("ACCEPTED"):
            stats[lv]["accepted"].add(tag)
    return stats, len(recs), len(cands)


def skip_level_check(card):
    """跳级检测：P0 无「已试/已排除」却要生成 P2/P3 候选。

    返回 [(层, 是否跳级, 理由)]。
    「已试/已排除」证据来源：
      · candidates.yaml 里 P0 候选的 status ∈ (done/refuted/stalled)
      · strategy_memory.json 的 refuted 段提到换库
    """
    doc = yaml.safe_load((card / "candidates.yaml").read_text(encoding="utf-8")) or {}
    cands = [c for c in (doc.get("candidates") or []) if isinstance(c, dict)]
    refuted = doc.get("refuted") or []
    p0_tried = [c for c in cands
                if str(c.get("level")).upper() == "P0"
                and str(c.get("status") or "") in ("done", "refuted", "stalled")]
    refuted_txt = json.dumps(refuted, ensure_ascii=False)
    p0_refuted = any(k in refuted_txt for k in ("换库", "swap-library", "P0"))
    p0_evidence = bool(p0_tried) or p0_refuted

    out = []
    for lv in ("P2", "P3"):
        want = [c for c in cands if str(c.get("level")).upper() == lv
                and str(c.get("status") or "pending") in ("pending", "todo", "proposed")]
        if want and not p0_evidence:
            out.append((lv, True,
                        "跳过 P0（换库）—— 本卡 P0 没有任何已试/已排除记录；"
                        "先跑 gen_p0_candidates.py 生成换库候选并试一遍，"
                        "或在 candidates.yaml 的 refuted 里写明为什么换库不适用"))
    return out, p0_evidence


def main(argv=None) -> int:
    cards = [Path(p) for p in (argv or sys.argv[1:]) if Path(p).is_dir()]
    if not cards:
        cards = [p for p in
                 (REPO / "Plugins/ops/skills").glob("op-*") if p.is_dir()]
    rc = 0
    for card in sorted(cards):
        if not (card / "candidates.yaml").is_file():
            continue
        stats, nrec, ncand = layered(card)
        skips, p0_ev = skip_level_check(card)
        if nrec == 0 and ncand == 0:
            continue
        print("=" * 68)
        print("%s   候选 %d / 记录 %d   P0 已试=%s"
              % (card.name, ncand, nrec, "是" if p0_ev else "否"))
        print("  %-4s %8s %8s %10s" % ("层", "候选数", "跑过数", "ACCEPTED 数"))
        for lv in LEVELS:
            s = stats[lv]
            print("  %-4s %8d %8d %10d"
                  % (lv, s["cands"], len(s["ran"]), len(s["accepted"])))
        if skips:
            for lv, _, why in skips:
                print("  ⚠️  %s 跳级：%s" % (lv, why))
            rc = 1
        else:
            print("  ✓ 无跳级")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
