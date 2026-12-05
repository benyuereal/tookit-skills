#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""distill_knowledge —— 从卡的 `runs/loop/*.jsonl` 蒸馏 `knowledge/best_known.json`。

## 为什么要有这个脚本（2026-12-02 实测）

C 臂的工作目录里 `runs/` 被整目录排除 —— 这对**证据**是对的：loop-evidence
门要求本臂本轮自己产生记录，不能白拿卡的历史账本。但排除证据的同时把
**知识**也删了：引擎 `status` 报「共记录 0 条」、`next` 让 agent 去跑更慢的
`baseline-ref` 建基线，而同一张卡历史上已经做到 0.1824 ms。

修复办法是把知识单独落成 `knowledge/best_known.json`（随卡拷贝进臂目录），
本脚本负责把这张文件从账本里**可复现地**蒸馏出来。

## 采纳规则（宁缺毋滥）

1. `measure_mode` 必须是 `event_isolated`：`back_to_back` 的数不可 claim，
   也不该进知识（会拿一个不可比的数当历史最好）。
2. **五元组必须齐全**：caliber_sha256 / impl_sha256 / sclk_mhz / contention /
   denominator_variant 五格全有值，缺一格就跳过（与迭代下限门同一原则：
   口径不全的数不进知识，正如不进交付物）。
3. 每形状取最小 ms。候选测量有两个来源：
   * 记录自己的 `cand_ms`（该 tag）——仅当 decision ∈ ACCEPTED* / CALIBRATION_ONLY；
   * 记录里的 `base_ms` —— 那是**同一轮里 denominator_variant 的实测中位**。
     即使该轮候选被拒（REJECTED_NO_GAIN），分母的数依然有效：被拒的是候选，
     不是基线。moe 卡的 0.1824 ms 正是这样一条（20261202.jsonl#17 的 base_ms）。
4. 账本里没有的数不写。`pub-4096` 没测过就写 `ms: null` + note「未测」。

## 幂等

同一份账本 + 同一份人工校订 → 输出逐字节相同：
  * `updated` 默认取账本里最大的 ts（不是 now；要 now 用 `--stamp-now`）；
  * 人工核定的条目（ms 与 variant 与蒸馏结果一致）**原样保留** —— 例如
    iters 是卡作者按 SKILL.md 核定的 50，而旧账本记录里没有 iters 字段；
  * 人工补的 `refuted_directions`（source != "ledger"）原样保留，排在账本
    派生的条目前面。

## 用法

    python3 scripts/distill_knowledge.py --card Plugins/ops/skills/op-moe-layer-l1
    python3 scripts/distill_knowledge.py --card <卡> --dry-run   # 只打印，不写
    python3 scripts/distill_knowledge.py --card <卡> --check     # 只校验是否最新
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _claimable_mode(m) -> bool:
    """口径是否可 claim。**唯一真源**是 `scripts/measure_mode.py`。"""
    try:
        import importlib.util
        from pathlib import Path
        p = Path(__file__).resolve().parent / "measure_mode.py"
        spec = importlib.util.spec_from_file_location("_dm_claim", str(p))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return bool(mod.claimable(m))
    except Exception:                       # noqa: BLE001
        # 兜底：两种 claimable 口径（与 measure_mode.py 的 MODES 一致）
        return str(m) in ("event_isolated", "event_batched")



REPO = Path(__file__).resolve().parents[2]

# 五元组：口径指纹 / 实现哈希 / 时钟 / 争用 / 分母变体。
FIVE_KEYS = ("caliber_sha256", "impl_sha256", "sclk_mhz", "contention",
             "denominator_variant")

KNOWLEDGE_REL = Path("knowledge") / "best_known.json"

DEFAULT_NOTE = ("从 runs/loop 蒸馏 + 人工校订；**不是本轮证据** —— "
                "loop-evidence 门 / claim / D4 轮次统计都不认它。")


# --------------------------------------------------------------------- 读账本

def read_records(card: Path) -> list:
    """读 `<card>/runs/loop/*.jsonl`（按文件名、行序），坏行跳过。

    直接读卡目录，不走 loop.py 的 artifact_dir 重定向：蒸馏是**卡作者**的
    离线动作，输入就是卡自己那份账本。
    """
    out = []
    for f in sorted((card / "runs" / "loop").glob("*.jsonl")):
        try:
            lines = f.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for i, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict):
                r["_src"] = "runs/loop/%s#L%d" % (f.name, i)
                r["_ln"] = i
                out.append(r)
    return out


def _shape_of(rec: dict) -> str:
    """记录属于哪个形状（pub-2048 这种名字）。与 nextstep.rec_shape_name 同义，
    脚本独立复制一份：它不该为了读一个字段去 import 引擎。"""
    s = rec.get("shape")
    if isinstance(s, dict):
        for k in ("_name", "shape"):
            if s.get(k):
                return str(s[k])
        return ""
    return str(s or "")


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _five(rec: dict):
    """五元组；任一格缺失返回 None（记录不采纳）。"""
    five = rec.get("five_tuple")
    if not isinstance(five, dict):
        return None
    for k in FIVE_KEYS:
        v = five.get(k)
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
    return five


def _accepted(decision) -> bool:
    d = str(decision or "")
    return d.startswith("ACCEPTED") or d == "CALIBRATION_ONLY"


def candidates_of(rec: dict) -> list:
    """一条记录能贡献的候选测量（0~2 个），见模块 docstring 的采纳规则。"""
    if not _claimable_mode(rec.get("measure_mode")):  # event_batched 与 event_isolated 都可 claim（见 measure_mode.py）
        return []
    five = _five(rec)
    if five is None:
        return []
    shape = _shape_of(rec)
    if not shape:
        return []
    out = []
    ms = rec.get("cand_ms")
    tag = str(rec.get("tag") or "")
    if _num(ms) and tag and _accepted(rec.get("decision")):
        out.append({"shape": shape, "ms": float(ms), "variant": tag,
                    "rec": rec, "five": five, "field": "cand_ms"})
    base = rec.get("base_ms")
    var = str(five.get("denominator_variant") or "")
    if _num(base) and var:
        out.append({"shape": shape, "ms": float(base), "variant": var,
                    "rec": rec, "five": five, "field": "base_ms"})
    return out


def _best_per_shape(recs: list) -> dict:
    """{形状: 胜出候选}。同 ms 时 cand_ms 优先（它是候选自己的数），再按 ts。"""
    cands = []
    for r in recs:
        cands.extend(candidates_of(r))
    cands.sort(key=lambda c: (c["ms"], c["field"] != "cand_ms",
                              str(c["rec"].get("ts") or "")))
    best = {}
    for c in cands:
        best.setdefault(c["shape"], c)
    return best


# --------------------------------------------------------------------- 写知识

def _entry(c: dict) -> dict:
    """把一个胜出候选变成 knowledge.best 的条目（可追溯：带 provenance）。"""
    rec, five = c["rec"], c["five"]
    e = {
        "ms": round(c["ms"], 6),     # 0.1824000031 → 0.1824；显示/比较足够，不丢口径
        "variant": c["variant"],
        "sclk_mhz": five.get("sclk_mhz"),
        "contention": five.get("contention"),
        "caliber_sha256": five.get("caliber_sha256"),
        "impl_sha256": five.get("impl_sha256"),
    }
    iters = five.get("iters") if _num(five.get("iters")) else rec.get("iters")
    if _num(iters) and int(iters) > 0:
        e["iters"] = int(iters)
    e["provenance"] = {
        "file": str(rec.get("_src") or "").split("#")[0],
        "line": rec.get("_ln"),
        "ts": rec.get("ts"),
        "tag": rec.get("tag"),
        "field": c["field"],
        "decision": rec.get("decision"),
    }
    if c["field"] == "base_ms":
        e["provenance"]["note"] = (
            "同一轮 base=%s 的实测中位；该轮候选的判定（%s）不影响分母的数"
            % (c["variant"], rec.get("decision")))
    return e


def _same(a, b) -> bool:
    return _num(a) and _num(b) and abs(float(a) - float(b)) <= 1e-9


def _ledger_refuted(recs: list) -> list:
    """账本里被**机制性证伪**的方向。baseline 轮次是校准口径，不算方向被判死。"""
    out, seen = [], set()
    for rec in recs:
        d = str(rec.get("direction") or "")
        if not d or d == "baseline" or d in seen:
            continue
        if rec.get("falsified") is not True:
            continue
        seen.add(d)
        out.append({"direction": d, "reason": str(rec.get("reason") or ""),
                    "source": "ledger", "ts": rec.get("ts")})
    return out


def _old_doc(card: Path) -> dict:
    p = card / KNOWLEDGE_REL
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _shapes_of(card: Path) -> list:
    """shapes.yaml 的声明顺序（没装 opverify 时按空表处理，形状从账本补）。"""
    p = card / "shapes.yaml"
    if not p.is_file():
        return []
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        from opverify import parse_yaml
        d = parse_yaml(p.read_text(encoding="utf-8")) or {}
    except Exception:                                    # noqa: BLE001
        return []
    return [str(k) for k in d] if isinstance(d, dict) else []


def build(card: Path, stamp_now: bool = False) -> dict:
    """算出 knowledge 文档（不落盘）。"""
    card = Path(card).resolve()
    recs = read_records(card)
    old = _old_doc(card)
    old_best = {str(k): v for k, v in (old.get("best") or {}).items()
                if isinstance(v, dict)}
    winners = _best_per_shape(recs)

    shapes = _shapes_of(card)
    for s in winners:
        if s not in shapes:
            shapes.append(s)

    best, skipped_untested = {}, []
    for s in shapes:
        w = winners.get(s)
        if w is None:
            o = old_best.get(s)
            if o and o.get("ms") is None:
                best[s] = o                  # 人工写的「未测」条目原样保留
            else:
                best[s] = {"ms": None, "variant": None,
                           "note": "未测（账本里没有该形状的可采纳记录）"}
            skipped_untested.append(s)
            continue
        e = _entry(w)
        o = old_best.get(s)
        if o and _same(o.get("ms"), e["ms"]) and str(o.get("variant") or "") == e["variant"]:
            best[s] = o                      # 人工核定条目原样保留（如 iters）
        else:
            best[s] = e

    # refuted_directions：人工补的（source != ledger）在前，账本派生的在后。
    authored = [x for x in (old.get("refuted_directions") or [])
                if isinstance(x, dict) and x.get("source") != "ledger"]
    have = {str(x.get("direction")) for x in authored}
    refuted = authored + [x for x in _ledger_refuted(recs)
                          if str(x.get("direction")) not in have]

    ts_list = [str(r.get("ts")) for r in recs if r.get("ts")]
    updated = (time.strftime("%Y-%m-%dT%H:%M:%S") if stamp_now
               else (max(ts_list) if ts_list else (old.get("updated") or "")))

    return {
        "schema": 1,
        "card": card.name,
        "updated": updated,
        "source": old.get("source") or "card-authored",
        "note": old.get("note") or DEFAULT_NOTE,
        "generated_by": "scripts/distill_knowledge.py（账本蒸馏；人工核定字段保留）",
        "best": best,
        "refuted_directions": refuted,
    }


def _diff(old: dict, new: dict) -> list:
    """`--check` 的差异摘要（只列变了什么，不打整份文件）。"""
    out = []
    ob, nb = (old.get("best") or {}), (new.get("best") or {})
    for s in sorted(set(ob) | set(nb)):
        a, b = ob.get(s) or {}, nb.get(s) or {}
        if a.get("ms") != b.get("ms") or a.get("variant") != b.get("variant"):
            out.append("best.%s: %r/%r → %r/%r"
                       % (s, a.get("ms"), a.get("variant"),
                          b.get("ms"), b.get("variant")))
    for k in ("card", "updated", "schema", "refuted_directions"):
        if old.get(k) != new.get(k):
            out.append("%s 变了" % k)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="从 runs/loop/*.jsonl 蒸馏 knowledge/best_known.json")
    ap.add_argument("--card", required=True, help="卡目录（含 runs/loop/ 与 shapes.yaml）")
    ap.add_argument("--dry-run", action="store_true", help="只打印结果，不写文件")
    ap.add_argument("--check", action="store_true", help="校验现有文件是否与账本一致")
    ap.add_argument("--stamp-now", action="store_true",
                    help="updated 用当前时间（默认用账本最大 ts，便于幂等对比）")
    a = ap.parse_args(argv)

    card = Path(a.card).resolve()
    if not (card / "runs" / "loop").is_dir():
        print("✗ %s 没有 runs/loop/ —— 没有账本就没有可蒸馏的知识" % card,
              file=sys.stderr)
        return 2
    doc = build(card, stamp_now=a.stamp_now)
    text = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"

    if a.dry_run:
        sys.stdout.write(text)
        return 0

    out = card / KNOWLEDGE_REL
    old = _old_doc(card)
    if a.check:
        diff = _diff(old, doc)
        if diff:
            print("✗ 过期：%s" % "；".join(diff), file=sys.stderr)
            return 1
        print("✓ 最新：%s" % out, file=sys.stderr)
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(out)

    untested = [s for s, e in doc["best"].items() if e.get("ms") is None]
    n_best = len(doc["best"]) - len(untested)
    print("✓ %s：%d 个形状有数、%d 个未测%s；账本 %d 条记录 → %s"
          % (card.name, n_best, len(untested),
             ("（%s）" % ", ".join(untested)) if untested else "",
             len(read_records(card)), out), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
