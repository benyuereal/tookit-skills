#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ablate —— 冠军 top-2 归因：把「哪个改动真有效」变成可复核的记录。

## 这个文件为什么被恢复（2026-12-07，FRAMEWORK-ABSORB）

`f8f0f051` 把 `engine/ablate.py` 当 dead 模块整删了（CLI 形状保留、命令退役）。
但它并**不是**死代码：删完之后整条调用链还在指着它——

* `engine/plan/plans.py::plan_ablate` 仍然在 `next --json` 里派发
  `loop.py -C <卡> ablate --champion <tag>`；
* `engine/plan/tasks.py::ablate_state` 仍然读 `<卡>/runs/ablate/*.jsonl`
  判 `done`，`plan_ablate(phase="champion_ablate")` 还会据它推 `implement`；
* `engine/selfdev.py::derive_ablation_evidence → candidate_state` 仍然读
  `runs/ablate` 把方法级状态从 `unverified_methods` 推进到 effective/ineffective；
* `engine/ctx.py` 的 ABLATING 阶段、`prompts/tasks/ablate.md`、
  `tools/registry.py::ablate` 命令串，全都还写着这条命令。

于是出现一个**保证失败的命令**：`next` 让 agent 跑 ablate，ablate 恒 rc=2。
真臂 attempt-66/68/69/70/71 的日志里 `loop.py ... ablate` 出现 0 次；
attempt-70 的 `runs/ablate/*.jsonl` 是 2026-12-05 从镜像继承的旧文件（mtime 全同），
本轮一条都没新增 —— `measurable_n=0/1`，`script_status=no_significant_attribution`。
**归因没被用，第一因是它根本跑不通；第二因才是没反馈。**

## 边界（刻意不做，与 `scripts/tools/ablate.py` 的分工）

* **不复制判据**：`attribution = ms_ablated − ms_champion`、3×MAD 显著性、
  可 claim 口径、`share` 加总落在 [0.8,1.2] —— 全部只有 `scripts/tools/ablate.py`
  一份实现。本模块只做「找记录 → 生成 spec → 调它 → 合并缺件 → 落账」。
* **不补测**：缺消融件就记 `attribution=None`（unknown），**不记 0**，
  也**不在这里跑 bench**。脚本那边的「spec 引用不存在的 tag ⇒ SpecError」
  是正确门，本模块在调用前先把缺件摘出去，让它只算能算的。
* **不写 `runs/loop/`**：消融是验证，不是候选实验。它写 `runs/ablate/`。
* **不改冠军**：只读冠军记录，不改实现。

用法：
    loop.py -C <卡> ablate --champion <tag> [--changes a,b] [--limit 2]
    loop.py -C <卡> ablate --champion <tag> --write-spec out.yaml   # 只生成 spec
退出码：0 有可测归因（partial/ok）/ 2 用法或数据不可用。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_ENGINE_DIR = Path(__file__).resolve().parent
_OPS_DIR = _ENGINE_DIR.parent                      # Plugins/ops
for _p in (str(_ENGINE_DIR),):
    if _p not in sys.path:
        sys.path.insert(0, _p)                     # `-I` 时 engine/ 不在 sys.path

TOP_N = 2                    # 只做冠军 top-2 改动（控制成本；硬上限，不是预算）
_ID_KEYS = ("id", "name", "method", "title")
_DESC_KEYS = ("desc", "description", "statement", "hypothesis", "summary")
_BASE_KEYS = ("base_variant", "base_tag", "baseline_tag")
_BASE_FALLBACKS = ("base", "baseline", "ref-heavy", "ref")


# ---------------------------------------------------------------- 小工具

def _num(rec, key):
    v = (rec or {}).get(key)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return None


def _repo_root(card: Path) -> Path:
    """卡片所在仓库根（`scripts/tools/ablate.py` 的锚点）。"""
    for p in (card, *card.parents):
        if (p / "scripts" / "tools" / "ablate.py").is_file():
            return p
        if (p / ".git").exists() or (p / "Plugins" / "ops").is_dir():
            return p
    return card.parent if card.parent != card else card


def _load_yaml(path: Path) -> dict:
    try:
        import yaml
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except (OSError, ValueError, ImportError):
        return {}
    return d if isinstance(d, dict) else {}


def _dump_yaml(obj) -> str:
    import yaml
    return yaml.safe_dump(obj, allow_unicode=True, sort_keys=False)


def _repo_root_of_engine() -> Path:
    """engine/ 所在仓库根（`scripts/tools/measure_mode.py` 的锚点）。"""
    for p in Path(__file__).resolve().parents:
        if (p / "scripts" / "tools" / "measure_mode.py").is_file():
            return p
    return Path(__file__).resolve().parents[3]


def _measure_mode_claimable(mode: str) -> bool:
    """口径是否可 claim —— 唯一真源是 `scripts/tools/measure_mode.py`。

    加载失败时保守退化（只认 event_isolated），与 `nextstep._claimable_mode`
    同策略；两处必须一起改。
    """
    try:
        import importlib.util as _ilu
        p = _repo_root_of_engine() / "scripts" / "tools" / "measure_mode.py"
        if not p.is_file():
            raise FileNotFoundError(str(p))
        key = "_measure_mode_for_ablate"
        if key in sys.modules:
            return bool(sys.modules[key].claimable(mode))
        spec = _ilu.spec_from_file_location(key, str(p))
        m = _ilu.module_from_spec(spec)
        sys.modules[key] = m
        spec.loader.exec_module(m)
        return bool(m.claimable(mode))
    except Exception:                                 # noqa: BLE001
        return mode == "event_isolated"


# ---------------------------------------------------------------- 记录读取

def _artifact_roots(card: Path) -> list:
    """可能要搜的 `.artifacts` 目录（去重，从近到远）。"""
    roots = []
    env = os.environ.get("OPS_ARTIFACTS")
    if env:
        roots.append(Path(env))
    for p in (card, *card.parents):
        a = p / ".artifacts"
        if a.is_dir():
            roots.append(a)
    out, seen = [], set()
    for r in roots:
        try:
            k = str(r.resolve())
        except OSError:
            k = str(r)
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def _record_files(card: Path):
    """产出 `(file, strict)`；strict 的要按记录里的 card 名过滤。"""
    seen = set()

    def emit(f: Path, strict: bool):
        try:
            k = str(f.resolve())
        except OSError:
            k = str(f)
        if k in seen:
            return
        seen.add(k)
        yield f, strict

    legacy = card / "runs" / "loop"
    if legacy.is_dir():
        for f in sorted(legacy.glob("*.jsonl")):
            yield from emit(f, False)
    for root in _artifact_roots(card):
        for f in sorted(root.glob("**/runs/loop/*.jsonl")):
            yield from emit(f, True)


def read_records(card: Path) -> dict:
    """tag → 最新一条记录（只读）。同一 tag 多条时按 `ts` 取最新。

    与 `scripts/tools/ablate.py::read_records` 同口径：只读 `runs/loop/*.jsonl`
    顶层，`noise/` 隔离区不读。

    ★ 同一条记录**也按候选 id 建一份索引**：`loop.py run` 写的 `tag` 是变体名，
    而消融件按候选 id 找（`<冠军>-no-<方法>`）。真卡里两者常不同
    （候选 `vec0-no-fusion.single_pass` → 变体 `split-2`），只建 tag 索引会让
    跑过的消融件被报成「账本里没有」。
    """
    card = Path(card)
    best = {}
    seq = 0
    for f, strict in _record_files(card):
        try:
            lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            seq += 1
            if not isinstance(r, dict) or not r.get("tag"):
                continue
            if strict and r.get("card") and r["card"] != card.name:
                continue
            key = (str(r.get("ts") or ""), seq)
            tag = str(r["tag"])
            if tag not in best or key >= best[tag][0]:
                best[tag] = (key, r)
            cid = str(r.get("candidate") or "").strip()
            if cid and cid != tag and (cid not in best or key >= best[cid][0]):
                best[cid] = (key, r)
    return {tag: rec for tag, (_k, rec) in best.items()}


def latest_record(card: Path, tag: str):
    return read_records(card).get(str(tag))


# ---------------------------------------------------------------- methods

def _method_id(m) -> str:
    if isinstance(m, str):
        return m.strip()
    if isinstance(m, dict):
        for k in _ID_KEYS:
            v = m.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
    return ""


def _method_desc(m) -> str:
    if isinstance(m, dict):
        for k in _DESC_KEYS:
            v = m.get(k)
            if isinstance(v, str) and v.strip():
                return " ".join(v.split())
    return ""


def normalize_methods(methods) -> list:
    """`methods:` 段 → `[{id, desc, raw}]`；没有 id 的条目丢弃（fail-closed）。"""
    out = []
    for m in methods or []:
        mid = _method_id(m)
        if not mid:
            continue
        entry = {"id": mid, "desc": _method_desc(m), "raw": m}
        if isinstance(m, dict) and m.get("tag"):
            entry["tag"] = str(m["tag"])             # 显式消融 tag 透传
        out.append(entry)
    return out


def load_methods(card: Path) -> list:
    """读 `<card>/candidates.yaml` 的 `methods:` 段（只读，不猜默认值）。"""
    d = _load_yaml(Path(card) / "candidates.yaml")
    return normalize_methods(d.get("methods"))


def _declared_ablation_tags(card: Path, methods) -> dict:
    """候选里显式写 `ablates: <method id>` 的映射 `{method_id: candidate_id}`。

    命名约定（`<champion>-no-<method>`）是隐式的，而真实卡常按自己的习惯命名
    （`vec4-no-fusion.single_pass` ≠ `vec4-single-pass-triton-no-fusion.single_pass`）
    ⇒ 消融件跑过了、账本里有数，ablate 仍报 all_missing（实测 op-silu-mul）。
    显式声明比改历史账本干净。
    """
    out = {}
    wanted = {m["id"] for m in (methods or [])}
    try:
        from _loader import sibling
        cands = sibling("card").load_candidates(card)
    except Exception:                                 # noqa: BLE001
        return out
    for c in (cands or {}).get("candidates") or []:
        if not isinstance(c, dict) or str(c.get("status") or "") == "refuted":
            continue
        mid = str(c.get("ablates") or "").strip()
        if mid and mid in wanted:
            out.setdefault(mid, str(c.get("id") or ""))
    return out


def ablation_tags(champion_tag: str, methods, card=None) -> list:
    """消融件标签。候选显式 `ablates:` 优先，否则 `<champion>-no-<method>`。"""
    declared = _declared_ablation_tags(Path(card), methods) if card is not None else {}
    out, seen = [], set()
    for m in normalize_methods(methods):
        tag = declared.get(m["id"]) or ("%s-no-%s" % (champion_tag, m["id"]))
        if tag not in seen:
            seen.add(tag)
            out.append(tag)
    return out


def pick_changes(methods, changes=None, limit: int = TOP_N) -> tuple:
    """选要归因的改动（≤2）。返回 `(selected, dropped, bad)`。

    `--changes` 给了就按它选（顺序即优先级）；没给按 `methods:` 自然顺序取前 N。
    **只能选 methods 里声明过的** —— 声明与执行对不上会让「怎么算出来的」无法回答。
    """
    ms = normalize_methods(methods)
    by_id = {m["id"]: m for m in ms}
    if limit is None or int(limit) <= 0:
        limit = TOP_N
    limit = min(int(limit), TOP_N)                   # 硬上限 2：控制成本
    wanted = [str(x).strip() for x in (changes or []) if str(x).strip()]
    bad = [w for w in wanted if w not in by_id]
    if wanted:
        selected = [by_id[w] for w in wanted if w in by_id][:limit]
        dropped = [w for w in wanted if w in by_id][limit:]
    else:
        selected = ms[:limit]
        dropped = [m["id"] for m in ms[limit:]]
    return selected, dropped, bad


# ---------------------------------------------------------------- 前置条件

def preflight_ablate(card: Path, champion_tag: str) -> list:
    """返回问题列表；非空拒绝开跑（fail-closed，不猜）。"""
    probs = []
    rec = latest_record(Path(card), champion_tag)
    if not rec:
        probs.append("冠军 tag %r 没有 run 记录 —— 先跑一次再消融" % champion_tag)
    else:
        mode = str(rec.get("measure_mode") or "")
        if not _measure_mode_claimable(mode):
            probs.append("冠军记录的口径 %r 不可 claim，消融没有意义"
                         % (mode or "未标注"))
    if len(load_methods(Path(card))) < 2:
        probs.append("方法数 < 2（当前 %d）—— 消融至少要能删两项"
                     % len(load_methods(Path(card))))
    return probs


# ---------------------------------------------------------------- spec

def _numerically_valid(rec) -> bool:
    """记录里的数值正确性；缺证据 → False（fail-closed，不许当 true）。"""
    if not rec:
        return False
    if isinstance(rec.get("acc_ok"), bool):
        return rec["acc_ok"]
    if isinstance(rec.get("correctness"), bool):
        return rec["correctness"]
    return False


def _baseline_tag(champion, recs, override=None) -> str:
    if override:
        return str(override)
    for k in _BASE_KEYS:
        v = (champion or {}).get(k)
        if isinstance(v, str) and v.strip() and v.strip() in (recs or {}):
            return v.strip()
    for k in _BASE_KEYS:
        v = (champion or {}).get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    for t in _BASE_FALLBACKS:
        if t in (recs or {}):
            return t
    return "base"


def build_spec(champion_tag: str, entries, records, baseline_tag=None) -> dict:
    """生成 `scripts/tools/ablate.py --spec` 的 YAML 内容。

    `entries` 是 `[{id, tag}]`（已解析消融件 tag 的项）。
    `share` 是**毛比值** `cand_ms / champion_ms`（诊断用）—— 不是归因份额；
    `delta/gain/significant` 一律由脚本的单一实现算，这里不复制判据。
    """
    champion = (records or {}).get(str(champion_tag))
    champ_ms = _num(champion, "cand_ms")
    ablations = []
    for e in entries:
        rec = (records or {}).get(str(e["tag"]))
        cand_ms = _num(rec, "cand_ms")
        ablations.append({
            "id": str(e["id"]),
            "tag": str(e["tag"]),
            "derived_from": "champion",
            "numerically_valid": _numerically_valid(rec),
            "share": (cand_ms / champ_ms) if (cand_ms is not None and champ_ms) else None,
            "delta_ms": ((cand_ms - champ_ms)
                         if (cand_ms is not None and champ_ms is not None) else None),
        })
    return {"baseline": _baseline_tag(champion, records, baseline_tag),
            "champion": str(champion_tag), "ablations": ablations}


def classify_ablations(champion_tag: str, selected, records, card=None) -> tuple:
    """选中项 → `(measurable, missing)`。

    可测 = 账本里有该 tag 的记录且 `cand_ms`/`mad` 齐全。
    缺件 = **unknown，不是 0，也不是 spec 写错**。
    """
    recs = records or {}
    champ = recs.get(str(champion_tag)) or {}
    declared = _declared_ablation_tags(Path(card), selected) if card is not None else {}
    measurable, missing = [], []
    for m in selected:
        mid = m["id"]
        tag = declared.get(mid) or ("%s-no-%s" % (champion_tag, mid))
        rec = recs.get(tag)
        why = ""
        if rec is None:
            why = "no_ablated_kernel_provided（账本里没有 %r 的记录）" % tag
        elif _num(rec, "cand_ms") is None:
            why = "消融记录缺 cand_ms，不能当 0"
        elif _num(rec, "mad") is None:
            why = "消融记录缺 mad —— 3×MAX(MAD) 无从计算，不许当 0"
        elif _num(champ, "cand_ms") is None:
            why = "冠军记录缺 cand_ms"
        if why:
            missing.append({"id": mid, "tag": tag, "change": mid,
                            "reason": why, "champion_ms": _num(champ, "cand_ms")})
        else:
            measurable.append({"id": mid, "tag": tag, "record": rec})
    return measurable, missing


def retry_reason_problems(cands, tags) -> list:
    """重试之前失败过的消融项必须写 `retry_reason`（否则算重复劳动）。"""
    probs = []
    retried = {}
    for c in (cands or {}).get("candidates") or []:
        if isinstance(c, dict) and c.get("status") == "refuted":
            retried[str(c.get("id") or "")] = c.get("reason") or "refuted"
    explicit = {str(m.get("tag") or "") for m in tags or [] if isinstance(m, dict)}
    for cid in sorted(retried):
        if cid not in explicit:
            continue
        probs.append("消融项 %s 之前失败过（%s），重试必须写 `retry_reason`："
                     "这次为什么不一样" % (cid, str(retried[cid])[:60]))
    return probs


# ---------------------------------------------------------------- 编排

def _run_script_ablate(card: Path, spec: dict, timeout: int = 180):
    """调唯一判据实现 `scripts/tools/ablate.py --json`。返回 `(report|None, rc, why)`。"""
    # 判据脚本永远在**本模块所在仓库**里，不在卡片所在树里 —— 临时卡
    # （selftest / 夹具）也必须能调它。卡树优先只是为了让「卡在自己的
    # clone 里」这种部署也能用同一份实现。
    script = _repo_root(card) / "scripts" / "tools" / "ablate.py"
    if not script.is_file():
        script = _repo_root_of_engine() / "scripts" / "tools" / "ablate.py"
    if not script.is_file():
        return None, -1, "找不到唯一判据实现 %s" % script
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(suffix=".yaml", prefix="ablate-spec-")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(_dump_yaml(spec))
        cp = subprocess.run(
            [sys.executable, "-I", str(script), "--card", str(card),
             "--spec", tmp, "--json"],
            capture_output=True, text=True, timeout=timeout)
        if cp.returncode not in (0, 1):
            tail = ((cp.stdout or "") + (cp.stderr or "")).strip().splitlines()[-3:]
            return None, cp.returncode, "scripts/tools/ablate.py rc=%d：%s" % (
                cp.returncode, " / ".join(tail))
        try:
            return json.loads((cp.stdout or "").strip()), cp.returncode, ""
        except json.JSONDecodeError:
            return None, cp.returncode, "scripts/tools/ablate.py 输出不是 JSON"
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, -1, "%s: %s" % (type(exc).__name__, exc)
    finally:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def attribute_with_none(card, champion_tag: str, changes=None, limit: int = TOP_N,
                        baseline=None) -> dict:
    """冠军 top-2 归因：能测的交给 `scripts/tools/ablate.py`，缺件 → None。"""
    card = Path(card)
    recs = read_records(card)
    champ = recs.get(str(champion_tag))
    if champ is None:
        return {"ok": False, "status": "no_champion", "champion": champion_tag,
                "changes": [],
                "reason": ("冠军 tag %r 没有 run 记录 —— 先 loop.py run 再消融"
                           % champion_tag)}
    methods = load_methods(card)
    if not methods:
        return {"ok": False, "status": "no_methods", "champion": champion_tag,
                "changes": [],
                "reason": "candidates.yaml 没有 `methods:` 段 —— 没有可归因的改动清单"}
    selected, dropped, bad = pick_changes(methods, changes, limit=limit)
    if bad:
        return {"ok": False, "status": "unknown_change", "champion": champion_tag,
                "changes": [],
                "reason": "改动名 %s 不在 methods 里（可选：%s；用 `loop.py run` 补测"
                          % (", ".join(bad), ", ".join(m["id"] for m in methods))}
    measurable, missing = classify_ablations(champion_tag, selected, recs, card=card)
    c_ms = _num(champ, "cand_ms")
    script_rep, rc, err = (None, 0, "")
    if measurable:
        spec = build_spec(champion_tag, measurable, recs, baseline_tag=baseline)
        script_rep, rc, err = _run_script_ablate(card, spec)
        if script_rep is None:
            return {"ok": False, "status": "ablate_error", "champion": champion_tag,
                    "changes": [], "reason": err}
    items = {}
    if script_rep:
        for it in script_rep.get("items") or []:
            items[str(it.get("tag"))] = it
        for it in script_rep.get("side_lines") or []:
            items.setdefault(str(it.get("tag")), it)
    changes_out = []
    for m in measurable:
        it = items.get(m["tag"])
        ab_ms = _num(m["record"], "cand_ms")
        if it is None:
            changes_out.append({
                "id": m["id"], "tag": m["tag"], "champion_ms": c_ms,
                "ablated_ms": ab_ms,
                "attribution_ms": ((ab_ms - c_ms)
                                   if (ab_ms is not None and c_ms is not None) else None),
                "attribution_pct": None, "contributed": None,
                "state": "unverified_methods",
                "note": "可测但唯一判据没给出归因（见 status）"})
            continue
        delta = it.get("delta_ms")
        contributed = None
        if it.get("significant") and it.get("claimable") and delta is not None:
            contributed = bool(delta > 0)
        changes_out.append({
            "id": m["id"], "tag": m["tag"], "champion_ms": c_ms,
            "ablated_ms": it.get("ms"), "attribution_ms": delta,
            "attribution_pct": ((delta / c_ms * 100.0)
                                if (delta is not None and c_ms) else None),
            "contributed": contributed,
            "significant": bool(it.get("significant")),
            "claimable": bool(it.get("claimable")),
            "share": it.get("attribution_share"),
            "state": ("ok" if it.get("claimable") else "unverified_methods"),
            "note": it.get("not_claimable_reason") or
                    ("去掉后变慢 ⇒ 这项有正贡献" if (delta or 0) > 0 else "")})
    changes_out.extend(missing)
    if measurable and not missing and (script_rep or {}).get("status") == "ok":
        status = "ok"
    elif measurable:
        status = "partial"
    else:
        status = "all_missing"
    if status == "all_missing":
        why = ("%d 个改动全部没有消融件 ⇒ attribution 全为 None（unknown），"
               "不记 0、不算失败；要归因就先跑 %s"
               % (len(missing),
                  "、".join("`loop.py run %s`" % m["tag"] for m in missing[:2])))
    elif status == "partial":
        why = ("%d 个改动有归因、%d 个缺消融件（记 None）；判据脚本 status=%s"
               % (len(measurable), len(missing), (script_rep or {}).get("status")))
    else:
        why = "全部改动都有可 claim 的归因（判据脚本 status=ok）"
    return {"ok": True, "status": status, "reason": why,
            "champion": champion_tag, "champion_ms": c_ms,
            "baseline": (script_rep or {}).get("baseline") or baseline,
            "gain_ms": (script_rep or {}).get("gain_ms"),
            "changes": changes_out, "dropped": dropped,
            "missing_tags": [m["tag"] for m in missing],
            "measurable_n": len(measurable), "missing_n": len(missing),
            "sum_share": (script_rep or {}).get("sum_share"),
            "script_status": (script_rep or {}).get("status"),
            "attribution_evidence": ("scripts/tools/ablate.py（3×MAD，单一判据实现）"
                                     if script_rep else "无（缺件项 attribution=None）")}


def append_ablate(card, rec) -> Path:
    if str(rec.get("tag") or "") and str(rec.get("tag")) != str(rec.get("champion")):
        pass                                     # 记录以 champion 为准
    rec = dict(rec)
    rec["tag"] = str(rec.get("champion") or rec.get("tag") or "")
    d = Path(card) / "runs" / "ablate"
    d.mkdir(parents=True, exist_ok=True)
    p = d / (time.strftime("%Y%m%d") + ".jsonl")
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return p


def _json_flag(a) -> bool:
    return bool(getattr(a, "json_out", False) or getattr(a, "json", False))


def _emit_contract(payload) -> None:
    line = json.dumps(payload, ensure_ascii=False, default=str)
    jl = getattr(sys.modules.get("__main__"), "_json_line", None)
    if jl is not None:
        jl(line)                                  # loop.py 的 --json 契约行
    else:
        print(line)


def cmd_ablate(a) -> int:
    """`loop.py -C <卡> ablate --champion <tag> [--changes a,b] [--write-spec P]`。"""
    card = Path(a.card)
    champion = str(getattr(a, "champion", "") or "")
    if not champion:
        print("拒绝：--champion 必填（消融的对象是冠军）")
        return 2
    changes = getattr(a, "changes", None)
    if isinstance(changes, str):
        changes = [x.strip() for x in changes.split(",") if x.strip()]
    limit = int(getattr(a, "limit", TOP_N) or TOP_N)
    if limit > TOP_N:
        print("note：--limit %d 被压到 %d —— 只做冠军 top-%d 改动（控制成本）"
              % (limit, TOP_N, TOP_N))
        limit = TOP_N

    write_spec = str(getattr(a, "write_spec", "") or "")
    if write_spec:
        # 「只生成 spec」通道：不改账本、不调判据，只把可机检的 spec 落盘。
        recs = read_records(card)
        champ = recs.get(champion)
        if champ is None:
            print("拒绝：冠军 tag %r 没有 run 记录" % champion, file=sys.stderr)
            return 2
        methods = load_methods(card)
        selected, _dropped, bad = pick_changes(methods, changes, limit=limit)
        if bad:
            print("拒绝：改动名 %s 不在 methods 里" % ", ".join(bad), file=sys.stderr)
            return 2
        measurable, missing = classify_ablations(champion, selected, recs, card=card)
        spec = build_spec(champion, measurable, recs)
        out = Path(write_spec)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(_dump_yaml(spec), encoding="utf-8")
        print("spec 已写 %s（%d 项可测 / %d 项缺消融件）"
              % (out, len(measurable), len(missing)), file=sys.stderr)
        for m in missing:
            print("  缺件 %s：%s" % (m["tag"], m["reason"]), file=sys.stderr)
        if _json_flag(a):
            _emit_contract({"ok": True, "action": "ablate", "mode": "write_spec",
                            "champion": champion, "spec": str(out),
                            "measurable_n": len(measurable),
                            "missing_n": len(missing),
                            "missing_tags": [m["tag"] for m in missing],
                            "reason": "只生成 spec，未调判据、未落账"})
        return 0

    rep = attribute_with_none(card, champion, changes=changes, limit=limit,
                              baseline=getattr(a, "baseline", None))
    try:
        from _loader import sibling
        probs = retry_reason_problems(sibling("card").load_candidates(card),
                                     rep.get("changes"))
    except Exception:                                 # noqa: BLE001
        probs = []
    if probs:
        print("⚠ " + "；".join(probs))
    if rep.get("ok"):
        rec = dict(rep, ts=time.strftime("%Y-%m-%dT%H:%M:%S"), card=card.name)
        try:
            rep["path"] = str(append_ablate(card, rec))
        except OSError as exc:
            print("⚠ runs/ablate 写入失败（不影响本次判读）：%s" % exc,
                  file=sys.stderr)
    if _json_flag(a):
        _emit_contract({"ok": bool(rep.get("ok")), "action": "ablate",
                        "champion": rep.get("champion"),
                        "status": rep.get("status"),
                        "changes": rep.get("changes"),
                        "measurable_n": rep.get("measurable_n"),
                        "missing_n": rep.get("missing_n"),
                        "missing_tags": rep.get("missing_tags"),
                        "reason": rep.get("reason")})
        return 0 if rep.get("ok") else 2
    if not rep.get("ok"):
        print("拒绝消融：%s" % rep.get("reason"))
        return 2
    print("冠军 %s  %.5f ms（基线 %s）"
          % (rep["champion"], rep["champion_ms"] or 0, rep.get("baseline") or "?"))
    print("%-16s %-30s %10s %12s %8s  %s"
          % ("改动", "消融 tag", "ablated", "attribution", "share", "判定"))
    for c in rep["changes"]:
        attr = c.get("attribution_ms")
        print("%-16s %-30s %10s %12s %8s  %s"
              % (c["id"], c["tag"],
                 ("%.5f" % c["ablated_ms"]) if c.get("ablated_ms") is not None else "None",
                 ("%+.5f" % attr) if attr is not None else "None",
                 ("%.3f" % c["share"]) if c.get("share") is not None else "-",
                 "contributed=%s（%s）" % (c.get("contributed"), c.get("state"))))
        if c.get("attribution_ms") is None:
            print("  └ attribution=None：%s" % (c.get("note") or c.get("reason")))
    print("\nstatus %s —— %s" % (rep["status"], rep.get("reason") or ""))
    print("证据：%s" % rep.get("attribution_evidence"))
    if rep.get("path"):
        print("记录：%s" % rep["path"])
    return 0


def selftest() -> int:
    """不依赖 GPU / 真卡：把判据分流、缺件、spec 生成逐条钉住。"""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        card = Path(td) / "card"
        (card / "runs" / "loop").mkdir(parents=True)
        (card / "candidates.yaml").write_text(_dump_yaml({
            "methods": [{"id": "m.one", "desc": "one"},
                        {"id": "m.two", "desc": "two"}],
            "candidates": [{"id": "c-abl", "ablates": "m.two", "status": "pending"}],
        }), encoding="utf-8")
        recs = [
            {"tag": "champ", "cand_ms": 1.0, "mad": 0.001, "ts": "t1",
             "measure_mode": "event_isolated", "acc_ok": True,
             "base_variant": "base", "base_ms": 1.2, "base_mad": 0.001},
            {"tag": "base", "cand_ms": 1.2, "mad": 0.001, "ts": "t1",
             "measure_mode": "event_isolated", "acc_ok": True,
             "base_ms": 1.2, "base_mad": 0.001},
            {"tag": "champ-no-m.one", "cand_ms": 1.05, "mad": 0.001, "ts": "t1",
             "measure_mode": "event_isolated", "acc_ok": True,
             "base_ms": 1.2, "base_mad": 0.001},
        ]
        (card / "runs" / "loop" / "x.jsonl").write_text(
            "\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        rep = attribute_with_none(card, "champ")
        assert rep["status"] == "partial", rep
        assert rep["measurable_n"] == 1 and rep["missing_n"] == 1, rep
        # 候选里显式 `ablates: m.two` ⇒ 消融件 tag 用候选 id，不是隐式命名
        assert rep["missing_tags"] == ["c-abl"], rep["missing_tags"]
        got = {c["id"]: c for c in rep["changes"]}
        assert got["m.one"]["attribution_ms"] is not None, got["m.one"]
        # 缺件项是 classify 的 missing 条目（带 reason，不带 attribution 键）
        assert got["m.two"].get("reason"), got["m.two"]
        assert "attribution_ms" not in got["m.two"], got["m.two"]
        print("[ok] 缺件记 None 且点名缺失 tag（不记 0）；显式 ablates 声明优先")

        spec = build_spec("champ", [{"id": "m.one", "tag": "champ-no-m.one"}],
                          read_records(card))
        assert spec["baseline"] == "base", spec
        assert spec["ablations"][0]["numerically_valid"] is True
        print("[ok] spec 从记录生成（baseline 取 base_variant，numerically_valid 来自 acc_ok）")

        (card / "runs" / "loop" / "x.jsonl").write_text(json.dumps(recs[0]) + "\n",
                                                        encoding="utf-8")
        rep2 = attribute_with_none(card, "champ")
        assert rep2["status"] == "all_missing", rep2
        assert all("attribution_ms" not in c and c.get("reason")
                   for c in rep2["changes"]), rep2
        print("[ok] 全缺件 → all_missing（attribution 全 None，不算失败）")

        bad = attribute_with_none(card, "nope")
        assert bad["status"] == "no_champion", bad
        print("[ok] 冠军无记录 → no_champion（退出码 2）")
    print("\nselftest PASS（4 项）")
    return 0


__all__ = [
    "read_records", "latest_record", "load_methods", "normalize_methods",
    "ablation_tags", "preflight_ablate", "pick_changes", "classify_ablations",
    "build_spec", "attribute_with_none", "append_ablate", "cmd_ablate",
    "retry_reason_problems", "selftest", "TOP_N",
]
