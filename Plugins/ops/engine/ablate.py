#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""消融流水线：**只编排，不判定**。

归因判据只有一份实现（`scripts/tools/ablate.py` + `loop.py::_significant`）。本模块
只补它前面缺的那一环：

    preflight_ablate   开跑前的三条判据（不满足就 fail fast）
    ablate_prompt      给 agent 的 prompt（模板在 instrument/prompts/ablate.md）
    ablation_tags      `<champion>-no-<method>` 的 tag 列表
    build_spec         从 run 记录生成 ablate.py 的 spec
    ablate_variants       逐个 `backend.eval(tag)` 并收集记录（不调 agent）

**不调用 `ablate.py` 本体** —— 那一步（子进程 + 退出码 → verdict）留给调用方，
免得这里长出第二套判据。**只读**：不写 runs/、不改卡片。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

_ENGINE_DIR = Path(__file__).resolve().parent
_OPS_DIR = _ENGINE_DIR.parent          # Plugins/ops（instrument/ 在这里）
for _p in (str(_ENGINE_DIR), str(_OPS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from instrument import render  # noqa: E402

_ID_KEYS = ("id", "name", "method", "title")
_DESC_KEYS = ("desc", "description", "statement", "hypothesis", "summary")


# --------------------------------------------------------------------- 记录读取
def _load_yaml(path: Path) -> dict:
    try:
        import yaml
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except (OSError, ValueError, ImportError):
        return {}
    return d if isinstance(d, dict) else {}


_SELF_REPO = next((q for q in Path(__file__).resolve().parents
                   if (q / "scripts" / "tools/ablate.py").is_file()), None)


def _repo_root(card: Path) -> Path | None:
    """卡片所在仓库根（`.artifacts` 的锚点）。

    两个来源，**本仓库优先**：`scripts/tools/ablate.py` 和 `_significant` 判据都住在
    engine 所在的这个仓库里，卡在哪不影响判据位置。原实现只从 card 往上找，
    卡是临时目录/外部路径时（测试夹具、`.artifacts` 拷贝、真臂 attempt 目录）
    会退化成 `card.parent` → `scripts/tools/ablate.py` 解析成不存在的路径 →
    ablate 永远 `ablate_error`（实测：临时卡下一跑就炸）。
    """
    if _SELF_REPO is not None:
        return _SELF_REPO
    for p in (card, *card.parents):
        if (p / ".git").exists() or (p / "Plugins" / "ops").is_dir() \
                or (p / "scripts" / "tools/ablate.py").is_file():
            return p
    return card.parent if card.parent != card else None


def _artifact_roots(card: Path) -> list[Path]:
    """可能要搜的 `.artifacts` 目录（去重，保持从近到远）。"""
    roots: list[Path] = []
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
    """产出 `(file, strict)` —— strict 的文件要按记录里的 card 名过滤。"""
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


def read_records(card: Path) -> dict[str, dict]:
    """tag → 最新一条记录（只读）。同一 tag 多条时按 `ts` 取最新。

    与 `scripts/tools/ablate.py::read_records` 同一口径：只读 `runs/loop/*.jsonl`
    顶层，`noise/` 隔离区不读。
    """
    card = Path(card)
    best: dict[str, tuple[tuple[str, int], dict]] = {}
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
            # ★ 2026-12-05：**同一条记录也按候选 id 建一份索引**。
            #
            # `loop.py run` 写记录时 `tag` 是**变体名**（`v["tag"]`），而
            # `ablate` 找的是候选 id（`ablation_tags()` 产出 `<冠军>-no-<方法>`）。
            # 两者不同时（真卡里常见：候选 `vec0-no-fusion.single_pass`
            # 指向变体 `split-2`），消融件明明跑过、却报
            # 「账本里没有 'vec0-no-fusion.single_pass' 的记录」。
            # 实测 op-silu-mul：split-2 的 A/B 出来了 -65.3%，ablate 仍 all_missing。
            #
            # 记录里 now 带 `candidate` 字段（本次一并补写），有就也建索引。
            cid = str(r.get("candidate") or "").strip()
            if cid and cid != tag:
                if cid not in best or key >= best[cid][0]:
                    best[cid] = (key, r)
    return {tag: rec for tag, (_k, rec) in best.items()}


def latest_record(card: Path, tag: str) -> dict | None:
    return read_records(card).get(str(tag))


# --------------------------------------------------------------------- methods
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


def normalize_methods(methods) -> list[dict]:
    """把 `methods:` 段规范成 `[{id, desc, raw}]`；没有 id 的条目丢弃（fail-closed）。"""
    out = []
    for m in methods or []:
        mid = _method_id(m)
        if not mid:
            continue
        entry = {"id": mid, "desc": _method_desc(m), "raw": m}
        if isinstance(m, dict) and m.get("tag"):      # 显式消融 tag 透传
            entry["tag"] = str(m["tag"])
        out.append(entry)
    return out


def load_methods(card: Path) -> list[dict]:
    """读 `<card>/candidates.yaml` 的 `methods:` 段（只读，不猜默认值）。"""
    d = _load_yaml(Path(card) / "candidates.yaml")
    return normalize_methods(d.get("methods"))


# --------------------------------------------------------------------- 前置条件
def preflight_ablate(card: Path, champion_tag: str) -> list[str]:
    """返回问题列表；非空拒绝开跑（计划 §2.1 的三条判据）。"""
    probs: list[str] = []
    rec = latest_record(Path(card), champion_tag)
    if not rec:
        probs.append("冠军 tag %r 没有 run 记录 —— 先跑一次再消融" % champion_tag)
    else:
        # ★ 2026-12-04 修：口径判据改成调 **measure_mode.claimable**（唯一真源）。
        #
        # 原来硬编码 `!= "event_isolated"`，于是 `event_batched` 的记录
        # （本卡 `defaults.bench_args` 实际在用的口径）被判「不可 claim，
        # 消融没有意义」→ **ablate 结构性不可达**。
        # 而 `scripts/tools/measure_mode.py::claimable()` 对 event_batched 返回 True，
        # `paired.CLAIMABLE_MODES` 也认它 —— 三处判据不一致，
        # 这是最后一处（nextstep / paired 已于 2026-12-03 修）。
        _mode = str(rec.get("measure_mode") or "")
        if not _measure_mode_claimable(_mode):
            probs.append("冠军记录的口径 %r 不可 claim，消融没有意义"
                         "（可 claim 的：%s）"
                         % (_mode or "未标注", ", ".join(_claimable_modes())))
    methods = load_methods(Path(card))
    if len(methods) < 2:
        probs.append("方法数 < 2（当前 %d）—— 消融至少要能删两项" % len(methods))
    return probs


def _measure_mode_claimable(mode: str) -> bool:
    """调 `scripts/tools/measure_mode.py::claimable`（唯一真源）。

    import 失败时**保守退化**为只认 event_isolated（fail-closed），
    与 `nextstep._claimable_mode` 同策略 —— 两处必须一起改。
    """
    try:
        import importlib.util as _ilu
        p = Path(__file__).resolve().parents[3] / "scripts" / "tools/measure_mode.py"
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


def _claimable_modes() -> tuple:
    """可 claim 的口径名（报错文案用；与 `measure_mode` 保持同源）。"""
    try:
        import importlib.util as _ilu
        p = Path(__file__).resolve().parents[3] / "scripts" / "tools/measure_mode.py"
        spec = _ilu.spec_from_file_location("_mm_modes", str(p))
        m = _ilu.module_from_spec(spec)
        spec.loader.exec_module(m)
        for attr in ("CLAIMABLE_MODES", "CLAIMABLE"):
            v = getattr(m, attr, None)
            if isinstance(v, (list, tuple)) and v:
                return tuple(str(x) for x in v)
    except Exception:                                 # noqa: BLE001
        pass
    return ("event_isolated", "event_batched")


# --------------------------------------------------------------------- prompt
def ablation_tags(champion_tag: str, methods, cands=None) -> list[str]:
    """消融件标签。**候选显式声明优先**，否则按 `<champion>-no-<method>`。

    为什么允许显式声明（2026-12-05）：命名约定是隐式的，而真实卡的候选
    经常按自己的习惯命名（`vec4-no-fusion.single_pass` 而不是
    `vec4-single-pass-triton-no-fusion.single_pass`）⇒ 消融件明明跑过，
    ablate 仍报 all_missing。候选里写 `ablates: <method id>` 就能直接对上，
    不用为了迎合命名去改历史账本。
    """
    declared = {}
    for c in (cands or {}).get("candidates") or []:
        if not isinstance(c, dict):
            continue
        m = str(c.get("ablates") or "").strip()
        if m and str(c.get("status") or "") != "refuted":
            declared.setdefault(m, str(c.get("id") or ""))
    out, seen = [], set()
    for m in normalize_methods(methods):
        tag = declared.get(m["id"]) or ("%s-no-%s" % (champion_tag, m["id"]))
        if tag not in seen:
            seen.add(tag)
            out.append(tag)
    return out


def ablate_prompt(card, champion_tag: str, methods) -> str:
    """给 agent 的消融 prompt；文本在 `instrument/prompts/ablate.md`。"""
    ms = normalize_methods(methods)
    card_name = Path(card).name if card else ""
    method_lines = []
    for m in ms:
        method_lines.append("- `%s`%s" % (m["id"], ("：" + m["desc"]) if m["desc"] else ""))
    tag_lines = ["- `%s`" % t for t in ablation_tags(champion_tag, ms)]
    return render(
        "ablate",
        card_name=card_name,
        card_suffix=("：" + card_name) if card_name else "",
        champion_tag=champion_tag,
        method_count=len(ms),
        methods_block="\n".join(method_lines) or "（candidates.yaml 里没有 methods）",
        tag_lines="\n".join(tag_lines) or "（无）",
    )


# --------------------------------------------------------------------- spec
def _num(rec: dict | None, key: str) -> float | None:
    v = (rec or {}).get(key)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return None


def _records_map(records) -> dict[str, dict]:
    """接受 `{tag: rec}` 或 `[rec, ...]`（列表项必须带 `tag`）。"""
    if isinstance(records, dict):
        out = {}
        for k, v in records.items():
            if not isinstance(v, dict):
                continue
            r = dict(v)
            r.setdefault("tag", str(k))
            out[str(k)] = r
        return out
    out = {}
    for r in records or []:
        if isinstance(r, dict) and r.get("tag"):
            out[str(r["tag"])] = r
    return out


def _numerically_valid(rec: dict | None) -> bool:
    """记录里的数值正确性；缺证据 → False（fail-closed，不许当 true）。"""
    if not rec:
        return False
    if isinstance(rec.get("acc_ok"), bool):
        return rec["acc_ok"]
    if isinstance(rec.get("correctness"), bool):
        return rec["correctness"]
    return False


def _baseline_tag(champion: dict | None, recs: dict[str, dict],
                  override: str | None, champion_tag: str = "") -> str:
    if override:
        return str(override)
    # `base_variant` 是 `loop.py run` **实际写的**字段（记录里恒有）；
    # 原实现只查 base_tag/baseline_tag ⇒ 找不到就返回字面 "base"，
    # 而账本没有叫 base 的记录 ⇒ scripts/tools/ablate.py 报「tag 不存在：base」
    # （实测 op-flash-mla）。
    for k in ("base_variant", "base_tag", "baseline_tag"):
        v = (champion or {}).get(k)
        if isinstance(v, str) and v.strip() and v.strip() in (recs or {}):
            return v.strip()
    # ★ 有字段但账本里没有这条记录（实测 op-silu-mul：`base_variant:
    # torch-native` 从未由 loop.py run 记过账）→ 不能把空气写进 spec，
    # 否则 scripts/tools/ablate.py 直接 SpecError。按「实际存在于账本里的
    # 最慢记录」兜底：基线语义就是「被冠军打败的那条」。
    for t in ("base", "baseline", "ref-heavy", "ref"):
        if t in recs:
            return t
    slowest, slowest_ms = None, None
    for tag, r in (recs or {}).items():
        if tag == str(champion_tag or ""):
            continue
        ms = _num(r, "cand_ms")
        if ms is None:
            continue
        if slowest_ms is None or ms > slowest_ms:
            slowest, slowest_ms = str(tag), ms
    if slowest is not None:
        return slowest
    return "base"


def build_spec(champion_tag: str, methods, records,
               baseline_tag: str | None = None) -> dict:
    """按计划 §2.3 生成 ablate.py 的 spec。

    `share` 是**毛比值** `cand_ms / champion_ms`（诊断用）——不是归因份额。
    真正的 `delta/gain` 由 `scripts/tools/ablate.py` 单一实现计算，这里不复制判据。
    """
    ms = normalize_methods(methods)
    recs = _records_map(records)
    champion = recs.get(str(champion_tag))
    champ_ms = _num(champion, "cand_ms")
    ablations = []
    for m in ms:
        # 显式 `tag` 优先（候选声明 `ablates` 时由 classify 带上来）；
        # 否则按 `<champion>-no-<method>` 约定。
        tag = str(m.get("tag") or "").strip() or ("%s-no-%s" % (champion_tag, m["id"]))
        rec = recs.get(tag)
        cand_ms = _num(rec, "cand_ms")
        share = (cand_ms / champ_ms) if (cand_ms is not None and champ_ms) else None
        delta = (cand_ms - champ_ms) if (cand_ms is not None and champ_ms is not None) else None
        ablations.append({
            "id": m["id"],
            "tag": tag,
            "derived_from": "champion",
            "numerically_valid": _numerically_valid(rec),
            "share": share,
            "delta_ms": delta,
        })
    return {
        "baseline": _baseline_tag(champion, recs, baseline_tag,
                                  champion_tag=champion_tag),
        "champion": str(champion_tag),
        "ablations": ablations,
    }


# --------------------------------------------------------------------- 编排
def ablate_variants(backend, card, champion_tag: str, methods) -> dict:
    """逐个 `backend.eval(tag)`，**不启动 agent**；返回 {tags, spec, records}。

    不调用 `ablate.py` 本体 —— 归因那一步交给调用方（子进程 + 退出码）。
    """
    card = Path(card)
    ms = normalize_methods(methods)
    tags = ablation_tags(champion_tag, ms)
    records: dict[str, dict] = {}
    for tag in tags:
        r = backend.eval(tag) or {}
        r = dict(r)
        r.setdefault("tag", tag)
        records[tag] = r
    # spec 的 share 需要冠军的 cand_ms；冠军记录已在盘上时只读取用
    merged = dict(records)
    champ = latest_record(card, champion_tag)
    if champ:
        merged[str(champion_tag)] = champ
    return {
        "tags": tags,
        "spec": build_spec(champion_tag, ms, merged),
        "records": records,
    }


# ============================================================ 自研层：top-2 归因
#
# 上面是「编排」（给 agent 出消融 prompt / 逐 tag 跑 backend）。下面补的是
# A 路吸收清单 §3.5 里**真正缺的那一条**：
#
#     attribution(m) = ms_ablated(m) - ms_champion
#     **没有 ablated kernel 时 = None（unknown，不记 0）**
#
# 现状（2026-12-02 盘点）：`scripts/tools/ablate.py::load_spec` 遇到 spec 里有、账本里
# 没有的 tag 会**直接 SpecError**（"先用 loop.py run 测出来，不许在这里补测"）。
# 这个门本身是对的（不许在这里补测），但它把「消融件没提供」和「spec 写错」
# 混成了同一种错误。hygon 的 ablate.py:79-109 是前者记 None、后者才报错。
#
# 正确解法（lead 2026-12-02 定）：**判据只有一份** —— 能测的 top-2 交给
# `scripts/tools/ablate.py`；缺记录的项由本模块输出 `attribution: None`，
# **不动 scripts/tools/ablate.py 的判据**。
TOP_N = 2          # 只做冠军 top-2 改动（控制成本，hygon 同款）


def pick_changes(methods, changes=None, limit: int = TOP_N) -> tuple:
    """选出要归因的改动（≤2 个）。返回 (selected, dropped, bad)。

    `changes`（`--changes`，逗号分隔的改动名）给了就按它选，**顺序即优先级**；
    没给就按 `methods:` 段的自然顺序取前 N 个。要求：只能选 methods 里声明过的
    改动 —— 声明与执行对不上会让「怎么算出来的」无法回答。
    """
    ms = normalize_methods(methods)
    by_id = {m["id"]: m for m in ms}
    if limit is None or int(limit) <= 0:
        limit = TOP_N
    limit = min(int(limit), TOP_N)          # **硬上限 2**：控制成本，不是可调预算
    wanted = [str(x).strip() for x in (changes or []) if str(x).strip()]
    bad = [w for w in wanted if w not in by_id]
    if wanted:
        selected = [by_id[w] for w in wanted if w in by_id][:limit]
        dropped = [by_id[w]["id"] for w in wanted if w in by_id][limit:]
    else:
        selected = ms[:limit]
        dropped = [m["id"] for m in ms[limit:]]
    return selected, dropped, bad


def _declared_ablation_tags(card, methods) -> dict:
    """候选里显式写 `ablates: <method id>` 的映射 {method_id: candidate_id}。

    为什么需要：`<champion>-no-<method>` 是**隐式**命名约定，而真实卡的候选
    常按自己的习惯命名（`vec4-no-fusion.single_pass` 而不是
    `vec4-single-pass-triton-no-fusion.single_pass`）⇒ 消融件跑过了、
    账本里有数，ablate 仍报 all_missing（实测 op-silu-mul）。
    显式声明比改历史账本干净。
    """
    out = {}
    try:
        from _loader import sibling
        cands = sibling("card").load_candidates(card)
    except Exception:                                  # noqa: BLE001
        return out
    wanted = {_method_id(m) for m in (methods or [])}
    for c in (cands or {}).get("candidates") or []:
        if not isinstance(c, dict) or str(c.get("status") or "") == "refuted":
            continue
        mid = str(c.get("ablates") or "").strip()
        if mid and mid in wanted:
            out.setdefault(mid, str(c.get("id") or ""))
    return out


def classify_ablations(champion_tag: str, selected, records, card=None) -> tuple:
    """把选中的改动分成 (可测, 缺件)。

    可测：账本里存在消融件记录且有 cand_ms/mad（数值齐全）。
          消融件标签 = 候选显式 `ablates` 声明的那个，否则 `<champion>-no-<method>`。
    缺件：记录不存在 / 数值不全。缺件 = **unknown，不是 0**，也**不是 spec 写错**。
    """
    recs = _records_map(records)
    champ = recs.get(str(champion_tag)) or {}
    c_ms, c_mad = _num(champ, "cand_ms"), _num(champ, "mad")
    declared = _declared_ablation_tags(card, selected) if card is not None else {}
    measurable, missing = [], []
    for m in selected:
        mid = _method_id(m)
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
            missing.append({"id": mid, "tag": tag, "change": mid, "reason": why,
                            "ablated_ms": _num(rec, "cand_ms") if rec else None,
                            "champion_ms": c_ms,
                            "attribution_ms": None, "attribution_pct": None,
                            "contributed": None, "state": "unverified_methods",
                            "note": "unknown（不记 0）：没有可用的消融件/数值"})
            continue
        measurable.append({"id": mid, "tag": tag, "record": rec})
    return measurable, missing


def build_spec_available(champion_tag: str, measurable, records,
                         baseline: str | None = None) -> dict:
    """只为**可测的**改动生成 spec（缺件不写进 spec —— 那是 SpecError 的来源）。

    `numerically_valid` 与 spec 其它字段的语义完全沿用 `build_spec`；
    这里只是先过滤掉缺件项，判据没有第二份。
    """
    recs = _records_map(records)
    tags = {m["tag"] for m in measurable}
    spec = build_spec(champion_tag,
                      [{"id": m["id"], "tag": m.get("tag")} for m in measurable],
                      {k: v for k, v in recs.items()},
                      baseline_tag=baseline)
    spec["ablations"] = [a for a in spec["ablations"] if a["tag"] in tags]
    return spec


def retry_reason_problems(cands, tags) -> list:
    """重试之前失败的方法必须写清「这次为什么不一样」（§10.5 retry_reason 的消融侧）。

    判据：消融 tag 若在 refuted/stalled 里出现过，对应候选必须带 retry_reason。
    """
    retried = {}
    for section in ("refuted", "stalled"):
        for r in (cands or {}).get(section) or []:
            if isinstance(r, dict) and r.get("id"):
                retried[str(r["id"])] = section
    probs = []
    for c in (cands or {}).get("candidates") or []:
        if not isinstance(c, dict):
            continue
        cid = str(c.get("id") or "")
        if cid not in tags:
            continue
        if cid in retried and not str(c.get("retry_reason") or "").strip():
            probs.append("消融项 %s 之前失败过（在 %s 里），重试必须写 `retry_reason`："
                         "这次为什么不一样" % (cid, retried[cid]))
    return probs


def attribute_with_none(card, champion_tag: str, changes=None, limit: int = TOP_N,
                        baseline: str | None = None) -> dict:
    """冠军 top-2 归因：能测的交给 scripts/tools/ablate.py，缺件 → attribution=None。

    返回 report dict：
      {ok, champion, champion_ms, baseline, changes:[...], measurable_n,
       missing_n, sum_share, attribution_evidence, status, why}
    每个 change 条目都带 `attribution_ms` / `attribution_pct` / `contributed` /
    `state`；缺件条目这些值**全是 None**（unknown），并带 `note` 说明。
    """
    card = Path(card)
    recs = read_records(card)
    champ = recs.get(str(champion_tag))
    if champ is None:
        return {"ok": False, "status": "no_champion",
                "reason": "冠军 tag %r 没有 run 记录 —— 先 loop.py run 再消融" % champion_tag,
                "champion": champion_tag, "changes": []}
    methods = load_methods(card)
    if not methods:
        return {"ok": False, "status": "no_methods",
                "reason": "candidates.yaml 没有 `methods:` 段 —— 没有可归因的改动清单",
                "champion": champion_tag, "changes": []}
    selected, dropped, bad = pick_changes(methods, changes, limit=limit)
    if bad:
        return {"ok": False, "status": "unknown_change",
                "reason": "改动名 %s 不在 methods 里（可选：%s）"
                       % (", ".join(bad), ", ".join(m["id"] for m in methods)),
                "champion": champion_tag, "changes": []}
    measurable, missing = classify_ablations(champion_tag, selected, recs, card=card)
    c_ms = _num(champ, "cand_ms")
    changes_out = []
    script_rep = None
    if measurable:
        spec = build_spec_available(champion_tag, measurable, recs, baseline=baseline)
        import subprocess
        import sys
        import tempfile
        import yaml
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False,
                                         encoding="utf-8") as f:
            yaml.safe_dump(spec, f, allow_unicode=True, sort_keys=False)
            spec_path = f.name
        try:
            cp = subprocess.run(
                [sys.executable, "-I", str(_repo_root(card) / "scripts" / "tools/ablate.py"),
                 "--card", str(card), "--spec", spec_path, "--json"],
                capture_output=True, text=True, timeout=180)
            if cp.returncode not in (0, 1):
                err = ((cp.stdout or "") + (cp.stderr or "")).strip().splitlines()[-3:]
                return {"ok": False, "status": "ablate_error",
                        "reason": "scripts/tools/ablate.py rc=%d：%s" % (cp.returncode, " / ".join(err)),
                        "champion": champion_tag, "changes": []}
            try:
                script_rep = json.loads((cp.stdout or "").strip())
            except json.JSONDecodeError:
                script_rep = None
        finally:
            try:
                import os
                os.unlink(spec_path)
            except OSError:
                pass
    # 合并：可测项取 scripts/tools/ablate.py 的 delta_ms（attribution = ablated - champion），
    # 缺件项 attribution=None。**不复制判据**：delta/significant 都来自脚本。
    items = {}
    if script_rep:
        for it in script_rep.get("items") or []:
            items[str(it.get("tag"))] = it
        for it in script_rep.get("side_lines") or []:
            items.setdefault(str(it.get("tag")), it)
    for m in measurable:
        it = items.get(m["tag"])
        ab_ms = _num(m["record"], "cand_ms")
        if it is None:
            changes_out.append({
                "id": m["id"], "tag": m["tag"], "champion_ms": c_ms,
                "ablated_ms": ab_ms,
                "attribution_ms": (ab_ms - c_ms) if (ab_ms is not None and c_ms is not None)
                                  else None,
                "attribution_pct": None, "contributed": None,
                "state": "unverified_methods",
                "note": "可测但 scripts/tools/ablate.py 没有给出归因（见 status）"})
            continue
        delta = it.get("delta_ms")
        changes_out.append({
            "id": m["id"], "tag": m["tag"],
            "champion_ms": c_ms, "ablated_ms": it.get("ms"),
            "attribution_ms": delta,
            "attribution_pct": (delta / c_ms * 100.0) if (delta is not None and c_ms) else None,
            "contributed": (True if (it.get("significant") and it.get("claimable")
                                     and delta is not None and delta > 0)
                            else False if (it.get("significant") and it.get("claimable")
                                           and delta is not None and delta <= 0)
                            else None),
            "significant": bool(it.get("significant")),
            "claimable": bool(it.get("claimable")),
            "share": it.get("attribution_share"),
            "state": ("ok" if it.get("claimable") else "unverified_methods"),
            "note": it.get("not_claimable_reason") or
                    ("去掉后变慢 ⇒ 这项有正贡献" if (delta or 0) > 0 else ""),
        })
    for m in missing:
        m["champion_ms"] = c_ms
        changes_out.append(m)
    status = ("ok" if (measurable and not missing and script_rep
                       and script_rep.get("status") == "ok")
              else "partial" if measurable else "all_missing")
    why = ""
    if status == "all_missing":
        why = ("%d 个改动全部没有消融件 ⇒ attribution 全为 None（unknown），"
               "不记 0、不算失败；要归因就先跑 `loop.py run <champion>-no-<method>`"
               % len(missing))
    elif status == "partial":
        why = ("%d 个改动有归因、%d 个缺消融件（记 None）；"
               "脚本 status=%s" % (len(measurable), len(missing),
                                  (script_rep or {}).get("status")))
    return {
        "ok": True, "status": status, "reason": why,
        "champion": champion_tag, "champion_ms": c_ms,
        "baseline": (script_rep or {}).get("baseline") or baseline,
        "gain_ms": (script_rep or {}).get("gain_ms"),
        "changes": changes_out, "dropped": dropped,
        "measurable_n": len(measurable), "missing_n": len(missing),
        "sum_share": (script_rep or {}).get("sum_share"),
        "script_status": (script_rep or {}).get("status"),
        "attribution_evidence": ("scripts/tools/ablate.py（3×MAD，单一判据实现）"
                                 if script_rep else "无（缺件项 attribution=None）"),
    }


def append_ablate(card, rec) -> Path:
    d = Path(card) / "runs" / "ablate"
    d.mkdir(parents=True, exist_ok=True)
    p = d / (time.strftime("%Y%m%d") + ".jsonl")
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return p


def cmd_ablate(a) -> int:
    """`loop.py -C <卡> ablate --champion <tag> [--changes a,b] [--baseline tag]`。

    **只编排，不判定**：归因数字一律来自 `scripts/tools/ablate.py`（单一判据实现），
    本函数负责「挑 top-2 改动 → 生成 spec → 子进程跑脚本 → 合并缺件 → 落 runs/ablate」。
    """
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
    rep = attribute_with_none(card, champion, changes=changes, limit=limit,
                              baseline=getattr(a, "baseline", None))
    # retry_reason 门：重试失败过的消融项必须说清为什么不一样
    probs = []
    try:
        from _loader import sibling
        cands = sibling("card").load_candidates(card)
        probs = retry_reason_problems(cands, [c["tag"] for c in rep.get("changes") or []])
    except Exception:                              # noqa: BLE001
        probs = []
    if probs:
        print("⚠ " + "；".join(probs))
    json_out = bool(getattr(a, "json_out", False) or getattr(a, "json", False))
    if rep.get("ok"):
        rec = dict(rep, ts=time.strftime("%Y-%m-%dT%H:%M:%S"), card=card.name)
        path = append_ablate(card, rec)
        rep["path"] = str(path)
        # ★ 反馈闭环（ABLATION-DIAG）：告诉下一轮「这轮归因到底测到了什么」。
        # 下游 `selfdev.derive_ablation_evidence` / `plan.ablate_state` 只认
        # `champion` + `measurable_n`，所以在**落盘记录里**保证这两个字段一定有。
        rep["measurable_n"] = int(rec.get("measurable_n") or 0)
        rep["missing_n"] = int(rec.get("missing_n") or 0)
    if json_out:
        emit = getattr(sys.modules.get("__main__"), "_json_line", None)
        payload = {"ok": bool(rep.get("ok")), "action": "ablate",
                   "champion": rep.get("champion"),
                   "status": rep.get("status"),
                   "changes": rep.get("changes"),
                   "measurable_n": rep.get("measurable_n"),
                   "missing_n": rep.get("missing_n"),
                   "reason": rep.get("reason")}
        line = json.dumps(payload, ensure_ascii=False, default=str)
        (emit or print)(line)
        return 0 if rep.get("ok") else 2
    if not rep.get("ok"):
        print("拒绝消融：%s" % rep.get("reason"))
        return 2
    print("冠军 %s  %.5f ms（基线 %s）" % (rep["champion"], rep["champion_ms"] or 0,
                                          rep.get("baseline") or "?"))
    print("%-16s %-26s %10s %10s %8s  %s"
          % ("改动", "消融 tag", "ablated", "attribution", "share", "判定"))
    for c in rep["changes"]:
        attr = c.get("attribution_ms")
        print("%-16s %-26s %10s %10s %8s  %s"
              % (c["id"], c["tag"],
                 ("%.5f" % c["ablated_ms"]) if c.get("ablated_ms") is not None else "None",
                 ("%+.5f" % attr) if attr is not None else "None",
                 ("%.3f" % c["share"]) if c.get("share") is not None else "-",
                 ("contributed=" + str(c.get("contributed"))
                  + "（" + str(c.get("state")) + "）")))
        if c.get("attribution_ms") is None:
            print("  └ attribution=None：%s" % (c.get("note") or c.get("reason")))
    print("\nstatus %s —— %s" % (rep["status"], rep.get("reason") or ""))
    print("证据：%s" % rep.get("attribution_evidence"))
    print("记录：%s" % rep.get("path"))
    return 0


__all__ = [
    "read_records", "latest_record", "load_methods", "normalize_methods",
    "preflight_ablate", "ablate_prompt", "ablation_tags", "build_spec",
    "ablate_variants", "pick_changes", "classify_ablations",
    "build_spec_available", "attribute_with_none", "retry_reason_problems",
    "append_ablate", "cmd_ablate", "TOP_N",
]
