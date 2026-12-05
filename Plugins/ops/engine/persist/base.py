#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""base 晋升 / ACCEPTED 变体记住 / promote_accepted（记录级晋升）。

—— persist 分包（P3.4，行为零变化；门面 `engine/persist.py`）。
本文件由 `Plugins/ops/engine/persist.py` 机械搬出：函数体逐字节不变，
只新增 import；跨模块依赖用包内相对导入（加载方式见门面 `_load_package`）。
"""
from __future__ import annotations

import json

from .io import (
    BASELINES_REL, COMMON_NAME, LOOP_REL,
    PersistError, VARIANTS_REL, _KEY_SEP,
    _is_newer, _load_json, _read_bytes,
    _read_text, _sha256, _tag_file,
    _write_bytes,
)
from .champion import _champion_pipeline, _find_champion_source, _persist_champion_variant


def _base_history_entry(ctx: dict, base_doc: dict, src_bytes: bytes) -> dict:
    ts = base_doc.get("ts")
    return {
        "ts": ts,
        "card": ctx["card_name"],
        "base": base_doc.get("base"),
        "ms": base_doc.get("ms"),
        "prev": base_doc.get("prev"),
        "source_tag": base_doc.get("source_tag"),
        "evidence_kind": base_doc.get("evidence_kind"),
        "attempt": ctx["attempt"].name,
        "source_sha256": _sha256(src_bytes),
        "persisted_at": ctx["persist_ts"],
        "source": "persist.py（attempt → 仓库卡写回）",
    }


def _history_key(entry: dict) -> str:
    """历史去重键：`ts + base + ms`（同一次晋升只留一行；缺 ts 时取空串）。"""
    return _KEY_SEP.join((str(entry.get("ts") or ""),
                          str(entry.get("base") or ""),
                          "ms=%r" % (entry.get("ms"),)))


def _step_base(ctx: dict) -> dict:
    """base：晋升基线 → `<卡>/baselines/base.json` + 追加 `baseline_history.jsonl`。

    **晋升成功时顺带做 B4 冠军变体源码持久化**（`_persist_champion_variant`）：
    冠军 tag 不在 `VARIANTS` 里时，下一轮 `ablate --champion <tag>` 会直接失败。
    """

    tgt = ctx["card_dir"] / BASELINES_REL / "base.json"
    hist = ctx["card_dir"] / BASELINES_REL / "baseline_history.jsonl"

    # 历史行数（无论有没有新 base，都要能读出来供读回验证）
    hist_entries = []
    hist_bad = 0
    hist_keys = set()
    if hist.is_file():
        for i, raw in enumerate(_read_text(hist, "baseline_history").splitlines(), 1):
            if not raw.strip():
                continue
            try:
                entry = json.loads(raw)
            except ValueError:
                hist_bad += 1
                continue
            if isinstance(entry, dict):
                hist_entries.append(entry)
                hist_keys.add(_history_key(entry))
    if hist_bad:
        ctx["warnings"].append(
            "baseline_history.jsonl 有 %d 行不是合法 JSON（原文保留）：%s"
            % (hist_bad, hist))

    candidates = []
    for d in ctx["artifact_dirs"]:
        p = d / LOOP_REL / "base.json"
        if p.is_file():
            doc = _load_json(p, "attempt base.json")
            if not isinstance(doc, dict):
                raise PersistError("attempt base.json 不是 JSON 对象：%s" % p)
            candidates.append((p, doc))
    if not candidates:
        ctx["skipped"].append({
            "what": "base",
            "reason": "attempt 内没有 .artifacts/*/<卡>_*/runs/loop/base.json（本轮没晋升）"})
        tgt_doc = _load_json(tgt, "仓库 base.json") if tgt.is_file() else None
        return {"status": "absent", "wrote": False,
                "base": (tgt_doc or {}).get("base"),
                "ts": (tgt_doc or {}).get("ts"),
                "history_added": 0, "history_total": len(hist_entries)}

    src, src_doc = max(
        candidates,
        key=lambda x: (str(x[1].get("ts") or ""), x[0].stat().st_mtime))
    src_bytes = _read_bytes(src, "attempt base.json")
    tgt_doc = _load_json(tgt, "仓库 base.json") if tgt.is_file() else None
    tgt_bytes = _read_bytes(tgt, "仓库 base.json") if tgt.is_file() else None

    if tgt_bytes is not None and tgt_bytes == src_bytes:
        return {"status": "no-op", "wrote": False,
                "base": (tgt_doc or {}).get("base"), "ts": (tgt_doc or {}).get("ts"),
                "history_added": 0, "history_total": len(hist_entries)}

    if tgt_bytes is not None:
        newer = _is_newer(src_doc.get("ts"), (tgt_doc or {}).get("ts"),
                          src.stat().st_mtime, tgt.stat().st_mtime)
        if not newer:
            ctx["skipped"].append({
                "what": "base",
                "reason": "仓库 base.json ts=%r 不早于 attempt ts=%r（不倒退）"
                       % ((tgt_doc or {}).get("ts"), src_doc.get("ts"))})
            return {"status": "repo-newer", "wrote": False,
                    "base": (tgt_doc or {}).get("base"),
                    "ts": (tgt_doc or {}).get("ts"),
                    "history_added": 0, "history_total": len(hist_entries)}

    if not ctx["dry_run"]:
        _write_bytes(tgt, src_bytes)

    entry = _base_history_entry(ctx, src_doc, src_bytes)
    hkey = _history_key(entry)
    appended = 0
    if hkey not in hist_keys:
        if not ctx["dry_run"]:
            prefix = ""
            if hist.is_file():
                prefix = _read_text(hist, "baseline_history")
                if prefix and not prefix.endswith("\n"):
                    prefix += "\n"
            _write_bytes(hist, (prefix + json.dumps(entry, ensure_ascii=False) + "\n")
                         .encode("utf-8"))
        appended = 1
    else:
        ctx["skipped"].append({
            "what": "baseline_history",
            "reason": "同一晋升（ts=%r base=%r）已在历史里" % (entry.get("ts"), entry.get("base"))})

    # B4：晋升成功 → 冠军变体源码持久化（找不到源码只 skipped，base 写回照旧成功）
    champion = _persist_champion_variant(ctx, src_doc)

    return {"status": "would-write" if ctx["dry_run"] else "written",
            "wrote": True, "base": src_doc.get("base"), "ts": src_doc.get("ts"),
            "history_added": appended,
            "history_total": len(hist_entries) + appended,
            "champion": champion}


def _attempt_ledger_records(ctx: dict) -> list:
    """读 attempt 的账本记录（`.artifacts/*/<卡>_*/runs/loop` + 卡内镜像），去重。"""
    out, seen = [], set()
    sources = []
    for d in ctx.get("artifact_dirs") or []:
        try:
            sources.extend(sorted(p for p in (d / LOOP_REL).glob("*.jsonl") if p.is_file()))
        except OSError:
            continue
    mirror = ctx["attempt_card"] / LOOP_REL
    if mirror.is_dir():
        try:
            sources.extend(sorted(p for p in mirror.glob("*.jsonl") if p.is_file()))
        except OSError:
            pass
    for f in sources:
        try:
            text = _read_text(f, "attempt 账本")
        except (OSError, PersistError):
            continue
        for raw in text.splitlines():
            raw = raw.strip()
            if not raw.startswith("{"):
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            key = (str(rec.get("tag")), str(rec.get("ts")), rec.get("cand_ms"))
            if key in seen:
                continue
            seen.add(key)
            out.append(rec)
    return out


def _card_has_variant(ctx: dict, tag: str) -> bool:
    """仓库卡 `_common.py` 里是否已经注册了这个变体（幂等快判，读文本不执行）。"""
    p = ctx["card_dir"] / COMMON_NAME
    try:
        return p.is_file() and ('"%s"' % tag) in p.read_text(encoding="utf-8")
    except OSError:
        return False


def _repo_variant_sha(ctx: dict, tag: str):
    """仓库卡 `variants/<tag>.json` 里记录的 sha256（没有返回 None）。"""
    p = ctx["card_dir"] / VARIANTS_REL / (_tag_file(tag) + ".json")
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return str(d.get("sha256") or "") or None
    except (OSError, ValueError):
        return None


def _attempt_impl_sha(ctx: dict, tag: str, ms=None):
    """attempt 里该变体**被测量源码**的 sha256（找不到返回 None）。"""
    found = _find_champion_source(ctx, tag, ms)
    return (found or {}).get("sha256")


def _step_accepted_variants(ctx: dict) -> dict:
    """把**非冠军但已被判 ACCEPTED** 的实现也持久化（源码 + 注册 + 候选条目）。

    ## 为什么（真臂 attempt-22 实测，2026-12-05）

    `impl-kpack` 实测 pub-2048 **0.15712 ms（-4.1%）**、精度 OK、`significant=true`。
    它当时被判 `ACCEPTED_VS_TASK_BASELINE`（后又因降级 bug 被降级），
    **既没当上 base、也没被 persist 记住** —— 实现只留在 attempt 卡里，
    下一轮 persist 后丢失，只能重写（实测下一轮确实重写了）。
    冠军管线只处理 base；这里把「测出来确实快、但没当上 base」的实现也保住，
    让证据与代码都不随 attempt 目录消失。

    选材：本轮账本里 decision 以 `ACCEPTED` 开头、且仓库卡尚未注册的变体；
    每个变体取**最新一条**记录的 ms/ts；最多 5 个（避免一次写回爆炸）。
    """
    recs = _attempt_ledger_records(ctx)
    newest = {}
    for r in recs:
        dec = str(r.get("decision") or "")
        tag = str(r.get("tag") or "").strip()
        if not dec.startswith("ACCEPTED") or not tag:
            continue
        ms = r.get("cand_ms")
        if not isinstance(ms, (int, float)):
            continue
        prev = newest.get(tag)
        if prev is None or str(r.get("ts") or "") > str(prev.get("ts") or ""):
            newest[tag] = r
    if not newest:
        return {"status": "no-op", "variants": {}}
    # ★ 2026-12-05（attempt-24 缺口）：只按「有没有注册」判断会漏掉
    #   **同一变体被改进**的情况 —— attempt-24 里 agent 把 impl-kpack 又改了
    #   （记录 sha=ec20b3…），仓库里是 attempt-22 版（eae89a…），但名字已注册 →
    #   跳过 → 被测量的新版本没写回（只能手工恢复）。
    #   现在按 **sha 是否变化**判断：找不到源码的先跳过（管线自己会 skipped）。
    # ★ 2026-12-05 attempt-25 事故：attempt 里 agent 又改了 impl-kpack.py
    #   （新 sha f6c658…）但**本轮没有测它**；原逻辑按「sha 不同就写回」把仓库
    #   冠军实现覆盖成未测量版本（base 记录仍是 ec20b3…）→ 文件与证据不一致。
    #   判据收紧：只有当**某个 ACCEPTED 记录的 five_tuple/code impl_sha256
    #   正好等于该源码 sha**（= 这份代码真的被测量过）才允许写回。
    _base_tag = _current_base_tag(ctx)
    measured = {}
    for r in recs:
        dec = str(r.get("decision") or "")
        if not dec.startswith("ACCEPTED"):
            continue
        sha = ((r.get("five_tuple") or {}).get("impl_sha256")
               or (r.get("code") or {}).get("impl_sha256"))
        if not sha:
            continue
        ok, _w = _record_certifiable(r)
        if not ok:
            continue
        measured[str(sha)] = r
    ordered = sorted(newest.items(),
                     key=lambda x: float(x[1].get("cand_ms") or 9e9))
    todo = []
    for tag, r in ordered[:15]:
        src_sha = _attempt_impl_sha(ctx, tag, r.get("cand_ms"))
        if not src_sha:
            continue
        if _repo_variant_sha(ctx, tag) == src_sha:
            continue
        if _base_tag and tag == _base_tag:
            # 冠军的实现只能由 promote_accepted（带"更好记录"证据）更新；
            # 这里见过未晋升的新版本就直接写文件 → 文件与 base.record_sha 不一致
            # （attempt-25/28 各踩一次）。
            ctx["skipped"].append({
                "what": "accepted_variant",
                "reason": "%s 是当前冠军基线：未晋升的版本不写回（等 promote_accepted）"
                          % tag})
            continue
        if src_sha not in measured:
            ctx["skipped"].append({
                "what": "accepted_variant",
                "reason": "%s 的 attempt 源码 sha=%s… 没有被测过的记录（不写回，防覆盖已认证实现）"
                          % (tag, str(src_sha)[:12])})
            continue
        todo.append((tag, r, src_sha))
    done = {}
    for tag, r, src_sha in todo[:10]:
        base_doc = {"base": tag, "ms": r.get("cand_ms"),
                    "ts": r.get("ts"), "source_tag": tag}
        try:
            res = _champion_pipeline(ctx, tag, base_doc,
                                     candidate_purpose="performance")
        except Exception as e:                            # noqa: BLE001
            ctx["warnings"].append(
                "accepted_variants: %s 持久化失败（不影响整轮）：%s" % (tag, e))
            done[tag] = {"status": "error", "reason": str(e)}
            continue
        done[tag] = {"status": res.get("status"), "ms": res.get("ms"),
                     "impl_path": res.get("impl_path"),
                     "how": res.get("how"),
                     "source_sha": src_sha,
                     "sha_matches_ledger": res.get("sha_matches_ledger")}
    wrote = any(v.get("status") in ("written", "would-write")
                for v in done.values())
    return {"status": "written" if wrote else "no-op", "variants": done}


def _rec_shape_name(rec: dict) -> str:
    """记录的形状名（`shape._name` / `shape` 字符串；没有返回空）。"""
    sh = (rec or {}).get("shape")
    if isinstance(sh, dict):
        return str(sh.get("_name") or sh.get("name") or "")
    return str(sh or "")


def _current_base_tag(ctx: dict) -> str:
    """仓库当前冠军基线 tag（`baselines/base.json::base`；没有返回空）。"""
    p = ctx["card_dir"] / BASELINES_REL / "base.json"
    try:
        return str((json.loads(p.read_text(encoding="utf-8")) or {}).get("base") or "")
    except (OSError, ValueError):
        return ""


def _record_certifiable(rec: dict) -> tuple:
    """记录级审计（与 `loop.claim_gate` 同判据，单一概念两处实现需同步）。

    注意：这里**不含交付性能门**（`perf_targets.gate`）。交付门回答
    「这一轮能不能交差」；基晋升回答「这个实现是否已被可信地测快」。
    两者混用会让单点 -4% 的改进永远晋升不了（真臂 attempt-24 实测：
    impl-kpack 记录级五项全过，但交付门 short → promote_base 不写 base.json）。
    """
    # 与 `loop._record_caliber` 同口径归一：adapter 写法不统一（有的把设备放
    # caliber.device，多数放 env_fingerprint），不归一会把合规记录误杀 ——
    # 实测 attempt-24 的 impl-kpack 记录 caliber.device=unstated 但 env.gfx 有值。
    cal = dict(rec.get("caliber") or {})
    env = rec.get("env") or {}
    if cal.get("device") in (None, "", "unstated"):
        dev = env.get("gfx") or env.get("device")
        if dev and dev != "cpu":
            cal["device"] = dev
    if cal.get("shape") in (None, "", "unstated"):
        sh = rec.get("shape")
        if isinstance(sh, dict) and sh:
            cal["shape"] = ",".join("%s=%s" % (k, sh[k]) for k in sorted(sh))
        elif sh:
            cal["shape"] = str(sh)
    keys = ("what", "alloc", "state", "shape", "device")
    if any(cal.get(k) in (None, "", "unstated") for k in keys):
        return False, "caliber_incomplete"
    if not rec.get("significant"):
        return False, "not_significant"
    if not rec.get("acc_ok"):
        return False, "accuracy_missing"
    if str(rec.get("evidence_kind") or "") not in ("independent_reference",
                                                   "vendor_library"):
        return False, "evidence_unverified"
    return True, ""


def _step_promote_accepted(ctx: dict) -> dict:
    """把本轮**记录级审计通过、且比仓库基线更快**的 ACCEPTED 实现晋升为仓库基线。

    ## 为什么（真臂 attempt-24 实测，2026-12-05 07:10）

    impl-kpack 实测 0.15744（-3.7% vs 基线 0.16272），`claim_gate` 五项全过，
    但 `run` 的 `promote_base` 因为交付性能门 short（整卡达成率 41.9%）没有写
    base.json → 下一轮仍以 impl-hip 为参照，**改进无法滚动**。
    交付门管「这一轮能否交差」；晋升管「这个实现是否已被可信地测快」——
    这里按后者（记录级审计）晋升，证据不足才拒绝。
    """
    recs = _attempt_ledger_records(ctx)
    base_p = ctx["card_dir"] / BASELINES_REL / "base.json"
    cur = {}
    try:
        if base_p.is_file():
            cur = json.loads(base_p.read_text(encoding="utf-8")) or {}
    except (OSError, ValueError):
        cur = {}
    cur_ms = cur.get("ms")
    cur_shape = str(cur.get("shape") or "")
    best = None
    for r in recs:
        tag = str(r.get("tag") or "").strip()
        dec = str(r.get("decision") or "")
        ms = r.get("cand_ms")
        if not tag or not dec.startswith("ACCEPTED") or not isinstance(ms, (int, float)):
            continue
        if dec == "ACCEPTED_VS_TASK_BASELINE":
            continue                    # 只赢题目基线的不晋升（防弱参照滚动）
        # ★ 同形状才比较：base.json 的 ms 属于 `shape` 那一档。
        #   跨形状比（pub-4096 的 0.26 对 pub-2048 的 0.157）永远不晋升/或必错。
        _rshape = _rec_shape_name(r)
        if cur_shape:
            if _rshape and _rshape != cur_shape:
                continue
        elif _rshape and _rshape != "pub-2048":
            continue                    # 历史 base.json 没记 shape → 只认主档 pub-2048
        ok, why = _record_certifiable(r)
        if not ok:
            continue
        if cur_ms is not None:
            try:
                if float(ms) >= float(cur_ms):
                    continue
            except (TypeError, ValueError):
                pass
        if best is None or float(ms) < float(best[1].get("cand_ms") or 9e9):
            best = (tag, r)
    if best is None:
        return {"status": "no-op", "reason": "没有记录级审计通过且快于当前基线的 ACCEPTED 记录"}
    tag, r = best
    doc = {"base": tag, "ms": float(r.get("cand_ms")),
           "shape": _rec_shape_name(r) or cur_shape or "pub-2048",
           "source_tag": tag, "evidence_kind": r.get("evidence_kind"),
           "prev": cur.get("base"),
           "ts": str(r.get("ts") or ""),
           "source": "persist:promote_accepted",
           "record_sha": (r.get("code") or {}).get("impl_sha256")}
    if ctx.get("dry_run"):
        return {"status": "would-write", "base": doc}
    base_p.parent.mkdir(parents=True, exist_ok=True)
    _write_bytes(base_p, (json.dumps(doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    hist = ctx["card_dir"] / BASELINES_REL / "baseline_history.jsonl"
    try:
        with hist.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**doc, "promoted_by": "persist"}, ensure_ascii=False) + "\n")
    except OSError as e:
        ctx["warnings"].append("baseline_history 追加失败：%s" % e)
    # 晋升的版本必须与被测量源码一致：写回实现 + variants（同 accepted_variants
    # 管线的语义，但这里由"更好记录"驱动，可以覆盖冠军）。
    impl = {"status": "skipped"}
    try:
        impl = _champion_pipeline(ctx, tag, doc, candidate_purpose="performance")
    except Exception as e:                            # noqa: BLE001
        ctx["warnings"].append("promote_accepted: 实现写回失败：%s" % e)
    return {"status": "written", "base": doc, "prev": cur.get("base"),
            "impl": {"status": impl.get("status"),
                     "impl_path": impl.get("impl_path"),
                     "sha256": impl.get("sha256"),
                     "sha_matches_ledger": impl.get("sha_matches_ledger")}}
