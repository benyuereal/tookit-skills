#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""五类基础写回 step：账本 / receipts / 沉淀 / 知识 / roofline。

—— persist 分包（P3.4，行为零变化；门面 `engine/persist.py`）。
本文件由 `Plugins/ops/engine/persist.py` 机械搬出：函数体逐字节不变，
只新增 import；跨模块依赖用包内相对导入（加载方式见门面 `_load_package`）。
"""
from __future__ import annotations

import json
from pathlib import Path

from .io import (
    KNOWLEDGE_REL, LOOP_REL, PersistError,
    RECEIPTS_REL, _is_newer, _load_json,
    _loads_json, _read_bytes, _read_text,
    _write_bytes, record_key,
)

# ── 常量（原 persist.py 行 473-500，逐字节搬移）
# ─────────────────── 沉淀回写（2026-12-05）：闭环的最后一段
#
# ## 断点
#
# `_step_knowledge` 只回写 `knowledge/best_known.json` **一个文件**（见本文件
# 顶部回写表第 3 行）。而 agent 的机制沉淀落在别处：
#   · `kernels/COMPILE-FAQ.md` —— ISA 语义 / 编译坑（attempt-52 的
#     「mmac 算的是 C = A @ Bᵀ、B 不需转置」本该写这里）
#   · `knowledge/` 下其它 md —— 资源约束、已证伪假设
# 这些**不在白名单里**，persist 结束就随 attempt 目录一起沉没。
# 实测 attempt-52：`written.knowledge = false`，副本与主仓库的 COMPILE-FAQ
# md5 相同（都没被更新过），brief 的 md5 不同（brief 由 _step_brief 重新生成）。
#
# ## 铁律：只回写「本轮新增/改动」的文档，不许整目录覆盖
#
# 覆盖式回写会把手工维护的内容冲掉（brief 就是引擎生成 + 人工段落混排的）。
# 判据三条：
#   ① 只认文档类后缀（.md/.txt）—— .hip/.cpp/.so 是交付物，不回写
#   ② 只回写 attempt 里**比仓库新**的文件（mtime 比较）
#   ③ 同名但内容不同且 attempt 更旧 ⇒ 跳过并记 skipped，不覆盖
#
# ## 为什么不用「整目录 diff 合并」
#
# 文档是人工可读文本，机器合并会破坏结构。宁可少回写，不可回写坏。
#: 沉淀回写的目录（相对卡根）。
SEDIMENT_DIRS = ("knowledge", "kernels")
#: 只认这些后缀 —— 实现源码与编译产物不是沉淀。
SEDIMENT_SUFFIXES = (".md", ".txt")


def _step_ledger(ctx: dict) -> dict:
    """账本：`.artifacts/*/<卡>_*/runs/loop/*.jsonl` + 卡内镜像 → 仓库卡，合并去重。"""
    tgt_dir = ctx["card_dir"] / LOOP_REL
    sources = []
    for d in ctx["artifact_dirs"]:
        sources.extend(sorted(p for p in (d / LOOP_REL).glob("*.jsonl") if p.is_file()))
    mirror_dir = ctx["attempt_card"] / LOOP_REL
    if mirror_dir.is_dir():
        sources.extend(sorted(p for p in mirror_dir.glob("*.jsonl") if p.is_file()))

    if not sources:
        ctx["skipped"].append({
            "what": "ledger",
            "reason": "attempt 内没有账本（.artifacts/*/<卡>_*/runs/loop 与 <卡>/runs/loop 都为空）"})
        return {"status": "absent", "added": 0, "added_keys": [], "files": [],
                "records_after": None}

    grouped = {}   # 目标文件名 -> [(源路径, 行号, 原始行, 解析后的记录)]
    seen_src = set()
    for f in sources:
        key_path = str(f)
        if key_path in seen_src:        # 同一文件被两个来源列到（防御）
            continue
        seen_src.add(key_path)
        for i, raw in enumerate(_read_text(f, "账本").splitlines(), 1):
            if not raw.strip():
                continue
            rec = _loads_json(raw, "账本记录 %s:%d" % (f, i))
            if not isinstance(rec, dict):
                raise PersistError("账本记录不是 JSON 对象（%s:%d）" % (f, i))
            grouped.setdefault(f.name, []).append((f, i, raw, rec))

    files_report = []
    added_total = 0
    duplicate_total = 0
    added_keys = []
    for name in sorted(grouped):
        tgt = tgt_dir / name
        existing_text = ""
        existing_lines = []
        if tgt.is_file():
            existing_text = _read_text(tgt, "仓库账本")
            existing_lines = existing_text.splitlines()

        seen = set()
        bad_existing = 0
        for raw in existing_lines:
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                bad_existing += 1
                continue
            if isinstance(rec, dict):
                seen.add(record_key(rec))
        if bad_existing:
            ctx["warnings"].append(
                "仓库账本 %s 有 %d 行不是合法 JSON（原文保留，无法参与去重）"
                % (tgt, bad_existing))

        before = len([ln for ln in existing_lines if ln.strip()])
        new_lines = []
        for _f, _i, raw, rec in grouped[name]:
            k = record_key(rec)
            if k in seen:
                duplicate_total += 1
                continue
            seen.add(k)
            new_lines.append(raw)
            added_keys.append(k)
        added = len(new_lines)
        if added and not ctx["dry_run"]:
            prefix = existing_text
            if prefix and not prefix.endswith("\n"):
                prefix += "\n"
            _write_bytes(tgt, (prefix + "\n".join(new_lines) + "\n").encode("utf-8"))
        added_total += added
        files_report.append({"file": name, "before": before,
                             "added": added, "after": before + added})

    if duplicate_total:
        ctx["skipped"].append({
            "what": "ledger",
            "reason": "%d 行记录因去重键命中被跳过（ts+tag+impl_sha256/cand_ms；"
                   "含 .artifacts 主位置与卡内镜像的重复行）" % duplicate_total})

    # 写回后（或 dry-run 下假设写回后）账本总行数：读回验证要用
    records_after = 0
    reported = {x["file"] for x in files_report}
    if tgt_dir.is_dir():
        for p in sorted(tgt_dir.glob("*.jsonl")):
            if p.name in reported:
                continue
            try:
                records_after += len([ln for ln in _read_text(p, "仓库账本").splitlines()
                                      if ln.strip()])
            except PersistError:
                raise
    records_after += sum(x["after"] for x in files_report)

    if added_total:
        status = "would-write" if ctx["dry_run"] else "written"
    else:
        status = "no-op"
    return {"status": status, "added": added_total, "added_keys": added_keys,
            "files": files_report, "records_after": records_after}


def _step_receipts(ctx: dict) -> dict:
    """receipts：按文件名复制，同名同内容即跳过；同名不同内容显式失败。"""
    src_dir = ctx["attempt_card"] / RECEIPTS_REL
    tgt_dir = ctx["card_dir"] / RECEIPTS_REL
    src_files = sorted(p for p in src_dir.glob("*.json") if p.is_file()) \
        if src_dir.is_dir() else []
    existing = {p.name for p in tgt_dir.glob("*.json") if p.is_file()} \
        if tgt_dir.is_dir() else set()

    if not src_files:
        ctx["skipped"].append({
            "what": "receipts",
            "reason": "attempt 内没有收据（<卡>/runs/receipts/*.json 不存在）"})
        return {"status": "absent", "added": [], "skipped": [], "total": len(existing)}

    card_name = ctx["card_name"]
    added, skipped_names = [], []
    for f in src_files:
        data = _read_bytes(f, "收据")
        doc = _loads_json(data, "收据 %s" % f)
        if not isinstance(doc, dict):
            raise PersistError("收据不是 JSON 对象：%s" % f)
        got_card = doc.get("card")
        if got_card is not None and got_card != card_name:
            raise PersistError("收据 %s 的 card=%r 与目标卡 %r 不符"
                               % (f.name, got_card, card_name))
        tgt = tgt_dir / f.name
        if tgt.is_file():
            if _read_bytes(tgt, "仓库收据") != data:
                raise PersistError(
                    "收据同名不同内容：%s（仓库已存在且内容不同，拒绝静默覆盖）" % tgt)
            skipped_names.append(f.name)
            continue
        if not ctx["dry_run"]:
            _write_bytes(tgt, data)
        added.append(f.name)

    if skipped_names:
        ctx["skipped"].append({
            "what": "receipts",
            "reason": "%d 张收据已存在（按文件名去重）：%s"
                   % (len(skipped_names), ", ".join(skipped_names))})
    if added:
        status = "would-write" if ctx["dry_run"] else "written"
    else:
        status = "no-op"
    return {"status": status, "added": added, "skipped": skipped_names,
            "total": len(existing | set(added))}


def _step_sediment(ctx: dict) -> dict:
    """把 attempt 里新增/更新的机制沉淀文档回写仓库卡。

    返回 {"status", "wrote": [相对路径...], "skipped": [...]}。
    """
    src_card = ctx["attempt_card"]
    tgt_card = ctx["card_dir"]
    wrote, skipped = [], []

    for d in SEDIMENT_DIRS:
        sbase = src_card / d
        tbase = tgt_card / d
        if not sbase.is_dir():
            continue
        for src in sorted(sbase.rglob("*")):
            try:
                if not src.is_file():
                    continue
            except OSError:
                continue
            if src.suffix.lower() not in SEDIMENT_SUFFIXES:
                continue                      # .hip/.cpp/.so 是交付物
            rel = src.relative_to(src_card)
            tgt = tgt_card / rel
            try:
                s_bytes = src.read_bytes()
                s_mtime = src.stat().st_mtime
            except OSError as e:
                skipped.append({"what": str(rel), "reason": "读 attempt 失败：%s" % e})
                continue
            if tgt.is_file():
                try:
                    t_bytes = tgt.read_bytes()
                    t_mtime = tgt.stat().st_mtime
                except OSError as e:
                    skipped.append({"what": str(rel), "reason": "读仓库失败：%s" % e})
                    continue
                if t_bytes == s_bytes:
                    continue                  # 一致，无需写
                if s_mtime <= t_mtime:
                    # attempt 更旧 ⇒ 仓库那份是后来改的，不许拿旧的盖它
                    skipped.append({
                        "what": str(rel),
                        "reason": "attempt 版本不晚于仓库（仓库那份更新，拒绝覆盖）"})
                    continue
            if ctx.get("dry_run"):
                wrote.append(str(rel))
                continue
            try:
                tgt.parent.mkdir(parents=True, exist_ok=True)
                _write_bytes(tgt, s_bytes)
                wrote.append(str(rel))
            except (OSError, PersistError) as e:
                skipped.append({"what": str(rel), "reason": "写仓库失败：%s" % e})

    for it in skipped:
        ctx["skipped"].append({"what": "sediment", "reason": "%s：%s"
                               % (it["what"], it["reason"])})
    return {"status": "ok" if wrote else "no-op",
            "wrote": wrote, "skipped": skipped,
            "count": len(wrote)}


def _step_knowledge(ctx: dict) -> dict:
    """knowledge：**只在 attempt 的 `updated` 严格更新时**才覆盖仓库那份。"""
    src = ctx["attempt_card"] / KNOWLEDGE_REL / "best_known.json"
    tgt = ctx["card_dir"] / KNOWLEDGE_REL / "best_known.json"
    if not src.is_file():
        ctx["skipped"].append({
            "what": "knowledge",
            "reason": "attempt 内没有 knowledge/best_known.json"})
        upd = None
        if tgt.is_file():
            try:
                upd = (_load_json(tgt, "仓库 knowledge") or {}).get("updated")
            except PersistError:
                upd = None
        return {"status": "absent", "wrote": False, "updated": upd}

    src_bytes = _read_bytes(src, "attempt knowledge")
    src_doc = _loads_json(src_bytes, "attempt knowledge（%s）" % src)
    if not isinstance(src_doc, dict):
        raise PersistError("knowledge/best_known.json 不是 JSON 对象：%s" % src)
    src_updated = src_doc.get("updated")

    tgt_bytes = None
    tgt_updated = None
    tgt_mtime = 0.0
    if tgt.is_file():
        tgt_bytes = _read_bytes(tgt, "仓库 knowledge")
        tgt_doc = _loads_json(tgt_bytes, "仓库 knowledge（%s）" % tgt)
        if not isinstance(tgt_doc, dict):
            raise PersistError("仓库 knowledge 不是 JSON 对象（拒绝覆盖）：%s" % tgt)
        tgt_updated = tgt_doc.get("updated")
        tgt_mtime = tgt.stat().st_mtime

    if tgt_bytes is not None and tgt_bytes == src_bytes:
        ctx["skipped"].append({
            "what": "knowledge",
            "reason": "与仓库内容一致（无需写）"})
        return {"status": "no-op", "wrote": False, "updated": tgt_updated or src_updated}

    if tgt_bytes is not None:
        newer = _is_newer(src_updated, tgt_updated, src.stat().st_mtime, tgt_mtime)
        if not newer:
            ctx["skipped"].append({
                "what": "knowledge",
                "reason": "attempt updated=%r 不晚于仓库 updated=%r（只在更新时写）"
                       % (src_updated, tgt_updated)})
            return {"status": "stale", "wrote": False,
                    "updated": tgt_updated or src_updated}

    if not ctx["dry_run"]:
        _write_bytes(tgt, src_bytes)
    return {"status": "would-write" if ctx["dry_run"] else "written",
            "wrote": True, "updated": src_updated}


def _step_roofline(ctx: dict) -> dict:
    """把账本最快成绩同步进 roofline.achieved_tf（修「判据永远 short」）。

    根因：perf_targets 分母读 roofline.achieved_tf，roofline 只在 derive 时写；
    derive 需要 roofline_inputs.measured_us，而该输入没有任何调用点 →
    账本里更快的成绩从未反映，gate 永远 short（真臂 attempt-28~43 同一句提示）。
    """
    import importlib.util as _ilu
    eng = Path(__file__).resolve().parents[1]
    try:
        spec = _ilu.spec_from_file_location("_persist_pt", str(eng / "perf_targets.py"))
        pt = _ilu.module_from_spec(spec)
        spec.loader.exec_module(pt)
        return pt.sync_achieved_from_ledger(ctx["card_dir"])
    except Exception as e:                               # noqa: BLE001
        ctx["warnings"].append("roofline 同步失败（不影响写回）：%s" % e)
        return {"status": "error", "reason": str(e)}
