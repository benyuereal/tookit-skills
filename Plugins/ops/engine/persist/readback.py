#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""写回后读回验证（证据，不是写回）+ 期望值构造。

—— persist 分包（P3.4，行为零变化；门面 `engine/persist.py`）。
本文件由 `Plugins/ops/engine/persist.py` 机械搬出：函数体逐字节不变，
只新增 import；跨模块依赖用包内相对导入（加载方式见门面 `_load_package`）。
"""
from __future__ import annotations

import json
from pathlib import Path

from .io import (
    ADVANCE_REL, BASELINES_REL, COMMON_NAME,
    KNOWLEDGE_REL, LOOP_REL, PersistError,
    RECEIPTS_REL, VARIANTS_REL, _load_json,
    _read_bytes, _read_text, _sha256,
    _tag_file, record_key,
)
from .candidates import _overlay_updated_at, _ts_at_least
from .champion import _common_registration_state


def verify_readback(card_dir, *, expected) -> dict:
    """读回验证：**直接从仓库卡**读回账本 / receipts / knowledge / base / overlay。

    模拟「新 attempt 起跑时能不能读到上一轮的产物」：只读目标卡目录，不碰
    attempt。`expected` 是 `persist_attempt` 写回前算好的期望（也接受调用方
    自己给）：可含

    - `ledger_records`(int，至少这么多条)、`ledger_keys`(list，每条去重键都要在)
    - `receipts`(int，至少这么多张)、`receipt_names`(list)
    - `knowledge_updated`(str)、`base_ts`(str)、`history_records`(int)
    - `overlay_sha256`(str)

    返回 `{"ok": bool, "read": {...}, "missing": [...], "errors": [...]}`。
    `read` 是真实读到的内容摘要（JSON 可序列化），可直接落盘当证据。
    """
    card = Path(card_dir)
    expected = dict(expected or {})
    missing = []
    errors = []
    read = {"card": str(card), "ledger": {}, "receipts": {}, "knowledge": {},
            "base": {}, "baseline_history": {}, "overlay": {}, "champion": {}}
    if not card.is_dir():
        return {"ok": False, "read": read, "missing": [],
                "errors": ["卡目录不存在：%s" % card]}

    # ── 账本
    try:
        files = sorted(p for p in (card / LOOP_REL).glob("*.jsonl") if p.is_file())
        keys = []
        records = 0
        for p in files:
            for i, raw in enumerate(_read_text(p, "仓库账本").splitlines(), 1):
                if not raw.strip():
                    continue
                try:
                    rec = json.loads(raw)
                except ValueError:
                    errors.append("账本 %s:%d 不是合法 JSON" % (p.name, i))
                    continue
                if not isinstance(rec, dict):
                    errors.append("账本 %s:%d 不是 JSON 对象" % (p.name, i))
                    continue
                records += 1
                keys.append(record_key(rec))
        read["ledger"] = {"files": [p.name for p in files],
                          "records": records,
                          "keys": len(set(keys))}
        need = expected.get("ledger_records")
        if need is not None and records < int(need):
            missing.append("账本记录数 %d < 期望 %d" % (records, int(need)))
        key_set = set(keys)
        for k in expected.get("ledger_keys") or []:
            if k not in key_set:
                missing.append("账本去重键读不到：%s" % k)
    except PersistError as e:
        errors.append(str(e))

    # ── receipts
    try:
        rfiles = sorted(p for p in (card / RECEIPTS_REL).glob("*.json") if p.is_file())
        rnames = []
        for p in rfiles:
            try:
                doc = _load_json(p, "仓库收据")
            except PersistError as e:
                errors.append(str(e))
                continue
            # 与写回侧一致：receipts 以**文件名**为去重键
            _ = doc
            rnames.append(p.name)
        read["receipts"] = {"count": len(rnames), "names": sorted(rnames)}
        need = expected.get("receipts")
        if need is not None and len(rnames) < int(need):
            missing.append("收据数 %d < 期望 %d" % (len(rnames), int(need)))
        for name in expected.get("receipt_names") or []:
            if str(name) not in set(rnames):
                missing.append("收据读不到：%s" % name)
    except PersistError as e:
        errors.append(str(e))

    # ── knowledge
    kp = card / KNOWLEDGE_REL / "best_known.json"
    if kp.is_file():
        try:
            kdoc = _load_json(kp, "仓库 knowledge")
            read["knowledge"] = {"present": True, "updated": kdoc.get("updated")}
        except PersistError as e:
            errors.append(str(e))
            read["knowledge"] = {"present": False, "updated": None}
    else:
        read["knowledge"] = {"present": False, "updated": None}
    if expected.get("knowledge_updated") is not None:
        _act = read["knowledge"].get("updated")
        if not _ts_at_least(_act, expected["knowledge_updated"]):
            missing.append("knowledge.updated=%r ≠ 期望 %r"
                           % (_act, expected["knowledge_updated"]))

    # ── base + baseline_history
    bp = card / BASELINES_REL / "base.json"
    if bp.is_file():
        try:
            bdoc = _load_json(bp, "仓库 base.json")
            read["base"] = {"present": True, "base": bdoc.get("base"),
                            "ts": bdoc.get("ts")}
        except PersistError as e:
            errors.append(str(e))
            read["base"] = {"present": False, "base": None, "ts": None}
    else:
        read["base"] = {"present": False, "base": None, "ts": None}
    if expected.get("base_ts") is not None:
        _act = read["base"].get("ts")
        if not _ts_at_least(_act, expected["base_ts"]):
            missing.append("base.ts=%r 早于期望 %r"
                           % (_act, expected["base_ts"]))

    hp = card / BASELINES_REL / "baseline_history.jsonl"
    hist_n = 0
    if hp.is_file():
        try:
            for i, raw in enumerate(_read_text(hp, "baseline_history").splitlines(), 1):
                if not raw.strip():
                    continue
                try:
                    entry = json.loads(raw)
                except ValueError:
                    errors.append("baseline_history.jsonl:%d 不是合法 JSON" % i)
                    continue
                if isinstance(entry, dict):
                    hist_n += 1
        except PersistError as e:
            errors.append(str(e))
    read["baseline_history"] = {"records": hist_n}
    need = expected.get("history_records")
    if need is not None and hist_n < int(need):
        missing.append("baseline_history 行数 %d < 期望 %d" % (hist_n, int(need)))

    # ── overlay
    op = card / ADVANCE_REL / "overlay.yaml"
    if op.is_file():
        try:
            data = _read_bytes(op, "仓库 overlay")
            read["overlay"] = {"present": True, "sha256": _sha256(data),
                               "updated_at": _overlay_updated_at(op, required=False)}
        except PersistError as e:
            errors.append(str(e))
            read["overlay"] = {"present": False, "sha256": None, "updated_at": None}
    else:
        read["overlay"] = {"present": False, "sha256": None, "updated_at": None}
    if expected.get("overlay_sha256") is not None:
        if read["overlay"].get("sha256") != expected["overlay_sha256"]:
            missing.append("overlay sha256=%r ≠ 期望 %r"
                           % (read["overlay"].get("sha256"),
                              expected["overlay_sha256"]))

    # ── champion variant（B4：新 attempt 起跑时能不能 load 到冠军源码）
    champ = expected.get("champion") or {}
    if champ:
        tag = str(champ.get("tag") or "")
        impl_rel = str(champ.get("impl_path") or "")
        want_sha = champ.get("sha256")
        impl_p = (card / impl_rel) if impl_rel else None
        impl_present = bool(impl_p is not None and impl_p.is_file())
        got_sha = None
        if impl_present:
            try:
                got_sha = _sha256(_read_bytes(impl_p, "冠军变体源码"))
            except PersistError as e:
                errors.append(str(e))
        reg_path = (card / VARIANTS_REL / (_tag_file(tag) + ".json")) if tag else None
        registry = {"present": False}
        if reg_path is not None and reg_path.is_file():
            try:
                vdoc = _load_json(reg_path, "变体注册")
                registry = {"present": True, "tag": vdoc.get("tag"),
                            "impl_path": vdoc.get("impl_path"),
                            "sha256": vdoc.get("sha256")}
            except PersistError as e:
                errors.append(str(e))
        read["champion"] = {"tag": tag, "impl_path": impl_rel,
                            "impl": impl_present, "sha256": got_sha,
                            "registry": registry}
        if not impl_present:
            missing.append("冠军变体源码读不到：%s" % impl_rel)
        elif want_sha is not None and got_sha != want_sha:
            missing.append("冠军变体源码 %s 的 sha256=%r ≠ 期望 %r"
                           % (impl_rel, got_sha, want_sha))
        if not registry.get("present"):
            missing.append("变体注册文件读不到：variants/%s.json" % _tag_file(tag))
        elif want_sha is not None and registry.get("sha256") != want_sha:
            missing.append("变体注册 sha256=%r ≠ 源码 sha256=%r"
                           % (registry.get("sha256"), want_sha))
        if champ.get("registered"):
            cp = card / COMMON_NAME
            state = None
            if cp.is_file():
                try:
                    state = _common_registration_state(
                        _read_text(cp, "仓库卡 _common.py"), tag)
                except PersistError as e:
                    errors.append(str(e))
            read["champion"]["registered"] = bool(state and state.get("normal"))
            if not (state and state.get("normal")):
                missing.append("_common.py 里读不到变体 %r 的注册"
                               "（VARIANTS / loader / branch）" % tag)

    return {"ok": not errors and not missing, "read": read,
            "missing": missing, "errors": errors}


def _expected_from_detail(detail: dict) -> dict:
    """从各步结果算出「新 attempt 应该能读到」的期望（给 verify_readback 用）。"""
    exp = {}
    ledger = detail.get("ledger") or {}
    if ledger.get("status") not in (None, "absent", "error"):
        if ledger.get("records_after") is not None:
            exp["ledger_records"] = ledger["records_after"]
        added_keys = list(ledger.get("added_keys") or [])
        if added_keys:
            exp["ledger_keys"] = added_keys
    receipts = detail.get("receipts") or {}
    if receipts.get("status") not in (None, "absent", "error"):
        if receipts.get("total") is not None:
            exp["receipts"] = receipts["total"]
        if receipts.get("added"):
            exp["receipt_names"] = list(receipts["added"])
    knowledge = detail.get("knowledge") or {}
    if knowledge.get("updated"):
        exp["knowledge_updated"] = knowledge["updated"]
    base = detail.get("base") or {}
    if base.get("ts"):
        exp["base_ts"] = base["ts"]
    if base.get("history_total") is not None:
        exp["history_records"] = base["history_total"]
    overlay = detail.get("overlay") or {}
    if overlay.get("sha256"):
        exp["overlay_sha256"] = overlay["sha256"]
    # B4：冠军变体源码 + 注册文件（新 attempt 起跑时要能 load 到）
    champion = base.get("champion") or {}
    if champion.get("sha256") and champion.get("status") in (
            "written", "no-op", "would-write"):
        exp["champion"] = {"tag": champion.get("tag"),
                           "impl_path": champion.get("impl_path"),
                           "sha256": champion.get("sha256")}
        if (champion.get("common") or {}).get("status") in (
                "written", "no-op", "would-write"):
            exp["champion"]["registered"] = True
    return exp
