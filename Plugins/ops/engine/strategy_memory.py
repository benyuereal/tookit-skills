# -*- coding: utf-8 -*-
"""
strategy_memory —— 策略记忆数据层：本卡「哪些方法试过、结论如何」的唯一读写入口。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

#: 记忆文件的唯一落点（相对卡根）。
KNOWLEDGE_DIR = "knowledge"
FILENAME = "strategy_memory.json"

SCHEMA = 1
SCOPES = ("card", "global")
VERDICTS = ("effective", "ineffective", "failed")
#: 算「死路」的 verdict（effective 是有用记忆，不能当死路过滤掉）。
REFUTED_VERDICTS = ("ineffective", "failed")


def path(card) -> Path:
    """`<card>/knowledge/strategy_memory.json`。"""
    return Path(card) / KNOWLEDGE_DIR / FILENAME


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def empty() -> dict:
    """空记忆（缺文件时的返回值，也是 load 的兜底形状）。"""
    return {"schema": SCHEMA, "entries": []}


def load(card) -> dict:
    """
        读本卡策略记忆；文件不存在返回 `{"schema": 1, "entries": []}`。
    """
    p = path(card)
    if not p.is_file():
        return empty()
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError("策略记忆读不了：%s（%s）—— 修好它或显式删掉，不要静默清空" % (p, e))
    if not isinstance(d, dict):
        raise ValueError("策略记忆必须是 JSON 对象：%s" % p)
    entries = d.get("entries")
    if not isinstance(entries, list):
        raise ValueError("策略记忆缺 entries 列表：%s" % p)
    out = dict(d)
    out["schema"] = d.get("schema", SCHEMA)
    out["entries"] = entries
    return out


def _key(raw) -> tuple:
    if not isinstance(raw, dict):
        return ("", "", "", "", repr(raw))
    params = raw.get("params") or {}
    try:
        pj = json.dumps(params, ensure_ascii=False, sort_keys=True,
                        separators=(",", ":"))
    except (TypeError, ValueError):
        pj = repr(params)
    return (str(raw.get("scope") or "card"),
            str(raw.get("binding") or ""),
            str(raw.get("backend") or ""),
            str(raw.get("method_id") or ""),
            pj)


def _norm_entry(entry, base=None) -> dict:
    if not isinstance(entry, dict):
        raise ValueError("entry 必须是 dict，拿到 %r" % (entry,))

    def pick(key, default):
        v = entry.get(key)
        if v is None or (isinstance(v, str) and not v.strip()):
            if isinstance(base, dict) and base.get(key) not in (None, ""):
                return base[key]
            return default
        return v

    mid = pick("method_id", None)
    if not isinstance(mid, str) or not mid.strip():
        raise ValueError("entry.method_id 必须是非空字符串，拿到 %r" % (mid,))
    verdict = pick("verdict", None)
    if verdict not in VERDICTS:
        raise ValueError("entry.verdict 必须是 %s 之一，拿到 %r"
                         % ("/".join(VERDICTS), verdict))
    scope = pick("scope", "card")
    if scope not in SCOPES:
        raise ValueError("entry.scope 必须是 %s 之一，拿到 %r"
                         % ("/".join(SCOPES), scope))
    params = pick("params", {})
    if not isinstance(params, dict):
        raise ValueError("entry.params 必须是 dict，拿到 %r" % (params,))
    return {
        "scope": scope,
        "binding": str(pick("binding", "")),
        "backend": str(pick("backend", "")),
        "method_id": mid.strip(),
        "params": params,
        "verdict": verdict,
        "evidence": str(pick("evidence", "")),
        "ts": str(pick("ts", "")) or _now(),
    }


def _write(card, d: dict) -> Path:
    p = path(card)
    p.parent.mkdir(parents=True, exist_ok=True)
    d = dict(d)
    d["schema"] = SCHEMA
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(p)
    return p


def append(card, entry) -> dict:
    """
        去重追加一条记忆，返回写回后的整份记忆。
    """
    d = load(card)
    entries = d["entries"]
    e = _norm_entry(entry)
    k = _key(e)
    for i, old in enumerate(entries):
        if _key(old) == k:
            entries[i] = _norm_entry(entry, base=old)
            break
    else:
        entries.append(e)
    _write(card, d)
    return d


def query(card, *, binding=None, backend=None, verdict=None) -> list:
    """按 binding / backend / verdict 过滤记忆（None = 不筛）。"""
    want = None
    if verdict is not None:
        want = {verdict} if isinstance(verdict, str) else set(verdict)
    out = []
    for e in load(card)["entries"]:
        if not isinstance(e, dict):
            continue
        if binding is not None and e.get("binding") != binding:
            continue
        if backend is not None and e.get("backend") != backend:
            continue
        if want is not None and e.get("verdict") not in want:
            continue
        out.append(e)
    return out


def reason(e: dict) -> str:
    """一条记忆 → 人话理由（进 `blocked_by` 用）。"""
    verdict = e.get("verdict") or "?"
    ev = str(e.get("evidence") or "").strip()
    r = "本卡已实测否掉（verdict=%s）" % verdict
    return r + ("：" + ev if ev else "")


def as_refuted(card) -> dict:
    """
    死路记忆 → `{method_id: reason}`（`method_options` 认的格式）。
    """
    out = {}
    for e in load(card)["entries"]:
        if not isinstance(e, dict):
            continue
        if e.get("verdict") not in REFUTED_VERDICTS:
            continue
        mid = e.get("method_id")
        if isinstance(mid, str) and mid:
            out[mid] = reason(e)
    return out
