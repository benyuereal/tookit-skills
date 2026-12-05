# -*- coding: utf-8 -*-
"""strategy_memory —— 策略记忆数据层：本卡「哪些方法试过、结论如何」的唯一读写入口。

## 为什么要有它

`scripts/tools/method_options.py` 早就有「已知死路过滤」的代码（`known_refuted_from_card`），
但它读的 `knowledge/refuted_methods.json` **本卡不存在** → 过滤集合永远为空 →
agent 每轮都会重踩已证死路（真臂实测：tile 扫描、压寄存器两条各又试了一遍）。

这份记忆是「有状态优化」的最小载体：方法 id + 参数 + 判定 + 证据路径。
不落进卡里，下一轮（或下一条臂）就只能从零开始重试。

## Schema（严格照 `docs/archive/WORKFLOW-FIX-PLAN.md` §2 B1）

    {"schema": 1,
     "entries": [{"scope": "card|global",
                  "binding": "occupancy",
                  "backend": "triton|hip|...",
                  "method_id": "compute.launch_config_wave64",
                  "params": {...},
                  "verdict": "effective|ineffective|failed",
                  "evidence": "runs/loop/20261202.jsonl#L12",
                  "ts": "2026-12-02T..."}]}

## API

    load(card)                                        -> dict（缺文件返回空记忆）
    append(card, entry)                               -> dict（去重追加 / 同键更新）
    query(card, *, binding=None, backend=None, verdict=None) -> list
    as_refuted(card)                                  -> {method_id: reason}（死路）

## 纪律

- 只读写 `<card>/knowledge/strategy_memory.json`，**不碰 `runs/`、不跑 bench**。
- 去重键 = `scope + binding + backend + method_id + params`（params 规范化 JSON）。
  同键再 append 是「更新那条记忆」（新证据覆盖旧证据，缺省字段沿用旧值），
  否则同一方法每跑一轮就多一条，`as_refuted` 的理由会退化成噪声。
- `verdict=effective` 的记忆**不算死路**；只有 `ineffective` / `failed` 进 `as_refuted`。
- 文件缺失返回空记忆（新卡还没跑过实验，不是错误）；JSON 损坏**显式抛**，
  不静默清空 —— 静默清空等于让 agent 再踩一遍死路。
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
    """带时区的本地时间（与卡内其它记录同口径）。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def empty() -> dict:
    """空记忆（缺文件时的返回值，也是 load 的兜底形状）。"""
    return {"schema": SCHEMA, "entries": []}


def load(card) -> dict:
    """读本卡策略记忆；文件不存在返回 `{"schema": 1, "entries": []}`。

    与「读不到就当没有」不同：**文件存在但 JSON 损坏要抛**，
    因为损坏的记忆静默变空 = 死路过滤失效，agent 会再踩一遍。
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
    """去重键。对残缺条目也容忍（不抛），否则一条脏数据会让整张卡写不进去。"""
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
    """校验并补齐一条记忆。`base` 是同键旧条目（更新时沿用缺省字段）。

    必填：`method_id`（非空字符串）、`verdict`（三选一）。
    其余字段有默认值；`params` 必须是对象。
    """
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
    """原子写回（先写 `.tmp` 再 replace，防中途崩出半个 JSON）。"""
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
    """去重追加一条记忆，返回写回后的整份记忆。

    去重键见模块 docstring：同键 → 更新那一条（`entry` 缺省字段沿用旧值、
    其余覆盖），不新增条目。这是幂等的，`loop.py run` 失败重跑不会灌重复。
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
    """死路记忆 → `{method_id: reason}`（`method_options` 认的格式）。

    只收 `ineffective` / `failed`：`effective` 是「该继续用」的记忆，不是死路。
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
