#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""persist —— 把一次 attempt 的产物写回仓库级卡片目录（P0 写回通道）。

## 为什么需要它（state-audit 2026-12-02 实测结论）

attempt 是**一次性沙箱**：staging 时 `copytree` 排除 `runs/` 与 `.artifacts/`，
attempt 内引擎写下的一切（账本 / base / 收据 / 知识 / overlay）在 attempt
结束后**收不回来**（读得到、写不回 = 半有状态）。本模块是唯一的写回点：
attempt 收尾时把下面 5 类产物合并回**仓库级卡目录**（共享源）。

| 产物 | 源（attempt 内） | 目标（仓库卡内） |
|---|---|---|
| 账本 | `<skill>/.artifacts/*/<卡>_*/runs/loop/*.jsonl` **和** `<卡>/runs/loop/*.jsonl` | `<卡>/runs/loop/*.jsonl`（按文件合并去重）|
| receipts | `<卡>/runs/receipts/*.json` | `<卡>/runs/receipts/`（按文件名去重）|
| knowledge | `<卡>/knowledge/best_known.json` | `<卡>/knowledge/best_known.json`（只在 attempt 更新时写）|
| base | `.artifacts/.../runs/loop/base.json` | `<卡>/baselines/base.json` + `<卡>/baselines/baseline_history.jsonl`（append 去重）|
| overlay | `<卡>/runs/advance/overlay.yaml` | `<卡>/runs/advance/overlay.yaml`（整体替换，保留 updated_at 最晚那份）|

`<skill>` 指 attempt 内的 staged skill 根（`<attempt>/skill/`，兼容直接把
skill 根当 attempt 传入）。`<卡>` 指 `Plugins/ops/skills/<card_name>`。

## 四条硬要求

1. **幂等**：重复执行不产生重复记录。账本去重键 =
   `ts + tag + impl_sha256`（`impl_sha256` 取记录 `code.impl_sha256`；
   没有该字段时用 `ts + tag + cand_ms` 兜底）。receipts 以文件名为键；
   base 历史以 `ts + base + ms` 为键；knowledge / overlay 只在严格更新时写。
2. **失败必须显式**：任何一步写失败 → `ok=False` 且 `errors` 非空
   （`errors` 是 `[{"what": 步骤, "why": 原因}]`），**不许静默跳过**。
   调用方据此把本轮交付判 invalid。
3. **写回后立刻读回验证**：`verify_readback()` 重新从仓库卡读账本 / base /
   overlay 等，证据落盘成 `<卡>/runs/persist/readback_<attempt>.json`。
4. **防泄漏**：只读上面列出的文件模式；不 copytree、不递归遍历、不回写
   `.artifacts/` 里其它运行态、`__pycache__`、`*.pyc`。

## 只读约定

本模块**不修改**任何已有引擎文件（loop.py / guard.py / receipts.py …），
只是引擎之外的一个独立写回实现；`persist_attempt()` 只写目标卡的 5 类产物
+ 一份读回证据，其它路径一律不碰。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path

__all__ = ["PersistError", "persist_attempt", "verify_readback", "record_key"]

# ── 相对路径常量（相对仓库根 / 相对卡根；不写成绝对路径，便于测试与迁移）
SKILLS_REL = Path("Plugins") / "ops" / "skills"
LOOP_REL = Path("runs") / "loop"
RECEIPTS_REL = Path("runs") / "receipts"
ADVANCE_REL = Path("runs") / "advance"
PERSIST_REL = Path("runs") / "persist"
KNOWLEDGE_REL = Path("knowledge")
BASELINES_REL = Path("baselines")

#: 读回证据 json 的 schema 版本
EVIDENCE_SCHEMA = 1

#: 账本去重键里 cand_ms 的兜底格式（浮点转字符串要稳定，别用 repr）
_KEY_SEP = "|"


class PersistError(RuntimeError):
    """写回失败（显式失败；调用方据此把本轮交付判 invalid）。"""


# ════════════════════════════════════════════════════════ 基础工具


def _repo_root() -> Path:
    """仓库根：向上找到 `.git` 为止（与 loop.py / toolbox.py 同一策略）。"""
    here = Path(__file__).resolve()
    return next((p for p in here.parents if (p / ".git").exists()),
                here.parents[3])


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_name(name: str) -> str:
    """把 attempt 目录名变成可做文件名的安全串（读回证据用）。"""
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name or "")).strip("._")
    return s or "attempt"


def _ensure_regular(path: Path, what: str) -> None:
    """源文件必须是普通文件；拒绝符号链接（防读出沙箱外的运行态）。"""
    if path.is_symlink():
        raise PersistError("%s 是符号链接，拒绝从链接读回：%s" % (what, path))


def _read_text(path: Path, what: str) -> str:
    _ensure_regular(path, what)
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise PersistError("%s 读不出来（%s）：%s" % (what, path, e))


def _read_bytes(path: Path, what: str) -> bytes:
    _ensure_regular(path, what)
    try:
        return path.read_bytes()
    except OSError as e:
        raise PersistError("%s 读不出来（%s）：%s" % (what, path, e))


def _loads_json(data, what: str):
    try:
        return json.loads(data)
    except (TypeError, ValueError) as e:
        raise PersistError("%s 不是合法 JSON：%s" % (what, e))


def _load_json(path: Path, what: str):
    return _loads_json(_read_text(path, what), "%s（%s）" % (what, path))


def _write_bytes(path: Path, data: bytes) -> None:
    """原子写：同目录临时文件 + fsync + os.replace。

    写失败（只读目录 / 路径被普通文件占住 / 无权限）会抛 OSError，
    由 `persist_attempt` 显式转成 `errors`，**绝不吞掉**。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".persist-", dir=str(path.parent))
    tmp_path = Path(tmp)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def _parse_ts(value) -> datetime:
    s = str(value).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return datetime.fromisoformat(s)


def _ts_is_newer(new, old):
    """`new` 是否**严格晚于** `old`；任一缺失返回 None（无法比较）。"""
    if new is None or old is None:
        return None
    if str(new) == str(old):
        return False
    try:
        return _parse_ts(new) > _parse_ts(old)
    except (TypeError, ValueError):
        return str(new) > str(old)


def _is_newer(src_ts, tgt_ts, src_mtime: float, tgt_mtime: float) -> bool:
    """attempt 侧是否严格新于仓库侧。

    优先比较显式时间戳；只要有一侧没有时间戳就退回 mtime
    （staged 副本会保留仓库文件 mtime，所以「没改过」不会被误判成更新）。
    """
    if src_ts is not None and tgt_ts is not None:
        cmp = _ts_is_newer(src_ts, tgt_ts)
        if cmp is not None:
            return bool(cmp)
    return float(src_mtime) > float(tgt_mtime)


# ════════════════════════════════════════════════════════ 账本去重键


def _record_impl_sha(rec: dict):
    """记录里的 `code.impl_sha256`（没有就是 None）。"""
    code = rec.get("code")
    if isinstance(code, dict):
        v = code.get("impl_sha256")
        if v:
            return str(v)
    return None


def record_key(rec: dict) -> str:
    """账本记录去重键：`ts + tag + impl_sha256`；没有 impl_sha256 用
    `ts + tag + cand_ms` 兜底。

    为什么要兜底而不是一律拼接：存量账本（2026-12 之前）没有 `code` 字段，
    若强行取 `None` 会让同一 tag 同一秒的多条记录（不同 shape / 重测）互相
    顶掉、丢数据。兜底键至少能区分测量值不同的记录。
    """
    if not isinstance(rec, dict):
        raise PersistError("账本记录不是 JSON 对象：%r" % (rec,))
    ts = rec.get("ts")
    tag = rec.get("tag")
    sha = _record_impl_sha(rec)
    if sha:
        return _KEY_SEP.join((str(ts), str(tag), sha))
    return _KEY_SEP.join((str(ts), str(tag), "cand=%r" % (rec.get("cand_ms"),)))


# ════════════════════════════════════════════════════════ 源定位


def _find_skill_dir(attempt_root: Path) -> Path:
    sub = attempt_root / "skill"
    if sub.is_dir():
        return sub
    # 兼容直接把 staged skill 根当 attempt 传入
    if (attempt_root / SKILLS_REL).is_dir():
        return attempt_root
    raise PersistError("attempt 里找不到 staged skill（既无 skill/ 也无 %s）：%s"
                       % (SKILLS_REL, attempt_root))


def _card_dir_matches(name: str, card_name: str) -> bool:
    """`.artifacts/<arm>/<op>_<run>` 的目录名匹配：`<卡>` 或 `<卡>_<cwd名>`。"""
    return name == card_name or name.startswith(card_name + "_")


def _artifact_card_dirs(skill: Path, card_name: str):
    """attempt 内所有属于这张卡的运行态目录（**按 cwd 名分开的各批都收**）。

    目录形态：`<skill>/.artifacts/<arm>/<卡>_<cwd名>/`。不同 cwd 名的账本
    是不同批实验（OPS_RUN_ID = cwd 目录名），全部要回写、不能只取第一个。
    """
    root = skill / ".artifacts"
    out = []
    if not root.is_dir():
        return out
    try:
        entries = sorted(root.iterdir())
    except OSError as e:
        raise PersistError(".artifacts 列不出来（%s）：%s" % (root, e))
    for entry in entries:
        if not entry.is_dir():
            continue
        # 一级就是 <卡>_<run> 的旧布局（没有 arm 层）
        if _card_dir_matches(entry.name, card_name):
            out.append(entry)
            continue
        try:
            children = sorted(entry.iterdir())
        except OSError as e:
            raise PersistError(".artifacts 子目录列不出来（%s）：%s" % (entry, e))
        for child in children:
            if child.is_dir() and _card_dir_matches(child.name, card_name):
                out.append(child)
    return out


# ════════════════════════════════════════════════════════ 五类写回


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
            "why": "attempt 内没有账本（.artifacts/*/<卡>_*/runs/loop 与 <卡>/runs/loop 都为空）"})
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
            "why": "%d 行记录因去重键命中被跳过（ts+tag+impl_sha256/cand_ms；"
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
            "why": "attempt 内没有收据（<卡>/runs/receipts/*.json 不存在）"})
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
            "why": "%d 张收据已存在（按文件名去重）：%s"
                   % (len(skipped_names), ", ".join(skipped_names))})
    if added:
        status = "would-write" if ctx["dry_run"] else "written"
    else:
        status = "no-op"
    return {"status": status, "added": added, "skipped": skipped_names,
            "total": len(existing | set(added))}


def _step_knowledge(ctx: dict) -> dict:
    """knowledge：**只在 attempt 的 `updated` 严格更新时**才覆盖仓库那份。"""
    src = ctx["attempt_card"] / KNOWLEDGE_REL / "best_known.json"
    tgt = ctx["card_dir"] / KNOWLEDGE_REL / "best_known.json"
    if not src.is_file():
        ctx["skipped"].append({
            "what": "knowledge",
            "why": "attempt 内没有 knowledge/best_known.json"})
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
            "why": "与仓库内容一致（无需写）"})
        return {"status": "no-op", "wrote": False, "updated": tgt_updated or src_updated}

    if tgt_bytes is not None:
        newer = _is_newer(src_updated, tgt_updated, src.stat().st_mtime, tgt_mtime)
        if not newer:
            ctx["skipped"].append({
                "what": "knowledge",
                "why": "attempt updated=%r 不晚于仓库 updated=%r（只在更新时写）"
                       % (src_updated, tgt_updated)})
            return {"status": "stale", "wrote": False,
                    "updated": tgt_updated or src_updated}

    if not ctx["dry_run"]:
        _write_bytes(tgt, src_bytes)
    return {"status": "would-write" if ctx["dry_run"] else "written",
            "wrote": True, "updated": src_updated}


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
    """base：晋升基线 → `<卡>/baselines/base.json` + 追加 `baseline_history.jsonl`。"""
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
            "why": "attempt 内没有 .artifacts/*/<卡>_*/runs/loop/base.json（本轮没晋升）"})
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
                "why": "仓库 base.json ts=%r 不早于 attempt ts=%r（不倒退）"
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
            "why": "同一晋升（ts=%r base=%r）已在历史里" % (entry.get("ts"), entry.get("base"))})

    return {"status": "would-write" if ctx["dry_run"] else "written",
            "wrote": True, "base": src_doc.get("base"), "ts": src_doc.get("ts"),
            "history_added": appended,
            "history_total": len(hist_entries) + appended}


def _step_overlay(ctx: dict) -> dict:
    """overlay：整体替换，**保留 `updated_at` 最晚的那份**（内容按原字节保真）。"""
    src = ctx["attempt_card"] / ADVANCE_REL / "overlay.yaml"
    tgt = ctx["card_dir"] / ADVANCE_REL / "overlay.yaml"
    if not src.is_file():
        ctx["skipped"].append({
            "what": "overlay",
            "why": "attempt 内没有 <卡>/runs/advance/overlay.yaml"})
        tgt_bytes = _read_bytes(tgt, "仓库 overlay") if tgt.is_file() else None
        return {"status": "absent", "wrote": False, "sha256": _sha256(tgt_bytes) if tgt_bytes else None,
                "updated_at": _overlay_updated_at(tgt, required=False)}

    try:
        import yaml
    except ImportError as e:                                   # pragma: no cover
        raise PersistError("读 overlay 需要 PyYAML：%s" % e)

    src_bytes = _read_bytes(src, "attempt overlay")
    try:
        src_doc = yaml.safe_load(src_bytes.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as e:
        raise PersistError("attempt overlay.yaml 解析失败（%s）：%s" % (src, e))
    src_updated = (src_doc or {}).get("updated_at") if isinstance(src_doc, dict) else None

    tgt_bytes = _read_bytes(tgt, "仓库 overlay") if tgt.is_file() else None
    tgt_updated = None
    if tgt_bytes is not None:
        try:
            tgt_doc = yaml.safe_load(tgt_bytes.decode("utf-8"))
        except (UnicodeDecodeError, yaml.YAMLError) as e:
            raise PersistError("仓库 overlay.yaml 解析失败（拒绝覆盖）：%s" % e)
        tgt_updated = (tgt_doc or {}).get("updated_at") if isinstance(tgt_doc, dict) else None

    if tgt_bytes is not None and src_bytes == tgt_bytes:
        ctx["skipped"].append({"what": "overlay", "why": "与仓库内容一致（无需写）"})
        return {"status": "no-op", "wrote": False,
                "sha256": _sha256(tgt_bytes), "updated_at": tgt_updated or src_updated}

    if tgt_bytes is not None:
        src_mtime = src.stat().st_mtime
        newer = _is_newer(src_updated, tgt_updated, src_mtime, tgt.stat().st_mtime)
        if not newer:
            ctx["skipped"].append({
                "what": "overlay",
                "why": "attempt updated_at=%r 不晚于仓库 updated_at=%r（保留最晚那份）"
                       % (src_updated, tgt_updated)})
            return {"status": "stale", "wrote": False,
                    "sha256": _sha256(tgt_bytes),
                    "updated_at": tgt_updated or src_updated}

    if not ctx["dry_run"]:
        _write_bytes(tgt, src_bytes)
    return {"status": "would-write" if ctx["dry_run"] else "written", "wrote": True,
            "sha256": _sha256(src_bytes), "updated_at": src_updated}


def _overlay_updated_at(path: Path, *, required: bool = True):
    if not path.is_file():
        return None
    try:
        import yaml
        doc = yaml.safe_load(_read_bytes(path, "overlay").decode("utf-8"))
        return (doc or {}).get("updated_at") if isinstance(doc, dict) else None
    except PersistError:
        raise
    except Exception as e:                                     # noqa: BLE001
        if required:
            raise PersistError("overlay 读不出来（%s）：%s" % (path, e))
        return None


# ════════════════════════════════════════════════════════ 读回验证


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
            "base": {}, "baseline_history": {}, "overlay": {}}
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
        if read["knowledge"].get("updated") != expected["knowledge_updated"]:
            missing.append("knowledge.updated=%r ≠ 期望 %r"
                           % (read["knowledge"].get("updated"),
                              expected["knowledge_updated"]))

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
        if read["base"].get("ts") != expected["base_ts"]:
            missing.append("base.ts=%r ≠ 期望 %r"
                           % (read["base"].get("ts"), expected["base_ts"]))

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

    return {"ok": not errors and not missing, "read": read,
            "missing": missing, "errors": errors}


# ════════════════════════════════════════════════════════ 期望构造 / 汇总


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
    return exp


def _summarize_written(detail: dict) -> dict:
    base = detail.get("base") or {}
    return {
        "ledger": int((detail.get("ledger") or {}).get("added") or 0),
        "receipts": len((detail.get("receipts") or {}).get("added") or []),
        "knowledge": bool((detail.get("knowledge") or {}).get("wrote")),
        "base": bool(base.get("wrote")),
        "history": int(base.get("history_added") or 0),
        "overlay": bool((detail.get("overlay") or {}).get("wrote")),
    }


def _run_step(report: dict, name: str, fn, ctx: dict) -> None:
    """跑一步：失败**显式**记入 errors（继续跑其它步，尽量把能写的写掉）。"""
    try:
        report["detail"][name] = fn(ctx)
    except PersistError as e:
        report["errors"].append({"what": name, "why": str(e)})
        report["detail"][name] = {"status": "error"}
    except OSError as e:
        report["errors"].append({"what": name, "why": "IO 失败：%s" % e})
        report["detail"][name] = {"status": "error"}
    except Exception as e:                                     # noqa: BLE001
        report["errors"].append(
            {"what": name, "why": "未预期异常 %s: %s" % (type(e).__name__, e)})
        report["detail"][name] = {"status": "error"}


# ════════════════════════════════════════════════════════ 主入口


def persist_attempt(attempt_dir, card_name, *, dry_run=False, repo_root=None) -> dict:
    """把一次 attempt 内的一轮产物写回仓库级卡目录。返回报告 dict。

    :param attempt_dir: attempt 根目录（内含 `skill/`；也接受直接传 skill 根）
    :param card_name: 卡目录名（`Plugins/ops/skills/<card_name>`，只接受单层名）
    :param dry_run: True 时只算「会写什么」，不落盘、不写读回证据
    :param repo_root: 仓库根（默认按本文件位置向上找 `.git`；测试可传临时仓库）

    返回（调用方用它判本轮交付是否 invalid）：
    ```python
    {
      "ok": bool,                       # False ⇒ 至少一步写失败（errors 非空）
      "written": {"ledger": n, "receipts": n, "knowledge": bool,
                   "base": bool, "history": n, "overlay": bool},
      "skipped": [{"what": ..., "why": ...}],   # 幂等跳过的要能看见
      "errors": [{"what": ..., "why": ...}],    # 显式失败
      "readback": {"ledger_n": ..., "base_variant": ..., "overlay": bool, ...},
      "detail": {步骤: 详情}, "artifact_dirs": [...],
    }
    ```
    """
    report = {
        "ok": True,
        "attempt": str(attempt_dir),
        "card": str(card_name),
        "repo_root": None,
        "card_dir": None,
        "dry_run": bool(dry_run),
        "started_at": _now(),
        "finished_at": None,
        "artifact_dirs": [],
        "written": {"ledger": 0, "receipts": 0, "knowledge": False,
                    "base": False, "history": 0, "overlay": False},
        "skipped": [],
        "errors": [],
        "warnings": [],
        # 读回结果：**任何返回路径**都带这几个键（调用方不用做 None 判断）
        "readback": {"ok": None, "ledger_n": None, "base_variant": None,
                     "overlay": False, "evidence": None, "why": []},
        "detail": {},
    }

    # ── ① 参数与目标卡校验（失败即返回：没有可写的目标）
    root = Path(attempt_dir)
    card_name = str(card_name or "")
    try:
        if not root.is_dir():
            raise PersistError("attempt 目录不存在：%s" % root)
        if (not card_name or Path(card_name).name != card_name
                or card_name in (".", "..")):
            raise PersistError("非法 card_name：%r（只接受单层目录名）" % card_name)
        skill = _find_skill_dir(root)
        card_base = Path(repo_root) if repo_root is not None else _repo_root()
    except PersistError as e:
        report["errors"].append({"what": "args", "why": str(e)})
        report["ok"] = False
        report["finished_at"] = _now()
        return report

    card_dir = card_base / SKILLS_REL / card_name
    report["repo_root"] = str(card_base)
    report["card_dir"] = str(card_dir)
    if not card_dir.is_dir():
        report["errors"].append({
            "what": "card_dir",
            "why": "仓库卡目录不存在：%s（写回目标必须是已存在的真实卡）" % card_dir})
        report["ok"] = False
        report["finished_at"] = _now()
        return report

    persist_ts = _now()
    ctx = {
        "attempt": root,
        "skill": skill,
        "card_name": card_name,
        "attempt_card": skill / SKILLS_REL / card_name,
        "card_dir": card_dir,
        "dry_run": bool(dry_run),
        "persist_ts": persist_ts,
        "skipped": report["skipped"],
        "warnings": report["warnings"],
    }

    # ── ② 定位 attempt 内所有属于这张卡的运行态目录（多 cwd 名 = 多批实验）
    try:
        ctx["artifact_dirs"] = _artifact_card_dirs(skill, card_name)
    except PersistError as e:
        report["errors"].append({"what": "discover", "why": str(e)})
        ctx["artifact_dirs"] = []
    report["artifact_dirs"] = [str(d) for d in ctx["artifact_dirs"]]

    # ── ③ 五类产物逐个写回（每步失败显式记错，不静默跳过）
    for name, fn in (("ledger", _step_ledger),
                     ("receipts", _step_receipts),
                     ("knowledge", _step_knowledge),
                     ("base", _step_base),
                     ("overlay", _step_overlay)):
        _run_step(report, name, fn, ctx)

    report["written"] = _summarize_written(report["detail"])
    expected = _expected_from_detail(report["detail"])

    # ── ④ 写回后立刻读回验证（证据落盘；dry-run 不验证也不落盘）
    if dry_run:
        report["readback"] = {"ok": None, "ledger_n": None, "base_variant": None,
                              "overlay": False, "evidence": None,
                              "skipped": "dry_run"}
    else:
        try:
            rb = verify_readback(card_dir, expected=expected)
            evidence = {
                "schema": EVIDENCE_SCHEMA,
                "kind": "persist_readback",
                "at": _now(),
                "attempt": str(root),
                "card": card_name,
                "expected": expected,
                "read": rb.get("read"),
                "ok": bool(rb.get("ok")),
                "missing": rb.get("missing") or [],
                "errors": rb.get("errors") or [],
            }
            ev_path = card_dir / PERSIST_REL / ("readback_%s.json" % _safe_name(root.name))
            _write_bytes(ev_path, (json.dumps(evidence, ensure_ascii=False, indent=2)
                                   + "\n").encode("utf-8"))
            rb_read = rb.get("read") or {}
            overlay_present = bool((rb_read.get("overlay") or {}).get("present"))
            report["readback"] = {
                "ok": bool(rb.get("ok")),
                "ledger_n": (rb_read.get("ledger") or {}).get("records"),
                "base_variant": (rb_read.get("base") or {}).get("base"),
                "overlay": overlay_present,
                "evidence": str(ev_path),
                "expected": expected,
                "missing": rb.get("missing") or [],
                "why": rb.get("errors") or [],
            }
            if not rb.get("ok"):
                report["errors"].append({
                    "what": "readback",
                    "why": "读回验证失败：%s" % ((rb.get("missing") or [])
                                              + (rb.get("errors") or []))})
        except (PersistError, OSError) as e:
            report["errors"].append({"what": "readback", "why": str(e)})
            report["readback"] = {"ok": False, "ledger_n": None, "base_variant": None,
                                  "overlay": False, "evidence": None,
                                  "why": [str(e)]}

    report["ok"] = not report["errors"]
    report["finished_at"] = _now()
    return report
