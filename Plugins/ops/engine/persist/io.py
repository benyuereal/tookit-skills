#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""基础层：常量 / PersistError / 原子写读 / 时间戳 / 账本去重键 / 源定位 / tag 工具。

—— persist 分包（P3.4，行为零变化；门面 `engine/persist.py`）。
本文件由 `Plugins/ops/engine/persist.py` 机械搬出：函数体逐字节不变，
只新增 import；跨模块依赖用包内相对导入（加载方式见门面 `_load_package`）。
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


# ── 常量（原 persist.py 行 93-115，逐字节搬移）
# ── 相对路径常量（相对仓库根 / 相对卡根；不写成绝对路径，便于测试与迁移）
SKILLS_REL = Path("Plugins") / "ops" / "skills"
LOOP_REL = Path("runs") / "loop"
RECEIPTS_REL = Path("runs") / "receipts"
ADVANCE_REL = Path("runs") / "advance"
PERSIST_REL = Path("runs") / "persist"
KNOWLEDGE_REL = Path("knowledge")
BASELINES_REL = Path("baselines")
VARIANTS_REL = Path("variants")
COMMON_NAME = "_common.py"

#: 变体注册文件里 `source` 字段的固定值（一眼看出是 persist 写的，不是人手写的）
CHAMPION_SOURCE = "persisted-by-persist"

#: 读回证据 json 的 schema 版本
EVIDENCE_SCHEMA = 1

#: 账本去重键里 cand_ms 的兜底格式（浮点转字符串要稳定，别用 repr）
_KEY_SEP = "|"


class PersistError(RuntimeError):
    """写回失败（显式失败；调用方据此把本轮交付判 invalid）。"""


def _repo_root() -> Path:
    """仓库根：向上找到 `.git` 为止（与 loop.py / toolbox.py 同一策略）。"""
    here = Path(__file__).resolve()
    return next((p for p in here.parents if (p / ".git").exists()),
                here.parents[4])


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


def _tag_suffix(tag: str) -> str:
    """变体 tag → 合法标识符后缀：`impl-b` → `impl_b`（`_load_<suffix>` 用）。"""
    s = re.sub(r"[^0-9A-Za-z_]+", "_", str(tag or "")).strip("_")
    return s or "variant"


def _tag_file(tag: str) -> str:
    """变体 tag → 安全文件名主干（防 `../` 路径穿越；`impl-b` 原样保留）。"""
    s = re.sub(r"[^0-9A-Za-z_.-]+", "_", str(tag or "")).strip("._")
    return s or "variant"
