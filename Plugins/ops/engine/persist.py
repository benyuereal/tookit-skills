#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""persist —— 把一次 attempt 的产物写回仓库级卡片目录（P0 写回通道）。

## 为什么需要它（state-audit 2026-12-02 实测结论）

attempt 是**一次性沙箱**：staging 时 `copytree` 排除 `runs/` 与 `.artifacts/`，
attempt 内引擎写下的一切（账本 / base / 收据 / 知识 / overlay）在 attempt
结束后**收不回来**（读得到、写不回 = 半有状态）。本模块是唯一的写回点：
attempt 收尾时把下面 6 类产物合并回**仓库级卡目录**（共享源）。

| 产物 | 源（attempt 内） | 目标（仓库卡内） |
|---|---|---|
| 账本 | `<skill>/.artifacts/*/<卡>_*/runs/loop/*.jsonl` **和** `<卡>/runs/loop/*.jsonl` | `<卡>/runs/loop/*.jsonl`（按文件合并去重）|
| receipts | `<卡>/runs/receipts/*.json` | `<卡>/runs/receipts/`（按文件名去重）|
| knowledge | `<卡>/knowledge/best_known.json` | `<卡>/knowledge/best_known.json`（只在 attempt 更新时写）|
| base | `.artifacts/.../runs/loop/base.json` | `<卡>/baselines/base.json` + `<卡>/baselines/baseline_history.jsonl`（append 去重）|
| overlay | `<卡>/runs/advance/overlay.yaml` | `<卡>/runs/advance/overlay.yaml`（整体替换，保留 updated_at 最晚那份）|
| variant（B4）| attempt 里的冠军实现源码（`scripts/` / `baselines/` / `_common.py::_load_<tag>` 指向的文件）| `<卡>/baselines/<tag>.py` + `<卡>/variants/<tag>.json` + `<卡>/_common.py`（**只追加**注册）|
| brief | 由卡内数据**重新派生**（不来自 attempt）| `<卡>/knowledge/brief.md` 的 auto 区（人工区一字不动；见 `scripts/brief.py`）|

`<skill>` 指 attempt 内的 staged skill 根（`<attempt>/skill/`，兼容直接把
skill 根当 attempt 传入）。`<卡>` 指 `Plugins/ops/skills/<card_name>`。

## 四条硬要求

1. **幂等**：重复执行不产生重复记录。账本去重键 =
   `ts + tag + impl_sha256`（`impl_sha256` 取记录 `code.impl_sha256`；
   没有该字段时用 `ts + tag + cand_ms` 兜底）。receipts 以文件名为键；
   base 历史以 `ts + base + ms` 为键；knowledge / overlay 只在严格更新时写。
2. **失败必须显式**：任何一步写失败 → `ok=False` 且 `errors` 非空
   （`errors` 是 `[{"what": 步骤, "reason": 原因}]`），**不许静默跳过**。
   调用方据此把本轮交付判 invalid。
3. **写回后立刻读回验证**：`verify_readback()` 重新从仓库卡读账本 / base /
   overlay 等，证据落盘成 `<卡>/runs/persist/readback_<attempt>.json`。
4. **防泄漏**：只读上面列出的文件模式 + **明确目录顶层**的候选实现源码
   （不 copytree、不递归遍历、不回写 `.artifacts/` 里其它运行态、`__pycache__`、
   `*.pyc`）。

## B4：冠军变体源码持久化（2026-12-03 真臂实测）

`base.json` 晋升的冠军 tag（如 `impl-b`）如果**不在卡内 `_common.py::VARIANTS`**，
下一轮 agent 跑 `ablate --champion impl-b` 直接失败、只能从 impl-a 重写——上一臂
0.1755 ms 的成果丢失。所以**晋升成功时**额外做三件事（找不到源码只 skipped）：

1. 复制冠军实现源码 → `<卡>/baselines/<tag>.py`（内容按原字节保真、原子写）
2. 写注册文件 → `<卡>/variants/<tag>.json`
   （`tag/impl_path/entry/sha256/ms/source/ts`）
3. 在 `<卡>/_common.py` 里注册：`VARIANTS` 追一条 + `get_runner` 追一个分支 +
   追加 `_load_<tag>()`（照 `_load_impl_a` 的 `spec_from_file_location` 写法）

`_common.py` 是引擎之外唯一被写的**源码**文件，约束比数据文件更硬：**先备份**
（`_common.py.bak-persist-<ts>`）、**幂等**（已注册就跳过）、**只追加**（不删不改
已有行）、**`py_compile` 校验**（先内存 compile，落盘后临时副本 py_compile）、
找不到锚点则 skipped 且**不动原文件**。找不到冠军源码只是 `skipped` 不是 error。

## brief：每轮写回后刷新简报的 auto 区（2026-12-03）

`knowledge/brief.md` 是一张卡的**沉淀**（人工区 + 三个机器维护的 auto 区），
不是本轮证据：不进 loop-evidence 门、不参与 claim/D4 轮次统计。它的作用是让
agent 先读约 60 行再动手，而不是通读 1400 行（wave3 实测 67% 预算花在读文件）。

本步骤只做一件事：把**仓库卡里**的 brief.md 用卡里**已有的**数据重新派生一遍
（`scripts/brief.py::update_card`，等价于 `brief.py --update`）。三条硬约束：

1. **不新建**：卡里没有 brief.md 就 skipped（它是人立的资产，不是自动生成的产物）；
2. **只动 auto 区**：渲染前后对人工区取 sha256，不一致就拒绝写入并记 warning；
3. **失败不进 errors**：简报不是证据，写不进去不该把整轮判 invalid
   （B4 冠军源码是证据，所以那里失败进 errors；这里不同）。但**必须可见** ——
   写进 `warnings` 与 `detail["brief"]`，不许静默。

## 只读约定

本模块**不修改**任何已有引擎文件（loop.py / guard.py / receipts.py …），
只是引擎之外的一个独立写回实现；`persist_attempt()` 只写目标卡的 6 类产物
+ 一份读回证据，其它路径一律不碰。唯一的源码写入是 B4：晋升时向**卡内**
`_common.py` **只追加**变体注册（备份 + 幂等 + py_compile 校验，见上）。
"""
from __future__ import annotations

import ast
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


# ════════════════════════════════════════════════════════ 冠军变体源码持久化（B4）


def _tag_suffix(tag: str) -> str:
    """变体 tag → 合法标识符后缀：`impl-b` → `impl_b`（`_load_<suffix>` 用）。"""
    s = re.sub(r"[^0-9A-Za-z_]+", "_", str(tag or "")).strip("_")
    return s or "variant"


def _tag_file(tag: str) -> str:
    """变体 tag → 安全文件名主干（防 `../` 路径穿越；`impl-b` 原样保留）。"""
    s = re.sub(r"[^0-9A-Za-z_.-]+", "_", str(tag or "")).strip("._")
    return s or "variant"


def _impl_scan_dirs(ctx: dict) -> list:
    """可能放实现源码的目录（**只列目录本身，不递归** —— 防泄漏底线）。"""
    roots = (ctx["attempt_card"] / "scripts", ctx["attempt_card"] / "baselines",
             ctx["attempt_card"], ctx["skill"] / "scripts", ctx["skill"],
             ctx["attempt"] / "scripts", ctx["attempt"])
    out, seen = [], set()
    for d in roots:
        try:
            key = str(d.resolve())
            is_dir = d.is_dir()
        except OSError:
            continue
        if key in seen or not is_dir:
            continue
        seen.add(key)
        out.append(d)
    return out


def _ledger_impl_sha(ctx: dict, tag: str, base_ms=None):
    """账本里冠军 tag **真正被测源码**的 sha256（`five_tuple.impl_sha256` /
    `code.impl_sha256`）。

    为什么先看账本：agent 常把实现写在自己目录的 `scripts/xxx.py`（文件名不带
    tag），账本里的 `five_tuple.impl_sha256` 才是**被测量那份**的指纹；按它反查
    文件比按文件名猜可靠。返回 `{"sha256", "ms_hit"}` 或 None。
    """
    files, seen = [], set()
    for d in ctx["artifact_dirs"]:
        for p in sorted((d / LOOP_REL).glob("*.jsonl")):
            if p.is_file() and str(p) not in seen:
                seen.add(str(p))
                files.append(p)
    mirror = ctx["attempt_card"] / LOOP_REL
    if mirror.is_dir():
        for p in sorted(mirror.glob("*.jsonl")):
            if p.is_file() and str(p) not in seen:
                seen.add(str(p))
                files.append(p)

    cands = []
    for p in files:
        try:
            lines = _read_text(p, "账本").splitlines()
        except PersistError:
            continue
        for raw in lines:
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(rec, dict) or str(rec.get("tag")) != tag:
                continue
            sha = None
            five = rec.get("five_tuple")
            if isinstance(five, dict):
                sha = five.get("impl_sha256")
            if not sha:
                sha = _record_impl_sha(rec)
            if not sha:
                continue
            ms_hit = False
            if base_ms is not None:
                try:
                    ms_hit = abs(float(rec.get("cand_ms")) - float(base_ms)) <= 1e-12
                except (TypeError, ValueError):
                    ms_hit = False
            accepted = str(rec.get("decision") or "").startswith("ACCEPTED")
            cands.append((ms_hit, accepted, str(rec.get("ts") or ""), str(sha)))
    if not cands:
        return None
    # 优先：与 base.ms 同值的记录 > ACCEPTED 记录 > 更新的 ts
    cands.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    return {"sha256": cands[0][3], "ms_hit": bool(cands[0][0])}


def _resolve_impl_rel(ctx: dict, rel: str):
    """把 `_common.py` 里声明的相对路径解析成 attempt 内真实 `.py`；找不到 None。"""
    rel = str(rel or "").replace("\\", "/").strip().strip('"').strip("'")
    if not rel or not rel.endswith(".py"):
        return None
    p = Path(rel)
    if p.is_absolute():
        try:
            return p if (p.is_file() and not p.is_symlink()) else None
        except OSError:
            return None
    tries = []
    for base in (ctx["attempt_card"], ctx["skill"], ctx["attempt"]):
        tries.append(base / rel)
        if "/" not in rel:
            tries.append(base / "baselines" / rel)
            tries.append(base / "scripts" / rel)
    for q in tries:
        try:
            if q.is_file() and q.suffix == ".py" and not q.is_symlink():
                return q
        except OSError:
            continue
    return None


def _declared_impl_candidates(ctx: dict, tag: str) -> list:
    """从 attempt 卡 `_common.py::_load_<tag>()` 的函数体里解析源码路径。

    覆盖本仓真实出现过的两类写法：
      - `_load_impl_a`：`base / "impl.py"`（相对 `baselines/`）
      - `_load_impl_c`：`_root / "scripts" / "moe_impl.py"`（相对 staged skill 根）
    """
    common = ctx["attempt_card"] / COMMON_NAME
    if not common.is_file():
        return []
    try:
        text = _read_text(common, "_common.py")
        tree = ast.parse(text)
    except (PersistError, SyntaxError, ValueError):
        return []
    names = {"_load_" + _tag_suffix(tag), "_load_" + _tag_file(tag)}
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name not in names:
            continue
        body = ast.get_source_segment(text, node) or ""
        rels = []
        # `_root / "scripts" / "moe_impl.py"` → "scripts/moe_impl.py"
        for m in re.finditer(r'(["\'])([^"\']+)\1\s*/\s*(["\'])([^"\']+)\3', body):
            rels.append(m.group(2) + "/" + m.group(4))
        for m in re.finditer(r'(["\'])([^"\']+\.py)\1', body):
            rels.append(m.group(2))
        out = []
        for rel in rels:
            got = _resolve_impl_rel(ctx, rel)
            if got is not None and got not in out:
                out.append(got)
        return out
    return []


def _named_impl_candidates(ctx: dict, tag: str) -> list:
    """按 tag 命名找实现文件：`scripts/<tag>.py` / `baselines/<tag>.py` / `<tag>.py`。"""
    stems = (_tag_file(tag), _tag_suffix(tag))
    out = []
    for d in _impl_scan_dirs(ctx):
        for stem in stems:
            q = d / (stem + ".py")
            try:
                if q.is_file() and not q.is_symlink() and q not in out:
                    out.append(q)
            except OSError:
                continue
    return out


def _sha_scan_candidates(ctx: dict, tag: str, want_sha) -> list:
    """按账本 sha 反查实现文件（只扫明确目录顶层的 impl*/moe*/kernels*/<tag>）。"""
    if not want_sha:
        return []
    pats = (_tag_file(tag) + ".py", _tag_suffix(tag) + ".py",
            "impl*.py", "moe*.py", "kernels*.py")
    out, seen = [], set()
    for d in _impl_scan_dirs(ctx):
        for pat in pats:
            try:
                paths = sorted(d.glob(pat))
            except OSError:
                continue
            for q in paths:
                try:
                    if not q.is_file() or q.is_symlink():
                        continue
                    key = str(q.resolve())
                    if key in seen:
                        continue
                    if _sha256(q.read_bytes()) != want_sha:
                        continue
                except OSError:
                    continue
                seen.add(key)
                out.append(q)
    return out


def _entry_of_source(path: Path, default: str = "moe_layer") -> str:
    """从源码 AST 取入口函数名：优先 `moe_layer`，否则第一个 ≥4 参数的顶层函数。"""
    try:
        tree = ast.parse(_read_bytes(path, "冠军源码").decode("utf-8", "replace"))
    except (PersistError, SyntaxError, ValueError):
        return default
    funcs = [n for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if any(n.name == default for n in funcs):
        return default
    for n in funcs:
        nargs = len(n.args.args) + len(n.args.kwonlyargs)
        if nargs >= 4:
            return n.name
    return default


def _src_label(ctx: dict, path: Path) -> str:
    """源码来源的相对标签（证据用；落不进 attempt/skill 时退回绝对路径）。"""
    for root, label in ((ctx["attempt"], "attempt"), (ctx["skill"], "skill")):
        try:
            rel = path.resolve().relative_to(root.resolve())
            return "%s/%s" % (label, rel.as_posix())
        except (OSError, ValueError):
            continue
    return str(path)


def _resolve_delivery_shim(ctx: dict, path: Path, tag: str):
    """交付 shim → 真实实现体：`scripts/moe_layer_impl.py` 只是 exec 另一个文件。

    ## 为什么（真臂 attempt-24 恢复事故，2026-12-05 10:20）

    冠军源码定位选中了 arm 里的 `scripts/moe_layer_impl.py`（**交付入口 shim**：
    拼 `skill/Plugins/...` 路径再 exec 真正的 `baselines/<tag>.py`）。
    persist 把 shim 当实现写回仓库 → 在仓库里加载必失败
    （`FileNotFoundError: <card>/skill/Plugins/...`），且 shim 的 sha 与真实
    实现体的 sha 不同（证据链对不上）。判据：源码里同时出现 `exec_module`
    和 `"skill"` 路径拼接 → 视为 shim，改取 attempt 卡 `baselines/<tag>.py`。
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if "exec_module" not in text or "skill" not in text:
        return None
    for base in (ctx.get("attempt_card"), ctx.get("skill")):
        if not base:
            continue
        cand = Path(base) / "baselines" / (_tag_file(tag) + ".py")
        try:
            if cand.is_file() and cand.resolve() != path.resolve():
                return cand
        except OSError:
            continue
    return None


def _find_champion_source(ctx: dict, tag: str, base_ms=None):
    """定位冠军变体在 attempt 里的源码：账本 sha 命中 > loader 声明 > tag 命名。"""
    want = _ledger_impl_sha(ctx, tag, base_ms)
    want_sha = (want or {}).get("sha256")
    groups = (
        (0, _sha_scan_candidates(ctx, tag, want_sha)),
        (1, _declared_impl_candidates(ctx, tag)),
        (2, _named_impl_candidates(ctx, tag)),
    )
    scored, seen = [], set()
    for rank, group in groups:
        for q in group:
            try:
                key = str(q.resolve())
            except OSError:
                key = str(q)
            if key in seen:
                continue
            seen.add(key)
            scored.append((rank, q))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0])
    path = scored[0][1]
    how = ("ledger-sha", "_common-loader", "tag-name")[scored[0][0]]
    _body = _resolve_delivery_shim(ctx, path, tag)
    if _body is not None:
        # ★ 定位到的是交付 shim → 换成真实实现体（否则仓库里加载会失败）
        path, how = _body, how + "+shim-target"
    try:
        sha = _sha256(_read_bytes(path, "冠军源码"))
    except (PersistError, OSError):
        return None
    return {"path": path, "sha256": sha, "want_sha256": want_sha,
            "how": how,
            "sha_matches_ledger": (sha == want_sha) if want_sha else None}


def _validate_python_text(text: str, what: str) -> None:
    """语法校验（不执行）：`_common.py` 改完先过这关，过不了就不写。"""
    try:
        compile(text, "<%s>" % what, "exec")
    except (SyntaxError, ValueError) as e:
        raise PersistError("%s 语法校验失败（拒绝写入）：%s" % (what, e))


def _validate_python_file(path: Path) -> None:
    """落盘后再用 `python3 -m py_compile` 验一次。

    编译**临时副本**而不是卡内文件：直接 `py_compile` 会在卡里留 `__pycache__`，
    违反本模块「不把运行态写进卡」的约定。
    """
    import shutil
    import subprocess
    import sys
    exe = sys.executable or shutil.which("python3")
    if not exe:
        return                                    # 无解释器可用：内存 compile 已验过
    tmpdir = tempfile.mkdtemp(prefix=".persist-pycheck-")
    try:
        tmp = Path(tmpdir) / path.name
        tmp.write_bytes(_read_bytes(path, "待校验 .py"))
        r = subprocess.run([exe, "-m", "py_compile", str(tmp)],
                           capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise PersistError("`python3 -m py_compile` 校验失败（%s）：%s"
                               % (path, (r.stderr or r.stdout).strip()))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _common_registration_state(text: str, tag: str):
    """`_common.py` 里变体注册的三件事是否就位。

    返回 `{variants, loader, branch, normal}`；`_common.py` 语法坏了返回 None。
    """
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return None
    fn = "_load_" + _tag_suffix(tag)
    funcs = {n.name for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    variants = None
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "VARIANTS"
                   for t in node.targets):
            continue
        try:
            val = ast.literal_eval(node.value)
        except (ValueError, SyntaxError):
            val = None
        variants = list(val) if isinstance(val, (tuple, list)) else None
        break
    has_variant = (tag in variants) if variants is not None else \
        bool(re.search(r'["\']%s["\']' % re.escape(tag), text))
    has_loader = fn in funcs
    has_branch = re.search(r'\bif\s+name\s*==\s*(["\'])%s\1' % re.escape(tag),
                           text) is not None
    return {"variants": has_variant, "loader": has_loader, "branch": has_branch,
            "normal": bool(has_variant and has_loader and has_branch)}


def _loader_source(fn_name: str, impl_file: str, entry: str, tag: str) -> str:
    """生成 `_load_<tag>()` 追加块（照现有 `_load_impl_a` 的写法）。"""
    mod = "_" + _tag_suffix(tag)
    return (
        "\n\n"
        "def %s():\n"
        "    \"\"\"冠军变体 %s：由 persist 从 attempt 源码持久化（baselines/%s）。\"\"\"\n"
        "    import importlib.util as _ilu\n"
        "    import sys as _s\n"
        "    from pathlib import Path as _P\n"
        "\n"
        "    base = _P(__file__).resolve().parent / \"baselines\"\n"
        "    if str(base) not in _s.path:\n"
        "        _s.path.insert(0, str(base))      # 实现可能依赖同目录的 kernels.py\n"
        "    spec = _ilu.spec_from_file_location(%s, base / %s)\n"
        "    m = _ilu.module_from_spec(spec)\n"
        "    _s.modules[%s] = m\n"
        "    spec.loader.exec_module(m)\n"
        "    return lambda *a, **kw: m.%s(*a)\n"
        % (fn_name, tag, impl_file, json.dumps(mod), json.dumps(impl_file),
           json.dumps(mod), entry)
    )


def _edit_common_text(text: str, tag: str, impl_file: str, entry: str):
    """**只追加**地改 `_common.py`：VARIANTS 条目 + get_runner 分支 + `_load_<tag>`。

    返回 `(新文本, 改动列表)`；已就位的部分跳过（幂等）。找不到锚点抛 PersistError
    （调用方转成 skipped，**不写坏文件**、也不让整轮 persist 失败）。
    **不删除/不改写已有行**：单行 `VARIANTS` 是「在开括号后插入一条」，其余都是
    整行插入。
    """
    state = _common_registration_state(text, tag)
    if state is None:
        raise PersistError("`_common.py` 不是合法 Python，拒绝在坏文件上追加")
    if state["normal"]:
        return text, []
    changes = []
    lines = text.splitlines(True)
    tree = ast.parse(text)
    inserts = []          # [(插入位置（0-based 行号）, 文本块)]，从后往前应用
    fn_name = "_load_" + _tag_suffix(tag)
    tag_lit = json.dumps(tag, ensure_ascii=False)

    # ── ① VARIANTS 里加一条
    if not state["variants"]:
        variants_node = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "VARIANTS"
                    for t in node.targets):
                variants_node = node
                break
        if variants_node is None:
            raise PersistError("找不到 `VARIANTS = ...` 赋值，无法注册变体 %r" % tag)
        value = variants_node.value
        if not isinstance(value, (ast.Tuple, ast.List)):
            raise PersistError("`VARIANTS` 不是元组/列表字面量，拒绝猜测式追加")
        i0 = variants_node.lineno - 1
        multi = getattr(variants_node, "end_lineno", variants_node.lineno) != variants_node.lineno
        if multi:
            if not lines[i0].endswith("\n"):
                lines[i0] += "\n"
            ind = re.match(r'^([ \t]*)', lines[i0]).group(1) + "    "
            inserts.append((i0 + 1, ind + tag_lit + ",\n"))
        else:
            line = lines[i0]
            m = re.search(r'VARIANTS[ \t]*=[ \t]*[\(\[]', line)
            if m is None:
                raise PersistError("`VARIANTS` 同一行解析失败，拒绝猜测式追加")
            pos = m.end() - 1                      # 开括号位置
            lines[i0] = line[:pos + 1] + tag_lit + ", " + line[pos + 1:]
        changes.append("VARIANTS")

    # ── ② get_runner 里加分支
    if not state["branch"]:
        gr = None
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                    and node.name == "get_runner":
                gr = node
                break
        if gr is None:
            raise PersistError("找不到 `get_runner`，无法挂 `%s()` 分支" % fn_name)
        anchor = None
        for stmt in gr.body:
            if isinstance(stmt, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "p" for t in stmt.targets):
                anchor = stmt
                break
        if anchor is None:
            anchor = gr.body[0]
        base_ind = re.match(r'^([ \t]*)', lines[anchor.lineno - 1]).group(1)
        block = (base_ind + "if name == " + tag_lit + ":\n"
                 + base_ind + "    return " + fn_name + "()\n")
        inserts.append((anchor.end_lineno, block))
        changes.append("get_runner")

    # ── ③ 文件末尾追加 `_load_<tag>()`
    if not state["loader"]:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        inserts.append((len(lines), _loader_source(fn_name, impl_file, entry, tag)))
        changes.append(fn_name)

    for idx, chunk in sorted(inserts, key=lambda x: x[0], reverse=True):
        lines.insert(idx, chunk)
    new_text = "".join(lines)

    # 语义复核：三件事真的都就位（防止「写了但没生效」）
    check = _common_registration_state(new_text, tag)
    if not (check and check["normal"]):
        raise PersistError("追加后复核失败（VARIANTS / get_runner / %s 未全部就位）"
                           % fn_name)
    return new_text, changes


def _register_champion_in_common(ctx: dict, tag: str, impl_file: str,
                                 entry: str) -> dict:
    """在卡内 `_common.py` 注册冠军变体（幂等、备份、py_compile；只追加）。"""
    tgt = ctx["card_dir"] / COMMON_NAME
    text = None
    base_from = None
    if tgt.is_file():
        text = _read_text(tgt, "仓库卡 _common.py")
        base_from = "repo"
    else:
        src = ctx["attempt_card"] / COMMON_NAME
        if src.is_file():
            text = _read_text(src, "attempt 卡 _common.py")
            base_from = "attempt"          # 仓库卡缺 _common.py：先带进来再注册
    if text is None:
        ctx["skipped"].append({
            "what": "champion_registry",
            "reason": "目标卡与 attempt 卡都没有 _common.py，无法注册变体 %r"
                   "（源码 / variants 注册文件照写）" % tag})
        return {"status": "absent", "changes": [], "backup": None,
                "path": str(tgt), "base_from": None}
    try:
        new_text, changes = _edit_common_text(text, tag, impl_file, entry)
    except PersistError as e:
        ctx["skipped"].append({
            "what": "champion_registry",
            "reason": "自动追加 _common.py 失败（%s）—— 源码与 variants 已落盘，"
                   "_common.py 未改（请人工注册变体）" % e})
        return {"status": "skipped", "changes": [], "reason": str(e),
                "path": str(tgt), "base_from": base_from}
    if not changes:
        return {"status": "no-op", "changes": [], "path": str(tgt),
                "base_from": base_from, "backup": None}
    _validate_python_text(new_text, "卡内 _common.py（追加变体 %r 后）" % tag)
    if ctx["dry_run"]:
        return {"status": "would-write", "changes": changes, "path": str(tgt),
                "base_from": base_from, "backup": None}
    backup = None
    if tgt.is_file():
        backup = tgt.with_name("%s.bak-persist-%s"
                              % (tgt.name, _safe_name(ctx["persist_ts"])))
        if not backup.is_file():
            _write_bytes(backup, _read_bytes(tgt, "仓库卡 _common.py"))
    _write_bytes(tgt, new_text.encode("utf-8"))
    _validate_python_file(tgt)               # 落盘后 py_compile 终验
    return {"status": "written", "changes": changes, "path": str(tgt),
            "base_from": base_from, "backup": str(backup) if backup else None}


def _champion_pipeline(ctx: dict, tag: str, base_doc: dict,
                       candidate_purpose: str = "calibration") -> dict:
    """B4 主体：定位源码 → 复制进卡 → 写注册文件 → 注册 `_common.py`。"""
    ms = base_doc.get("ms")
    base_ts = base_doc.get("ts")
    found = _find_champion_source(ctx, tag, ms)
    if found is None:
        # 找不到源码**不是错误**：冠军可能就是 `_common.py` 里的内联变体（本来就能跑），
        # 或源码没落在 attempt 里。只记 skipped，绝不能拖垮整轮 persist。
        ctx["skipped"].append({
            "what": "champion",
            "reason": "找不到冠军源码 %r（查过 attempt 的 scripts/ baselines/ 与 "
                   "_common.py::_load_%s）—— 变体持久化跳过，不影响其它写回"
                   % (tag, _tag_suffix(tag))})
        return {"status": "skipped", "tag": tag, "reason": "找不到冠军源码",
                "ms": ms, "source": None}

    src = found["path"]
    src_bytes = _read_bytes(src, "冠军源码")
    tag_file = _tag_file(tag)
    impl_file = tag_file + ".py"
    impl_rel = (BASELINES_REL / impl_file).as_posix()      # baselines/<tag>.py
    entry = _entry_of_source(src)

    # ① 源码副本（原字节保真；内容相同即跳过 → 幂等）
    tgt_impl = ctx["card_dir"] / BASELINES_REL / impl_file
    impl_written = False
    same = tgt_impl.is_file() and _read_bytes(tgt_impl, "仓库卡变体源码") == src_bytes
    if not same:
        if tgt_impl.is_file():
            ctx["warnings"].append(
                "baselines/%s 已存在且内容不同；按本轮新晋升的冠军（%r）覆盖"
                % (impl_file, tag))
        if not ctx["dry_run"]:
            _write_bytes(tgt_impl, src_bytes)
        impl_written = True

    # ② 注册文件（内容确定：ts 取 base.ts，不取当前时间 → 重复写回字节不变）
    variant_doc = {
        "tag": tag,
        "impl_path": impl_rel,
        "entry": entry,
        "sha256": found["sha256"],
        "ms": ms,
        "source": CHAMPION_SOURCE,
        "ts": base_ts,
    }
    tgt_var = ctx["card_dir"] / VARIANTS_REL / (tag_file + ".json")
    var_bytes = (json.dumps(variant_doc, ensure_ascii=False, indent=2)
                 + "\n").encode("utf-8")
    variants_written = False
    if not (tgt_var.is_file()
            and _read_bytes(tgt_var, "变体注册") == var_bytes):
        if not ctx["dry_run"]:
            _write_bytes(tgt_var, var_bytes)
        variants_written = True

    # ③ `_common.py` 注册（只追加；失败也只 skipped）
    common = _register_champion_in_common(ctx, tag, impl_file, entry)

    # ④ 候选条目（D25 第二半：不回写队列 → 引擎拒跑自己的冠军）
    cand = _ensure_candidate_entry(ctx, tag, ms, purpose=candidate_purpose)

    if found["sha_matches_ledger"] is False:
        ctx["warnings"].append(
            "冠军源码 %s 的 sha256 与账本 five_tuple.impl_sha256 不一致"
            "（源码可能在测量后又改过）" % src)
    if (impl_written or variants_written or common.get("changes")
            or cand.get("written")):
        status = "would-write" if ctx["dry_run"] else "written"
    else:
        status = "no-op"
    return {
        "status": status,
        "tag": tag,
        "ms": ms,
        "impl_path": impl_rel,
        "entry": entry,
        "sha256": found["sha256"],
        "impl_written": impl_written,
        "variants_written": variants_written,
        "common": common,
        "candidate_entry": cand,
        "how": found["how"],
        "sha_matches_ledger": found["sha_matches_ledger"],
        "source": _src_label(ctx, src),
    }


def _infer_action_class(ctx: dict, tag: str):
    """从变体实现源码推断 `action_class`（persist 自动条目用）。

    真臂 attempt-29 后冠军复测被天花板动作类门拒：「未声明 action_class，
    天花板约束无法生效」→ **冠军自己没法被复测**（证据链断在认证环节）。
    自动条目不能靠人补；按实现源码特征推断，判不出返回 None（不猜）。
    """
    impl = ctx["card_dir"] / "baselines" / (_tag_file(tag) + ".py")
    try:
        text = impl.read_text(encoding="utf-8", errors="replace").lower()
    except OSError:
        return None
    rules = (
        ("improve-locality", ("kpack", "k_pack", "swizzle", "dot layout",
                              "mfma layout", "lds_")),
        ("precision-drop", ("v_rcp", "fastmath", "approx", "rcp_f32",
                            "fdiv fast")),
        ("raise-concurrency", ("num_warps", "maxnreg", "occupancy",
                               "resident_cta")),
        ("pipeline-depth", ("num_stages", "prefetch", "pipeline_depth")),
    )
    for cls, keys in rules:
        if any(k in text for k in keys):
            return cls
    return None


def _ensure_candidate_entry(ctx: dict, tag: str, ms=None,
                            purpose: str = "calibration") -> dict:
    """在 `<卡>/candidates.yaml` 补一条 calibration 候选（幂等、只追加）。

    ## 为什么（D25 第二半，真臂 attempt-13 实测 2026-12-05）

    persist 回写写了 `baselines/<tag>.py` + `variants/<tag>.json` +
    `_common.py` 注册，但**没写候选条目** → 引擎拒跑自己的冠军：
    「不在 candidates.yaml 的队列里」；agent 只能现场补 direction/expect/
    action_class 才能测（实测约 2 分钟）。
    `loop.py run` 现在有运行时兜底（自动合成 calibration 候选），
    但**卡上的数据才是真状态** —— 回写时就该写全，不该靠下游兜。

    语义边界：`purpose=calibration`、`counts_as_optimization=false`、
    `source=persist:champion` —— 不声称优化收益、不消耗方向预算。
    只追加（不重排、不改已有行、不 safe_dump 破坏注释）。
    """
    yaml_path = Path(ctx["card_dir"]) / "candidates.yaml"
    if not yaml_path.is_file():
        ctx["skipped"].append({"what": "candidate_entry",
                               "reason": "卡内没有 candidates.yaml，无法补候选条目"})
        return {"status": "absent", "path": str(yaml_path), "written": False}
    text = _read_text(yaml_path, "仓库卡 candidates.yaml")
    try:
        import yaml
        doc = yaml.safe_load(text) or {}
    except Exception as e:                               # noqa: BLE001
        ctx["warnings"].append("candidates.yaml 解析失败，跳过候选条目：%s" % e)
        return {"status": "error", "reason": str(e), "written": False}
    if not isinstance(doc, dict):
        return {"status": "error", "reason": "candidates.yaml 不是 mapping",
                "written": False}
    for c in (doc.get("candidates") or []):
        if isinstance(c, dict) and str(c.get("id")) == str(tag):
            ctx["skipped"].append({
                "what": "candidate_entry",
                "reason": "候选 %r 已在队列里（幂等，不重复追加）" % tag})
            return {"status": "no-op", "path": str(yaml_path), "written": False}
    dirs = {str(x.get("id")) for x in (doc.get("directions") or [])
            if isinstance(x, dict)}
    direction = "baseline" if "baseline" in dirs else (
        sorted(dirs)[0] if dirs else "baseline")
    # 归因门要 class（direction=baseline 不在 surfaces.yaml）—— 取 bound 允许的第一类
    _cls = "residency"
    try:
        import yaml as _yaml2
        _base = (Path(__file__).resolve().parents[1] / "skills" / "auto-iteration"
                 / "references" / "bound-to-class.yaml")
        _b2c = (_yaml2.safe_load(_base.read_text(encoding="utf-8")) or {})
        _bound = str((doc.get("bottleneck") or {}).get("bound") or "")
        _classes = (((_b2c.get("bound_to_class") or {}).get(_bound) or {})
                    .get("classes") or [])
        if _classes:
            _cls = sorted(_classes)[0]
    except Exception:                                    # noqa: BLE001
        _cls = "residency"
    _cls_ac = _infer_action_class(ctx, tag)
    entry = {
        "id": str(tag), "variant": str(tag), "status": "pending", "priority": 1,
        "direction": direction, "class": _cls,
        "action_class": _cls_ac, "purpose": str(purpose),
        "source": "persist:champion", "counts_as_optimization": False,
        "expect": "certify：persist 回写的冠军变体（不声称新收益）",
        "cost_account": {
            "saves": "不声称收益（certify 用途）",
            "adds": "无：直接跑已持久化变体，不改代码",
            "fits": "不适用", "verdict": "neutral",
            "basis": "persist 回写冠军变体时自动登记（D25 第二半）",
        },
        "change_scope": "不改代码：直接跑 _common.VARIANTS 里已登记的 %s" % tag,
        "expected_evidence": "runs/loop 里出现 tag=%s 的同批 A/B 实测" % tag,
        "precise_target_evidence": "runs/loop/*.jsonl 里 tag=%s 的 cand_ms/base_ms" % tag,
        "_auto_synth": True,
    }
    # 文本插入：找 `candidates:` 顶层行，按首个子项缩进插入（不重排其它段）
    lines = text.splitlines(True)
    idx = None
    import re as _re2
    for i, ln in enumerate(lines):
        # 支持块式 `candidates:` 与内联空表 `candidates: []`
        if _re2.match(r"^\s*candidates:\s*(\[\s*\])?\s*$", ln.rstrip("\n")):
            idx = i
            break
    # 内联空表补成块式头，后续插列表项才不会写出 `candidates: []- id: ...`
    if idx is not None and lines[idx].strip() != "candidates:":
        lines[idx] = "candidates:\n"
    if idx is None:
        ctx["warnings"].append("candidates.yaml 找不到 `candidates:` 段，跳过候选条目")
        return {"status": "absent", "reason": "no candidates section",
                "written": False}
    indent = "  "
    for ln in lines[idx + 1:]:
        s2 = ln.strip()
        if not s2:
            continue
        if s2.startswith("- "):
            indent = ln[: len(ln) - len(ln.lstrip())]
            break
        if not s2.startswith("-"):
            break                       # 到下一个顶层键了
    import json as _json
    body = [
        '%s- id: %s\n' % (indent, _json.dumps(entry["id"], ensure_ascii=False)),
        '%s  variant: %s\n' % (indent, _json.dumps(entry["variant"], ensure_ascii=False)),
        '%s  status: pending\n' % indent,
        '%s  priority: 1\n' % indent,
        '%s  direction: %s\n' % (indent, _json.dumps(entry["direction"], ensure_ascii=False)),
        '%s  class: %s\n' % (indent, _json.dumps(entry["class"], ensure_ascii=False)),
        (('%s  action_class: %s\n'
          % (indent, _json.dumps(entry["action_class"], ensure_ascii=False)))
         if entry.get("action_class") else ""),
        '%s  purpose: %s\n' % (indent, _json.dumps(str(purpose), ensure_ascii=False)),
        '%s  source: %s\n' % (indent, _json.dumps(entry["source"], ensure_ascii=False)),
        '%s  counts_as_optimization: false\n' % indent,
        '%s  expect: %s\n' % (indent, _json.dumps(entry["expect"], ensure_ascii=False)),
        '%s  cost_account:\n' % indent,
        '%s    saves: %s\n' % (indent, _json.dumps(entry["cost_account"]["saves"], ensure_ascii=False)),
        '%s    adds: %s\n' % (indent, _json.dumps(entry["cost_account"]["adds"], ensure_ascii=False)),
        '%s    fits: %s\n' % (indent, _json.dumps(entry["cost_account"]["fits"], ensure_ascii=False)),
        '%s    verdict: neutral\n' % indent,
        '%s    basis: %s\n' % (indent, _json.dumps(entry["cost_account"]["basis"], ensure_ascii=False)),
        '%s  change_scope: %s\n' % (indent, _json.dumps(entry["change_scope"], ensure_ascii=False)),
        '%s  expected_evidence: %s\n' % (indent, _json.dumps(entry["expected_evidence"], ensure_ascii=False)),
        '%s  precise_target_evidence: %s\n' % (indent, _json.dumps(entry["precise_target_evidence"], ensure_ascii=False)),
    ]
    lines[idx + 1: idx + 1] = body
    new_text = "".join(lines)
    try:
        import yaml as _y
        back = _y.safe_load(new_text) or {}
        ids = [str(c.get("id")) for c in (back.get("candidates") or [])
               if isinstance(c, dict)]
        if str(tag) not in ids:
            raise ValueError("追加后校验找不到 id=%r" % tag)
    except Exception as e:                               # noqa: BLE001
        ctx["warnings"].append("候选条目追加后 YAML 校验失败（已放弃写入）：%s" % e)
        return {"status": "error", "reason": str(e), "written": False}
    if ctx.get("dry_run"):
        return {"status": "would-write", "path": str(yaml_path), "written": True,
                "id": str(tag)}
    backup = yaml_path.with_name("%s.bak-persist-%s"
                                 % (yaml_path.name, _safe_name(ctx["persist_ts"])))
    if not backup.is_file():
        _write_bytes(backup, _read_bytes(yaml_path, "仓库卡 candidates.yaml"))
    _write_bytes(yaml_path, new_text.encode("utf-8"))
    return {"status": "written", "path": str(yaml_path), "written": True,
            "id": str(tag), "backup": str(backup)}


def _persist_champion_variant(ctx: dict, base_doc: dict) -> dict:
    """B4：晋升成功时把冠军变体**源码**持久化进卡（幂等；找不到源码只 skipped）。

    写失败是真错误（显式进 `errors`），但**只影响冠军持久化这一步**：base.json
    的写回已经成功，不让它被回滚/误判。找不到源码 → `skipped`，`ok` 仍为 True。
    """
    tag = str(base_doc.get("base") or base_doc.get("source_tag") or "").strip()
    if not tag:
        ctx["skipped"].append({
            "what": "champion",
            "reason": "base.json 没有 base/source_tag，无法定位冠军变体源码"})
        return {"status": "skipped", "tag": None, "reason": "base.json 没有冠军 tag"}
    try:
        return _champion_pipeline(ctx, tag, base_doc)
    except (PersistError, OSError) as e:
        ctx["errors"].append({"what": "champion",
                              "reason": "冠军变体持久化失败：%s" % e})
        return {"status": "error", "tag": tag, "reason": str(e)}


def _load_brief_script(repo: Path):
    """按路径加载 `scripts/brief.py`（不 import 包：scripts/ 不是包）。

    加载失败返回 None —— 老仓库/裁剪副本里可能没有这个脚本，那不是错误。
    """
    p = Path(repo) / "scripts" / "brief.py"
    if not p.is_file():
        return None
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_op_brief", str(p))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:                            # noqa: BLE001
        return None


def _set_refutes_text(text: str, direction: str, target_n: int,
                      sealed: bool) -> tuple:
    """把文本里 direction 的 refutes 设为 target_n（内联/块式两种写法）。

    与 `loop._bump_direction_in_text` 同一格式口径（改动格式时两处同步）；
    这里只做「设值」，幂等。返回 `(new_text, ok)`。
    """
    import re as _re
    pat = _re.compile(
        r"(\{[^}\n]*?\bid:\s*[\"']?%s[\"']?[^}\n]*?\brefutes:\s*)(\d+)"
        % _re.escape(direction))
    m = pat.search(text)
    if m:
        text = text[:m.start(2)] + str(target_n) + text[m.end(2):]
        if sealed:
            end = text.find("}", m.start())
            seg = text[m.start(): end if end != -1 else len(text)]
            seg2 = _re.sub(r"(\bstatus:\s*[\"']?)open", r"\1exhausted", seg, count=1)
            text = text[:m.start()] + seg2 + text[(end if end != -1 else len(text)):]
        return text, True
    lines = text.splitlines(keepends=True)
    start = None
    for i, ln in enumerate(lines):
        if _re.match(r"^\s*-\s*id:\s*[\"']?%s[\"']?\s*$" % _re.escape(direction), ln):
            start = i
            break
    if start is None:
        return text, False
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if _re.match(r"^\s*-\s", lines[j]) or (lines[j] and not lines[j][0].isspace()):
            end = j
            break
    block = lines[start:end]
    ok = False
    for k, ln in enumerate(block):
        m2 = _re.search(r"(\brefutes:\s*)(\d+)", ln)
        if m2:
            block[k] = ln[:m2.start(2)] + str(target_n) + ln[m2.end(2):]
            ok = True
            break
    if not ok:
        return text, False
    if sealed:
        for k, ln in enumerate(block):
            if _re.search(r"\bstatus:\s*[\"']?open", ln):
                block[k] = _re.sub(r"(\bstatus:\s*[\"']?)open", r"\1exhausted",
                                   ln, count=1)
                break
    lines[start:end] = block
    return "".join(lines), True


def _step_direction_counts(ctx: dict) -> dict:
    """把 attempt 卡的 `direction.refutes/status` 合并回**仓库卡**（只增不减）。

    ## 为什么（2026-12-05 真臂实证）

    方向证伪回写发生在 attempt 卡；不写回仓库卡的话每轮 persist 后计数归零
    → 「P0–P4 覆盖 / 方向预算」下一轮全丢（P2 被证伪 9 次仍显示 refutes=0）。

    语义：按 direction id 取 `refutes = max(attempt, repo)`；任一 exhausted 或
    refutes ≥ 2 → exhausted。**不动**候选列表/其它段/注释（文本级设值 + YAML 校验）。
    """
    import yaml as _yaml
    src = Path(ctx["attempt_card"]) / "candidates.yaml"
    dst = Path(ctx["card_dir"]) / "candidates.yaml"
    if not src.is_file() or not dst.is_file():
        return {"status": "absent"}
    try:
        sdoc = _yaml.safe_load(_read_text(src, "attempt candidates.yaml")) or {}
        ddoc = _yaml.safe_load(_read_text(dst, "仓库卡 candidates.yaml")) or {}
    except Exception as e:                               # noqa: BLE001
        ctx["warnings"].append("direction_counts: YAML 解析失败：%s" % e)
        return {"status": "error", "reason": str(e)}
    sdirs = {str(x.get("id")): x for x in (sdoc.get("directions") or [])
             if isinstance(x, dict)}
    ddirs = {str(x.get("id")): x for x in (ddoc.get("directions") or [])
             if isinstance(x, dict)}
    text = _read_text(dst, "仓库卡 candidates.yaml")
    merged = {}
    max_refutes = 2                    # 与 loop.MAX_DIRECTION_REFUTES 同值
    for did, src_d in sdirs.items():
        d = ddirs.get(did) or {}
        s_n = int(src_d.get("refutes") or 0)
        d_n = int(d.get("refutes") or 0)
        s_sealed = str(src_d.get("status") or "") == "exhausted"
        d_sealed = str(d.get("status") or "") == "exhausted"
        target = max(s_n, d_n)
        sealed = s_sealed or d_sealed or target >= max_refutes
        changed = target > d_n or (sealed and not d_sealed)
        if not changed:
            continue
        if ctx.get("dry_run"):
            merged[did] = {"refutes": target, "sealed": sealed, "dry_run": True}
            continue
        new_text, ok = _set_refutes_text(text, did, target, sealed)
        if ok:
            text = new_text
            merged[did] = {"refutes": target, "sealed": sealed}
    if merged and not ctx.get("dry_run"):
        try:
            _yaml.safe_load(text)
        except Exception as e:                           # noqa: BLE001
            ctx["warnings"].append("direction_counts 写回前校验失败：%s" % e)
            return {"status": "error", "reason": str(e)}
        _write_bytes(dst, text.encode("utf-8"))
    if not merged:
        return {"status": "no-op", "merged": {}}
    return {"status": str("would-write" if ctx.get("dry_run") else "written"),
            "merged": merged}


_FASTSTART_BEGIN = "<!-- auto:begin faststart -->"
_FASTSTART_END = "<!-- auto:end faststart -->"


def _render_faststart(ctx: dict) -> str:
    """从 `nextstep.plan_next` 生成「本轮第一件事」块（失败返回空串，不阻塞）。

    慢的根因（attempt-37 实测）：brief 是**状态快照**，agent 还得自己
    「读 brief → 跑 next → 读文档」才能知道第一步；前 5 分钟 60 次工具调用、
    0 条记录。把 next 的结论直接钉在 brief 最顶部，agent 抄命令即可。
    """
    import contextlib
    import importlib.util as _ilu
    import io as _io

    eng = Path(__file__).resolve().parent
    try:
        spec = _ilu.spec_from_file_location("_faststart_ns", str(eng / "nextstep.py"))
        ns = _ilu.module_from_spec(spec)
        spec.loader.exec_module(ns)
        with contextlib.redirect_stdout(_io.StringIO()):
            plan = ns.plan_next(ctx["card_dir"]) or {}
    except Exception as e:                               # noqa: BLE001
        return "<!-- faststart 生成失败：%s -->\n" % type(e).__name__
    det = plan.get("detail") or {}
    lines = ["## ⚡ 本轮第一件事（自动生成：照做，不要先通读其它文档）", ""]
    lines.append("- 任务类型：`%s`%s" % (
        plan.get("task_type") or "?",
        (" · tag=`%s`" % det.get("tag")) if det.get("tag") else ""))
    why = str(plan.get("why") or "").strip()
    if why:
        lines.append("- 为什么：%s" % why[:400])
    cmd = str(plan.get("cmd") or "").strip()
    if cmd:
        lines += ["", "```bash", cmd, "```"]
    fl = det.get("fast_lane") or {}
    if fl:
        lines += ["", "**快速公路**（变体/候选已预置，只需实现 kernel 体）："]
        if fl.get("kernel_file"):
            lines.append("- 实现文件：`%s`" % fl["kernel_file"])
        if fl.get("build"):
            lines.append("- 编译：`%s`" % fl["build"])
        if fl.get("run"):
            lines.append("- 跑：`%s`" % fl["run"])
        if fl.get("note"):
            lines.append("- 说明：%s" % fl["note"])
    steps = plan.get("manual_steps") or []
    if steps:
        lines += ["", "**步骤**："]
        lines += ["%d. %s" % (i + 1, str(x)) for i, x in enumerate(steps[:8])]
    # 硬约束与禁止事项
    try:
        _esc = _ilu.spec_from_file_location("_faststart_esc",
                                            str(eng / "escalation.py"))
        esc = _ilu.module_from_spec(_esc)
        _esc.loader.exec_module(esc)
        rep = esc.escalation_report(ctx["card_dir"]) or {}
        lang = str(rep.get("required_language") or "")
        lvl = str(rep.get("required_level") or "")
        if lang or lvl:
            lines += ["", "**硬约束**：%s%s" % (
                ("最低可做层 `%s`；" % lvl) if lvl else "",
                ("要求语言 `%s`" % lang) if lang else "")]
    except Exception:                                    # noqa: BLE001
        pass
    # 已证伪方向（别重试）：把 candidates.refuted 的最近几条印在顶部
    try:
        _ref = []
        _cdoc = None
        try:
            import yaml as _yaml
            _cdoc = _yaml.safe_load(
                (Path(ctx["card_dir"]) / "candidates.yaml").read_text(
                    encoding="utf-8"))
        except Exception:                                # noqa: BLE001
            _cdoc = None
        for x in ((_cdoc or {}).get("refuted") or [])[-6:]:
            if isinstance(x, dict):
                _t = str(x.get("tag") or x.get("id") or "")[:40]
                _w = str(x.get("why") or x.get("reason") or "")[:60]
                if _t:
                    _ref.append("%s（%s）" % (_t, _w) if _w else _t)
        if _ref:
            lines += ["", "**已证伪·别重试**：" + "；".join(_ref)]
    except Exception:                                    # noqa: BLE001
        pass
    # 优化策略（按 baseline 分情况：CUDA/hipBLAS/native 不强制换语言）
    try:
        import importlib.util as _ilu_s
        _sp = _ilu_s.spec_from_file_location(
            "_faststart_strategy", str(eng / "strategy.py"))
        _st = _ilu_s.module_from_spec(_sp)
        _sp.loader.exec_module(_st)
        _d = _st.detect(ctx["card_dir"])
        lines += ["", "**优化策略**：%s（baseline 后端=%s，%s）—— %s"
                  % (_d.get("strategy"), _d.get("backend"),
                     "util=%s" % ((_d.get("performance") or {}).get("util")),
                     _d.get("why") or "")]
    except Exception:                                    # noqa: BLE001
        pass
    lines += ["", "**卡目录**：`skill/Plugins/ops/skills/op-moe-layer-l1`"
              "（任务名 `moe-layer-l1-opt` **不是**卡名；不要自建 card / 不要用任务名当卡）"]
    lines += ["", "**实现边界**：只允许**分段替换**冠军链（combine HIP 已有 → gemm1/gemm2）；"
              "**禁止整层重写成 dense-8×/rocBLAS 版**（8 倍算力，attempt-46 实测 7.1× 慢），"
              "也禁止用默认库 GEMM 顶替现有 Triton 段。"]
    if str(det.get("tag") or "") == "impl-hip-gemm1":
        lines += ["", "**gemm1 实现要点**（照做，不要整层重写）：",
                  "- 只改 `kernels/moe_ops.cpp` 的 gemm1 段：BM128/BN128/**BK32 双缓冲**"
                  "（LDS 32KB 保持 2 CTA/CU）、`mfma_16x16x16`、K-major 读 LDS、"
                  "SwiGLU epilogue 用 fast sigmoid",
                  "- `_common.py` 注册 `VARIANTS[\"impl-hip-gemm1\"]`（ctypes 读 "
                  "`kernels/libmoe_ops.so` 的 `moe_forward`）",
                  "- **async copy 是硬要求**：global→LDS 用 `buffer_load … lds` / "
                  "`global_load_lds` 直写 LDS 做双缓冲；**不要 VGPR 暂存**"
                  "（attempt-52 实测 66 VGPR→1 CTA/CU、gemm1 160µs vs Triton 99µs）",
                  "- 验收：先看 `residency=2 CTA/CU`（≤64 VGPR/32KB LDS）→ gemm1 "
                  "**≤0.75x**（≈72µs）或整层 **<0.15696 ms** → PMC "
                  "`SQ_WAIT_INST_LDS/SQ_INSTS_LDS` ≤1.5",
                  "- 参考 `kernels/GEMM1-HIP-PLAN.md` + `kernels/COMPILE-FAQ.md`"]
    lines += ["", "**速查卡**：`kernels/QUICKSTART.md`（三步命令+契约+禁止项，"
              "先看这页，再决定要不要读别的）"]
    lines += ["", "**不许**：① 重跑已测过的基线（账本里有）；② 用 lightop 换库/基线复测"
              "代替 HIP；③ 通读 docs/judgment / 引擎源码（本简报已汇总）；"
              "④ 自己写 /tmp 脚本代替引擎工具；⑤ 用 `2>/dev/null` 吞错误。"]
    return "\n".join(lines).rstrip() + "\n"


def _inject_faststart(text: str, block: str) -> str:
    """把 faststart 块插到简报最顶部（标题之后）；已有则替换。"""
    if not block:
        return text
    wrapped = _FASTSTART_BEGIN + "\n" + block + _FASTSTART_END + "\n"
    i, j = text.find(_FASTSTART_BEGIN), text.find(_FASTSTART_END)
    if i != -1 and j != -1 and j > i:
        return text[:i] + wrapped + text[j + len(_FASTSTART_END):].lstrip("\n")
    # 插到第一个标题行之后
    lines = text.splitlines(keepends=True)
    for k, ln in enumerate(lines):
        if ln.startswith("# "):
            return "".join(lines[:k + 1]) + "\n" + wrapped + "".join(lines[k + 1:])
    return wrapped + text


def _apply_faststart(ctx: dict, target: Path) -> bool:
    """把「本轮第一件事」块写进简报（**独立于 update_card**：brief 的 80 行
    上限会拒绝重渲染，但顶部行动块必须能更新）。返回是否真的改了文件。"""
    try:
        cur = _read_bytes(target, "简报").decode("utf-8", "replace")
        fs = _render_faststart(ctx)
        new = _inject_faststart(cur, fs).encode("utf-8")
        if new != cur.encode("utf-8"):
            _write_bytes(target, new)
            return True
    except Exception as e:                               # noqa: BLE001
        ctx["warnings"].append("brief faststart 注入失败：%s" % e)
    return False


def _step_roofline(ctx: dict) -> dict:
    """把账本最快成绩同步进 roofline.achieved_tf（修「判据永远 short」）。

    根因：perf_targets 分母读 roofline.achieved_tf，roofline 只在 derive 时写；
    derive 需要 roofline_inputs.measured_us，而该输入没有任何调用点 →
    账本里更快的成绩从未反映，gate 永远 short（真臂 attempt-28~43 同一句提示）。
    """
    import importlib.util as _ilu
    eng = Path(__file__).resolve().parent
    try:
        spec = _ilu.spec_from_file_location("_persist_pt", str(eng / "perf_targets.py"))
        pt = _ilu.module_from_spec(spec)
        spec.loader.exec_module(pt)
        return pt.sync_achieved_from_ledger(ctx["card_dir"])
    except Exception as e:                               # noqa: BLE001
        ctx["warnings"].append("roofline 同步失败（不影响写回）：%s" % e)
        return {"status": "error", "reason": str(e)}


def _step_brief(ctx: dict) -> dict:
    """brief：用**卡里已有的数据**重新派生 `knowledge/brief.md` 的 auto 区。

    幂等：同状态渲染结果逐字节相同 → 不写盘、报 `no-op`。
    不新建：卡里没有 brief.md → `absent`（**不是错误**，只是这张卡还没立简报）。
    人工区保护由 `brief.update_card` 内部保证（渲染前后 sha256 比对）。
    """
    card_dir = ctx["card_dir"]
    target = card_dir / KNOWLEDGE_REL / "brief.md"
    if not target.is_file():
        ctx["skipped"].append({
            "what": "brief",
            "reason": "卡里没有 knowledge/brief.md（简报是人立的资产，不自动新建）"})
        return {"status": "absent", "wrote": False, "lines": None}

    mod = _load_brief_script(ctx["repo_root"])
    if mod is None:
        # 脚本缺失不是「简报过期」，但也不能假装成功
        ctx["warnings"].append(
            "scripts/brief.py 不存在或加载失败，本轮跳过简报刷新：%s" % target)
        return {"status": "unavailable", "wrote": False, "lines": None}

    before = _read_bytes(target, "仓库 brief")
    try:
        res = mod.update_card(card_dir, repo_root=ctx["repo_root"])
    except Exception as e:                        # noqa: BLE001
        ctx["warnings"].append("简报刷新抛异常（不影响本轮写回）：%s: %s"
                               % (type(e).__name__, e))
        _fs_wrote = _apply_faststart(ctx, target)
        return {"status": "error", "wrote": bool(_fs_wrote), "reason": str(e),
                "lines": None, "faststart": bool(_fs_wrote)}

    if not res.get("ok"):
        why = "; ".join(str(x.get("reason")) for x in (res.get("errors") or [])) \
            or "unknown"
        ctx["warnings"].append("简报刷新未完成（不影响本轮写回）：%s" % why)
        _fs_wrote = _apply_faststart(ctx, target)        # 行动块仍要更新
        return {"status": res.get("status") or "error", "wrote": bool(_fs_wrote),
                "reason": why, "lines": res.get("lines"),
                "faststart": bool(_fs_wrote)}

    after = _read_bytes(target, "仓库 brief")
    _apply_faststart(ctx, target)                        # 行动块（幂等）
    after = _read_bytes(target, "仓库 brief")
    wrote = after != before
    if not wrote:
        ctx["skipped"].append({"what": "brief",
                               "reason": "auto 区已是最新（逐字节相同）"})
    return {"status": "written" if wrote else "no-op", "wrote": wrote,
            "lines": res.get("lines")}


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


def _yaml_list_item_lines(item: dict, indent: str) -> str:
    """把一个 dict 序列化成 YAML 列表项（块式，键顺序保持 dict 顺序）。"""
    import yaml as _yaml
    dumped = _yaml.safe_dump([item], allow_unicode=True, sort_keys=False,
                             default_flow_style=False, width=100000)
    out = []
    for ln in dumped.splitlines():
        if not ln.strip():
            continue
        out.append(indent + ln)
    return "\n".join(out) + "\n"


def _append_to_section(text: str, section: str, items: list) -> tuple:
    """在 `section:` 段首插入 YAML 列表项（文本级，保留注释与其它段）。

    返回 `(new_text, added_count)`。找不到段 / 无可加 → 原样返回。
    """
    import re as _re
    if not items:
        return text, 0
    lines = text.splitlines(keepends=True)
    idx = None
    pat = _re.compile(r"^%s:\s*(\[\s*\])?\s*$" % _re.escape(section))
    for i, ln in enumerate(lines):
        if pat.match(ln.rstrip("\n")):
            idx = i
            break
    if idx is None:
        return text, 0
    if lines[idx].strip() != section + ":":
        lines[idx] = section + ":\n"
    indent = "  "
    for ln in lines[idx + 1:]:
        s2 = ln.strip()
        if not s2:
            continue
        if s2.startswith("- "):
            indent = ln[: len(ln) - len(ln.lstrip())]
        break
    block = ""
    for it in items:
        block += _yaml_list_item_lines(it, indent)
    lines.insert(idx + 1, block)
    return "".join(lines), len(items)


def _step_candidates_merge(ctx: dict) -> dict:
    """把 attempt 卡**新增的候选 / 方向 / 证伪条目**合并回仓库卡（只追加）。

    ## 为什么（真臂 attempt-25 实测，2026-12-05 07:49）

    agent 在 attempt 里登记了 3 条 P3 候选（impl-bm64/impl-stg3/impl-w16）和一个
    新方向 `structure-residency`，但 persist 从不合并 `candidates.yaml` 的
    新增条目 → 下一轮从仓库卡起跑，**登记白做**（每轮重写）。
    同理 agent 写的 `refuted`（mechanism 证伪）也丢 —— 证据门要求「新增证伪
    必须写机制（机制能迁移，结论不能）」。

    只做**新增 id 的追加**；已有条目的字段修订不在这里动（避免覆盖人工内容）。
    """
    import yaml as _yaml
    src = ctx["attempt_card"] / "candidates.yaml"
    dst = ctx["card_dir"] / "candidates.yaml"
    if not src.is_file() or not dst.is_file():
        return {"status": "absent"}
    try:
        sdoc = _yaml.safe_load(_read_text(src, "attempt candidates.yaml")) or {}
        ddoc = _yaml.safe_load(_read_text(dst, "仓库卡 candidates.yaml")) or {}
    except Exception as e:                               # noqa: BLE001
        ctx["warnings"].append("candidates_merge: YAML 解析失败：%s" % e)
        return {"status": "error", "reason": str(e)}
    text = _read_text(dst, "仓库卡 candidates.yaml")

    def _ids(doc, key):
        return {str(x.get("id")) for x in (doc.get(key) or [])
                if isinstance(x, dict) and x.get("id")}

    added = {"candidates": [], "directions": [], "refuted": []}
    for key in ("candidates", "directions", "refuted"):
        have = _ids(ddoc, key)
        new_items = [x for x in (sdoc.get(key) or [])
                     if isinstance(x, dict) and x.get("id")
                     and str(x.get("id")) not in have]
        if not new_items:
            continue
        if ctx.get("dry_run"):
            added[key] = [str(x.get("id")) for x in new_items]
            continue
        text, n = _append_to_section(text, key, new_items)
        if n:
            added[key] = [str(x.get("id")) for x in new_items]
    total = sum(len(v) for v in added.values())
    if not total:
        return {"status": "no-op", "added": added}
    if not ctx.get("dry_run"):
        try:
            back = _yaml.safe_load(text) or {}
        except Exception as e:                           # noqa: BLE001
            ctx["warnings"].append("candidates_merge 写回前校验失败：%s" % e)
            return {"status": "error", "reason": str(e)}
        for key, ids in added.items():
            have = {str(x.get("id")) for x in (back.get(key) or [])
                    if isinstance(x, dict)}
            for i in ids:
                if i not in have:
                    ctx["warnings"].append(
                        "candidates_merge: %s/%s 追加后校验不到" % (key, i))
        _write_bytes(dst, text.encode("utf-8"))
    return {"status": str("would-write" if ctx.get("dry_run") else "written"),
            "added": added}


def _step_overlay(ctx: dict) -> dict:
    """overlay：整体替换，**保留 `updated_at` 最晚的那份**（内容按原字节保真）。"""
    src = ctx["attempt_card"] / ADVANCE_REL / "overlay.yaml"
    tgt = ctx["card_dir"] / ADVANCE_REL / "overlay.yaml"
    if not src.is_file():
        ctx["skipped"].append({
            "what": "overlay",
            "reason": "attempt 内没有 <卡>/runs/advance/overlay.yaml"})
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
        ctx["skipped"].append({"what": "overlay", "reason": "与仓库内容一致（无需写）"})
        return {"status": "no-op", "wrote": False,
                "sha256": _sha256(tgt_bytes), "updated_at": tgt_updated or src_updated}

    if tgt_bytes is not None:
        src_mtime = src.stat().st_mtime
        newer = _is_newer(src_updated, tgt_updated, src_mtime, tgt.stat().st_mtime)
        if not newer:
            ctx["skipped"].append({
                "what": "overlay",
                "reason": "attempt updated_at=%r 不晚于仓库 updated_at=%r（保留最晚那份）"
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


def _ts_at_least(actual, expected) -> bool:
    """`actual` 是否**不早于** `expected`（ISO 字符串比较；解析失败按严格相等）。

    ## 为什么允许「更新」（真臂 attempt-25 实测，2026-12-05）

    仓库卡同时被两个 agent 写（本项目就是双 agent 并行）：
    本轮 persist 写入 base.ts=21:54:01，另一个 agent 随后写了 21:57:05 →
    读回校验拿到更新的 ts → 判失败 → **整轮 invalid:persist**（其实写回成功、
    还被推进了）。并发环境下「更新」是正常结果，不是错误；只有「更旧/没写」
    才说明本轮写回丢了。
    """
    a = str(actual or "")
    b = str(expected or "")
    if a == b:
        return True
    try:
        import datetime as _dt
        da = _dt.datetime.fromisoformat(a.replace("Z", "+00:00"))
        db = _dt.datetime.fromisoformat(b.replace("Z", "+00:00"))
        return da >= db
    except (ValueError, TypeError):
        return a == b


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
        report["errors"].append({"what": name, "reason": str(e)})
        report["detail"][name] = {"status": "error"}
    except OSError as e:
        report["errors"].append({"what": name, "reason": "IO 失败：%s" % e})
        report["detail"][name] = {"status": "error"}
    except Exception as e:                                     # noqa: BLE001
        report["errors"].append(
            {"what": name, "reason": "未预期异常 %s: %s" % (type(e).__name__, e)})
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
      "skipped": [{"what": ..., "reason": ...}],   # 幂等跳过的要能看见
      "errors": [{"what": ..., "reason": ...}],    # 显式失败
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
                     "overlay": False, "evidence": None, "reason": []},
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
        report["errors"].append({"what": "args", "reason": str(e)})
        report["ok"] = False
        report["finished_at"] = _now()
        return report

    card_dir = card_base / SKILLS_REL / card_name
    report["repo_root"] = str(card_base)
    report["card_dir"] = str(card_dir)
    if not card_dir.is_dir():
        report["errors"].append({
            "what": "card_dir",
            "reason": "仓库卡目录不存在：%s（写回目标必须是已存在的真实卡）" % card_dir})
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
        "repo_root": card_base,
        "persist_ts": persist_ts,
        "skipped": report["skipped"],
        "warnings": report["warnings"],
        "errors": report["errors"],          # B4 冠军持久化的显式失败要能进 errors
    }

    # ── ② 定位 attempt 内所有属于这张卡的运行态目录（多 cwd 名 = 多批实验）
    try:
        ctx["artifact_dirs"] = _artifact_card_dirs(skill, card_name)
    except PersistError as e:
        report["errors"].append({"what": "discover", "reason": str(e)})
        ctx["artifact_dirs"] = []
    report["artifact_dirs"] = [str(d) for d in ctx["artifact_dirs"]]

    # ── ③ 五类产物逐个写回（每步失败显式记错，不静默跳过）
    for name, fn in (("ledger", _step_ledger),
                     # roofline 的 achieved_tf 要跟着账本走（否则 perf gate 永远 short）
                     ("roofline", _step_roofline),
                     # 方向计数（证伪回写）在账本之后：它是账本决策的派生物。
                    ("direction_counts", _step_direction_counts),
                    # agent 新登记的候选/方向/证伪条目：只追加、按 id 去重
                    ("candidates_merge", _step_candidates_merge),
                    ("receipts", _step_receipts),
                     ("knowledge", _step_knowledge),
                     # 机制沉淀文档回写（COMPILE-FAQ.md 等）：必须排在 brief 之前 ——
                     # brief 派生自刚写回的账本/知识/沉淀。
                     ("sediment", _step_sediment),
                     ("base", _step_base),
                     # ★ ACCEPTED（非冠军）实现也要记住：冠军管线只管 base，
                     #   实测 attempt-22 的 impl-kpack（-4.1%）就是这样丢的。
                     ("accepted_variants", _step_accepted_variants),
                     # 记录级审计通过的真实改进 → 晋升仓库基线（交付门另算）
                     ("promote_accepted", _step_promote_accepted),
                     ("overlay", _step_overlay),
                     # brief 放最后：它派生自上面几步刚写回的账本/知识，
                     # 放在前面会拿到上一轮的旧数据。
                     ("brief", _step_brief)):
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
                "reason": rb.get("errors") or [],
            }
            if not rb.get("ok"):
                report["errors"].append({
                    "what": "readback",
                    "reason": "读回验证失败：%s" % ((rb.get("missing") or [])
                                              + (rb.get("errors") or []))})
        except (PersistError, OSError) as e:
            report["errors"].append({"what": "readback", "reason": str(e)})
            report["readback"] = {"ok": False, "ledger_n": None, "base_variant": None,
                                  "overlay": False, "evidence": None,
                                  "reason": [str(e)]}

    report["ok"] = not report["errors"]
    report["finished_at"] = _now()
    return report
