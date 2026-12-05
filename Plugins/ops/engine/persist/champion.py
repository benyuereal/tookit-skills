#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B4 冠军变体源码持久化：定位源码 / 复制 baselines / variants / 追加 _common.py 注册。

—— persist 分包（P3.4，行为零变化；门面 `engine/persist.py`）。
本文件由 `Plugins/ops/engine/persist.py` 机械搬出：函数体逐字节不变，
只新增 import；跨模块依赖用包内相对导入（加载方式见门面 `_load_package`）。
"""
from __future__ import annotations

import ast
import json
import re
import tempfile
from pathlib import Path

from .io import (
    BASELINES_REL, CHAMPION_SOURCE, COMMON_NAME,
    LOOP_REL, PersistError, VARIANTS_REL,
    _read_bytes, _read_text, _record_impl_sha,
    _safe_name, _sha256, _tag_file,
    _tag_suffix, _write_bytes,
)
from .candidates import _ensure_candidate_entry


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
