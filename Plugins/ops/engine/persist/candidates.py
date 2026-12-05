#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""候选层：candidates/方向/证伪 合并 + overlay 写回 + 自动候选条目。

—— persist 分包（P3.4，行为零变化；门面 `engine/persist.py`）。
本文件由 `Plugins/ops/engine/persist.py` 机械搬出：函数体逐字节不变，
只新增 import；跨模块依赖用包内相对导入（加载方式见门面 `_load_package`）。
"""
from __future__ import annotations

from pathlib import Path

from .io import (
    ADVANCE_REL, PersistError, _is_newer,
    _read_bytes, _read_text, _safe_name,
    _sha256, _tag_file, _write_bytes,
)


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
        _base = (Path(__file__).resolve().parents[2] / "skills" / "auto-iteration"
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
