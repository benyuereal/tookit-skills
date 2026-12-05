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

import importlib.util as _ilu
import json
import sys as _sys
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent / "persist"


__all__ = ["PersistError", "persist_attempt", "verify_readback", "record_key"]


def _load_package():
    """按路径加载 `engine/persist/` 包（口径同 loop._engine：先挂 sys.modules 再 exec）。"""
    key = "_ops_engine_persist"
    if key in _sys.modules:
        return _sys.modules[key]
    spec = _ilu.spec_from_file_location(
        key, str(_PKG_DIR / "__init__.py"),
        submodule_search_locations=[str(_PKG_DIR)])
    mod = _ilu.module_from_spec(spec)
    _sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        _sys.modules.pop(key, None)
        raise
    return mod


_impl = _load_package()

# 兼容：把已搬走的符号平铺回本命名空间（未搬走的仍在本文件定义）
for _k, _v in vars(_impl).items():
    if not _k.startswith("__"):
        globals().setdefault(_k, _v)
del _k, _v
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
