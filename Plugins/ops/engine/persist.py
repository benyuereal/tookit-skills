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
