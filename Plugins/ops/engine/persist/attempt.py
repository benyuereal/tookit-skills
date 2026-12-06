#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""13 步落盘编排入口 persist_attempt + 单步执行/汇总。

—— persist 分包（P3.4，行为零变化；门面 `engine/persist.py`）。
本文件由 `Plugins/ops/engine/persist.py` 机械搬出：函数体逐字节不变，
只新增 import；跨模块依赖用包内相对导入（加载方式见门面 `_load_package`）。
"""
from __future__ import annotations

import json
from pathlib import Path

from .io import (
    EVIDENCE_SCHEMA, PERSIST_REL, PersistError,
    SKILLS_REL, _artifact_card_dirs, _find_skill_dir,
    _now, _repo_root, _safe_name,
    _write_bytes,
)
from .steps_basic import (
    _step_knowledge, _step_ledger, _step_receipts,
    _step_roofline, _step_sediment,
)
from .candidates import _step_candidates_merge, _step_direction_counts, _step_overlay
from .assets import _step_card_assets
from .base import _step_accepted_variants, _step_base, _step_promote_accepted
from .brief import _step_brief
from .readback import _expected_from_detail, verify_readback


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

    # ── ③ 产物逐个写回（每步失败显式记错，不静默跳过）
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
                     # agent 卡资产（contract.yaml 的 e2e 门 / *_adapter.py）：
                     # 不在上面任何一类里，attempt-66 实测静默丢失 → run --e2e
                     # 下一轮无法转正（见 assets.py 模块头）。
                     ("card_assets", _step_card_assets),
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
