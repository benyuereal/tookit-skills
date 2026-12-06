# -*- coding: utf-8 -*-
"""状态读取：账本记录、claimable 判定、knowledge、地板、交付物状态。

P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from plan.common import (KNOWLEDGE_REL,
    _ENGINE_DIR,
    _REPO,
    _decisions,
    _exists,
    _load,
    _read_json)



def _jsonl_in(d) -> list:
    """读一个目录下所有 `.jsonl`。坏行跳过，不抛。"""
    out = []
    try:
        if not d.is_dir():
            return out
        for f in sorted(d.glob("*.jsonl")):
            try:
                for line in f.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        out.append(json.loads(line))
            except (OSError, json.JSONDecodeError):
                continue
    except OSError:
        pass
    return out


def _run_ledger_dir(card: Path):
    """
    本轮**真账本**的目录（`.artifacts/<arm>/<卡>_<run>/runs/loop`）。

        ## 为什么必须有它（2026-12-04 实测「数据落错位置」）

        ## 返回 None 的语义

        拿不到 `loop.artifact_dir`（单文件部署 / 循环 import）时返回 None，
        调用方退回「只读卡内」—— 与改动前行为一致，不制造新的失败模式。
    """
    try:
        import importlib.util as _ilu
        p = _ENGINE_DIR / "loop.py"
        if not p.is_file():
            return None
        key = "_ops_loop_for_records"
        if key in sys.modules:
            mod = sys.modules[key]
        else:
            spec = _ilu.spec_from_file_location(key, str(p))
            mod = _ilu.module_from_spec(spec)
            sys.modules[key] = mod
            spec.loader.exec_module(mod)
        d = Path(mod.artifact_dir(Path(card))) / "runs" / "loop"
        return d if d.is_dir() else None
    except Exception:                                 # noqa: BLE001
        return None


def read_records(card: Path) -> list:
    """
    读账本。**运行账（.artifacts）优先，卡内历史只作补充**。

        ## 两个位置都要读（2026-12-04）

        | 位置 | 是什么 | 谁写 |
        |---|---|---|
        | `.artifacts/<arm>/<卡>_<run>/runs/loop/` | **本轮真账本** | `loop.py run` |
        | `<卡>/runs/loop/` | 卡内历史（staging 带入 / 旧布局） | persist 镜像、历史 |
    """
    seen, out = set(), []
    for src in (_run_ledger_dir(card), Path(card) / "runs" / "loop"):
        if src is None:
            continue
        for rec in _jsonl_in(src):
            try:
                key = json.dumps(rec, sort_keys=True, ensure_ascii=False,
                                 default=str)
            except (TypeError, ValueError):
                key = repr(rec)
            if key in seen:
                continue
            seen.add(key)
            out.append(rec)
    return out


def round_records(card: Path) -> list:
    """
    **只要本轮**的运行账（`.artifacts/.../runs/loop/`），不含卡内历史。

        ## 为什么单独一个函数（2026-12-04）

          实测 attempt-9：本轮 impl-a INCONCLUSIVE ×2
                          历史 impl-b ACCEPTED_NUMERICS_PENDING_E2E 0.1755
          ⇒ 合并视图选出的冠军是 impl-b，而它不在 candidates.yaml 队列里
            → deliver/promote 全部被拒 → 后半段永久走不到。

        返回空 list 表示「本轮还没跑过」—— 调用方应据此回落或报「先跑一轮」，
        **不要**悄悄用历史填坑。
    """
    d = _run_ledger_dir(card)
    return _jsonl_in(d) if d is not None else []


def claimable(rec: dict) -> bool:
    """
    这条记录算不算"可 claim 的实测"。

        **判据是 `measure_mode.claimable`（唯一真源），不是硬编码的某个模式名。**
    """
    if not _claimable_mode(str(rec.get("measure_mode"))):
        return False
    dec = str(rec.get("decision") or "")
    return _decisions().is_accepted_or_calibration(dec)


def _claimable_mode(mode: str) -> bool:
    """
    调 `scripts/tools/measure_mode.py::claimable`（唯一真源）。

        import 失败时**保守退化**为只认 event_isolated（而不是放行一切）——
        fail-closed 优于 fail-open。
    """
    try:
        import importlib.util as _ilu
        p = _REPO / "scripts" / "tools/measure_mode.py"
        if not p.is_file():
            raise FileNotFoundError(str(p))
        if "_measure_mode_for_ns" in sys.modules:
            return bool(sys.modules["_measure_mode_for_ns"].claimable(mode))
        spec = _ilu.spec_from_file_location("_measure_mode_for_ns", str(p))
        m = _ilu.module_from_spec(spec)
        sys.modules["_measure_mode_for_ns"] = m
        spec.loader.exec_module(m)
        return bool(m.claimable(mode))
    except Exception:                                 # noqa: BLE001
        return mode == "event_isolated"


def rec_shape_name(rec: dict) -> str:
    """
    这条记录属于哪个形状（知识层按 `pub-2048` 这种名字索引）。
    """
    s = rec.get("shape")
    if isinstance(s, dict):
        for k in ("_name", "shape"):
            if s.get(k):
                return str(s[k])
        return ""
    return str(s or "")


def read_knowledge(card) -> dict:
    """
    读卡作者维护的「已知最好成绩」：`<card>/knowledge/best_known.json`。

        ## 为什么知识要单独一层（2026-12-02 的实测根因）
    """
    p = Path(card) / KNOWLEDGE_REL
    try:
        if not p.is_file():
            return {}
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(d, dict) or d.get("schema") != 1:
        return {}                       # 版本不认识就别猜，等生成器升级
    if not isinstance(d.get("best"), dict):
        d["best"] = {}
    return d


def knowledge_best(know: dict) -> dict:
    """`{形状名: 已知最好条目}`；条目必须是 dict。"""
    return {str(k): v for k, v in ((know or {}).get("best") or {}).items()
            if isinstance(v, dict)}


def knowledge_ms(know: dict, shape: str):
    """某形状的已知最好耗时；没测过（`ms: null`）返回 None —— 不猜。"""
    e = knowledge_best(know).get(str(shape or "")) or {}
    ms = e.get("ms")
    if isinstance(ms, bool) or not isinstance(ms, (int, float)):
        return None
    return float(ms)


def floor_state(card: Path):
    """剩余空间。取不到就返回 None —— 不猜。"""
    try:
        f = _load("floor")
        fl = f.resolve(card)
        if getattr(fl, "ok", False) and isinstance(getattr(fl, "remaining", None),
                                                   (int, float)):
            return float(fl.remaining), getattr(fl, "source", None)
    except Exception:                            # noqa: BLE001
        return None
    return None


def deliverable_args() -> str:
    """
    如果当前目录像"题目工作目录"（有 results/），返回 `--bench-std` 片段。
    """
    try:
        # 题目工作目录的形状：有 results/（opbench 约定）。此时同时产出
        # 交付物与报告 —— 一条命令交差，引擎才不比"自己干活"贵。
        if (Path.cwd() / "results").is_dir():
            return " --bench-std results/bench_std.json --report report.md"
    except OSError:
        pass
    return ""


def _smallest_shape(card: Path) -> tuple[str, dict]:
    """取 shapes.yaml 里元素数最小的那档，smoke 用（不碰大形状）。"""
    import re as _re
    p = card / "shapes.yaml"
    if not p.is_file():
        return "", {}
    try:
        import sys as _sys
        _sys.path.insert(0, str(_REPO / "scripts"))
        from opverify import parse_yaml
        data = parse_yaml(p.read_text(encoding="utf-8")) or {}
    except Exception:                                        # noqa: BLE001
        return "", {}
    best, best_n = "", None
    for k, v in data.items():
        params = dict((v or {}).get("params") or {})
        n = 1
        for x in params.values():
            if isinstance(x, int) and x > 0:
                n *= x
        if best_n is None or n < best_n:
            best, best_n = k, n
    return best, dict((data.get(best) or {}).get("params") or {})


def _bench_std_belongs(p, card) -> bool:
    """
    `bench_std.json` 是不是**这张卡**的交付物（防读到别人的 results/）。
    """
    doc = _read_json(p)
    if not doc:
        return False
    name = ((doc.get("detail") or {}).get("card")
            or doc.get("card") or doc.get("task"))
    if not name:
        return True                      # 老文件没有卡名：只能按位置认（卡内）
    return str(name) == Path(card).name


def deliverable_state(card) -> dict:
    """deliver 的下游：`results/bench_std.json` + `report.md`（按卡名校验过）。"""
    card = Path(card)
    cwd = Path.cwd()
    roots = [card]
    try:
        if cwd.resolve() != card.resolve() and cwd.resolve() != _REPO.resolve():
            roots.append(cwd)            # 题目工作目录（交付物落 cwd/results）
    except OSError:
        pass
    bs = None
    for r in roots:
        p = r / "results" / "bench_std.json"
        if p.is_file() and _bench_std_belongs(p, card):
            bs = p
            break
    rp = None
    for r in roots:
        p = r / "report.md"
        if p.is_file():
            rp = p
            break
    return {"bench_std": bs, "report": rp, "done": bool(bs is not None and rp is not None),
            "roots": [str(r) for r in roots]}


def deliver_target(card) -> Path:
    """
    交付物写哪：题目工作目录（有 results/ 或题面）优先，否则写回卡目录。

        ## 2026-12-04 修：跨仓库调用时误判成仓库根
    """
    card = Path(card)
    cwd = Path.cwd()
    try:
        _rc = cwd.resolve()
        _is_any_repo_root = (os.path.isfile(os.path.join(str(_rc), "scripts", "opverify.py"))
                             or (_rc / ".git").exists()
                             or _rc == _REPO.resolve()
                             or _rc == card.resolve())
        if not _is_any_repo_root:
            if ((cwd / "results").is_dir()
                    or any(_exists(cwd / f) for f in ("definition.json", "task.md"))):
                return cwd
    except OSError:
        pass
    return card
