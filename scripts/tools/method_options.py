#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""method_options —— 从方法目录里挑「当前瓶颈该试哪些方法」。

## 为什么需要它

`roofline.json` 只告诉你卡在 compute / memory / latency 哪一轴，
`references/method_registry.json` 里 31 个方法各带 `trigger_metric`。
**中间缺一步**：把「我的瓶颈轴 + 我采到的指标」映射成「按优先级排序的候选方法」。

没有这一步，agent 只能：
- 读一遍 257 行的方法目录，自己挑（漏、或者挑到已知死路）
- 或者继续扫 tile 参数（实测全平）

## 它做什么

    输入：axis（可选）+ 已采指标（可选）+ 本机可用特性（可选）
    输出：按 (priority, trigger 命中) 排序的候选方法，每条带 reason / blocked_by

**只做排序，不做判定** —— 它不会说「这个方法一定有效」，只说「按注册表它排第几」。
这和 `selfdev.diagnose` 的分工一致：诊断给方向，方法目录给候选，`loop.py run` 给结论。

## 用法

    python3 -I scripts/method_options.py --axis memory
    python3 -I scripts/method_options.py --roofline <卡>/roofline.json
    python3 -I scripts/method_options.py --axis compute --metrics '{"SQ_INSTS_VALU_F32": 0.9}'
    python3 -I scripts/method_options.py --list-all

退出码：0 有候选；1 无候选（全部被 skip 条件排掉）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "Plugins" / "ops" / "references" / "method_registry.json"

AXES = ("compute", "memory", "latency")
DIRECTIONS = ("low_is_bad", "high_is_bad", "manual")
SKIP_CODES = ("already_selected", "arch_incompatible", "feature_unavailable",
              "skip_condition", "no_trigger")

# binding 轴 → 方法轴（roofline 的 binding 不是方法轴的直译，要做一次映射）
BINDING_TO_AXES = {
    "compute":       ["compute"],
    "memory":        ["memory"],
    "bandwidth":     ["memory"],
    "latency":       ["latency"],
    "occupancy":     ["latency", "compute"],   # 驻留不足：先看延迟掩盖，再看算力利用
    "grid_quantization": ["latency"],
    "padding":       ["memory", "compute"],
    "gather":        ["memory"],
    "mixed":         ["compute", "memory", "latency"],
}


def load_registry(path: Path | None = None) -> dict:
    p = Path(path) if path else REGISTRY
    d = json.loads(p.read_text(encoding="utf-8"))
    if "methods" not in d:
        raise SystemExit("method_registry.json 缺 methods 字段：%s" % p)
    return d


def resolve_axes(axis: str | None, binding: str | None) -> list:
    """返回要考虑的轴列表（空 = 全部）。"""
    if axis:
        if axis not in AXES:
            raise SystemExit("axis 必须是 %s 之一" % "/".join(AXES))
        return [axis]
    if binding:
        return BINDING_TO_AXES.get(binding, list(AXES))
    return list(AXES)


def _trigger_hit(direction: str, value) -> tuple:
    """返回 (是否命中, 说明)。value=None 表示没采到该指标。"""
    if value is None:
        return False, "未采到该指标（不是命中，只是不知道）"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False, "指标值不是数字"
    if direction == "low_is_bad":
        return (v < 0.5), ("偏低（%.2f）" % v if v < 0.5 else "不低（%.2f）" % v)
    if direction == "high_is_bad":
        return (v > 0.5), ("偏高（%.2f）" % v if v > 0.5 else "不高（%.2f）" % v)
    return False, "manual：需人判断，不自动命中"


def options(axis=None, binding=None, metrics=None, features=None,
            registry=None, known_refuted=None) -> list:
    """按优先级返回候选方法。纯函数，便于单测。

    metrics: {metric_name: normalized_value 0..1}，没有就传 None
    features: 本机可用特性集合（如 {"hcu_mmac"}），None = 不检查
    known_refuted: 已实测否掉的方法（id 集合，或 {method_id: 理由}），会标 blocked_by
    """
    reg = registry or load_registry()
    methods = reg["methods"]
    coupled = reg.get("coupled_methods") or []
    axes = resolve_axes(axis, binding)
    metrics = metrics or {}
    # 兼容两种入参：老调用方给 set（只有 id）；strategy_memory.as_refuted 给 dict
    # （method_id → 带 evidence 的理由）。成员资格都走下面的 set。
    refuted_reasons = known_refuted if isinstance(known_refuted, dict) else {}
    known_refuted = set(known_refuted or ())

    # 方法 → 它参与的耦合组
    by_id = {}
    for grp in coupled:
        for mid in grp.get("ids", []):
            by_id.setdefault(mid, []).append(grp)

    out = []
    for mid, m in methods.items():
        if m.get("axis") not in axes:
            continue
        reasons = []
        blocked = []
        # 1) 必需特性
        need = set(m.get("required_features") or ())
        if features is not None:
            miss = need - set(features)
            if miss:
                blocked.append("缺特性 %s（arch_incompatible / feature_unavailable）"
                               % ",".join(sorted(miss)))
        # 2) 触发指标
        tm = m.get("trigger_metric")
        direction = m.get("trigger_direction") or "manual"
        hit, why = _trigger_hit(direction, metrics.get(tm) if tm else None)
        if tm:
            reasons.append("trigger %s(%s): %s" % (tm, direction, why))
        else:
            reasons.append("无触发指标（%s）" % direction)
        # 3) 已知死路（新记忆带 evidence 理由；老格式只有 id → 用兜底文案）
        if mid in known_refuted:
            blocked.append(refuted_reasons.get(mid)
                           or "本卡已实测否掉（见 method_catalog §八）")
        # 4) 耦合
        cp = []
        for grp in by_id.get(mid, []):
            others = [x for x in grp["ids"] if x != mid]
            cp.append({"with": others, "note": grp.get("note", "")})
        out.append({
            "method_id": mid,
            "axis": m.get("axis"),
            "priority": m.get("priority", 99),
            "name": m.get("name"),
            "requires_target_probe": bool(m.get("requires_target_probe")),
            "trigger_hit": hit,
            "reasons": reasons,
            "blocked_by": blocked,
            "coupled": cp,
            "evidence_scope": m.get("evidence_scope"),
            "applicable": not blocked,
        })
    # 排序：可用优先 → trigger 命中优先 → priority 小优先 → id 稳定
    out.sort(key=lambda x: (not x["applicable"], not x["trigger_hit"],
                            x["priority"], x["method_id"]))
    return out


#: 卡内「已实测否掉」的负知识文件（老路径在前；新数据层会覆盖它的理由）。
REFUTED_FILES = ("knowledge/refuted_methods.json", "refuted_methods.json")


def _refuted_reason(entry: dict) -> str:
    """一条负知识记忆 → blocked_by 里的人话理由（带 verdict + evidence）。"""
    verdict = entry.get("verdict") or "?"
    ev = str(entry.get("evidence") or "").strip()
    return "本卡已实测否掉（verdict=%s）%s" % (verdict, "：" + ev if ev else "")


def _read_refuted_file(path: Path) -> dict:
    """读一份负知识文件 → `{method_id: reason}`。

    兼容两种格式（老格式只有 id 列表；本卡写的是带证据的新格式）：
      · `{"methods": ["compute.x", ...]}`
      · `{"entries": [{"method_id": ..., "verdict": ..., "evidence": ...}, ...]}`
    """
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(d, dict):
        return {}
    out = {}
    for e in d.get("entries") or ():
        if isinstance(e, dict) and e.get("method_id"):
            out[str(e["method_id"])] = _refuted_reason(e)
    for mid in d.get("methods") or ():
        if isinstance(mid, str):
            out.setdefault(mid, "本卡已实测否掉")
    return out


def _strategy_memory():
    """按路径加载 `engine/strategy_memory.py`（`_loader` 是唯一实现）。

    `python3 -I` 下 engine/ 不在 sys.path，测试也按路径加载本模块 ——
    所以不能裸 `import engine.strategy_memory`（Plugins/ops 不是包）。
    """
    engine = ROOT / "Plugins" / "ops" / "engine"
    if not (engine / "strategy_memory.py").is_file():
        return None
    if str(engine) not in sys.path:
        sys.path.insert(0, str(engine))
    try:
        import _loader
        return _loader.sibling("strategy_memory")
    except Exception:                     # noqa: BLE001 — 记忆读挂了不该让选方法整个失败
        return None


def known_refuted_from_card(card: Path) -> dict:
    """从卡的 knowledge 里读「已实测否掉」的方法 → `{method_id: reason}`。

    数据源（后者覆盖前者，因为更新）：
      ① 老路径：`knowledge/refuted_methods.json`（或卡根同名文件）；
      ② 新数据层：`engine/strategy_memory.py::as_refuted(card)`
         （读 `<卡>/knowledge/strategy_memory.json`）。

    返回 dict 而不是 set：`options()` 只用成员资格（`set(dict)` 就是 id 集合），
    但合并时新记忆（含 verdict/evidence 理由）要能覆盖老文件里的旧理由。
    """
    card = Path(card)
    got = {}
    for rel in REFUTED_FILES:
        f = card / rel
        if f.is_file():
            got.update(_read_refuted_file(f))
    mem = _strategy_memory()
    if mem is not None:
        try:
            got.update(mem.as_refuted(card))
        except Exception:                 # noqa: BLE001 — 坏记忆不拖垮 CLI（load 会显式抛）
            pass
    return got


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--axis", default=None, choices=AXES)
    ap.add_argument("--roofline", default=None,
                    help="从 <卡>/roofline.json 读 binding，自动映射到轴")
    ap.add_argument("--card", default=None, help="卡目录（读已知死路清单）")
    ap.add_argument("--metrics", default=None,
                    help="JSON：{指标名: 归一化值 0..1}")
    ap.add_argument("--features", default=None,
                    help="逗号分隔的可用特性，如 hcu_mmac,fp8_bf8")
    ap.add_argument("--registry", default=None)
    ap.add_argument("--limit", type=int, default=8,
                    help="最多显示几条候选（已知死路不占名额，总是附加在后面）")
    ap.add_argument("--json", action="store_true", dest="json_out")
    ap.add_argument("--list-all", action="store_true", dest="list_all")
    a = ap.parse_args(argv)

    binding = None
    if a.roofline:
        d = json.loads(Path(a.roofline).read_text(encoding="utf-8"))
        binding = d.get("binding")
    metrics = json.loads(a.metrics) if a.metrics else None
    features = set(x.strip() for x in a.features.split(",") if x.strip()) \
        if a.features else None
    refuted = known_refuted_from_card(Path(a.card)) if a.card else None

    reg = load_registry(Path(a.registry) if a.registry else None)
    if a.list_all:
        rows = [{"method_id": k, "axis": v["axis"], "priority": v.get("priority"),
                 "name": v.get("name")} for k, v in reg["methods"].items()]
        rows.sort(key=lambda x: (x["axis"], x["priority"] or 99, x["method_id"]))
    else:
        cand = options(axis=a.axis, binding=binding, metrics=metrics,
                       features=features, registry=reg,
                       known_refuted=refuted)
        # `--limit` 只截「候选」：已知死路不占候选名额，但必须让 agent 看见 ——
        # 这是 B3 的读点本身；默认 limit=8 会把排在末尾的 ⛔ 条目全挤出窗口，
        # 那样「读了 refuted_methods.json」等于没读。
        rows = cand[:a.limit] + [r for r in cand[a.limit:]
                                 if not r.get("applicable", True)]

    if a.json_out:
        print(json.dumps({"ok": bool(rows), "binding": binding,
                          "axis": a.axis, "rows": rows}, ensure_ascii=False))
    else:
        if not rows:
            print("（没有候选方法；检查 --axis / --metrics / 跳过条件）")
        for r in rows:
            flag = "✓" if r.get("applicable", True) else "✗"
            hit = "★" if r.get("trigger_hit") else " "
            print("  %s%s [%s P%s] %s" % (flag, hit, r["axis"],
                                          r.get("priority"), r["method_id"]))
            if r.get("name"):
                print("        %s" % r["name"])
            for why in (r.get("reasons") or [])[:1]:
                print("        %s" % why)
            for b in (r.get("blocked_by") or []):
                print("        ⛔ %s" % b)
            for c in (r.get("coupled") or []):
                print("        ⚡ 需与 %s 一起改：%s"
                      % (",".join(c["with"]), c["note"]))
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
