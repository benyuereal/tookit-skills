#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P 层「按瓶颈指标路由」的判据测试（2026-12-05）。

## 守什么（业主口径）

> 「从 p0 到 p4 并不一定是线性的……可以根据一些指标去判断转发到哪个层次」

旧语义：`required_level` = 「最早未耗尽的层」，候选按 0→4 线性遍历。
新语义：`route_level(card)` 按卡片的**瓶颈指标**决定先转哪层：
`roofline.bound` / `roofline.binding` / 已测 achieved vs 目标 /
`bandwidth_utilization` / `compute_utilization` / `candidates.yaml::bottleneck`。
`required_level` 委托 `route_level`（单点定义）。

本文件守 6 条交付要求：
  ① 内存瓶颈 && M=160 → 首选层不是 P3/P4 这类算力层；
  ② 算力瓶颈 → 首选层不同于内存瓶颈（真按瓶颈分叉，不是恒等映射）；
  ③ 无任何瓶颈信号 → 退化成线性（与 `required_level` 旧行为一致）；
  ④ P0 在所有 surfaces 类为空时仍被选中（P0 是兜底层，不被 surfaces 过滤）；
  ⑤ 首选层池耗尽 → 走 fallback，且 fallback 非空（顺序按瓶颈相邻性，不按层号）；
  ⑥ `allowed_dirs` 非空时，每个值都能在 `bound-to-class.yaml::class_members`
     里找到（防方向名拼错）。

外加 4 条：
  ⑦ 库能力不足（bound=mixed 且实现调不通）→ P0 仍是合法首选；
  ⑧ 物理触顶 → blocked=True、不再晋级；
  ⑨ `required_level` 与 `route_level` 是同一结论（委托关系）；
  ⑩ 强制门接受「路由授权的跳级」，但仍拒「无信号时 agent 自由跳级」。
"""
import importlib.util
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
REFS = REPO / "Plugins" / "ops" / "skills" / "auto-iteration" / "references"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


esc = _load("_esc_route", ENGINE / "escalation.py")

_DIRS_OK_CACHE = [None]


def _all_class_member_dirs():
    """`bound-to-class.yaml::class_members` 里出现过的全部 direction 名。"""
    if _DIRS_OK_CACHE[0] is None:
        d = yaml.safe_load(
            (REFS / "bound-to-class.yaml").read_text(encoding="utf-8")) or {}
        out = set()
        for v in (d.get("class_members") or {}).values():
            out |= {str(x) for x in (v or [])}
        _DIRS_OK_CACHE[0] = out
    return _DIRS_OK_CACHE[0]


# ------------------------------------------------------------------ 造卡

def _card(root, cands, *, recs=None, roofline=None, bottleneck=None,
          name="op-moe-layer-l1"):
    """最小卡：candidates.yaml（+ 可选 roofline.json / 账本记录 / bottleneck 块）。"""
    card = Path(root) / name
    card.mkdir(parents=True, exist_ok=True)
    doc = {"directions": [{"id": "swap-library", "status": "open", "refutes": 0}],
           "candidates": cands}
    if bottleneck is not None:
        doc["bottleneck"] = bottleneck
    (card / "candidates.yaml").write_text(
        yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
    if roofline is not None:
        (card / "roofline.json").write_text(
            json.dumps(roofline, ensure_ascii=False), encoding="utf-8")
    if recs:
        rd = card / "runs" / "loop"
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "20261205.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
            encoding="utf-8")
    return card


def _cand(cid, level, direction="occupancy", status="pending", **kw):
    c = {"id": cid, "level": level, "direction": direction, "status": status}
    c.update(kw)
    return c


def _p0_cand(cid="p0-a", **kw):
    """P0 换库候选：direction 不在 surfaces.yaml 里，证据在 coverage（registry）。"""
    c = _cand(cid, "P0", direction="swap-library", library="aiter-ck-moe",
              coverage={"binding_hit": True, "hw_ok": True})
    c.update(kw)
    return c


_REC_N = [0]


def _rec(level, decision="REJECTED_NO_GAIN", tag="r", delta=None):
    _REC_N[0] += 1
    r = {"ts": "2026-12-05T00:00:%02d" % _REC_N[0], "tag": tag,
         "level": level, "decision": decision}
    if delta is not None:
        r["delta_pct"] = delta
    return r


def _five_level_cands():
    """五层各一条活候选（用来验证「路由真的按瓶颈分叉」）。"""
    return [
        _p0_cand(),
        _cand("p1-layout", "P1", direction="layout-pack"),
        _cand("p2-occ", "P2", direction="occupancy"),
        _cand("p3-isa", "P3", direction="vmem-vector-width"),
        _cand("p4-prec", "P4", direction="precision-drop"),
    ]


# ------------------------------------------------------------------ ① 内存瓶颈

def test_memory_bound_large_m_does_not_route_to_compute_layers(tmp_path):
    """内存带宽瓶颈 && M=160 → 首选 P1/P2（少搬字节/抬驻留），不是 P3/P4。

    判据来自卡自己的数据：`roofline.bound=memory` + `shape.M=160` +
    `bw_gbs/peak_bw_gbs`（0.625，低于 M=160 档 70% 触顶阈值 → 还没到停的地步）。
    """
    card = _card(tmp_path, _five_level_cands(), roofline={
        "shape": {"M": 160}, "bound": "memory",
        "bw_gbs": 1000.0, "peak_bw_gbs": 1600.0,
        "achieved_tf": 100.0, "achievable_tf": 200.0,
    })
    r = esc.route_level(card)
    assert r["bottleneck"]["kind"] == "memory", r["bottleneck"]
    assert r["bottleneck"]["m"] == 160, r["bottleneck"]
    assert r["blocked"] is False, r
    assert r["level"] in ("P1", "P2"), "内存瓶颈不该先转算力层：%r" % r
    assert r["level"] not in ("P3", "P4"), "内存瓶颈不该先转算力层：%r" % r
    # 允许的攻击面必须落在「省字节/抬驻留」这一类
    assert set(r["allowed_classes"]) & {"layout", "memory-path", "residency"}, r
    assert "P0" in [f["level"] for f in r["fallback"]], "回退链最后必须有 P0 兜底"


# ------------------------------------------------------------------ ② 按瓶颈分叉

def test_compute_bound_routes_differently_from_memory(tmp_path):
    """算力瓶颈 vs 内存瓶颈：**同一批候选**下首选层必须不同（不是恒等映射）。"""
    cands = [_p0_cand(),
             _cand("p1-layout", "P1", direction="layout-pack"),
             _cand("p2-occ", "P2", direction="occupancy"),
             _cand("p3-isa", "P3", direction="vmem-vector-width")]
    mem = esc.route_level(_card(tmp_path / "mem", cands,
                                roofline={"bound": "memory"}))
    comp = esc.route_level(_card(tmp_path / "comp", cands,
                                 roofline={"bound": "compute"}))
    assert mem["bottleneck"]["kind"] == "memory", mem["bottleneck"]
    assert comp["bottleneck"]["kind"] == "compute", comp["bottleneck"]
    assert mem["level"] != comp["level"], (mem["level"], comp["level"])
    assert mem["level"] == "P1", mem
    assert comp["level"] in ("P3", "P4"), "算力瓶颈应先榨指令/换算法：%r" % comp
    # 两者都不是「线性最低层 P0」—— 证明真的按指标分叉，不是按层号遍历
    assert mem["level"] != "P0" and comp["level"] != "P0"


# ------------------------------------------------------------------ ③ 线性退化

def test_no_signal_degrades_to_linear_required_level(tmp_path):
    """无任何瓶颈信号 → 退化回旧语义（第一个有候选且未走完的层）。

    这是兼容性关键：`test_escalation.py` 的 42 条用例语义就是「层没耗尽就该去那层」。
    """
    # a) P0 有候选且未走完 → P0
    a = _card(tmp_path / "a", [_p0_cand(), _cand("p2", "P2")])
    ra = esc.route_level(a)
    assert ra["bottleneck"]["kind"] == "unknown", ra["bottleneck"]
    assert ra["level"] == esc.required_level(a) == "P0"

    # b) P0 已走完（连挂 2 次 NO_GAIN）→ 下一个有候选的层
    b = _card(tmp_path / "b", [_p0_cand(), _cand("p2", "P2")],
              recs=[_rec("P0", tag="p0-a"), _rec("P0", tag="p0-a")])
    assert esc.required_level(b) == "P2"
    assert esc.route_level(b)["level"] == "P2"

    # c) 所有有候选的层都走完 → 最高层的下一层（旧语义）
    c = _card(tmp_path / "c", [_p0_cand()],
              recs=[_rec("P0", tag="p0-a"), _rec("P0", tag="p0-a")])
    assert esc.required_level(c) == "P1"
    assert esc.route_level(c)["level"] == "P1"


# ------------------------------------------------------------------ ④ P0 兜底

def test_p0_selectable_when_surfaces_have_no_p0_entry(tmp_path):
    """surfaces.yaml 一条 P0 都没有 —— P0 换库不能被 class 过滤掉。

    三个瓶颈各造一张「只有 P0 池有活候选」的卡：都必须落到 P0，
    且 `allowed_classes/allowed_dirs` 为空（空 = 不按 surfaces 收窄，不是禁止）。
    """
    surfaces = esc._surfaces()
    assert surfaces, "读不到 surfaces.yaml"
    assert all(str(s.get("level")).upper() != "P0" for s in surfaces), (
        "surfaces.yaml 里 P0 不该有条目（P0 换库不走攻击面）")

    for i, bound in enumerate(("memory", "compute", "mixed")):
        card = _card(tmp_path / ("k%d" % i), [_p0_cand()],
                     roofline={"bound": bound})
        r = esc.route_level(card)
        assert r["level"] == "P0", (bound, r)
        assert r["allowed_classes"] == [] and r["allowed_dirs"] == [], (
            "P0 不走 surfaces 类过滤：%r" % r)


def test_p0_stays_in_fallback_chain_even_when_not_first(tmp_path):
    """P0 不是首选时也必须在回退链末尾 —— 兜底层不能被 surfaces 过滤掉。"""
    card = _card(tmp_path, [_p0_cand(),
                            _cand("p1-layout", "P1", direction="layout-pack")],
                 roofline={"bound": "memory"})
    r = esc.route_level(card)
    assert r["level"] == "P1", r
    levels = [f["level"] for f in r["fallback"]]
    assert levels and levels[-1] == "P0", levels


# ------------------------------------------------------------------ ⑤ 三级回退

def test_preferred_pool_exhausted_falls_back_with_chain(tmp_path):
    """首选层候选池耗尽（全部 refuted）→ 走 fallback，且 fallback 非空自解释。"""
    cands = [_p0_cand(),
             _cand("p1-dead", "P1", direction="layout-pack", status="refuted"),
             _cand("p2-occ", "P2", direction="occupancy"),
             _cand("p3-isa", "P3", direction="vmem-vector-width")]
    card = _card(tmp_path, cands, roofline={"bound": "memory"})
    r = esc.route_level(card)
    assert r["preferred"] == "P1", r
    assert r["level"] == "P2", "首选 P1 池耗尽 → 回退 P2：%r" % r
    assert r["fallback"], "回退链必须写进返回值：%r" % r
    levels = [f["level"] for f in r["fallback"]]
    assert levels[-1] == "P0", levels
    assert all(isinstance(f.get("why"), str) and f["why"] for f in r["fallback"]), r


def test_fallback_order_is_bottleneck_adjacency_not_level_number(tmp_path):
    """回退顺序按**瓶颈相邻性**，不是按层号：compute 是 P3→P4→P2→P1→P0。

    构造：P3 池耗尽 → 走 P4；P4 之后应先回 P2（而不是「P5」或按层号升序）。
    """
    cands = [_p0_cand(),
             _cand("p3-dead", "P3", direction="vmem-vector-width",
                   status="refuted"),
             _cand("p4-alive", "P4", direction="precision-drop"),
             _cand("p2-alive", "P2", direction="occupancy")]
    card = _card(tmp_path, cands, roofline={"bound": "compute"})
    r = esc.route_level(card)
    assert r["level"] == "P4", r
    levels = [f["level"] for f in r["fallback"]]
    assert levels[0] == "P2", (
        "compute 的回退顺序是 P3→P4→P2→P1→P0（相邻性，不是层号）：%r" % levels)
    assert levels[-1] == "P0", levels


# ------------------------------------------------------------------ ⑥ 方向名有效

def test_allowed_dirs_are_registered_in_class_members(tmp_path):
    """allowed_dirs 若非空，每个值都必须能在 `bound-to-class.yaml` 找到（防拼错）。"""
    ok = _all_class_member_dirs()
    assert {"occupancy", "layout-pack", "vmem-vector-width"} <= ok
    scenarios = [
        ("memory", {"bound": "memory"},
         [_cand("p1", "P1", direction="layout-pack")]),
        ("compute", {"bound": "compute"},
         [_cand("p3", "P3", direction="vmem-vector-width")]),
        ("mixed", {"bound": "mixed"},
         [_cand("p2", "P2", direction="occupancy")]),
    ]
    for name, roof, cands in scenarios:
        r = esc.route_level(_card(tmp_path / name, cands, roofline=roof))
        assert r["allowed_dirs"], (name, r)
        bad = set(r["allowed_dirs"]) - ok
        assert not bad, ("%s: allowed_dirs 有未登记的方向 %r" % (name, bad))
        assert set(r["allowed_classes"]) <= set(esc._class_members()), (
            "%s: allowed_classes 出现未知 class：%r" % (name, r["allowed_classes"]))
        # 每个 direction 必须真的属于该层的 surfaces（不是跨层抄来的）
        at_level = set((esc._surfaces_by_level().get(r["level"]) or {}).keys())
        assert set(r["allowed_dirs"]) <= at_level, (
            "%s: allowed_dirs 有不属于 %s 层的方向：%r"
            % (name, r["level"], set(r["allowed_dirs"]) - at_level))
    # P0 不返回 dirs（P0 不在 surfaces 里；空 = 不按 surfaces 收窄）
    r0 = esc.route_level(_card(tmp_path / "p0", [_p0_cand()],
                               roofline={"bound": "memory"}))
    assert r0["level"] == "P0" and r0["allowed_dirs"] == [], r0


# ------------------------------------------------------------------ ⑦ 库能力不足

def test_library_gap_routes_to_p0(tmp_path):
    """库能力不足 → P0 仍是合法首选（surfaces 没有 P0 也要能选中）。"""
    card = _card(tmp_path, [_p0_cand(),
                            _cand("p2", "P2", direction="occupancy")],
                 roofline={"bound": "mixed", "impl_status": "unsupported"})
    r = esc.route_level(card)
    assert r["bottleneck"]["kind"] == "library", r["bottleneck"]
    assert r["level"] == "P0", r
    assert "库" in r["reason"] or "换库" in r["reason"], r["reason"]


# ------------------------------------------------------------------ ⑧ 物理触顶

def test_physical_ceiling_blocks_routing(tmp_path):
    """物理触顶（M=160 档带宽 93.75% > 70%）→ blocked，不再晋级。"""
    card = _card(tmp_path, [_cand("p2", "P2", direction="occupancy")],
                 roofline={"bound": "memory", "shape": {"M": 160},
                           "bw_gbs": 1500.0, "peak_bw_gbs": 1600.0})
    r = esc.route_level(card)
    assert r["blocked"] is True, r
    assert r["level"] == "", r
    assert "触顶" in r["reason"], r["reason"]
    assert esc.required_level(card) == ""


# ------------------------------------------------------------------ ⑨ 委托关系

def test_required_level_delegates_to_route_level(tmp_path):
    card = _card(tmp_path, [_p0_cand(), _cand("p2", "P2")],
                 roofline={"bound": "mixed"})
    r = esc.route_level(card)
    assert r["level"] == esc.required_level(card) == "P2", r


def test_route_returns_contract_fields(tmp_path):
    card = _card(tmp_path, [_p0_cand(), _cand("p2", "P2")],
                 roofline={"bound": "mixed"})
    r = esc.route_level(card)
    for k in ("level", "axis", "reason", "allowed_classes", "allowed_dirs",
              "blocked", "fallback"):
        assert k in r, "缺少契约字段 %r：%r" % (k, r)
    assert r["axis"] in ("p", "language"), r
    assert isinstance(r["allowed_classes"], list), r
    assert isinstance(r["allowed_dirs"], list), r
    assert isinstance(r["blocked"], bool), r
    assert isinstance(r["fallback"], list), r
    assert r["reason"], "必须能自解释为什么转这层"


# ------------------------------------------------------------------ ⑩ 强制门

def test_gate_accepts_router_authorized_jump(tmp_path):
    """有瓶颈信号时，引擎路由抬高的层可跑（跳级由引擎授权，不要求候选自写理由）。"""
    card = _card(tmp_path, [_p0_cand(),
                            _cand("p3-isa", "P3", direction="vmem-vector-width",
                                  language="hip")],
                 roofline={"bound": "compute"})
    assert esc.route_level(card)["level"] == "P3"
    assert esc.gate_problems(card, "p3-isa") == [], (
        "路由已把最低可做层抬到 P3，P3 候选必须可跑：%r"
        % esc.gate_problems(card, "p3-isa"))
    # P0 换库（换实现栈）豁免 P 轴（业主批准：也接受库路线；见 test_escalation
    # test_p0_swap_is_exempt_from_level_gate）。跳级门的「未授权」语义由非 P0
    # 候选验证（见 test_gate_still_blocks_unauthorized_skip_without_signal）。
    assert esc.gate_problems(card, "p0-a") == []


def test_gate_still_blocks_unauthorized_skip_without_signal(tmp_path):
    """无瓶颈信号时跳级门语义不变：agent 自由跳级仍要理由 + 证据。"""
    card = _card(tmp_path, [_p0_cand(), _cand("p2", "P2")])   # 无 roofline/bottleneck
    probs = esc.gate_problems(card, "p2")
    assert any("跳级" in p and "未授权" in p for p in probs), probs
