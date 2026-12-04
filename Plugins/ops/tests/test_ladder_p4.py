#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0–P4 五层阶梯的判据测试（2026-12-04）。

## 守什么

业主 B3 要求「按层递进」。阶梯能跑通依赖四个**容易悄悄坏掉**的点，
每个都在这里守着（都是实测踩过的）：

① **P0 归因豁免**：P0 换库的瓶颈证据在 registry 的 `coverage` 里，
   不在 surfaces.yaml（换库没有对应攻击面 id）。不放行 → P0 永久跑不了，
   阶梯第一级就断。缺 coverage 的仍必须被挡（那才是真没归因）。

② **surface→class 单一真源**：`_class_of` 必须优先读 `surfaces.yaml` 的 `class`
   字段。曾经它只读 `bound-to-class.yaml::class_members`，而那份漏了 4 条
   （epilogue-expansion / lds-read-form / mls-path / vmem-vector-width）→
   这些手法生成的候选被误判「不在 surfaces.yaml 里」→ P3/P4 断在这里。

③ **两份映射不许再漂移**：`class_members` 是派生视图，必须与 surfaces 一致。

④ **低层优先贯穿两阶段**：P0 已实现可跑时，不该继续实现 P1–P4
   （否则 agent 把五层全写了才回来跑第一层）。

⑤ **生成器**：`gen_level_candidates.py` 要能产出 P1–P4 候选并登记 directions。
"""
import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
REFS = REPO / "Plugins" / "ops" / "skills" / "op-optimize" / "references"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loop = _load("_loop_ladder", ENGINE / "loop.py")
ns = _load("_ns_ladder_t", ENGINE / "nextstep.py")


# ---------------------------------------------------------------- ① P0 归因豁免

def _card_dir(tmp_path, cands):
    card = tmp_path / "op-ladder"
    card.mkdir()
    (card / "roofline.json").write_text(
        '{"binding": "occupancy", "bound": "mixed", "layer": "implementation",'
        ' "achieved_tf": 90.0, "achievable_tf": 214.0, "gap": 2.38,'
        ' "remaining": 0.5, "layer_why": "VGPR",'
        ' "pmc_crosscheck": {"likely_limiter": "VGPR", "residency": "vgpr"}}',
        encoding="utf-8")
    (card / "candidates.yaml").write_text(
        yaml.safe_dump({"candidates": cands, "directions": []}, allow_unicode=True),
        encoding="utf-8")
    return card


def _p0(with_coverage=True):
    c = {"id": "p0-x", "level": "P0", "direction": "swap-library",
         "status": "pending", "library": "lightop", "expect": "-3%"}
    if with_coverage:
        c["coverage"] = {"binding_hit": True, "hw_ok": True, "not_for_clear": True}
    return c


def test_p0_with_coverage_passes_attribution(tmp_path):
    """P0 + library + coverage 三件齐 → 归因门放行（它的证据在 coverage 里）。"""
    card = _card_dir(tmp_path, [_p0()])
    doc = yaml.safe_load((card / "candidates.yaml").read_text(encoding="utf-8"))
    probs = loop.bottleneck_problems(doc, card=card)
    assert probs == [], probs


def test_p0_without_coverage_still_rejected(tmp_path):
    """缺 coverage 的 P0 仍必须被挡 —— 那才是真没归因。"""
    card = _card_dir(tmp_path, [_p0(with_coverage=False)])
    doc = yaml.safe_load((card / "candidates.yaml").read_text(encoding="utf-8"))
    probs = loop.bottleneck_problems(doc, card=card)
    assert probs, "没有 coverage 的换库候选不该放行"


def test_non_p0_swap_library_still_rejected(tmp_path):
    """豁免只给 P0：P1 用 swap-library 这种不在 surfaces 的方向仍要被挡。"""
    card = _card_dir(tmp_path, [{"id": "p1-x", "level": "P1",
                                 "direction": "swap-library", "status": "pending",
                                 "library": "lightop",
                                 "coverage": {"binding_hit": True}}])
    doc = yaml.safe_load((card / "candidates.yaml").read_text(encoding="utf-8"))
    probs = loop.bottleneck_problems(doc, card=card)
    assert probs, "P1 不该蹭 P0 的豁免"


# ---------------------------------------------------------------- ② _class_of 真源

@pytest.mark.parametrize("sid,expect", [
    ("layout-pack", "layout"),
    ("occupancy", "residency"),
    ("precision-drop", "precision"),
    ("vmem-vector-width", "isa-policy"),      # ← 曾因 class_members 漂移而解析失败
    ("epilogue-expansion", "pipeline"),        # ← 同上
    ("lds-read-form", "isa-policy"),           # ← 同上
    ("mls-path", "isa-policy"),                # ← 同上
])
def test_class_of_reads_surfaces_all_levels(sid, expect):
    assert loop._class_of(sid) == expect, (
        "%r 的 class 解析错了 —— surfaces.yaml 里明明是 %r" % (sid, expect))


def test_class_of_unknown_returns_none():
    assert loop._class_of("never-heard-of-this") is None


# ---------------------------------------------------------------- ③ 两份映射不许漂移

def test_class_members_matches_surfaces():
    """`class_members` 是派生视图：必须与 surfaces.yaml 的 class 完全一致。"""
    sd = yaml.safe_load((REFS / "surfaces.yaml").read_text(encoding="utf-8"))
    items = sd if isinstance(sd, list) else (sd.get("surfaces") or [])
    surf = {str(i.get("id")): str(i.get("class"))
            for i in items if isinstance(i, dict) and i.get("id")}
    bd = yaml.safe_load((REFS / "bound-to-class.yaml").read_text(encoding="utf-8"))
    mem = {sid: cls for cls, ids in (bd.get("class_members") or {}).items()
           for sid in (ids or [])}
    missing = sorted(set(surf) - set(mem))
    extra = sorted(set(mem) - set(surf))
    assert not missing, "class_members 缺 %s（会误判「不在 surfaces.yaml 里」）" % missing
    assert not extra, "class_members 多出 %s" % extra
    bad = {k: (surf[k], mem[k]) for k in surf if surf[k] != mem[k]}
    assert not bad, "class 不一致：%s" % bad


# ---------------------------------------------------------------- ④ 低层优先贯穿两阶段

_ADAPTER = '''VARIANTS = ("v_p0",)


def build_inputs(p, **k):
    return {}


def get_runner(n, **k):
    return lambda *a, **kw: None
'''


def test_lower_level_runnable_defers_higher_implement(tmp_path):
    """P0 已实现可跑 + P1 待实现 → 先跑 P0（ab_test），别急着实现 P1。"""
    card = tmp_path / "op-defer"
    (card / "bench").mkdir(parents=True)
    (card / "shapes.yaml").write_text("pub-2048:\n  params:\n    M: 2048\n", encoding="utf-8")
    (card / "contract.yaml").write_text(
        "op: t\ntolerance:\n  vs_fp32_ref:\n    mode: tolerance\n    max_abs: 0.05\n",
        encoding="utf-8")
    (card / "_common.py").write_text(_ADAPTER, encoding="utf-8")
    (card / "bench" / "ab.py").write_text("# stub\n", encoding="utf-8")
    (card / "variants.yaml").write_text("variants: []\n", encoding="utf-8")
    (card / "roofline.json").write_text(
        '{"binding": "occupancy", "bound": "mixed", "layer": "implementation",'
        ' "achieved_tf": 90.0, "achievable_tf": 214.0, "gap": 2.38,'
        ' "remaining": 0.5, "layer_why": "VGPR",'
        ' "pmc_crosscheck": {"likely_limiter": "VGPR", "residency": "vgpr"}}',
        encoding="utf-8")
    cands = [
        {"id": "p0-run", "level": "P0", "direction": "swap-library",
         "status": "pending", "variant": "v_p0", "library": "lightop",
         "coverage": {"binding_hit": True}, "expect": "-3%"},
        {"id": "p1-todo", "level": "P1", "direction": "layout-pack",
         "status": "pending", "expect": "-15%"},
    ]
    (card / "candidates.yaml").write_text(yaml.safe_dump({
        "directions": [{"id": "swap-library", "status": "open", "refutes": 0},
                       {"id": "layout-pack", "status": "open", "refutes": 0}],
        "candidates": cands}, allow_unicode=True), encoding="utf-8")
    p = ns.plan_next(card)
    assert p.get("task_type") == "ab_test", (
        "P0 已可跑，应该先跑它而不是实现 P1：%r" % p.get("task_type"))
    det = p.get("detail") or {}
    assert str(det.get("tag")) == "p0-run", det.get("tag")


# ---------------------------------------------------------------- ⑤ 生成器

gen = _load("_gen_level", REPO / "scripts" / "gen_level_candidates.py")


def test_generator_covers_all_four_levels():
    """surfaces.yaml 的 P1/P2/P3/P4 每条都要能变成候选（带 level）。"""
    items = gen._load_surfaces()
    for lv in ("P1", "P2", "P3", "P4"):
        sub = [s for s in items if str(s.get("level")).upper() == lv]
        assert sub, "surfaces.yaml 没有 %s 层手法" % lv
        for s in sub:
            c = gen._candidate_of(s)
            assert c["level"] == lv, (s.get("id"), c["level"])
            assert c["id"].startswith("p%d-" % int(lv[1])), c["id"]
            assert c["direction"] == s.get("id")
            assert c["variant"] in (None, ""), "生成的候选不该自带 variant（要 agent 实现）"


def test_generator_expect_is_parseable():
    """`check_expect` 只认 `-?\\d+(\\.\\d+)?%`，归一化必须过。"""
    import re
    for s in gen._load_surfaces():
        c = gen._candidate_of(s)
        assert re.fullmatch(r"-?\d+(\.\d+)?%", c["expect"]), (s.get("id"), c["expect"])


def test_p4_precision_drop_keeps_legality():
    """P4 会改数值 → 必须把 surface 的 legality 原样带进候选，跑失败才能说卡在哪。"""
    p4 = [s for s in gen._load_surfaces() if str(s.get("level")).upper() == "P4"]
    assert p4, "surfaces.yaml 缺 P4"
    c = gen._candidate_of(p4[0])
    assert c["level"] == "P4"
    assert c["legality"], "P4 候选必须带 legality（max_abs / nonfinite 约束）"
    assert any("max_abs" in str(x) or "finite" in str(x) for x in c["legality"]), c["legality"]
