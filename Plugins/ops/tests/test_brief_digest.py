# -*- coding: utf-8 -*-
"""简报要带工具读数（2026-12-05）：MCP 调用率 1-3% 的治法是「供给」不是「加门」。

## 实测
49-58 十轮：MCP 调用 0/2/2/3/1/5/1/…/2（58 是 2/121 = 1.7%）。
57 加了推导门仍然 0 次真执行；58 把流程门全关，只靠 brief 里的推导指令 + 脚本自动记账，
derive_hip_plan 反而 0→2。**缺的是供给**。

## 另一层：简报被行数上限冻结了
`op-moe-layer-l1` 的 brief 168 行，人工区 150+ 行，而 LINE_LIMIT=80 判的是**总行数**
⇒ `--update` 一直 `over_limit` 拒写，简报冻结在最后一次成功渲染的状态。
冻结之后往里加什么都不会到达 agent。所以上限只该管 auto 区（机器可改的那段）。

本文件锁住三件事：
1. auto 区限行，人工区不计入；
2. PMC / kernel_trace / derive 的读数真的出现在 summary 里；
3. 没有产物时不渲染（别造空话）。
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

_spec = importlib.util.spec_from_file_location("_brief_digest", str(ROOT / "scripts/brief.py"))
BRIEF = importlib.util.module_from_spec(_spec)
sys.modules["_brief_digest"] = BRIEF
_spec.loader.exec_module(BRIEF)


def _card(tmp_path):
    c = tmp_path / "card"
    for d in ("kernels", "runs/pmc", "runs/kernel-trace", "runs/hip-plan", "knowledge"):
        (c / d).mkdir(parents=True, exist_ok=True)
    (c / "kernels/moe_ops.cpp").write_text("// v1\n", encoding="utf-8")
    return c


def _pmc(c, *, lds=32768, vgpr=80, insts=632832, wait=2952145, bank=75776):
    d = {"ts": "20261205T204521", "kernel": "_gemm1_swiglu", "launches": 13,
         "geometry": {"lds": lds, "arch_vgpr": vgpr, "grd": "163840", "wgr": "512"},
         "metrics": {"SQ_INSTS_LDS": insts, "SQ_WAIT_INST_LDS": wait,
                     "SQ_LDS_BANK_CONFLICT": bank, "GRBM_COUNT": 144363.0}}
    p = c / "runs/pmc/20261205T204521.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    return p


def _trace(c):
    d = {"ts": "20261205T204500",
         "artifacts": {"dispatches": [
             {"kernel": "void _gemm1_swiglu(...)", "duration_us": 105.2},
             {"kernel": "void _gemm2(...)", "duration_us": 62.6},
             {"kernel": "_gemm1_swiglu", "duration_us": 31.0},
             {"kernel": "_gate_route", "duration_us": 14.4},
         ]}}
    p = c / "runs/kernel-trace/trace.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    return p


def _plan(c):
    d = {"ts": "20261205T202036",
         "tile_candidates": [{"BM": 64, "BN": 64, "warps": 4}],
         "expected": {"residency_2": {"ideal_us": 47.9, "ideal_speedup": 2.0}}}
    p = c / "runs/hip-plan/20261205T202036.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    return p


def _ctx(card, digest):
    return {
        "card": card, "records": [], "rounds": [], "reruns": [],
        "best_known": None, "best_known_lines": [],
        "roofline": None, "roofline_lines": [],
        "candidates": (0, None, None), "candidates_lines": [],
        "variants": [], "common_lines": [],
        "strategy_entries": [], "persisted_variants": [],
        "must_beat": None, "must_beat_src": None,
        "must_beat_pick": None, "must_beat_miss": None,
        "pmc": None, "pmc_snapshot": None, "digest": digest,
    }


# ── 1. 行数上限只管 auto 区 ─────────────────────────────
def test_auto_lines_exclude_manual_region():
    text = "\n".join(
        ["<!-- auto:begin summary -->", "- 一行", "<!-- auto:end summary -->"]
        + ["人工区废话 %d" % i for i in range(150)]
    )
    assert BRIEF.auto_line_count(text) == 3
    assert len(text.splitlines()) == 153


# ── 2. 三种读数都要出现 ─────────────────────────────────
def test_pmc_bullet(monkeypatch, tmp_path):
    c = _card(tmp_path)
    _pmc(c)
    dg = BRIEF.artifact_digest(c)
    assert dg["pmc"]["wait_per_lds"] > 4.6
    assert dg["pmc"]["bank_pct"] > 11
    out = "\n".join(BRIEF.render_summary(_ctx(c, dg)))
    assert "PMC 读数" in out
    assert "32KB" in out and "VGPR 80" in out
    assert "4.66" in out or "4.67" in out


def test_trace_bullet(tmp_path):
    c = _card(tmp_path)
    _trace(c)
    dg = BRIEF.artifact_digest(c)
    out = "\n".join(BRIEF.render_summary(_ctx(c, dg)))
    assert "kernel_trace 读数" in out
    # 同名 kernel 应合并（105.2 + 31.0），占第一
    assert "_gemm1_swiglu" in out
    assert dg["trace"]["n_kernels"] == 3


def test_plan_bullet(tmp_path):
    c = _card(tmp_path)
    _plan(c)
    dg = BRIEF.artifact_digest(c)
    out = "\n".join(BRIEF.render_summary(_ctx(c, dg)))
    assert "推导区间" in out
    assert "47.9" in out
    assert "非实测" in out          # 必须标清不是实测，否则会被当读数混比


def test_trace_ns_field(tmp_path):
    """真卡 trace.json 用 dur_ns（纳秒），必须能换算成 µs —— 否则这行永远不出现。"""
    c = _card(tmp_path)
    p = c / "runs/kernel-trace/trace.json"
    p.write_text(json.dumps({"ts": "t", "artifacts": {"dispatches": [
        {"kernel": "_gemm1_swiglu", "dur_ns": 105200.0},
        {"kernel": "_gemm2", "dur_ns": 62600.0},
    ]}}), encoding="utf-8")
    dg = BRIEF.artifact_digest(c)
    assert dg["trace"] is not None
    assert abs(dg["trace"]["total_us"] - 167.8) < 0.05


def test_no_artifacts_no_bullets(tmp_path):
    c = _card(tmp_path)
    dg = BRIEF.artifact_digest(c)
    out = "\n".join(BRIEF.render_summary(_ctx(c, dg)))
    assert "PMC 读数" not in out
    assert "kernel_trace 读数" not in out
    assert "推导区间" not in out


def test_pmc_list_and_isa_histogram(tmp_path):
    """多份 PMC 对照 + ISA 直方图（49KB 原文不进上下文，只给指令族计数）。"""
    c = _card(tmp_path)
    _pmc(c)
    import shutil
    shutil.copy(c / "runs/pmc/20261205T204521.json",
                c / "runs/pmc/20261205T100000.json")
    (c / "runs/isa").mkdir(parents=True, exist_ok=True)
    (c / "runs/isa/gemm1_swiglu.ISA").write_text(
        ".text\n v_mfma_f32_16x16x16\n ds_read_b64\n global_load_dwordx4\n v_add_f32\n",
        encoding="utf-8")
    dg = BRIEF.artifact_digest(c)
    assert dg.get("pmc_list") and len(dg["pmc_list"]) == 2
    out = "\n".join(BRIEF.render_summary(_ctx(c, dg)))
    assert "PMC 对照" in out
    assert "ISA 直方图" in out and "mfma 1" in out
