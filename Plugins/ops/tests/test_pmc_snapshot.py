# -*- coding: utf-8 -*-
"""简报里的 PMC 数字必须跟着源码走（2026-12-05 业主反例）。

## 漏洞
`knowledge/brief.md` 的人工段会把 PMC 读数**抄进正文**：
「真实驻留 2 CTA/CU、等 LDS 4.63 周期、LDS 32 KB，证据 runs/pmc/xxx.json」。
一旦 `kernels/` 下的实现换了 tile / LDS 布局，这些绝对值就作废，
但抄写文本不会自己变 —— agent 读到的是上一版实现的结论，还当现状用。

`ctx.tool_evidence_fresh` + `profiled_source_sha256` 那条链管的是**台账证据**，
简报是另一条投递通道，覆盖不到。所以在 `brief.py` 里单独判一次，写进 auto 的
summary 区（agent 每轮都会读 summary）。

## 判据
最新 `runs/pmc/*.json` 的 mtime vs 当前被测源码的 mtime：
源码更晚 ⇒ 记录描述的是上一版实现 ⇒ 简报里那段 PMC 过期，必须重测。
刻意不重算 sha：PMC 指纹是「driver + impl.py + kernels.py」的合并值，
和单文件 hash 不可直接比（2026-12-05 自己就这么比错过一次）。
"""
import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

_spec = importlib.util.spec_from_file_location("_brief_pmc_snap", str(ROOT / "scripts/brief.py"))
BRIEF = importlib.util.module_from_spec(_spec)
sys.modules["_brief_pmc_snap"] = BRIEF
_spec.loader.exec_module(BRIEF)


def _card(tmp_path, *, record_age=0.0):
    """最小卡：kernels/ + baselines/ + 一条 PMC 记录。record_age 单位秒（正=更早）。"""
    c = tmp_path / "card"
    for d in ("kernels", "kernels/reference/hbird", "baselines", "scripts",
              "runs/pmc", "runs/loop", "knowledge"):
        (c / d).mkdir(parents=True, exist_ok=True)
    (c / "kernels/moe_ops.cpp").write_text("// v1\n", encoding="utf-8")
    (c / "kernels/gemm1_hip.cpp").write_text("// v1\n", encoding="utf-8")
    (c / "kernels/reference/hbird/ref.hip").write_text("// ref\n", encoding="utf-8")
    (c / "baselines/impl.py").write_text("# adapter\n", encoding="utf-8")
    rec = c / "runs/pmc/20261205T074846.json"
    rec.write_text("{}", encoding="utf-8")
    base = 1_790_000_000.0 - record_age
    os.utime(rec, (base, base))
    for p in c.rglob("*"):
        if p.is_file() and p != rec:
            os.utime(p, (base - 60, base - 60))
    return c, rec


def test_no_pmc_record_is_none(tmp_path):
    c, rec = _card(tmp_path)
    rec.unlink()
    assert BRIEF.pmc_snapshot_status(c) is None


def test_fresh_snapshot_not_stale(tmp_path):
    c, _ = _card(tmp_path)
    st = BRIEF.pmc_snapshot_status(c)
    assert st is not None
    assert st["stale"] is False, st
    assert st["changed"] == []
    assert st["checked"] >= 2


def test_kernel_edit_after_record_is_stale(tmp_path):
    c, rec = _card(tmp_path)
    rec_m = rec.stat().st_mtime
    os.utime(c / "kernels/moe_ops.cpp", (rec_m + 300, rec_m + 300))
    st = BRIEF.pmc_snapshot_status(c)
    assert st["stale"] is True
    assert "kernels/moe_ops.cpp" in st["changed"]


def test_baseline_edit_also_counts(tmp_path):
    c, rec = _card(tmp_path)
    rec_m = rec.stat().st_mtime
    os.utime(c / "baselines/impl.py", (rec_m + 30, rec_m + 30))
    st = BRIEF.pmc_snapshot_status(c)
    assert st["stale"] is True
    assert "baselines/impl.py" in st["changed"]


def test_reference_dir_change_is_ignored(tmp_path):
    """kernels/reference/ 是参考资料，不参与编译 —— 改它不算过期。"""
    c, rec = _card(tmp_path)
    rec_m = rec.stat().st_mtime
    os.utime(c / "kernels/reference/hbird/ref.hip", (rec_m + 900, rec_m + 900))
    st = BRIEF.pmc_snapshot_status(c)
    assert st["stale"] is False, st


def test_one_second_tolerance(tmp_path):
    """记录与源码同批写盘（差 <1s）不算改过。"""
    c, rec = _card(tmp_path)
    rec_m = rec.stat().st_mtime
    os.utime(c / "kernels/moe_ops.cpp", (rec_m + 0.5, rec_m + 0.5))
    assert BRIEF.pmc_snapshot_status(c)["stale"] is False


def _ctx_for(card):
    return {
        "card": card, "records": [], "rounds": [], "reruns": [],
        "best_known": None, "best_known_lines": [],
        "roofline": None, "roofline_lines": [],
        "candidates": (0, None, None), "candidates_lines": [],
        "variants": [], "common_lines": [],
        "strategy_entries": [], "persisted_variants": [],
        "must_beat": None, "must_beat_src": None,
        "must_beat_pick": None, "must_beat_miss": None,
        "pmc": None, "pmc_snapshot": BRIEF.pmc_snapshot_status(card),
    }


def test_summary_warns_when_stale(tmp_path):
    c, rec = _card(tmp_path)
    rec_m = rec.stat().st_mtime
    os.utime(c / "kernels/gemm1_hip.cpp", (rec_m + 600, rec_m + 600))
    lines = BRIEF.render_summary(_ctx_for(c))
    hit = [x for x in lines if "PMC 快照已过期" in x]
    assert hit, "\n".join(lines)
    assert "gemm1_hip.cpp" in hit[0]
    assert "重测" in hit[0]


def test_summary_silent_when_fresh(tmp_path):
    c, _ = _card(tmp_path)
    lines = BRIEF.render_summary(_ctx_for(c))
    assert not [x for x in lines if "PMC 快照" in x]
