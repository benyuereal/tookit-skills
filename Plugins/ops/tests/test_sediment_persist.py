# -*- coding: utf-8 -*-
"""P9（2026-12-05）：沉淀回写闭环 —— persist 白名单只认 best_known.json。

断点：`_step_knowledge` 只回写 `knowledge/best_known.json` 一个文件，而 agent 的
机制沉淀落在 `kernels/COMPILE-FAQ.md` 与 `knowledge/` 其它 md —— 全不在白名单里，
persist 一结束就随 attempt 目录沉没。

实测 attempt-52：`written.knowledge = false`，它自己试出的
「mmac 算的是 C = A @ Bᵀ、B 不需转置」只写进 report.md，下一轮读不到。

铁律：只回写「本轮新增/改动」的文档，不许整目录覆盖。
"""
import importlib.util
import os
import sys
import time
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "persist", Path(__file__).resolve().parents[1] / "engine" / "persist.py")
P = importlib.util.module_from_spec(_spec)
sys.modules["persist"] = P
_spec.loader.exec_module(P)


def _mk(tmp_path):
    src = tmp_path / "attempt" / "card"
    tgt = tmp_path / "repo" / "card"
    for d in ("knowledge", "kernels"):
        (src / d).mkdir(parents=True)
        (tgt / d).mkdir(parents=True)
    return src, tgt


def _ctx(src, tgt, dry=False):
    return {"attempt_card": src, "card_dir": tgt, "dry_run": dry, "skipped": []}


def _age(p, secs):
    """把 mtime 往前/往后挪。"""
    t = time.time() + secs
    os.utime(p, (t, t))


def test_new_sediment_doc_is_written_back(tmp_path):
    src, tgt = _mk(tmp_path)
    (src / "kernels" / "COMPILE-FAQ.md").write_text("## mmac 布局\nC = A @ Bᵀ\n",
                                                   encoding="utf-8")
    r = P._step_sediment(_ctx(src, tgt))
    assert "kernels/COMPILE-FAQ.md" in r["wrote"], r
    assert (tgt / "kernels" / "COMPILE-FAQ.md").is_file()


def test_impl_source_not_written_back(tmp_path):
    """`.hip` / `.so` 是交付物，不是沉淀 —— 不许回写。"""
    src, tgt = _mk(tmp_path)
    (src / "kernels" / "moe_gemm1.hip").write_text("// impl", encoding="utf-8")
    (src / "kernels" / "libmoe_ops.so").write_bytes(b"\x7fELF")
    r = P._step_sediment(_ctx(src, tgt))
    assert r["wrote"] == [], r
    assert not (tgt / "kernels" / "moe_gemm1.hip").exists()


def test_newer_repo_version_not_overwritten(tmp_path):
    """仓库那份更新时，attempt 的旧版不许盖它。"""
    src, tgt = _mk(tmp_path)
    (src / "knowledge" / "x.md").write_text("attempt 旧版\n", encoding="utf-8")
    _age(src / "knowledge" / "x.md", -99999)
    (tgt / "knowledge" / "x.md").write_text("仓库更新版\n", encoding="utf-8")
    _age(tgt / "knowledge" / "x.md", +9999)
    r = P._step_sediment(_ctx(src, tgt))
    assert r["wrote"] == [], r
    assert (tgt / "knowledge" / "x.md").read_text(encoding="utf-8") == "仓库更新版\n"
    assert any("拒绝覆盖" in s["reason"] for s in r["skipped"]), r["skipped"]


def test_identical_content_is_noop(tmp_path):
    src, tgt = _mk(tmp_path)
    body = "一样的内容\n"
    (src / "knowledge" / "y.md").write_text(body, encoding="utf-8")
    (tgt / "knowledge" / "y.md").write_text(body, encoding="utf-8")
    r = P._step_sediment(_ctx(src, tgt))
    assert r["wrote"] == [], r


def test_older_repo_version_gets_updated(tmp_path):
    """attempt 更新 ⇒ 覆盖仓库的旧版。"""
    src, tgt = _mk(tmp_path)
    (src / "knowledge" / "z.md").write_text("attempt 新版\n", encoding="utf-8")
    (tgt / "knowledge" / "z.md").write_text("仓库旧版\n", encoding="utf-8")
    _age(tgt / "knowledge" / "z.md", -99999)
    r = P._step_sediment(_ctx(src, tgt))
    assert "knowledge/z.md" in r["wrote"], r
    assert (tgt / "knowledge" / "z.md").read_text(encoding="utf-8") == "attempt 新版\n"


def test_dry_run_writes_nothing(tmp_path):
    src, tgt = _mk(tmp_path)
    (src / "knowledge" / "d.md").write_text("x\n", encoding="utf-8")
    r = P._step_sediment(_ctx(src, tgt, dry=True))
    assert "knowledge/d.md" in r["wrote"], r
    assert not (tgt / "knowledge" / "d.md").exists()


def test_nested_reference_docs_are_covered(tmp_path):
    """`kernels/reference/` 下的 NOTICE 也要能回写。"""
    src, tgt = _mk(tmp_path)
    (src / "kernels" / "reference").mkdir(parents=True)
    (src / "kernels" / "reference" / "NOTE.md").write_text("n\n", encoding="utf-8")
    r = P._step_sediment(_ctx(src, tgt))
    assert any("reference/NOTE.md" in w for w in r["wrote"]), r
