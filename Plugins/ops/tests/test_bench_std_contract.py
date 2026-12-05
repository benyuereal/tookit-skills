# -*- coding: utf-8 -*-
"""P1-C 交付物契约测试：impl 路径必须能被 harness 解析；非 ACCEPTED 数字不可 claim。

两个残留都是 attempt-62 真臂实测暴露的（2026-12-06 监控报告 §7）：

  ② **impl 路径口径**：交付物写 `baselines/impl-hip-gemm1.py`（相对卡根），
     harness `enforce_accuracy` 按 **attempt 根**（cwd）解析 →
     「impl 文件不存在」→ `accuracy.ok=false`，整轮交付物判无效。
  ③ **REJECTED_ACCURACY 数字入交付物**：`write_bench_std` 在判定之前写盘，
     于是算错的那版（max_abs=5.13 / cosine=0.783）的 0.2232/0.3837 ms 也进了
     `results/bench_std.json`；agent 回退实现后 harness 精度门跑**回退后的代码**
     是过的 → 「数值正确 + 数字来自错实现」的假账。

验收口径（task-38）：impl 路径按 harness 语义（绝对直用 / 相对 join(cwd)）必须
落地；非 ACCEPTED（尤其 REJECTED_ACCURACY）的形状不得留在 bench_std 的 shapes[]。
全部用例无 GPU（只读文件、不 import torch、不跑子进程）。
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
LOOP_PY = ENGINE / "loop.py"

sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(REPO / "Plugins" / "ops"))
sys.path.insert(0, str(REPO / "scripts"))


def _load(name, path):
    """按路径加载模块（与本仓其他测试同一套写法，--import-mode=importlib 兼容）。"""
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


loop = _load("_bsc_loop", LOOP_PY)
deliv = loop._DELIV
# 防回归：临时卡记录不许灌进真实 memory/ledger（test_loop 曾灌 147 条假记录）
loop.MEMORY_WRITE = False


# ----------------------------------------------------------------------
# 夹具：最小卡 / ab 结果 / harness 解析模拟
# ----------------------------------------------------------------------

def _write(p, text):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _card(root, name="op-fixture"):
    """最小卡：candidates.yaml + _common.py + baselines/impl_arm.py。"""
    card = Path(root) / name
    _write(card / "candidates.yaml", "\n".join([
        "defaults:", "  base: impl-a", "  bench_args: []",
        "directions:", "  - id: baseline", "    statement: 夹具方向",
        "    status: open", "    refutes: 0",
        "candidates:", "  - id: c-impl", "    direction: baseline",
        "    status: pending", "    priority: 1", "    variant: v-impl",
        "refuted: []", "",
    ]))
    _write(card / "_common.py",
           'VARIANTS = ("v-impl",)\n\n\n'
           'def get_runner(name, **kw):\n'
           '    return lambda *a, **k: None\n')
    _write(card / "baselines" / "impl_arm.py",
           "def moe_layer(*args, **kwargs):\n    return None\n")
    return card


def _ab(ms=0.9, base_ms=1.0, tag="v-impl", shape="pub-2048", iters=50):
    """一份能写出交付物的 ab 结果（50 iters 过迭代下限门）。"""
    return {
        "shape": {"shape": shape, "params": {"M": 2048}},
        "measure_mode": "event_isolated",
        "caliber": {"iters": iters},
        "runs": [{
            "shape": shape, "params": {"M": 2048},
            "base_ms": base_ms, "base_mad": 1e-3,
            "variants": [{"tag": tag, "ms": ms, "mad": 1e-3}],
        }],
    }


def _multi_ab(rows):
    """多档 ab：rows = [(shape, ms, tag), ...]。"""
    runs = [{"shape": shape, "params": {"M": 2048},
             "base_ms": 1.0, "base_mad": 1e-3,
             "variants": [{"tag": tag, "ms": ms, "mad": 1e-3}]}
            for shape, ms, tag in rows]
    return {"shape": {"shape": rows[0][0], "params": {"M": 2048}},
            "measure_mode": "event_isolated",
            "caliber": {"iters": 50}, "runs": runs}


def _rec(shape, cand_ms, decision, tag="v-impl"):
    """一条本轮账本记录（本任务只用到 cand_ms/shape/decision 三个字段）。"""
    return {"tag": tag, "shape": shape, "cand_ms": cand_ms, "decision": decision}


def _harness_resolve(impl, cwd):
    """复刻 harness `launch.py::enforce_accuracy` 的 impl 解析段（不含 torch 部分）。

    原文（约 2534-2547 行）：
        impl = str(doc.get("impl") or "").split("—")[0].strip()
        rel, entry = impl.rsplit(":", 1)
        ipath = rel if os.path.isabs(rel) else os.path.join(cwd, rel)
        ...
    """
    head = str(impl or "").split("—")[0].strip()
    assert ":" in head, "impl 不是 file:entry：%r" % impl
    rel, entry = head.rsplit(":", 1)
    rel, entry = rel.strip(), entry.strip()
    ipath = rel if os.path.isabs(rel) else os.path.join(cwd, rel)
    if not os.path.isfile(ipath) and os.path.isfile(ipath + ".py"):
        ipath = ipath + ".py"      # 臂常把 impl 写成不带 .py
    return ipath, entry


def _write_deliverable(tmp_path, monkeypatch, card, ab, variants=None,
                       impl_str="baselines/impl_arm.py:moe_layer"):
    monkeypatch.setattr(deliv, "REPO_ROOT", tmp_path / "repo-no-git")
    out = tmp_path / "results" / "bench_std.json"
    p = loop.write_bench_std(out, card, ab, variants or {"v-impl"},
                             impl_str=impl_str)
    assert p is not None, "夹具前提：write_bench_std 应写出交付物"
    return Path(p)


# ----------------------------------------------------------------------
# ② impl 路径：必须按 harness 的 cwd（臂里 = attempt 根）解析得到
# ----------------------------------------------------------------------

def test_impl_path_resolves_from_attempt_root(tmp_path, monkeypatch):
    """臂布局（attempt/skill/Plugins/.../<card>）+ 从卡目录起跑 → impl 可解析。

    修复前：out_rel 取相对 **cwd（卡根）** 的 `baselines/impl_arm.py`，harness 按
    **attempt 根** join → 文件不存在 → `accuracy.ok=false`（attempt-62 真臂原文）。
    修复后：写 attempt 根相对路径，harness 语义解析必须落地。
    """
    attempt = tmp_path / "attempt-99"
    skill = attempt / "skill"
    card = _card(skill / "Plugins" / "ops" / "skills")
    # `_loader` 在臂里找不到 .git → 回落到 `<attempt>/skill`，父目录即 attempt 根
    monkeypatch.setattr(deliv, "REPO_ROOT", skill)
    saved = os.getcwd()
    os.chdir(card)                     # 等价真臂：agent 在卡目录起跑 loop.py
    try:
        out = attempt / "results" / "bench_std.json"
        p = loop.write_bench_std(out, card, _ab(), {"v-impl"},
                                 impl_str="baselines/impl_arm.py:moe_layer")
    finally:
        os.chdir(saved)
    doc = json.loads(Path(p).read_text(encoding="utf-8"))
    iv = doc.get("impl_verified") or {}
    assert iv.get("path_base") == "attempt_root", \
        "impl 没按 attempt 根写：%r" % iv
    assert iv.get("path") == \
        "skill/Plugins/ops/skills/op-fixture/baselines/impl_arm.py", \
        "impl 相对路径不是 attempt 根相对：%r" % iv.get("path")

    ipath, entry = _harness_resolve(doc["impl"], str(attempt))
    assert Path(ipath).is_file(), "harness 从 attempt 根解析不到 impl：%r" % doc["impl"]
    assert entry == "moe_layer"

    # 防回归：修复前那种卡根相对写法，在 attempt 根下必须解析不到
    assert not (attempt / "baselines" / "impl_arm.py").is_file(), \
        "夹具意外让旧写法也能解析，测试失去意义"


def test_impl_path_absolute_when_outside_harness_base(tmp_path, monkeypatch):
    """卡不在 harness 基准下（仓外临时卡等）→ 写绝对路径（harness 有 isabs 分支）。"""
    harness = tmp_path / "attempt-99" / "skill"
    harness.mkdir(parents=True)
    monkeypatch.setattr(deliv, "REPO_ROOT", harness)
    card = _card(tmp_path / "elsewhere")
    impl_abs = str(card / "baselines" / "impl_arm.py")
    out = tmp_path / "attempt-99" / "results" / "bench_std.json"
    p = loop.write_bench_std(out, card, _ab(), {"v-impl"},
                             impl_str=impl_abs + ":moe_layer")
    doc = json.loads(Path(p).read_text(encoding="utf-8"))
    iv = doc.get("impl_verified") or {}
    assert iv.get("path_base") == "absolute", \
        "基准外路径没退成绝对路径：%r" % iv
    assert os.path.isabs(str(iv.get("path"))), "impl 不是绝对路径：%r" % iv
    ipath, entry = _harness_resolve(doc["impl"], str(tmp_path / "attempt-99"))
    assert Path(ipath).is_file()
    assert entry == "moe_layer"


# ----------------------------------------------------------------------
# ③ 可 claim 判定：非 ACCEPTED 的数字不得留在可交付 bench_std
# ----------------------------------------------------------------------

_CLAIMABLE = ["ACCEPTED", "ACCEPTED_BITEXACT", "ACCEPTED_NUMERICS_PENDING_E2E",
              "ACCEPTED_VS_TASK_BASELINE", "CALIBRATION_ONLY"]
_NON_CLAIMABLE = ["REJECTED_ACCURACY", "REJECTED_NO_GAIN", "INCONCLUSIVE",
                  "ERROR", "invalid:accuracy", ""]


@pytest.mark.parametrize("decision", _CLAIMABLE)
def test_accepted_decisions_are_claimable(decision):
    ok, why = deliv.is_claimable_decision(decision)
    assert ok, "%s 应可 claim：%r" % (decision, why)


@pytest.mark.parametrize("decision", _NON_CLAIMABLE)
def test_non_accepted_decisions_are_not_claimable(decision):
    ok, why = deliv.is_claimable_decision(decision)
    assert not ok, "%s 不应可 claim：%r" % (decision, why)


def test_rejected_accuracy_numbers_removed(tmp_path, monkeypatch):
    """REJECTED_ACCURACY（算错的实现）→ 数字不得留在可 claim 的 bench_std。

    防什么回归（attempt-62 假账）：write_bench_std 在判定前写盘，0.2232/0.3837 ms
    来自 max_abs=5.13 / cosine=0.783 的实现；agent 回退实现后 harness 精度门跑
    回退后的代码是过的 → 交付物数字与交付代码不是同一版。
    """
    card = _card(tmp_path / "repo" / "Plugins" / "ops" / "skills")
    out = _write_deliverable(tmp_path, monkeypatch, card, _ab(ms=0.2232))
    assert out.is_file()

    fin = deliv.finalize_bench_std(
        out, [_rec("pub-2048", 0.2232, "REJECTED_ACCURACY")])
    assert fin["removed"] is True, "非 ACCEPTED 数字没撤下：%r" % fin
    assert not out.exists(), \
        "bench_std.json 还在（REJECTED_ACCURACY 的数字仍可 claim）"
    audit = Path(fin["audit_path"])
    assert audit.is_file(), "撤下的交付物没留审计副本"
    doc = json.loads(audit.read_text(encoding="utf-8"))
    assert doc.get("claimable") is False
    assert doc.get("shapes") == [], "被撤下的形状还留在 shapes[]：%r" % doc.get("shapes")
    nc = (doc.get("detail") or {}).get("non_claimable") or []
    assert nc and nc[0]["decision"] == "REJECTED_ACCURACY"
    assert "精度" in str(nc[0].get("why")), "原因没说清是精度门：%r" % nc


@pytest.mark.parametrize("decision", ["REJECTED_NO_GAIN", "INCONCLUSIVE"])
def test_non_accepted_verdicts_also_removed(tmp_path, monkeypatch, decision):
    """REJECTED_NO_GAIN / INCONCLUSIVE（脏分母）同样不可 claim。"""
    card = _card(tmp_path / "repo" / "Plugins" / "ops" / "skills")
    out = _write_deliverable(tmp_path, monkeypatch, card, _ab(ms=1.2646))
    fin = deliv.finalize_bench_std(out, [_rec("pub-2048", 1.2646, decision)])
    assert fin["removed"] is True, "%s 的数字没撤下：%r" % (decision, fin)
    assert not out.exists()


def test_accepted_numbers_stay_claimable(tmp_path, monkeypatch):
    """全部 ACCEPTED → 交付物原样保留，标 claimable=true（不改数值/schema）。"""
    card = _card(tmp_path / "repo" / "Plugins" / "ops" / "skills")
    ab = _multi_ab([("pub-2048", 0.18, "v-impl"), ("pub-4096", 0.29, "v-impl")])
    out = _write_deliverable(tmp_path, monkeypatch, card, ab)
    before = json.loads(out.read_text(encoding="utf-8"))

    fin = deliv.finalize_bench_std(out, [
        _rec("pub-2048", 0.18, "ACCEPTED"),
        _rec("pub-4096", 0.29, "ACCEPTED_BITEXACT"),
    ])
    assert fin["removed"] is False and fin["dropped"] == []
    assert out.is_file(), "可 claim 的交付物反而被撤了"
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc.get("claimable") is True
    # 数值一个都不许变（只加说明字段，schema 兼容）
    assert [s["median_ms"] for s in doc["shapes"]] == \
           [s["median_ms"] for s in before["shapes"]]
    assert {s["uuid"] for s in doc["shapes"]} == {"pub-2048", "pub-4096"}


def test_mixed_verdicts_keep_only_accepted(tmp_path, monkeypatch):
    """多档交付：只留 ACCEPTED 那档，其余从 shapes[] 撤下并留审计。"""
    card = _card(tmp_path / "repo" / "Plugins" / "ops" / "skills")
    ab = _multi_ab([("pub-2048", 0.18, "v-impl"), ("pub-4096", 0.29, "v-impl")])
    out = _write_deliverable(tmp_path, monkeypatch, card, ab)

    fin = deliv.finalize_bench_std(out, [
        _rec("pub-2048", 0.18, "ACCEPTED"),
        _rec("pub-4096", 0.29, "REJECTED_ACCURACY"),
    ])
    assert fin["dropped"] and fin["dropped"][0]["uuid"] == "pub-4096"
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert [s["uuid"] for s in doc["shapes"]] == ["pub-2048"], \
        "非 ACCEPTED 形状没撤下：%r" % [s["uuid"] for s in doc["shapes"]]
    assert doc.get("claimable") is False, "混档交付物不该标 claimable=true"
    assert (doc.get("detail") or {}).get("non_claimable")


def test_unmatched_rows_preserved(tmp_path, monkeypatch):
    """对不上本轮账本的档（盘上上一轮 `_keep_better` 留下的）原样保留。"""
    card = _card(tmp_path / "repo" / "Plugins" / "ops" / "skills")
    out = _write_deliverable(tmp_path, monkeypatch, card, _ab(ms=0.9))
    before = json.loads(out.read_text(encoding="utf-8"))
    fin = deliv.finalize_bench_std(
        out, [_rec("pub-2048", 0.5, "REJECTED_ACCURACY")])   # 数字对不上
    assert fin["unmatched"] == ["pub-2048"], "对不上的档没进 unmatched：%r" % fin
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["shapes"] == before["shapes"], "对不上的档被误删/误改"


def test_finalize_missing_file_is_safe(tmp_path):
    """交付物不存在（例如没带 --bench-std）→ 返回 missing，不抛、不造空文件。"""
    fin = deliv.finalize_bench_std(tmp_path / "results" / "bench_std.json", [])
    assert fin["missing"] is True and fin["removed"] is False
    assert not (tmp_path / "results" / "bench_std.json").exists()
