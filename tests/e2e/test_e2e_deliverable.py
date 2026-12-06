# -*- coding: utf-8 -*-
"""E2E-3 · 交付物链：mock bench_std → 精度门 → 可 claim 判定（无 GPU）。

## 为什么这条链要 E2E

真实链路是四步串起来的：

    loop.py run 实测
      → deliverable.write_bench_std 写 results/bench_std.json（交付物唯一合法来源）
      → loop_gates.decide 按 acc_probe 的精度结果判 ACCEPTED_*/REJECTED_ACCURACY
      → deliverable.is_claimable_decision 决定这条数能不能 claim
      → deliverable.finalize_bench_std 把不可 claim 的形状从交付物撤下

任何一环「看起来通了但没接上」都会产出假账（attempt-62 真臂：算错的实现
`max_abs=5.13` 的 0.2232 ms 进了交付物）。本文件用**假 ab/acc 数据**在无 GPU
环境把整条链跑一遍，断言每一环的契约。

## 守什么

1. 交付物字段合法：`task` / `shapes[]`（uuid/axes/median_ms/min_ms/iters/warmup/
   l2_flush_bytes）/ `impl` 是 `path:entry` 且**按 harness 语义能解析到真实文件**
   （`impl_verified` 带 path/entry/sha256）；`detail.generated_by` 可追溯；
2. 精度门：`max_abs` 超契约容差 → `REJECTED_ACCURACY`；不超 → `ACCEPTED_NUMERICS`；
3. claimable：`ACCEPTED*` 可 claim；`REJECTED_ACCURACY` 不可 claim 且给出原因；
4. finalize：`REJECTED_ACCURACY` 的档从 `shapes[]` 撤下并留审计；全撤则改名
   `bench_std.rejected.json`（harness 不再读它）；
5. fail-closed：impl 指向不存在的文件 / 不存在的入口 → `ImplContractError`，
   **一个字节都不写**；iters 不足下限（<50）→ 拒绝写交付物。

## 纪律

不跑 GPU / 不 import torch / 不调 `loop.py run`；所有文件落在 `tmp_path`。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
ENGINE = REPO / "Plugins" / "ops" / "engine"

sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(REPO / "Plugins" / "ops"))
sys.path.insert(0, str(REPO / "scripts"))


def _load(name, path):
    """按路径加载引擎模块（与本仓测试同一套写法，兼容 --import-mode=importlib）。"""
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


loop = _load("_e2e_loop", ENGINE / "loop.py")
gates = _load("_e2e_gates", ENGINE / "loop_gates.py")
deliv = loop._DELIV
# 防回归：临时卡的记录不许灌进真实 memory/ledger（与 test_bench_std_contract 同）
loop.MEMORY_WRITE = False


# ---------------------------------------------------------------------------
# 夹具：假 ab / acc 数据 + 临时卡（真跑测量由 GPU 用例覆盖）
# ---------------------------------------------------------------------------

def _ab(rows, iters=50, measure_mode="event_isolated"):
    """多档假的 `bench/ab.py --json` 输出：rows = [(shape, ms), ...]。"""
    runs = [{"shape": shape, "params": {"M": 128},
             "base_ms": 1.0, "base_mad": 1e-3,
             "variants": [{"tag": "v-fuse", "ms": ms, "mad": 1e-3}]}
            for shape, ms in rows]
    return {"shape": {"shape": rows[0][0], "params": {"M": 128}},
            "measure_mode": measure_mode,
            "caliber": {"iters": iters},
            "runs": runs}


def _record(shape, cand_ms, decision):
    """一条本轮账本记录（finalize 只按 cand_ms 精确匹配 + decision 判定）。"""
    return {"tag": "v-fuse", "shape": shape, "cand_ms": cand_ms,
            "decision": decision}


@pytest.fixture()
def card(card_factory, monkeypatch):
    """临时卡 + 把 cwd 切到卡目录（模拟 agent 在题目工作目录里跑 loop.py）。"""
    c = card_factory("runnable")
    monkeypatch.chdir(c)
    return c


def _write(card, rows, **kw):
    """按真实调用形态写交付物；夹具前提不成立时直接失败（而不是静默 skip）。"""
    out = card / "results" / "bench_std.json"
    p = loop.write_bench_std(out, card, _ab(rows, **kw), {"v-fuse"})
    assert p is not None, "夹具前提：write_bench_std 应写出交付物"
    return Path(p)


#: harness `enforce_accuracy` 的解析语义（绝对路径直用 / 相对 join(cwd)）
def _harness_resolve(impl, cwd):
    head = str(impl or "").split("—")[0].strip()
    assert ":" in head, "impl 不是 file:entry：%r" % impl
    rel, entry = head.rsplit(":", 1)
    rel, entry = rel.strip(), entry.strip()
    ipath = rel if Path(rel).is_absolute() else str(Path(cwd) / rel)
    return ipath, entry


# ---------------------------------------------------------------------------
# ① 交付物字段合法
# ---------------------------------------------------------------------------

def test_bench_std_fields_valid(card):
    p = _write(card, [("s0", 0.90), ("s1", 0.80)])
    doc = json.loads(p.read_text(encoding="utf-8"))

    # 顶层：交付物身份 + 生成者 + 实现入口
    assert doc["task"] == card.name
    assert isinstance(doc["shapes"], list) and len(doc["shapes"]) == 2
    assert isinstance(doc["detail"], dict)
    assert "write_bench_std" in str(doc["detail"].get("generated_by")), (
        "交付物必须标可追溯的生成者（否则打分方无法判断它是引擎产出的）：%r"
        % (doc["detail"],))
    assert ":" in doc["impl"], "impl 必须是 path:entry：%r" % doc["impl"]

    # impl_verified：当时指向哪个文件/入口/哈希（复测方要能知道交的是哪一版）
    ver = doc["impl_verified"]
    for key in ("path", "entry", "sha256"):
        assert key in ver and ver[key], "impl_verified 缺 %r：%r" % (key, ver)
    assert ver["entry"] == "get_runner" or ver["entry"], "entry 不能为空"
    assert ver.get("path_base") in ("attempt_root", "cwd", "absolute"), (
        "impl_verified.path_base 必须是三种合法基准之一：%r" % (ver,))

    # 每档字段 + harness 语义可解析（绝对直用 / 相对 join(cwd)）
    for row in doc["shapes"]:
        for key in ("uuid", "axes", "median_ms", "min_ms", "iters", "warmup",
                    "l2_flush_bytes"):
            assert key in row, "shapes[] 缺 %r：%r" % (key, row)
        assert isinstance(row["uuid"], str) and row["uuid"]
        assert isinstance(row["axes"], dict)
        assert isinstance(row["median_ms"], (int, float)) and row["median_ms"] > 0
        assert isinstance(row["min_ms"], (int, float))
        assert isinstance(row["iters"], int) and row["iters"] >= 50, (
            "交付物的 iters 必须 ≥ 迭代下限 50：%r" % (row,))
        assert isinstance(row["warmup"], int)
        assert isinstance(row["l2_flush_bytes"], int)
        ipath, entry = _harness_resolve(doc["impl"], cwd=str(card))
        assert Path(ipath).is_file(), "harness 按 cwd 解析不到 impl 文件：%r" % ipath
        assert entry, "impl 入口为空"


def test_bench_std_iter_floor_rejects(card):
    """iters < 50 的数不可比 —— 引擎必须**拒绝**写出交付物（不是警告）。"""
    out = card / "results" / "too-few-iters.json"
    p = loop.write_bench_std(out, card, _ab([("s0", 0.90)], iters=21),
                             {"v-fuse"})
    assert p is None, "iters=21 仍写出了交付物（迭代下限门失效）"
    assert not Path(out).is_file(), "拒绝写交付物时不应留下文件"


def test_impl_contract_fail_closed(card):
    """impl 解析不到 → ImplContractError，且不留半个交付物（坏交付物比没有更糟）。"""
    out = card / "results" / "bad-impl.json"
    with pytest.raises(deliv.ImplContractError):
        loop.write_bench_std(out, card, _ab([("s0", 0.90)]), {"v-fuse"},
                             impl_str="baselines/missing.py:forward")
    assert not Path(out).is_file(), "impl 契约不过时不能写出交付物"
    # 文件在、入口不在 —— 同样 fail-closed
    with pytest.raises(deliv.ImplContractError):
        loop.write_bench_std(out, card, _ab([("s0", 0.90)]), {"v-fuse"},
                             impl_str="baselines/impl.py:no_such_entry")


# ---------------------------------------------------------------------------
# ② 精度门：mock acc 数据 → 判定
# ---------------------------------------------------------------------------

_BASE = {"median_ms": 1.0, "mad_ms": 0.001}
_CAND = {"ms": 0.90, "mad": 0.001, "delta_pct": -10.0}
_TOL = 1e-2


def _decide(acc_cand, acc_base=None):
    return gates.decide(_BASE, _CAND, acc_base or {"1": {"rel": 1.0}},
                        acc_cand, _TOL, "1", 1.5)


def test_accuracy_gate_pass_and_fail():
    ok, why = _decide({"1": {"max_abs": 1e-3, "cosine": 0.99999}})
    assert ok == "ACCEPTED_NUMERICS", "精度达标 + 显著更快应 ACCEPTED_NUMERICS：%r" % why
    assert "max_abs" in why and "容差" in why, "判定理由应可复核：%r" % why

    bad, bad_why = _decide({"1": {"max_abs": 5e-2}})
    assert bad == "REJECTED_ACCURACY", "max_abs 超容差应 REJECTED_ACCURACY：%r" % bad_why
    assert "max_abs" in bad_why and "容差" in bad_why, "失败理由应可复核：%r" % bad_why

    # 逐位一致 → ACCEPTED_BITEXACT（ab 自带 maxdiff=0 时）
    bit, bit_why = gates.decide(
        _BASE, dict(_CAND, maxdiff=0.0), None, None, _TOL, "1", 1.5)
    assert bit == "ACCEPTED_BITEXACT" and "逐位一致" in bit_why


def test_claimable_chain():
    """精度判定 → 可 claim 判定：只有 ACCEPTED* 能进交付主张。"""
    ok, _ = _decide({"1": {"max_abs": 1e-3}})
    claim_ok, why_ok = deliv.is_claimable_decision(ok)
    assert claim_ok is True and why_ok == ""

    bad, _ = _decide({"1": {"max_abs": 5e-2}})
    claim_bad, why_bad = deliv.is_claimable_decision(bad)
    assert claim_bad is False, "REJECTED_ACCURACY 不能被 claim"
    assert why_bad.strip(), "不可 claim 必须给出原因（不是只说 False）"
    assert "精度" in why_bad, "原因应点明是精度门：%r" % why_bad

    # 其它非 ACCEPTED 判定同样不可 claim
    for decision in ("REJECTED_NO_GAIN", "INCONCLUSIVE", "ERROR", ""):
        ok, why = deliv.is_claimable_decision(decision)
        assert ok is False and why.strip(), "%r 不应可 claim：%r" % (decision, why)


# ---------------------------------------------------------------------------
# ③ finalize：把不可 claim 的数字从交付物撤下（attempt-62 假账回归）
# ---------------------------------------------------------------------------

def test_finalize_drops_rejected_shape(card):
    p = _write(card, [("s0", 0.90), ("s1", 0.80)])
    records = [
        _record("s0", 0.90, "REJECTED_ACCURACY"),   # 算错的那版：撤下
        _record("s1", 0.80, "ACCEPTED_NUMERICS"),   # 可 claim：保留
    ]
    res = deliv.finalize_bench_std(p, records)
    assert [d["uuid"] for d in res["dropped"]] == ["s0"], "应撤下 s0：%r" % (res,)
    assert res["kept"] == ["s1"], "应保留 s1：%r" % (res,)
    assert res["removed"] is False
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert [row["uuid"] for row in doc["shapes"]] == ["s1"]
    assert doc["claimable"] is False
    assert doc["detail"]["non_claimable"], "撤下的数字必须留审计（detail.non_claimable）"
    dropped = doc["detail"]["non_claimable"][0]
    assert dropped["decision"] == "REJECTED_ACCURACY" and dropped["why"].strip()


def test_finalize_all_rejected_renames_file(card):
    """全部不可 claim → 交付物改名 .rejected.json（harness 只认 bench_std.json）。"""
    p = _write(card, [("s0", 0.90)])
    res = deliv.finalize_bench_std(p, [_record("s0", 0.90, "REJECTED_ACCURACY")])
    assert res["removed"] is True
    assert not p.is_file(), "全撤后 bench_std.json 必须不存在（harness 不能再读它）"
    audit = Path(res["audit_path"])
    assert audit.is_file() and audit.name == "bench_std.rejected.json"
    doc = json.loads(audit.read_text(encoding="utf-8"))
    assert doc["shapes"] == [] and doc["claimable"] is False
    assert doc["detail"]["non_claimable"]
