#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""守 `engine/ablate.py` 与「next → ablate → 归因 → 决策」这条链。

## 为什么需要这道测试（2026-12-07，FRAMEWORK-ABSORB）

`f8f0f051` 把 `engine/ablate.py` 当 dead 模块删了、CLI 改成 `return 2`，但整条
调度链还在指着它：

* `plan/decisions.py::_PLAN_STEPS` 里 `plan_ablate` **必然**被走到（冠军已定时）；
* `plan/tasks.py::ablate_state` 读 `runs/ablate/*.jsonl` 判 `done`；
* `selfdev.derive_ablation_evidence → candidate_state` 靠它把方法状态从
  `unverified_methods` 推到 effective/ineffective。

后果是 `next` 给出的是一条**保证失败**的命令：attempt-66/68/69/70/71 的日志里
`loop.py ... ablate` 出现 0 次，`runs/ablate/*.jsonl` 一条都没新增（attempt-70 里
那 7 条是镜像继承的旧文件，mtime 全同）。所以这道测试守三件事：

1. **命令能跑**：CLI 不再 `return 2`，且 `all_missing` 时照样落一条记录
   （`measurable_n=0` 是合法结论，不是失败）；
2. **缺件不可能是 0**：没有消融件 ⇒ `attribution=None` + 点名缺失 tag；
3. **判据只有一份**：`attribution` 数值来自 `scripts/tools/ablate.py`，
   本模块不自算 3×MAD，也不改 `runs/loop/`。

不跑 GPU、不跑 bench；用合成卡（`tmp_path`）。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
LOOP = ENGINE / "loop.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


AB = _load("_t_ablate_chain", ENGINE / "ablate.py")


# --------------------------------------------------------------------- fixture

def _write(p: Path, text: str):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def _rec(tag, cand_ms, *, mad=0.001, base_ms=0.95, base_mad=0.001,
         mode="event_isolated", decision="ACCEPTED", acc_ok=True,
         candidate=None, base_variant="ref-heavy", ts="2026-01-01T00:00:00",
         significant=True):
    r = {"tag": tag, "card": "op-fixture", "shape": "pub-2048",
         "base_ms": base_ms, "base_mad": base_mad, "cand_ms": cand_ms,
         "mad": mad, "measure_mode": mode, "decision": decision,
         "acc_ok": acc_ok, "base_variant": base_variant,
         "base_source": "retested", "ts": ts, "significant": significant}
    if candidate:
        r["candidate"] = candidate
    return r


def make_card(tmp_path, *, records=(), methods=("m.one", "m.two"),
              candidates=None, name="op-fixture"):
    """合成一张「冠军已定、methods 有两条」的卡（只读路径：不跑 bench）。"""
    card = tmp_path / name
    doc = {
        "bottleneck": {"bound": "memory", "derive_evidence": "fixture"},
        "directions": [{"id": "occupancy", "statement": "夹具方向",
                        "status": "open", "refutes": 0},
                       {"id": "baseline", "statement": "基线", "status": "open",
                        "refutes": 0}],
        "candidates": list(candidates or []),
        "refuted": [],
    }
    if methods:
        doc["methods"] = [{"id": m, "desc": "夹具改动 %s" % m} for m in methods]
    _write(card / "candidates.yaml",
           json.dumps(doc, ensure_ascii=False) if False else
           _yaml(doc))
    _write(card / "_common.py",
           'VARIANTS = ("v-impl",)\n\n'
           'def get_runner(name, **kw):\n    return lambda *a, **k: None\n')
    _write(card / "bench" / "ab.py", "# stub —— 夹具不真的测\n")
    _write(card / "shapes.yaml",
           _yaml({"pub-2048": {"params": {"M": 2048, "N": 256, "K": 512}}}))
    _write(card / "roofline.json", json.dumps({
        "schema": 1, "card": name, "shape": "pub-2048",
        "binding": "occupancy", "bound": "memory",
        "layer": "implementation", "ceiling": {"kind": "fixture"}},
        ensure_ascii=False))
    if records:
        _write(card / "runs" / "loop" / "20260101.jsonl",
               "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n")
    return card


def _yaml(obj):
    import yaml
    return yaml.safe_dump(obj, allow_unicode=True, sort_keys=False)


def _champion_records():
    """基准 + 冠军 + 两个消融件（去掉各一项后都变慢 ⇒ 各解释一部分收益）。"""
    return [
        _rec("ref-heavy", 0.95, decision="CALIBRATION_ONLY"),
        _rec("v-impl", 0.80),
        _rec("v-impl-no-m.one", 0.875, decision="REJECTED_NO_GAIN"),
        _rec("v-impl-no-m.two", 0.875, decision="REJECTED_NO_GAIN"),
    ]


# --------------------------------------------------------------------- 判据分流

def test_selftest_passes():
    """模块自带 selftest：缺件/spec/全缺件/无冠军四条判据都要会报。"""
    assert AB.selftest() == 0


def test_missing_ablation_is_none_not_zero(tmp_path):
    card = make_card(tmp_path, records=[_rec("ref-heavy", 0.95,
                                             decision="CALIBRATION_ONLY"),
                                        _rec("v-impl", 0.80)])
    rep = AB.attribute_with_none(card, "v-impl")
    assert rep["ok"] is True
    assert rep["status"] == "all_missing", rep
    assert rep["measurable_n"] == 0 and rep["missing_n"] == 2
    # **不许记 0**：缺件项连 attribution_ms 键都不该有（None 会被下游读成 0）
    for c in rep["changes"]:
        assert "attribution_ms" not in c, c
        assert c["reason"], c
    assert rep["missing_tags"] == ["v-impl-no-m.one", "v-impl-no-m.two"]


def test_ablate_records_are_written_and_reused(tmp_path):
    card = make_card(tmp_path, records=_champion_records())
    rep = AB.attribute_with_none(card, "v-impl")
    assert rep["measurable_n"] == 2 and rep["missing_n"] == 0, rep
    path = AB.append_ablate(card, dict(rep, ts="2026-01-01T00:00:00",
                                       card="op-fixture"))
    assert Path(path).is_file()
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    assert rows and rows[-1]["champion"] == "v-impl", rows[-1]
    assert rows[-1]["measurable_n"] == 2


def test_declared_ablates_tag_wins(tmp_path):
    """候选显式 `ablates:` 时用候选 id 当消融件 tag（真实卡命名不合约定）。"""
    cands = [{"id": "vec4-no-fusion.single_pass", "direction": "occupancy",
              "status": "pending", "variant": "v-impl",
              "ablates": "m.two"}]
    recs = _champion_records() + [
        _rec("vec4-no-fusion.single_pass", 0.875, decision="REJECTED_NO_GAIN",
             candidate="vec4-no-fusion.single_pass")]
    card = make_card(tmp_path, records=recs, candidates=cands)
    tags = AB.ablation_tags("v-impl", AB.load_methods(card), card=card)
    assert tags == ["v-impl-no-m.one", "vec4-no-fusion.single_pass"], tags
    rep = AB.attribute_with_none(card, "v-impl")
    assert rep["measurable_n"] == 2, rep


def test_candidate_id_index_finds_ablated_record(tmp_path):
    """账本 `tag` 是变体名、`candidate` 是候选 id —— 后者也要能索引到。"""
    recs = _champion_records() + [
        _rec("split-2", 0.875, candidate="v-impl-no-m.one",
             decision="REJECTED_NO_GAIN")]
    card = make_card(tmp_path, records=recs)
    got = AB.read_records(card)
    assert "v-impl-no-m.one" in got, sorted(got)
    assert got["v-impl-no-m.one"]["tag"] == "split-2"


def test_unclaimable_measure_mode_blocks_preflight(tmp_path):
    recs = [_rec("ref-heavy", 0.95, decision="CALIBRATION_ONLY"),
            _rec("v-impl", 0.80, mode="back_to_back")]
    card = make_card(tmp_path, records=recs)
    probs = AB.preflight_ablate(card, "v-impl")
    assert any("不可 claim" in p for p in probs), probs


def test_too_few_methods_blocks_preflight(tmp_path):
    card = make_card(tmp_path, records=[_rec("v-impl", 0.80)], methods=("only",))
    probs = AB.preflight_ablate(card, "v-impl")
    assert any("方法数 < 2" in p for p in probs), probs


def test_unknown_change_is_rejected(tmp_path):
    card = make_card(tmp_path, records=_champion_records())
    rep = AB.attribute_with_none(card, "v-impl", changes=["nope"])
    assert rep["ok"] is False and rep["status"] == "unknown_change", rep


def test_top_n_cap_is_two(tmp_path):
    card = make_card(tmp_path, records=_champion_records(),
                     methods=("m.one", "m.two", "m.three"))
    selected, dropped, _bad = AB.pick_changes(AB.load_methods(card), limit=9)
    assert len(selected) == AB.TOP_N == 2, (selected, dropped)
    assert dropped == ["m.three"], dropped


def test_spec_never_copies_judgement(tmp_path):
    """spec 只带毛比值；`significant/claimable/share` 不许由本模块算。"""
    card = make_card(tmp_path, records=_champion_records())
    spec = AB.build_spec("v-impl", [{"id": "m.one", "tag": "v-impl-no-m.one"}],
                         AB.read_records(card))
    entry = spec["ablations"][0]
    assert set(entry) == {"id", "tag", "derived_from", "numerically_valid",
                          "share", "delta_ms"}, entry
    assert "significant" not in entry and "claimable" not in entry
    assert spec["baseline"] == "ref-heavy"


# --------------------------------------------------------------------- 链路

def test_ablate_feeds_candidate_state(tmp_path):
    """runs/ablate 的可 claim 归因 → 方法级状态 effective（断链1 的生产者）。"""
    selfdev = _load("_t_ablate_chain_sd", ENGINE / "selfdev.py")
    card = make_card(tmp_path, records=_champion_records())
    rep = AB.attribute_with_none(card, "v-impl")
    AB.append_ablate(card, dict(rep, ts="2026-01-01T00:00:00", card="op-fixture"))

    ev = selfdev.derive_ablation_evidence(card, "v-impl")
    assert ev is not None, "runs/ablate 有可测记录却派生不出 ablation_evidence"
    assert ev["verdict"] == "effective", ev
    assert ev["claimable"] is True and ev["significant"] is True, ev

    rec = {"tag": "v-impl", "card": "op-fixture", "decision": "ACCEPTED",
           "cand_ms": 0.80, "evidence_kind": "vendor_library"}
    assert selfdev.candidate_state(rec, card) == "effective", rec


def test_ablate_cli_is_not_retired():
    """CLI 形状回归：`ablate` 子命令仍在，且 **不再** 走退役提示。

    只看源码字面（不启动子进程），因为真跑 CLI 要 10s+ 且依赖卡；
    语义层由 `test_ablate_cli_runs_end_to_end` 覆盖。
    """
    src = LOOP.read_text(encoding="utf-8")
    assert '"ablate": _cmd_ablate' in src, "ablate 又被打回退役桩了"
    assert 'def _cmd_ablate(a)' in src
    assert '\"ablate\": _retired_ablate' not in src
    assert "--write-spec" in src, "ablate 少了「只生成 spec」通道"


@pytest.mark.integration
def test_ablate_cli_runs_end_to_end(tmp_path):
    """真跑 `loop.py ablate`：rc=0、落 runs/ablate、JSON 契约行可解析。"""
    import subprocess

    card = make_card(tmp_path, records=_champion_records())
    cp = subprocess.run(
        [sys.executable, "-I", str(LOOP), "-C", str(card), "ablate",
         "--champion", "v-impl", "--json"],
        capture_output=True, text=True, timeout=180,
        env={**__import__("os").environ, "OPS_MEMORY_WRITE": "0",
             "OPS_CHAR_ALLOW_CRASH": "1"})
    assert cp.returncode == 0, (cp.returncode, cp.stdout[-800:], cp.stderr[-800:])
    line = [x for x in (cp.stdout or "").strip().splitlines() if x.startswith("{")]
    assert line, cp.stdout[-500:]
    out = json.loads(line[-1])
    assert out["action"] == "ablate" and out["ok"] is True, out
    assert out["measurable_n"] == 2, out
    written = sorted((card / "runs" / "ablate").glob("*.jsonl"))
    assert written, "ablate 没落 runs/ablate —— 归因链仍然断"


@pytest.mark.integration
def test_next_stops_dispatching_a_command_that_cannot_work(tmp_path):
    """回归：冠军已定 + runs/ablate 空 ⇒ `next` 派发 ablate，且它必须能跑通。

    这是 attempt-66/68/69/70/71 的真实断点：命令恒 rc=2 ⇒ agent 无论多听话
    都不可能产生归因。断言 `next` 的 `cmd` 里去掉 `--json` 后能真跑通。
    """
    import os
    import shlex
    import subprocess

    card = make_card(tmp_path, records=[_rec("ref-heavy", 0.95,
                                             decision="CALIBRATION_ONLY"),
                                        _rec("v-impl", 0.80)])
    cp = subprocess.run(
        [sys.executable, "-I", str(LOOP), "-C", str(card), "next", "--json"],
        capture_output=True, text=True, timeout=180,
        env={**os.environ, "OPS_MEMORY_WRITE": "0"})
    # rc 语义是「能推进=0 / 已收敛=1」，**不**表示命令坏了；ablate 属收尾链，
    # 设计上就是 rc=1（见 cmd_next 末行）。所以这里只要求「有可解析的契约行」。
    assert cp.returncode in (0, 1), (cp.returncode, cp.stderr[-600:])
    plan = json.loads(cp.stdout.strip().splitlines()[-1])
    assert plan.get("task_type") == "ablate", plan.get("task_type")
    cmd = str(plan.get("cmd") or "")
    assert " ablate " in cmd and "--champion" in cmd, cmd

    argv = shlex.split(cmd) + ["--json"]
    run = subprocess.run(argv, capture_output=True, text=True, timeout=180,
                         env={**os.environ, "OPS_MEMORY_WRITE": "0"})
    assert run.returncode == 0, (run.returncode, run.stdout[-600:],
                                 run.stderr[-600:])


# --------------------------------------------------- 归因结果要反馈到决策

def _ablate_doc(*, claimable, measurable_n=2):
    changes = [{"id": "m.one", "tag": "v-impl-no-m.one", "attribution_ms": 0.09,
                "claimable": claimable, "significant": True,
                "contributed": True if claimable else None,
                "state": "ok" if claimable else "unverified_methods"},
               {"id": "m.two", "tag": "v-impl-no-m.two", "attribution_ms": 0.01,
                "claimable": claimable, "significant": True,
                "contributed": True if claimable else None,
                "state": "ok" if claimable else "unverified_methods"}]
    return {"champion": "v-impl", "champion_ms": 0.80,
            "status": "ok" if claimable else "partial",
            "measurable_n": measurable_n, "missing_n": 0,
            "script_status": ("ok" if claimable else "no_significant_attribution"),
            "attribution_evidence": "scripts/tools/ablate.py",
            "changes": changes, "ts": "2026-01-01T00:00:00",
            "card": "op-fixture", "tag": "v-impl"}


def _write_ablate(card, doc):
    d = card / "runs" / "ablate"
    d.mkdir(parents=True, exist_ok=True)
    (d / "20260101.jsonl").write_text(json.dumps(doc) + "\n", encoding="utf-8")


def test_ablate_state_rejects_measured_but_unclaimable(tmp_path):
    """**attempt-70 的真实断点**：``measurable_n>0`` 但每项 ``claimable=False``。

    旧判据只看 `measurable_n>0` ⇒ `done=True` ⇒ next 认为归因做完了；
    而方法级状态永远停在 `unverified_methods`。这就是「消融没反馈到决策」。
    """
    sys.path.insert(0, str(REPO / "Plugins" / "ops"))
    from engine.plan.tasks import ablate_state  # noqa: E402

    card = make_card(tmp_path, records=[_rec("ref-heavy", 0.95,
                                             decision="CALIBRATION_ONLY"),
                                        _rec("v-impl", 0.80)])
    _write_ablate(card, _ablate_doc(claimable=False))
    st = ablate_state(card, "v-impl")
    assert st["done"] is False, st
    # `measurable_n` 统计的是「有 measurable_n>0 的记录条数」（历史口径），
    # 不是 changes 条数；关键是 claimable 为 0 且 done=False。
    assert st["measurable_n"] == 1 and st["claimable_n"] == 0, st
    assert "没有一项可 claim" in st["reason"], st

    _write_ablate(card, _ablate_doc(claimable=True))
    st2 = ablate_state(card, "v-impl")
    assert st2["done"] is True and st2["claimable_n"] == 1, st2


def test_next_tells_agent_what_to_fix_when_attribution_not_claimable(tmp_path):
    """不可 claim 的归因必须变成**可执行**的下一步，而不是静默跳过。"""
    import os
    import subprocess

    sys.path.insert(0, str(REPO / "Plugins" / "ops"))
    card = make_card(tmp_path, records=[_rec("ref-heavy", 0.95,
                                             decision="CALIBRATION_ONLY"),
                                        _rec("v-impl", 0.80)],
                     candidates=[{"id": "v-impl", "direction": "occupancy",
                                  "status": "pending", "priority": 1,
                                  "variant": "v-impl", "expect": "-5%",
                                  "cost_account": {"saves": "a", "adds": "b",
                                                   "fits": "c", "verdict": "net_positive",
                                                   "basis": "fixture"},
                                  "change_scope": "one change",
                                  "expected_evidence": "e",
                                  "precise_target_evidence": "p"}])
    _write_ablate(card, _ablate_doc(claimable=False))
    cp = subprocess.run(
        [sys.executable, "-I", str(LOOP), "-C", str(card), "next", "--json"],
        capture_output=True, text=True, timeout=180,
        env={**os.environ, "OPS_MEMORY_WRITE": "0"})
    plan = json.loads(cp.stdout.strip().splitlines()[-1])
    assert plan.get("task_type") == "implement", plan.get("task_type")
    why = str(plan.get("why") or "")
    assert "没有一项可 claim" in why, why[:400]
    assert "口径" in why, why[:400]
    assert (plan.get("detail") or {}).get("ablate_status") == "not_claimable", plan.get("detail")
