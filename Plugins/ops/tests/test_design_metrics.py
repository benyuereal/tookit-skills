#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FIX14 B/C：`design_metrics` 的 compare 标签与纯数字 attempt 解析回归。

## 为什么（attempt-67 实测）

- B：`compare_metrics` 的 `acceptance_scope` 写死 `"attempt-66-vs-baseline"`，
  attempt-67 的报告也印 66 ⇒ 看不出基线是谁。
- C：`_resolve_attempt_dir` 只按字面名找目录，`--attempt 67` 解析失败 →
  `attempt_dir_present=false` → own_records=0 / bench_std missing / accuracy null
  → **claimable_all 假 FAIL、records 假 0**（真臂目录名恒为 `attempt-<N>`）。
  且解析失败时静默当成「没有 attempt 目录 / 本轮空转」。

## 边界

本文件只保留 FIX14 的两组回归（原 `test_design_metrics.py` 的其余用例已在
COMP-TESTS 压缩中删除，见 `docs/design/COMP-TESTS.md` §3.3）；fixture 只造
FIX14 需要的最小 attempt/transcript 形态，不重跑 GPU、不写真实卡。
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "design_metrics.py"


def _load():
    spec = importlib.util.spec_from_file_location("_dm_fix14_test", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


DM = _load()


# ---------------------------------------------------------------------------
# fixture 构造（最小形态）
# ---------------------------------------------------------------------------

def _write_transcript(tmp_path, entries):
    """entries: [{"use": name, "input": {...}} | {"res": text}]，返回 jsonl 路径。"""
    lines, pending = [], []
    for i, e in enumerate(entries):
        ts = e.get("ts") or "2026-12-06T00:00:%02dZ" % (i % 60)
        uid = e.get("uuid") or "line-%03d" % i
        if "use" in e:
            tid = "toolu-%03d" % i
            pending.append(tid)
            msg = {"role": "assistant", "content": [
                {"type": "tool_use", "id": tid, "name": e["use"],
                 "input": e.get("input") or {}}]}
            rec = {"type": "assistant", "uuid": uid, "timestamp": ts, "message": msg}
        elif "res" in e:
            tid = e.get("for") or (pending[-1] if pending else "toolu-none")
            msg = {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": tid,
                 "content": e["res"], "is_error": bool(e.get("is_error"))}]}
            rec = {"type": "user", "uuid": uid, "timestamp": ts, "message": msg}
        else:
            rec = {"type": "assistant", "uuid": uid, "timestamp": ts,
                   "message": {"role": "assistant", "content": [
                       {"type": "thinking", "thinking": e["thinking"]}]}}
        lines.append(json.dumps(rec, ensure_ascii=False))
    p = tmp_path / ("t-%d.jsonl" % len(list(tmp_path.glob("*.jsonl"))))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(p)


def _write_attempt(tmp_path, name="attempt-7", decisions=(), bench=None,
                   accuracy=None):
    d = tmp_path / name
    (d / "results").mkdir(parents=True, exist_ok=True)
    meta = {"status": "no_progress", "wall_time_s": 100.0, "num_turns": 3}
    if accuracy is not None:
        meta["accuracy"] = accuracy
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    led = d / "skill/.artifacts/C/x/runs/loop"
    led.mkdir(parents=True, exist_ok=True)
    with open(led / "20261206.jsonl", "w", encoding="utf-8") as fh:
        for dec in decisions:
            fh.write(json.dumps({"decision": dec, "tag": "t"}) + "\n")
    if bench is not None:
        (d / "results/bench_std.json").write_text(
            json.dumps(bench), encoding="utf-8")
    return str(d)


def _bench(shapes=2, claimable=True, verdict_claimable=True):
    verdicts = {}
    for i in range(shapes):
        verdicts["pub-%d" % i] = {"decision": "CALIBRATION_ONLY",
                                  "claimable": verdict_claimable, "why": ""}
    return {"claimable": claimable,
            "shapes": [{"uuid": "pub-%d" % i, "median_ms": 0.1, "iters": 50}
                       for i in range(shapes)],
            "detail": {"verdicts": verdicts}}


# ---------------------------------------------------------------------------
# ⑧b FIX14 C：`--attempt 67`（纯数字）必须等价 `--attempt attempt-67`
# ---------------------------------------------------------------------------

def _bases_with_attempt(tmp_path, name="attempt-67"):
    """造真臂的目录形态：`<bases>/arm-C/<task>/attempt-67`。

    `ATTEMPT_BASES` 默认是 `/workspace/claude-session/runs/*/*`（每个 base 已
    展开到 arm/task 这一层），attempt 目录在它下面**一层**，所以 env 覆盖给
    `<tmp>/bases/*/*` 才等价；直接给 `<tmp>/bases` 会让 glob 差一层。
    """
    base = tmp_path / "bases" / "arm-C" / "card"
    att = base / name
    (att / "results").mkdir(parents=True)
    (att / "meta.json").write_text(json.dumps({"status": "no_progress"}),
                                   encoding="utf-8")
    return tmp_path / "bases" / "*" / "*", att


def test_resolve_attempt_dir_numeric_equals_prefixed(tmp_path, monkeypatch):
    bases, att = _bases_with_attempt(tmp_path)
    monkeypatch.setenv("OPS_DESIGN_ATTEMPT_BASES", str(bases))
    assert DM._resolve_attempt_dir("67") == att
    # 写成 attempt-67 也必须命中同一个目录（两种写法等价）
    assert DM._resolve_attempt_dir("attempt-67") == att
    # 已存在的绝对路径优先（向后兼容）
    assert DM._resolve_attempt_dir(str(att)) == att
    # 不存在的编号仍然 None，但 tried 里必须同时有 67 与 attempt-67 两个候选
    tried = []
    assert DM._resolve_attempt_dir("9999", tried=tried) is None
    assert any(t.endswith("/9999") for t in tried)
    assert any(t.endswith("/attempt-9999") for t in tried)


def test_numeric_attempt_ref_gets_records_and_claimable(tmp_path, monkeypatch):
    """核心回归：数字 ref 与 attempt-N 得到**同一份** records/claimable 指标。"""
    bases, att = _bases_with_attempt(tmp_path)
    monkeypatch.setenv("OPS_DESIGN_ATTEMPT_BASES", str(bases))
    monkeypatch.setenv("OPS_DESIGN_PROJECTS_ROOTS", str(tmp_path / "empty-projects"))
    led = att / "skill/.artifacts/C/x/runs/loop"
    led.mkdir(parents=True)
    (led / "20261206.jsonl").write_text(
        json.dumps({"decision": "CALIBRATION_ONLY", "tag": "t"}) + "\n",
        encoding="utf-8")
    (att / "results" / "bench_std.json").write_text(
        json.dumps(_bench(shapes=2)), encoding="utf-8")
    (att / "meta.json").write_text(json.dumps({"status": "done",
                                               "accuracy": {"ok": True}}),
                                   encoding="utf-8")
    trans = _write_transcript(tmp_path, [{"use": "Bash", "input": {"command": "ls"}}])
    num = DM.compute_metrics("67", transcript=trans)
    txt = DM.compute_metrics("attempt-67", transcript=trans)
    assert num["records_claimable"]["attempt_dir_present"] is True
    assert num["attempt_dir"] == txt["attempt_dir"]
    assert num["records_claimable"]["own_records"] == 1
    assert num["records_claimable"]["claimable_all"] is True
    assert (num["records_claimable"]["own_records"]
            == txt["records_claimable"]["own_records"])
    assert num["attempt_dir_resolve"]["found"] is True


def test_resolve_failure_warns_with_tried_paths(tmp_path, monkeypatch, capsys):
    """解析失败：JSON 里带 warn + CLI stderr 打出来（--quiet 也不吞）。"""
    bases = tmp_path / "bases"
    (bases / "arm-C" / "card").mkdir(parents=True)
    monkeypatch.setenv("OPS_DESIGN_ATTEMPT_BASES", str(bases))
    monkeypatch.setenv("OPS_DESIGN_PROJECTS_ROOTS", str(tmp_path / "no-projects"))
    trans = _write_transcript(tmp_path, [{"use": "Bash", "input": {"command": "ls"}}])
    m = DM.compute_metrics("9999", transcript=trans)
    assert m["attempt_dir"] is None
    assert m["records_claimable"]["attempt_dir_present"] is False
    res = m["attempt_dir_resolve"]
    assert res["warn"] and "WARN" in res["warn"]
    assert any(p.endswith("/9999") for p in res["tried"])
    assert any(p.endswith("/attempt-9999") for p in res["tried"])
    rc = DM.main(["--attempt", "9999", "--transcript", trans,
                  "--quiet", "--json", str(tmp_path / "bad.json")])
    assert rc == 0
    err = capsys.readouterr().err
    assert "WARN attempt 目录解析失败" in err
    # 渲染件也要写明白，不能只留在 stderr
    assert "WARN" in DM.render_md(m)


# ---------------------------------------------------------------------------
# ⑧c FIX14 B：`--compare` 的 acceptance_scope 必须按实际 attempt 动态生成
# ---------------------------------------------------------------------------

def test_compare_scope_label_is_dynamic(tmp_path):
    att_b = _write_attempt(tmp_path, name="attempt-65", decisions=["ACCEPTED"],
                           bench=_bench(), accuracy={"ok": True})
    att_c = _write_attempt(tmp_path, name="attempt-67", decisions=["ACCEPTED"],
                           bench=_bench(), accuracy={"ok": True})
    tb = _write_transcript(tmp_path, [{"use": "Bash", "input": {"command": "ls"}}])
    tc = _write_transcript(tmp_path, [{"use": "Bash", "input": {"command": "ls"}}])
    base = DM.compute_metrics("attempt-65", transcript=tb, attempt_dir=att_b)
    cand = DM.compute_metrics("attempt-67", transcript=tc, attempt_dir=att_c)
    cmp = DM.compare_metrics(base, cand)
    assert cmp["acceptance_scope"] == "attempt-67-vs-attempt-65"
    assert "attempt-66-vs-baseline" not in json.dumps(cmp, ensure_ascii=False)
    md = DM.render_compare_md(cmp)
    assert "attempt-67-vs-attempt-65" in md


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
