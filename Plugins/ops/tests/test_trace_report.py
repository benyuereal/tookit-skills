#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TRACE-1：`scripts/trace_report.py` 的三个消费者（单轮时间线 / 聚合 / 反哺）。

## 这个文件守什么

报告是 trace 的**唯一人读出口**。它坏掉的表现不是崩，而是「看起来有表但
数是错的」——所以每个消费者都用合成事件钉住关键数字，而不是只断言「有输出」：

1. **单 attempt 时间线**：run 轮次配对、state signature、决策链、门拒绝表
   （rule_id + 阈值 + 怎么满足）、测量表（带 record_id）、工具分布、时间线。
2. **聚合**：rule_id 命中率（次数/涉及 attempt/次每 attempt）、工具分布
   （次数/rc≠0/耗时占比）、耗时分解、链路完整度。
3. **反哺**：聚合 json 的字段名与语义稳定（脚本化消费不解析中文）。
4. **解析容错**：坏行跳过但留告警；attempt 解析失败必须**显式 rc≠0 + WARN**，
   不许静默当「空 attempt」（这是 `design_metrics` 的 FIX14 同一条纪律）。

不跑 GPU、不碰真实 attempt：fixture 全部写 `tmp_path`。
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "trace_report.py"
TRACE_PY = REPO / "Plugins" / "ops" / "engine" / "trace.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R = _load("_trace_report_under_test", SCRIPT)
T = _load("_trace_engine_for_report", TRACE_PY)


# ─────────────────────────────────────────────────── fixture：一条完整轨迹

def _ev(seq, kind, **kw):
    base = {"schema": 1, "ts": "2026-12-06T22:0%d:%02d" % (seq % 10, seq % 60),
            "seq": seq, "pid": 4242, "kind": kind,
            "trace_id": "tr-test", "attempt": "attempt-70", "arm": "C",
            "task": "op-moe-layer-l1", "round_ts": "2026-12-06T22:00:00"}
    base.update(kw)
    return base


def write_trace(attempt_dir: Path, events, extra_bad_lines=()):
    d = attempt_dir / "trace"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "events.jsonl"
    lines = [json.dumps(e, ensure_ascii=False) for e in events]
    lines.extend(extra_bad_lines)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


@pytest.fixture()
def attempt(tmp_path):
    att = tmp_path / "attempt-70"
    (att / "skill").mkdir(parents=True)
    (att / "meta.json").write_text(json.dumps(
        {"attempt": "attempt-70", "arm": "C", "task": "op-moe-layer-l1"}),
        encoding="utf-8")
    write_trace(att, [
        _ev(1, "run_start", cmd="run", tags=["impl-kpack"], repeat=1),
        _ev(2, "signature", state={"n_pending": 3, "n_proposed": 1,
                                    "n_refuted": 2, "route_kind": "mixed",
                                    "route_level": "P1", "champion": "impl-a",
                                    "first_champion": False},
            n_steps=44),
        _ev(3, "decision", decision="implement", action="implement",
            planner="plan_implement", phase="hip", why="强制 HIP",
            cmd="python3 -I ...", rule_id="gate.language"),
        _ev(4, "task_plan", task_type="implement",
            steps=["implement", "language", "perf"], n_steps=3),
        _ev(5, "tool_call", tool_id="pmc_collect", rc=0, duration_ms=800.0,
            artifacts=["runs/pmc/x.json"], tool_call_id="tc-1"),
        _ev(6, "tool_call", tool_id="pmc_collect", rc=1, duration_ms=200.0,
            artifacts=[], tool_call_id="tc-2"),
        _ev(7, "tool_call", tool_id="isa_probe", rc=0, duration_ms=1000.0,
            artifacts=["runs/isa/x.ISA"], tool_call_id="tc-3"),
        _ev(8, "gate_reject", rule_id="gpu.busy",
            threshold="HCU<20%×3", how_to_satisfy="等窗口", retry_hint="稍后",
            message="[gpu.busy] 拒绝跑"),
        _ev(9, "gate_reject", rule_id="gpu.busy",
            threshold="HCU<20%×3", how_to_satisfy="等窗口", message="again"),
        _ev(10, "gate_reject", rule_id="gate.direction_budget",
            threshold="同一方向证伪 2 次", how_to_satisfy="换方向",
            message="[gate.direction_budget] 拒绝跑"),
        _ev(11, "measure", shape="pub-2048", tag="impl-kpack", base_ms=0.1832,
            cand_ms=0.1597, delta_pct=-12.84,
            decision="ACCEPTED_VS_TASK_BASELINE", record_id="r-1",
            measure_mode="event_batched"),
        _ev(12, "persist", step="promote_base", status="ok", tag="impl-kpack",
            base_after="impl-kpack"),
        _ev(13, "sediment", what="knowledge", status="ok", wrote=True),
        _ev(14, "run_end", rc=0, worst="ACCEPTED_VS_TASK_BASELINE",
            n_records=1, decisions=["ACCEPTED_VS_TASK_BASELINE"]),
    ])
    return att


# ───────────────────────────────────────── 1. 单 attempt 时间线

def test_timeline_has_all_seven_sections(attempt):
    md = R.build_timeline(attempt, *R.read_events(attempt / "trace" / "events.jsonl"))
    for title in ("# 迭代轨迹", "## 1. run 轮次", "## 2. 决策链",
                  "## 3. 门拒绝", "## 4. 测量与判定", "## 5. 工具调用分布",
                  "## 6. 落盘与沉淀", "## 7. 时间线"):
        assert title in md, "时间线缺段：%s\n%s" % (title, md[:800])


def test_timeline_run_pairing_and_signature(attempt):
    evs, probs = R.read_events(attempt / "trace" / "events.jsonl")
    md = R.build_timeline(attempt, evs, probs)
    assert "rc | 判定" in md
    assert "| 0 |" in md and "ACCEPTED_VS_TASK_BASELINE" in md
    # signature 的关键维度必须落到表里
    for k in ("n_pending", "n_refuted", "route_level", "champion"):
        assert k in md, "signature 缺维度 %s" % k
    assert "impl-a" in md
    # 决策链里要有「谁判的」
    assert "plan_implement" in md and "强制 HIP" in md


def test_timeline_gate_table_has_rule_id_counts_and_how_to(attempt):
    evs, _ = R.read_events(attempt / "trace" / "events.jsonl")
    md = R.build_timeline(attempt, evs)
    # gpu.busy 出现 2 次、direction_budget 1 次
    line_busy = next(ln for ln in md.splitlines() if "`gpu.busy`" in ln)
    assert "| 2 |" in line_busy, line_busy
    line_db = next(ln for ln in md.splitlines()
                   if "`gate.direction_budget`" in ln)
    assert "| 1 |" in line_db, line_db
    assert "HCU<20%×3" in md and "等窗口" in md, "阈值/满足方式没进表"


def test_timeline_measure_row_carries_record_id(attempt):
    evs, _ = R.read_events(attempt / "trace" / "events.jsonl")
    md = R.build_timeline(attempt, evs)
    assert "`r-1`" in md, "measure 行缺 record_id（与账本对齐的唯一键）"
    assert "-12.8400" in md


def test_timeline_tool_distribution(attempt):
    evs, _ = R.read_events(attempt / "trace" / "events.jsonl")
    md = R.build_timeline(attempt, evs)
    line = next(ln for ln in md.splitlines() if "`pmc_collect`" in ln)
    # 2 次、1 次 rc≠0、总 1000ms、均 500ms
    assert "| 2 | 1 | 1000.0 | 500.0 |" in line, line
    line_isa = next(ln for ln in md.splitlines() if "`isa_probe`" in ln)
    assert "| 1 | 0 | 1000.0 | 1000.0 |" in line_isa, line_isa


def test_timeline_empty_trace_explains_why(tmp_path):
    empty = tmp_path / "attempt-71"
    empty.mkdir()
    md = R.build_timeline(empty, [])
    assert "（没有 trace 事件）" in md
    for hint in ("OPS_TRACE=0", "attempt"):
        assert hint in md, "空 trace 必须解释原因（%s）" % hint


def test_bad_lines_are_reported_not_silent(attempt):
    p = attempt / "trace" / "events.jsonl"
    p.write_text(p.read_text(encoding="utf-8")
                 + '{"not json"\n'
                 + json.dumps(_ev(99, "alien_kind")) + "\n", encoding="utf-8")
    evs, probs = R.read_events(p)
    assert len(evs) == 14, "坏行/未知类型不许进事件流：%d" % len(evs)
    assert len(probs) == 2, probs
    md = R.build_timeline(attempt, evs, probs)
    assert "## 8. 解析告警" in md


# ───────────────────────────────────────────────────── 2. 聚合

def _second_attempt(tmp_path):
    att = tmp_path / "attempt-66"
    (att / "skill").mkdir(parents=True)
    (att / "meta.json").write_text(json.dumps(
        {"attempt": "attempt-66", "arm": "C", "task": "op-moe-layer-l1"}),
        encoding="utf-8")
    write_trace(att, [
        _ev(1, "run_start", cmd="run", tags=["impl-a"], repeat=1),
        _ev(2, "tool_call", tool_id="isa_probe", rc=0, duration_ms=500.0,
            artifacts=[], tool_call_id="tc-a"),
        _ev(3, "gate_reject", rule_id="gpu.busy", threshold="HCU<20%×3",
            how_to_satisfy="等窗口", message="busy"),
        _ev(4, "decision", decision="ab_test", action="ab_test",
            planner="plan_ab_test", phase="main", why="跑候选"),
        _ev(5, "run_end", rc=0, worst=None, n_records=0, decisions=[]),
    ])
    return att


def test_aggregate_gate_hit_rate(attempt, tmp_path):
    att2 = _second_attempt(tmp_path)
    a1 = R.trace_path(attempt)
    a2 = R.trace_path(att2)
    agg = R.aggregate([a1, a2])
    assert agg["n_attempts"] == 2
    busy = agg["gate_reject"]["gpu.busy"]
    assert busy["count"] == 3, busy                 # 2 + 1
    assert busy["attempts"] == 2, busy              # 两个 attempt 都命中
    assert busy["per_attempt"] == 1.5, busy
    db = agg["gate_reject"]["gate.direction_budget"]
    assert db["count"] == 1 and db["attempts"] == 1


def test_aggregate_tool_distribution_and_bad_rc(attempt, tmp_path):
    att2 = _second_attempt(tmp_path)
    agg = R.aggregate([R.trace_path(attempt), R.trace_path(att2)])
    pmc = agg["tools"]["pmc_collect"]
    assert pmc["count"] == 2 and pmc["rc_bad"] == 1, pmc
    assert pmc["attempts"] == 1, "pmc 只在 attempt-70 里出现"
    isa = agg["tools"]["isa_probe"]
    assert isa["count"] == 2, isa
    # 占比：pmc 1000ms / (1000+1000+500) = 0.4
    assert abs(isa["share_of_tool_ms"] - 0.6) < 1e-6, isa
    assert abs(pmc["share_of_tool_ms"] - 0.4) < 1e-6, pmc


def test_aggregate_time_split_and_completeness(attempt, tmp_path):
    att2 = _second_attempt(tmp_path)
    agg = R.aggregate([R.trace_path(attempt), R.trace_path(att2)])
    ts = agg["time_split"]
    assert ts["tool_ms"] == 2500.0, ts
    assert agg["completeness"]["complete"] == 2, agg["completeness"]
    # 决策分布
    assert agg["decisions"].get("implement") == 1
    assert agg["decisions"].get("ab_test") == 1
    # 每类事件计数齐全
    assert agg["kinds"]["run_start"] == 2 and agg["kinds"]["run_end"] == 2


def test_aggregate_flags_empty_trace_as_incomplete(tmp_path):
    att = tmp_path / "attempt-72"
    (att / "skill").mkdir(parents=True)
    (att / "trace").mkdir()
    (att / "trace" / "events.jsonl").write_text("", encoding="utf-8")
    agg = R.aggregate([R.trace_path(att)])
    assert agg["completeness"]["complete"] == 0
    assert agg["attempts"][0]["complete"] is False


def test_aggregate_markdown_tables(attempt):
    agg = R.aggregate([R.trace_path(attempt)])
    md = R.build_aggregate_md(agg)
    for title in ("# 轨迹聚合", "## 1. rule_id 命中率", "## 2. 工具分布",
                  "## 3. 决策分布", "## 4. 事件完整度", "## 5. 每 attempt 概况"):
        assert title in md, title
    for kind in R.KINDS:
        assert "`%s`" % kind in md, "完整度表缺事件类型 %s" % kind


# ───────────────────────────────────────────── 3. json 契约 / CLI

def test_timeline_json_payload_fields(attempt):
    evs, probs = R.read_events(attempt / "trace" / "events.jsonl")
    payload = {"schema": 1, "attempt": str(attempt), "events": evs,
               "problems": probs}
    assert payload["schema"] == 1 and len(payload["events"]) == 14


def _cli(args, env_extra=None):
    env = dict(os.environ)
    env.pop("OPS_TRACE", None)
    env.update(env_extra or {})
    return subprocess.run([sys.executable, "-I", str(SCRIPT)] + args,
                          capture_output=True, text=True, env=env, cwd=str(REPO))


def test_cli_attempt_by_dir(attempt):
    r = _cli(["--attempt", str(attempt), "--quiet", "--json", "-"])
    assert r.returncode == 0, r.stderr
    doc = json.loads(r.stdout)
    assert doc["schema"] == 1
    assert doc["summary"]["n_events"] == 14
    assert doc["summary"]["kinds"]["gate_reject"] == 3
    assert doc["summary"]["kinds"]["tool_call"] == 3


def test_cli_resolves_numeric_and_prefixed_ref(attempt, tmp_path, monkeypatch):
    """`70` / `attempt-70` 必须解析到同一目录（与 design_metrics 同口径）。"""
    base = tmp_path / "runs" / "arm-C" / "opt"
    base.mkdir(parents=True)
    real = base / "attempt-70"
    real.mkdir()
    (real / "trace").mkdir()
    for line in (attempt / "trace" / "events.jsonl").read_text(
            encoding="utf-8").splitlines():
        pass
    (real / "trace" / "events.jsonl").write_text(
        (attempt / "trace" / "events.jsonl").read_text(encoding="utf-8"),
        encoding="utf-8")
    (real / "meta.json").write_text(
        (attempt / "meta.json").read_text(encoding="utf-8"), encoding="utf-8")
    env = {"OPS_TRACE_ATTEMPT_BASES": str(tmp_path / "runs" / "*" / "*")}
    for ref in ("70", "attempt-70"):
        r = _cli(["--attempt", ref, "--json", "-", "--quiet"], env)
        assert r.returncode == 0, (ref, r.stderr)
        doc = json.loads(r.stdout)
        assert doc["attempt"] == str(real), (ref, doc["attempt"])
        assert doc["summary"]["n_events"] == 14, doc["summary"]


def test_cli_unresolvable_attempt_is_explicit_error(tmp_path):
    """解析不到 → rc≠0 + WARN（不许静默当空 attempt：FIX14 同一条纪律）。"""
    r = _cli(["--attempt", "definitely-no-such-attempt-xyz", "--quiet"],
             {"OPS_TRACE_ATTEMPT_BASES": str(tmp_path / "nope" / "*" / "*")})
    assert r.returncode == 2, r.stdout
    assert "WARN" in r.stderr or "解析不到" in r.stderr, r.stderr


def test_cli_requires_a_selector():
    r = _cli([])
    assert r.returncode == 2
    assert "至少给一个" in r.stderr


def test_cli_aggregate_json(attempt, tmp_path):
    att2 = _second_attempt(tmp_path)
    r = _cli(["--aggregate", str(attempt), str(att2), "--json", "-", "--quiet"])
    assert r.returncode == 0, r.stderr
    doc = json.loads(r.stdout)
    agg = doc["aggregate"] if "aggregate" in doc else doc
    assert agg["n_attempts"] == 2
    assert agg["gate_reject"]["gpu.busy"]["count"] == 3
    # 反哺消费的字段名是契约
    for key in ("gate_reject", "tools", "decisions", "time_split",
                "completeness", "attempts", "kinds"):
        assert key in agg, "聚合 json 缺字段 %s" % key


def test_cli_markdown_out_file(attempt, tmp_path):
    out = tmp_path / "out.md"
    r = _cli(["--attempt", str(attempt), "--markdown", str(out), "--quiet"])
    assert r.returncode == 0, r.stderr
    assert out.is_file()
    assert "## 3. 门拒绝" in out.read_text(encoding="utf-8")


def test_engine_kinds_and_report_kinds_agree():
    """报告侧的事件集合必须与 engine/trace.py 完全一致（防漂）。"""
    assert tuple(R.KINDS) == tuple(T.KINDS), (
        "trace_report 的 KINDS 与 engine/trace.py 漂了：%s vs %s"
        % (R.KINDS, T.KINDS))
