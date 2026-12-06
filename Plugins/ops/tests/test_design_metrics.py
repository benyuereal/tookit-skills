#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""design_metrics：v2 设计验收指标（attempt 级 telemetry）的 fixture 测试。

被测脚本：`scripts/design_metrics.py`（只读 transcript/attempt，不跑 GPU）。
用**小 fixture transcript** 覆盖：指标计算、无数据 (< 0) 时 null 处理、
JSON schema 可序列化、`--compare baseline` 对比语义、transcript 定位。

为什么不用真实 attempt 做测试：真实 transcript 会被 guard 归档/轮转，
测试必须自洽（fixture），真实 64/65 的跑数结果见 `docs/design/DESIGN-METRICS.md`。
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "design_metrics.py"


def _load():
    spec = importlib.util.spec_from_file_location("_dm_test", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


DM = _load()


# ---------------------------------------------------------------------------
# fixture 构造
# ---------------------------------------------------------------------------

def _write_transcript(tmp_path, entries):
    """entries: [{"use": name, "input": {...}, "ts": iso}
                  | {"res": text, "ts": iso, "for": tool_use_id, "is_error": bool}
                  | {"thinking": text, "ts": iso, "dur_ms": int}]

    返回 transcript jsonl 路径。tool_use 自动编号并配对下一条 res。
    """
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
                   "thinkingDurationMs": e.get("dur_ms"),
                   "message": {"role": "assistant", "content": [
                       {"type": "thinking", "thinking": e["thinking"]}]}}
        lines.append(json.dumps(rec, ensure_ascii=False))
    p = tmp_path / ("t-%d.jsonl" % len(list(tmp_path.glob("*.jsonl"))))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(p)


def _write_attempt(tmp_path, name="attempt-7", decisions=(), bench=None,
                   accuracy=None, meta_extra=None):
    d = tmp_path / name
    (d / "results").mkdir(parents=True, exist_ok=True)
    meta = {"status": "no_progress", "wall_time_s": 100.0, "num_turns": 3}
    if accuracy is not None:
        meta["accuracy"] = accuracy
    meta.update(meta_extra or {})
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


def _metrics(tmp_path, entries, attempt_dir=None, name="attempt-7"):
    trans = _write_transcript(tmp_path, entries)
    att = attempt_dir or _write_attempt(tmp_path, name=name)
    return DM.compute_metrics("attempt-x", transcript=trans, attempt_dir=att)


# ---------------------------------------------------------------------------
# ① 工具分类 + engine_read_ratio
# ---------------------------------------------------------------------------

def test_tool_categories_and_engine_read_ratio(tmp_path):
    entries = [
        {"use": "Read", "input": {"file_path": "/r/skill/Plugins/ops/engine/loop.py"}},
        {"use": "Grep", "input": {"path": "/r/skill/Plugins/ops/engine",
                                  "pattern": "run"}},
        {"use": "Bash", "input": {"command":
             "sed -n '1,40p' skill/Plugins/ops/engine/perf_targets.py"}},
        {"use": "Bash", "input": {"command":
             "python3 -I skill/Plugins/ops/engine/loop.py -C skill/Plugins/ops/skills/op-x run impl-x"}},
        {"use": "Bash", "input": {"command":
             "python3 -I skill/Plugins/ops/engine/loop.py -C skill/Plugins/ops/skills/op-x next"}},
        {"use": "Bash", "input": {"command":
             "cat skill/Plugins/ops/skills/op-x/SKILL.md"}},
        {"use": "Read", "input": {"file_path":
             "/r/skill/Plugins/ops/skills/op-x/baselines/impl.py"}},
        {"use": "Write", "input": {"file_path":
             "/r/skill/Plugins/ops/skills/op-x/baselines/impl-fast.py",
             "content": "x"}},
        {"use": "Bash", "input": {"command": "ls -la"}},
    ]
    m = _metrics(tmp_path, entries)
    assert m["transcript"]["tool_calls"] == 9
    assert m["engine_read"]["read_grep"] == 2
    assert m["engine_read"]["bash_reads"] == 1
    assert m["engine_read_ratio"] == 0.3333
    assert m["engine_read"]["ratio_strict"] == 0.2222
    assert m["extras"]["run_calls"] == 1
    by = m["tool_usage_by_task"]["by_command"]
    assert by["engine_run"] == 1 and by["engine_cli"] == 1
    assert by["write_code"] == 1 and by["card_read"] == 2
    assert by["engine_read"] == 3 and by["shell_other"] == 1


def test_compound_bash_reads_and_runs_both_count(tmp_path):
    """compound Bash（grep engine + 同一条命令里 run）多标签计数。"""
    entries = [{"use": "Bash", "input": {"command":
        "R=/r/skill; grep -n '拒绝跑' $R/Plugins/ops/engine/loop.py; "
        "python3 -I $R/Plugins/ops/engine/loop.py -C $R/card run impl-x"}}]
    m = _metrics(tmp_path, entries)
    assert m["engine_read"]["bash_reads"] == 1
    assert m["extras"]["run_calls"] == 1
    assert m["engine_read_ratio"] == 1.0


def test_write_code_path_excludes_runs_and_docs():
    ok = "/w/runs/arm-C/moe/attempt-7/skill/Plugins/ops/skills/c1/baselines/impl.py"
    assert DM._is_code_write_path(ok) is True
    assert DM._is_code_write_path(
        "/w/skill/Plugins/ops/skills/c1/report.md") is False
    assert DM._is_code_write_path(
        "/w/skill/Plugins/ops/skills/c1/candidates.yaml") is False
    assert DM._is_code_write_path(
        "/w/skill/Plugins/ops/skills/c1/runs/x/impl.py") is False


# ---------------------------------------------------------------------------
# ② time_to_first_run_s
# ---------------------------------------------------------------------------

def test_time_to_first_run_and_code_write(tmp_path):
    entries = [
        {"thinking": "看 brief", "ts": "2026-12-06T00:00:00Z", "dur_ms": 100},
        {"use": "Bash", "input": {"command":
            "python3 -I skill/Plugins/ops/engine/loop.py -C skill/Plugins/ops/skills/op-x next"},
         "ts": "2026-12-06T00:00:10Z"},
        {"use": "Bash", "input": {"command":
            "python3 -I skill/Plugins/ops/engine/loop.py -C skill/Plugins/ops/skills/op-x run impl-x"},
         "ts": "2026-12-06T00:00:20Z"},
        {"use": "Write", "input": {"file_path":
            "/r/skill/Plugins/ops/skills/op-x/baselines/impl-y.py"},
         "ts": "2026-12-06T00:00:35Z"},
    ]
    m = _metrics(tmp_path, entries)
    t = m["time_to_first"]
    assert t["first_engine_call_s"] == 10.0
    assert t["first_run_s"] == 20.0
    assert t["first_code_write_s"] == 35.0
    assert m["time_to_first_run_s"] == 20.0
    assert t["basis"] == "loop_run"


def test_time_falls_back_to_code_write_then_null(tmp_path):
    entries = [
        {"use": "Bash", "input": {"command": "ls"}, "ts": "2026-12-06T00:00:00Z"},
        {"use": "Write", "input": {"file_path":
            "/r/skill/Plugins/ops/skills/op-x/baselines/impl-y.py"},
         "ts": "2026-12-06T00:00:15Z"},
    ]
    m = _metrics(tmp_path, entries)
    assert m["time_to_first_run_s"] == 15.0
    assert m["time_to_first"]["basis"] == "code_write"
    # 没有 run 也没有真实代码写 → Null（不是 0、不是 -1）
    m2 = _metrics(tmp_path, [{"use": "Bash", "input": {"command": "ls"},
                              "ts": "2026-12-06T00:00:00Z"}],
                  name="attempt-8")
    assert m2["time_to_first_run_s"] is None
    assert m2["time_to_first"]["basis"] is None


# ---------------------------------------------------------------------------
# ③ blocked_resolution
# ---------------------------------------------------------------------------

def test_blocked_resolution_rule_and_next_run_rounds(tmp_path):
    entries = [
        {"use": "Bash", "input": {"command":
            "python3 -I /r/skill/Plugins/ops/engine/loop.py -C /r/card run impl-kp"},
         "ts": "2026-12-06T00:00:00Z"},
        {"res": "拒绝跑：候选 impl-kp 就是**当前基线**（base=impl-kp）—— 自己跟自己比"
                "只会得到 INCONCLUSIVE。",
         "ts": "2026-12-06T00:00:01Z"},
        {"use": "Bash", "input": {"command": "cat /r/card/candidates.yaml"},
         "ts": "2026-12-06T00:00:02Z"},
        {"use": "Bash", "input": {"command": "ls /r/card"},
         "ts": "2026-12-06T00:00:03Z"},
        {"use": "Bash", "input": {"command":
            "python3 -I /r/skill/Plugins/ops/engine/loop.py -C /r/card run impl-kp"},
         "ts": "2026-12-06T00:00:09Z"},
        {"res": "ACCEPTED", "ts": "2026-12-06T00:00:20Z"},
    ]
    m = _metrics(tmp_path, entries)
    b = m["blocked_resolution"]
    assert b["count"] == 1
    assert b["by_rule"] == {"engine:base_is_baseline": 1}
    r = b["rejections"][0]
    assert r["rule_id"] is None and r["resolved"] is True
    assert r["next_run_rounds"] == 2       # 中间插了 cat + ls 两次调用
    assert r["next_run_s"] == 8.0
    assert b["rule_id_coverage"] == 0.0


def test_blocked_hook_rule_id_and_source_echo_not_counted(tmp_path):
    """① 显式 rule_id 能抓；② 读 engine 源码回显的「拒绝跑」不算门拒绝。"""
    entries = [
        # 源码回显（grep engine 源码）→ 必须被排除
        {"use": "Bash", "input": {"command":
            "grep -n '拒绝跑' /r/skill/Plugins/ops/engine/loop.py"}},
        {"res": "637:    「拒绝跑：候选 X 是当前冠军」\n638: ..."},
        # 真正的 hook 拒绝，带 rule_id
        {"use": "Bash", "input": {"command": "python3 -I /r/skill/Plugins/ops/engine/loop.py "
                                             "-C /r/card run impl-kp"}},
        {"res": "PreToolUse:Bash hook error: 性能证据门：缺 ISA。rule_id=perf_evidence.missing_isa "
                "how_to_satisfy=先跑 isa_probe"},
        {"use": "Bash", "input": {"command": "ls"}, "ts": "2026-12-06T00:01:00Z"},
        {"use": "Bash", "input": {"command": "python3 -I /r/skill/Plugins/ops/engine/loop.py "
                                             "-C /r/card run impl-kp"},
         "ts": "2026-12-06T00:01:10Z"},
    ]
    m = _metrics(tmp_path, entries)
    b = m["blocked_resolution"]
    assert b["count"] == 1, b["rejections"]
    assert b["by_rule"] == {"hook:perf-evidence": 1}
    assert b["rejections"][0]["rule_id"] == "perf_evidence.missing_isa"
    assert b["rule_id_coverage"] == 1.0


# ---------------------------------------------------------------------------
# ④ records_claimable
# ---------------------------------------------------------------------------

def test_records_claimable_and_bench_std(tmp_path):
    att = _write_attempt(tmp_path,
                         decisions=["ACCEPTED", "CALIBRATION_ONLY",
                                    "REJECTED_NO_GAIN", "INCONCLUSIVE"],
                         bench=_bench(shapes=2),
                         accuracy={"ok": True, "cos": 0.99999})
    m = _metrics(tmp_path, [], attempt_dir=att)
    rc = m["records_claimable"]
    assert rc["records"] == 4
    assert rc["records_claimable"] == 2
    assert rc["decisions"] == {"ACCEPTED": 1, "CALIBRATION_ONLY": 1,
                               "REJECTED_NO_GAIN": 1, "INCONCLUSIVE": 1}
    assert rc["bench_std"]["present"] is True
    assert rc["bench_std"]["shapes"] == 2 and rc["bench_std"]["claimable_shapes"] == 2
    assert rc["accuracy_ok"] is True
    assert rc["claimable_all"] is True


def test_records_not_claimable_when_bench_or_accuracy_fail(tmp_path):
    att = _write_attempt(tmp_path, decisions=["INCONCLUSIVE"],
                         bench=_bench(shapes=1),
                         accuracy={"ok": False}, name="attempt-8")
    rc = DM.compute_metrics("attempt-8", transcript=_write_transcript(tmp_path, []),
                            attempt_dir=att)["records_claimable"]
    assert rc["records"] == 1 and rc["records_claimable"] == 0
    assert rc["claimable_all"] is False
    assert rc["accuracy_ok"] is False


# ---------------------------------------------------------------------------
# ⑤ archaeology_thoughts
# ---------------------------------------------------------------------------

def test_archaeology_thoughts_keywords_and_time(tmp_path):
    entries = [
        {"thinking": "先看 escalation 的判据，再看 perf_targets", "dur_ms": 1000},
        {"thinking": "opt_matrix 里有没有已封方向", "dur_ms": 2000},
        {"thinking": "loop.py run 的参数是什么", "dur_ms": 3000},
        {"thinking": "直接写代码", "dur_ms": 4000},
    ]
    m = _metrics(tmp_path, entries)
    a = m["archaeology_thoughts"]
    assert a["thinking_blocks"] == 4
    assert a["total_hits"] == 4
    assert a["blocks_with_hits"] == 3
    assert a["keywords"] == {"escalation": 1, "perf_targets": 1,
                             "opt_matrix": 1, "loop_run": 1}
    assert a["thinking_time_s"] == 10.0 and a["hit_time_s"] == 6.0
    assert a["hit_time_share"] == 0.6


# ---------------------------------------------------------------------------
# ⑥ 无数据处理 + JSON schema
# ---------------------------------------------------------------------------

def test_empty_transcript_no_data_is_null_not_crash(tmp_path):
    trans = _write_transcript(tmp_path, [])
    m = DM.compute_metrics("attempt-1", transcript=trans, attempt_dir=None)
    assert m["transcript"]["tool_calls"] == 0
    assert m["engine_read_ratio"] is None           # <0/无数据 → null
    assert m["time_to_first_run_s"] is None
    assert m["blocked_resolution"]["count"] == 0
    assert m["blocked_resolution"]["rule_id_coverage"] is None
    assert m["records_claimable"]["records"] == 0
    assert m["records_claimable"]["claimable_all"] is False
    assert m["records_claimable"]["accuracy_ok"] is None
    # 永远是合法 JSON（allow_nan=False 下不得出现 NaN/Infinity）
    json.dumps(m, allow_nan=False)
    assert DM.render_md(m)


def test_json_schema_keys_stable(tmp_path):
    m = _metrics(tmp_path, [{"use": "Bash", "input": {"command": "ls"}}])
    for key in ("schema", "attempt", "attempt_dir", "transcript", "t0",
                "engine_read_ratio", "engine_read", "time_to_first_run_s",
                "time_to_first", "tool_usage_by_task", "blocked_resolution",
                "records_claimable", "archaeology_thoughts", "extras"):
        assert key in m, key
    assert m["schema"] == DM.SCHEMA
    assert isinstance(m["tool_usage_by_task"]["by_command"], dict)
    assert isinstance(m["blocked_resolution"]["rejections"], list)
    json.dumps(m, allow_nan=False)


# ---------------------------------------------------------------------------
# ⑦ --compare baseline
# ---------------------------------------------------------------------------

def _cmp(tmp_path, base_entries, cand_entries, cand_name="attempt-66"):
    b = _metrics(tmp_path, base_entries, name="attempt-64")
    c = _metrics(tmp_path, cand_entries, name=cand_name)
    return DM.compare_metrics(b, c)


def test_compare_drop_pass_and_fail(tmp_path):
    base = [
        {"use": "Bash", "input": {"command": "cat /r/skill/Plugins/ops/engine/loop.py"}},
        {"use": "Bash", "input": {"command": "cat /r/skill/Plugins/ops/engine/nextstep.py"}},
        {"use": "Bash", "input": {"command": "ls"}},
        {"use": "Bash", "input": {"command": "ls"}},
    ]
    cand = [
        {"use": "Bash", "input": {"command": "cat /r/skill/Plugins/ops/engine/loop.py"}},
        {"use": "Bash", "input": {"command": "ls"}},
        {"use": "Bash", "input": {"command": "ls"}},
        {"use": "Bash", "input": {"command": "ls"}},
    ]
    cmp = _cmp(tmp_path, base, cand)
    rows = {e["metric"]: e for e in cmp["metrics"]}
    assert rows["engine_read_ratio"]["status"] == "PASS"       # 0.5 → 0.25
    assert rows["engine_read_ratio"]["rel_pct"] == -50.0
    # 反向：候选读得更多 → FAIL
    cmp2 = _cmp(tmp_path, cand, base, cand_name="attempt-66")
    rows2 = {e["metric"]: e for e in cmp2["metrics"]}
    assert rows2["engine_read_ratio"]["status"] == "FAIL"
    assert cmp2["verdict"]["result"] == "FAIL"


def _compare_full(tmp_path, base_entries, cand_entries, cand_name="attempt-66"):
    """带 attempt 产物的完整对比（records/bench_std/accuracy 都齐）。"""
    att_b = _write_attempt(tmp_path, name="attempt-64",
                           decisions=["CALIBRATION_ONLY"],
                           bench=_bench(), accuracy={"ok": True})
    att_c = _write_attempt(tmp_path, name=cand_name,
                           decisions=["CALIBRATION_ONLY"],
                           bench=_bench(), accuracy={"ok": True})
    tb = _write_transcript(tmp_path, base_entries)
    tc = _write_transcript(tmp_path, cand_entries)
    b = DM.compute_metrics(cand_name, transcript=tb, attempt_dir=att_b)
    c = DM.compute_metrics(cand_name, transcript=tc, attempt_dir=att_c)
    return DM.compare_metrics(b, c)


def test_compare_attempt66_pass(tmp_path):
    run_cmd = ("python3 -I /r/skill/Plugins/ops/engine/loop.py "
               "-C /r/card run impl-kp")
    base = [
        {"thinking": "先看 escalation 判据",
         "ts": "2026-12-06T00:00:00Z", "dur_ms": 1000},
        {"use": "Bash", "input": {"command":
            "cat /r/skill/Plugins/ops/engine/loop.py"},
         "ts": "2026-12-06T00:00:05Z"},
        {"use": "Bash", "input": {"command": run_cmd},
         "ts": "2026-12-06T00:00:30Z"},
        {"use": "Bash", "input": {"command": "ls"}, "ts": "2026-12-06T00:00:31Z"},
    ]
    cand = [
        {"use": "Bash", "input": {"command": run_cmd},
         "ts": "2026-12-06T00:00:10Z"},
        {"res": "PreToolUse:Bash hook error: 性能证据门：缺 ISA。"
                "rule_id=perf_evidence.missing_isa", "ts": "2026-12-06T00:00:11Z"},
        {"use": "Bash", "input": {"command": run_cmd},
         "ts": "2026-12-06T00:00:20Z"},
        {"use": "Bash", "input": {"command": "ls"}, "ts": "2026-12-06T00:00:21Z"},
    ]
    cmp = _compare_full(tmp_path, base, cand)
    rows = {e["metric"]: e for e in cmp["metrics"]}
    assert rows["engine_read_ratio"]["status"] == "PASS"
    assert rows["archaeology_thoughts.total_hits"]["status"] == "PASS"
    assert rows["blocked_resolution.rule_id_coverage"]["status"] == "PASS"
    assert rows["records_claimable.claimable_all"]["status"] == "PASS"
    assert rows["records_claimable.records"]["status"] == "PASS"
    assert rows["extras.run_calls"]["status"] == "PASS"
    assert cmp["verdict"]["result"] == "PASS", cmp["verdict"]


def test_compare_attempt66_incomplete_when_baseline_metric_missing(tmp_path):
    run_cmd = ("python3 -I /r/skill/Plugins/ops/engine/loop.py "
               "-C /r/card run impl-kp")
    base = [{"use": "Bash", "input": {"command": run_cmd}}]
    cand = [{"use": "Bash", "input": {"command": run_cmd}}]
    cmp = _compare_full(tmp_path, base, cand)
    rows = {e["metric"]: e for e in cmp["metrics"]}
    assert rows["archaeology_thoughts.total_hits"]["status"] == "N/A"
    assert cmp["verdict"]["result"] == "INCOMPLETE", cmp["verdict"]


def test_compare_pre_v2_is_baseline_info(tmp_path):
    cmp = _cmp(tmp_path, [{"use": "Bash", "input": {"command": "ls"}}],
               [{"use": "Bash", "input": {"command": "ls"}}],
               cand_name="attempt-65")
    assert cmp["verdict"]["result"] == "BASELINE-INFO"


# ---------------------------------------------------------------------------
# ⑧ transcript 定位（live + archive + 精确 attempt 名）
# ---------------------------------------------------------------------------

def test_resolve_transcripts_live_archive_and_exact_name(tmp_path, monkeypatch):
    live = tmp_path / "projects"
    arch = tmp_path / "archive" / "snap" / "opb_c"
    d10 = live / "-w-runs-attempt-10"
    d10.mkdir(parents=True)
    (d10 / "a.jsonl").write_text("", encoding="utf-8")
    d7 = arch / "-w-runs-attempt-7"
    d7.mkdir(parents=True)
    (d7 / "b.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("OPS_DESIGN_PROJECTS_ROOTS", str(live))
    monkeypatch.setenv("OPS_DESIGN_ARCHIVE_ROOTS", str(arch))
    # attempt-7 只命中归档，且不能被 attempt-10 干扰
    files, src = DM._resolve_transcripts("attempt-7", None)
    assert src == "archive" and files and files[0].endswith("b.jsonl")
    assert DM._resolve_transcripts("attempt-1", None) == ([], "missing")


# ---------------------------------------------------------------------------
# ⑨ CLI 端到端（json + markdown + compare）
# ---------------------------------------------------------------------------

def test_cli_writes_json_and_markdown(tmp_path):
    entries = [{"use": "Bash", "input": {"command": "ls"}}]
    trans = _write_transcript(tmp_path, entries)
    att = _write_attempt(tmp_path, decisions=["CALIBRATION_ONLY"],
                         bench=_bench(), accuracy={"ok": True})
    out_json = tmp_path / "out" / "m.json"
    out_md = tmp_path / "out" / "m.md"
    rc = DM.main(["--attempt", "attempt-7", "--transcript", trans,
                  "--attempt-dir", att, "--json", str(out_json),
                  "--markdown", str(out_md), "--quiet"])
    assert rc == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["schema"] == DM.SCHEMA
    assert doc["attempt"] == "attempt-7"
    assert "engine_read_ratio" in out_md.read_text(encoding="utf-8")


def test_cli_compare_baseline(tmp_path):
    trans_b = _write_transcript(tmp_path, [
        {"use": "Bash", "input": {"command": "cat /r/skill/Plugins/ops/engine/loop.py"}},
        {"use": "Bash", "input": {"command": "ls"}},
    ])
    trans_c = _write_transcript(tmp_path, [
        {"use": "Bash", "input": {"command": "ls"}},
        {"use": "Bash", "input": {"command": "ls"}},
    ])
    att_b = _write_attempt(tmp_path, name="attempt-64")
    att_c = _write_attempt(tmp_path, name="attempt-66")
    out = tmp_path / "cmp.json"
    rc = DM.main(["--attempt", "attempt-66", "--transcript", trans_c,
                  "--attempt-dir", att_c,
                  "--compare", "baseline", "attempt-64",
                  "--baseline-transcript", trans_b,
                  "--baseline-attempt-dir", att_b,
                  "--json", str(out), "--quiet"])
    assert rc == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["compare"] == "baseline"
    assert doc["baseline"] and doc["candidate"]
    rows = {e["metric"]: e for e in doc["metrics"]}
    assert rows["engine_read_ratio"]["status"] == "PASS"
    assert "对比" in DM.render_compare_md(doc)


def test_cli_rejects_bad_compare_keyword(tmp_path, capsys):
    rc = DM.main(["--attempt", "attempt-1", "--compare", "notbaseline", "x"])
    assert rc == 2
    assert "baseline" in capsys.readouterr().err


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
