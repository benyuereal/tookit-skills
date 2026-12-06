#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TRACE-1：结构化轨迹的 schema / 降级 / 关联键（`engine/trace.py`）。

## 这个文件守什么

trace 是**旁路**：它坏了不许影响主流程，它开着不许改变主流程的任何输出。
这两句话各自都能被悄悄破坏，所以分开守：

1. **schema 冻结**：10 类事件、公共字段、每类载荷必填键；新增类型而不改
   文档/报告/测试 → 这里红（`KINDS` 与 `docs/design/TRACE-SCHEMA.md` 同集合）。
2. **降级**：目录建不出来 / 路径是文件 / 队列满 / 线程异常 → `event()`
   **不抛异常**、不 print、不阻塞；状态落在 `status()` 里可查。
3. **关联键**：`record_id` 必须与 `engine/persist.record_key` 同口径（同一条
   账本记录在两个模块里算出的键必须逐字相同），否则 trace 与账本对不上。
4. **零行为变更**：`OPS_TRACE=1` 与 `=0` 两种情况下，`loop.py` 的 stdout /
   `--json` 契约行 / 退出码必须**逐字节相同**（用合成卡跑真实 cmd_run）。

不跑 GPU、不碰真实卡：所有 fixture 写 `tmp_path`。
"""
import importlib.util
import io
import json
import os
import sys
import threading
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
TRACE_PY = ENGINE / "trace.py"
SCHEMA_DOC = REPO / "docs" / "design" / "TRACE-SCHEMA.md"
LOOP_PY = ENGINE / "loop.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load("_trace_under_test", TRACE_PY)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    """每个用例一个干净单例 + 独立 trace 目录（不写真实 attempt/仓库）。"""
    T.reset()
    monkeypatch.setenv("OPS_TRACE", "1")
    monkeypatch.setenv("OPS_TRACE_DIR", str(tmp_path / "trace"))
    monkeypatch.delenv("OPS_TRACE_ATTEMPT", raising=False)
    monkeypatch.delenv("OPS_TRACE_SYNC", raising=False)
    yield
    T.reset()


def _events(path):
    p = Path(path)
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()]


# ─────────────────────────────────────────────── 1. schema 冻结

def test_kind_set_is_frozen_and_documented():
    """10 类事件：集合冻结，且设计文档里逐类写到了。"""
    assert len(T.KINDS) == 10, "事件类型数变了：%s" % (T.KINDS,)
    assert len(set(T.KINDS)) == 10
    assert set(T.PAYLOAD_FIELDS) == set(T.KINDS), (
        "每类事件都必须声明载荷必填键：%s"
        % (set(T.KINDS) - set(T.PAYLOAD_FIELDS)))
    assert SCHEMA_DOC.is_file(), "缺设计文档：%s" % SCHEMA_DOC
    doc = SCHEMA_DOC.read_text(encoding="utf-8")
    for kind in T.KINDS:
        assert ("`%s`" % kind) in doc or (" %s " % kind) in doc, (
            "设计文档没写事件类型 %s（文档与代码不许漂）" % kind)


def test_common_fields_present_on_every_event():
    """公共字段：每类事件都带 schema/ts/seq/pid/kind/trace_id/attempt/arm/task/round_ts。"""
    for kind in T.KINDS:
        T.event(kind, **{k: "x" for k in T.PAYLOAD_FIELDS[kind]})
    T.flush()
    evs = _events(T.writer().path)
    assert len(evs) == len(T.KINDS), "事件没写全：%d/%d" % (len(evs), len(T.KINDS))
    for ev in evs:
        for k in T.COMMON_FIELDS:
            assert k in ev, "%s 事件缺公共字段 %s" % (ev.get("kind"), k)
        assert ev["schema"] == T.SCHEMA
        assert isinstance(ev["seq"], int) and ev["seq"] >= 1
        assert ev["pid"] == os.getpid()


def test_validate_event_accepts_good_and_reports_bad():
    T.event("measure", shape=["pub-2048"], runs=[])
    T.flush()
    good, _ = _events(T.writer().path)[0], None
    assert T.validate_event(good) == []

    bad = {"schema": T.SCHEMA, "ts": "t", "seq": 1, "pid": 1,
           "kind": "nope", "trace_id": "x", "attempt": "a", "arm": "C",
           "task": "t", "round_ts": "t"}
    probs = T.validate_event(bad)
    assert any("未知事件类型" in p for p in probs), probs

    missing = dict(good)
    missing.pop("gate_reject") if "gate_reject" in missing else None
    del missing["seq"]
    probs2 = T.validate_event(missing)
    assert any("seq" in p for p in probs2), probs2

    # 载荷必填键缺失
    partial = {k: good[k] for k in T.COMMON_FIELDS}
    partial["kind"] = "gate_reject"
    probs3 = T.validate_event(partial)
    assert any("rule_id" in p for p in probs3), probs3


def test_seq_is_monotonic_across_writers_in_same_file(tmp_path):
    """两个 writer 先后写同一个文件：seq 必须接着涨（不是各自从 1 起）。"""
    p = tmp_path / "trace" / "events.jsonl"
    w1 = T.TraceWriter(p, sync=True)
    w1.emit("run_start", cmd="run")
    w1.close()
    w2 = T.TraceWriter(p, sync=True)
    w2.emit("run_end", rc=0)
    w2.close()
    evs = _events(p)
    assert [e["seq"] for e in evs] == [1, 2], evs
    assert [e["kind"] for e in evs] == ["run_start", "run_end"]


# ─────────────────────────────────────── 2. 开关与降级（不许冒泡）

def test_env_off_disables_and_writes_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("OPS_TRACE", "0")
    w = T.writer()
    assert w.enabled is False
    w.emit("run_start", cmd="run")
    T.flush()
    assert not (tmp_path / "trace" / "events.jsonl").exists()


def test_pytest_auto_off_unless_forced(monkeypatch, tmp_path):
    """pytest 下默认关（测试不许往真实 attempt 写）；显式 =1 强制开。"""
    monkeypatch.delenv("OPS_TRACE", raising=False)
    T.reset()
    ok, why = T._enabled()
    assert ok is False and why == "pytest-auto-off", (ok, why)
    monkeypatch.setenv("OPS_TRACE", "1")
    ok2, why2 = T._enabled()
    assert ok2 is True, why2


def test_no_attempt_context_silently_disables(monkeypatch, tmp_path):
    """cwd 不在 attempt 里 → 静默关闭，**不往仓库里丢 trace/ 目录**。"""
    monkeypatch.delenv("OPS_TRACE_DIR", raising=False)
    monkeypatch.delenv("OPS_TRACE_ATTEMPT", raising=False)
    plain = tmp_path / "not-an-attempt"
    plain.mkdir()
    w = T.TraceWriter(cwd=str(plain))
    assert w.enabled is False
    assert w.reason == "no-attempt-context"
    w.emit("run_start", cmd="run")          # 不抛
    assert not (plain / "trace").exists(), "关掉时不许创建目录"


def test_unwritable_target_degrades_without_raising(tmp_path):
    """落盘目标建不出来（父路径是文件）→ enabled=False，event() 仍不抛。"""
    blocker = tmp_path / "blocker"
    blocker.write_text("not a dir", encoding="utf-8")
    w = T.TraceWriter(blocker / "trace" / "events.jsonl", sync=True)
    assert w.enabled is False
    assert w.broken, "降级原因必须可查（不许静默）"
    for _ in range(5):
        w.emit("run_start", cmd="run")      # 反复调，也不许抛
    assert w.written == 0


def test_event_never_blocks_when_queue_is_full(monkeypatch, tmp_path):
    """队列满 → 丢事件计数，不等待、不抛（trace 不许卡主流程）。"""
    monkeypatch.setenv("OPS_TRACE_SYNC", "0")
    w = T.TraceWriter(tmp_path / "trace" / "events.jsonl", sync=False)
    assert w.enabled and w._q is not None
    # 把队列塞爆：远超 QUEUE_MAX 的事件，只要不抛/不挂就算过
    for i in range(T.QUEUE_MAX + 200):
        w.emit("measure", shape=["s%d" % i])
    w.close()
    assert w.dropped >= 0
    evs = _events(w.path)
    assert len(evs) <= T.QUEUE_MAX + 200


def test_broken_thread_keeps_event_silent(tmp_path):
    """写盘路径在运行中失效（文件被换成目录）→ event 静默，不抛。"""
    p = tmp_path / "trace" / "events.jsonl"
    w = T.TraceWriter(p, sync=True)
    assert w.enabled
    w.emit("run_start", cmd="run")
    p.unlink()
    p.mkdir()                               # open("a") 会失败
    w.emit("run_end", rc=0)                 # 不抛
    assert w.broken, "写失败必须留痕（broken）"


def test_status_is_readonly_and_self_describing():
    st = T.status()
    assert st["instantiated"] is False, "status 不许顺手建 writer"
    assert "enabled" in st and "reason" in st
    T.event("run_start", cmd="run")
    st2 = T.status()
    assert st2["instantiated"] is True and st2["enabled"] is True
    assert st2["path"] and st2["path"].endswith("events.jsonl")


def test_disabled_writer_reason_reported():
    T.reset()
    w = T.writer()
    assert w.enabled is True
    st = T.status()
    assert st["reason"] in ("env", "default", "OPS_TRACE_DIR", "pytest-auto-off")


# ─────────────────────────────────── 3. attempt 根解析与关联键

def _mk_attempt(root: Path, name="attempt-70"):
    d = root / name
    (d / "skill" / "Plugins" / "ops" / "skills" / "op-x").mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps(
        {"attempt": name, "arm": "C", "task": "op-x-l1"}), encoding="utf-8")
    return d


def test_find_attempt_root_from_nested_card_dir(tmp_path):
    """真臂 cwd 常在 `<attempt>/skill/Plugins/.../skills/<card>`，也要能找到根。"""
    att = _mk_attempt(tmp_path)
    nested = att / "skill" / "Plugins" / "ops" / "skills" / "op-x"
    assert T.find_attempt_root(str(nested)) == att.resolve()
    assert T.find_attempt_root(str(att)) == att.resolve()
    outside = tmp_path / "plain"
    outside.mkdir()
    assert T.find_attempt_root(str(outside)) is None


def test_writer_reads_attempt_metadata(monkeypatch, tmp_path):
    att = _mk_attempt(tmp_path)
    monkeypatch.delenv("OPS_TRACE_DIR", raising=False)
    w = T.TraceWriter(cwd=str(att / "skill"))
    assert w.enabled, w.broken
    assert w.path == att / "trace" / "events.jsonl"
    assert w.attempt == "attempt-70"
    assert w.arm == "C" and w.task == "op-x-l1"


def test_record_id_matches_persist_contract():
    """`trace.record_id` 与 `persist.record_key` 必须逐字同口径（trace↔账本对齐）。"""
    P = _load("_persist_io_under_test",
              REPO / "Plugins" / "ops" / "engine" / "persist" / "io.py")
    rec_with_sha = {"ts": "2026-12-06T07:00:31", "tag": "impl-kpack",
                    "code": {"impl_sha256": "abc123"}, "cand_ms": 0.1597}
    assert T.record_id(rec_with_sha) == P.record_key(rec_with_sha)
    rec_no_sha = {"ts": "2026-12-06T07:00:31", "tag": "impl-kpack",
                  "cand_ms": 0.1597}
    assert T.record_id(rec_no_sha) == P.record_key(rec_no_sha)
    assert T.record_id({}) == P.record_key({})


def test_tool_call_id_shape_and_uniqueness():
    a = T.tool_call_id("pmc_collect", 1)
    b = T.tool_call_id("pmc_collect", 2)
    assert a.startswith("tc-pmc_collect-p%d-" % os.getpid())
    assert a != b


def test_stdout_is_untouched_when_trace_on(tmp_path):
    """trace 开着时，埋点绝不往 stdout/stderr 写一个字节。"""
    buf, err = io.StringIO(), io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    try:
        sys.stdout, sys.stderr = buf, err
        T.event("run_start", cmd="run")
        T.event("gate_reject", rule_id="gate.x", message="m")
        T.flush()
        T.status()
    finally:
        sys.stdout, sys.stderr = old_out, old_err
    assert buf.getvalue() == "", "trace 污染了 stdout：%r" % buf.getvalue()
    assert err.getvalue() == "", "trace 污染了 stderr：%r" % err.getvalue()


# ────────────────────────────── 4. 零行为变更（真 cmd_run，合成卡）

_CARD_YAML = """\
bottleneck:
  bound: mixed
  derive_evidence: 'fixture'
directions:
  - {id: occupancy, statement: x, status: open, refutes: 0}
candidates: []
refuted: []
"""


def _run_cmd_run(tmp_path, monkeypatch, trace_value):
    """用合成卡跑真实 `loop.cmd_run`（会被队列门拒 → rc=2，便宜且确定）。"""
    card = tmp_path / "card"
    card.mkdir(exist_ok=True)
    (card / "candidates.yaml").write_text(_CARD_YAML, encoding="utf-8")
    (card / "bench").mkdir(exist_ok=True)
    (card / "bench" / "ab.py").write_text("# stub\n", encoding="utf-8")
    monkeypatch.setenv("OPS_TRACE", trace_value)
    monkeypatch.setenv("OPS_TRACE_DIR",
                       str(tmp_path / ("trace-%s" % trace_value)))
    loop = _load("_loop_trace_freeze_%s" % trace_value, LOOP_PY)
    loop.MEMORY_WRITE = False
    # trace 单例是**进程级**的（loop 模块重载不影响它）：不 reset 的话第一次
    # 用 =0 建出来的 disabled writer 会被第二次 =1 复用，造成假「没写」。
    _t = loop._trace()
    if _t is not None:
        _t.reset()
    # 清掉 loop 的模块级缓存，让新环境变量生效
    loop._TRACE = None
    ns = SimpleNamespace(card=card, tags=["ghost"], force=False, skv=None, s=None,
                         topk=None, nvalid=None, heads=None, rounds=3, tol=None,
                         primary_qscale=None, stress_mult=None, no_acc=True,
                         bench_std=None, deliver=None, report=None, e2e=None,
                         promote_to_card=None, base_impl=None, analysis=None,
                         gpu=None)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = loop.cmd_run(ns)
    return rc, buf.getvalue()


def test_cmd_run_output_identical_with_trace_on_off(tmp_path, monkeypatch):
    rc_off, out_off = _run_cmd_run(tmp_path, monkeypatch, "0")
    rc_on, out_on = _run_cmd_run(tmp_path, monkeypatch, "1")
    assert rc_on == rc_off == 2, (rc_on, rc_off)
    assert out_on == out_off, (
        "trace 开启改变了 cmd_run 的 stdout（硬约束：逐字节相同）\n"
        "--- off ---\n%s\n--- on ---\n%s" % (out_off, out_on))
    # 且 trace 确实写了（否则上面这条是空过）
    p = tmp_path / "trace-1" / "events.jsonl"
    assert p.is_file(), "OPS_TRACE=1 时没写 trace"
    kinds = [e["kind"] for e in _events(p)]
    assert kinds[0] == "run_start" and kinds[-1] == "run_end", kinds
    assert "gate_reject" in kinds, kinds


def test_reject_text_unchanged_with_trace(tmp_path, monkeypatch):
    """`_reject` 是 30+ 条拒绝的唯一出口：埋点后返回值必须逐字符不变。"""
    loop = _load("_loop_trace_reject", LOOP_PY)
    monkeypatch.setenv("OPS_TRACE", "0")
    off = loop._reject("gate.direction_budget", "拒绝跑：缺瓶颈")
    monkeypatch.setenv("OPS_TRACE", "1")
    T.reset()
    on = loop._reject("gate.direction_budget", "拒绝跑：缺瓶颈")
    assert off == on == "[gate.direction_budget] 拒绝跑：缺瓶颈"
    T.flush()
    evs = _events(T.writer().path)
    assert evs and evs[-1]["kind"] == "gate_reject"
    assert evs[-1]["rule_id"] == "gate.direction_budget"
    # threshold/how_to_satisfy 必须来自 plan/blocked.py 的单一真源
    BLOCKED = _load("_blocked_trace_test", ENGINE / "plan" / "blocked.py")
    spec = BLOCKED.RULES["gate.direction_budget"]
    assert evs[-1]["threshold"] == spec["threshold"]
    assert evs[-1]["how_to_satisfy"] == spec["how_to_satisfy"]


def test_instrumented_points_exist():
    """埋点数（防止有人把埋点删了却没删测试）：engine 侧 6 处 + MCP 1 处。"""
    loop_src = LOOP_PY.read_text(encoding="utf-8")
    for needle in ('_trace_run_start(a)', '_trace_run_end(a, _trace_id',
                   '_trace_measure(a, ab)', '_tr("measure"', '_tr("persist"',
                   '_tr("gate_reject"'):
        assert needle in loop_src, "loop.py 缺埋点：%s" % needle
    plan_src = (ENGINE / "plan" / "decisions.py").read_text(encoding="utf-8")
    assert '_trace_plan_ctx(' in plan_src and '_trace_plan(' in plan_src
    ns_src = (ENGINE / "nextstep.py").read_text(encoding="utf-8")
    assert '_trace_task_plan(' in ns_src
    persist_src = (ENGINE / "persist" / "attempt.py").read_text(encoding="utf-8")
    assert '_trace_step(' in persist_src
    mcp_src = (REPO / "scripts" / "mcp_toolbox_server.py").read_text(encoding="utf-8")
    assert '_trace_tool(' in mcp_src and '"tool_call"' in mcp_src
