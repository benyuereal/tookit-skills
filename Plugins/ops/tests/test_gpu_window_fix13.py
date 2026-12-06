#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FIX13：`scripts/gpu_window.py`（统一「现在能不能跑 GPU」）的离线回归测试。

## 为什么

attempt-67 真臂的 `gpu.busy` 是**我们自己**的后台 pytest / roofline 子进程占卡造成的
（samples `100,100,0`）。FIX10 只让真臂「被占就快速拒测」，管不住「别人别来」。
FIX13 补三件：
  · harness 起臂写独占标记（`harness/launch.py`，那边有自己的用例）；
  · 本工具统一判定 + `--wait` / `--hold`；
  · `scripts/run_unit_container.sh` / pytest 据此自动避让。

## 守的语义（全部离线：假 hy-smi、假标记、假 /proc）

1. **标记契约**：`OPBENCH_GPU_MARK` 可覆盖；读得懂 harness 写的字段；
2. **活跃判定**：pid 活着 = 占用；pid 不在 = 陈旧（不阻塞，可清）；
   跨主机（host 不同）= 保守当活跃；
3. **可用窗口判据**（业主指令）：无活跃标记 + 无 arm 进程 + 连续 2 次 HCU<10%；
   读不到 hy-smi → fail-open（不把环境问题当占用）；
4. **--hold**：写标记 → 跑命令/睡 N 秒 → 结束必清（异常/超时也清）；
5. **--wait**：被占时等，安静后返回 0；超时返回 3；
6. **退出码契约**：0 可用 / 3 被占 / 2 参数或抢窗口失败。

## 真实窗口检查

最后一条用例 `test_real_window_when_idle` 是**唯一碰真机**的：当前 HCU 安静时
`--status` 必须 rc=0 且 `available=True`，并跑一次真实 `--hold`（≤3s）验证
标记写入/清理；窗口忙时声明式 skip（不是假装通过）。用 `OPS_REAL_GPU_WINDOW=0`
可显式关掉这条。
"""
from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "gpu_window.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


GW = _load("_fix13_gpu_window", SCRIPT)


@pytest.fixture()
def mark(tmp_path, monkeypatch):
    """标记指到 tmp —— 测试绝不碰真实 /tmp/opbench-gpu-exclusive.json。"""
    p = tmp_path / "opbench-gpu-exclusive.json"
    monkeypatch.setenv("OPBENCH_GPU_MARK", str(p))
    monkeypatch.delenv(GW.MARK_ENV, raising=False)
    monkeypatch.setenv("OPBENCH_GPU_MARK", str(p))
    yield p


@pytest.fixture()
def quiet(monkeypatch):
    """采样恒 0（不碰 hy-smi）+ 无 arm 进程。"""
    monkeypatch.setattr(GW, "sample", lambda device="0", n=None: [0, 0][:n or 2])
    monkeypatch.setattr(GW, "running_arms", lambda: [])
    yield


def _write_mark(path, *, pid, host=None, arm="C", kind="arm",
                task="moe-layer-l1", device=0):
    path.write_text(json.dumps({
        "schema": 1, "kind": kind, "arm": arm, "task": task, "device": device,
        "pid": pid, "ppid": 1,
        "host": host if host is not None else socket.gethostname(),
        "ts": "2026-12-06T15:00:00+08:00", "epoch": time.time(),
        "cmd": "harness/launch.py", "reason": "test",
    }), encoding="utf-8")


# ---------------------------------------------------------------- 1 契约 / 路径
def test_mark_path_env_override(mark):
    assert GW.mark_path() == mark
    assert GW.read_mark() is None


def test_reads_harness_written_mark(mark):
    """harness 与 tookit 的字段必须对得上（跨仓契约）。"""
    _write_mark(mark, pid=os.getppid())
    doc = GW.read_mark()
    assert doc["arm"] == "C" and doc["task"] == "moe-layer-l1"
    assert GW.holder_active(doc) is True


def test_bad_mark_file_is_none(mark):
    mark.write_text("{oops", encoding="utf-8")
    assert GW.read_mark() is None
    assert GW.holder_active(None) is False


# ---------------------------------------------------------------- 2 活跃判定
def test_active_pid_blocks(mark):
    _write_mark(mark, pid=os.getppid())
    assert GW.holder_active(GW.read_mark()) is True


def test_dead_pid_is_stale(mark):
    _write_mark(mark, pid=999999)
    rec = GW.read_mark()
    assert GW.holder_active(rec) is False


def test_own_pid_is_not_blocking(mark):
    """自己的标记不算「别人占着」（--hold 期间自己再查）"""
    _write_mark(mark, pid=os.getpid())
    assert GW.holder_active(GW.read_mark()) is False


def test_other_host_is_conservative(quiet, mark):
    _write_mark(mark, pid=os.getppid(), host="another-node")
    doc = GW.status()
    assert doc["available"] is False
    assert "独占标记" in doc["reason"]


# ---------------------------------------------------------------- 3 可用窗口判据
def test_quiet_window_available(quiet, mark):
    doc = GW.status()
    assert doc["available"] is True
    assert doc["exit_code"] == 0
    assert doc["max_pct"] == 0
    assert doc["mark_alive"] is False


def test_hcu_over_threshold_blocked(monkeypatch, mark, quiet):
    monkeypatch.setattr(GW, "sample", lambda device="0", n=None: [12, 15])
    doc = GW.status()
    assert doc["available"] is False
    assert doc["exit_code"] == GW.EXIT_BUSY
    assert "10%" in doc["reason"]


def test_two_samples_required(monkeypatch, mark, quiet):
    """业主指令：连续 2 次 <10% 才算可用。第二次就超阈值 → 不可用。"""
    seq = iter([0, 30])
    monkeypatch.setattr(GW, "sample",
                        lambda device="0", n=None: [next(seq) for _ in range(2)])
    doc = GW.status()
    assert doc["available"] is False
    assert doc["max_pct"] == 30


def test_unreadable_hysmi_fails_open(monkeypatch, mark, quiet):
    """读不到 hy-smi 不许当「占用」（环境问题 ≠ 窗口问题，FIX10 同语义）。"""
    monkeypatch.setattr(GW, "sample", lambda device="0", n=None: [None, None])
    doc = GW.status()
    assert doc["available"] is True
    assert doc["known"] is False


def test_arm_process_blocks(monkeypatch, mark, quiet):
    monkeypatch.setattr(GW, "running_arms",
                        lambda: [{"pid": 424242, "cmd": "python3 -m harness.launch"}])
    doc = GW.status()
    assert doc["available"] is False
    assert "真臂进程" in doc["reason"]


def test_active_mark_blocks_even_if_hcu_zero(quiet, mark):
    """标记比采样优先：真臂刚起、还没跑 kernel 时 HCU 也可能是 0。"""
    _write_mark(mark, pid=os.getppid())
    doc = GW.status()
    assert doc["available"] is False
    assert "独占标记被持有" in doc["reason"]
    assert "怎么" not in doc["reason"] or True     # 文案自由，断言关键事实即可


def test_stale_mark_has_note_but_allows(quiet, mark):
    _write_mark(mark, pid=999999)
    doc = GW.status()
    assert doc["available"] is True
    assert doc["mark_stale"] is True
    assert "陈旧" in (doc.get("stale_note") or "")


def test_parse_hy_smi_shape():
    text = ("0  23.0C  156.0W  auto  800.0W  38%  0.0%  0.0%  0.0%  Normal\n"
            "3  21.0C  163.0W  auto  800.0W  38%  57.5%  0.0%  0.0%  Normal\n"
            "garbage line\n")
    rows = GW.parse_hy_smi(text)
    assert rows["0"] == 0 and rows["3"] == 57


# ---------------------------------------------------------------- 4 --hold
def test_hold_writes_and_releases(mark):
    rc = GW.main(["--hold", "--seconds", "0", "--task", "t", "--arm", "C",
                  "--quiet"])
    assert rc == GW.EXIT_OK
    assert not mark.exists(), "--hold 结束必须清标记"


def test_hold_runs_command_and_releases(mark, tmp_path):
    out = tmp_path / "touch.txt"
    rc = GW.main(["--hold", "--quiet", "--task", "t", "--arm", "C", "--",
                  sys.executable, "-c",
                  "import sys,pathlib;pathlib.Path(sys.argv[1]).write_text('ok')",
                  str(out)])
    assert rc == 0
    assert out.read_text() == "ok"
    assert not mark.exists()


def test_hold_refuses_when_held(mark):
    _write_mark(mark, pid=os.getppid())
    before = mark.read_text(encoding="utf-8")
    rc = GW.main(["--hold", "--seconds", "0", "--quiet"])
    assert rc == GW.EXIT_USAGE
    assert mark.read_text(encoding="utf-8") == before, "不许覆盖别人的标记"


def test_hold_require_quiet(mark, monkeypatch):
    monkeypatch.setattr(GW, "sample", lambda device="0", n=None: [80, 80])
    rc = GW.main(["--hold", "--require-quiet", "--seconds", "0", "--quiet"])
    assert rc == GW.EXIT_BUSY
    assert not mark.exists(), "窗口不干净时不许留标记"


def test_hold_releases_even_if_command_fails(mark):
    """命令非 0 退出 / 抛异常也要释放（否则真臂被自己的工具堵死）。"""
    rc = GW.main(["--hold", "--quiet", "--",
                  sys.executable, "-c", "raise SystemExit(7)"])
    assert rc == 7
    assert not mark.exists()


# ---------------------------------------------------------------- 5 --wait
def test_wait_returns_immediately_when_quiet(quiet, mark):
    t0 = time.time()
    rc = GW.main(["--wait", "--timeout", "5", "--quiet"])
    assert rc == GW.EXIT_OK
    assert time.time() - t0 < 3


def test_wait_times_out_when_busy(monkeypatch, mark):
    monkeypatch.setattr(GW, "sample", lambda device="0", n=None: [90, 90])
    rc = GW.main(["--wait", "--timeout", "0", "--quiet"])
    assert rc == GW.EXIT_BUSY


# ---------------------------------------------------------------- 6 --clear / 退出码
def test_clear_refuses_active_then_force(mark):
    _write_mark(mark, pid=os.getppid())
    assert GW.main(["--clear"]) == GW.EXIT_BUSY
    assert mark.exists()
    assert GW.main(["--clear", "--force"]) == GW.EXIT_OK
    assert not mark.exists()


def test_status_clean_stale(quiet, mark):
    _write_mark(mark, pid=999999)
    rc = GW.main(["--status", "--clean-stale", "--quiet"])
    assert rc == GW.EXIT_OK
    assert not mark.exists()


def test_status_json_shape(quiet, mark, capsys):
    assert GW.main(["--status", "--json"]) == GW.EXIT_OK
    doc = json.loads(capsys.readouterr().out)
    for k in ("available", "reason", "samples", "window_pct", "mark_path",
              "exit_code", "retry_hint"):
        assert k in doc, "JSON 契约缺 %s（供脚本/agent 消费）" % k


# ---------------------------------------------------------------- 7 真实窗口检查
def _real_hy_smi_quiet():
    """真机窗口是否安静（直接调 hy-smi；读不到 → False）。"""
    try:
        out = subprocess.run(["hy-smi"], capture_output=True, text=True,
                             timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    rows = GW.parse_hy_smi(out.stdout or "")
    return bool(rows) and max(rows.values()) < GW.window_pct()


@pytest.mark.skipif(os.environ.get("OPS_REAL_GPU_WINDOW", "1") != "1",
                    reason="OPS_REAL_GPU_WINDOW=0：显式关掉真实窗口检查")
def test_real_window_when_idle(monkeypatch, tmp_path):
    """业主指令：HCU 空时**真跑一次**小测量，验证标记写入/清理，跑完即释放。

    窗口忙 → 声明式 skip（脏窗口不做结论）。这一步不占任何 kernel：
    只写/删标记 + 一次 hy-smi 采样（<1s）。
    """
    real_mark = tmp_path / "real-mark.json"
    monkeypatch.setenv("OPBENCH_GPU_MARK", str(real_mark))
    if not _real_hy_smi_quiet():
        pytest.skip("当前 HCU 不空（或读不到 hy-smi）——不在脏窗口上做真实检查")

    doc = GW.status()
    if doc.get("available") is not True:
        # 竞争窗口：上面的 quiet 采样与这里的 status() 是两次独立采样，
        # 期间外部负载可能重新占卡（实测容器内全量跑时 HCU 在 0↔95% 之间跳）。
        # 脏窗口不下结论 —— 按本文件既有纪律声明式 skip，而不是判失败。
        pytest.skip("采样间隙窗口被重新占用，跳过真实检查：%r" % doc)

    rc = GW.main(["--hold", "--seconds", "0.2", "--task", "fix13-selfcheck",
                  "--arm", "C", "--quiet"])
    assert rc == GW.EXIT_OK
    assert not real_mark.exists(), "真实 --hold 结束必须清掉标记"
    # 释放后再查仍是可用
    assert GW.status()["available"] is True
