#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""覆盖率守门自测：``scripts/coverage_check.py`` 的 rc 契约（T2）。

## 这个文件守什么

覆盖率守门本身也要能被守：如果 `coverage_check.py` 只会输出「全绿」，
或者拿错的 coverage json 也 rc=0，那 T2 的验收线就是纸做的。这里用**合成
coverage json**（不依赖真跑 15 分钟全量套件）钉死五件事：

1. 内置阈值表必须覆盖任务书点名的关键模块（引擎 7 文件 + pipeline/* + ops_gate），
   且阈值非负 —— 防止阈值表被删空/写错；
2. 低于阈值 → rc=1 且输出 RED（不能静默通过）；
3. 模块从 coverage json 里消失 → rc=1（「测不到」不等于「没回归」）；
   `--allow-missing` 只用于已评审的有意删除；
4. `--baseline` 对比：下降 > `--max-drop` → rc=1，未超限 → rc=0；
5. json/markdown 产物形状、非法输入 rc=2、绝对路径归一化。

合成数据只写 ``tmp_path``，不碰真实卡/仓库文件、不跑 GPU。
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "coverage_check.py"

# 任务书（task-114）点名的关键模块：阈值表必须至少覆盖这些。
REQUIRED_ENGINE = [
    "Plugins/ops/engine/loop.py",
    "Plugins/ops/engine/nextstep.py",
    "Plugins/ops/engine/persist.py",
    "Plugins/ops/engine/escalation.py",
    "Plugins/ops/engine/perf_targets.py",
    "Plugins/ops/engine/perf_evidence.py",
    "Plugins/ops/engine/deliverable.py",
]
REQUIRED_PIPELINE = [
    "Plugins/ops/pipeline/blackboard.py",
    "Plugins/ops/pipeline/compose.py",
    "Plugins/ops/pipeline/contracts.py",
    "Plugins/ops/pipeline/decision.py",
    "Plugins/ops/pipeline/executor.py",
    "Plugins/ops/pipeline/render.py",
    "Plugins/ops/pipeline/task_registry.py",
]
REQUIRED_HOOK = "Plugins/ops/hooks/ops_gate.py"


def _load_checker():
    """按路径加载 scripts/coverage_check.py（scripts 不是包）。"""
    assert SCRIPT.is_file(), "缺少守门脚本：%s" % SCRIPT
    spec = importlib.util.spec_from_file_location("coverage_check_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_cov(path: Path, files: dict[str, tuple[int, int]]) -> Path:
    """写 coverage json 形状的文件：files={路径: (covered, missing)}。"""
    doc = {"meta": {"format": 3, "version": "test", "branch_coverage": False},
           "files": {}, "totals": {}}
    for rel, (covered, missing) in files.items():
        executed = list(range(1, covered + 1))
        missing_lines = list(range(covered + 1, covered + missing + 1))
        stmts = covered + missing
        doc["files"][rel] = {
            "executed_lines": executed,
            "missing_lines": missing_lines,
            "excluded_lines": [],
            "summary": {
                "covered_lines": covered,
                "num_statements": stmts,
                "percent_covered": 100.0 * covered / stmts if stmts else 100.0,
            },
        }
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _write_thr(path: Path, modules: dict[str, float]) -> Path:
    path.write_text(json.dumps(modules), encoding="utf-8")
    return path


def _run(*args: str | Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), *[str(a) for a in args]],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=120,
    )


# ---------------------------------------------------------------------------
# 1) 阈值表形状：必须覆盖任务书点名的关键模块
# ---------------------------------------------------------------------------
def test_key_module_table_covers_required_modules():
    mod = _load_checker()
    have = set(mod.KEY_MODULES)
    for path in REQUIRED_ENGINE + REQUIRED_PIPELINE:
        assert path in have, "阈值表缺关键模块：%s（KEY_MODULES 被删了？）" % path
    assert REQUIRED_HOOK in have, "阈值表缺 %s" % REQUIRED_HOOK
    assert all(float(v) >= 0.0 for v in mod.KEY_MODULES.values()), "阈值不得为负"


def test_max_drop_default_is_two_points():
    mod = _load_checker()
    assert mod.MAX_DROP_PT == pytest.approx(2.0)


def test_emit_thresholds_matches_floor_minus_two_points(tmp_path):
    cov = _write_cov(tmp_path / "cov.json", {"Plugins/ops/engine/loop.py": (30, 10)})  # 75%
    r = _run("--emit-thresholds", cov)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "73.0" in r.stdout, "阈值应为 floor10(75-2)=73.0，实际输出：%s" % r.stdout
    assert "基线 75.00%" in r.stdout


# ---------------------------------------------------------------------------
# 2) 绿 / 红 / 缺失 / allow-missing
# ---------------------------------------------------------------------------
def test_green_when_above_threshold(tmp_path):
    cov = _write_cov(tmp_path / "cov.json", {"Plugins/ops/engine/loop.py": (90, 10)})
    thr = _write_thr(tmp_path / "thr.json", {"Plugins/ops/engine/loop.py": 80.0})
    r = _run("--coverage-json", cov, "--thresholds", thr)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "全绿" in r.stdout


def test_red_when_below_threshold(tmp_path):
    cov = _write_cov(tmp_path / "cov.json", {"Plugins/ops/engine/loop.py": (85, 15)})
    thr = _write_thr(tmp_path / "thr.json", {"Plugins/ops/engine/loop.py": 90.0})
    r = _run("--coverage-json", cov, "--thresholds", thr)
    assert r.returncode == 1, "低于阈值必须 rc=1，实际 rc=%d\n%s" % (r.returncode, r.stdout)
    assert "RED" in r.stdout and "85.00%" in r.stdout


def test_missing_module_is_red(tmp_path):
    cov = _write_cov(tmp_path / "cov.json", {"Plugins/ops/engine/loop.py": (90, 10)})
    thr = _write_thr(
        tmp_path / "thr.json",
        {"Plugins/ops/engine/loop.py": 80.0, "Plugins/ops/engine/nextstep.py": 50.0},
    )
    r = _run("--coverage-json", cov, "--thresholds", thr)
    assert r.returncode == 1
    assert "MISSING" in r.stdout
    assert "nextstep.py" in r.stdout


def test_allow_missing_only_with_flag(tmp_path):
    cov = _write_cov(tmp_path / "cov.json", {"Plugins/ops/engine/loop.py": (90, 10)})
    thr = _write_thr(
        tmp_path / "thr.json",
        {"Plugins/ops/engine/loop.py": 80.0, "Plugins/ops/engine/nextstep.py": 50.0},
    )
    r = _run("--coverage-json", cov, "--thresholds", thr, "--allow-missing")
    assert r.returncode == 0, r.stdout + r.stderr


# ---------------------------------------------------------------------------
# 3) --baseline 对比：下降 > max-drop 才红
# ---------------------------------------------------------------------------
def test_baseline_drop_over_limit_is_red(tmp_path):
    base = _write_cov(tmp_path / "base.json", {"Plugins/ops/engine/loop.py": (90, 10)})  # 90%
    cur = _write_cov(tmp_path / "cur.json", {"Plugins/ops/engine/loop.py": (87, 13)})   # 87%
    thr = _write_thr(tmp_path / "thr.json", {"Plugins/ops/engine/loop.py": 0.0})
    r = _run("--coverage-json", cur, "--baseline", base, "--thresholds", thr)
    assert r.returncode == 1, "下降 3pt > 2pt 必须红\n%s" % r.stdout
    assert "-3.00" in r.stdout


def test_baseline_small_drop_is_green(tmp_path):
    base = _write_cov(tmp_path / "base.json", {"Plugins/ops/engine/loop.py": (900, 100)})  # 90%
    cur = _write_cov(tmp_path / "cur.json", {"Plugins/ops/engine/loop.py": (885, 115)})   # 88.5%
    thr = _write_thr(tmp_path / "thr.json", {"Plugins/ops/engine/loop.py": 0.0})
    r = _run("--coverage-json", cur, "--baseline", base, "--thresholds", thr)
    assert r.returncode == 0, "下降 1.5pt ≤ 2pt 不该红\n%s" % r.stdout
    assert "全绿" in r.stdout


def test_baseline_missing_module_is_red(tmp_path):
    base = _write_cov(tmp_path / "base.json", {"Plugins/ops/engine/loop.py": (90, 10)})
    cur = _write_cov(tmp_path / "cur.json", {"Plugins/ops/engine/loop.py": (90, 10)})
    thr = _write_thr(
        tmp_path / "thr.json",
        {"Plugins/ops/engine/loop.py": 0.0, "Plugins/ops/engine/nextstep.py": 0.0},
    )
    r = _run("--coverage-json", cur, "--baseline", base, "--thresholds", thr)
    assert r.returncode == 1
    assert "基线 json 里没有该模块" in r.stdout


# ---------------------------------------------------------------------------
# 4) 产物形状 / 路径归一化 / 非法输入
# ---------------------------------------------------------------------------
def test_json_and_markdown_outputs(tmp_path):
    cov = _write_cov(tmp_path / "cov.json", {"Plugins/ops/engine/loop.py": (90, 10)})
    thr = _write_thr(tmp_path / "thr.json", {"Plugins/ops/engine/loop.py": 80.0})
    jout = tmp_path / "gate.json"
    mout = tmp_path / "gate.md"
    r = _run("--coverage-json", cov, "--thresholds", thr, "--json", jout, "--markdown", mout)
    assert r.returncode == 0, r.stdout + r.stderr
    payload = json.loads(jout.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["rows"][0]["module"] == "Plugins/ops/engine/loop.py"
    assert payload["rows"][0]["pct"] == pytest.approx(90.0)
    md = mout.read_text(encoding="utf-8")
    assert "loop.py" in md and "| 模块 |" in md


def test_absolute_paths_normalized(tmp_path):
    root = tmp_path / "repo"
    target = root / "Plugins/ops/engine/loop.py"
    target.parent.mkdir(parents=True)
    cov = _write_cov(tmp_path / "cov.json", {str(target): (90, 10)})
    thr = _write_thr(tmp_path / "thr.json", {"Plugins/ops/engine/loop.py": 80.0})
    r = _run("--coverage-json", cov, "--thresholds", thr, "--root", root)
    assert r.returncode == 0, "绝对路径应归一化成仓库相对路径\n%s" % r.stdout


def test_invalid_coverage_json_rc2(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    r = _run("--coverage-json", bad)
    assert r.returncode == 2


def test_missing_coverage_json_rc2(tmp_path):
    r = _run("--coverage-json", tmp_path / "nope.json")
    assert r.returncode == 2


def test_empty_threshold_table_rc2(tmp_path):
    cov = _write_cov(tmp_path / "cov.json", {"Plugins/ops/engine/loop.py": (90, 10)})
    thr = _write_thr(tmp_path / "thr.json", {})
    r = _run("--coverage-json", cov, "--thresholds", thr)
    assert r.returncode == 2
