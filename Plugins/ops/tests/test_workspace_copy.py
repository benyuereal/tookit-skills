#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""workspace 拷贝不许带回运行态（递归嵌套回归测试，2026-12-04）。

## 守什么

`.artifacts/driver/<run>/workspace/` 是**整仓副本**。如果拷贝时把 `.artifacts`
带进去，下一次 driver 就会在工作区里再生成 `.artifacts`，再被下一次拷贝继承 ——
指数增长。

**实测后果**：`.artifacts/driver/` 涨到 **4.9GB**（仓库总体积 5.0G），
含 **105 个 workspace 副本、最深 26 层**，单目录 1.4GB。清理一次释放 4.8GB。

所以三层防线都要有测试：
  ① `WS_COPY_IGNORE` 必须含那 5 个条目（少一个就漏一类）
  ② `ws_copy_ignore()` 必须**真的**把它们排除掉（不能只写在常量里）
  ③ `assert_clean_workspace()` 必须能检出脏工作区（失效能第一时间炸）
"""
import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


orch = _load("_orch_ws_copy", ENGINE / "orchestrator.py")


# ---------------------------------------------------------------- ① 常量

def test_ws_copy_ignore_covers_all_runtime_dirs():
    """5 个必须排除的条目一个都不能少。"""
    required = {".git", ".artifacts", "runs", "__pycache__", ".pytest_cache"}
    missing = required - set(orch.WS_COPY_IGNORE)
    assert not missing, "WS_COPY_IGNORE 缺 %s —— 会漏掉一整类运行态" % sorted(missing)


# ---------------------------------------------------------------- ② 忽略器真的生效

def test_ws_copy_ignore_actually_excludes(tmp_path):
    """造一个含全部运行态条目的源目录，拷完逐一断言不存在。"""
    src = tmp_path / "src"
    for name in (".git", ".artifacts", "runs", "__pycache__", ".pytest_cache"):
        (src / name).mkdir(parents=True)
        (src / name / "dummy.txt").write_text("x", encoding="utf-8")
    # 正常内容要保留
    (src / "Plugins").mkdir()
    (src / "Plugins" / "keep.txt").write_text("keep", encoding="utf-8")

    dst = tmp_path / "dst"
    shutil.copytree(src, dst, ignore=orch.ws_copy_ignore())

    for name in orch.WS_COPY_IGNORE:
        assert not (dst / name).exists(), (
            "拷贝把 %r 带进工作区了 —— 这正是 4.9GB 递归嵌套的起点" % name)
    assert (dst / "Plugins" / "keep.txt").is_file(), "正常内容被误排除了"


# ---------------------------------------------------------------- ③ 断言函数

def test_assert_clean_workspace_detects_artifacts(tmp_path):
    ws = tmp_path / "ws"
    (ws / ".artifacts").mkdir(parents=True)
    bad = orch.assert_clean_workspace(ws)
    assert any(".artifacts" in b for b in bad), bad


def test_assert_clean_workspace_detects_git(tmp_path):
    ws = tmp_path / "ws"
    (ws / ".git").mkdir(parents=True)
    bad = orch.assert_clean_workspace(ws)
    assert any(".git" in b for b in bad), bad


def test_assert_clean_workspace_detects_runs(tmp_path):
    ws = tmp_path / "ws"
    (ws / "runs").mkdir(parents=True)
    bad = orch.assert_clean_workspace(ws)
    assert any("runs" in b for b in bad), bad


def test_assert_clean_workspace_detects_nested_workspace(tmp_path):
    """嵌套工作区（workspace/ 里又含 .artifacts）= 已经在放大的证据。"""
    ws = tmp_path / "ws"
    nested = ws / "workspace"
    (nested / ".artifacts").mkdir(parents=True)
    bad = orch.assert_clean_workspace(ws)
    assert any("嵌套工作区" in b for b in bad), bad


def test_assert_clean_workspace_passes_clean(tmp_path):
    ws = tmp_path / "ws"
    (ws / "Plugins" / "ops").mkdir(parents=True)
    (ws / "README.md").write_text("x", encoding="utf-8")
    assert orch.assert_clean_workspace(ws) == []


def test_assert_clean_workspace_tolerates_missing_path(tmp_path):
    """路径不存在不算脏（否则新建流程会被误判）。"""
    assert orch.assert_clean_workspace(tmp_path / "not-exist") == []

# ---------------------------------------------------------------- ④ 源目录判别

def test_is_workspace_copy_detects_copy(tmp_path):
    """无 .git 有 .artifacts = 工作区副本（copytree 排除了 .git，driver 留下了 .artifacts）。"""
    ws = tmp_path / "copy"
    (ws / ".artifacts").mkdir(parents=True)
    assert orch.is_workspace_copy(ws) is True


def test_is_workspace_copy_false_for_real_repo(tmp_path):
    real = tmp_path / "repo"
    (real / ".git").mkdir(parents=True)
    (real / ".artifacts").mkdir(parents=True)
    assert orch.is_workspace_copy(real) is False, "真仓库有 .git，不算副本"


def test_is_workspace_copy_false_for_fresh_dir(tmp_path):
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    assert orch.is_workspace_copy(fresh) is False


def test_real_repo_root_is_not_workspace_copy():
    """本仓库根不能被判成副本，否则 --init-workspace 会全废。"""
    assert orch.is_workspace_copy(REPO) is False
