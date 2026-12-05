#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""卡内脚本的「仓库根探测」必须抗不可读祖先 —— 否则整轮实验静默归零。

## 真事故（真臂 attempt-10，2026-12-05）

agent 把卡复制进 cwd 后跑 `loop.py run`，卡内的 `bench/ab.py` 会从卡目录往上
找 `<repo>/scripts/opverify.py`：

    _root = next((q for q in CARD.parents if (q / "scripts" / "opverify.py").is_file()), None)

臂工作目录在 `/workspace/claude-session/runs/...` 深处，这一路要走到 `/workspace`；
而 `/workspace/scripts` 对臂用户不可搜索 → **pathlib 的 `is_file()` 只吞
ENOENT/ENOTDIR/EBADF/ELOOP，不吞 EACCES** → 裸 `PermissionError`，
A/B 失败、0 条记录、25 分钟 / $4 归零，报错完全看不出「你把卡放错位置了」。

## 修法

改用 `os.path.isfile()`（它吞**全部** OSError）→ 继续往上走，走完仍无根就落回
原有的明确报错：「卡必须在仓库树内……把卡放到 `<repo>/Plugins/ops/skills/` 下再跑」。

## 本文件守什么

静态判据（运行时复现要非 root + 不可读祖先目录，CI 里不稳定）：
**所有「往上找 opverify.py」的地方都不许再用 `Path.is_file()`**。
覆盖：卡内 `bench/{ab,acc_probe}.py`、`_common.py`、engine 模板、bootstrap 生成器。
"""
from pathlib import Path

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"

#: 会出现「往上找 opverify.py」的文件族。
TARGETS = sorted(
    list((OPS / "skills").glob("*/bench/ab.py"))
    + list((OPS / "skills").glob("*/bench/acc_probe.py"))
    + list((OPS / "skills").glob("*/_common.py"))
    + list((OPS / "engine" / "templates").glob("*.py"))
    + [REPO / "scripts" / "op_bootstrap.py"]
)


def _code_lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def _case_test_no_pathlib_is_file_on_repo_root_probe():
    bad = []
    for p in TARGETS:
        if not p.is_file():
            continue
        for i, ln in enumerate(_code_lines(p), 1):
            if "opverify.py" not in ln:
                continue
            if ".is_file()" in ln:
                bad.append("%s:%d  %s" % (p.relative_to(REPO), i, ln.strip()[:100]))
    assert bad == [], (
        "根探测又用回了 Path.is_file()：祖先目录不可读时会抛裸 PermissionError，"
        "把「卡放错位置」放大成整轮归零（真臂 attempt-10 实测）。\n修法：改用 "
        "os.path.isfile(os.path.join(...))。\n  " + "\n  ".join(bad))


def _case_test_root_probe_uses_os_path_isfile():
    """正面要求：这些地方必须真的用 `os.path.isfile(`。"""
    missing = []
    for p in TARGETS:
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        if "opverify.py" not in txt:
            continue
        if "os.path.isfile(" not in txt:
            missing.append(str(p.relative_to(REPO)))
    assert missing == [], "根探测没有走 os.path.isfile：%r" % missing


def _case_test_templates_and_generator_are_covered():
    """别把模板/生成器漏在守护之外（它们决定**新卡**是否会带 bug）。"""
    pairs = [OPS / "engine" / "templates" / "ab_generic.py",
             OPS / "engine" / "templates" / "acc_probe_generic.py",
             REPO / "scripts" / "op_bootstrap.py"]
    for p in pairs:
        assert p.is_file(), p
        txt = p.read_text(encoding="utf-8")
        assert "opverify.py" in txt
        assert "os.path.isfile(" in txt, ("生成路径必须带修好的写法：%s" % p)


def test_module_cases():
    run_function_cases([
        ("test_no_pathlib_is_file_on_repo_root_probe", _case_test_no_pathlib_is_file_on_repo_root_probe),
        ("test_root_probe_uses_os_path_isfile", _case_test_root_probe_uses_os_path_isfile),
        ("test_templates_and_generator_are_covered", _case_test_templates_and_generator_are_covered),
    ])
