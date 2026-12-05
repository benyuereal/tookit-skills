# -*- coding: utf-8 -*-
"""P0-F 测试清理：把大量同质小用例（原先是独立 pytest item）合并成一个表驱动 item。

为什么需要它
------------
2026-12 的 `Plugins/ops/tests` + `Plugins/ops/hooks` 已经涨到 2198 个 collected item /
186 个文件（全量 8:40）。其中大量文件是「同一个函数/接口的字段矩阵 / 错误矩阵」：
每个用例都只有 2~5 行断言，彼此只差输入与期望值。它们在 CI 上的价值是**覆盖矩阵**，
而不是「失败后独立定位」——真正的定位信息是 case 名，不是 pytest 的 item 名。

本模块把这些同质用例收进一个 pytest item 里顺序执行（等价 `pytest.mark.parametrize`
的表驱动形态，只是把表放在函数体外的常量里），保留：

- 每一条断言、每一个用例体（不做任何改写，只改名 `test_*` -> `_case_*`）；
- 失败时逐条报出 case 名 + 完整 traceback；一条失败不影响后面的 case 继续跑；
- 跳过语义（unittest.SkipTest / setUp 里 skip）与原来一致，若不是全跳过则聚合 item
  仍算 pass；
- 每个 unittest 用例用**全新实例** + setUp/tearDown/doCleanups，和 unittest 原语义一致；
- 可用环境变量 `CASES` 按 case 名子串过滤，例如：
  `CASES=overflow pytest Plugins/ops/tests/test_robustness.py -q`

为什么不是 pytest.mark.parametrize
---------------------------------
parametrize 每个参数仍会生成独立 item，**不减少 collected 数**。要真正减量只能把表显式
写在用例体里循环。细节与取舍见 docs/design/TEST-CLEANUP.md。

维护约定
--------
- 新增同质用例：加到对应文件的 `_case_*`（或直接写成普通 test，两者都行）；
- 不要把「依赖 pytest fixture 参数」的函数改名：fixture 注入无法在循环里复现；
- 不要把带 marker/skipif 装饰器的用例改名：聚合后装饰器不再生效（会变成静默全跑）。
"""

import os
import traceback
import unittest

_CASE_PREFIX = "_case_"


def _selected(name):
    """CASES=a,b 时只跑名字含 a 或 b 的 case；未设置则全跑。"""
    flt = os.environ.get("CASES", "").strip()
    if not flt:
        return True
    return any(part and part in name for part in flt.split(","))


def _case_names(klass, *, alphabetical=False):
    """收集类（含基类）里的全部 _case_* 名字。

    alphabetical=True 用于 unittest.TestCase：pytest/unittest 按方法名**字母序**
    执行（`dir()` 顺序），聚合后必须复刻该顺序，否则依赖类级状态的用例会变序。
    普通 pytest class 按**定义顺序**执行，保持 dict 顺序即可。
    """
    names = []
    for base in reversed(klass.__mro__):
        for key in base.__dict__:
            if key.startswith(_CASE_PREFIX) and key not in names:
                names.append(key)
    if alphabetical:
        names.sort()
    return names


def _fail_report(failures, total):
    body = "\n".join(failures)
    raise AssertionError(
        "%d/%d case(s) failed:\n%s\n"
        "只跑单条：CASES=<case 名子串> pytest <本文件> -q" % (len(failures), total, body)
    )


def run_unittest_cases(owner):
    """在 unittest.TestCase 子类里执行本类全部 `_case_*` 方法（每个用例独立实例）。"""
    klass = type(owner)
    names = [n for n in _case_names(klass, alphabetical=True) if _selected(n)]
    failures, skipped, ran = [], [], 0
    for name in names:
        try:
            # 与原 unittest 语义一致：每个 test 方法拿一个新实例。
            inst = klass()
            try:
                inst.setUp()
                try:
                    getattr(inst, name)()
                finally:
                    inst.tearDown()
            finally:
                inst.doCleanups()
            ran += 1
        except unittest.SkipTest as exc:
            skipped.append("%s: %s" % (name, exc))
        except Exception:
            failures.append("--- %s ---\n%s" % (name, traceback.format_exc()))
    if failures:
        _fail_report(failures, len(names))
    if ran == 0 and skipped:
        raise unittest.SkipTest("all %d case(s) skipped: %s" % (len(skipped), "; ".join(skipped)))


def run_class_cases(owner):
    """普通 pytest class（非 TestCase）里执行本类全部 `_case_*` 方法。"""
    klass = type(owner)
    names = [n for n in _case_names(klass) if _selected(n)]
    failures = []
    for name in names:
        try:
            getattr(owner, name)()
        except Exception:
            failures.append("--- %s ---\n%s" % (name, traceback.format_exc()))
    if failures:
        _fail_report(failures, len(names))


def run_function_cases(cases):
    """执行模块级 `_case_*` 函数（无 fixture 参数），cases=[(name, callable), ...]。"""
    picked = [(n, f) for (n, f) in cases if _selected(n)]
    failures = []
    for name, func in picked:
        try:
            func()
        except Exception:
            failures.append("--- %s ---\n%s" % (name, traceback.format_exc()))
    if failures:
        _fail_report(failures, len(picked))
