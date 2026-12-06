import os
import traceback
import unittest

_CASE_PREFIX = "_case_"

def _selected(name):
    flt = os.environ.get("CASES", "").strip()
    if not flt:
        return True
    return any(part and part in name for part in flt.split(","))

def _case_names(klass, *, alphabetical=False):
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
    klass = type(owner)
    names = [n for n in _case_names(klass, alphabetical=True) if _selected(n)]
    failures, skipped, ran = [], [], 0
    for name in names:
        try:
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
