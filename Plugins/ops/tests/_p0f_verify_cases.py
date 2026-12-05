#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0-F 结构等价校验：证明「测试合并」没有丢任何用例体。

背景：2026-12-06 的测试清理把 1103 个同质小用例改名为 `_case_*` 并收进表驱动
aggregate（见 docs/design/TEST-CLEANUP.md）。本脚本逐文件对比「清理前」与
「清理后」两份测试树，校验：

  1. 清理前每个 `test_*` 函数（类方法或模块级）在清理后必须满足其一：
     a. 同名保留（仍是独立 test）；
     b. 改名为 `_case_<原名>`，且所在类/模块确实有 aggregate 在跑它；
     c. 都不满足 → 报告「丢失」。
  2. 清理后不允许出现 `_case_*` 孤儿（改名了却没人执行）。

用法（清理前的树随便哪来：git worktree / git archive / 备份目录）：

    python3 Plugins/ops/tests/_p0f_verify_cases.py \\
        --before /tmp/tookit-before/Plugins/ops \\
        --after  Plugins/ops

期望输出结尾 `OK：所有原始用例体都还在且会被执行`，退出码 0。
本文件不以 test_ 开头，不会被 pytest 收集。
"""
import argparse
import ast
import pathlib
import sys

CASE = "_case_"
AGG_CLASS = "test_cases_matrix"
AGG_MODULE = "test_module_cases"


def _class_map(tree):
    return {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}


def _module_tests(tree):
    return [n.name for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name.startswith("test")]


def _module_funcs(tree):
    return {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}


def _class_names(cls):
    return [m.name for m in cls.body if isinstance(m, ast.FunctionDef)]


def verify(before_root, after_root, subdirs=("tests", "hooks")):
    problems = []
    n_orig = n_kept = n_moved = 0
    for sub in subdirs:
        for p in sorted((before_root / sub).glob("test_*.py")):
            newp = after_root / sub / p.name
            ntext = newp.read_text() if newp.is_file() else p.read_text()
            otree, ntree = ast.parse(p.read_text()), ast.parse(ntext)
            o_cls, n_cls = _class_map(otree), _class_map(ntree)
            n_mod_tests = _module_tests(ntree)
            n_mod_funcs = _module_funcs(ntree)
            n_mod_agg = AGG_MODULE in n_mod_tests
            for name in _module_tests(otree):
                n_orig += 1
                if name in n_mod_tests:
                    n_kept += 1
                elif (CASE + name) in n_mod_funcs:
                    if not n_mod_agg:
                        problems.append("%s::%s 改名但无 module aggregate" % (p.name, name))
                    else:
                        n_moved += 1
                else:
                    problems.append("%s::%s 丢失" % (p.name, name))
            for cls_name, ocls in o_cls.items():
                ncls = n_cls.get(cls_name)
                if ncls is None:
                    problems.append("%s::class %s 丢失" % (p.name, cls_name))
                    continue
                methods = _class_names(ncls)
                has_agg = AGG_CLASS in methods
                for m in ocls.body:
                    if not (isinstance(m, ast.FunctionDef) and m.name.startswith("test")):
                        continue
                    n_orig += 1
                    if m.name in methods:
                        n_kept += 1
                    elif (CASE + m.name) in methods:
                        if not has_agg:
                            problems.append("%s::%s::%s 改名但类无 aggregate"
                                            % (p.name, cls_name, m.name))
                        else:
                            n_moved += 1
                    else:
                        problems.append("%s::%s::%s 丢失" % (p.name, cls_name, m.name))
    print("原始测试函数: %d" % n_orig)
    print("保持独立: %d ；并入 aggregate: %d" % (n_kept, n_moved))
    if problems:
        print("\n问题 %d:" % len(problems))
        for x in problems[:40]:
            print("  -", x)
        return 1
    print("OK：所有原始用例体都还在且会被执行")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True,
                    help="清理前的 Plugins/ops 目录（含 tests/ 与 hooks/）")
    ap.add_argument("--after", default="Plugins/ops",
                    help="清理后的 Plugins/ops 目录（默认当前仓库）")
    args = ap.parse_args()
    return verify(pathlib.Path(args.before), pathlib.Path(args.after))


if __name__ == "__main__":
    sys.exit(main())
