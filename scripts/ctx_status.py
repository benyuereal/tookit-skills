#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`ctx.py` 的 CLI 入口（engine 层不放 CLI，见 test_code_map 的分层约定）。

用法：
  python3 -I scripts/ctx_status.py -C <卡> --phase [--json]
  python3 -I scripts/ctx_status.py -C <卡> --line
  python3 -I scripts/ctx_status.py -C <卡> --failed
  python3 -I scripts/ctx_status.py -C <卡>            # 打印 ctx.json
"""
import importlib.util
import sys
from pathlib import Path

_ENGINE = Path(__file__).resolve().parents[1] / "Plugins" / "ops" / "engine"


def _load_ctx():
    p = _ENGINE / "ctx.py"
    spec = importlib.util.spec_from_file_location("_ctxmod_cli", str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules["_ctxmod_cli"] = m
    spec.loader.exec_module(m)
    return m


def main(argv=None) -> int:
    _M = _load_ctx()
    import argparse
    ap = argparse.ArgumentParser(description="ctx.json + 从产物推导阶段（调试用）")
    ap.add_argument("-C", "--card", required=True)
    ap.add_argument("--phase", action="store_true", help="打印推导出的阶段")
    ap.add_argument("--line", action="store_true", help="打印 status 那一行")
    ap.add_argument("--failed", action="store_true", help="打印失败方案")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    if a.phase or a.json:
        d = _M.derive_phase(a.card)
        if a.json:
            print(json.dumps(d, ensure_ascii=False, indent=2))
        else:
            print("%s —— %s" % (d["phase"], d["reason"]))
            for s in d["all_phases"]:
                print("  %-12s %s  %s" % (s["phase"], "✓" if s["done"] else "·",
                                          s["evidence"]))
        return 0
    if a.line:
        print(_M.summary_line(a.card))
        return 0
    if a.failed:
        t = _M.failed_plans_text(a.card)
        print(t or "（无失败记录）")
        return 0

    # 默认：ctx 摘要
    c = _M.load_ctx(a.card)
    print(json.dumps(c, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
