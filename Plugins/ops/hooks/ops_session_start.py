#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
import os
import sys
from pathlib import Path

_PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from instrument import render  # noqa: E402

def _msg() -> str:
    root = os.environ.get("CLAUDE_PLUGIN_ROOT", "<plugin>").rstrip("/")
    return render(
        "session_start",
        loop_py="%s/engine/loop.py" % root,
        bootstrap_py="%s/../../scripts/op_bootstrap.py" % root,
    )

def main() -> int:
    try:
        try:
            sys.stdin.read()
        except Exception:
            pass
        dbg = os.environ.get("OPS_HOOK_DEBUG")
        if dbg:
            try:
                with open(dbg, "a", encoding="utf-8") as f:
                    f.write("fired cwd=%s\n" % os.getcwd())
            except OSError:
                pass
        print(json.dumps({
            "hookSpecificOutput": {
                "hookEventName": "SessionStart",
                "additionalContext": _msg(),
            }
        }, ensure_ascii=False))
        return 0
    except Exception as e:  # 失败关闭：hook 坏了要看得见，但不能让会话起不来
        print(f"ops_session_start: {type(e).__name__}: {e}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
