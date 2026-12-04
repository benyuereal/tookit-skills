#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SessionStart hook —— 把「算子优化入口」直接注入会话上下文。

## 为什么需要 hook，而不是只写在 SKILL.md 里

Claude Code 只自动读取 **cwd 及其祖先目录** 的 CLAUDE.md / AGENTS.md。
插件装在 `<cwd>/skill/Plugins/ops/` 时，它的 `SKILL.md`、仓库根 `CLAUDE.md`
都不在自动读取路径上——除非模型主动去 `cat`。实测（2026-11-27）C 臂就是
只读了算子卡、直接手搓测量，`engine/loop.py` 一次没跑：**入口没暴露**。

SessionStart 是官方机制：插件加载时执行本脚本，把 additionalContext
塞进模型上下文。这样无论模型从哪个文件开始读，"必须走 auto-iteration →
engine/loop.py" 这条规则都在它的上下文里。

## 输出协议

stdout 必须是 JSON：
    {"hookSpecificOutput": {"hookEventName": "SessionStart",
                            "additionalContext": "..."}}
调试：设 OPS_HOOK_DEBUG=<路径> 会把触发记录写进去（默认不写，不污染）。
"""
import json
import os
import sys
from pathlib import Path

# prototype/模板在本插件根下；hook 以 `python3 <plugin>/hooks/...` 启动，
# 脚本目录不在 sys.path 上（`-I` 同理），所以要自己把插件根挂进去。
_PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from instrument import render  # noqa: E402


def _msg() -> str:
    """会话开场白。**文本在 `instrument/prompts/session_start.md`**。

    模板里的命令用 `{{loop_py}}` / `{{bootstrap_py}}` 占位：命令里带的是
    安装后的绝对路径，散在代码里改一处漏一处，给出来就是一条跑不通的指令。
    """
    root = os.environ.get("CLAUDE_PLUGIN_ROOT", "<plugin>").rstrip("/")
    return render(
        "session_start",
        loop_py="%s/engine/loop.py" % root,
        bootstrap_py="%s/../../scripts/op_bootstrap.py" % root,
    )


def main() -> int:
    try:
        # 事件 JSON 从 stdin 给；读不到也不影响输出（纯注入型 hook）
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
