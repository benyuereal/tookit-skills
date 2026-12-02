#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gate_check —— PreToolUse Hook：把「流程不可跳过」变成机制事实。

## 为什么需要它（2026-12-02）

SKILL.md 和 CLAUDE.md 写「先做 roofline 再优化」，但**提示词是请求，不是保证**。
实测：C 臂 8 个会话 ~550 次工具调用里，0 次用 `Skill`，从来没做过 roofline 分析
就直接手写 bench 出数。

Hook 与提示词的区别是**确定性**：它在工具调用前触发，不依赖 agent 决定。

## 这个 hook 守两条规矩

1. **测量只能走 `loop.py run`** —— 直接调 `bench/ab.py` / `acc_probe.py` 一律拦。
   （这和 `engine/guard.py` 是同一件事，但 guard 只在 loop.py 内部生效，
   拦不住 agent 绕过 loop.py 直接跑 bench。）
2. **优化类实验前必须已有 roofline 分析** —— 判据是卡里的 `roofline.json`
   存在且 `layer` 不是 unknown/measured。
   基线实验（direction=baseline）豁免：首轮还没有实测数，算不出 roofline。

## Claude Code Hook 协议

stdin 收到 JSON 事件：
```
{"hook_event_name": "PreToolUse", "tool_name": "Bash",
 "tool_input": {"command": "..."}}
```
退出码：**0 = 放行，2 = 阻断**（stderr 内容回给 agent）。
其他退出码视为 hook 自身出错，不阻断开跑。

## 用法

在 `.claude/settings.local.json` 里配：
```json
{"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [
  {"type": "command", "command": "python3 <skill>/Plugins/ops/hooks/gate_check.py"}
]}]}}
```

手工测：
```sh
echo '{"tool_name":"Bash","tool_input":{"command":"python3 bench/ab.py --x"}}' \
  | python3 -I hooks/gate_check.py; echo "exit=$?"
```
"""
import json
import os
import re
import sys
import time
from pathlib import Path

# 退出码常量（Claude Code 协议）
ALLOW = 0
BLOCK = 2

# 直接调测量脚本的模式（绕过 loop.py）
_DIRECT_BENCH = re.compile(
    r"(bench/ab\.py|bench/acc_probe\.py|\bab\.py\b|acc_probe\.py)", re.I)
# loop.py run 命令
_LOOP_RUN = re.compile(r"loop\.py.*\brun\b")
# 从命令里抠 tag：run 后面的第一个非选项参数
_TAG = re.compile(r"\brun\s+([A-Za-z0-9_.\-]+)")
# 从命令里抠 -C/--card
_CARD = re.compile(r"(?:-C|--card)[=\s]+([^\s]+)")

# roofline 的 layer 合法值（已知 = 可以往下走）
_KNOWN_LAYERS = {"implementation", "interface_split", "necessary_work",
                 "compute", "memory", "latency", "mixed"}


def _load_event() -> dict:
    try:
        raw = sys.stdin.read()
        if not raw.strip():
            return {}
        return json.loads(raw)
    except (ValueError, OSError):
        # 事件读不出来 → 放行（不能因为 hook 自己坏掉就锁死 agent）
        return {}


def _cmd_of(ev: dict) -> str:
    ti = ev.get("tool_input") or {}
    if isinstance(ti, str):
        return ti
    return str(ti.get("command") or "")


def _card_of(cmd: str, cwd: str) -> Path | None:
    m = _CARD.search(cmd)
    if m:
        p = Path(m.group(1))
        return p if p.is_absolute() else (Path(cwd) / p)
    return None


def _find_card_by_cwd(cwd: str) -> Path | None:
    """没有 -C 时，从 cwd 往上找最近的含 candidates.yaml 的目录。"""
    p = Path(cwd).resolve()
    for q in [p] + list(p.parents):
        if (q / "candidates.yaml").is_file():
            return q
    return None


def _candidate_direction(card: Path, tag: str) -> str | None:
    """读 candidates.yaml，返回该 tag 的 direction（找不到返回 None）。"""
    p = card / "candidates.yaml"
    if not p.is_file():
        return None
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    # 不依赖 yaml 库：按 `- id: <tag>` 分段找 direction
    blocks = re.split(r"^\s*-\s+id:\s*", text, flags=re.M)
    for b in blocks[1:]:
        first = b.splitlines()[0].strip() if b.splitlines() else ""
        if first.strip("\"'") != tag:
            continue
        m = re.search(r"^\s*direction:\s*(\S+)", b, re.M)
        return m.group(1).strip("\"'") if m else None
    return None


def _roofline_state(card: Path):
    """返回 (是否存在, layer, 阻塞原因)。"""
    p = card / "roofline.json"
    if not p.is_file():
        return False, None, "roofline.json 不存在"
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError) as e:
        return True, None, "roofline.json 读不出来（%s）" % type(e).__name__
    layer = str(d.get("layer") or "")
    if not layer or layer in ("unknown", "measured"):
        return True, layer or None, "roofline.json 的 layer=%r（未知/未归类）" % (layer or None)
    if layer not in _KNOWN_LAYERS:
        return True, layer, "roofline.json 的 layer=%r 不在已知枚举里" % layer
    return True, layer, ""


def check(ev: dict, cwd: str = None) -> tuple:
    """返回 (exit_code, message)。纯函数，便于 L0 单测。"""
    cwd = cwd or os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    cmd = _cmd_of(ev)
    if not cmd:
        return ALLOW, ""

    # ── 规矩 1：不许绕过 loop.py 直接跑 bench
    if _DIRECT_BENCH.search(cmd) and not _LOOP_RUN.search(cmd):
        return BLOCK, (
            "gate_check: 禁止直接调用测量脚本。\n"
            "  原因：测量、判定、记账必须由引擎完成，直接跑 bench 出的数"
            "没有五元组、不可 claim。\n"
            "  正确做法：python3 -I <skill>/Plugins/ops/engine/loop.py -C <卡> run <tag>\n"
            "  如果你确实要量一个临时数，用 loop.py 的 probe 子命令。")

    # ── 规矩 2：优化类实验前必须已有 roofline 分析
    if not _LOOP_RUN.search(cmd):
        return ALLOW, ""
    m = _TAG.search(cmd)
    if not m:
        return ALLOW, ""
    tag = m.group(1)
    card = _card_of(cmd, cwd) or _find_card_by_cwd(cwd)
    if card is None or not (card / "candidates.yaml").is_file():
        # 找不到卡 → 交给 loop.py 自己报错，hook 不越权
        return ALLOW, ""

    direction = _candidate_direction(card, tag)
    if direction in (None, "baseline"):
        # 首轮基线：还没有实测数，roofline 算不出来 → 豁免
        return ALLOW, ""

    exists, layer, why = _roofline_state(card)
    if not exists:
        return BLOCK, (
            "gate_check: 优化类实验前必须先做 roofline 分析。\n"
            "  候选 %r 的 direction=%r（不是 baseline），但 %s。\n"
            "  正确做法：python3 -I <skill>/Plugins/ops/skills/op-roofline/derive.py "
            "grouped-gemm -C <卡> --shape <形状>\n"
            "  它会写出 roofline.json（binding + layer），之后才能跑优化实验。"
            % (tag, direction, why))
    if why:
        return BLOCK, (
            "gate_check: roofline 分析不完整，不能进入优化实验。\n"
            "  %s\n"
            "  先把分析补完（layer 必须是 %s 之一），再跑。"
            % (why, "/".join(sorted(_KNOWN_LAYERS))))
    return ALLOW, ""


def _log_invocation(ev: dict) -> None:
    """把每次被调用记到 $OPB_HOOK_LOG（用于验证「Claude Code 真的调了 hook」）。

    只在 env 显式开启时写，平时零开销、不污染。
    """
    p = os.environ.get("OPB_HOOK_LOG")
    if not p:
        return
    try:
        with open(p, "a", encoding="utf-8") as f:
            f.write("%s\t%s\t%s\n" % (
                time.strftime("%H:%M:%S"),
                str(ev.get("hook_event_name") or ""),
                _cmd_of(ev)[:120]))
    except OSError:
        pass


def main() -> int:
    ev = _load_event()
    _log_invocation(ev)
    # 只处理 PreToolUse
    name = str(ev.get("hook_event_name") or "PreToolUse")
    if name != "PreToolUse":
        return ALLOW
    code, msg = check(ev)
    if code == BLOCK:
        sys.stderr.write(msg + "\n")
        # stdout 也给一份，某些客户端读 stdout
        sys.stdout.write(json.dumps({"decision": "block", "reason": msg},
                                    ensure_ascii=False) + "\n")
        return BLOCK
    return ALLOW


if __name__ == "__main__":
    sys.exit(main())
