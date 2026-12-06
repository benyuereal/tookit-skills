#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FIX9 回归：`loop.py … run <tag>` 解析必须忽略 shell 重定向/管道与 `--help`。

attempt-66 实测（`updates/handoff/ATTEMPT-66-DIAGNOSIS.md` §5.4/§9-1）：
`python3 -I loop.py run --help 2>&1` 里 `_loop_run_tag` 把 `2>&1` 当成 tag →
`gate.run_target` 误拦（`强制 HIP 通道未完成：run 2>&1 会被语言门拒…`）。
agent thinking 记录「hook 连 --help 都拦」，随后放弃 `run` → 本轮 0 记录。

本文件锁三层（解析 → N 门 → H 门）：

1. `_loop_run_tag`：重定向/管道/`--help` 不产生 tag；tag 只取 `run` 后第一个
   非选项 token，且必须在任何 shell 分隔符/重定向前；
2. `run_target_problems`（`gate.run_target`）：`run --help 2>&1` 不触发；
   `run <非法 target> 2>&1` 仍拒（重定向不能把 tag 洗白）；`run impl-hip-native
   2>&1` 放行；
3. `check_roofline`（门 H）：`run --help 2>&1` 不触发；`run <非 baseline tag> 2>&1`
   仍按 roofline 判（解析修好不能把别的门也放空）。
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
CHECKS = REPO / "scripts" / "opgate_checks.py"


def _load():
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location("_opgate_checks_fix9", str(CHECKS))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load()
CARD = "op-x"
LOOP = "skill/Plugins/ops/engine/loop.py"


def _cmd(args):
    return "python3 -I %s -C %s %s" % (LOOP, CARD, args)


def _tag_of(args):
    return C._loop_run_tag(_cmd(args))


def _card(tmp_path, force="hip", extra_cands=""):
    card = tmp_path / CARD
    (card / "baselines").mkdir(parents=True)
    (card / "baselines/base.json").write_text(
        json.dumps({"base": "impl-kpack"}), encoding="utf-8")
    cands = """defaults:
  base: lightop-1000-128
  force_language: %s
candidates:
- id: impl-kpack
  variant: impl-kpack
  purpose: performance
- id: impl-hip-native
  variant: impl-hip-native
  level: P3
  language: hip
  purpose: performance
%s""" % (force or "", extra_cands)
    (card / "candidates.yaml").write_text(cands, encoding="utf-8")
    return card


# ------------------------------------------------------------------ 解析层
TAG_CASES = [
    # (run 之后的命令行, 期望 tag)
    ("run impl-x", "impl-x"),                              # 普通
    ("run impl-x 2>&1", "impl-x"),                         # 重定向在后：取 tag
    ("run impl-x 2>&1 | head -20", "impl-x"),              # 管道在后：取 tag
    ("run impl-x > /tmp/run.log", "impl-x"),               # stdout 重定向
    ("run impl-x 2>/dev/null; echo ok", "impl-x"),         # 分号在后
    ("run -C op-x impl-x 2>&1", "impl-x"),                 # 卡参数先跳过
    ("run --help 2>&1", None),                             # ← attempt-66 误拦原形
    ("run --help", None),
    ("run -h 2>&1", None),
    ("run --help | head", None),
    ("run 2>&1", None),                                    # 只有重定向，没有 tag
    ("run > /tmp/out", None),
    ("run 2> /tmp/err", None),
    ("run --help 2>&1 | awk '{print $1}'", None),
    ("run impl-x --help 2>&1", None),                      # 带 --help 只打印帮助，不执行
    ("status 2>&1", None),                                 # 不是 run
]


@pytest.mark.parametrize("args,expected", TAG_CASES)
def test_loop_run_tag_ignores_shell_noise(args, expected):
    got = _tag_of(args)
    assert got == expected, "%r → %r（期望 %r）" % (args, got, expected)
    assert got != "2>&1"   # 原始 bug：2>&1 绝不能成为 tag


# ------------------------------------------------------------ N 门（run_target）
def test_help_with_redirect_does_not_trigger_run_target(tmp_path):
    """回归 attempt-66 R6：`run --help 2>&1` 不触发 gate.run_target。"""
    _card(tmp_path)
    assert C.run_target_problems(_cmd("run --help 2>&1"), str(tmp_path)) == []


def test_illegal_target_with_redirect_still_rejected(tmp_path):
    """重定向不能让非法 target 过关：`run impl-kpack 2>&1` 仍按强制 HIP 拒。"""
    _card(tmp_path)
    probs = C.run_target_problems(_cmd("run impl-kpack 2>&1"), str(tmp_path))
    assert probs, "非法 target 被重定向洗白（解析没取到 tag）"
    assert "强制 HIP" in "\n".join(probs), probs


def test_hip_target_with_redirect_still_allowed(tmp_path):
    _card(tmp_path)
    assert C.run_target_problems(_cmd("run impl-hip-native 2>&1"), str(tmp_path)) == []


# ------------------------------------------------------- H 门（优化前 roofline）
def test_help_with_redirect_does_not_trigger_roofline(tmp_path):
    extra = """- id: impl-tune
  variant: impl-tune
  direction: tune-loop
  purpose: performance
"""
    _card(tmp_path, extra_cands=extra)
    assert C.Checks(tmp_path).check_roofline(
        _cmd("run impl-tune --help 2>&1"), str(tmp_path)) == ([], [])


def test_roofline_gate_still_fires_when_redirected(tmp_path):
    """解析修好后，其他门不能跟着失效：非 baseline 且无 roofline.json 仍拦。"""
    extra = """- id: impl-tune
  variant: impl-tune
  direction: tune-loop
  purpose: performance
"""
    _card(tmp_path, extra_cands=extra)
    probs, _notes = C.Checks(tmp_path).check_roofline(
        _cmd("run impl-tune 2>&1"), str(tmp_path))
    assert probs and probs[0][0] == "H", probs
