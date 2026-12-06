#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
driver 的契约层：一轮的产物、backend 接缝、判定与噪声策略。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict, field
from typing import Protocol

# 只认 **代码** 改动：文档（ledger.md/SKILL.md）与配置（variants.yaml/
# candidates.yaml）不算"实现了东西"（BUG B：只改 ledger.md 曾被算成有改动）。
# 根目录下的 `.hip/.so/.sh` 也算代码：DISPATCH-9 的验收用
# `Plugins/ops/skills/x/a.hip` 断言 PASS → KEEP，此前会被误吞成 INVALID_NOOP。
AGENT_CODE_RE = re.compile(
    r"^Plugins/ops/skills/[^/]+/("
    r"_common\.py"
    r"|bench/[^/]+\.py"
    r"|kernels/[^/]+\.(hip|so|sh)"
    r"|tests/[^/]+\.py"
    r"|[^/]+\.(hip|so|sh)"
    r")$")

# 引擎自己写的路径：永远不算 agent 改动
ENGINE_PATHS = ("memory/", "results/", ".artifacts/", "Plugins/ops/op-atlas/")
# agent 绝不该改的路径：改了就回滚并判 TAMPERED（它改的是"用来测它的尺子"）
TAMPER_PATHS = ("Plugins/ops/engine/", "scripts/")

NOISE_FLOOR = 0.015          # 1.5%：低于这个的增益不算提升
MAX_PLATEAU = 3              # 连续这么多轮没有 KEEP → plateau
MAX_NOOP = 2                 # 连续这么多轮没有代码改动 → 停


@dataclass
class IterationRecord:
    """一轮的产物（最小字段集）。"""

    iter: int
    round_id: str
    candidate: str = ""               # 本轮派的候选 id（candidates.yaml 的 id）
    change: str = ""                  # agent 自述「改了什么」，不含数字
    changed_files: list[str] = field(default_factory=list)
    workspace_commit: str = ""
    correctness: bool | None = None
    verdict: str = "NEUTRAL"          # KEEP | REVERT | NEUTRAL | INVALID_NOOP | REFUTED
    base_ms: float | None = None
    cand_ms: float | None = None
    vs_base: float | None = None
    utilization: float | None = None
    floor_us: float | None = None
    acc: dict = field(default_factory=dict)
    claim: str = ""
    refuted_directions: list[str] = field(default_factory=list)
    noise_floor: float = NOISE_FLOOR
    stop_reason: str | None = None    # plateau | impl_fails | rounds_done | noop | agent_timeout
    agent_meta: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class Backend(Protocol):
    """副作用接缝。控制流只依赖这四个方法，因此可以 fake。"""

    def launch_agent(self, prompt: str, role: str = "student") -> str: ...
    def commit(self, message: str) -> str: ...
    def reset_to(self, commit: str) -> None: ...
    def eval(self, tag: str) -> dict: ...


def agent_changes(changed_files: list[str]) -> list[str]:
    """只保留 agent 的**代码**改动（见 AGENT_CODE_RE）。"""
    return [f for f in (changed_files or [])
            if AGENT_CODE_RE.match(str(f))
            and not any(f.startswith(q) for q in ENGINE_PATHS)]


