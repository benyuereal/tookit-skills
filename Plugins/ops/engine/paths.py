#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运行时数据的落盘位置 —— 账本、探针、归因都在这里定。

**唯一真源**。此前 `artifact_dir` 只活在 loop.py，而 4 个消费方各用各的取法：
  · `nextstep` / `iterate` —— 经 importlib 回捞 loop.py
  · `perf_targets`        —— 裸 `import loop`（`-I` 下必然失败，静默退回卡内路径）
  · `ctx._records`        —— 直接拼 `card/runs/loop`（**永远看不到 .artifacts**）
后两条是真实的隐性 bug：读到的是空账本，却以为「本卡没有记录」。
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))       # engine/
from _loader import REPO_ROOT  # noqa: E402

def artifact_dir(card):
    card = Path(str(card))
    """运行时数据的唯一真源：`.artifacts/<arm>/<op>_<id>/`。

    P2：账本从卡目录（在 git 里）搬到 `.artifacts`（不在 git），
    一次 run 一个目录，卡目录不再写运行时数据。

    稳定性要求：同一 run 的多次 `loop.py` 调用必须落到**同一个**目录，
    否则 status/claim/next 看不到上一条账本。所以：
      arm    = $OPS_ARM    > cwd 里 `arm-<X>` > "local"
      run id = $OPS_RUN_ID > cwd 的目录名（C 臂里就是 attempt-N）> "default"
    `OPS_ARTIFACTS_LEGACY=1` 可退回旧的 `<card>/runs/loop`（迁移期兜底）。
    """
    if os.environ.get("OPS_ARTIFACTS_LEGACY") == "1":
        # 返回**卡目录**：db_dir 会再拼 "runs"/"loop"，这里再给 "runs" 就成了
        # `<卡>/runs/runs/loop`（2026-11-30 实测 record --json 的 path 露出来）
        return card
    arm = os.environ.get("OPS_ARM")
    run = os.environ.get("OPS_RUN_ID")
    if not arm or not run:
        cwd = Path.cwd()
        m = re.search(r"arm-([A-Za-z0-9]+)", str(cwd))
        arm = arm or (m.group(1) if m else "local")
        run = run or (cwd.name or "default")
        # 测试/临时目录（tmpXXXX）和仓库根不配当 run id：否则每跑一次就新建
        # 一个 .artifacts/local/<随机串>_...（lead 2026-11-28 遗留项 4）。
        try:
            if cwd.resolve() == REPO_ROOT.resolve() or run.startswith("tmp"):
                run = "local"
        except OSError:
            pass
    # **出仓的卡（单测/临时卡）保持旧路径**：`.artifacts` 锚在卡所属的仓库根，
    # 只对仓库内的真实卡有意义。单测用 tmpdir 建卡，若也搬过去，30 个既有
    # 断言（账本在 <card>/runs/loop）会全红（实测 2026-11-28）。
    #
    # ★ 2026-12-04 修「跨仓库调用时数据落错位置」：
    # 原来锚定 `REPO_ROOT`（**运行这份代码的**仓库根）。真臂里引擎被从
    # `<attempt>/skill/Plugins/ops/engine/loop.py` 调起，而卡在
    # `<attempt>/skill/Plugins/ops/skills/<卡>` —— 但若调用方用的是
    # `/workspace/tookit-skills` 的代码（诊断/复用场景），`card` 不在
    # `REPO_ROOT` 下 → `return card` → **账本写进卡内**，与臂内引擎副本
    # 读到的是两个位置（实测 186 vs 2）。
    # 现在改成**按卡自己往上找仓库根**（找 `scripts/opverify.py`），
    # 找不到才回落 `REPO_ROOT`。这样跨仓库调用也落到同一处。
    _card_root = None
    try:
        for _q in Path(str(card)).resolve().parents:
            if os.path.isfile(os.path.join(str(_q), "scripts", "opverify.py")):
                _card_root = _q
                break
    except (OSError, ValueError):
        _card_root = None
    _anchor = _card_root or REPO_ROOT
    try:
        inside = card.resolve().is_relative_to(_anchor.resolve())
    except (AttributeError, ValueError, OSError):
        inside = str(card).startswith(str(_anchor))
    if not inside:
        return card
    root = Path(os.environ.get("OPS_ARTIFACTS") or (_anchor / ".artifacts"))
    return root / arm / ("%s_%s" % (card.name, run))


def db_dir(card):
    card = Path(str(card))
    d = artifact_dir(card) / "runs" / "loop"
    d.mkdir(parents=True, exist_ok=True)
    return d
