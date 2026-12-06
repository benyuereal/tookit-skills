# -*- coding: utf-8 -*-
"""E2E-4（可选）· 真卡 `loop.py run` 冒烟 —— **默认不跑**。

## 三重门（缺一不跑）

1. `@pytest.mark.gpu`：`scripts/run_unit_container.sh --e2e` 默认加
   `-m "not gpu"`，只有显式加 `--gpu` 才会收集到本文件；
2. 环境变量 `OPS_E2E_GPU=1`：防「有人在普通全量跑里顺手把 GPU 占了」；
3. **空闲窗口**：`hy-smi` 读不到或目标卡 HCU ≥ 20% → 声明式 `pytest.skip`
   （脏窗口的数不能进结论，见 `scripts/bench_abba.sh` 同一判据）。

## 跑的是什么

把仓库真实卡（`op-silu-mul`，最小的一张 elementwise 卡）**复制到 tmp**，
在副本上跑一次 `loop.py run <变体> --rounds 1 --no-acc --json`：

- 只做**冒烟**：断言 rc=0、`--json` 契约行可解析、`runs/loop/*.jsonl` 有落账；
- **不断言快慢**（冒烟不是性能结论），不写仓库真实卡 / 账本；
- GPU 选择用 `HIP_VISIBLE_DEVICES=0` / `OPS_GPU=0`（只占一张卡，不抢整机）。

## 什么时候跑

真臂交付前的最后一道：**单独 GPU 窗口**（见 `docs/operations/TESTING.md` §3）。
不要和真臂/别人的跑批并跑 —— 脏窗口的冒烟也会因为抢占而失败。

    OPS_E2E_GPU=1 pytest tests/e2e/test_e2e_gpu.py -m gpu -q -s

## 已知限制（诚实写）

- 依赖 DTK/torch 环境；缺依赖时 skip 而不是红（这是可选冒烟，不是质量门）；
- 只覆盖一张 elementwise 卡；MoE 等复杂卡的真跑仍由真臂 harness 覆盖。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
LOOP = REPO / "Plugins" / "ops" / "engine" / "loop.py"
CARD_SRC = REPO / "Plugins" / "ops" / "skills" / "op-silu-mul"
VARIANT = "torch-native"          # 卡内已注册的 competitor 变体，不依赖新增实现
GPU_INDEX = "0"

pytestmark = pytest.mark.gpu


def _skip_reason():
    """三重门的前置检查：不满足就返回原因（由用例声明式 skip）。"""
    if os.environ.get("OPS_E2E_GPU") != "1":
        return ("gpu 用例默认不跑：显式 `OPS_E2E_GPU=1` 才执行（且需 "
                "`scripts/run_unit_container.sh --e2e --gpu` 或 `pytest -m gpu`）")
    hy = shutil.which("hy-smi")
    if not hy:
        return "hy-smi 不存在（不是 DCU 环境）"
    try:
        out = subprocess.run([hy], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        return "hy-smi 执行失败：%s" % e
    # bench_abba.sh 同款判据：第 1 列是卡号，第 7 列是 HCU%（形如 "59.4%"）。
    for line in (out.stdout or "").splitlines():
        cols = line.split()
        if len(cols) < 7 or cols[0] != GPU_INDEX:
            continue
        try:
            hcu = int(float(cols[6].rstrip("%")))
        except ValueError:
            continue
        if hcu >= 20:
            return "GPU%s HCU=%d%% ≥ 20%%（窗口不干净，脏数据不能进结论）" % (
                GPU_INDEX, hcu)
        return None
    return "hy-smi 输出里找不到 GPU%s（无法确认窗口干净）" % GPU_INDEX


def test_real_card_run_smoke(tmp_path):
    """真卡冒烟：复制真实卡 → `run` 一次 → rc=0 + 账本落一条。"""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)

    # 复制真实卡到 tmp（排除历史账本/产物：绝不动真实卡的证据链）
    card = tmp_path / CARD_SRC.name
    shutil.copytree(
        CARD_SRC, card, symlinks=True,
        ignore=shutil.ignore_patterns("runs", "results", ".artifacts",
                                      "__pycache__", "*.pyc"))

    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = GPU_INDEX
    env["OPS_GPU"] = GPU_INDEX
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # `run` 的 JSON 契约：末行 {tag, decision, ...}（日志走 stderr）
    proc = subprocess.run(
        [sys.executable, "-I", str(LOOP), "-C", str(card), "run", VARIANT,
         "--rounds", "1", "--no-acc", "--json"],
        capture_output=True, text=True, timeout=900, cwd=str(card),
        env=env, check=False)

    records = sorted((card / "runs" / "loop").glob("*.jsonl"))
    assert proc.returncode == 0, (
        "真卡冒烟 `loop.py run %s` rc=%r\nstdout=%r\nstderr=%r\n"
        "账本文件=%r" % (VARIANT, proc.returncode, proc.stdout[-3000:],
                        proc.stderr[-3000:], [str(p) for p in records]))
    # JSON 契约行：末行合法 JSON
    last = None
    for line in reversed(proc.stdout.strip().splitlines()):
        if line.strip().startswith("{"):
            last = json.loads(line)
            break
    assert last is not None, "run --json 没有输出契约行：%r" % proc.stdout[-2000:]
    assert last.get("ok") is True or last.get("tag") == VARIANT, (
        "run --json 契约行形状不对：%r" % (last,))
    # 账本：至少一条记录，且能读出 decision（冒烟只证明链路通，不判快慢）
    assert records, "run 成功但 runs/loop/ 里没有账本记录"
    rec = json.loads(records[-1].read_text(encoding="utf-8").splitlines()[-1])
    assert rec.get("tag") == VARIANT
    assert rec.get("decision"), "账本记录缺 decision（判定链路没接上）"
