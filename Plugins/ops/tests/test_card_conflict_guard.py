# -*- coding: utf-8 -*-
"""P3（2026-12-05）：卡名冲突守卫。

实测 attempt-50：跑 `--from-task tasks/moe-layer-l1-opt` 时，bootstrap 按 task
目录名建了**空卡** `op-moe-layer-l1-opt`（knowledge/ 空、无 kernels/、无 ledger），
而带全部知识的老卡 `op-moe-layer-l1` 就在同一棵 skill 树里。后果是 20+ 次工具
调用去 attempt-26/29 手工搬 champion，整轮预算大半花在填自己挖的坑上。

铁律：**同名卡已有知识资产时，不许覆盖成空卡**。
判定依据是「有没有真资产」，不是「目录在不在」。
"""
import json
import subprocess
import sys
from pathlib import Path

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]   # tests/ -> ops/ -> Plugins/ -> repo
BOOT = REPO / "scripts" / "op_bootstrap.py"


def _run(*args):
    return subprocess.run([sys.executable, "-I", str(BOOT), *args],
                          capture_output=True, text=True, cwd=str(REPO))


def _case_test_existing_card_with_knowledge_is_rejected():
    """老卡 op-moe-layer-l1 带 knowledge/kernels ⇒ 必须拒建。"""
    r = _run("--name", "moe-layer-l1", "--family", "moe",
             "--shape", "M=2048,N=1024,K=1024",
             "--inputs", "x:bf16[M,K]", "--outputs", "y:bf16[M,N]")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "已存在且带知识资产" in r.stderr
    # 必须告诉 agent 正确做法，而不是只说「不行」
    assert "loop.py" in r.stderr
    assert "--force-new-card" in r.stderr


def _case_test_dry_run_is_not_blocked():
    """--dry-run 不写盘 ⇒ 不该被拦（否则没法预览）。"""
    r = _run("--name", "moe-layer-l1", "--family", "moe",
             "--shape", "M=2048,N=1024,K=1024",
             "--inputs", "x:bf16[M,K]", "--outputs", "y:bf16[M,N]",
             "--dry-run")
    assert "已存在且带知识资产" not in r.stderr, r.stderr


def _case_test_force_new_card_escape_hatch():
    """逃生口存在且能被解析（真正重建由调用方负责）。"""
    r = _run("--help")
    assert "--force-new-card" in r.stdout, r.stdout


def _case_test_brand_new_card_name_not_blocked():
    """全新卡名不该被守卫误伤。"""
    r = _run("--name", "zz-guard-probe-nonexistent", "--family", "gemm",
             "--shape", "M=128,N=128,K=128",
             "--inputs", "A:bf16[M,K]", "--outputs", "C:bf16[M,N]",
             "--dry-run")
    assert "已存在且带知识资产" not in r.stderr, r.stderr


def test_module_cases():
    run_function_cases([
        ("test_existing_card_with_knowledge_is_rejected", _case_test_existing_card_with_knowledge_is_rejected),
        ("test_dry_run_is_not_blocked", _case_test_dry_run_is_not_blocked),
        ("test_force_new_card_escape_hatch", _case_test_force_new_card_escape_hatch),
        ("test_brand_new_card_name_not_blocked", _case_test_brand_new_card_name_not_blocked),
    ])
