#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FIX7 · 冠军 e2e 转正死锁（run_target 门 × next 命令）回归。

## 为什么（真臂 attempt-66 实测，2026-12-06）

冠军 `impl-kpack` 的判定是 `ACCEPTED_NUMERICS_PENDING_E2E`（微基准数对了、
端到端未测）。`loop.py next` 给出的**唯一合法动作**是

    run impl-kpack --report … --deliver … --e2e '<卡声明的端到端门>'

但 PreToolUse 的 `run_target` 预检把它当普通 `run <tag>` 拦掉（红两条：
强制 HIP + 重测冠军）→ 引擎的指令被门自己拒 → 冠军永久无法转正、0 记录。

根因有两层，本文件都守：
  ① 门层（scripts/opgate_checks.py）：`--e2e` 是**端到端精度/交付校验**，
     不是新的性能 claim，`run <当前冠军> --e2e` 必须放行；其余 target 的
     拦截（强制 HIP / 冠军重测 / 分段候选优先）一个不变。
  ② 引擎层：冠军重测守卫（loop_base._champion_remeasure_problem）同样先
     拒后判；且冠军被 persist 晋升成 base 后，不显式对照就是「自己跟自己
     比」→ 必判 INCONCLUSIVE，e2e 永远不转正。所以 next 的命令在
     `base == 冠军` 这一种状态下带 `--base-impl <冠军记录里的 base_variant>`。

## 判据

| # | 判据 |
|---|---|
| ① | next 给的冠军 e2e 命令能过 run_target 预检（回归 attempt-66 死锁）|
| ② | 不带 --e2e 的重测冠军仍被拒（两条理由都在）|
| ③ | 非冠军 + 非 HIP 的目标即使带 --e2e 仍被语言门拒（拦截面不变）|
| ④ | 引擎冠军守卫只对 `--e2e` 转正放行，普通重测仍拒 |
| ⑤ | `base == 冠军` 时 next 的命令带 `--base-impl <原对照>`；否则不带 |
"""
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
CHECKS = REPO / "scripts" / "opgate_checks.py"

CH = "impl-kpack"
BASE_VARIANT = "impl-a"
E2E_CMD = ('python3 -I scripts/opcheck.py correctness '
           '--contract "$OPS_CARD/contract.yaml" --adapter e2e_adapter '
           '--shape pub-2048 --variants "${OPS_VARIANT:-impl-kpack}" '
           '&& python3 -I scripts/opcheck.py correctness '
           '--contract "$OPS_CARD/contract.yaml" --adapter e2e_adapter '
           '--shape pub-4096 --variants "${OPS_VARIANT:-impl-kpack}"')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_checks():
    # opgate_checks 只用标准库（不 import 本仓模块），按路径直接加载，
    # 不做 sys.path 污染的模块级副作用（其他测试会依赖 sys.path 顺序）。
    return _load("_fix7_opgate_checks", CHECKS)


C = _load_checks()
NEXT = _load("_fix7_nextstep", ENGINE / "nextstep.py")
LOOP = _load("_fix7_loop", ENGINE / "loop.py")


# ------------------------------------------------------------------ fixture

def _card(tmp_path, promoted_base=CH):
    """最小卡：冠军 impl-kpack（PENDING_E2E）+ 卡声明 force_language=hip + e2e 门。

    `promoted_base` 模拟 `runs/loop/base.json` / `baselines/base.json` 的当前基线：
    persist 把 PENDING_E2E 记录写成基线时它会等于冠军（attempt-66 的真实状态）。
    """
    card = tmp_path / "op-x"
    (card / "runs" / "loop").mkdir(parents=True)
    (card / "baselines").mkdir(parents=True)
    (card / "bench").mkdir(parents=True)
    (card / "_common.py").write_text("VARIANTS = {}\nSHAPES = {}\n",
                                     encoding="utf-8")
    (card / "bench" / "ab.py").write_text("print('stub')\n", encoding="utf-8")
    (card / "candidates.yaml").write_text("""defaults:
  base: lightop
  force_language: hip
  bench: bench/ab.py
  shapes: [pub-2048, pub-4096]
candidates:
- id: impl-kpack
  variant: impl-kpack
  status: done
  level: P1
  direction: baseline
  purpose: performance
""", encoding="utf-8")
    (card / "baselines" / "base.json").write_text(json.dumps({
        "base": promoted_base, "ms": 0.15695899724960327,
        "shape": "pub-2048", "source_tag": CH,
        "ts": "2026-12-05T03:56:53"}), encoding="utf-8")
    (card / "contract.yaml").write_text(
        "op: op-x\nversion: 1\nmath: \"moe\"\n"
        "gates:\n  - name: correctness\n    template: correctness\n"
        "e2e: '%s'\n" % E2E_CMD, encoding="utf-8")
    rec = {"ts": "2026-12-05T03:56:53", "card": "op-x", "tag": CH,
           "candidate": CH, "direction": "baseline", "shape": "pub-2048",
           "skv": 0, "base_ms": 0.18592, "cand_ms": 0.15695899724960327,
           "mad": 0.0008, "delta_pct": -15.58,
           "base_variant": BASE_VARIANT,
           "acc": {"1": {"tag": CH, "max_abs": 0.03125,
                         "cosine": 0.9999945}},
           "tolerance": 0.05, "evidence_kind": "vendor_library",
           "decision": "ACCEPTED_NUMERICS_PENDING_E2E",
           "reason": "fixture: FIX7 回归用"}
    (card / "runs" / "loop" / "20261205.jsonl").write_text(
        json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    return card


def _loop_cmd(card, tag, extra=""):
    return ("python3 -I %s -C %s run %s%s"
            % (ENGINE / "loop.py", card, tag, extra))


# ------------------------------------------------------- ① next 命令过门

def test_next_champion_e2e_cmd_passes_run_target_gate(tmp_path):
    """attempt-66 死锁回归：next 给的冠军 e2e 交付命令必须过 run_target 预检。"""
    card = _card(tmp_path)
    plan = NEXT.plan_next(str(card))
    cmd = plan.get("cmd") or ""
    assert plan.get("task_type") == "deliver", plan
    assert cmd and "run %s" % CH in cmd, cmd
    assert "--e2e" in cmd, cmd
    # 死锁点：这条命令原来返回 2 个 run_target 问题（强制 HIP + 重测冠军）
    probs = C.run_target_problems(cmd, str(tmp_path))
    assert probs == [], probs


def test_next_champion_e2e_cmd_carries_original_base(tmp_path):
    """冠军已是当前 base 时，命令必须显式带原对照 —— 否则自己跟自己比→INCONCLUSIVE。"""
    card = _card(tmp_path)
    plan = NEXT.plan_next(str(card))
    cmd = plan.get("cmd") or ""
    assert "--base-impl %s" % BASE_VARIANT in cmd, cmd
    # 显式对照后，引擎的「自比」守卫不再拦这条命令（其余判据在 run 里）
    assert LOOP._self_compare_problem([CH], CH, BASE_VARIANT) == ""


def test_next_champion_e2e_cmd_no_base_override_when_base_is_other(tmp_path):
    """base != 冠军（正常卡）时命令不带 --base-impl —— 只在自比状态下补。"""
    card = _card(tmp_path, promoted_base=BASE_VARIANT)
    plan = NEXT.plan_next(str(card))
    cmd = plan.get("cmd") or ""
    assert "--e2e" in cmd, cmd
    assert "--base-impl" not in cmd, cmd


# --------------------------------------------------- ② 其它拦截一个不变

def test_champion_remeasure_without_e2e_still_blocked(tmp_path):
    """不带 --e2e 的重测冠军仍被 run_target 拒（两条理由都保留）。"""
    card = _card(tmp_path)
    probs = C.run_target_problems(_loop_cmd(card, CH), str(tmp_path))
    joined = "\n".join(probs)
    assert "强制 HIP" in joined, probs
    assert "champion" in joined, probs


def test_non_champion_non_hip_e2e_still_blocked(tmp_path):
    """非冠军 + 非 HIP 目标即使带 --e2e，仍被语言门拒。"""
    card = _card(tmp_path)
    probs = C.run_target_problems(
        _loop_cmd(card, "impl-wide", " --e2e 'true'"), str(tmp_path))
    joined = "\n".join(probs)
    assert "强制 HIP" in joined, probs


# ------------------------------------------------------- ④ 引擎守卫边界

def test_engine_champion_guard_allows_e2e_promotion_only():
    declared = {CH: {"purpose": "performance"}}
    # e2e 转正：放行（否则 next 的唯一指令被引擎自己拒）
    assert LOOP._champion_remeasure_problem([CH], declared, CH,
                                            e2e="true") == ""
    # 不带 e2e 的普通重测：仍然拒
    why = LOOP._champion_remeasure_problem([CH], declared, CH)
    assert why and "冠军" in why, why
