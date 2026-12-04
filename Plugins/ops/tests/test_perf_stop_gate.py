#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""收工门的**行为锁**：链齐了就许 stop 吗？—— 不，还要过性能目标门。

## 为什么单独一个文件

`test_perf_targets.py` 只证明「判据算得对」；证不了「判据真的卡在 stop 之前」。
2026-12-04 真臂失败的形态恰恰是后者：`op-moe-layer-l1` 第 7 轮 12 类产物链齐、
交付齐、已沉淀 → `plan_next` 直接给 `stop` → agent 照做收工，而 roofline 上
`achieved_tf/achievable_tf = 41.9%`。**模块存在 ≠ 模块被调用 ≠ 调用后没被
后面的 `return mk("stop")` 盖掉**，这三件事单测都抓不到。

所以本文件在 `plan_next()` 的真实分支上验三条：

| 场景 | 期望 | 为什么 |
|---|---|---|
| 链齐 + 性能未达标 | **不许 stop**，给出「继续压」 | 11.95% 不是交付 |
| 链齐 + 性能达标 | 允许 stop | 门不是拦路虎，别把收工也堵死 |
| 链齐 + 性能不可判定 | 允许 stop | 缺数据 ≠ 未达标，不许永久锁死 |

夹具复用 `test_plan_cmd_contract.py`：它的 `_s_all_done` 场景本来就停在这条返回
前面（只因 roofline 没写 `generated_at`，被判「分析过期」而先去 analyze）。
本文件把时间戳补到冠军记录之后，就落到真正会 `stop` 的那一行。
"""
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TESTS = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


#: 12 类分支的造卡工具（`make_card` / `set_candidates` / `_finish_chain` / `ns` …）。
cc = _load("_cc_perf_stop", TESTS / "test_plan_cmd_contract.py")
ns = cc.ns

#: 冠军记录 ts 是 2026-01-01，分析时间必须晚于它，`plan_next` 才认为分析已覆盖。
_AFTER_CHAMP = "2026-02-01T00:00:00"


def _chain_complete_card(tmp_path, perf):
    """链齐 + 交付齐 + 已沉淀 + 队列空 + 分析已覆盖冠军记录（唯一会 stop 的形态）。"""
    card = cc.make_card(tmp_path)
    cc.set_candidates(card, [])
    cc._finish_chain(card, knowledge=True)
    cc._w(card / "roofline.json", json.dumps(
        dict(cc.ROOFLINE_OK, generated_at=_AFTER_CHAMP, **perf), ensure_ascii=False))
    return card


def _plan(card):
    plan = ns.plan_next(card)
    return plan


# ══════════════════════════════════════════════════════════════════
# ① 链齐 + 性能未达标 → 不许 stop
# ══════════════════════════════════════════════════════════════════

def test_chain_complete_but_slow_must_not_stop(tmp_path):
    """真卡 attempt-7 的数据：链齐、交付齐、达成率 41.9% → 必须继续。"""
    card = _chain_complete_card(tmp_path, {
        "achieved_tf": 89.67, "achievable_tf": 213.9,
        "bw_gbs": 800.0, "peak_bw_gbs": 1600.0,
    })
    plan = _plan(card)

    assert plan["task_type"] != "stop", (
        "12 类产物链齐 + 交付齐 + 已沉淀 只说明「没别的事可做」，"
        "不说明「做得够好」—— 性能未达标时不许收工：%r" % plan)
    assert plan["reason"], "要继续就必须说清为什么"
    assert ("未达标" in plan["reason"] or "还差" in plan["reason"]), plan["reason"]
    detail = plan.get("detail") or {}
    assert detail.get("perf_targets"), "detail 里必须带性能目标快照，否则 agent 看不到差在哪"
    assert detail.get("perf_gap"), "必须写清还差多少（pt）"


def test_short_perf_plan_is_an_implement_not_a_new_loop(tmp_path):
    """「继续压」必须落在 implement（写新实现），不是再跑一遍 status/next 原地转。"""
    card = _chain_complete_card(tmp_path, {
        "achieved_tf": 89.67, "achievable_tf": 213.9,
        "bw_gbs": 800.0, "peak_bw_gbs": 1600.0,
    })
    plan = _plan(card)

    assert plan["task_type"] in ("implement", "run"), plan["task_type"]
    detail = plan.get("detail") or {}
    # cmd 契约（见 test_plan_cmd_contract.py）：没有候选可跑时「继续压」本质
    # 没有 shell 命令可给，**空 cmd + manual_steps** 才是合法形态；
    # 硬塞一句散文进 cmd 让 agent 粘进 shell，比不给更糟。
    assert plan["cmd"].strip() or detail.get("manual_steps") or detail.get("need"), (
        "cmd 空可以，但必须给 manual_steps/need —— 否则 agent 拿到一个「空的下一步」")
    steps = detail.get("manual_steps") or []
    assert steps, "继续压必须给出具体动手步骤，不许只说「继续优化」"
    assert any("candidates.yaml" in str(s) for s in steps), steps
    assert detail.get("perf_gate") is True, (
        "要能区分「因为性能不够而继续」和「因为队列里还有活而继续」")


# ══════════════════════════════════════════════════════════════════
# ② 链齐 + 性能达标 → 允许 stop（门不是拦路虎）
# ══════════════════════════════════════════════════════════════════

def test_chain_complete_and_met_may_stop(tmp_path):
    card = _chain_complete_card(tmp_path, {
        "achieved_tf": 150.0, "achievable_tf": 200.0})
    plan = _plan(card)

    assert plan["task_type"] == "stop", plan
    assert "性能目标" in plan["reason"], (
        "stop 的 why 必须复述性能结论，否则读账本的人看不出是不是判过：%r"
        % plan["reason"])
    assert (plan.get("detail") or {}).get("perf_targets"), plan.get("detail")


# ══════════════════════════════════════════════════════════════════
# ③ 链齐 + 性能不可判定 → 允许 stop（未知 ≠ 未达标）
# ══════════════════════════════════════════════════════════════════

def test_chain_complete_but_unmeasurable_may_stop(tmp_path):
    """roofline 没写任何性能数 → 不可判定 → 不许把卡永久锁死。"""
    card = _chain_complete_card(tmp_path, {})
    plan = _plan(card)

    assert plan["task_type"] == "stop", (
        "缺数据的卡锁死比漏判更糟（它连补数据的机会都没有）：%r" % plan)
    v = ((plan.get("detail") or {}).get("perf_targets") or {}).get("verdict")
    assert v == "unknown", v


# ══════════════════════════════════════════════════════════════════
# ④ 反例：夹具没退化（防止上面三条变成「什么都没验」）
# ══════════════════════════════════════════════════════════════════

def test_fixture_really_reaches_the_stop_branch(tmp_path):
    """同一个夹具，把 roofline 换成「达标」就真的 stop ⇒ 上面验的是门，不是别的。"""
    met = _chain_complete_card(tmp_path / "met", {
        "achieved_tf": 150.0, "achievable_tf": 200.0})
    short = _chain_complete_card(tmp_path / "short", {
        "achieved_tf": 89.67, "achievable_tf": 213.9,
        "bw_gbs": 800.0, "peak_bw_gbs": 1600.0})

    assert _plan(met)["task_type"] == "stop"
    assert _plan(short)["task_type"] != "stop"
