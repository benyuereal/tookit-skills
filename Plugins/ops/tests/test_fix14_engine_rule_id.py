#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FIX14 A：引擎侧拒绝必须带 `[rule_id]`（rule_id_coverage 0.5 → ≥0.9）。

## 为什么（attempt-67 实测）

`blocked_resolution.rule_id_coverage=0.5`：hook 侧 4/8 次拒绝带 `[gate.xxx]`，
**引擎侧 3 条拒绝一个 rule_id 都没有** —— 引擎直接 print 中文拒绝文本，
metrics 只能按文案猜（`engine:other` / `engine:language-axis`），agent 也只能
读源码反推规则（正是 P4-C 要消灭的「门禁考古」）。

## 契约

1. `engine/loop.py` 的 `precheck` / `resolve_base`（以及被它们调用的
   `refuted_verdicts` / `_check_base_role`）里每一条 `拒绝跑` / `拒绝重跑`
   都经 `_reject(rule_id, msg)`；
2. rule_id 全部在 `gate.*` 命名空间，且**同一件事在 hook / next --json 里同名**
   （`gate.language` / `gate.purpose_exempt` / `gate.champion_remeasure` /
   `gate.direction_budget` 与 `engine/plan/blocked.py::RULES` 对齐）；
3. 前缀只加在原文之前，**不改拒绝原文的措辞**（旧测试/账本仍能对账）；
4. `_reject` 幂等（重复包装不叠加前缀）。

> REPLAY-FIX14：原分支改的是独立文件 `loop_run_gates.py`；合并后该文件的
> 内容已并入 `engine/loop.py`，本文件随之改读 loop.py（路径适配）。
> `main()` 里的 `_fake_card_dir_problem` 拒绝不在本文件范围：它由 PreToolUse
> hook 的 `gate.fake_card` 先行拦截，且不在 precheck/resolve_base 区（AST 测试
> 只锁这两个门 + 它们直接调用的裁决函数）。
"""
import ast
import importlib.util
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
LOOP = ENGINE / "loop.py"
BLOCKED = ENGINE / "plan" / "blocked.py"

#: 允许出现在本模块里的 rule_id（与 P4-C / pipeline 的命名空间对齐）。
#: 新增规则必须先登记在这里（人工 review 一次，避免「随手造名字」）。
EXPECTED_RULE_IDS = {
    "gate.purpose_exempt",
    "gate.impl_refuted",
    "gate.out_of_queue",
    "gate.bottleneck",
    "gate.done_when",
    "gate.language",
    "gate.escalation",
    "gate.direction_budget",
    "gate.action_class",
    "gate.base_role",
    "gate.self_compare",
    "gate.champion_remeasure",
    "gate.bench_adapter",
    "gate.selfdev",
    "gate.cost_account",
    "gate.variant_mapping",
    # FIX16（attempt-68 死锁）：诊断通道 / 方向重开 —— 同样在 gate.* 命名空间，
    # 与 `engine/deadlock.py::RULE_LANGUAGE_DIAGNOSTIC` / `RULE_DIRECTION_REOPEN`
    # 字面一致（下一条用例守着）。
    "gate.language.diagnostic_optin",
    "gate.direction_reopen",
}

#: 拒绝文案必须经 `_reject` 的门函数（precheck 区；含它们直接调用的裁决函数）。
GATE_FUNCS = ("refuted_verdicts", "precheck", "resolve_base", "_check_base_role")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# 走门面加载：precheck/resolve_base 已并回 loop.py，直接加载即可（不绕兄弟模块
# 注入，那是旧 loop_run_gates.py 的加载方式）。
loop = _load(LOOP, "_fix14_loop")
loop.MEMORY_WRITE = False

REJECT_MARKERS = ("拒绝跑", "拒绝重跑")


# ---------------------------------------------------------------- 静态守
def _string_constants(node):
    """`node` 里所有字符串常量（含相邻字面量拼接与 % 格式化）。"""
    out = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            out.append(sub.value)
    return out


def _reject_call_nodes(fn):
    """函数体里所有 `_reject(...)` 调用节点。"""
    return [n for n in ast.walk(fn)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id == "_reject"]


def test_every_rejection_print_in_precheck_zone_goes_through_reject():
    """precheck 区（含裁决函数）的每条拒绝文案都在 `_reject(rule_id, ...)` 里。

    attempt-67 实测引擎侧 3 条拒绝没有 rule_id；这里锁死「一处都不许裸打」。
    """
    tree = ast.parse(LOOP.read_text(encoding="utf-8"))
    fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    missing = [f for f in GATE_FUNCS if f not in fns]
    assert not missing, "loop.py 里找不到这些门函数：%r" % (missing,)
    bare = []
    wrapped = 0
    for name in GATE_FUNCS:
        fn = fns[name]
        calls = _reject_call_nodes(fn)
        wrapped_texts = set()
        for call in calls:
            wrapped_texts |= set(_string_constants(call))
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            if not (isinstance(node.func, ast.Name) and node.func.id == "print"):
                continue
            texts = [t for t in _string_constants(node)
                     if any(m in t for m in REJECT_MARKERS)]
            if not texts:
                continue
            if any(any(t in wt for t in texts) for wt in wrapped_texts):
                wrapped += 1
            else:
                bare.append((name, texts[0][:60]))
    assert not bare, "这些拒绝文案没有 rule_id（必须走 _reject）：%r" % (bare,)
    # 口径：拒绝文案 14 处（含「拒绝重跑」1 处），_reject 调用点 ≥14。
    assert wrapped >= 14, "拒绝文案应 ≥14 处（attempt-67 实测 14 处）：%d" % wrapped


def test_module_rule_id_constants_are_gate_namespace_and_registered():
    """rule_id 常量都在 `gate.*` 命名空间，且都登记在 EXPECTED_RULE_IDS。"""
    got = {v for k, v in vars(loop).items()
           if k.startswith("RULE_") and isinstance(v, str)}
    assert got, "缺 rule_id 常量"
    # 口径：16 条门规则 + FIX16 的 2 条出口规则（诊断通道 / 方向重开）。
    assert len(got) == 18, "应为 18 个 rule_id：%d %r" % (len(got), sorted(got))
    assert got <= EXPECTED_RULE_IDS, "未登记的 rule_id：%r" % (got - EXPECTED_RULE_IDS)
    for rid in got:
        assert rid.startswith("gate."), "rule_id 必须是 gate.* 命名空间：%r" % (rid,)


def test_rule_ids_shared_with_p4c_catalog_stay_identical():
    """与 `engine/plan/blocked.py::RULES` 同名的 rule_id 必须字面一致（不许造近义名）。"""
    cat = _load(BLOCKED, "_fix14_blocked")
    known = set(cat.RULES)
    shared = EXPECTED_RULE_IDS & known
    assert shared, "至少要复用既有 rule_id（对齐 P4-C）"
    # 复用的这几条是 P4-C 已定义、语义等同于本模块的门的
    assert {"gate.purpose_exempt", "gate.champion_remeasure",
            "gate.direction_budget", "gate.language"} <= shared


def test_reject_helper_is_idempotent_and_keeps_original_text():
    msg = "拒绝跑：候选 x 不在队列里"
    once = loop._reject("gate.out_of_queue", msg)
    assert once == "[gate.out_of_queue] " + msg
    assert once.endswith(msg)
    assert loop._reject("gate.out_of_queue", once) == once, "重复包装必须幂等"
    assert loop._reject("", msg) == msg
    assert loop._reject("gate.bottleneck", "") == "[gate.bottleneck] "


# ---------------------------------------------------------------- 行为守（cmd_run）
def _card(tmp_path, yaml_text, bench=True, roofline=None):
    card = tmp_path / "card"
    (card).mkdir(parents=True, exist_ok=True)
    (card / "candidates.yaml").write_text(yaml_text, encoding="utf-8")
    if bench:
        (card / "bench").mkdir(exist_ok=True)
        (card / "bench" / "ab.py").write_text("# stub\n", encoding="utf-8")
    if roofline is not None:
        (card / "roofline.json").write_text(json.dumps(roofline), encoding="utf-8")
    return card


def _run(card, tags, **kw):
    ns = dict(card=card, tags=tags, force=False, skv=None, s=None, topk=None,
              nvalid=None, heads=None, rounds=3, tol=None, primary_qscale=None,
              stress_mult=None, no_acc=True, bench_std=None, deliver=None,
              report=None, e2e=None, promote_to_card=None, base_impl=None,
              analysis=None, gpu=None)
    ns.update(kw)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = loop.cmd_run(SimpleNamespace(**ns))
    return rc, buf.getvalue()


BASE = ("bottleneck:\n  bound: mixed\n  derive_evidence: 'fixture'\n"
        "directions:\n  - {id: occupancy, statement: x, status: open, refutes: 0}\n")


def test_out_of_queue_has_rule_id(tmp_path):
    card = _card(tmp_path, "candidates: []\nrefuted: []\ndirections: []\n")
    rc, out = _run(card, ["ghost"])
    assert rc == 2
    assert out.startswith("[gate.out_of_queue] 拒绝跑"), out
    assert "不在 candidates.yaml 的队列里" in out


def test_bottleneck_has_rule_id(tmp_path):
    card = _card(tmp_path, "directions:\n  - {id: occupancy, statement: x, "
                           "status: open, refutes: 0}\n"
                           "candidates:\n  - {id: c1, direction: occupancy, "
                           "status: pending}\nrefuted: []\n")
    rc, out = _run(card, ["c1"])
    assert rc == 2
    assert out.startswith("[gate.bottleneck] 拒绝跑"), out


def test_done_when_has_rule_id(tmp_path):
    card = _card(tmp_path, BASE + "candidates:\n  - {id: c1, direction: occupancy, "
                                 "status: adopted}\nrefuted: []\n")
    rc, out = _run(card, ["c1"])
    assert rc == 2
    assert out.startswith("[gate.done_when] 拒绝跑"), out


def test_action_class_rejections_have_rule_id(tmp_path):
    # ① 动作类越界
    card = _card(tmp_path, BASE + "candidates:\n  - {id: c1, direction: occupancy, "
                                  "status: pending, action_class: raise-issue-rate}\n"
                                  "refuted: []\n",
                 roofline={"bound": "memory"})
    rc, out = _run(card, ["c1"])
    assert rc == 2 and out.startswith("[gate.action_class] 拒绝跑"), out
    assert "不在允许集合" in out
    # ② 未声明 action_class（同一 rule_id，两个分支都要带）
    card = _card(tmp_path / "b", BASE + "candidates:\n  - {id: c1, direction: "
                                       "occupancy, status: pending}\nrefuted: []\n",
                 roofline={"bound": "memory"})
    rc, out = _run(card, ["c1"])
    assert rc == 2 and out.startswith("[gate.action_class] 拒绝跑"), out
    assert "未声明 action_class" in out


def test_impl_refuted_and_direction_budget_have_rule_id(tmp_path):
    card = _card(tmp_path, BASE + "candidates:\n  - {id: c1, direction: occupancy, "
                                  "status: pending, action_class: reduce-bytes}\n"
                                  "refuted:\n  - {id: c1, kind: impl, "
                                  "direction: occupancy, reason: '慢 2x'}\n")
    rc, out = _run(card, ["c1"])
    assert rc == 2 and out.startswith("[gate.impl_refuted] 拒绝重跑"), out
    # 方向预算计不了（没声明 direction）
    card = _card(tmp_path / "b", BASE + "candidates:\n  - {id: c2, status: pending, "
                                       "action_class: reduce-bytes}\nrefuted: []\n")
    rc, out = _run(card, ["c2"])
    assert rc == 2 and out.startswith("[gate.direction_budget] 拒绝跑"), out


def test_bench_adapter_and_variant_mapping_have_rule_id(tmp_path):
    card = _card(tmp_path, BASE + "candidates:\n  - {id: c1, direction: occupancy, "
                                  "status: pending, action_class: reduce-bytes}\n"
                                  "refuted: []\n", bench=False)
    rc, out = _run(card, ["c1"])
    assert rc == 2 and "[gate.bench_adapter] 拒绝跑" in out, out
    card = _card(tmp_path / "b", BASE + "candidates:\n  - {id: c1, direction: "
                                       "occupancy, status: pending, "
                                       "action_class: reduce-bytes}\nrefuted: []\n")
    rc, out = _run(card, ["c1"])
    assert rc == 2 and "[gate.variant_mapping] 拒绝跑" in out, out


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
