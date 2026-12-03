#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`engine/state_machine.py` 的骨架用例（**不跑 GPU、不调 LLM、不写仓库**）。

## 这组用例防的是什么

状态机要修的是「**节点没有出口条件**」：6 个死锁、flip-flop、无限重试、被
SIGKILL 砍死。所以这里的重点几乎全是**反向**：

  · 硬门不过就 **blocked 且不前进**（不是"跳过继续"）；
  · 剔除 **`ABLATING` 里 blocked 记 skipped、链继续**（★ 修孤儿契约）；
  · 重试必须**有上限**（>3 → FAILED），否则就是换了个名字的无限循环；
  · **五个出口**都要能命中，尤其 `budget_85pct` —— 真臂实测 100% 被 -9 砍死，
    `report.md` 都没时间生成；
  · `dry_run` **真的不执行任何命令**（reviewer 的主要验证手段）；
  · 断点续跑（每步落盘 → 重载 → 从原 step 继续）。

## 为什么用 monkeypatch 打 `_plan_next`

`plan_next` 的 12 类判定由 `nextstep` 自有测试覆盖。状态机的契约是「**怎么走**」，
不是「判什么」，所以这里把它替换成**受控序列**，才能逐个验出口条件。
节点里的执行器（`_run_cmd`）同样打桩：单测**绝不允许**真跑 bench。
"""
import importlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SM_PATH = REPO / "Plugins" / "ops" / "engine" / "state_machine.py"

#: 测试卡必须带的骨架（`nextstep.card_problems` 只认这三件）
CARD_FILES = ("candidates.yaml", "_common.py", "bench/ab.py")


# ---------------------------------------------------------------- 加载 / 夹具

def _load_sm():
    """按路径加载 state_machine（与 loop.py::_engine 同一套 key 规则）。

    必须先挂 `sys.modules` 再 exec：`@dataclass` 在 Py3.10 会按
    `cls.__module__` 回查 `sys.modules`，不挂就 AttributeError。
    """
    key = "_ops_engine_state_machine"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, str(SM_PATH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[key]
        raise
    return mod


sm = _load_sm()


def make_card(tmp_path, *, name="op-fixture", roofline=True, methods=False,
              receipt=True):
    """造一张最小卡（只落 tmp_path，**不碰仓库真卡**）。"""
    card = tmp_path / name
    (card / "bench").mkdir(parents=True)
    (card / "runs" / "loop").mkdir(parents=True)
    (card / "_common.py").write_text(
        'VARIANTS = ("v-base", "v-impl")\n', encoding="utf-8")
    (card / "bench" / "ab.py").write_text("# fake adapter\n", encoding="utf-8")
    cand = {
        "defaults": {"base": "v-base", "rounds": 3},
        "directions": [{"id": "d1", "statement": "x", "status": "open",
                        "refutes": 0}],
        "candidates": [{"id": "v-impl", "direction": "d1",
                        "status": "pending", "variant": "v-impl"}],
    }
    if methods:
        cand["methods"] = [{"id": "m1", "statement": "a"},
                           {"id": "m2", "statement": "b"}]
    (card / "candidates.yaml").write_text(
        _dump_yaml(cand), encoding="utf-8")
    if roofline:
        (card / "roofline.json").write_text(json.dumps({
            "schema": 1, "card": name, "shape": "pub-2048",
            "binding": "occupancy", "bound": "mixed",
            "layer": "implementation", "achievable_tf": 213.9,
            "achieved_tf": 89.67, "remaining": 0.55,
            # 硬门要求 pmc_crosscheck 有值（A2 自洽门）
            "pmc_crosscheck": {"likely_limiter": "vgpr", "lds_match": False},
        }), encoding="utf-8")
    if receipt:
        (card / "runs" / "loop" / "20261203.jsonl").write_text(
            json.dumps(_record(name)) + "\n", encoding="utf-8")
    return card


def _dump_yaml(obj):
    """最小 YAML 落盘（容器里有 PyYAML；这里仍走 yaml 以免手写格式错）。"""
    import yaml
    return yaml.safe_dump(obj, allow_unicode=True, sort_keys=False)


def _record(card_name, ms=0.2, decision="ACCEPTED_BITEXACT",
            mode="event_batched"):
    """一条**可被 `decisions.is_accepted` 接受**的账本记录（含五元组）。"""
    return {
        "ts": "2026-12-03T10:00:00", "card": card_name, "tag": "v-impl",
        "cand_ms": ms, "base_ms": 0.3, "decision": decision, "claim": "PASS",
        "significant": True, "measure_mode": mode, "acc": {"max_ulp": 0.5},
        "caliber": {"sha256": "x"}, "code": {"impl_sha256": "y"},
        "env": {"sclk_mhz": 1}, "window": {"contention": "clean"},
        "denominator": {"variant": "v-base"},
        "shape": {"shape": "pub-2048", "_name": "pub-2048"},
    }


def set_plan(monkeypatch, seq):
    """把 `_plan_next` 换成**受控序列**（最后一个值会被重复返回）。

    `seq` 的元素是 `{task_type, cmd, blocked_by}`；也可以传可调用对象
    `fn(card) -> dict` 做动态判定。
    """
    if callable(seq):
        monkeypatch.setattr(sm, "_plan_next", seq)
        return
    items = [{"cmd": "echo step-%d" % i,
              "blocked_by": [], **dict(x)} for i, x in enumerate(seq)]
    state = {"i": 0}

    def _fake(card):
        i = min(state["i"], len(items) - 1)
        state["i"] += 1
        return dict(items[i])

    monkeypatch.setattr(sm, "_plan_next", _fake)


def no_exec(monkeypatch):
    """把真执行器换成**爆炸桩**：任何真跑命令都会让用例失败。"""
    calls = []

    def _boom(cmd):
        calls.append(cmd)
        raise AssertionError("dry_run 下不许执行真实命令：%r" % (cmd,))

    monkeypatch.setattr(sm, "_run_cmd", _boom)
    return calls


def fake_exec(monkeypatch, rc=0, tail="", on_call=None):
    """执行器打桩（记录命令，返回给定 rc）。"""
    calls = []

    def _fake(ctx, cmd):
        calls.append(cmd or "")
        if on_call is not None:
            on_call(ctx, cmd)
        return rc, tail

    monkeypatch.setattr(sm, "_run_cmd", _fake)
    return calls


# ================================================================ ① 正常推进

def test_init_advances_to_baseline(tmp_path, monkeypatch):
    """INIT 骨架齐 → 正常推进到 BASELINE（每步落盘）。"""
    card = make_card(tmp_path)
    set_plan(monkeypatch, [{"task_type": "card"}, {"task_type": "ab_test"}])
    no_exec(monkeypatch)

    r = sm.run(card, dry_run=True, max_steps=1, max_iterations=3)

    assert r["history"][0]["step"] == "INIT"
    assert r["history"][0]["ok"] is True
    assert r["step"] == "BASELINE"          # 推进后停在 BASELINE（只走了 1 步）
    # 每步都落盘（断点续跑的前提）
    assert Path(r["state_path"]).is_file()
    doc = json.loads(Path(r["state_path"]).read_text(encoding="utf-8"))
    assert doc["step"] == "BASELINE"
    assert doc["schema"] == sm.SCHEMA


# ================================================================ ② 硬门

def test_profiling_gate_blocks_without_roofline(tmp_path, monkeypatch):
    """PROFILING 硬门：无 roofline.json → blocked，**不前进**。"""
    card = make_card(tmp_path, roofline=False)
    set_plan(monkeypatch, [{"task_type": "analyze"}])
    no_exec(monkeypatch)

    ctx = sm.new_state(card, max_iterations=3)
    ctx.step = sm.Step.PROFILING
    sm.save_state(card, ctx)

    r = sm.run(card, dry_run=True, max_steps=5, max_iterations=3)

    assert r["step"] == "PROFILING", "硬门不过时不许前进"
    assert r["blocked"] and "roofline" in r["blocked"]
    # history 里要留下 blocked 证据（可审计）
    assert r["history"][-1]["blocked"] == r["blocked"]
    # 落盘的 blocked 与返回值一致
    doc = json.loads(Path(r["state_path"]).read_text(encoding="utf-8"))
    assert doc["blocked"] == r["blocked"]


def test_profiling_gate_requires_pmc_crosscheck(tmp_path, monkeypatch):
    """A2 自洽门：roofline 存在但没 pmc_crosscheck → 也 blocked。"""
    card = make_card(tmp_path)
    (card / "roofline.json").write_text(json.dumps({
        "binding": "occupancy", "bound": "mixed", "layer": "implementation",
    }), encoding="utf-8")
    no_exec(monkeypatch)

    ctx = sm.new_state(card)
    ctx.step = sm.Step.PROFILING
    sm.save_state(card, ctx)
    r = sm.run(card, dry_run=True, max_steps=2)

    assert r["step"] == "PROFILING"
    assert "pmc_crosscheck" in (r["blocked"] or "")


# ================================================================ ③/④ 评测分叉

def _eval_ctx(card, *, must_beat=None, iteration=1, max_iterations=3):
    """把状态摆到 EVALUATING（**评测还没跑**，target_met 由节点自己判）。

    为什么要真给 `must_beat`：EVALUATING 节点在 dry_run 下也会 `_refresh_evidence`
    并按 `must_beat` **重新判** —— 直接塞一个 `ctx.target_met=True` 会被节点
    覆写（这是对的：达标与否不许由外部口述）。所以这里写题面
    `definition.json`，让判据走真链路。
    """
    if must_beat:
        (card / "definition.json").write_text(
            json.dumps({"must_beat": must_beat}), encoding="utf-8")
    ctx = sm.new_state(card, max_iterations=max_iterations)
    ctx.step = sm.Step.EVALUATING
    ctx.iteration = iteration
    ctx.branches = [{"id": "v-impl"}]
    ctx.last_eval = {"why": "上一轮：pub-2048 未达标"}
    sm.save_state(card, ctx)
    return ctx


def test_evaluating_target_met_routes_ablating(tmp_path, monkeypatch):
    """EVALUATING 达标 → ABLATING（不是 FINISHED：归因链还没走）。"""
    card = make_card(tmp_path)
    # 账本里最好 0.2 ms，门槛 0.25 → 达标
    _eval_ctx(card, must_beat={"pub-2048": 0.25})
    set_plan(monkeypatch, [{"task_type": "ablate"}])
    no_exec(monkeypatch)

    r = sm.run(card, dry_run=True, max_steps=1, max_iterations=3)

    assert r["step"] == "ABLATING", "达标后去归因，不是直接 FINISHED"
    assert r["iteration"] == 1
    assert r["target_met"] is True


def test_evaluating_not_met_back_to_analyzing_and_retry(tmp_path, monkeypatch):
    """EVALUATING 不达标 → 回 ANALYZING，且 retry +1、记录 failed_plans。

    `iteration=1`（已完成第 1 轮）→ 按决策 2 不满 2 的倍数，回 ANALYZING。
    """
    card = make_card(tmp_path)
    # 账本里最好 0.2 ms，门槛 0.19 → **不达标**（0.2 ≥ 0.19）
    _eval_ctx(card, must_beat={"pub-2048": 0.19}, iteration=1)
    set_plan(monkeypatch, [{"task_type": "implement"}])
    no_exec(monkeypatch)

    r = sm.run(card, dry_run=True, max_steps=1, max_iterations=3)

    assert r["target_met"] is False
    assert r["step"] == "ANALYZING"
    assert r["retry"].get("ANALYZING") == 1
    assert r["iteration"] == 2
    assert r["failed_plans"], "失败方案必须记账（喂给下一轮 ANALYZING，防重复）"


def test_even_iteration_forces_profiling(tmp_path, monkeypatch):
    """决策 2：`iteration % 2 == 0` 失败后**强制回 PROFILING** 一次。

    防「基于错数据分析」（LDS/VGPR 矛盾那类）：profiling 本身可能错了。
    """
    card = make_card(tmp_path)
    _eval_ctx(card, must_beat={"pub-2048": 0.19}, iteration=2)
    no_exec(monkeypatch)

    r = sm.run(card, dry_run=True, max_steps=1, max_iterations=5)

    assert r["step"] == "PROFILING"
    assert r["iteration"] == 3


# ================================================================ ⑤ 重试上限

def test_retry_over_limit_fails(tmp_path, monkeypatch):
    """retry > 3 → FAILED（**防无限循环**：这是状态机存在的理由之一）。"""
    card = make_card(tmp_path)
    ctx = sm.new_state(card)
    ctx.step = sm.Step.EVALUATING
    ctx.branches = [{"id": "v-impl"}]
    ctx.retry = {"EVALUATING": 4}          # 已超上限
    sm.save_state(card, ctx)
    no_exec(monkeypatch)

    r = sm.run(card, dry_run=True, max_steps=10)

    assert r["step"] == "FAILED"
    assert r["blocked"] or r["reason"], "判死必须写明原因"


def test_node_failure_retries_then_fails(tmp_path, monkeypatch):
    """节点反复失败：**原地重试**，第 4 次判 FAILED（不许前进）。"""
    card = make_card(tmp_path)          # 卡骨架完整 → INIT 会成功
    set_plan(monkeypatch, [{"task_type": "ab_test"}])
    fake_exec(monkeypatch, rc=1, tail="boom")     # 之后每步都失败

    r = sm.run(card, dry_run=False, max_steps=12, max_iterations=5)

    assert r["step"] == "FAILED"
    # INIT 成功一次，BASELINE 连续失败 → 第 4 次判死（`retry > 3`）
    assert r["retry"].get("BASELINE") == 4
    assert "BASELINE" in (r["blocked"] or "")
    # 失败不许推进（除 INIT 外只有 BASELINE 反复出现，没有 PROFILING）
    steps = [h["step"] for h in r["history"]]
    assert "PROFILING" not in steps, "失败时不许前进到下一步"
    assert r["terminated"] and r["terminated"]["best_effort"] is True


# ================================================================ ⑥ ★ 死锁

def test_ablating_blocked_is_skipped_not_stuck(tmp_path, monkeypatch):
    """★ `ABLATING` 里 blocked **记 skipped，链继续**（修孤儿契约的核心）。

    形态与业主给的伪代码一致：plan_next 判到 ablate 且 `blocked_by` 非空
    → 不许 `return` 堵死，必须记 skipped 并继续问 isa。
    """
    card = make_card(tmp_path)
    ctx = sm.new_state(card)
    ctx.step = sm.Step.ABLATING
    ctx.target_met = True
    sm.save_state(card, ctx)
    # 本用例只验**「blocked 记 skipped、不堵链」**这一条契约，
    # 所以把节点层的前置判据打空（它由下一个用例单独覆盖）。
    monkeypatch.setattr(sm, "_ablating_skip_reason", lambda ctx, task: "")
    # ablate blocked → 下一个是 isa（可做）
    set_plan(monkeypatch, [
        {"task_type": "ablate", "blocked_by": ["缺 candidates.yaml 的 methods: 段"]},
        {"task_type": "isa", "cmd": "echo isa"},
    ])
    no_exec(monkeypatch)

    r = sm.run(card, dry_run=True, max_steps=4, max_iterations=2)

    assert r["done_tasks"].get("ablate") == "skipped", "blocked 必须记成 skipped"
    assert any(x["task"] == "ablate" for x in r["skipped"]), \
        "skipped 里必须留证（不许静默跳过）"
    assert "methods" in r["skipped"][0]["why"]
    # ★ 链继续：isa 被真正执行（不是停在 ablate）
    assert r["done_tasks"].get("isa") is True


def test_ablating_finishes_when_chain_done(tmp_path, monkeypatch):
    """归因链走完 → FINISHED（有终止，不卡死）。

    模拟 plan_next 已不再看归因链（返回链外 task）：剩下的全记 skipped。
    """
    card = make_card(tmp_path)
    ctx = sm.new_state(card)
    ctx.step = sm.Step.ABLATING
    ctx.target_met = True
    sm.save_state(card, ctx)
    set_plan(monkeypatch, [{"task_type": "deliver"}])
    no_exec(monkeypatch)

    r = sm.run(card, dry_run=True, max_steps=10, max_iterations=2)

    assert r["step"] == "FINISHED"
    assert r["steps"] <= 2, "必须**有界**终止（不许反复问同一个 task）"
    skipped = {s["task"] for s in r["skipped"]}
    assert {"ablate", "isa", "paired", "claim", "promote"} <= skipped


def test_ablating_no_methods_card_terminates(tmp_path, monkeypatch):
    """★ 无 `methods:` 的卡：跑到 ABLATING **必须有终止**（不卡死）。

    与上一条的区别：这里不注入 plan_next，用**真** `plan_next` 判一张没有
    `methods:` 的卡（真实死锁形态）。断言只看「有终止 + ablate 有交代」，
    不断言它一定判成哪个 task —— 那是 nextstep 的契约，不是状态机的。
    """
    card = make_card(tmp_path, methods=False)
    ctx = sm.new_state(card)
    ctx.step = sm.Step.ABLATING
    ctx.target_met = True
    sm.save_state(card, ctx)
    no_exec(monkeypatch)

    r = sm.run(card, dry_run=True, max_steps=12, max_iterations=2)

    assert r["step"] in ("FINISHED", "FAILED"), "必须终止（这是本用例的全部意义）"
    chain = ("ablate", "isa", "paired", "claim", "promote")
    assert any(t in r["done_tasks"] for t in chain) or r["skipped"], \
        "归因链要有交代（done 或 skipped），不许无声无息地停"


def test_ablating_stuck_product_is_failed_not_looping(tmp_path, monkeypatch):
    """★ 归因链"跑了但没落地" → **判死**（reason=chain_stuck），不许原地空转。

    真实形态：`loop.py ablate` 返回 ok，但全是 `all_missing`（一个改动都没有
    消融件）→ `ablate_state.done=False` → plan_next 永远推 ablate。旧实现要么
    无限重试到被 SIGKILL，要么永远停不下。这里必须**有界判死并写明原因**。
    """
    card = make_card(tmp_path)
    ctx = sm.new_state(card)
    ctx.step = sm.Step.ABLATING
    ctx.target_met = True
    ctx.done_tasks = {"ablate": True}      # 已"执行过"，但 plan_next 仍推它
    sm.save_state(card, ctx)
    set_plan(monkeypatch, [{"task_type": "ablate", "cmd": "echo ablate"}])
    no_exec(monkeypatch)

    r = sm.run(card, dry_run=False, max_steps=10, max_iterations=2)

    assert r["step"] == "FAILED"
    assert r["reason"] == "chain_stuck"
    assert r["state"]["chain_stuck"] == "ablate"
    assert "ablate" in (r["blocked"] or "")
    assert r["steps"] <= 2, "必须**有界**判死，不许反复问同一个 task"
    # 归因链要留下交代（跑过的 + 跳过的）
    assert r["done_tasks"].get("ablate") is True


def test_ablating_dry_run_stuck_finishes_cleanly(tmp_path, monkeypatch):
    """dry-run 下同一形态**不算死锁**（dry-run 本就不落产物）→ 干净收尾。"""
    card = make_card(tmp_path)
    ctx = sm.new_state(card)
    ctx.step = sm.Step.ABLATING
    ctx.target_met = True
    ctx.done_tasks = {"ablate": True}
    sm.save_state(card, ctx)
    set_plan(monkeypatch, [{"task_type": "ablate"}])
    no_exec(monkeypatch)

    r = sm.run(card, dry_run=True, max_steps=10, max_iterations=2)

    assert r["step"] == "FINISHED"
    assert r["reason"] == "target_met"


# ================================================================ ⑦ dry_run

def test_dry_run_executes_nothing(tmp_path, monkeypatch):
    """`dry_run` **真的不执行命令**（reviewer 的主要验证手段）。

    打桩的执行器一旦被调用就 AssertionError；同时断言每步都记了
    「本会执行什么」（would_run）。
    """
    card = make_card(tmp_path)
    set_plan(monkeypatch, [
        {"task_type": "ab_test", "cmd": "python3 -I loop.py -C %s run v-base" % card},
        {"task_type": "analyze", "cmd": "python3 -I derive.py grouped-gemm"},
        {"task_type": "ab_test"},
    ])
    calls = no_exec(monkeypatch)           # 任何真执行都会炸

    r = sm.run(card, dry_run=True, max_steps=3, max_iterations=3)

    assert calls == [], "dry_run 不许调用执行器"
    ran = [h for h in r["history"] if h.get("would_run")]
    assert ran, "每步必须记录「本会执行什么 cmd」"
    assert all(h.get("dry_run") for h in ran)


# ================================================================ ⑧ 断点续跑

def test_resume_from_saved_state(tmp_path, monkeypatch):
    """断点续跑：存 state → 重载 → 从原 step 继续（不重跑前面的步）。"""
    card = make_card(tmp_path)
    set_plan(monkeypatch, [{"task_type": "ab_test"}])
    no_exec(monkeypatch)

    r1 = sm.run(card, dry_run=True, max_steps=2, max_iterations=3)
    step1, n1 = r1["step"], len(r1["history"])
    assert n1 == 2

    ctx = sm.load_state(card)
    assert ctx is not None
    assert str(ctx.step) == step1, "重载后的 step 必须与落盘一致"

    r2 = sm.run(card, dry_run=True, max_steps=2, max_iterations=3)
    assert len(r2["history"]) > n1, "第二次必须从原 step 继续，而不是重头再来"
    assert r2["history"][:n1] == r1["history"], "已完成的 history 不许被重写"


def test_state_save_is_deterministic(tmp_path):
    """同状态两次落盘**逐字节相同**（幂等；否则 diff 里全是噪声）。"""
    card = make_card(tmp_path)
    ctx = sm.new_state(card)
    ctx.step = sm.Step.ANALYZING
    ctx.best_ms = {"a": 1.0, "b": 2.0}
    p = sm.save_state(card, ctx)
    first = p.read_text(encoding="utf-8")
    sm.save_state(card, ctx)
    assert p.read_text(encoding="utf-8") == first


def test_corrupt_state_is_backed_up_not_silently_reset(tmp_path):
    """坏 state.json：**备份留证**，不静默当成第一轮。"""
    card = make_card(tmp_path)
    sp = sm.state_path(card)
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text("{ this is not json", encoding="utf-8")

    assert sm.load_state(card) is None
    assert not sp.exists(), "坏文件必须被挪走"
    assert list(sp.parent.glob("state.json.broken-*")), "必须留备份证据"


# ================================================================ 五个出口

def test_budget_85pct_finishes_best_effort(tmp_path, monkeypatch):
    """★ 出口 ③：预算 85% 主动收尾（真臂 100% 被 SIGKILL，什么都没留）。

    时间源打桩：第一次调用是 start，之后每次都比 85% 线更晚。
    """
    card = make_card(tmp_path)
    set_plan(monkeypatch, [{"task_type": "ab_test"}])
    no_exec(monkeypatch)

    ticks = iter([0.0] + [1000.0] * 50)   # start=0，随后时间已经飞到 1000s
    monkeypatch.setattr(sm, "_clock", lambda: next(ticks))

    r = sm.run(card, dry_run=True, max_steps=20, budget_s=100)

    assert r["step"] == "FINISHED"
    assert r["reason"] == "budget_85pct"
    assert r["terminated"]["best_effort"] is True
    assert "best_ms" in r["terminated"], "收尾必须把已有最好结果写进 state"


def test_budget_not_exhausted_does_not_stop(tmp_path, monkeypatch):
    """反向：时间没到 85% 就不许收尾（否则一启动就停，啥都验不到）。"""
    card = make_card(tmp_path)
    set_plan(monkeypatch, [{"task_type": "ab_test"}])
    no_exec(monkeypatch)
    monkeypatch.setattr(sm, "_clock", lambda: 1.0)      # 时间不动

    r = sm.run(card, dry_run=True, max_steps=2, budget_s=100)

    assert r["reason"] != "budget_85pct"
    assert len(r["history"]) == 2


def test_max_iterations_exit(tmp_path, monkeypatch):
    """出口 ①：轮次用尽 → FAILED（best_effort，保留 best_ms 供交付）。"""
    card = make_card(tmp_path)
    ctx = sm.new_state(card, max_iterations=2)
    ctx.step = sm.Step.EVALUATING
    ctx.iteration = 3                      # 已超上限
    ctx.branches = [{"id": "v-impl"}]
    sm.save_state(card, ctx)
    no_exec(monkeypatch)

    r = sm.run(card, dry_run=True, max_steps=5, max_iterations=2)

    assert r["step"] == "FAILED"
    assert r["reason"] == "max_iterations"
    assert r["terminated"]["best_effort"] is True


def test_target_met_exit_after_chain(tmp_path, monkeypatch):
    """出口 ④：达标 → 走完归因链 → FINISHED，reason=target_met。"""
    card = make_card(tmp_path)
    ctx = sm.new_state(card, max_iterations=3)
    ctx.step = sm.Step.ABLATING
    ctx.target_met = True
    sm.save_state(card, ctx)
    set_plan(monkeypatch, [{"task_type": "deliver"}])
    no_exec(monkeypatch)

    r = sm.run(card, dry_run=True, max_steps=10, max_iterations=3)

    assert r["step"] == "FINISHED"
    assert r["reason"] == "target_met"


def test_at_floor_exit(tmp_path, monkeypatch):
    """出口 ⑤：remaining < 0.10 → FINISHED（业务终止，别再折腾）。"""
    card = make_card(tmp_path)
    (card / "roofline.json").write_text(json.dumps({
        "binding": "occupancy", "bound": "mixed", "layer": "implementation",
        "t_floor_us": 100.0, "t_actual_us": 105.0, "remaining": 0.05,
        "pmc_crosscheck": {"likely_limiter": "vgpr"},
    }), encoding="utf-8")
    set_plan(monkeypatch, [{"task_type": "ab_test"}])
    no_exec(monkeypatch)

    r = sm.run(card, dry_run=True, max_steps=5, max_iterations=3)

    assert r["step"] == "FINISHED"
    assert r["reason"] == "at_floor"


# ================================================================ LLM 节点

class FakeBackend:
    """记录 prompt 的假 backend（**不调 LLM、不花钱**）。"""

    def __init__(self, reply="本轮方案：引用 binding=occupancy 做实现"):
        self.reply = reply
        self.prompts = []
        self.roles = []

    def run_agent(self, prompt, role="student"):
        self.prompts.append(prompt)
        self.roles.append(role)
        return self.reply


def test_analyzing_injects_position_block(tmp_path, monkeypatch):
    """★ LLM 冷启动补偿：prompt 必须注入「你现在在哪」（业主点 2）。

    `claude -p` 每次是新进程、无对话历史。状态机要把它不知道的东西显式写进去：
    第几轮 / 当前 Step / 上一步结果 / 已失败方案 / 当前最强 / 目标门槛。
    """
    card = make_card(tmp_path)
    ctx = sm.new_state(card, max_iterations=4)
    ctx.step = sm.Step.ANALYZING
    ctx.iteration = 2
    ctx.best_ms = {"pub-2048": 0.21}
    ctx.must_beat = {"pub-2048": 0.19}
    ctx.failed_plans = [{"plan": "调 tile", "why": "6 组全负"}]
    ctx.last_eval = {"why": "pub-2048 0.21 ≥ 0.19"}
    sm.save_state(card, ctx)
    be = FakeBackend("方向：引用 binding=occupancy 重做调度")

    r = sm.run(card, dry_run=False, max_steps=1, max_iterations=4, backend=be)

    assert r["history"][0]["step"] == "ANALYZING"
    assert r["history"][0]["position_injected"] is True
    assert be.prompts, "必须真的调了 backend"
    p = be.prompts[0]
    for must in ("你现在的位置", "当前 Step: ANALYZING", "第 2 轮",
                 "已失败方案", "目标门槛", "0.19", "BRIEF.md"):
        assert must in p, "prompt 缺 %r（冷启动补偿失效）" % must
    # 不泄题：位置块里只许有数据，不许有「瓶颈是 X / 该改 Y」的结论
    assert "该改" not in p


def test_analyzing_without_backend_fails_not_fakes(tmp_path, monkeypatch):
    """没有 backend 时 ANALYZING **不许假装成功**（宁可失败也不造假 plan）。"""
    card = make_card(tmp_path)
    ctx = sm.new_state(card, max_iterations=3)
    ctx.step = sm.Step.ANALYZING
    sm.save_state(card, ctx)
    no_exec(monkeypatch)

    r = sm.run(card, dry_run=False, max_steps=1, max_iterations=3, backend=None)

    assert r["history"][0]["ok"] is False
    assert "backend" in r["history"][0]["why"]


def test_generating_records_branches(tmp_path, monkeypatch):
    """GENERATING 产出分支才放行；EVALUATING 的硬门要求 branches 非空。"""
    card = make_card(tmp_path)
    ctx = sm.new_state(card, max_iterations=3)
    ctx.step = sm.Step.GENERATING
    ctx.plan_md = "plan 引用 binding=occupancy"
    sm.save_state(card, ctx)
    be = FakeBackend("改了 _common.py")
    no_exec(monkeypatch)

    r = sm.run(card, dry_run=False, max_steps=1, max_iterations=3, backend=be)

    assert r["history"][0]["step"] == "GENERATING"
    assert r["history"][0]["ok"] is True
    assert r["history"][0]["branches"] >= 1
    assert r["step"] == "EVALUATING"


def test_evaluating_gate_requires_branches(tmp_path, monkeypatch):
    """EVALUATING 硬门：没有分支就没有可评测对象 → blocked。"""
    card = make_card(tmp_path)
    ctx = sm.new_state(card)
    ctx.step = sm.Step.EVALUATING
    ctx.branches = []
    sm.save_state(card, ctx)
    no_exec(monkeypatch)

    r = sm.run(card, dry_run=True, max_steps=3)

    assert r["step"] == "EVALUATING"
    assert "分支" in (r["blocked"] or "")


# ================================================================ 状态文件位置

def test_state_file_lives_under_card_runs(tmp_path):
    """决策 3：`state.json` 放 `<卡>/runs/state.json`（随 attempt 复制）。"""
    card = make_card(tmp_path)
    p = sm.save_state(card, sm.new_state(card))
    assert p == card / "runs" / "state.json"
    assert p.is_file()


def test_reset_backs_up_old_state(tmp_path):
    """`--reset` 先备份再重置（**不删**历史证据）。"""
    card = make_card(tmp_path)
    ctx = sm.new_state(card)
    ctx.step = sm.Step.EVALUATING
    ctx.retry = {"ANALYZING": 2}
    sm.save_state(card, ctx)

    new_ctx, bak = sm.reset_state(card)

    assert str(new_ctx.step) == "INIT"
    assert bak is not None and Path(bak).is_file()
    assert json.loads(Path(bak).read_text(encoding="utf-8"))["step"] == "EVALUATING"


def test_reset_twice_does_not_overwrite_backup(tmp_path):
    """★ 同一秒连跑两次 `--reset`：**两份备份都要在**。

    实测踩到：纯时间戳命名在同一秒内会互相覆盖 —— 「备份被覆盖」等于证据丢失，
    比不备份更坏。
    """
    card = make_card(tmp_path)
    sm.save_state(card, sm.new_state(card))
    _, b1 = sm.reset_state(card)
    sm.save_state(card, sm.new_state(card))
    _, b2 = sm.reset_state(card)

    assert b1 and b2 and Path(b1).is_file() and Path(b2).is_file()
    assert Path(b1) != Path(b2), "两次备份必须是不同文件"


def test_describe_renders_human_readable(tmp_path):
    """人读渲染：必须能看出「第几步 / 为什么停 / 跳过什么」。"""
    card = make_card(tmp_path)
    ctx = sm.new_state(card)
    ctx.step = sm.Step.ABLATING
    ctx.skipped = [{"task": "ablate", "why": "缺 methods"}]
    ctx.done_tasks = {"ablate": "skipped"}
    txt = sm.describe(ctx)
    assert "ABLATING" in txt
    assert "ablate" in txt
    assert "缺 methods" in txt
