#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P3.1：用 fake backend 单测 driver 控制流（不碰 GPU、不调 claude）。"""
import importlib.util
import json
import sys
from pathlib import Path

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    "_driver_test", str(ROOT / "Plugins/ops/engine/driver.py"))
D = importlib.util.module_from_spec(_spec)
sys.modules["_driver_test"] = D
_spec.loader.exec_module(D)

_isp = importlib.util.spec_from_file_location(
    "_iterate_test", str(ROOT / "Plugins/ops/engine/iterate.py"))
I = importlib.util.module_from_spec(_isp)
sys.modules["_iterate_test"] = I
_isp.loader.exec_module(I)


def _case_test_iterate_default_max_rounds_is_eight():
    """D1：`--max-rounds` 默认 8（目标值），0 = 跑到自然停（硬上限 100）。"""
    p = I.build_parser()
    a = p.parse_args(["-C", "Plugins/ops/skills/op-silu-mul", "iterate",
                      "--agent-cmd", "true"])
    assert a.max_rounds == I.DEFAULT_MAX_ROUNDS == 8
    a0 = p.parse_args(["-C", "x", "iterate", "--agent-cmd", "true",
                       "--max-rounds", "0"])
    assert a0.max_rounds == 0
    assert I.rounds_budget(0) == I.MAX_ROUNDS_HARD_CAP == 100
    assert I.rounds_budget(5) == 5
    assert I.is_plateau(["NEUTRAL", "NEUTRAL", "NO_WORK"])
    assert not I.is_plateau(["NEUTRAL", "KEEP", "NEUTRAL"])


def _case_test_real_mode_defaults_to_eight_rounds_but_fake_keeps_zero():
    """D1：--real 没给 --demo → 8；fake 分支的 0（打印 help）不许被改。"""
    assert D.real_rounds(None) == 8
    assert D.real_rounds(3) == 3
    assert D.main([]) == 0, "无参数仍打印 help（--demo 默认 None 没破坏它）"


def _case_test_three_rounds_produce_complete_records():
    be = D.FakeBackend()
    recs = D.iterate(be, 3, card="fake")
    assert len(recs) == 3
    for r in recs:
        assert r.workspace_commit, "缺 commit"
        assert r.claim, "缺 claim"
        assert r.cand_ms is not None and r.base_ms is not None
    assert [r.verdict for r in recs] == ["KEEP", "KEEP", "KEEP"]
    assert recs[-1].stop_reason == "rounds_done"


def _case_test_relaxed_revert_keeps_perf_regression_but_rolls_back_correctness():
    # 第 2 轮变慢（0.22 > 0.20）但正确性 ok → 保留，不 reset
    be = D.FakeBackend(times=[0.18, 0.22, 0.15])
    recs = D.iterate(be, 2, card="fake")
    assert recs[1].verdict == "NEUTRAL"
    assert be.reset_calls == []

    # 第 2 轮正确性破坏 → REVERT 且 reset 到上一轮 commit
    be2 = D.FakeBackend(fail_every=2)
    recs2 = D.iterate(be2, 2, card="fake")
    assert recs2[1].verdict == "REVERT"
    assert be2.reset_calls == ["c2"]  # 回滚到第 1 轮结束时的 head


def _case_test_pre_green_is_neutral_until_first_correctness_pass():
    be = D.FakeBackend(green_from=3)
    recs = D.iterate(be, 3, card="fake")
    assert recs[0].verdict == "NEUTRAL"
    assert recs[1].verdict == "NEUTRAL"
    assert recs[2].verdict == "KEEP"


def _case_test_plateau_stops_after_three_flat_rounds():
    be = D.FakeBackend(flat=True)          # 每轮只有 0.5% 改善 < 1.5% 噪声底
    recs = D.iterate(be, 10, card="fake")
    assert len(recs) == 3, "P3.3：连续 3 轮无提升必须停"
    assert recs[-1].stop_reason == "plateau"
    assert all(r.verdict == "NEUTRAL" for r in recs)


def _case_test_impl_fails_stops_after_consecutive_correctness_breaks():
    be = D.FakeBackend(fail_every=1)
    recs = D.iterate(be, 10, card="fake")
    assert recs[-1].stop_reason == "impl_fails"
    assert len(recs) == 3      # engine/loop.py 的 MAX_IMPL_FAILS（单一真源）


def _case_test_prompt_contains_structured_feedback_and_refuted_directions():
    be = D.FakeBackend()
    recs = D.iterate(be, 2, card="fake")
    prompt = D.render_student_prompt(recs, "fake")
    for key in ("verdict", "vs_base", "refuted_directions", "claim"):
        assert key in prompt, "prompt 缺 %s" % key
    assert "fusion-boundary" in prompt
    # 第一轮 prompt 明确说只写实现、不要自己测
    assert "不要在会话里自己跑 bench" in D.render_student_prompt([], "fake")


def _case_test_noop_changes_are_invalid_and_never_keep():
    """agent 没改任何 agent 路径 → INVALID_NOOP，不 KEEP、不晋升、立即停。"""
    be = D.FakeBackend(noop=True)
    recs = D.iterate(be, 3, card="fake")
    assert recs[0].verdict == "INVALID_NOOP"
    assert all(r.verdict != "KEEP" for r in recs)
    assert len(recs) == D.MAX_NOOP and recs[-1].stop_reason == "noop"
    assert be.reset_calls == ["c1", "c1"]      # 空提交被丢弃


def _case_test_engine_outputs_do_not_count_as_agent_changes():
    """memory/ results/ .artifacts/ 是引擎写的，不算 agent 改动。"""
    assert D.agent_changes(["memory/ledger.jsonl", "results/bench_std.json"]) == []
    assert D.agent_changes(["Plugins/ops/skills/op-x/_common.py"]) == [
        "Plugins/ops/skills/op-x/_common.py"]


def _case_test_noise_floor_uses_same_generation_spread():
    assert D.noise_floor_from([0.99]) == D.NOISE_FLOOR          # 只有一个值 → 地板
    assert abs(D.noise_floor_from([0.99, 0.94]) - 0.05) < 1e-9  # spread 0.05 > 1.5%
    assert D.noise_floor_from([0.99, 0.985]) == D.NOISE_FLOOR   # spread 0.5% → 地板


def _case_test_repeat_spread_raises_noise_floor():
    """R1：噪声底来自**同 job 重复测量**的 spread，不是跨轮比值。"""
    # 同一次 job 重复 3 次，spread=5% ⇒ 2.5% 的改善判 NEUTRAL
    be = D.FakeBackend(times=[0.192, 0.192, 0.192], noise=0.05)
    recs = D.iterate(be, 2, card="fake")
    assert recs[0].noise_floor == 0.05
    assert recs[0].verdict == "NEUTRAL"
    # 对照：噪声 0 → 5% 改善判 KEEP
    be2 = D.FakeBackend(times=[0.190], noise=0.0)
    assert D.iterate(be2, 1, card="fake")[0].verdict == "KEEP"


def _case_test_docs_and_config_are_not_agent_changes():
    """接受标准：只改 ledger.md → INVALID_NOOP；改 _common.py → 非空。"""
    assert D.agent_changes(["Plugins/ops/skills/op-x/ledger.md"]) == []
    assert D.agent_changes(["Plugins/ops/skills/op-x/variants.yaml"]) == []
    assert D.agent_changes(["Plugins/ops/skills/op-x/candidates.yaml"]) == []
    assert D.agent_changes(["Plugins/ops/skills/op-x/_common.py"]) == [
        "Plugins/ops/skills/op-x/_common.py"]
    assert D.agent_changes(["Plugins/ops/skills/op-x/kernels/a.hip",
                            "Plugins/ops/skills/op-x/bench/ab.py"]) != []


def _case_test_agent_touching_engine_is_tampering():
    """P1-4：agent 改 engine/ 下的文件 = 改"用来测它的尺子" → TAMPERED + 回滚 + 停。"""
    be = D.FakeBackend(tamper=True)
    recs = D.iterate(be, 3, card="fake")
    assert len(recs) == 1
    assert recs[0].verdict == "TAMPERED"
    assert recs[0].stop_reason == "tampered"
    assert be.reset_calls == ["c1"]


def _case_test_no_gain_is_not_a_correctness_failure():
    """relaxed-revert：没收益 ≠ 实现坏了；只有 REJECTED_ACCURACY 才回滚。"""
    assert D.correctness_of_decision("REJECTED_NO_GAIN") is True
    assert D.correctness_of_decision("INCONCLUSIVE") is True
    assert D.correctness_of_decision("CALIBRATION_ONLY") is True
    assert D.correctness_of_decision("ACCEPTED_BITEXACT") is True
    assert D.correctness_of_decision("REJECTED_ACCURACY") is False
    assert D.correctness_of_decision("ERROR") is False
    assert D.correctness_of_decision(None) is False


def _case_test_queue_empty_is_no_work_without_spawning_agent():
    """P0-2：没有未实现候选 → NO_WORK + queue_empty，且**不调 agent**。"""
    be = D.FakeBackend(work=False)
    recs = D.iterate(be, 3, card="fake")
    assert len(recs) == 1
    assert recs[0].verdict == "NO_WORK"
    assert recs[0].stop_reason == "queue_empty"
    assert be.agent_calls == [], "队列空时不许起 agent 子进程"


def _case_test_same_candidate_is_never_dispatched_twice():
    """HEALTHCHECK P1-4：队列只有 1 条候选时，第 2 轮必须 NO_WORK。

    实测症状：候选的 `variant` 与 agent 新起的变体名不同 → `next_candidate`
    永远返回同一条 → 第 2/3 轮叫 agent 空转 20 分钟。修法是 driver 持有
    "派过的 id" 并传给 backend（`exclude`）。
    """
    be = D.FakeBackend(queue=1)
    recs = D.iterate(be, 3, card="fake")
    assert len(be.agent_calls) == 1, "同一个候选不许派第二轮"
    assert len(recs) == 2
    assert recs[0].candidate == "fake-1"
    assert recs[1].verdict == "NO_WORK"
    assert recs[1].stop_reason == "queue_empty"


def _case_test_records_carry_candidate_id():
    be = D.FakeBackend(queue=2)
    recs = D.iterate(be, 2, card="fake")
    assert [r.candidate for r in recs] == ["fake-1", "fake-2"]


def _case_test_run_json_is_the_machine_contract():
    """S2：驱动方只读 `run --json` 的末行，不解析中文文案、不 glob 账本。"""
    out = ("合计判定：ACCEPTED_BITEXACT（可声称）\n"
           "下一步：先给候选补 done_when\n"
           + json.dumps({"records": {"fa-rms-mr2": {"cand_ms": 0.14}},
                         "worst": "ACCEPTED_BITEXACT"}))
    d = D.EngineEvaluator._parse_run_json(out)
    assert d["records"]["fa-rms-mr2"]["cand_ms"] == 0.14
    assert D.EngineEvaluator._parse_run_json("只有中文，没有 JSON") == {}


def test_realbackend_exposes_system_prompt_contract(tmp_path):
    """全局角色契约必须通过 env 传给 agent wrapper。"""
    be = D.RealBackend(tmp_path, "Plugins/ops/skills/x", "tag", "true", gpu=0)
    assert be.env["OPS_WS"] == str(tmp_path.resolve())
    assert be.env["OPS_SYSTEM_PROMPT_FILE"].endswith("system_student.md")
    assert be.env["OPS_ENV_FILE"]


def _case_test_stop_reason_is_persisted_by_on_round():
    """逐轮落盘必须带 stop_reason（此前先 on_round 再赋值 → 磁盘上永远是 None）。"""
    saved = []
    be = D.FakeBackend()
    recs = D.iterate(be, 3, card="fake", on_round=lambda r: saved.append({
        "iter": r.iter, "stop": r.stop_reason, "verdict": r.verdict}))
    assert [s["stop"] for s in saved] == [None, None, "rounds_done"], saved
    assert recs[-1].stop_reason == "rounds_done"


def test_candidates_loader_accepts_bare_list(tmp_path):
    """裸 list 的 candidates.yaml（4 张卡是这种布局）不许让 next_candidate 崩。

    此前 backends 直接 yaml.safe_load 后 `.get("candidates")`，实测抛
    `'list' object has no attribute 'get'`；归一化只在 engine/card.py。
    """
    import yaml
    card = tmp_path / "op-fake"
    card.mkdir()
    (card / "candidates.yaml").write_text(
        yaml.safe_dump([{"id": "c1", "status": "pending", "variant": "v1"}]),
        encoding="utf-8")
    import backends
    d = backends._load_candidates(card)
    assert d["candidates"][0]["id"] == "c1"


def _case_test_no_work_record_carries_queue_diagnosis():
    """NO_WORK 的 change 要能回答"为什么没得派"，否则只能人去翻卡。"""
    class B(D.FakeBackend):
        def queue_summary(self, exclude=()):
            return {"total": 3, "implemented": 1, "no_variant": 2,
                    "blocked": 0, "pending_runnable": 0}

    be = B(work=False)
    recs = D.iterate(be, 3, card="fake")
    assert recs[0].verdict == "NO_WORK"
    assert "缺 variant 2" in recs[0].change, recs[0].change
    assert be.agent_calls == []


def _case_test_queue_summary_honors_exclude():
    """NO_WORK 的诊断不能自相矛盾：本次已派过的候选不算"可派"。"""
    class B(D.FakeBackend):
        calls = []

        def queue_summary(self, exclude=()):
            B.calls.append(set(exclude))
            return {"total": 2, "implemented": 1, "no_variant": 0,
                    "blocked": 0, "pending_runnable": 0,
                    "dispatched": len(exclude)}

        def next_candidate(self, exclude=()):
            return None if len(self.issued) >= 1 else super().next_candidate(exclude)

    be = B()
    recs = D.iterate(be, 3, card="fake")
    assert recs[1].verdict == "NO_WORK"
    assert B.calls and B.calls[-1] == {"fake-1"}, B.calls
    assert "本次已派 1" in recs[1].change


def test_ledger_written_only_for_real_cards(tmp_path):
    """D4 的账：有 card 目录（真 backend）才写；假 backend 绝不写。

    写进真卡的假轮次会被 scorecard 当轮次计数 —— 那是造假。
    """
    card = tmp_path / "op-fake"
    card.mkdir()

    class Realish(D.FakeBackend):
        def __init__(self):
            super().__init__()
            self.card = card

    D.iterate(Realish(), 2, card="op-fake")
    text = (card / "ledger.md").read_text(encoding="utf-8")
    assert text.count("### 轮 ") == 2
    assert text.count("adopt") >= 2          # 两轮 KEEP → adopt
    assert "##" not in text.split("\n### ")[0].split("迭代台账")[0]  # 标题层级不混淆

    # FakeBackend 没有 .card → 不写
    plain = D.FakeBackend()
    D.iterate(plain, 2, card="demo")
    assert not (tmp_path / "ledger.md").exists()


def test_ledger_marks_no_work_as_stalled(tmp_path):
    card = tmp_path / "op-fake"
    card.mkdir()

    class Realish(D.FakeBackend):
        def __init__(self):
            super().__init__(work=False)
            self.card = card

    D.iterate(Realish(), 3, card="op-fake")
    text = (card / "ledger.md").read_text(encoding="utf-8")
    assert "stalled" in text and "adopt" not in text
    assert text.count("### 轮 ") == 1


def test_module_cases():
    run_function_cases([
        ("test_iterate_default_max_rounds_is_eight", _case_test_iterate_default_max_rounds_is_eight),
        ("test_real_mode_defaults_to_eight_rounds_but_fake_keeps_zero", _case_test_real_mode_defaults_to_eight_rounds_but_fake_keeps_zero),
        ("test_three_rounds_produce_complete_records", _case_test_three_rounds_produce_complete_records),
        ("test_relaxed_revert_keeps_perf_regression_but_rolls_back_correctness", _case_test_relaxed_revert_keeps_perf_regression_but_rolls_back_correctness),
        ("test_pre_green_is_neutral_until_first_correctness_pass", _case_test_pre_green_is_neutral_until_first_correctness_pass),
        ("test_plateau_stops_after_three_flat_rounds", _case_test_plateau_stops_after_three_flat_rounds),
        ("test_impl_fails_stops_after_consecutive_correctness_breaks", _case_test_impl_fails_stops_after_consecutive_correctness_breaks),
        ("test_prompt_contains_structured_feedback_and_refuted_directions", _case_test_prompt_contains_structured_feedback_and_refuted_directions),
        ("test_noop_changes_are_invalid_and_never_keep", _case_test_noop_changes_are_invalid_and_never_keep),
        ("test_engine_outputs_do_not_count_as_agent_changes", _case_test_engine_outputs_do_not_count_as_agent_changes),
        ("test_noise_floor_uses_same_generation_spread", _case_test_noise_floor_uses_same_generation_spread),
        ("test_repeat_spread_raises_noise_floor", _case_test_repeat_spread_raises_noise_floor),
        ("test_docs_and_config_are_not_agent_changes", _case_test_docs_and_config_are_not_agent_changes),
        ("test_agent_touching_engine_is_tampering", _case_test_agent_touching_engine_is_tampering),
        ("test_no_gain_is_not_a_correctness_failure", _case_test_no_gain_is_not_a_correctness_failure),
        ("test_queue_empty_is_no_work_without_spawning_agent", _case_test_queue_empty_is_no_work_without_spawning_agent),
        ("test_same_candidate_is_never_dispatched_twice", _case_test_same_candidate_is_never_dispatched_twice),
        ("test_records_carry_candidate_id", _case_test_records_carry_candidate_id),
        ("test_run_json_is_the_machine_contract", _case_test_run_json_is_the_machine_contract),
        ("test_stop_reason_is_persisted_by_on_round", _case_test_stop_reason_is_persisted_by_on_round),
        ("test_no_work_record_carries_queue_diagnosis", _case_test_no_work_record_carries_queue_diagnosis),
        ("test_queue_summary_honors_exclude", _case_test_queue_summary_honors_exclude),
    ])
