#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纪律门（`engine/selfdev.py`）的验收测试 —— 同时是三个变异测试的固定靶。

业主规格（2026-12-02）：

  ① **基线不是「改动」**。`direction: baseline` 的候选是分母（参照物），
     纪律 1（cost_account）/ 纪律 4（change_scope）/ §10.5 四字段对它不适用。
     判据在**签名层**（`direction == "baseline"`），不是靠把文案写全绕过。

  ② `change_scope` 的改动个数**只认显式列表或分号**，句内逗号不拆：

    | 形态 | 改动数 |
    |---|---|
    | `change_scope: [a, b]`（YAML list）| 2 → 判多改动 |
    | `"a; b"` / `"a；b"`（含分号）| 2 → 判多改动 |
    | `"改 epilogue store，顺手把 tile 提到 128"`（只有逗号）| 1 → 通过 |
    | `"tile BM=128"`（无分隔符）| 1 → 通过 |

本文件对应三个变异（过程见 commit message）：

  M1 · `_is_baseline` 改回 `return False`            → `TestM1BaselineExemption` 必红
  M2 · 「列表优先」改成「一律 str 拼接再算 1」        → `TestM2ListMeansMultiple` 必红
  M3 · 把逗号加回 `_CHANGE_SPLIT`（`[;；]` → `[,;，；]`）→ `TestM3NaturalLanguageSingle` 必红

测试只断言规格（行为），不自己改实现；「能变红」由外部变异步骤验证。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


# 独立模块实例（不抢 `_engine("selfdev")` 的 sys.modules key）：
# 本文件只测纯判据函数，不需要和 loop.py 的卡上下文共享同一实例。
sd = _load("_discipline_gates_selfdev", ENGINE / "selfdev.py")


@pytest.fixture(autouse=True)
def _reset_evidence_ctx():
    """`precheck_run` 会写模块级 `_EVIDENCE_CARD`；用例之间必须清掉。"""
    sd._EVIDENCE_CARD = None
    yield
    sd._EVIDENCE_CARD = None


def _cands(*cands):
    return {"candidates": list(cands)}


def _scope_problems(scope):
    """把一条 change_scope 喂给真判据，返回 problems。"""
    return sd.change_scope_problems(
        _cands({"id": "c1", "direction": "tune", "change_scope": scope}), ["c1"])


# ═══════════════════════════════════════════════════ M1 · 基线豁免
class TestM1BaselineExemption:
    """正例：`direction: baseline` 且**完全没有** cost_account/change_scope/
    expected_evidence 的候选 → 三个纪律门全空。

    变异 M1（`_is_baseline` 改回 `return False`）下本类必须红：
    三字段都缺 → cost_account 1 条 + change_scope 1 条 + field 2 条。
    """

    BASE = {
        "id": "impl-a",
        "direction": "baseline",
        "status": "pending",
        "purpose": "performance",   # 不是 calibration：豁免只能来自 direction
        "variant": "impl-a",
    }

    def test_fixture_really_has_none_of_the_three_fields(self):
        """防假绿：夹具若偷偷写了三字段，门本来就不会报，变异也测不出来。"""
        for key in ("cost_account", "change_scope", "expected_evidence"):
            assert key not in self.BASE, "M1 夹具不该包含 %s" % key

    def test_baseline_passes_cost_account(self):
        problems, refutations = sd.cost_account_problems(_cands(self.BASE), ["impl-a"])
        assert problems == []
        assert refutations == []

    def test_baseline_passes_change_scope(self):
        assert sd.change_scope_problems(_cands(self.BASE), ["impl-a"]) == []

    def test_baseline_passes_field(self):
        assert sd.field_problems(_cands(self.BASE), ["impl-a"]) == []

    def test_baseline_passes_precheck_run(self, tmp_path):
        """集成入口：`loop.py run` 调的就是 precheck_run。"""
        pre = sd.precheck_run(tmp_path, _cands(self.BASE), ["impl-a"])
        assert pre["problems"] == []
        assert pre["refutations"] == []

    def test_non_baseline_control_is_still_rejected(self):
        """反向对照（防「门整体失效但 M1 假绿」）：去掉 direction 后三道门必须开火。"""
        cand = dict(self.BASE)
        del cand["direction"]
        cands = _cands(cand)
        p_cost, _ = sd.cost_account_problems(cands, ["impl-a"])
        p_scope = sd.change_scope_problems(cands, ["impl-a"])
        p_field = sd.field_problems(cands, ["impl-a"])
        assert p_cost, "缺 cost_account 必须报"
        assert p_scope, "缺 change_scope 必须报"
        assert p_field, "缺 expected_evidence/precise_target_evidence 必须报"


# ═══════════════════════════════════════════════ M2 · 列表 → 多改动
class TestM2ListMeansMultiple:
    """`change_scope: [a, b]`（YAML list）= 显式两个改动 → 判多改动。

    变异 M2（「列表优先」改成「一律 str 拼接再算 1」）下
    `test_two_element_list_is_rejected_as_multi_change` 必须红。
    """

    def test_two_element_list_is_rejected_as_multi_change(self):
        problems = _scope_problems(["a", "b"])
        assert len(problems) == 1
        assert "2 个改动" in problems[0]

    def test_three_element_list_is_rejected_as_multi_change(self):
        problems = _scope_problems(["a", "b", "c"])
        assert len(problems) == 1
        assert "3 个改动" in problems[0]

    def test_single_element_list_passes(self):
        assert _scope_problems(["tile BM=128"]) == []

    def test_list_element_is_not_split_again(self):
        """列表优先：元素里的分号属于这一处改动自己的描述，不再拆。"""
        assert _scope_problems(["a; b"]) == []

    def test_empty_list_is_missing_scope(self):
        problems = _scope_problems([])
        assert len(problems) == 1
        assert "缺 `change_scope`" in problems[0]

    def test_missing_scope_is_missing_scope(self):
        problems = _scope_problems(None)
        assert len(problems) == 1
        assert "缺 `change_scope`" in problems[0]


# ═══════════════════════════════════ M3 · 自然语言句 → 单改动
class TestM3NaturalLanguageSingle:
    """句内逗号不拆：只有逗号（以及 `+`/`和`）的描述算**一个**改动。

    变异 M3（把逗号加回 `_CHANGE_SPLIT`）下
    `test_sentence_with_comma_only_is_single_change` 必须红。
    """

    SENTENCE = "改 epilogue store，顺手把 tile 提到 128"

    def test_sentence_with_comma_only_is_single_change(self):
        assert _scope_problems(self.SENTENCE) == []

    def test_plain_scope_passes(self):
        assert _scope_problems("tile BM=128") == []

    def test_plus_is_not_a_separator(self):
        """规格只认列表/分号：`+` 是自然语言连接词，不拆。"""
        assert _scope_problems("Triton 4-kernel + CUDA graph 整条替换") == []

    def test_he_is_not_a_separator(self):
        assert _scope_problems("改 epilogue 和 tile") == []

    def test_semicolon_still_splits(self):
        problems = _scope_problems("tile BM=128; 改 epilogue store")
        assert len(problems) == 1
        assert "2 个改动" in problems[0]

    def test_fullwidth_semicolon_still_splits(self):
        problems = _scope_problems("tile BM=128；改 epilogue store")
        assert len(problems) == 1
        assert "2 个改动" in problems[0]

    def test_bad_natural_language_with_semicolon_is_rejected(self):
        """业主规格表里的原句：含 `；` → 按规格是 2 个改动，属**错输入**，应被拒。

        （它描述的是「整条 impl 替换」这一处改动，但用分号写成了两条 ——
        规格判 2，正确写法是不用分号。）
        """
        bad = "impl-a（Triton 4-kernel + CUDA graph；相对 base 是整条替换，非单旋钮）"
        problems = _scope_problems(bad)
        assert len(problems) == 1
        assert "2 个改动" in problems[0]

    def test_good_natural_language_without_semicolon_passes(self):
        """同一处改动的正确写法：不含分号 ⇒ 1 个改动，通过。"""
        good = "impl-a（Triton 4-kernel + CUDA graph 整条替换，相对 base 非单旋钮）"
        assert _scope_problems(good) == []
