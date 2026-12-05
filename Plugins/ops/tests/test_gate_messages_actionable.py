# -*- coding: utf-8 -*-
"""P6（2026-12-05）：拒绝信息必须给「怎么填」，不只是「不行」。

实测 attempt-52：四道门各拒一次，agent 每次补一个字段再试，约 10 分钟耗在
猜字段上。门本身都是对的（防散弹枪式改动），但「拒了 + 让你去读文档」对
单模型 agent 等于死路 —— 它没有「读文档再回来」这个动作。

铁律：**每条拒绝信息都要带可照抄的 YAML 片段**。
这里锁住四道门，不许以后改回「只说不」。

注意 `derive_forge_disciplines` 会给「没声称收益」的候选自动补齐四字段，
所以测试必须用 `purpose=improve` 的候选（声称要拿收益 ⇒ 不派生 ⇒ 门真会开火）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import selfdev as S  # noqa: E402

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases


def _cand(**kw):
    base = {"id": "impl-hip-gemm1", "purpose": "improve",
            "direction": "native-kernel-segment"}
    base.update(kw)
    return {"candidates": [base]}


def _case_test_change_scope_missing_gives_copyable_yaml():
    probs = S.change_scope_problems(_cand(), ["impl-hip-gemm1"])
    assert probs, "缺 change_scope 必须被拒"
    msg = probs[0]
    assert "change_scope:" in msg, "必须给出可照抄的字段行"
    assert "kernels/" in msg, "样例要带具体路径，否则等于没给"


def _case_test_change_scope_multi_gives_split_example():
    probs = S.change_scope_problems(
        _cand(change_scope="kernels/a.hip：gemm1；baselines/b.py：接入"),
        ["impl-hip-gemm1"])
    assert probs, "两个改动必须被拒"
    msg = probs[0]
    assert "拆成" in msg and "-a" in msg, "必须告诉它怎么拆成多个候选"


def _case_test_expected_evidence_explains_not_a_prediction():
    probs = S.field_problems(
        _cand(change_scope="kernels/a.hip：gemm1"), ["impl-hip-gemm1"])
    msg = "\n".join(probs)
    assert "expected_evidence:" in msg
    # 必须点明「预期多快」不是证据 —— 这是 agent 最常犯的错
    assert "快 20%" in msg or "不是现象" in msg


def _case_test_precise_target_evidence_explains_coordinates():
    probs = S.field_problems(
        _cand(change_scope="kernels/a.hip：gemm1"), ["impl-hip-gemm1"])
    msg = "\n".join(probs)
    assert "precise_target_evidence:" in msg
    assert "runs/loop" in msg, "样例要指向可核对的坐标"


def _case_test_all_four_fields_have_examples():
    """四字段一起缺时，四条信息都要有可照抄样例。"""
    probs = S.field_problems(_cand(change_scope="kernels/a.hip：gemm1"),
                             ["impl-hip-gemm1"])
    assert len(probs) >= 2
    for p in probs:
        assert ":" in p, "每条都要有 YAML 字段行：%s" % p[:80]


def test_module_cases():
    run_function_cases([
        ("test_change_scope_missing_gives_copyable_yaml", _case_test_change_scope_missing_gives_copyable_yaml),
        ("test_change_scope_multi_gives_split_example", _case_test_change_scope_multi_gives_split_example),
        ("test_expected_evidence_explains_not_a_prediction", _case_test_expected_evidence_explains_not_a_prediction),
        ("test_precise_target_evidence_explains_coordinates", _case_test_precise_target_evidence_explains_coordinates),
        ("test_all_four_fields_have_examples", _case_test_all_four_fields_have_examples),
    ])
