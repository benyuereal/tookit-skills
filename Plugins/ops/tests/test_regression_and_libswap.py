"""不劣化硬上限 + 整层换库守卫的单测（2026-12-05）。

两条都来自 attempt-46 实测：
  · 7.10x / 2.34x 两次整层换库，靠 3×MAD 才被判；1.2–1.5x 会落 INCONCLUSIVE 反复重试。
  · arm 写 kernels/moe_ops.cpp 时只有 rocblas_gemm*、没有 __global__，等于没写 kernel。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # Plugins/ops
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "hooks"))

from loop import decide                                   # noqa: E402
import ops_gate                                           # noqa: E402

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases


def _decide(base_ms, cand_ms):
    return decide({"median_ms": base_ms, "mad_ms": 0.001},
                  {"ms": cand_ms}, None, None, 0.02, "max_abs", 3.0)


def _case_test_hard_cap_rejects_at_1_5x():
    d, why = _decide(0.1575, 0.1575 * 1.52)
    assert d == "REJECTED_NO_GAIN"
    assert "硬上限" in why


def _case_test_hard_cap_rejects_attempt46_numbers():
    d, why = _decide(0.1575, 0.4396)          # 2.79x，46 的稀疏换库
    assert d == "REJECTED_NO_GAIN"
    assert "2.79x" in why


def _case_test_below_cap_still_goes_through_judge():
    d, why = _decide(0.1575, 0.1575 * 1.2)    # 1.2x 以内不触发硬上限
    assert "硬上限" not in why


def _payload(tmp, content):
    return {"tool_name": "Write", "cwd": str(tmp),
            "tool_input": {"file_path": str(tmp / "kernels" / "moe_ops.cpp"),
                           "content": content}}


def test_library_swap_blocked(tmp_path):
    st, why = ops_gate._library_swap_gate(
        _payload(tmp_path, "#include <rocblas.h>\nrocblas_gemm_ex(h, ...);\n"))
    assert st == ops_gate.BLOCK
    assert "整层换库" in why


def test_real_kernel_allowed(tmp_path):
    st, _ = ops_gate._library_swap_gate(
        _payload(tmp_path, "__global__ void gemm1(...) { rocblas_gemm_dummy(); }\n"))
    assert st == ops_gate.ALLOW


def test_non_kernel_path_ignored(tmp_path):
    st, _ = ops_gate._library_swap_gate(
        {"tool_name": "Write", "cwd": str(tmp_path),
         "tool_input": {"file_path": str(tmp_path / "engine" / "x.py"),
                        "content": "rocblas_gemm_ex()"}})
    assert st == ops_gate.ALLOW


def test_module_cases():
    run_function_cases([
        ("test_hard_cap_rejects_at_1_5x", _case_test_hard_cap_rejects_at_1_5x),
        ("test_hard_cap_rejects_attempt46_numbers", _case_test_hard_cap_rejects_attempt46_numbers),
        ("test_below_cap_still_goes_through_judge", _case_test_below_cap_still_goes_through_judge),
    ])
