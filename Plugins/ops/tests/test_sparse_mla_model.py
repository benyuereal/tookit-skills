#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sparse-mla（flash-mla 的机器模型）的测试。

为什么补这个文件（2026-12-03）：其余模型（matmul / attention_decode /
reduce_lastdim / mqa_logits / grouped_gemm）都有对应测试，
**唯独 sparse_mla 没有**。于是 c1b02a9 把 derive.py 的 cost_bound 从
「按两个地板算」改成 `r["bound"]` 时，没有任何测试发现 sparse_mla.analyze()
根本不返回 `bound` —— 于是 cost_bound 变成 None，一路静默流到
floor/propose/loop 的 bound 门。

本测试锁两件事：
  1. analyze() 必须返回 bound，且取值域与 op 引擎一致（compute/memory/mixed）；
  2. bound 必须由两个地板**算**出来 —— 两个方向都要验，不能写死常量。
"""
import importlib.util
import inspect
import unittest
from pathlib import Path

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
MODEL = REPO / "Plugins/ops/skills/op-roofline/models/sparse_mla.py"

BOUNDS = ("compute", "memory", "mixed")

# 真实卡形状（取自 op-flash-mla/shapes.yaml）：
#   decode-m32  S=32 H=16 topk=2048 d=512 —— 常规 decode，访存受限
# KV 重读量 ∝ replicate_h，算力 ∝ H，所以抬 H 能把绑定翻到 compute。
MEMORY_SHAPE = dict(S=32, H=16, topk=2048, d=512, bm=32, thr=256, bi=32, split=1)
COMPUTE_SHAPE = dict(S=32, H=256, topk=2048, d=512, bm=32, thr=256, bi=32, split=1)


def _load():
    spec = importlib.util.spec_from_file_location("_sm", str(MODEL))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class TestModelSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _load()

    def test_model_spec_contract(self):
        """derive.py 靠 MODEL_SPEC 动态分发，字段必须齐。"""
        spec = self.m.MODEL_SPEC
        for k in ("fn", "args", "peak", "bound"):
            self.assertIn(k, spec, "MODEL_SPEC 缺 %s" % k)
        self.assertEqual(spec["fn"], "analyze")
        self.assertEqual(spec["peak"], "bf16")

    def test_args_match_signature(self):
        """MODEL_SPEC.args 必须能落到 analyze 的形参上。

        **按归一化名字比**（不是原样比）：derive.py::_call_generic 用
        `_norm_param_name`（小写 + 去尾部 `_`）把 args 映射到签名，所以
        本模型声明小写 `s`/`h`、签名写成大写 `S`/`H` 是有意为之且能跑通
        （实测 `derive.py sparse-mla --json --s 32` rc=0）。
        这里锁的契约是「能喂进去」，不是「大小写必须一样」。
        """
        sig = inspect.signature(self.m.analyze)
        norm = {str(k).strip().lower().rstrip("_"): k for k in sig.parameters}
        for a in self.m.MODEL_SPEC["args"]:
            key = str(a).strip().lower().rstrip("_")
            self.assertIn(key, norm,
                          "MODEL_SPEC.args 里的 %r 归一化后落不到 analyze 签名上" % a)


class TestBoundIsReturned(unittest.TestCase):
    """analyze 的返回值必须带 bound —— 下游一切「卡在哪」的判断都读它。

    防的回归：c1b02a9 让 derive.py 读 r["bound"]，而 sparse_mla 不返回它，
    于是 roofline.json 的 cost_bound=None，explore 的 roof 没有绑定结论
    （explore 的测试因此红过一次）。null 在这里不是「未知」，是**漏算**。
    """

    @classmethod
    def setUpClass(cls):
        cls.m = _load()

    def _case_test_bound_key_present(self):
        r = self.m.analyze(**MEMORY_SHAPE)
        self.assertIn("bound", r,
                      "analyze() 没返回 bound：derive.py 的 cost_bound 会变成 None")
        self.assertIn(r["bound"], BOUNDS,
                      "bound=%r 不在 op 引擎认的口径 %s 里" % (r["bound"], BOUNDS))

    def _case_test_bound_agrees_with_floors_memory(self):
        """访存地板更高时必须判 memory，且与两个地板的大小关系一致。"""
        r = self.m.analyze(**MEMORY_SHAPE)
        self.assertGreater(r["mem_us"], r["mma_us"],
                           "这个形状本来就该是访存受限（选错锚点了？）")
        self.assertEqual(r["bound"], "memory",
                         "mem_us=%.2f > mma_us=%.2f 却判成 %r"
                         % (r["mem_us"], r["mma_us"], r["bound"]))

    def _case_test_bound_agrees_with_floors_compute(self):
        """算力地板更高时必须判 compute —— 反向也要验，否则写死 memory 也能绿。"""
        r = self.m.analyze(**COMPUTE_SHAPE)
        self.assertGreater(r["mma_us"], r["mem_us"],
                           "这个形状本来就该是算力受限（选错锚点了？）")
        self.assertEqual(r["bound"], "compute",
                         "mma_us=%.2f > mem_us=%.2f 却判成 %r"
                         % (r["mma_us"], r["mem_us"], r["bound"]))

    def test_cases_matrix(self):
        run_unittest_cases(self)


if __name__ == "__main__":
    unittest.main()
