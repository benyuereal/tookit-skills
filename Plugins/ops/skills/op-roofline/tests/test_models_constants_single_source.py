#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2-D：op-roofline/models 的机器常数与 `engine/constants.py` **同源**守卫。

## 守什么（P1-D 交接的剩余项）

`models/` 里 4 个模型（attention_decode / elementwise / matmul / reduce_lastdim）
曾各自写死 CU 数、带宽档、VGPR/LDS 预算；另外 grouped_gemm / sparse_mla /
mqa_logits 也有同类字面量。P1-D 已把 engine/ + scripts/ 收到
`Plugins/ops/engine/constants.py` 单源，本测试锁住 models/ 侧同样只有一份：

1. **来源**：每个公开模型都必须从 `constants` import（不是自己再写一份），
   且模块级硬件常数只能引用/调用该模块，不许赋数字字面量；
   tokenize 扫一遍：1730 / 1680 / 1870 / 1692 / 196608 / 262144 / 65536
   在**代码**里一个都不许出现（注释/docstring 里的历史说明豁免）。
2. **值一致**：模型暴露的常数 == engine/constants.py 的值（漂移即红）。
3. **真实卡输出不变**：用真实卡形状（op-gemm-bf16 / op-rmsnorm-fused /
   op-silu-mul / op-moe-layer-l1 / op-flash-mla / op-mqa-logits 的
   shapes.yaml / roofline_inputs.json + 同机实测锚点）跑模型，关键预测字段
   与迁移前逐字段一致（≤0.1%；本测试用 1e-6，实测差为 0）。
   唯一预期变化：elementwise 的 `resources.by_vgpr` 25→19 —— 旧值 262144 是
   P1-D 点名的错误推导（把 CU 数乘进每 CU 寄存器堆），按 196608 更正后该
   诊断量必变；`cta_per_cu` / util / predicted_us 等预测输出不变。
4. **真同源**（变异测试）：把 `sys.modules["constants"]` 换成哨兵值后重新加载
   模型，模型常数与输出必须跟着哨兵变 —— 证明值来自 import，而不是「碰巧
   也等于 64」。

辅助脚本 `_calibrate_grouped_gemm.py` 不在此列：它的 CU_COUNT 是**校准输入**
（真实 multi_processor_count 实测值），故意保持独立，避免自证循环。
"""
import ast
import importlib.util
import io
import sys
import tokenize
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
MODELS = REPO / "Plugins" / "ops" / "skills" / "op-roofline" / "models"
ENGINE = REPO / "Plugins" / "ops" / "engine"

#: 公开模型 = derive.py --list 认的那批（`_` 开头是辅助脚本，不在本守卫内）。
PUBLIC_MODELS = sorted(p.stem for p in MODELS.glob("*.py")
                       if not p.name.startswith("_"))

#: 这些硬件数值**不允许以字面量形式出现在 models 代码里**（必须 import 单源）。
BANNED_NUMBERS = {"1730", "1680", "1870", "1692", "196608", "262144", "65536"}

#: 模块级赋值若命中这些名字，右值必须是 Name/Attribute/Call（来自 constants），
#: 不许是数字字面量。
CONST_NAMES = {
    "CU", "CU_COUNT", "CU_FALLBACK",
    "WAVE", "WAVE_SIZE",
    "VGPR_PER_CU", "VGPR_BUDGET", "VGPR_BUDGET_NON_768",
    "VF_LIMIT", "VF_LIMIT_NO768",
    "LDS_PER_CU", "LDS_BUDGET",
    "PEAK_BW_GBS", "PEAK_READ_GBS", "PEAK_WRITE_GBS",
}


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_model(name, tag=""):
    return _load(MODELS / (name + ".py"), "_p2d_model_%s%s" % (name, tag))


def _tree(name):
    src = (MODELS / (name + ".py")).read_text(encoding="utf-8")
    return ast.parse(src, filename=str(MODELS / (name + ".py")))


class TestSingleSourceDeclaration(unittest.TestCase):
    """只读源码：模型必须 import 单源，且不许写第二份数字字面量。"""

    def test_public_models_discovered(self):
        """`_` 开头是辅助脚本；公开模型至少包含 P1-D 点名的 4 个。"""
        self.assertGreaterEqual(len(PUBLIC_MODELS), 7, PUBLIC_MODELS)
        for n in ("attention_decode", "elementwise", "matmul", "reduce_lastdim",
                  "grouped_gemm", "sparse_mla", "mqa_logits"):
            self.assertIn(n, PUBLIC_MODELS)

    def test_every_model_imports_engine_constants(self):
        missing = []
        for name in PUBLIC_MODELS:
            tree = _tree(name)
            imports = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "constants":
                    imports.update(a.name for a in node.names)
            if not imports:
                missing.append(name)
        self.assertEqual(missing, [],
                         "这些模型没从 engine/constants.py 导入：%s" % missing)

    def test_no_numeric_literal_definition(self):
        """`CU_COUNT = 64` / `PEAK_BW_GBS = 1730.0` 这类定义必须消失。"""
        bad = []
        for name in PUBLIC_MODELS:
            for node in ast.walk(_tree(name)):
                if not isinstance(node, ast.Assign):
                    continue
                for tgt in node.targets:
                    if not isinstance(tgt, ast.Name) or tgt.id not in CONST_NAMES:
                        continue
                    if isinstance(node.value, ast.Constant) and \
                            isinstance(node.value.value, (int, float)) and \
                            not isinstance(node.value.value, bool):
                        bad.append("%s:%d: %s = %r"
                                   % (name, node.lineno, tgt.id,
                                      node.value.value))
        self.assertEqual(bad, [], "模型里仍有写死的硬件常数：\n" + "\n".join(bad))

    def test_no_banned_numeric_tokens(self):
        """tokenize 只认代码里的 NUMBER；注释/文档里的历史值不算。"""
        bad = []
        for name in PUBLIC_MODELS:
            src = (MODELS / (name + ".py")).read_text(encoding="utf-8")
            try:
                for tok in tokenize.generate_tokens(io.StringIO(src).readline):
                    if tok.type == tokenize.NUMBER and tok.string in BANNED_NUMBERS:
                        bad.append("%s:%d: %s"
                                   % (name, tok.start[0], tok.string))
            except tokenize.TokenError as exc:      # pragma: no cover
                self.fail("%s tokenize 失败：%s" % (name, exc))
        self.assertEqual(bad, [],
                         "models 代码里仍有硬件字面量（应 import constants）：\n"
                         + "\n".join(bad))


class TestValuesMatchConstants(unittest.TestCase):
    """值一致：模型暴露的常数 == engine/constants.py。"""

    @classmethod
    def setUpClass(cls):
        cls.c = _load(ENGINE / "constants.py", "_p2d_engine_constants")

    def test_matmul(self):
        m = _load_model("matmul")
        self.assertEqual(m.CU_COUNT, self.c.CU_COUNT)
        self.assertEqual(m.WAVE_SIZE, self.c.WAVE_SIZE)
        self.assertFalse(hasattr(m, "VGPR_PER_CU"),
                         "matmul 不该再有本地 VGPR_PER_CU；应按 VGPR_BUDGET 用")
        self.assertEqual(m.PEAK_BW_GBS, self.c.bw_peak_gbs("rw_2to1"))

    def test_attention_decode(self):
        m = _load_model("attention_decode")
        self.assertEqual(m.CU_COUNT, self.c.CU_COUNT)
        self.assertEqual(m.PEAK_BW_GBS, self.c.bw_peak_gbs("rw_2to1"))

    def test_elementwise(self):
        m = _load_model("elementwise")
        self.assertEqual(m.CU_COUNT, self.c.CU_COUNT)
        self.assertEqual(m.PEAK_BW_GBS, self.c.bw_peak_gbs("rw_2to1"))
        # 262144 是错误推导，P2-D 已删；预算只能来自 VGPR_BUDGET。
        self.assertNotEqual(self.c.VGPR_BUDGET, 262144)
        self.assertFalse(hasattr(m, "VGPR_PER_CU"))

    def test_reduce_lastdim(self):
        m = _load_model("reduce_lastdim")
        self.assertEqual(m.WAVE_SIZE, self.c.WAVE_SIZE)
        self.assertEqual(m.PEAK_BW_GBS, self.c.bw_peak_gbs("rw_1to1"))
        self.assertFalse(hasattr(m, "LDS_PER_CU"),
                         "reduce_lastdim 不该再有本地 LDS_PER_CU")

    def test_grouped_gemm(self):
        m = _load_model("grouped_gemm")
        self.assertEqual(m.CU_FALLBACK, self.c.CU_COUNT)
        self.assertEqual(m.LDS_PER_CU, self.c.LDS_BUDGET)
        self.assertEqual(m.WAVE_SIZE, self.c.WAVE_SIZE)
        self.assertEqual(m.PEAK_READ_GBS, self.c.bw_peak_gbs("read_only"))
        self.assertEqual(m.PEAK_WRITE_GBS, self.c.bw_peak_gbs("write_only"))

    def test_sparse_mla(self):
        m = _load_model("sparse_mla")
        self.assertEqual(m.CU_FALLBACK, self.c.CU_COUNT)
        self.assertEqual(m.VF_LIMIT, self.c.VGPR_BUDGET)
        self.assertEqual(m.VF_LIMIT_NO768, self.c.VGPR_BUDGET_NON_768)
        self.assertEqual(m.LDS_PER_CU, self.c.LDS_BUDGET)
        self.assertEqual(m.WAVE, self.c.WAVE_SIZE)

    def test_mqa_logits(self):
        m = _load_model("mqa_logits")
        self.assertEqual(m.CU_FALLBACK, self.c.CU_COUNT)


class TestRealCardOutputsUnchanged(unittest.TestCase):
    """迁移前后在**真实卡数据**上输出一致（≤0.1%；本处用 1e-6 更严）。

    期望值 = 迁移前（2026-12-06 /workspace/tookit-skills HEAD）在容器内对
    op-roofline/models 逐个实跑的真实卡形状输出。
    """

    @classmethod
    def setUpClass(cls):
        cls.c = _load(ENGINE / "constants.py", "_p2d_engine_constants_golden")
        cls.mm = _load_model("matmul", "_golden")
        cls.ad = _load_model("attention_decode", "_golden")
        cls.ew = _load_model("elementwise", "_golden")
        cls.rl = _load_model("reduce_lastdim", "_golden")
        cls.gg = _load_model("grouped_gemm", "_golden")
        cls.sm = _load_model("sparse_mla", "_golden")
        cls.mq = _load_model("mqa_logits", "_golden")

    def _assert(self, actual, expected, label):
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            rel = abs(float(actual) - float(expected)) / max(abs(float(expected)), 1e-12)
            self.assertLessEqual(rel, 1e-6,
                                 "%s: %.12g != 迁移前 %.12g (rel=%.3g)"
                                 % (label, actual, expected, rel))
        else:
            self.assertEqual(actual, expected, label)

    def test_matmul_real_card_shapes(self):
        # op-gemm-bf16/shapes.yaml::prefill-8k（M=8192 K=N=4096）
        r = self.mm.analyze(8192, 4096, 4096)
        for k, v in {"t_floor_us": 985.2, "t_compute_us": 985.2,
                     "predicted_mfu": 0.65, "predicted_us": 1515.7,
                     "bound": "compute"}.items():
            self._assert(r[k], v, "matmul/prefill-8k.%s" % k)
        # op-gemm-bf16/shapes.yaml::decode-m1
        r = self.mm.analyze(1, 4096, 4096)
        self._assert(r["t_floor_us"], 19.4, "matmul/decode-m1.t_floor_us")
        self._assert(r["bound"], "memory", "matmul/decode-m1.bound")

    def test_reduce_lastdim_real_card_shapes(self):
        # op-rmsnorm-fused/shapes.yaml::prefill-8k + M=8192/H=4096 实测锚点（2读2写）
        r = self.rl.analyze(8192, 4096, outputs=4)
        for k, v in {"t_memory_us": 159.8, "predicted_util": 0.811,
                     "predicted_us": 197.0}.items():
            self._assert(r[k], v, "reduce/rmsnorm-anchor.%s" % k)
        r = self.rl.analyze(8192, 4096)
        self._assert(r["t_memory_us"], 79.9, "reduce/prefill-8k.t_memory_us")

    def test_elementwise_real_card_shapes(self):
        # op-silu-mul/shapes.yaml::s0（M=8192 H=4096）
        r = self.ew.analyze(8192, 4096)
        for k, v in {"predicted_us": 228.79, "util": 0.5086, "cta_per_cu": 8,
                     "grid": 16384, "peak_gbs": 1730.0}.items():
            self._assert(r[k], v, "elementwise/s0.%s" % k)
        # 唯一预期变化：by_vgpr 由 25 纠正为 19（P1-D 点名的 262144 错误推导），
        # resident/cta_per_cu 仍由线程上限封顶 = 8，预测字段不变。
        self.assertEqual(r["resources"]["by_vgpr"], 19)
        self.assertEqual(r["cta_per_cu"], 8)

    def test_attention_decode_measured_anchors(self):
        # auto-iteration case 006/008 同机实测锚点：mla-absorb B=8（KV=8192 D=576）
        r = self.ad.analyze(8192, 8, 32, 576, 64, 1)
        for k, v in {"t_floor_us": 2793.0, "predicted_util": 0.256,
                     "predicted_us": 10916.0, "grid": 32768}.items():
            self._assert(r[k], v, "attention/mla-B8.%s" % k)

    def test_grouped_gemm_real_card_inputs(self):
        # op-moe-layer-l1/roofline_inputs.json::pub-2048（真实实测输入）
        r = self.gg.derive_grouped_gemm(
            E=8, H=1024, I=512, M=2048, TOPK=2,
            route_counts=[488, 522, 524, 537, 515, 504, 483, 523],
            tile={"BM": 128, "BN": 128, "BK": 64, "warps": 8, "stages": 2},
            cu_count=64, achievable_tf=213.9, measured_us=95.8,
            achievable_basis="same_shape_measured",
            a_layout_probe={"contiguous_us": 94.9955, "indirect_us": 95.8},
            tile_sweep=[{"cfg": "BM128_BN128_BK64_w8_s2(当前)",
                         "measured_us": 95.65},
                        {"cfg": "BM128_BN128_BK32_w8_s2", "measured_us": 97.77},
                        {"cfg": "BM64_BN128_BK64_w4_s2", "measured_us": 133.61},
                        {"cfg": "BM256_BN128_BK32_w8_s2", "measured_us": 108.54}],
            measured_source="opt-report-2026-12-02",
            achievable_source="opt-report-2026-12-02 (same-shape dense bf16)")
        for k, v in {"binding": "occupancy", "layer": "implementation",
                     "achieved_tf": 89.67, "achievable_tf": 213.9,
                     "gap": 2.39, "padding_waste": 0.078125, "ctas": 40,
                     "cta_per_cu": 0.625, "launch_ctas": 320,
                     "resident_ctas_per_cu": 1,
                     "withheld_bound": True}.items():
            self._assert(r[k], v, "grouped/pub-2048.%s" % k)

    def test_sparse_mla_real_card_shape(self):
        # op-flash-mla/shapes.yaml::decode-m32（S=32 H=16 topk=2048 d=512）
        r = self.sm.analyze(S=32, H=16, topk=2048, d=512,
                            bm=32, thr=256, bi=32, split=1)
        for k, v in {"mem_us": 41.070296205630356,
                     "mma_us": 9.04568668046929,
                     "bound": "memory", "cta_per_cu": 2}.items():
            self._assert(r[k], v, "sparse/decode-m32.%s" % k)

    def test_mqa_logits_real_card_shapes(self):
        # op-mqa-logits/shapes.yaml::prefill-8k（L=S=8192 H=32 D=128）
        r = self.mq.analyze(S=8192, H=32, SKV=8192, D=128)
        for k, v in {"bound": "memory", "k_passes": 8192,
                     "q_per_ktile": 1}.items():
            self._assert(r[k], v, "mqa/prefill-8k.%s" % k)


class TestMutationProvesSingleSource(unittest.TestCase):
    """变异测试：换掉 `sys.modules["constants"]`，模型输出必须跟着变。

    这一条防的是「值碰巧也等于 64 的硬编码」—— 只比数值相等证明不了同源。
    """

    SENTINEL = {
        "CU_COUNT": 32,
        "WAVE_SIZE": 32,
        "WAVE_CAP_PER_CU": 20,
        "VGPR_PER_CU": 32768,
        "VGPR_PER_THREAD_CAP": 128,
        "VGPR_PER_THREAD_768": 384,
        "VGPR_BUDGET": 65536,
        "VGPR_BUDGET_NON_768": 32768,
        "LDS_BUDGET": 32768,
        "LDS_PER_CU": 32768,
        "BW_PEAK_BY_MODE": {"read_only": 900.0, "write_only": 800.0,
                            "rw_1to1": 888.0, "rw_2to1": 999.0},
    }

    def _stub(self):
        mod = types.ModuleType("constants")
        for k, v in self.SENTINEL.items():
            setattr(mod, k, dict(v) if isinstance(v, dict) else v)

        def bw_peak_gbs(mode):
            return mod.BW_PEAK_BY_MODE[mode]

        mod.bw_peak_gbs = bw_peak_gbs
        mod.source_of = lambda name: "stub:<%s>" % name
        return mod

    def test_models_follow_injected_constants(self):
        prev = sys.modules.get("constants")
        real = _load(ENGINE / "constants.py", "_p2d_engine_constants_mut")
        # 真实值先记下来，用于确认哨兵确实不同。
        self.assertEqual(real.CU_COUNT, 64)
        self.assertEqual(real.LDS_BUDGET, 65536)
        # 先用真实常数跑一份参照输出（稍后与哨兵版对比）
        real_ad = _load_model("attention_decode", "_real")
        real_ew = _load_model("elementwise", "_real")
        real_ad_util = real_ad.analyze(8192, 8, 32, 576, 64, 1)["predicted_util"]
        real_ew_util = real_ew.analyze(8192, 4096)["util"]
        try:
            sys.modules["constants"] = self._stub()
            mm = _load_model("matmul", "_mut")
            ad = _load_model("attention_decode", "_mut")
            ew = _load_model("elementwise", "_mut")
            rl = _load_model("reduce_lastdim", "_mut")
            gg = _load_model("grouped_gemm", "_mut")
            sm = _load_model("sparse_mla", "_mut")

            # ① 常数本身跟着哨兵走
            self.assertEqual(mm.CU_COUNT, 32)
            self.assertEqual(mm.WAVE_SIZE, 32)
            self.assertEqual(mm.PEAK_BW_GBS, 999.0)
            self.assertEqual(ad.CU_COUNT, 32)
            self.assertEqual(ew.PEAK_BW_GBS, 999.0)
            self.assertEqual(rl.PEAK_BW_GBS, 888.0)
            self.assertEqual(gg.PEAK_READ_GBS, 900.0)
            self.assertEqual(gg.PEAK_WRITE_GBS, 800.0)
            self.assertEqual(gg.LDS_PER_CU, 32768)
            self.assertEqual(sm.VF_LIMIT, 65536)
            self.assertEqual(sm.WAVE, 32)

            # ② 输出跟着哨兵走（不是只改属性）
            r = mm.analyze(1, 4096, 4096)
            bytes_ = (1 * 4096 + 4096 * 4096 + 1 * 4096) * 2
            self.assertEqual(r["t_memory_us"],
                             round(bytes_ / (999.0 * 1e9) * 1e6, 1))
            # CU 减半 ⇒ decode 的并行波数翻倍 ⇒ 预测 util 必须高于真实版
            r32 = ad.analyze(8192, 8, 32, 576, 64, 1)
            self.assertGreater(r32["predicted_util"], real_ad_util,
                               "CU 从 64 变 32 后 predicted_util 没变 —— "
                               "说明模型没真用 constants")
            # elementwise 的带宽分母换成 999（<1730）⇒ 同一 achieved_gbs 下
            # util = achieved/峰值 必须**更高**（分母变小），证明用的是注入值。
            ew_res = ew.analyze(8192, 4096)
            self.assertAlmostEqual(ew_res["peak_gbs"], 999.0)
            self.assertGreater(ew_res["util"], real_ew_util)
        finally:
            if prev is None:
                sys.modules.pop("constants", None)
            else:
                sys.modules["constants"] = prev
        # 还原后重新加载 == 真实值（证明清理干净、不是永久污染）
        mm2 = _load_model("matmul", "_mut_restored")
        self.assertEqual(mm2.CU_COUNT, real.CU_COUNT)
        self.assertEqual(mm2.PEAK_BW_GBS, real.bw_peak_gbs("rw_2to1"))


if __name__ == "__main__":
    unittest.main()
