"""交付入口：加载本卡当前冠军变体 impl-kpack（impl-fastmath + kpack=2）。

真正的代码在
  skill/Plugins/ops/skills/op-moe-layer-l1/baselines/impl-kpack.py
本文件只是让交付物的 `impl` 字段能从 cwd（attempt 根）解析到真实入口：
  scripts/moe_layer_impl.py:moe_layer
"""
import importlib.util as _ilu
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_B = os.path.join(_ROOT, "skill", "Plugins", "ops", "skills", "op-moe-layer-l1",
                  "baselines")
if _B not in sys.path:
    sys.path.insert(0, _B)

_spec = _ilu.spec_from_file_location("_moe_impl_kpack",
                                     os.path.join(_B, "impl-kpack.py"))
_m = _ilu.module_from_spec(_spec)
sys.modules["_moe_impl_kpack"] = _m
_spec.loader.exec_module(_m)


def moe_layer(x, gate_w, w1, w3, w2, y=None):
    return _m.moe_layer(x, gate_w, w1, w3, w2, y=y)
