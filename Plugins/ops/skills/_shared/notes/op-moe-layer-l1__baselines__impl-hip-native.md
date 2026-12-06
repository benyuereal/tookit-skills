# op-moe-layer-l1/baselines/impl-hip-native.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-moe-layer-l1/baselines/impl-hip-native.py:1

impl-hip-native: **HIP 原生**实现入口（ctypes 加载 kernels/libmoe_ops.so）。

业主 2026-12-05 指示：简单调优（融合/旋钮）之后**必须强制 HIP**，
这样才能针对 ISA/PMC 数据优化 kernel。本文件是「已接好的链路」：
agent 只需在 `kernels/moe_ops.cpp` 里实现 `moe_forward()` 并 `bash kernels/build.sh`，
本变体就可以被引擎 run/测/判 —— 不需要再自己接 ctypes / 注册变体。

## 契约（与 kernels/moe_ops.cpp 一致）

    int moe_forward(const void* x, const void* gate_w,
                    const void* w1, const void* w3, const void* w2,
                    void* y, int M, int H, int I, hipStream_t stream)
    返回 0 = 成功；非 0 = 失败（引擎判 impl-broken，**不消耗方向预算**）。

张量布局（bf16 row-major，与 impl-hip 一致）：
    x:[M,H]  gate_w:[H,1]  w1/w3:[H,I]  w2:[I,H]  y:[M,H]

