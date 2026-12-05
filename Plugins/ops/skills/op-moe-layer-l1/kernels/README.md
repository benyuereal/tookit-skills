# HIP 实现脚手架（强制 HIP 通道）

业主 2026-12-05 指示：**必须强制 hip**。Triton 配置空间已被反复证伪
（kpack 只对 pub-2048 有效；waves_per_eu 无法压 VGPR），结构收益（90 → 133.7 TF）
只能来自 HIP 级实现。

## 你要做的四步

1. 在 `kernels/moe_ops.cpp` 里实现 `moe_forward()`（骨架已编译通过，逻辑待写）。
   目标：同几何（BM128/BN128/BK64）下 **VGPR ≤ 64/线程 → 2 CTA/CU 驻留**；
   参考 `roofline.json::ceiling.upgrade_path` 与 PMC（arch_vgpr=80、residency_by_vgpr=4）。
2. 编译：`bash kernels/build.sh`（产物 `kernels/libmoe_ops.so`）。
3. 在卡 `_common.py` 注册变体（如 `impl-hip-v2`，用 ctypes 加载 .so 并调用
   `moe_forward`），在 `candidates.yaml` 登记候选并声明 **`language: hip`**。
4. `loop.py run impl-hip-v2 --base-impl impl-kpack` → 引擎判定/记账。

## 纪律

- 声明 `language: hip` 但实现体仍是 Triton → 语言门会判「声明与实现不符」拒绝；
- `impl-broken`（编译/算错）不消耗方向预算；`direction-refuted`（机制层面不行）才封方向；
- 换语言是**硬门**，不要求逐级（可直接从 triton 跳到 hip）。
