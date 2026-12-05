# HIP 实现脚手架（强制 HIP 通道）

业主 2026-12-05 指示：**必须强制 hip**；编译参考 `/workspace/hbird-gemm`（同机已验证的
DCU bf16/fp8 GEMM 工程）。Triton 配置空间已被反复证伪（kpack 只对 pub-2048 有效、
waves_per_eu 压不动 VGPR），结构收益（90 → 133.7 TF）只能来自 HIP 级实现。

## 四步

1. **实现**：在 `kernels/moe_ops.cpp` 里实现 `moe_forward()`（骨架已可编译，逻辑 TODO）。
   目标：同几何（BM128/BN128/BK64）下 **VGPR ≤ 64/线程 → 2 CTA/CU 驻留**
   （roofline.ceiling.upgrade_path；PMC：arch_vgpr=80、residency_by_vgpr=4）。
2. **编译**：`bash kernels/build.sh`（aicc 配方与 hbird-gemm 一致，产物 `kernels/libmoe_ops.so`）。
3. **注册**：在卡 `_common.py` 注册变体（如 `impl-hip-v2`，ctypes 加载 .so 调
   `moe_forward`），在 `candidates.yaml` 登记候选并声明 **`language: hip`**。
4. **跑**：`loop.py run impl-hip-v2 --base-impl impl-kpack` → 引擎判定/记账。

## hbird-gemm 参考路径（同机）

| 用途 | 路径 |
|---|---|
| 编译配方（aicc + -mllvm flags） | `/workspace/hbird-gemm/scripts/build.sh` |
| bf16 多 kernel 打一个 .so | `/workspace/hbird-gemm/scripts/build_bf16.sh` |
| **grouped GEMM（最接近 MoE）** | `/workspace/hbird-gemm/grouped/kernels/grouped_fp8.hip` + `grouped/src/grouped_host.cpp` |
| host dispatch 模式 | `/workspace/hbird-gemm/src/dispatch_bf16.cpp` |
| MMAC/LDS 模板 | `/workspace/hbird-gemm/third_party/tl_templates` |
| 设计与实测结论（occupancy/LDS 墙） | `/workspace/hbird-gemm/docs/`（bf16_decode_band.md 等） |

## 纪律

- 声明 `language: hip` 但实现体仍是 Triton → 语言门判「声明与实现不符」拒绝；
- `impl-broken`（编译/算错）不消耗方向预算；`direction-refuted`（机制层面不行）才封方向；
- 换语言是**硬门**，不要求逐级（可直接从 triton 跳到 hip）；
- 编译 flags 是测量的一部分：换 compiler/flags 要在候选 `change_scope` 里写清。
