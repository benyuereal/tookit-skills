> **卡目录**：`skill/Plugins/ops/skills/op-moe-layer-l1`（任务名不是卡名；**禁止自建/复制卡目录**，例如 `op-moe-layer-l1-opt` —— 在别处跑 `loop.py -C` 会绕过卡内候选/语言门/性能门，属无效交付）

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
| **仓库共享参考副本（权限安全，优先用；卡内不再带副本）** | `docs/reference/hbird-gemm/`（相对仓库根；真臂里用绝对路径 `/workspace/tookit-skills/docs/reference/hbird-gemm/`。内容：build.sh / build_bf16.sh / grouped_fp8.hip / grouped_host.cpp / dispatch_bf16.cpp） |
| host dispatch 模式 | `/workspace/hbird-gemm/src/dispatch_bf16.cpp` |
| MMAC/LDS 模板 | `/workspace/hbird-gemm/third_party/tl_templates` |
| 设计与实测结论（occupancy/LDS 墙） | `/workspace/hbird-gemm/docs/`（bf16_decode_band.md 等） |

## 纪律

- 声明 `language: hip` 但实现体仍是 Triton → 语言门判「声明与实现不符」拒绝；
- `impl-broken`（编译/算错）不消耗方向预算；`direction-refuted`（机制层面不行）才封方向；
- 换语言是**硬门**，不要求逐级（可直接从 triton 跳到 hip）；
- 编译 flags 是测量的一部分：换 compiler/flags 要在候选 `change_scope` 里写清。

## 其它可接受路线（业主 2026-12-05：「也接受 cuda→hip，看下这个项目和 lightop」）

### A. CUDA → HIP 迁移（把现成 CUDA kernel 搬过来）

- 迁移指南：`/workspace/SkillHub/skills/cuda-to-hip/SKILL.md`（10 步迁移 + API 映射 + 编译适配）
- 参考实现：`/workspace/SkillHub/skills/cuda-to-hip/references/`
- 优化手册：`/workspace/SkillHub/skills/kernel-hip-handbook/references/cuda-optimize.md`，
  occupancy / memory-hierarchy / launch-and-refactor 三篇同目录
- 例子：`/workspace/SkillHub/skills/kernel-hip-handbook/references/deformable_aggregation_cuda.cu`
- 路线：hipify-perl/hipify-clang 或按指南手改 → `kernels/moe_ops.cpp` 或新 .cpp →
  `bash kernels/build.sh` → 注册变体（language: hip）→ run

### B. lightop 换库（P0 快速通道，不用写 kernel）

- 已安装：`/usr/local/lib/python3.10/dist-packages/lightop`（0.6.0+dtk2604）
- 可用 API：`lightop.gemm_ops.m_grouped_bf16_gemm_nt_masked`、`lightop.moe.fuse_groupgemm_permute_quant`、
  `lightop.moe.moe_align_block_size`、`lightop.activation` / `fuse_bias_swiglu`
- 适配器骨架：`baselines/impl_p0_lightop_moe_chain.py`（已生成，变体已注册）；
  参考结构：`baselines/impl_p0_aiter_ck_moe.py`
- P0 换库**不受层晋升门约束**（与 run 同判据）→ route 在 P3 也能跑

## 不预置答案：模板 + 公式推导

业主 2026-12-05：「不要预置答案，但是符合流程的是可以的 —— 有一套 hip 模板，
或者根据公式推导出来一个 hip 代码」。

- `kernels/derive_hip_plan.py`：只读卡内实测数据/硬件常量，按公式推出
  每线程 VGPR 预算、可行 tile/warps 组合、占用率理论加速（**不产 kernel 代码**）。
  用法：`python3 -I kernels/derive_hip_plan.py --card . --json > runs/hip-plan/plan.json`
- `kernels/moe_ops.cpp`：**编译通过的模板**（签名/构建/加载链路齐全，kernel 逻辑待填）；
  参数按上一步推导结果取，而不是照抄某个「优化好的实现」。
- 现实里没有现成答案：流程 = 公式推导参数 → 模板实现 → 编译 → `run` 实测 → 判定/归因。

### 生成框架（公式 → 代码，业主批准）

    # 1) 推导参数（VGPR 预算 / 可行 tile / 占用率上限）
    python3 -I kernels/derive_hip_plan.py --card . --json > runs/hip-plan/plan.json
    # 2) 生成框架（compute 段 TODO，非优化答案）
    python3 -I kernels/gen_hip_kernel.py --card . --out kernels/gen/moe_ops_gen.cpp
    # 3) 编译（可加载、可迭代）
    SRC=kernels/gen/moe_ops_gen.cpp OUT=kernels/gen/libmoe_gen.so bash kernels/build.sh
    # 4) 填 compute（MMA/LDS swizzle/流水）后真臂跑：run impl-hip-native

## 移植基准：以卡内现实现（Triton）为参照，**不要写朴素版**

真臂 attempt-38 教训：agent 写了「每 token 一个 block」的朴素 HIP GEMM
→ 19.55 ms（**124× 慢于 Triton**），因为门只要「HIP 源存在」就放行。

**正确做法：先 1:1 移植卡内现有实现的结构与配置，再做 HIP 级优化。**
参照文件：`baselines/impl.py`（CFG）+ `baselines/kernels.py`（四个 Triton kernel）。

| 段 | 现实现 CFG（`impl.py`） | HIP 移植要点 |
|---|---|---|
| gate_route | BM=32, BK=128, EP=16, warps=2, stages=2 | 先在 fp32 里算 logits/softmax/top2 + 按专家压实 |
| gemm1_swiglu | BM=128, BN=128, BK=64, warps=8, stages=2 | grouped 按 expert `block_map`；LDS 双缓冲；`silu(x@w1)*(x@w3)` 融合在 epilogue |
| gemm2 | BM=128, BN=128, BK=64, warps=8, stages=2 | grouped；路由权重在 epilogue 乘 |
| combine | BM=32, BN=128, warps=4 | `y = c3[2m] + c3[2m+1]` |

- 初版就按 **BM×BN×BK tiling + LDS 双缓冲 + mfma/MMA** 的结构写（骨架可参考
  `/workspace/hbird-gemm/kernels/*.hip`、`grouped/kernels/grouped_fp8.hip`），
  不要「每 token 一 block / 标量点积」的朴素版；
- 参数先用 `derive_hip_plan.py` 推（VGPR/tile），ISA 用 `isa_probe`、PMC 用
  `pmc_counters` 验证；目标 **≤1.5× base**（当前 0.157/0.261 ms），
  朴素版只算冒烟，不算交付。

## 引导词：**参考当前 baseline，并超越它**

- 先跑：`python3 -I kernels/port_baseline.py .` → 生成 `kernels/PORTING-SPEC.md`
  （当前 base tag、后端、每段 CFG、kernel 清单、机械移植步骤、禁止项）
- **按 baseline 的后端选移植方式**：
  - baseline 是 **CUDA** → 直接 `hipify-perl`/`hipify-clang` 或按 API 映射表手改
  - baseline 是 **Triton** → 把 `baselines/kernels.py` 的每个 kernel **逐行翻成 HIP**
    （同样的 grid/block 映射、tile 128×128×64、LDS 暂存、边界处理、数值约定）
- **参考 baseline**（不要求逐行 1:1）：先达到当前性能作底线，再**超越**；
  性能分析数据见 `PORTING-SPEC.md`（TF/上限/驻留/VGPR/每段耗时）；
  不允许「无依据地从零写」或每 token 一 block 的朴素版（attempt-38：19.55ms/124x）

### 已验证的渐进 HIP（优先这条，不要从零写 GEMM）

| 步骤 | 改法 | 实测 |
|---|---|---|
| impl-q | 去掉输出 `.clone()` + gate BM16 | −4.75%/−5.01% |
| impl-hip | 只把 combine 换成手写 HIP（load_inline/hipcc，`moe_combine_k`，fp32 累加→bf16，block0 清 counts）；其余 Triton 不动 | 再 **−7.7%**（比 impl-q） |
| impl-fastmath | ISA→fast sigmoid (v_rcp) | 再 −1.8%/−2.7% |
| impl-kpack | Triton kpack=2 | 再 −3.2%/−3.6% |

冠军链已含 HIP combine（impl-kpack→impl-fastmath→impl-hip→impl-q）。
下一步优先：gate_route 换 HIP → epilogue 融合 → 最后 GEMM 主体（tiling/mfma）。

> ⚠️ 权限提示（2026-12-05 真臂实测）：`/workspace/hbird-gemm` 属 root:root 750，
> `opb_c` 曾**读不到**（agent 用 `2>/dev/null` 吞了 stderr，误以为参考工程不存在）。
> 现已 `chmod o+rX` 修好，并把关键参考 **vendored 到仓库共享目录 `docs/reference/hbird-gemm/`**
> （2026-12-06 去重：卡内 `kernels/reference/` 的 hbird-gemm 副本已整体移出卡；真臂里用绝对路径
> `/workspace/tookit-skills/docs/reference/hbird-gemm/`，不要再按卡内 `kernels/reference/` 找）。
> **不要用 `2>/dev/null` 掩盖权限/报错** —— 先看错误再判断路径是否存在。
