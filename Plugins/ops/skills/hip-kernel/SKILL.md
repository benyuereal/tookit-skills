---
name: hip-kernel
description: "手写 HIP kernel 的编译调优与 CUDA→HIP 移植（单一知识域）。编译侧：为什么用 aicc 而不是 hipcc、怎样逐字镜像对标实现的 -mllvm 集（漏一条慢 1.16×/CTA 而数值不变）、从 .so 设备 ELF 读 VGPR/SGPR/LDS 算占用率、codegen Check failed 怎么二分。移植侧：gfx/构建系统/PTX 特性 triage、sed+hipify 策略、compat shim、MFMA/async copy/LDS 的 DCU 坑、编译通过≠数值对的探针纪律。触发场景：手写 HIP 数值对但比对标实现慢 10%+、aicc/hipcc 报 Unknown command line argument、要判断占用率是不是 1 CTA/CU、要把 CUDA 工程/单 kernel 搬上 DCU、移植后编译过但结果错或 crash、MFMA 编译不过、cp.async/ldmatrix 要替换。不适用：计时口径与噪声判定走 perf-roofline；候选队列/续跑/交付走 auto-iteration；只查算子卡事实走 op-<算子名> 卡。"
version: 1.0.0
author: DCU Toolkit Contributors
license: MIT
kind: knowledge
---

# 手写 HIP 的编译调优与 CUDA→HIP 移植（hip-kernel）

> **P3.5 Phase A 聚合域**：合并 `op-hip-compile`（编译调优/寄存器取证）与外部
> `dcu-cuda-to-hip-port`（工程级移植）+ `dcu-cuda-hip-port`（API 级移植）。
> **旧目录仍在原位、未删除**；本域是知识入口，正文细节以 §八 索引的旧文件为准。

## 一、解决什么

两类「不是算法问题」的失败，各给一条根因判据：

| 症状 | 九成根因 | 先查 |
|---|---|---|
| 手写 kernel 数值对、逻辑对，比对标实现慢 10~30% | **编译选项没镜像全**（运行时拼的 `-mllvm` 集） | §三 铁律 1 + `derive_flags.py` |
| CUDA 代码搬上 DCU 编译过但慢/错/崩 | **PTX 特性与编译期前置条件**（MFMA gate / cp.async / LDS 布局） | §五 坑表 + §四 triage |

## 二、两条铁律

1. **镜像对标实现的实际选项，不是抄一份静态 flag 列表。** 对标实现（tilelang JIT）的
   `-mllvm` 集是运行时按 arch+`pass_configs` 拼出来的，还有条件项（`TL_ENABLE_FAST_MATH`
   → 追加 `-enable-hcu-approx-func-fp-math`）。实测（gfx938）：漏一条条件项同体 kernel 慢
   **1.16×/CTA**（0.810→0.952 ms），而**输出位级一致**——这类差异正确性测试永远抓不到。
2. **怀疑 codegen 就读二进制，不要读源码猜。** `aicc -shared` 的 .so 里，host ELF 之后内嵌
   设备 ELF；设备 ELF 的 `.note` 带 `.vgpr_count`/`.sgpr_count`/`.group_segment_fixed_size`。
   用 VGPR 反推「每 CU 能驻几个 CTA」，不要从 `__launch_bounds__` 猜（aicc 忽略 minBlocks）。

## 三、编译调优（原 `op-hip-compile`）

| 项 | 判据 |
|---|---|
| 为什么 aicc | 这批 `-mllvm` 只有 aicc 收；hipcc 后端报 `Unknown command line argument` |
| 这些 flag 会改数值吗 | 不会（带/不带位级一致）；**数值对不上不是 flag 的问题** |
| 完整集 | 11 条：调度/延迟建模/LDS/barrier/寄存器/FAST_MATH 条件项/反向搜索 waitcnt；以工具输出为准，别背表 |
| 工具 | `derive_flags.py`（打印/编译/`--sniff` 从对标源码推）、`inspect_so.py`（读设备 ELF 的 VGPR/SGPR/spill 与占用率） |
| 镜像 ≠ 越多越好 | WDRA 项 `-vgpr-greedy-alloc-mode=local-wave` 实测 +1.2% 更慢；只在对标真的开了才镜像 |
| codegen abort | `PrintVecElemLoad: Check failed` 无行列号：拆 **15–25 行**最小 kernel，一次只留一个可疑构造（fp32→fp8 窄化 / `if_then_else` 补零 / fp8 gather），两两组合，**不要在大 kernel 里猜** |

## 四、CUDA→HIP 移植的固定顺序（原外部 `dcu-cuda-to-hip-port`）

1. **定 gfx**：宿主机 `rocminfo` 现查（容器内不可靠），`hipcc --offload-arch=gfxXXX` 显式传
   （默认目标是 gfx928/906/926，不是你的卡）。
2. **构建系统 triage**：CMake 的 HIP 语言在 DTK 26.04 是坏的（`can not determine linker
   language`）→ 绕开 CMake，用 hipcc 直接编全部 .cpp/.cu 再链接，保留原源文件列表。
3. **PTX 特性 triage**：`mma.sync`/`ldmatrix`/`cp.async` → 重写；`mxf4nvf4`/`tma`/`setmaxnreg`/
   PDL（Blackwell 独占）→ 砍路径；纯 SIMT → 直接 hipify。中枢头（`mma.cuh` 之类）改一处覆盖大半。
4. **范围裁剪**：闭集工程只留目标模型用到的 target/profile/op family，源文件常能砍一个量级。
5. **hipify 策略**：`sed` 批量做 90% 机械替换（秒级），`hipify-perl` 只兜底边角 intrinsic
   （单文件 10–60s，别大批量前台跑）；转完 sed 补 `__nv_bfloat16`→`__hip_bfloat16`、
   `cuda_bf16.h`→`hip/hip_bf16.h`，并排除 `.prehip` 备份再统计残留。
6. **探针先行**：先挑一个纯 SIMT 核心 kernel 编过 + 对拍 CPU 参考，再铺整工程。**编译通过 ≠ 数值正确。**
7. **e2e 退化定位**：原生模型 forward hook dump 中间态 → 引擎同层 dump → 找第一个错层 →
   查该 op 的 dispatch t 阈值（是否落进被 no-op 化的 MMA stub）→ 加 SIMT fallback。

## 五、DCU 坑（mfma / async copy / LDS / device 端）

| 类别 | 坑（实测） | 规避判据 |
|---|---|---|
| MFMA | builtin 被 gate 在 `mai-insts` feature；`gfx936:mai-insts+` 报 invalid target ID（`sramecc+` 能过）⇒ 该 DTK 手写 MFMA 不可行 | 先跑最小 MFMA 探针；不可行则 GEMM 走 hipBLASLt / 自定义 kernel 写 SIMT，**别归因到调用方式** |
| async copy | DTK 26.04 `__pipeline_memcpy_async` 在 hip/ 头里不存在；`cp.async` PTX 需手改 | 退化为同步向量化 `memcpy`（4/8/16B 对齐），`cp_commit/cp_wait` 变 no-op（正确、少 overlap）；`ldmatrix/mma.sync` → CDNA `wmma`/`v_mmac` |
| LDS | `__shared__ T arr[rows*D]` 用运行时值 → VLA 报错；单 CTA shared 需求 >64KB×85% ⇒ 方案作废（编译器把 buffer 挤进 VGPR/scratch，并发与向量化同时崩） | shared/寄存器数组一律**编译期上限**；先算 LDS 预算再定分片 |
| 寄存器 | VGPR 预算 768 模式 = **196608**（4 SIMD×64 lane×768）；65536 是非 768 模式，用它会把 2 CTA/CU 算成 0 个 | 常数当场探测或 `inspect_so.py` 取权威值；常数推出物理不可能结果时先判常数错 |
| device 端 | `[&]` lambda 触发 dynamic alloca；`__maxnreg__`/`__grid_constant__` DTK 无；`__shfl_*_sync` 只有无 mask 版 | lambda → `__device__ __forceinline__` 辅助函数；属性直接删；shim 补重载且**别加 `__HIP_DEVICE_COMPILE__` 守卫**（host pass 会报未声明），`__half` 重载缺失会 ambiguous |
| warp 模型 | gfx936 wavefront 64 lane，但 `__shfl_xor(..., w=32)` 是 32-lane 子组 | 按 NVIDIA 32-lane warp 假设写的 kernel 数值正确；仍要对拍确认 |
| e2e | 架构硬锁（如 `sm()!=120`；gfx936 `sm()=93`）、thinking 模型首 forward 是几十 token prefill 不是 decode | 移植时改放行目标 gfx 的 sm 值；验证时打印真实 cols/tokens |

## 六、验收 / 判定（什么算做完）

1. **编译调优**：与对标实现同进程 A/B、多次取中位；同体慢 10%+ 且输出位级一致 ⇒ 先查 flag
   漏项（`derive_flags.py --fast-math`/`--sniff`），再查 kernel 本体。
2. **占用率**：`inspect_so.py` 读出的 `vgpr_count/spill_count` 能复现 CTA/CU（与 196608 预算对账）；
   改 `__launch_bounds__` 不算破墙手段。
3. **移植**：gfx 已探测、`--offload-arch` 显式、cuda 残留符号≈0（排除 `.prehip`）、最小 kernel
   CPU 参考对拍 PASS（fp32 容差 5e-3 能抓 O(1) 真 bug）、e2e 与原生模型同卡对拍。
4. **编译失败定性**：`Check failed` 的元凶必须由最小用例复现，不由猜测收口。

## 七、不适用（何时不用本域）

- 计时口径、噪声判定、PMC 读数与 roofline 对账 → `perf-roofline`；
- 候选队列、单实验、记账、交付格式 → `auto-iteration`；
- 只查某算子的形状/契约/档位事实 → 对应 `op-<算子名>` 卡，不读本域；
- 纯调参/换库选型 → `auto-iteration` 的选型索引（stack-design），本域只管「写/编/移」。

## 八、索引（旧文件原位；Phase C 前不删）

| 内容 | 旧位置（当前权威） |
|---|---|
| 编译调优全文、11 flag 表、codegen 二分 | [op-hip-compile/SKILL.md](../op-hip-compile/SKILL.md) |
| 编译配方/ISA 普查（MLS 的 kPack 前置条件等） | [build-recipes.md](../op-hip-compile/references/build-recipes.md)、[isa-census.md](../op-hip-compile/references/isa-census.md) |
| 工程级移植全文（triage/hipify/compat shim/链接 stub/e2e 定位） | `Plugins/dcu-operators/skills/dcu-cuda-to-hip-port/SKILL.md` |
| MFMA 不可用诊断、链接 stub 配方、e2e 精度调试 | `Plugins/dcu-operators/skills/dcu-cuda-to-hip-port/references/` 下 `mfma-availability.md`/`link-stub-recipe.md`/`e2e-accuracy-debug.md` |
| API 级移植 + 探针配方 | `Plugins/dcu-operators/skills/dcu-cuda-hip-port/SKILL.md` |
| 卡内手写移植案例（MoE GEMM1 / MQA） | [op-moe-layer-l1/kernels/](../op-moe-layer-l1/kernels/)、[op-hip-compile/references/build-recipes.md](../op-hip-compile/references/build-recipes.md) 的「附：本机实例」 |
