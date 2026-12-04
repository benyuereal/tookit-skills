# 外部参考：GPU/Ascend 算子开发优化架构（业主提供，2026-11-28 版）

> 来源：AINFRA《GPU 与 Ascend 算子开发优化架构》。
> **用途**：作为我们引擎工作流的**对照基准**，不是照搬。

## 00 一句话总览

**两种架构的哲学不同**：
- GPU = 通用并行机 —— 大量无工作（线程），靠调度器切换延迟
- Ascend = 专用流水线工厂 —— 把数据流在片上多次复用，同时让计算与搬运重叠

共同底座：数据只在晶片上放，多次复用几次，同时让计算与搬运重叠。区别只在"片上有什么"（Shared Memory vs UB）、"搬运通道"（cp.async/TMA vs MTE）。

## 01 硬件底座

| | NVIDIA GPU（SIMT + 多级存储）| Ascend（SPMD + 显式通路）|
|---|---|---|
| 并行 | Thread→Warp→Block→Grid | AI Core: Scalar → Vector → Cube |
| 存储 | Registers → Shared Mem → L1/L2 → HBM | UB → L1 → L0A/L0B/L0C → GM |
| 同步 | `__syncthreads()` | EnQue/DeQue Pipe |

**Ascend 存储层级——所有计算必须在 UB 中进行**：
```
GM (HBM) → L1/0A/L0B/L0C → Registers
```

## 02 编程模型：三代抽象演进

| 代次 | 代表 | 抽象单元 | 编译器 |
|---|---|---|---|
| 第一代 | CUDA/C++ | Thread, Warp | 11万行 |
| 第二代 | Ascend C | Tile / 块 | 数万行 |
| 第三代 | Triton | Tile | 数千行 |
| 第四代 | TileLang | Tile | **自动优化** |

**关键**：CUDA → Ascend C → Triton → TileLang，抽象层级逐级提高，**都表达"块"级像素**。
Triton 的 Block = Tile 抽象，代码能自动调优；TileLang 是 Triton 在 DSL 层面的进一步封装。
**从 CUDA 迁到 Ascend C 成本最高，但 Triton 与 TileLang 甚至不用重写（高层抽象通吃）。**

## 03 性能方法论：Roofline + 优化闭环 ★核心

### 第一步必做：roofline，先判断受什么限制

**算算术强度 AI = FLOPs / Bytes**
- P = min(峰值算力, 带宽 × AI)
- 当 AI ≈ 峰值算力 / 峰值带宽 → **拐点**

**在哪里受限 → 优化方向完全不同**：
- **带宽受限**（memory-bound）：减少访问量最好
- **计算受限**（compute-bound）：提升计算效率
- **延迟受限**（latency-bound）：增加并行度

> **LLM 中大部分 kernel 是 memory-bound**：Softmax、Attention、大部分 GEMM 变体都是
> memory-bound，**优化方向从源头减少访存/存储**。

### 系统可执行优化闭环（8 步）

```
基线测量 → Profiling → Roofline 定位 → 生成候选
   ↑                                        ↓
   └────── 验证收益 ←──── 实现 ←──────────┘
```

| 步骤 | 目的 | 工具（NVIDIA）| 工具（Ascend）|
|---|---|---|---|
| 系统级 profiling | 看整体效率 | nvidia-smi / nsys | msprof, board health check |
| Kernel 级 profiling | 看占用率/访存/停等 | Nsight Compute | msadvisor / msprof |
| Roofline 定位 | 判断瓶颈类型 | Nsight Compute / 手算 | 手算 + msprof |
| 候选生成 | 改什么方向 | 经验 + 分析 | 经验 + 分析 |

**指标 GPU Utilization**：kernel 可跑高 100% SM 都在运算，但 **TOF/FLOPs 不到峰值 15%**，
Nsight Compute / `ncu` 可解析。

## 04 GPU 可执行优化清单

| 类别 | 手段 | 看点/效果 |
|---|---|---|
| memory-bound | 合并访存 | warp 内访问连续，硬件合并访存 |
| | 向量化 | load/store 128 bit |
| | 消除 bank conflict | 共享内存 32 bank 对齐，padding/swizzle |
| | 分块 | shared mem 块 -> 减少 HBM 访问 |
| compute-bound | 寄存器分块 | tile-per-block 提高复用 |
| | 双缓冲 | 计算与访存重叠 |
| | warp specialization | 计算 warp 与搬运 warp 分工 |
| 混合 | 算子融合 | 把相邻算子融进同一 kernel |

### 写 kernel 前必须问的四个问题

1. 这个 kernel 到底在干什么？
2. 写对了吗？（正确性）
3. 是否需要合并非计算数据？（消除不必要的 kernel）
4. 是否有 bank conflict？（决定下一步用什么缓冲）

**Blackwell 实例**：用 warp specialization 把数据披到片上，把 Allreduce/Reduce 计算链接成一个 kernel。

## 05 Ascend 可执行优化清单

### Tiling（基础）
- block_m < block_m，block_n < block_n
- **Tiling 三件套**：tile 尺寸 / 双缓冲 / 流水并行
  - 典型：当前 tile 64×128×256，**算 128MB 重载**
  - 使能后：tile 64×128×256 全流水，**理论提升 40-50%**
- 双缓冲（流水线气泡池）：把搬运/计算分成不同时间片，让下一块数据与当前计算重叠
  - `T.Pipelined`、`tile_gemm` 封装
  - **收益参考**：临时 bufferscan 慢 23%，放到 L2 后 8.3%

### 算子融合：打破内存墙
```
单算子：   读 GM → 算 → 写 GM → 读 GM → 算 → 写 GM（重复多次）
融合算子： 读 GM → 算 → 写 GM 一次完成（一趟）
```
- **收益**：读取次数少，整体带宽降 30-40%，能效提升 30-40%
- **推荐用（融合）**：L2 能用（跨算子超出 Tar 的读写）

### 其他手段
| 手段 | 效果 |
|---|---|
| 精度转换 | FP32→FP16/BF16，传输带宽减半 |
| Padding 对齐 | GM 512B 对齐，FP32 宽 16 元素 |
| L2 直通 | 中间结果不落 GM，用很 mini 缓冲 |
| **小矩阵长度 L1** | **降 LDS 见** |
| 调整分配 | 梯度集合：分组 AllReduce |
| Token 负载均衡 | Auto Tiling + Tiling 参数调优 |
| **AOE 自动调优** | **自动 Tiling 参数搜索** |

## 06 典型案例：把方法论串起来

### GEMM 优化路径（跨平台通用）
```
朴素实现 → 分块 Tiling → 消除 bank conflict → 双缓冲流水 → Tensor Core
```
**融合 cdma 消除**：每级访存 3-5×，可共享数十倍；小写（256×256）营造继续优化生效；大矩阵用 Tile 的 Tiling 更有效。

### FlashAttention：IO-aware 的典范
- Q/K/V 是 3×（128×128），8 个 block，MoE 矩阵 = 1024×1024
- **4 步算子**：分块矩阵每块 + 2 个 LDS 交换 + 4 个流水阶段
- **融合掉 Softmax**（他人）做，无需大批量中转，计算快 3×，带宽降 80%

## 07 系统可执行总纲/避坑 ★最重要

### 优化优先级表（按"省钱 / 时间 / 成功率"分层）

| 优先级 | 手法 | 成本 | 典型收益 |
|---|---|---|---|
| **P0** | **Roofline 定位** | **最低** | **避免方向错误** |
| **P0** | **换库**（cuBLAS/CUBLAS）| **最低** | **直接调用成熟库** |
| P1 | 算子融合（fusion）| 中 | 减少访存 |
| P2 | Tiling 尺寸 / 双缓冲 / 流水 | 中高 | 提升 40-50% |
| P3 | Tensor Core / warp 专门化 | 高 | 提升 2-3x |

### 常见误区
- block 越大越好？ occupancy 开越高？ memory-bound 就要开大 block？
- 计算受限就用 Tensor Core？（Triton 在 SM ≥ 8 时，Tensor Core 在 SM 内自动生效）
- **Triton 比 CUDA 快？** Triton 在 Triton 与 CUDA 之间，CUDA 手写代码普遍更强

### 核心结论（四句话）

1. **先看 roofline 定位** —— LLM 里大多数算子是 memory-bound，优化核心是**减少访问量并增加复用**
2. **两层并行同行** —— GPU 的 Shared/TMA 与 Ascend 的 UB/MTE 是同一思想的两种实现：片上复用 + 搬运重叠计算
3. **三件套** —— Tiling（**初调**）+ 双缓冲（**流水**）+ 流水（**并行**），系统级可再提升 2-3 倍
4. **验证收益** —— 以端到端 TTF/TPOT 为准，不要只看单个 kernel

---

## ⚠️ 关键提醒（给我们引擎的）

**P0 的第二条是「换库」** —— 用现成的 cuBLAS/hipBLASLt/CUTLASS 直接替换朴素实现。
**这条成本最低、收益最大，却在我们的工具链里没有任何工具支撑。**

我们的 `method_options` 有 31 个方法，但它给的「触发指标 + 耦合约束 + 死路过滤」
里有没有「换库」这一档？需要核实。
