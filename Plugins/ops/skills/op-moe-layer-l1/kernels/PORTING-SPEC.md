# PORTING-SPEC —— 从当前 baseline 机械移植到 HIP（自动生成）

## 当前 baseline

- tag：`impl-kpack` · 后端：**triton** · 耗时：0.15695899724960327 ms（shape=pub-2048）
- 实现链：`baselines/impl-kpack.py`、`baselines/impl.py`、`baselines/kernels.py`

## baseline 的每段 CFG（移植时保持一致）

| 段 | 配置 |
|---|---|
| gate | `{"BM": 32, "BK": 128, "EP": 16, "num_warps": 2, "num_stages": 2}` |
| g1 | `{"BM": 128, "BN": 128, "BK": 64, "num_warps": 8, "num_stages": 2}` |
| g2 | `{"BM": 128, "BN": 128, "BK": 64, "num_warps": 8, "num_stages": 2}` |
| comb | `{"BM": 32, "BN": 128, "num_warps": 4}` |

## baseline 的 kernel 清单（逐个翻译）

- `_gate_route`
- `_block_map`
- `_gemm1_swiglu`
- `_gemm2`
- `_combine`

## 性能分析数据（决定往哪超越）

- 当前 achieved_tf：**89.67**；achievable_tf：213.9；binding：occupancy
- 上限：当前 grid/occupancy = 133.7 / 90.0 TF；升级路径：降 VGPR（BLOCK_M 256→128 或降低每线程累加器数）以提高 CTA/CU 驻留 —— PMC 实测 residency_by_vgpr=1 是瓶颈，residency_by_lds=2 说明 LDS 不是
- 实测：95.8 µs；PMC：arch_vgpr=80、residency_by_vgpr=4、limiter=vgpr
- 公式推导（derive_hip_plan）：1 CTA/CU ⇒ VGPR≤128；2 CTA/CU ⇒ VGPR≤64；4 CTA/CU ⇒ VGPR≤32
- 可行 tile 候选：BM64/BN64/w4、BM64/BN64/w8、BM64/BN64/w16、BM64/BN128/w8、BM128/BN64/w8、BM64/BN128/w16
- 占用率理论加速：{"residency_2": {"ideal_us": 47.9, "ideal_speedup": 2.0, "formula": "measured_us*cta_per_cu/2（假设线性于驻留，未计流水/带宽饱和）"}}

## 参考 baseline 并**超越**（不是照抄，也不是从零写）

1) 定位 baseline 实现链（上面 files）：baselines/impl-kpack.py、baselines/impl.py、baselines/kernels.py
2) **参考 baseline**（不要求逐行 1:1）：cuda → hipify 后按下面性能数据改造；triton → 读懂每个 kernel 的 grid/block/tile/数值约定，再用 HIP 结构实现（可借鉴 hbird-gemm 的 MMA/LDS 模板）
3) 先对齐正确性（contract 容差）；性能底线 = 当前 baseline（不能更慢）
4) **目标是超越**：用下面的性能分析数据（TF/上限/驻留/VGPR/每段耗时）决定往哪打；冲 grid_bound（133.7 TF）方向，而不是只到 1.0x
5) 每步用 ISA（isa_probe）与 PMC（pmc_counters）验证，不猜；tile/LDS/mfma 参数用 kernels/derive_hip_plan.py 推

## 禁止

- 无依据地从零写（不参考 baseline 的算法/结构/CFG）
- 每 token 一个 block 的朴素 GEMM（attempt-38：19.55ms = 124x base）
- 跳过正确性对齐直接调 tile（数值契约先过）
- 把「达到 baseline」当终点（目标是超越，底线只是过滤器）


## 已验证的渐进 HIP 打法（impl-q → impl-hip，2026-12-04 实测）

**不要一上来重写 GEMM。** 卡里有真实成功路径（当前冠军链已包含）：

| 步骤 | 改了什么 | 实测 |
|---|---|---|
| impl-q | 去掉每次调用的输出 `.clone()`（8MB@2048 / 16MB@4096 纯拷贝）+ gate BM=16 | 0.17632 / 0.29120 vs impl-a **−4.75% / −5.01%** |
| impl-hip | **只把 combine 段换成手写 HIP**（`moe_combine_k`：TOPK 路 fp32 累加→bf16、block0 顺带清 counts；用 torch `load_inline` 编译，ROCm 下走 hipcc，`-O3`），gate/gemm1/gemm2 保持 Triton | 0.16272 / 0.26816 → 比 impl-q **再 −7.7%**；比 impl-a **−11.9%/−12%** |
| impl-fastmath | ISA 发现 SwiGLU 除法≈10% 指令 → `fdiv fast`/v_rcp | 再 −1.8%/−2.7% |
| impl-kpack | Triton 后端 `kpack=2` | 再 −3.2%/−3.6%（pub-2048） |

**结论**：小段（combine/gate/epilogue）换成 HIP 的收益来自 Triton 固定开销与
冗余搬运，不是矩阵乘重写；这一步**风险低、已验证**。
当前冠军链：impl-kpack → impl-fastmath → impl-hip（HIP combine）→ impl-q → impl.py。

**下一步建议**（按此顺序，不要从零写 GEMM）：
1. 把 `_gate_route` 换成 HIP（小 kernel，同 combine 套路）；
2. 再考虑 gemm1/gemm2 的 epilogue 融合（SwiGLU/路由权重）落 HIP；
3. 最后才碰 GEMM 主体（tiling/LDS/mfma）。

