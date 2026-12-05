# HIP 实现速查卡（先看这页，再决定要不要读别的）

## 三步（照抄命令）

```bash
# 1) 推参数（VGPR 预算 / tile 候选 / 占用率上限）
python3 -I kernels/derive_hip_plan.py --card .

# 2) 生成框架（compute 段 TODO，不是优化答案）
python3 -I kernels/gen_hip_kernel.py --card . --out kernels/gen/moe_ops_gen.cpp

# 3) 编译 + 跑（变体/候选已预置）
SRC=kernels/gen/moe_ops_gen.cpp OUT=kernels/gen/libmoe_gen.so bash kernels/build.sh
python3 -I ../../engine/loop.py -C . run impl-hip-native
```

> 参考模板（仓库共享、卡内不再带副本）：`/workspace/tookit-skills/docs/reference/hbird-gemm/`
> —— `build.sh` / `build_bf16.sh`（aicc 配方）、`kernels/decode128_bf16.hip`（bf16 稠密模板）、
> `kernels/grouped_fp8.hip` + `src/grouped_host.cpp`（最接近 MoE 的 grouped GEMM）。

## gemm1 专项计划（PMC 推导，先读这页）

：靶子=LDS 延迟暴露（4.53 cyc/条）、目标 gemm1 ≤72µs、结构约束 BK=32 双缓冲（保持 2 CTA/CU）、验收看 SQ_WAIT_INST_LDS 降到 ≤1.5。

## 契约（只记这些就够）

- 入口：`int moe_forward(const void* x, const void* gate_w, const void* w1,
  const void* w3, const void* w2, void* y, int M, int H, int I, hipStream_t)`
- 数据：bf16，x[M,H] / gw[E,H] / w1,w3[E,I,H] / w2[E,H,I] / y[M,H]；E=8, TOPK=2
- 参考（读 1 个文件）：`baselines/impl.py` 的 CFG + `baselines/kernels.py` 四段
  （gate_route / gemm1_swiglu / gemm2 / combine）
- 性能底线：≤1.5x base（0.157/0.261 ms）；目标：超过当前 champion，再冲 133.7 TF

## 不要做

- 不要 `2>/dev/null`（吞掉权限/不存在错误，实测误判环境）
- 不要重测 champion（`run impl-kpack`）—— 换弱 base 也不行
- 不要从零写：参考 baseline 结构（Triton→HIP 或 CUDA→hipify）后**超越**
- kernel 逻辑必须真写（`moe_ops.cpp` 的 TODO 去掉）；朴素 per-token 版只算冒烟
