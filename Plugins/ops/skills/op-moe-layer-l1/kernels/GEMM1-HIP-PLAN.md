# gemm1 HIP 实现计划（PMC 推导，不是现成 kernel）

> 用途：把「为什么慢、目标多少、结构怎么选、怎么验收」一次写清，agent 不用再自己推。
> 来源：attempt-43 新鲜 PMC + roofline + kernel_trace（2026-12-05）。
> 这不是优化答案，是**约束与验收**；具体 kernel 要按 `kernels/QUICKSTART.md` 自己写。

## 1. 靶子（为什么是 gemm1）

| 段 | 耗时 | 占层 | 现状 |
|---|---|---|---|
| gemm1_swiglu | ~105 µs | **42.6%** | LDS 延迟暴露（SQ_WAIT_INST_LDS / SQ_INSTS_LDS = **4.53 cyc/条**）|
| gemm2 | ~? (~32%) | 次之 | 同族 grouped GEMM |
| gate | 13.6 µs | 5.5% | HIP 改写已实测无增益（refuted）|
| combine | 9.4 µs | 3.8% | 手写 HIP 已在冠军链（有效）|

PMC 事实（attempt-43，卡 0 独占、gemm1 稳态）：
- `lds=32768 B`、`arch_vgpr=80`、`wave_size=64`、`residency=2 CTA/CU`、**约束=LDS 不是 VGPR**
- `SQ_WAIT_INST_LDS=2.93M`、`SQ_INSTS_LDS=632.8k` → **4.53 cyc/条 LDS 指令**
- `SQ_LDS_BANK_CONFLICT=75.8k`（LDS 的 12%，不是主因）；`VMEM_RD:WRITE=33.5:1`（非带宽受限）
- 结论：不是 tile 形状问题（tile 扫描已证伪），是**流水/预取深度与 LDS 读形态**问题。

## 2. 目标（公式推导）

- 目标 1（grid bound 133.7 TF）：gemm1 8.59 GF ÷ 133.7 TF = **64.2 µs**
  （当前 95.8 µs → 需 −33%）
- 目标 2（同形状 achievable 213.9 TF）：40.2 µs（这一档需要结构+ISA 双突破，先不设为本轮验收）
- 本轮验收：gemm1 段 A/B **≤0.75x**（≈72 µs 内）或整层 pub-2048 **< 0.15696 ms**（冠军）

## 3. 结构约束（从预算反推）

LDS 预算：`2 CTA/CU` 需要每 CTA ≤ 32 KB（现有 32768 B 正好卡线）：
- **BK=32 双缓冲**：A 128×32×2B=8 KB + B 32×128×2B=8 KB，双缓冲 32 KB → 保持 2 CTA/CU ✅
- BK=64 双缓冲 = 64 KB → 掉到 1 CTA/CU（**不要**）
- 若坚持 BK=64：单缓冲 + 异步预取（`buffer_load` early issue），但要把 waitcnt 显式压到 1 段

VGPR 预算：`65536 / (2 × 64 × threads)`：
- BM128/BN128、wave64、8 warps：`65536/(2*64*512)=1` → 每线程 ≤ 64 VGPR 才能 2 CTA/CU；
  现有实现 arch_vgpr=80 → 若走 2 CTA/CU 必须把累加器/暂存压到 ≤64（用 LDS 暂存 epilogue）。
- 若 1 CTA/CU 也能靠流水隐藏：arch_vgpr ≤128 可接受，但需重新算占用收益（不推荐，PMC 已显示 2 CTA/CU 已达成仍慢）。

LDS 读形态（关键）：
- 现状 ISA：`ds_read2st64_b64`×38、`ds_read_b32`×0 —— 已是 LDS 居民但**每条等 4.53 cyc**；
  说明问题在**依赖链等待**不在宽度。
- 目标：双缓冲 + 每轮 K 迭代前把下一块 A/B 的 `buffer_load` 提前发出（预取 1-2 块），
  让 `ds_read` 依赖的等待被 MMA/满载掩盖；K-major 布局让 ds_read 走连续 64/128 位
  （若用 swizzle，保持 48B 跨步也可）。
- 验收时看 `SQ_WAIT_INST_LDS / SQ_INSTS_LDS` 是否从 4.53 → ≤1.5。

## 4. 实现步骤（照 QUICKSTART 的三步，不重写）

1. `python3 -I kernels/derive_hip_plan.py --card .`（拿 tile/VGPR 预算）
2. `python3 -I kernels/gen_hip_kernel.py --card . --out kernels/gen/moe_ops_gen.cpp`
3. 在生成框架里填 `gemm1` 段：BM128/BN128/**BK32 双缓冲**、mfma_16x16x16、swiglu epilogue
   （sigmoid 用 fast math `v_rcp`/exp2，无需 IEEE 除法）、输出 fp32→bf16 累加
4. `SRC=... OUT=... bash kernels/build.sh` → `loop.py run impl-hip-gemm1`
5. 记录 `runs/pmc/` 的 LDS wait/占用；A/B 同形状 ≥50 iters

## 5. 不许\n\n- **不许整层重写成 dense-8×/rocBLAS 版**：8 倍算力换占用必慢（attempt-46 实测 1.118ms，7.1×）；只做分段替换

- 不许重测 champion（`run impl-kpack` 换弱 base 也不行）
- 不许再单独重写 gate_route（已证伪，见 brief「已证伪·别重试」）
- 不许把 tile 扫描当进展（tile 方向已封）
\n## 6. attempt-52 实测（2026-12-05）：第一版为什么慢\n\n- 实现：HIP gemm1 用 **VGPR 暂存 + 单 barrier**，未用 async LDS copy；66 VGPR（8 warp 版）→ **1 CTA/CU**。\n- 诊断实测：gemm1 **160 µs（8 warp）/ 176 µs（16 warp） vs Triton 99 µs** → 慢 60%+；candidate cost_account 判 net_negative → 引擎 REFUTED_COST_ACCOUNT（未消耗实验轮次）。\n- 结论：**必须用 async LDS copy 做双缓冲**（gfx938 支持 `global_load_lds`/`buffer_load … lds` 形式的 global→LDS 直写），保持 ≤64 VGPR 与 32KB LDS → 2 CTA/CU；VGPR 暂存会把占用打到 1 CTA/CU，必慢。\n- 验收顺序：先看 `residency=2 CTA/CU` 与 VGPR/LDS，再看 gemm1 段耗时是否 ≤ Triton 99µs，最后才看整层。\n