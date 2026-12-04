
## 七、2026-12-05 ISA 实测：SwiGLU 的除法与 MMA 同量级

口径：gfx938 / 卡 0 独占 / `loop.py paired` 四轮 ABBA / event_batched / sclk 1200 MHz。

| # | 结论 | 证据 |
|---|---|---|
| 1 | **gemm1_swiglu 里 64/792 条指令（8%）是 sigmoid 的 IEEE 除法**：`v_div_scale_f32`×32 + `v_div_fmas_f32`×16 + `v_div_fixup_f32`×16，而 MMA 只有 96 条 | 卡内 `runs/isa/gemm1_swiglu.ISA` |
| 2 | **换成 inline `v_rcp_f32`（16 条）后，整层的 A/B 收益在噪声内**：pub-2048 四轮比值 1.0111/0.9990/1.0139/0.9955（门限 1.0204），pub-4096 全部 ≈1.000 | `runs/paired/20261205.jsonl` |
| 3 | ⇒ **指令计数 ≠ 关键路径**。这条与 §三「砍掉最大一块 VALU 只换回 1.1%」同结论：除法不在这条 kernel 的串行链上，砍掉它的发射周期被访存/MMA 掩盖了。 | 同上 |
| 4 | **数值代价**（若要重开）：vs impl-hip max_abs=0.015625（42/2M 元素变化）、cos=1.000000000；vs fp32 参考 max_abs=3.1e-2、cos=0.9999945，契约 rtol 0.02/max_abs 0.05 可过 | `loop.py run impl-fastmath` 的 acc 段 |
| 5 | **坑：Triton 在本后端忽略 `ieee_rounding=False`** —— `tl.sigmoid` / `tl.fdiv(...,False)` / `exp2+除法` 三种写法编译出**完全相同的** 64 条 IEEE 除法序（maxdiff=0）。要换指令只能走 `tl.inline_asm_elementwise` | 同机微测（/tmp/fmtest，结果已抄进本条） |
| 6 | **aiter `ck_moe` 在 bf16 上是空壳**：返回 fp32 全 0，自身打印 `unsupported fused_moegemm traits, prec_i=bf16` ⇒ P0 换库这条臂在本机不可用（`ck_grouped_gemm_moe` 可用但需 D2H 取 counts，与 CUDA graph 捕获冲突） | `loop.py impl-broken p0-swap-aiter-ck-moe` 记录 |
