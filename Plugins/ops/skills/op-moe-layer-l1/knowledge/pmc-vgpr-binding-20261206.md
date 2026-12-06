# gemm1 驻留限位是 VGPR=80，不是 LDS 64KB（PMC 实测，2026-12-06）

来源：`runs/pmc/20261206T032638.json`（hipprof，kernel `_gemm1_swiglu`，launches=13，
sclk=1350MHz，contended=True），`runs/kernel-trace/trace.json`，`isa_probe`（747 条）。

## 关键读数（原值，未加工）
- `geometry.lds = 32768` B（**32 KB**，不是 roofline.json 里假定的 64 KB）
- `geometry.arch_vgpr = 80`、`sgpr = 32`、`wave_size = 64`、`wgr = 512`（=8 warps/CTA）
- `grd = 163840` = 320 CTA × 512 线程
- `SQ_WAIT_INST_LDS = 2,869,531`（主导 stall）· `SQ_INSTS_LDS = 632,832`
- `SQ_LDS_BANK_CONFLICT = 75,776`（≈12% LDS）
- `SQ_INSTS_VALU = 2,512,064` · `TCC_HIT/MISS = 928,705 / 273,673`
- kernel_trace：`_gemm1_swiglu` 42.6% / `_gemm2` 25.2% / `_gate_route` 5.5% / `_combine` 3.7%
  （`distribution`/`CatArrayBatched` 是 bench 输入构造，不在计时区）

## 结论（修正卡内旧归因）
roofline.json 把 `resident_ctas_per_cu=1` 归因为「LDS 64KB」。**实测 LDS 只有 32 KB**——
按 LDS 本可 2 CTA/CU。真正的限位是 **VGPR=80**：
`80 × 512 线程 × 2 CTA = 81,920 > 65,536 VGPR/CU` ⇒ 只能驻 1 CTA/CU。

这解释了历史反证：`BK=32`（LDS→32KB，按 LDS 模型可驻 2）**只降 LDS、不降 VGPR**，
实测反而慢 2.2%（roofline.json 自述）。**只降 LDS 不够，必须同时把 VGPR 压到 ≤64。**

## 对 2 CTA/CU 升级路径的约束
- 要 2 CTA/CU：`VGPR ≤ 64` **且** `LDS ≤ 32 KB`（LDS 已满足）。
- Triton 里降 VGPR 的杠杆 = 每线程累加器（BM×BN / (warps×64)）。
  champion：128×128 / (8×64) = 64 累加器/线程 ⇒ 总 VGPR 80。
  BM128/BN64 或 num_warps=16 可把累加器减半——但属已封 direction
  （`structure-residency` / `occupancy`，各已判死 2 次：impl-w16 / impl-bm64）。
- 因此 2 CTA/CU 在当前 Triton 形态 + 方向预算下**不可达**；需 HIP 重写（native-kernel-segment，
  已 2 次证伪封死）。这与 roofline「换结构才能上 ~180 TF」一致，但 ~180 TF 未实测、不可当结论。

## 复现
```
/opt/dtk/bin/hipprof --pmc --pmc-type 3 -o runs/pmc/ python3 <driver>
# 或 MCP: mcp__ops-toolbox__kernel_trace / pmc_counters / isa_probe
```
