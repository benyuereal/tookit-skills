# op-hip-compile/inspect_so.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-hip-compile/inspect_so.py:2

从编好的 HIP .so 里读设备 ELF，给出每个 kernel 的 VGPR/SGPR/LDS 与占用率。

为什么需要它：occupancy 不能猜。`aicc -shared` 产出的 .so 里，host ELF 之后还内嵌一份
设备 ELF（在 `.hip_fatbin` 段里）；设备 ELF 的 `.note` 段带 AMDGPU metadata，里面有
`.vgpr_count` / `.sgpr_count` / `.group_segment_fixed_size`。本工具把它们读出来，
按「每 CU 能驻几个 CTA」算占用率。

用法：
  python3 inspect_so.py libx.so
  python3 inspect_so.py libx.so --threads 256 --lds 28672
  python3 inspect_so.py libx.so --json

占用率公式：
  CTA/CU = min(VGPR_BUDGET / (vgpr * threads), LDS_BUDGET / lds_bytes)
VGPR_BUDGET 默认 196608（768-VGPR 模式 = 4 SIMD × 64 lane × 768），因为本项目 kernel 都用
`-mllvm=-support-768-vgprs=true`；未开该 flag 的库要传 `--vgpr-budget 65536`。
2026-11-13 校准：hbird-gemm 172 VGPR × 512 线程实测 2 CTA/CU，只有 196608 能复现（65536 算出 0）；
本仓库 LDS 探针（28672→40960 强制 1 CTA）实测 +68%，与基线 2 CTA/CU 一致。

