# op-gemm-fp8/kernels/gemm_fp8_tilelang_preshuffle.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-gemm-fp8/kernels/gemm_fp8_tilelang_preshuffle.py:3

TileLang fp8 GEMM —— AMD MatrixCorePreshuffle 路径。

对应 SKILL.md §二 的 `tilelang` 变体来源：
  tilelang-hygon `examples/gemm_fp8/example_tilelang_gemm_amd_fp8_preshuffle.py`

本文件只负责把这条路径包成可调用的 JIT kernel，供 `_common.py` 的
`tilelang-preshuffle` 变体使用。不改数值、不做量化——输入已经是
float8_e4m3fn，输出 bf16，fp32 累加。

gfx938 的硬约束（SKILL.md §三 / §四）：
  - `target="hip"`（失败再试 auto / 缺省）
  - warp_size=64 由 AMD 后端按 arch 推出；threads 必须是 64 的倍数
  - `k_pack=2`（CDNA 系）；T.gemm 暴露该参数才传，否则交给后端默认
  - fp8 dtype 用 `float8_e4m3fn`（本机实测逐位精确，fnuz 有整体比例偏差）
  - B 以 (N, K) 布局入场 + `transpose_B=True`，布局转换在编译期完成

**验证状态（诚实记录）**：编写本文件时 uid=1001，`/workspace/tilelang-hygon`
是 root:root 750，`import tilelang` 直接 PermissionError，因此这里**没有在
本机跑过编译**。引擎以 root 运行时才看得见 tilelang。若编译不过，按候选
tilelang_preshuffle 的 expect_basis，该条转 impl-broken，不要用假实现绕过。

