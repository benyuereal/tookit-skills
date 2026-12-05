# hbird-gemm 参考模板（vendored 仓库共享副本，权限安全）
#
# 位置：`docs/reference/hbird-gemm/`（2026-12-06 由卡内 `kernels/reference/` 去重移出；
#       去重移出；真臂里用绝对路径 `/workspace/tookit-skills/docs/reference/hbird-gemm/`）
# 来源：/workspace/hbird-gemm（root:root，opb_c 过去读不到；已 chmod o+rX）
# 本目录内容（优先用这里的共享副本）：
#   build.sh / build_bf16.sh          —— aicc 编译配方（-mllvm flags 是测量的一部分）
#   kernels/decode128_bf16.hip        —— **bf16 稠密 GEMM 模板**（128x128 tile、MFMA、LDS 流水）
#   kernels/grouped_fp8.hip           —— grouped GEMM 范例（最接近 MoE 两段 GEMM）
#   src/grouped_host.cpp              —— grouped host dispatch
#   src/dispatch_bf16.cpp             —— bf16 dispatch（M 分档）
#   third_party/tl_templates/hcu/*    —— tl 模板（gemm_mls.h / atomic.h / copy.h …，decode128 依赖）
#
# 用法（attempt-51 的建议路线）：先照着 decode128_bf16.hip 写一个**可编译的稠密**
# bf16 GEMM（先正确后调 tile），再 grouped 化 + SwiGLU epilogue → run impl-hip-gemm1。
# 版权归 hbird-gemm 项目；仅作全仓共享参考（卡内不再带副本，避免每卡重复 1.3M）。
