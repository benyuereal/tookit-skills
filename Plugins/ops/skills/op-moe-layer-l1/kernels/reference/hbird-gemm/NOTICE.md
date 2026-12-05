# TODO(agent): hbird-gemm 参考模板（vendored，权限安全）
#
# 来源：/workspace/hbird-gemm（root:root，opb_c 过去读不到；已 chmod o+rX）
# 本目录内容（优先用这里的副本）：
#   build.sh / build_bf16.sh          —— aicc 编译配方（-mllvm flags 是测量的一部分）
#   kernels/decode128_bf16.hip        —— **bf16 稠密 GEMM 模板**（128x128 tile、MFMA、LDS 流水）
#   kernels/grouped_fp8.hip           —— grouped GEMM 范例（最接近 MoE 两段 GEMM）
#   src/grouped_host.cpp              —— grouped host dispatch
#   src/dispatch_bf16.cpp             —— bf16 dispatch（M 分档）
#   third_party/tl_templates/hcu/*    —— tl 模板（gemm_mls.h / atomic.h / copy.h …，decode128 依赖）
#
# 用法（attempt-51 的建议路线）：先照着 decode128_bf16.hip 写一个**可编译的稠密**
# bf16 GEMM（先正确后调 tile），再 grouped 化 + SwiGLU epilogue → run impl-hip-gemm1。
# 版权归 hbird-gemm 项目；仅作本卡参考。
