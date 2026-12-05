# TODO(agent): 不要用 2>/dev/null 掩盖权限/报错
# 本目录是 /workspace/hbird-gemm 的**只读 vendored 副本**（权限安全，优先于原路径）：
#   build.sh / build_bf16.sh      —— aicc 编译配方（-mllvm flags 是测量的一部分）
#   kernels/grouped_fp8.hip       —— grouped GEMM 范例（最接近 MoE 的两段 GEMM）
#   src/grouped_host.cpp          —— grouped host 侧 dispatch
#   src/dispatch_bf16.cpp         —— bf16 dispatch（M 分档路由）
# 原路径 /workspace/hbird-gemm（root:root 750）曾导致 opb_c 读不到；
# 2026-12-05 已 chmod o+rX 修复，但**优先用本副本**保证可读。
# 版权归 hbird-gemm 项目；仅作本卡参考，不修改。
