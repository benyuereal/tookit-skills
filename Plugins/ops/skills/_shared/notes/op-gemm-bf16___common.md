# op-gemm-bf16/_common.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-gemm-bf16/_common.py:1

op-gemm-bf16 卡的薄 adapter（COMP-SKILLS 公共化）。

本卡非活跃：变体实现已归档，只保留 build_inputs / reference / load_shape / ref-heavy。完整历史实现见 updates/archive/skills-2026-12-06/。

### Plugins/ops/skills/op-gemm-bf16/_common.py:42

fp32 参考。**刻意用 fp32 的 @，不用 bf16 的 torch.mm** ——
    bf16 是受测精度之一，拿它当 oracle 会掩盖误差。

### Plugins/ops/skills/op-gemm-bf16/_common.py:96

本卡非活跃：变体实现代码已归档到 updates/archive/skills-2026-12-06/。

    只保留 ref-heavy（fp32 参考）以支持正确性门与 bootstrap 冒烟；
    要复活某个变体，把对应实现从归档区取回并在这里加回分支。
    

### Plugins/ops/skills/op-gemm-bf16/_common.py:63

aiter 的 bf16 GEMM。

            **入参约定**：吃 (A[M,K], B[N,K])，与 lightop.gemm 一样需要转置。
            实测（2026-11-27）：传 B[K,N] 误差 1.36；传 B.T 误差 0.0037 合格。
            

### Plugins/ops/skills/op-gemm-bf16/_common.py:73

lightop.gemm 吃 (A[M,K], B[N,K])，**不是** (A, B[K,N])。

            实测（2026-11-26）：直接传 B[K,N] 误差 1.36（完全错），
            传 B.T 误差 0.0016（合格）。契约规定 A 是 [M,K]、B 是 [K,N]，
            所以这里必须转置 —— 转换放在 adapter 内部，不改变契约。
            
