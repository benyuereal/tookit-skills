# op-moe-layer-l1/baselines/impl_p0_aiter_ck_moe.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-moe-layer-l1/baselines/impl_p0_aiter_ck_moe.py:1

P0 换库适配器：aiter-ck-moe

候选：`p0-swap-aiter-ck-moe`（level=P0，direction=swap-library）
预期：-3%

## 换的是什么（不是改 kernel）

原实现（`impl.py` / `impl-hip.py`）的两段 grouped GEMM 是**自己写的 Triton kernel**：
每个 CTA 先用 `_block_map` 把 block 映射到 (expert, 行区间)，再按 counts 逐块搬 A。
库版本（`aiter.ck_grouped_gemm_moe`）把这一层交给 CK：每 expert 一个 [M_i, K] 张量，
M_i 动态，内部对齐到 64 行后发 grouped launch，输出切回逻辑行数。
⇒ 比的是**库的 grouped-GEMM 调度** vs 我们的 Triton 调度，不是 tile 参数（P2 才是调参）。

## 保留什么（数值契约不能变）

· gate 段（`_gate_route`）与 combine 段仍用卡内实现 —— P0 只换 GEMM 库，
  不越权改别的段；
· w2 之后按路由权重加权、再两路相加的语义与 `impl.py` 一致；
· 输出 y[M,1024] bf16，容差见 contract.yaml。

## 已知边界（换库的固有成本，记进账）

· `ck_grouped_gemm_moe` 收「每 expert 一个张量」，所以要先按 counts 切 x
  （一次 index_select ×E）与把结果 scatter 回 token-major（index_copy_ ×E）。
· counts 要从 device 取一次到 host（.tolist()）。
这三点都是换库换来「一次 grouped launch」的代价；P0 判据就是
「若总收益 <3%，说明瓶颈不在实现栈」。

