# op-moe-layer-l1/baselines/impl_p0_lightop_moe_chain.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-moe-layer-l1/baselines/impl_p0_lightop_moe_chain.py:1

P0 换库适配器：lightop-moe-chain

候选：`p0-swap-lightop-moe-chain`（level=P0，direction=swap-library）
覆盖判据：{'binding_hit': True, 'binding': 'occupancy', 'binding_via': ['launch', 'memory'], 'hw_ok': True, 'not_for_clear': True}
预期：-3%

## 你要做什么（三步）

1. **把 `moe_layer(...)` 换成调 `lightop-moe-chain` 的真实 API**
   —— 保留数值契约（容差见卡内 `contract.yaml`），别改语义
2. **在 `_common.py` 的 `VARIANTS` 里加 `'lightop-moe-chain'`**
3. **在 `get_runner()` 里加分支**：`if name == 'lightop-moe-chain': return _load_lightop_moe_chain()`

## 为什么不能照抄 Triton 实现

换库是**换实现栈**，不是改 kernel。照抄等于又在 tile 调参（那是 P2），
把这一层（P0）最便宜的机会浪费掉 —— 这是卡里实测踩过的坑
（`method_catalog` §八：Triton tile 已到顶时继续调参是已知死路）。

## 判据

跑完 `loop.py run p0-swap-lightop-moe-chain` 后：
  · 比当前 base 快 >=3% → 换库有效，继续
  · <3% → **瓶颈不在实现栈**，回到 P1+ 层，别再在换库上耗


### Plugins/ops/skills/op-moe-layer-l1/baselines/impl_p0_lightop_moe_chain.py:32

MoE 整层前向（用 lightop-moe-chain 实现）。

    TODO: 换成调 lightop-moe-chain 的真实入口。签名对齐 `_common.get_runner('lightop-moe-chain')`
    的调用约定；输出必须与 `_common.reference()` 在 contract.yaml 容差内一致。
    
