# op-moe-layer-l1/_common.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-moe-layer-l1/_common.py:3

op-moe-layer-l1 的 adapter：lightop 原生链 + 可调 config 的变体。

## 为什么这么写

这张卡是我们自己（不是臂）在跑的对照：先用引擎把 **lightop 自己的旋钮**扫到顶，
再决定要不要往 skill 卡里写别的结构。所以变体全部围绕「同一条链、不同配置」，
一次只动一个旋钮，别的都不许变：

    lightop-1000-128   基线配置（asm kernel，align block 128）
    lightop-577-64     同链路，MODE/BLOCK 换档（必须配套：577→64）
    lightop-568-32     同上（568→32）
    lightop-500-16     lightop 调优表未命中时的回落档（D 臂用的就是它）
    lightop-persist    1000/128 + buffer 常驻（去掉每次调用的分配）
    fused-gate         1000/128 + Triton 单 kernel gate（替掉 torch 的 5 个派发）

## align 必须用安全写法（踩过的坑）

`lightop.moe_align_block_size` 的便利封装用 `torch.empty` 分配 sorted_ids，
初始化被注释掉（`moe_align_sum.py`）；kernel 只写到 npp，block 对齐出来的尾巴
没写。grouped GEMM 按 `ceil(max_pad/BS)` 个 block 全量迭代，会读到尾巴上的野值。
首次分配是新页（全 0）时不崩，遇上缓存分配器复用脏块就 VM fault。
所以这里**直接调底层 op 并预填**：sorted_ids=numel（非法 token 标记）、
expert_ids=-1（跳过的 block）。

