# auto-iteration/cases/002-moe-pipeline/stage4_shared.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/auto-iteration/cases/002-moe-pipeline/stage4_shared.py:3

阶段 4：共享专家能否挪到独立 stream 与 routed 专家并发。

MegaMoE 自己承认这是短板：共享专家在融合核外，要等路由专家算完才启动。
所以这里测「挪到独立 stream 并发」是否真能赚。

**关键**：两者都是 GEMM，同属算力引擎（阶段 3 已证：同引擎双流重叠度仅 5.8%）。
所以预期是「不赚」——但要给机制解释，而不是只说「测了没变化」。

对照项：与「真 DMA 并发」的 100% 重叠做反差，证明不是测量方法的问题。


### Plugins/ops/skills/auto-iteration/cases/002-moe-pipeline/stage4_shared.py:40

两侧耗时量级必须可比，否则拒绝出结论。

    为什么要有这个断言：同一个坑踩过两次（阶段 3 用 1.6ms 配 27.5ms 测出 92%
    与 0%；阶段 4 用 17.4ms 配 0.31ms 测出 18.4%）。教训写成 README 不够，
    必须固化成检查。

    要 WAIVER 必须三项齐全，光说「量级确实不同」不算理由。
    
