# op-moe-w8a8/_common.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-moe-w8a8/_common.py:1

op-moe-w8a8 卡的薄 adapter（COMP-SKILLS 公共化）。

本卡非活跃：变体实现已归档，只保留 build_inputs / reference / load_shape / ref-heavy。完整历史实现见 updates/archive/skills-2026-12-06/。

### Plugins/ops/skills/op-moe-w8a8/_common.py:60

fp32 稠密参考：逐 token 逐专家算，再按 gate 加权求和。

    故意写成「最笨但最可信」的实现——它不需要快，只需要对。
    

### Plugins/ops/skills/op-moe-w8a8/_common.py:85

返回 callable(*inp) -> out。

    **没有可用后端就抛**——本机尚未安装 lightop / aiter 的 MoE 后端时，
    这是最常见情况。gate 会因此 FAIL 并显示这条消息，这正是要的效果。
    

### Plugins/ops/skills/op-moe-w8a8/_common.py:98

本卡非活跃：变体实现代码已归档到 updates/archive/skills-2026-12-06/。

    只保留 ref-heavy（fp32 参考）以支持正确性门与 bootstrap 冒烟；
    要复活某个变体，把对应实现从归档区取回并在这里加回分支。
    

### Plugins/ops/skills/op-moe-w8a8/_common.py:41

重量级 fp8 模拟：按 e4m3 量化再反量化回 bf16。

        这样参考实现能用 bf16 直接算，且与真实 kernel 吃到的数值一致。
        
