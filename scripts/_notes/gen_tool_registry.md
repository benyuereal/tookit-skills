# gen_tool_registry - module notes (verbatim from scripts/gen_tool_registry.py module docstring)

gen_tool_registry —— 由 tool_probe 的**实跑结果**生成工具注册表。

为什么是生成而不是手写
----------------------
业主的硬要求：**没有 probe 证据不许写「实测可用」**。
手写注册表一定会漂：今天写了 available，明天换了 DTK 就失效，而没人会回头改。

所以这里的 pipeline 是：
    tool_probe.py --json  →  gen_tool_registry.py  →  data/ops/tool-registry.yaml

用户只要跑 `tool_probe.py --write-registry`，两者一次完成。

同时校验两条硬规则：
  1. 每条 status=available 必须有非空 probe 文本（证据）；
  2. playbooks 里引用的每个 id 必须在 tools 里存在。

用法
----
    python3 -I scripts/gen_tool_registry.py            # 生成
    python3 -I scripts/gen_tool_registry.py --check    # 与现有文件比对，不一致非 0
