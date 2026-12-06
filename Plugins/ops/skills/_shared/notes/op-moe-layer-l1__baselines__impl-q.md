# op-moe-layer-l1/baselines/impl-q.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-moe-layer-l1/baselines/impl-q.py:1

impl-q: impl-a + 去掉每次调用的输出 clone + 可换 gate 配置。

`impl-a` 在 run() 末尾对私有输出 buffer 做 `.clone()`（M=2048 时 8 MB 纯搬运，
M=4096 时 16 MB）。bench 口径不要求输出可长期持有，clone 只是保险，
去掉后语义不变（每次调用仍写满整个 y）。

