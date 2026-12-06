# auto-iteration/loop.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/auto-iteration/loop.py:3

兼容 shim —— 实现已迁到 `Plugins/ops/engine/loop.py`。

**本文件不含实现。** 保留 3 个迁移周期，不打断现有引用。
边界规则见 `docs/architecture/ENGINE.md`；行数与零函数定义由 test_loop_uniqueness 守住。

⚠️ 已知局限：被 import 时只拷名字，**不共享可变全局**。
测试若改 `loop.VERIFY_TIMEOUT_S` 再调函数会失效——那类测试应直连 engine。

