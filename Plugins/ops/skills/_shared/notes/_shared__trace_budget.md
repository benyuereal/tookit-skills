# _shared/trace_budget.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/_shared/trace_budget.py:1

从 torch-profiler trace 提取本卡算子段的子算子预算（7 张卡共用一份）。

这是把「线上 profile 里的热点」映射到「算子卡」的通道：trace 里是 kernel 级时间，
卡片里是算子级，中间差一层。只读 trace，不跑 kernel；缺 trace 明确退出，不给空结果。

卡内 `trace_budget.py` 是 3 行 shim，把本卡的 kernel 名片段传进来：

    from trace_budget_impl import main
    if __name__ == "__main__":
        sys.exit(main(KERNEL_PATTERNS))

