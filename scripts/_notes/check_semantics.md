# check_semantics - module notes (verbatim from scripts/check_semantics.py module docstring)

check_semantics —— 比较两个实现前，先断言它们的「活」是一样的。

为什么需要它
------------
2026-11-23 我们拿「只写 1 份输出（201 MB）」的 kernel 去比 lightop 的
「写 2 份（268 MB）」，得出「快 1.18×」——**少干 1/3 的活然后说自己快**。
等语义对齐后实际慢 6.7%。

`variants.yaml` 里其实早写了「会原地改写输入」，但它只说了改写、没说输出几份。
信息在，但不在机器能读的位置。这个脚本把「能机读」补上。

用法
----
    python3 -I scripts/check_semantics.py <card_dir> a b       # 比较两个变体
    python3 -I scripts/check_semantics.py <card_dir> --list    # 列出所有变体的语义
    python3 -I scripts/check_semantics.py <card_dir> --selftest

退出码：0 = 可比较；1 = 不可比较（会说明差在哪）；2 = 用法/文件问题。
