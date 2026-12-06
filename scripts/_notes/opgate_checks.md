# opgate_checks - module notes (verbatim from scripts/opgate_checks.py module docstring)

ops 门禁的检查函数（从 hooks/ops_gate.py 拆出来）。

hook 自己只负责「什么时候问、问到了怎么拦」；这里放「问什么」——A/B/C/D 契约与
身份、E 编译产物、F verified 提案。判定本身仍然只调用 opverify / opmanifest /
loop.py 里已有的函数，本模块不重新实现一遍判定逻辑。

`Checks` 以 root 为构造参数，测试可以指向临时仓库树。
