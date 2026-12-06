# floor - module notes (verbatim from scripts/floor.py module docstring)

floor —— 「还能优化多少」必须出一个数（**入口**）。

判据与算法在 `Plugins/ops/engine/floor.py`，CLI（参数/打印/--write-card）在
`Plugins/ops/engine/cli.py`。本文件只负责把 `python3 -I scripts/floor.py ...`
转发过去，以及保留几个历史名字（`analyze` / `card_spec` / `load_ladder`）给
既有脚本与文档引用。

历史
----
这个文件曾经是**实现**：`analyze()` 在这里，`explore.py` 还要起子进程跑它
再解析 stdout 里的 JSON。那种结构下一次判断要跨两个进程、三份地板实现，
现在都收敛到 engine 了。
