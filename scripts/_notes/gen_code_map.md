# gen_code_map - module notes (verbatim from scripts/gen_code_map.py module docstring)

生成 `docs/CODE_MAP.md` —— 按「我要干什么」找文件，而不是按文件名猜。

## 为什么需要它

`scripts/` 有 110 个 .py，`engine/` 有 54 个模块，`pipeline/` 有 7 个模块。
实测的定位成本：

* 同名文件：`scripts/floor.py`（CLI）与 `engine/floor.py`（库）都在，
  `scripts/*_probe.py` 有 5 个（硬件探针），`engine/probe.py`（采信号）是第 6 个；
* 「算地板」这件事的入口在 `scripts/floor.py`，实现却在 `engine/floor.py`，
  而 `advance.py` 里还留着 `read_roofline()` 的转发 —— 新人（和 agent）
  第一次找一定找错；
* 66 个文件里有一半只有 docstring 才能看出用途，文件名（如 `state.py` /
  `inbox.py` / `recall.py`）完全看不出属于哪条链。

所以本文件**由脚本生成、并由测试守住**（`Plugins/ops/tests/test_code_map.py`）：
新增任何 .py 而不更新地图，测试就红。地图会腐烂，除非有人守。
