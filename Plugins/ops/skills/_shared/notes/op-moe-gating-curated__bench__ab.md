# op-moe-gating-curated/bench/ab.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-moe-gating-curated/bench/ab.py:3

通用 A/B 适配器 —— 由 `scripts/op_bootstrap.py` 拷进新卡的 bench/ab.py。

契约见 `engine/loop.py` 的 ADAPTER_AB：输出
    {"shape": {...}, "runs": [{"base_ms", "base_mad", "variants": [
        {"tag", "ms", "mad", "delta_pct", "significant", "why", "maxdiff", "rel"}]}]}

**为什么要有通用版**：新建卡（op_bootstrap）以前只生成 contract/shapes/
_common/SKILL/variants，没有 `bench/ab.py`，于是 `loop.py run` 直接拒绝
（"本卡没有 A/B 适配器"）——"建卡 → 闭环"这条链在最后一环断掉。
本文件只依赖卡自己的 `_common.py`（build_inputs / runner_kwargs /
get_runner / load_shape），所以对任何算子都成立。

口径：`--measure-mode event_isolated` 才可 claim（每次调用前后插 event +
synchronize）；`back_to_back` 只用来筛方向。base **每轮重测**。


### Plugins/ops/skills/op-moe-gating-curated/bench/ab.py:58

把 (fn, inp) 解析成**零参可调用**：参数拼装只在建一次时发生。

    与 opbench `bench_std.py` 的 `fn = lambda: entry(x, w, i)` 同一层：
    热路径里不再出现 `isinstance` / 切片 / 参数展开（DISPATCH-19 §0.1）。
    

### Plugins/ops/skills/op-moe-gating-curated/bench/ab.py:75

返回 (median_ms, mad_ms, min_ms)。inp 的最后一项是输出/占位，不传进 fn。

    `min_ms` 单独采：median 受调度抖动影响，min 更接近真实可达（题面要求两者都记）。
    
