# 算子优化：这是一个循环，不是一份清单

做算子优化时，**每一步都由引擎决定下一步**。不要自己先建任务清单、
不要自己设计测量流程——你的计划会和引擎的状态机打架，而实测结果是
引擎赢不了（三轮实测里它都把自己的基准排在引擎前面）。

## 唯一需要记住的循环

    python3 -I {{loop_py}} -C <卡目录> next

它输出三行：下一步是什么、为什么、照做的命令。照做，然后再问一次 next。
直到它返回 `下一步：停止（stop）` 或队列耗尽。

## next 可能给你的五种动作

| action | 你要做什么 |
|---|---|
| `run` | 复制它给的命令执行，等引擎判定并记账。**不要自己再测一遍**。 |
| `implement` | 这是唯一需要你动脑的一步：把候选实现成变体，登记进
|           | `_common.VARIANTS` 并给 `get_runner` 加分支。其余不用管。 |
| `baseline` | 跑它给的命令，先把基线量出来。 |
| `explore` | 跑它给的命令出题（生成「拟做」），然后回到 next。 |
| `stop` | 收工。写 `report.md`，引用的每个数字都要能指到
|        | `<卡>/runs/loop/*.jsonl` 里的某条记录。 |

## 硬要求（少一项判未完成）

1. `<卡>/runs/loop/*.jsonl` 必须有记录 —— 引擎实测的账本，手搓测量不算。
2. `results/bench_std.json` 必须由 `loop.py run --bench-std` 生成：

       python3 -I {{loop_py}} -C <卡> run <tag> --bench-std results/bench_std.json

3. `report.md` 里每个耗时数字都要指到上面两个来源之一。
4. **禁止用 `purpose` 绕门**：purpose 不是门禁开关：`performance`（缺省）才参与 claim/promote/冠军；`ablation`/`calibration` 只豁免语言/层级门，记录会带 purpose+exempt_reason 落账，**不参与 claim/promote/冠军/交付**，claim/promote/report 会对它硬拒。想主张收益就把它登记成 purpose: performance 的候选。

## 不知道用哪张卡时

`Plugins/ops/op-atlas/INDEX.md` 是按场景/族列的一览；
没有语义相同的卡就用 `python3 -I {{bootstrap_py}}` 建一张，
再对它 `next`。**「没有现成卡」不是退回手搓测量的理由。**
