# method_options - module notes (verbatim from scripts/tools/method_options.py module docstring)

method_options —— 从方法目录里挑「当前瓶颈该试哪些方法」。

## 为什么需要它

`roofline.json` 只告诉你卡在 compute / memory / latency 哪一轴，
`references/method_registry.json` 里 31 个方法各带 `trigger_metric`。
**中间缺一步**：把「我的瓶颈轴 + 我采到的指标」映射成「按优先级排序的候选方法」。

没有这一步，agent 只能：
- 读一遍 257 行的方法目录，自己挑（漏、或者挑到已知死路）
- 或者继续扫 tile 参数（实测全平）

## 它做什么

    输入：axis（可选）+ 已采指标（可选）+ 本机可用特性（可选）
    输出：按 (priority, trigger 命中) 排序的候选方法，每条带 reason / blocked_by

**只做排序，不做判定** —— 它不会说「这个方法一定有效」，只说「按注册表它排第几」。
这和 `selfdev.diagnose` 的分工一致：诊断给方向，方法目录给候选，`loop.py run` 给结论。

## 用法

    python3 -I scripts/method_options.py --axis memory
    python3 -I scripts/method_options.py --roofline <卡>/roofline.json
    python3 -I scripts/method_options.py --axis compute --metrics '{"SQ_INSTS_VALU_F32": 0.9}'
    python3 -I scripts/method_options.py --list-all

退出码：0 有候选；1 无候选（全部被 skip 条件排掉）。
