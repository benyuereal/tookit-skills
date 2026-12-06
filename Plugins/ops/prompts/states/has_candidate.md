**本阶段：有候选可做 —— 按证据链推进，每次只改一个变量。**

### 该做（按顺序）

1. 按 TaskSpec.upstream 补齐证据：缺什么先补什么，不要带缺口开跑。
2. 一次只改一条 change_scope：实现 → `bash kernels/build.sh` → isa 对账 → `loop.py run <tag>`。
3. 落账本：tag / decision / 五元组齐全；contended 窗口只做分析，不 claim。
4. 失败也要入账并写清原因；失败是结论，别当没发生。

### 别做

- 不要跳过 isa 对账直接 claim：声明不等于发生。
- 不要重复跑同一命令凑数，不要把 INCONCLUSIVE 当结论。
- 不要手写 bench_std / report 数字，不要为了好看去改测量口径。
- 不要在同一轮同时改实现和测量口径（归因会断）。

### 完成判据

账本出现一条可 claim 记录（decision ∈ ACCEPTED* / CALIBRATION_ONLY），或一条带机制的 REJECTED / INCONCLUSIVE 并写明下一步。
