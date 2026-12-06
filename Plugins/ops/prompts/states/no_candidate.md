**本阶段：还没有候选 —— 先想清楚要改什么，再动手。**

### 该做（按顺序）

1. 先 profile：用 `kernel_trace` / `pmc_counters` / `isa_probe` 拿清「时间花在哪」；缺上游证据先补上游。
2. 再 route：用 `explore` / `method_options` / `design_space` 枚举攻击面与已封方向，挑 1–3 条单 change_scope 候选。
3. 登记候选到 `candidates.yaml`：id / variant / direction / level / expect / change_scope 六字段齐全。
4. 跑 `loop.py next --json`，确认候选被接受、blocked 为空。

### 别做

- 不要直接写 kernel 或改 `_common.py` 变体：没登记候选 = 没开始。
- 不要登记整层换库、多趟 HBM、贪心多变量这类禁用方向。
- 不要对已封（refuted）方向重试；换路线前先写清证伪理由。
- 不要在没有 roofline / PMC 的情况下凭猜测登记候选（上游门会拒）。

### 完成判据

`candidates.yaml` 出现 pending 候选，且 `next --json` 的 blocked 为空；本轮记录能追到一次 `direction` task 的产物（DESIGN / ROUTE_DECISION）。
