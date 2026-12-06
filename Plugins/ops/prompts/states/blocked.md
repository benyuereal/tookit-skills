**本阶段：被门挡住 —— 先解阻塞，不换方向。**

### 该做（按顺序）

1. 逐条读 `next --json` 的 blocked：rule_id / threshold / current / how_to_satisfy。
2. 按 how_to_satisfy 补证据或重测（例如安静窗口重测 base、补 isa_sidecar）。
3. 补齐后重跑 `next --json`；blocked 为空再继续原方向。
4. 解不掉的，报告 rule_id 与缺口，写清为什么做不了。

### 别做

- 不要换方向，不要为了绕开当前阻塞去开新 run。
- 不得用 purpose 豁免或环境变量关闭证据门，不得手写证据。
- 不要带着缺口继续 claim / promote / deliver。
- 不要为了让结果好看去改口径或删断言。

### 完成判据

`next --json` 的 blocked 为空，且原任务 upstream 缺口已补齐；若确实解不掉，已给出 rule_id + 缺口说明 + 建议。
