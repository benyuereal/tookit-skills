# P5 Task Prompt / Instrument 设计（2026-12-06）

> 配套：`docs/design/2026-12-06-pipeline-blackboard-design.md`（v2）
> 目标：12 个 `TaskSpec` 每个都有 **instrument**（当前 task 期间 agent 的执行说明书）+ **command 模板** +
> 输出契约；prompt 由三层组装，总长 ≤100 行，不出现 12×5 模板爆炸。

## 0. Prompt 组装（每轮）

```
[1] 全局硬规则        plugins/ops/prompts/global.md                   ≤20 行
[2] 状态模板          prompts/states/<prompt_key>.md                   5 份 ≤40 行
[3] 任务 instrument   prompts/tasks/<task_type>.md（TaskSpec.instrument） 12 份 ≤20 行
[4] 任务卡（自动）    render_task_card(Blackboard, TaskSpec)            ≤40 行
```

`prompt_key`（Blackboard 派生，不建 CardState）：
`stop > blocked > has_champion > has_candidate > no_candidate`

`render_task_card` 固定字段：
`task_type / phase / upstream 缺口(rule_id) / downstream / tools(required) / gate 阈值 / command / retry_hint`

## 1. 全局硬规则（global.md 草案，≤20 行）

1. 只改本卡目录与明确允许的产物；不改其它卡、不改 engine 内部实现。
2. **不要读 engine 源码推断规则**：用 `loop.py next --json` / `status --json` 获取判据。
3. 被门拒绝时报告 `rule_id` 与 `how_to_satisfy`，**不要绕门**（purpose 豁免/证据门 off 已封）。
4. 不伪造数据：不手写 bench_std，不拿陈旧/contended 采样当结论。
5. 命令统一 `python3 -I ... -C {card}`（占位符一律 `{name}`，见 `pipeline/command.py`）；禁止 `2>/dev/null`、禁止 `git` 绕过。
6. 每步完成后落账本/收据；无记录=没做。
7. GPU 争用窗口（contended）只做分析/写代码，不 claim 数字。

## 2. 状态模板（5 份，prompts/states/）

| prompt_key | 触发 | 内容要点（≤40 行） |
|---|---|---|
| `no_candidate` | 卡无可用候选 | 先 profile→route：用 tools 枚举攻击面/方法，登记 1–3 条单 change_scope 候选；禁止直接写 kernel |
| `has_candidate` | 有 pending 候选 | 按 TaskSpec.upstream 补齐证据→implement→ab_test；每次只改一个变量；记录 tag/decision |
| `has_champion` | 已有冠军 | 目标是超越冠军：claim/promote/deliver/sediment 链；不得重测冠军当新结论；未达标先看 blocked |
| `blocked` | Decision.blocked 非空 | **不要换方向**：逐条解决 rule_id/upstream 缺口，解决后重新 next；报告缺口而不是绕门 |
| `stop` | stop_policy 判停 | 停止探索：交付当前最好 + 报告未达标原因与下一步建议；不得再开新 run |

## 3. 12 个 Task 的 Instrument + Command

> 字段：`objective / steps / acceptance / prohibited / output_contract / command`。
> 下面为可直接写入 `prompts/tasks/<task>.md` 与 `TaskSpec.instrument` 的草案。

### 3.1 card
- **objective**：建立/修复卡面，使 `SPEC` 完整、基线可测。
- **steps**：`card_doctor` 查卡与环境 → `measure_mode` 确认口径 → 跑基线并写 `BASELINE_RECEIPT`。
- **acceptance**：`SPEC`（contract/shapes/bench/baselines）齐全；baseline receipt 可 claim；无占位残留。
- **prohibited**：不写实现/不改题面；不跳过卡检查。
- **output_contract**：`SPEC` + `BASELINE_RECEIPT`（账本记录 + base 文件）。
- **command**：`python3 -I scripts/op_bootstrap.py --from-task {card}`

### 3.2 analyze
- **objective**：把“为什么慢”变成可复核画像（binding/ceiling/证据）。
- **steps**：`kernel_trace` 看各 kernel 占比 → `pmc_counters` 找瓶颈轴 → `isa_probe` 采 ISA sidecar → `derive.py` 生成 `ROOFLINE_SNAPSHOT`；stall 可疑时 `att_trace`/`kernel_stack`。
- **acceptance**：roofline binding 与 PMC 一致；ISA 与源码指纹一致；`achieved ≤ ceiling ≤ achievable`。
- **prohibited**：不采旧代码的证据；不在 contended 窗口把 PMC 当结论。
- **output_contract**：`ROOFLINE_SNAPSHOT` + `PMC`/`TRACE`/`ISA`（带 freshness）。
- **command**：`python3 -I Plugins/ops/skills/op-roofline/derive.py -C {card} --shape {shape}`

### 3.3 direction
- **objective**：在已证伪/候选池/瓶颈里选下一方向，并登记 1–3 条可测候选。
- **steps**：`explore` 看攻击面与已封方向 → `method_options` 看方法与失效原因 → `design_space` 看空间 → 写 `candidates.yaml`（id/variant/direction/level/expect/change_scope）。
- **acceptance**：候选已登记且 direction 未封；单 change_scope；cost_account 非 net_negative；跳级需 skip_level 证据。
- **prohibited**：不对已封方向重试；不登记“整层换库/多趟 HBM/贪心多变量”候选。
- **output_contract**：`DESIGN` + `ROUTE_DECISION`（candidates.yaml pending 条目）。
- **command**：编辑 `candidates.yaml` 后 `python3 -I Plugins/ops/engine/loop.py -C {card} next`

### 3.4 implement
- **objective**：按 plan 落地最小改动，并证明声明的指令真的出现。
- **steps**：`derive_hip_plan` 得 tile/驻留预算 → 写 impl 并注册 variant → `bash kernels/build.sh` → `isa_probe` 对账 → 声明 `isa_expect`。
- **acceptance**：可编译；语言与策略一致；ISA 期望满足（如 `mfma>=1`，gfx938 为 `v_mmac`）；单一 change_scope。
- **prohibited**：不整层重写（除非候选声明）、不用 VGPR 暂存替代 async copy、不重复 run 同一命令。
- **output_contract**：`IMPL_CODE` + `BUILD` + `ISA_SIDECAR`。
- **command**：写 impl/注册 variant → `bash kernels/build.sh` → `python3 -I Plugins/ops/engine/loop.py -C {card} run {tag}`

### 3.5 ab_test
- **objective**：用引擎口径测出可 claim 的数字。
- **steps**：`measure_mode` 核对口径 → `compare_bench`/`loop.py run` 测候选与 base → 等安静窗口；contended 则重测。
- **acceptance**：五元组齐全；精度过门；显著性够；decision ∈ ACCEPTED*/CALIBRATION_ONLY；bench_std 只含 claimable。
- **prohibited**：不在脏分母/contended 时 claim；不手写 bench_std；不把 INCONCLUSIVE 当结论。
- **output_contract**：`RECEIPTS` + `BENCH` + `VERDICT`（账本记录）。
- **command**：`python3 -I Plugins/ops/engine/loop.py -C {card} run {tag}`

### 3.6 ablate
- **objective**：回答“哪个改动真有效”，产出归因。
- **steps**：`ablate` 逐改动拆解；必要时 `att_trace` 看指令级路径；写 attribution。
- **acceptance**：每个改动有 attribution；残差 >30% 先修模型；结论可进 `CLOSED_LOOP` 前置。
- **prohibited**：不用未复测的单次数据当归因；不改候选/YAML。
- **output_contract**：`ABLATION`（attribution）。
- **command**：`python3 -I Plugins/ops/engine/loop.py -C {card} ablate --champion {tag}`

### 3.7 isa
- **objective**：证明实现里声明的指令/结构真的出现，且与源码指纹一致。
- **steps**：编译 → MCP `isa_probe(so_path, kernel, expect)` → 核对 `isa_expect`（v_mmac≥1 等）→ 落 sidecar。
- **acceptance**：ISA 与源码 sha 一致；期望指令在符号块内命中；新 `.ISA` 落卡内。
- **prohibited**：不拿旧 ISA/工具 JSON 当证据；不采整文件扫描回退。
- **output_contract**：`ISA` + `ISA_SIDECAR`。
- **command**：MCP `isa_probe(so_path, kernel)`（说明非可执行；实际参数由 MCP client 填）

### 3.8 paired
- **objective**：差异在噪声内时，用配对四轮确认是否真实收益。
- **steps**：确认 base/cand 同口径同窗口 → `loop.py paired` 四轮 → 看均值/方差与噪声门。
- **acceptance**：四轮结论一致；噪声内不下结论（INCONCLUSIVE 可接受）。
- **prohibited**：不把单轮噪声当收益；不改口径重跑凑结论。
- **output_contract**：`VERDICT`（paired 记录）。
- **command**：`python3 -I Plugins/ops/engine/loop.py -C {card} paired --control {control} --candidate {candidate}`

### 3.9 claim
- **objective**：用五元组/闭环检查 claim 结论，决定能否晋升。
- **steps**：`check_closed_loop`/`check_diagnosis` 查证据链 → `loop.py claim` → 输出 PASS/FAIL。
- **acceptance**：五元组齐全；证据链闭合；claim PASS。
- **prohibited**：不跳过闭环检查；不用口述“端到端没问题”代替证据。
- **output_contract**：claim PASS/FAIL 记录。
- **command**：`python3 -I Plugins/ops/engine/loop.py -C {card} claim --tag {tag}`

### 3.10 promote
- **objective**：把已验证冠军写回 `base`，供后续比较。
- **steps**：确认 claim PASS 且更快 → `loop.py promote` → 校验 base.json 与 receipt。
- **acceptance**：`BASELINE_RECEIPT` 落地；base 来源/指纹可回溯。
- **prohibited**：不晋升未 claim 的数字；不覆盖更优历史 base。
- **output_contract**：`BASELINE_RECEIPT`（base.json）。
- **command**：`python3 -I Plugins/ops/engine/loop.py -C {card} promote --tag {tag}`

### 3.11 deliver
- **objective**：产出可复现、可 claim 的交付物（数字+报告+收据）。
- **steps**：`measure_mode` 核对口径 → `python3 -I Plugins/ops/engine/loop.py -C {card} run {tag} --bench-std {card}/results/bench_std.json --report {card}/report.md` → 校验 claimable/accuracy。
- **acceptance**：`BENCH` 只含 claimable；accuracy.ok；报告引用工具证据；impl 路径可解析。
- **prohibited**：不交非 ACCEPTED 数字；不手写报告/数字；不省略收据。
- **output_contract**：`BENCH`（claimable）+ report + receipts。
- **command**：`python3 -I Plugins/ops/engine/loop.py -C {card} run {tag} --bench-std {card}/results/bench_std.json --report {card}/report.md`

### 3.12 sediment
- **objective**：把结论变成机制/知识，供下一轮复用。
- **steps**：`distill_knowledge` 写机制/证伪 → `check_closed_loop` 校验 → 更新 knowledge/brief。
- **acceptance**：新 refute 带 mechanism/PMC 引用；knowledge 与账本不分叉；observation 可检索。
- **prohibited**：不只写“试过、慢”；不复制未经验证的猜测。
- **output_contract**：`CLOSED_LOOP`（knowledge 更新）。
- **command**：MCP `distill_knowledge(card={card})`

## 4. 任务卡渲染示例（≤40 行）

```
## 本步任务：implement（phase=implement）
目标：按 plan 落地最小改动，并证明声明的指令真的出现。
上游：roofline_snapshot ✅  plan ✅  isa_sidecar ❌（rule_id=isa.sidecar.missing）
       → 先做：MCP isa_probe(so_path=build/ship.so, kernel=gemm1_m, expect="v_mmac")
下游（完成判据）：impl_code + build + isa_sidecar；gate=s4_implement_gate
工具（required）：derive_hip_plan, isa_probe
命令：bash kernels/build.sh && python3 -I Plugins/ops/engine/loop.py -C . run impl-hip-gemm1
重试提示：编译失败先读 build 日志；GPU 争用窗口不要 run
禁止：整层重写 / 用 VGPR 暂存代替 async copy / 绕门
```

## 5. 校验（测试）

1. `test_task_registry.py`：12 task 的 instrument 字段非空、command 非空、upstream/downstream 合法；
2. `test_prompts.py`：global/states/tasks 文件存在；渲染总行数 ≤100；任务卡字段齐全；
3. `test_prompt_rules.py`：禁止词检测（`2>/dev/null`、`绕过`、证据门测试开关（仅 pytest 生效；arm 内出现记 WARN） 不得出现在指引里）；
4. 命令静态校验：`python3 -I` 前缀、`-C` 出现、脚本路径存在；
5. prompt 快照：mock Blackboard 下渲染结果逐字节快照（5 状态 × 12 task 抽样）。
