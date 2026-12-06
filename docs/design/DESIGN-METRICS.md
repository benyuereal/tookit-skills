# 设计验收指标（Design Metrics）—— P5 v2 telemetry

> 配套实现：`scripts/design_metrics.py`
> 单测：`Plugins/ops/tests/test_design_metrics.py`（26 条，fixture transcript）
> 用途：给 P5-D（v2 任务模型 / 任务卡 / 门分层）的 **attempt-66 真臂验收**提供可量化口径；
> 也用于对比 attempt-64 / 65 暴露的 v1/v1.5 断点。
> 2026-12-06 METRIC-FIX：修正 ① rule_id 三种写法、② Bash 读 engine/门脚本漏计、
> ③ own/history records 混算、④ 空 attempt 显式标记 + `--compare` 缺失 n/a；
> 修正后的 64/65/66 三组数字见 §3（**旧版 §3 的 65 门拒绝 3 次、66=0 记录均不再复现**）。

## 0. 为什么需要这组指标

attempt-64 / 65 暴露的问题没法只靠"感觉"判断 v2 是否修好：

- agent 花大量时间 **读 engine 源码推断规则**（v2 全局硬规则第 2 条明确禁止，改用
  `loop.py next --json` / `status --json`）；
- thinking 里大量 **逆向量规**（escalation / perf_targets / opt_matrix / loop_run）；
- 被门拒绝后只知道"拒绝跑"文案，**没有 rule_id 和 how_to_satisfy**；
- 交付物是否可 claim（records / bench_std / accuracy）要与性能数字分开看。

`scripts/design_metrics.py` 把这 6 类信号压成固定口径的数字，输入是 **只读** 的
attempt transcript（Claude `*.jsonl`）+ attempt 产物（`meta.json` /
`results/bench_std.json` / `skill/.artifacts/**/runs/loop/*.jsonl`）；
不跑 GPU、不跑真臂、不 import engine 运行时。

## 1. 指标定义

单 attempt 的 JSON 顶层键（`schema=1`）：

| 指标 | 口径（一句话） | 数据来源 | 无数据时 |
|---|---|---|---|
| `engine_read_ratio` | 命中 engine/门实现源码的调用数 / 总工具调用数（含 Bash 文件读） | transcript tool_use | `null` |
| `time_to_first_run_s` | 首个 `loop.py run`（无则首个真实代码写）相对 t0 的秒数 | transcript 时间戳 | `null` |
| `tool_usage_by_task` | 按 TaskType/phase 或按命令归类的调用分布 | engine 输出文案 + 命令分类 | 空 dict / 0 |
| `blocked_resolution` | 门拒绝次数、rule 归类、显式 rule_id 覆盖率、被拒到下次 run 的轮数 | transcript tool_result | count=0、比例 `null` |
| `records_claimable` | **本轮 own 账本** records / decisions / bench_std 可 claim 形状 / accuracy.ok | attempt 产物 | own=0、`claimable_all=false` |
| `empty_attempt` | 空 attempt 显式标记（own=0 + 无 bench_std + accuracy=null） | attempt 产物 | 无 attempt 目录时 false |
| `archaeology_thoughts` | thinking 命中 4 类关键词的次数（可选：时长占比） | transcript thinking | 0 / `null` |

辅助键：`transcript`（文件/事件/工具计数）、`t0`/`t0_source`、`wall_time_s`、
`num_turns`、`engine_read`（明细）、`time_to_first`（明细）、`extras`（`run_calls` /
`engine_calls` / `writes` / `code_writes` / `stop_gate` / `meta_note`）。

### 1.1 `engine_read_ratio`

```
engine_read_ratio = (read_grep + bash_reads) / total_tool_calls
```

「读 engine/门实现源码」的判定（**2026-12-06 修正**，此前只认裸 `engine/`，会漏计
P3 拆分后的子模块与门检查器脚本）：

| 路径类别 | 命中示例 | 说明 |
|---|---|---|
| engine 核心 | `Plugins/ops/engine/loop.py`、`engine/escalation.py`、`engine/` 目录 | 原口径 |
| P3 子模块 | `loop_run_gates.py`、`loop_run_final.py`（任意相对/绝对路径）、`plan/route.py`、`persist/import.py` | 先 `cd engine/` 再用相对路径读时只按文件名命中 |
| 门脚本 | `scripts/opcheck.py`、`scripts/opverify.py`、`scripts/acceptance_gate.py` | 不在 `engine/` 下，但同属「读实现推规则」的考古对象（attempt-66 主力） |

- `read_grep`：`Read` / `Grep` / `Glob` 工具的目标路径命中上表（`read_grep_engine` /
  `read_grep_gate_scripts` 拆分）。
- `bash_reads`：`Bash` 命令中**任一段**是文件读命令（`cat/head/tail/sed/awk/grep/
  rg/wc/less/...`）且该段含上表路径；**多标签**：一条 compound 命令既 `grep`
  engine 源码又 `run` 时，「读」和「run」都各计一次。`bash_engine` /
  `bash_gate_scripts` 拆分来源。
- **不算读**：执行 `python3 -I .../engine/loop.py ...`（`next/status/queue/toolbox/
  run/claim/...`）是"用引擎"，不是"读源码"；读卡数据/历史账本（`skills/.../runs/loop/*.jsonl`）
  也不算。
- `engine_read_ratio` = 合并口径（engine 核心 + 门脚本）；`ratio_engine_module`
  （只算 engine 核心，兼容旧口径）和 `ratio_gate_scripts` 同时给出，**不隐藏**。
- `engine_read.ratio_strict` = 仅 Read/Grep 的严格口径（同样是 broadening 后的路径）。

**attempt-66 实测（修正点）**：82 次 Bash、0 Read/Grep，旧口径只命中 1 条
`grep engine/loop.py` → 0.0111（严格口径 0，容易被误读成"没考古"）；实际有 12 条
`sed/grep scripts/opcheck.py|opverify.py` 的门实现考古 → 修正后
**13/90 = 0.1444**（engine 核心 1 + 门脚本 12；只算 engine 核心仍是 0.0111）。

### 1.2 `time_to_first_run_s`

- `t0` = transcript 最早事件时间（transcript 缺失时用 `meta.started_at`），写在
  `t0` / `t0_source`。
- `time_to_first.first_engine_call_s`：首个 `loop.py` 任意子命令。
- `time_to_first.first_run_s`：首个 `loop.py ... run`。
- `time_to_first.first_code_write_s`：首个**卡内真实代码写**——`Write/Edit` 目标在
  `.../skills/<card>/` 下且扩展名是 `.py/.cpp/.hip/...`，**不**含 `report.md` /
  `candidates.yaml` / `knowledge/*.md` / 卡内 `runs/`。
- `time_to_first_run_s` = `first_run_s`，缺失时回退 `first_code_write_s`；
  `time_to_first.basis` ∈ `loop_run` / `code_write` / `null` 说明用了哪个。

### 1.3 `tool_usage_by_task`

按任务分类，来源分两层（`source` 字段自述）：

- `by_phase`：解析 engine 输出里的 `任务类型：\`x\`` 与 `下一步：…（x）`，把之后的每次
  工具调用记到当前 phase（当前 engine 只有 brief/next 的粗粒度标记；无标记时为空）。
- `by_command`（**fallback，始终输出**）：按命令归类
  `engine_run`（`loop.py run`）/ `engine_read`（读 engine 源码）/
  `engine_cli`（`loop.py next/status/queue/...`）/ `write_code` / `write_other` /
  `card_read` / `file_read` / `probe_tool`（MCP 工具）/ `skill_load` /
  `shell_other` / `other`。
- `share`：各分类占 `total` 的比例。

### 1.4 `blocked_resolution`

- **门拒绝** = tool_result 文本命中 `拒绝跑` / `被门拒绝` / `PreToolUse:Bash hook
  error`（v2 门分层预留 `OPS_GATE_BLOCK`）。**排除**"读 engine 源码时回显的
  拒绝文案"（attempt-65 实测：`grep 拒绝跑 engine/loop.py` 会被误判，已按
  originating tool 的 `engine_read` 标记过滤）。
- `by_kind`：`engine_gate`（run 门/预检）vs `hook_gate`（PreToolUse hook）。
- `by_rule`：稳定归类名（v1 无 rule_id，按文案映射，例如
  `engine:base_is_baseline` / `engine:champion-remeasure` / `engine:language-axis` /
  `hook:perf-evidence` / `hook:masked-stderr`）。
- `rule_id` + `rule_id_coverage`：显式 rule_id 的覆盖比例（v2 `GateProblem` 要求
  ≥0.9）。**2026-12-06 修正**：同时识别三种写法 —— ① hook 文本里的 `[gate.xxx]`
  （如 `[gate.masked_stderr]`、`[gate.perf_evidence.isa]`）；② `status/next --json`
  的 `"rule_id": "gate.xxx"`；③ 旧文案 `rule_id=xxx` / `rule_id: xxx`。
  - **去重**：同一条拒绝里重复出现同一 id 只算一次；父子 rule 同时出现
    （`[gate.perf_evidence]` + `[gate.perf_evidence.isa]`）都收进 `rule_ids[]`，
    `rule_id` 取**最具体（最长）**的一条（= `gate.perf_evidence.isa`）。
  - `rule_id_coverage` = 至少带 1 个显式 rule_id 的**拒绝条数** / 总拒绝条数
    （不按出现次数虚增）；`by_rule_id` 按 canonical rule_id 计数，
    `distinct_rule_ids` 是去重后的门种类数（≈"这轮撞过几类门"）。
  - attempt-66 实测：5 条拒绝全部带 `[gate.xxx]` → coverage **1.0**（旧版正则只认
    `rule_id=`，会误判成 0）；distinct=3（`gate.masked_stderr` 2 /
    `gate.run_target` 2 / `gate.perf_evidence.isa` 1）。
- `resolved` / `next_run_rounds` / `next_run_s`：每次拒绝到**下一次 `loop.py run`**
  之间插入的工具调用数 / 秒数；`unresolved` 表示后面没有 run。
- `median_rounds_to_next_run` / `median_s_to_next_run`：上面两列的中位数。

### 1.5 `records_claimable`（own vs history 分开，claimable 只看 own）

- **own records（本轮自己的账本）**：`attempt/skill/.artifacts/*/*/runs/loop/*.jsonl`
  —— 引擎在本 attempt 里真的写出的记录，tag 为 `t`。
- **history records（卡共享历史账本）**：`attempt/skill/Plugins/ops/skills/*/runs/loop/*.jsonl`
  —— 臂拷贝/回填带进来的旧记录（attempt-64/65 本轮记录也会被回填进去一份），
  是**证据池**不是本轮产出，**不能**计入本轮 claimable。attempt-66 实测
  own=0 / history=514：旧版把 fallback 当 records → 514 条"假记录"。
- `records`（向后兼容字段）= `own_records`；同时输出 `own_records` /
  `history_records` / `own_source` / `history_source` / `own_ledger_files` /
  `history_ledger_files`，`decisions` 只统计 own，`history_decisions` 单列。
- `records_claimable`：own 里 `decision` 以 `ACCEPTED` 开头或等于 `CALIBRATION_ONLY`
  的条数（与 P1-C `is_accepted_or_calibration` 同口径）。
- `bench_std`：`present` / `claimable` / `shapes` / `claimable_shapes` /
  `detail.verdicts`（含 `bench_std.rejected.json` 兜底）。
- `accuracy_ok`：`meta.json.accuracy.ok`。
- `claimable_all`（复合判据，验收硬门，**只看 own**）：
  `accuracy_ok is not False` 且 bench_std `claimable=true` 且全部形状可 claim 且
  own `records_claimable > 0`。
- `empty_attempt`（顶层 + `records_claimable` 内均给）：attempt 目录存在、且
  ① own_records=0 ② bench_std 缺失 ③ accuracy=null 同时成立 → `true`，
  并在 `empty_attempt_reasons` 列三条原因；**不抛异常**，`claimable_all=false`。
  只有 transcript、没有 attempt 目录时是"无数据"，`empty_attempt=false`。
  attempt-66 实测 `empty_attempt=true`（own 0 / 无 bench_std / accuracy null，
  `meta.note` 也自述"无账本记录且无交付物 → 空转"）。

### 1.6 `archaeology_thoughts`（可选）

- 关键词（大小写不敏感、按出现次数）：`escalation`、`perf_targets`、`opt_matrix`、
  `loop_run`（含 `loop.py run`）。
- `total_hits` / `blocks_with_hits` / `thinking_blocks` / `thinking_chars`。
- 时长口径（transcript 自带 `thinkingDurationMs`）：`thinking_time_s` /
  `hit_time_s` / `hit_time_share`（命中块 thinking 时长占比）。
- **这是代理指标**：下降只说明"少逆向量规"，不直接等于"优化更清晰"；必须结合
  `tool_usage_by_task` / `records_claimable` 一起看。

## 2. 采集方式

```bash
# 单 attempt（attempt 目录 / attempt 名 / transcript jsonl 均可）
python3 -I scripts/design_metrics.py --attempt attempt-64 \
    --json /tmp/m64.json --markdown /tmp/m64.md

# 与基线对比（官方基线 attempt-65；motivation 基线 attempt-64）
python3 -I scripts/design_metrics.py --attempt attempt-66 \
    --compare baseline attempt-65 \
    --json /tmp/attempt66-vs-65.json --markdown /tmp/attempt66-vs-65.md

# 显式覆盖（只读 mount / 自建 fixture / 归档目录）
python3 -I scripts/design_metrics.py --attempt attempt-64 \
    --transcript /tmp/opbench-archive/.../9673d52b-*.jsonl \
    --attempt-dir /workspace/claude-session/runs/arm-C/moe-layer-l1-opt/attempt-64
```

attempt/transcript 定位顺序（只读）：

1. `--transcript` / `--attempt-dir` 显式指定；
2. `--attempt` 是 `*.jsonl` 文件或含 `*.jsonl` 的目录（不取 `_stdout.jsonl`）；
3. `--attempt` 是 `attempt-N`：在 `/workspace/claude-session/runs/*/*/attempt-N` 找目录；
4. transcript：先 live `/home/*/.claude/projects/`（按 meta.cwd 推出的项目目录名精确
   匹配，其次按 `attempt-N` 目录名**后缀精确**匹配，`attempt-1` 不会命中
   `attempt-10`），再 `/tmp/opbench-archive/*-transcripts/opb_*/`（guard
   `guard_transcripts_clean` 会搬走 live transcript，attempt-64/65 现在都在归档区）。
5. 测试/迁移可用环境变量覆盖：`OPS_DESIGN_ATTEMPT_BASES`、
   `OPS_DESIGN_PROJECTS_ROOTS`、`OPS_DESIGN_ARCHIVE_ROOTS`（`os.pathsep` 分隔）。

只读保证：所有输入均以只读模式打开；除显式 `--json` / `--markdown` 目标外不写任何
文件；输出 JSON 用 `allow_nan=False` 序列化，无数据一律 `null`（不是 0/NaN）。

`--compare baseline <REF>` 的缺失语义（2026-12-06 修正）：

- 基线或候选某项为 `null` / 缺失 → 该行 Markdown 显示 `n/a`、JSON `status="N/A"`，
  **不拿 0 顶替**、不伪造变化率（`rel_pct` 也 `n/a`）；
- 候选是空 attempt（`empty_attempt=true`）→ 对比文档带 `empty_attempt`
  基/候标记，`records`/`claimable_all` 按**实际空数据**判 FAIL（不是 N/A、更不是 PASS），
  verdict reason 会写明"卡历史账本不充数"；
- 基线为空 / 候选尝试 <66 的旧规则不变（`N/A` / `BASELINE-INFO`）。

## 3. 实测基线（2026-12-06 真实 transcripts，只读）

跑法：容器内 `python3 -I scripts/design_metrics.py --attempt attempt-64|65|66 --json ...`。
三次 transcript 都由 guard 归档，脚本自动从 `/tmp/opbench-archive/` 命中。
**三组数字均为 METRIC-FIX 后（2026-12-06 12:4x）复算**；旧版 §3 的 65 门拒绝 3 次、
66=0 等已按修正口径重测。

| 指标 | attempt-64（v2 前，优化轮） | attempt-65（P3 后，校准轮） | attempt-66（v2，优化轮） |
|---|---|---|---|
| transcript 工具调用 | 90（Bash 77） | 85（Bash 66） | 90（Bash 82，0 Read/Grep） |
| `engine_read_ratio` | **0.10**（9/90：engine 核心 9 + 门脚本 0） | **0.1765**（15/85：核心 15 + 门脚本 0） | **0.1444**（13/90：核心 1 + 门脚本 12） |
| `engine_read.ratio_engine_module` | 0.10 | 0.1765 | **0.0111**（旧口径，仅 engine/ 核心） |
| `time_to_first_run_s` | **274.4**（首个代码写 807.1s） | **68.7**（无真实代码写） | **501.7**（首个代码写 234.5s） |
| `blocked_resolution.count` | 9（engine 5 + hook 4） | **1**（hook 1；旧表 3 是收紧前误计） | 5（全 hook_gate） |
| `blocked_resolution.rule_id_coverage` | 0.0（无 rule_id） | 0.0（无 rule_id） | **1.0**（5/5，distinct 3） |
| `by_rule_id` | {} | {} | masked_stderr 2 / run_target 2 / perf_evidence.isa 1 |
| own records / history records | **14** / 518 | **4** / 515 | **0 / 514** |
| own decisions | INCONCLUSIVE 6 / REJECTED_NO_GAIN 4 / CALIBRATION_ONLY 4 | INCONCLUSIVE 2 / CALIBRATION_ONLY 2 | {}（空） |
| `bench_std` 可 claim 形状 | 2/2（`claimable=true`） | 2/2（`claimable=true`） | 缺失（present=false） |
| `accuracy.ok` | true（cos 0.999994） | true（cos 0.999994） | `null`（meta 无 accuracy） |
| `claimable_all` / `empty_attempt` | true / false | true / false | **false / true** |
| `archaeology_thoughts.total_hits` | **40**（14 块；thinking 时长占比 32.6%） | **6**（5 块；21.4%） | **33**（17 块；51.3%） |
| `extras.run_calls` / `code_writes` | 15 / 4 | 4 / 0 | 6 / 1 |

`by_command` 分布（fallback 口径）：

- attempt-64：card_read 40 / engine_run 15 / **engine_read 9** / engine_cli 7 /
  shell_other 6 / probe_tool 4 / write_code 4 / write_other 3 / skill_load 2
- attempt-65：card_read 32 / shell_other 16 / **engine_read 15** / engine_cli 5 /
  skill_load 4 / engine_run 4 / probe_tool 3 / other 3 / write_other 3
- attempt-66：card_read 36 / shell_other 19 / **engine_read 13** / engine_cli 8 /
  engine_run 6 / skill_load 4 / write_other 3 / write_code 1
  （旧口径只把 1 条 `grep engine/loop.py` 记成 engine_read，漏掉 12 条
  `sed/grep scripts/opcheck.py|opverify.py` 的门实现考古）

### 3.1 修正项与影响（64/65/66 复算）

1. **rule_id 覆盖率 0 → 1.0（attempt-66）**：v2 hook 文案把 rule_id 写成
   `[gate.masked_stderr]` / `[gate.run_target]` / `[gate.perf_evidence.isa]`，
   旧正则只认 `rule_id=`，导致 5 条全被判成"无 rule_id"（假失败）。修正后
   coverage=1.0、distinct=3；64/65 是 v1 门，确实无 rule_id，仍为 0。
2. **engine_read_ratio 0.0111 → 0.1444（attempt-66）**：66 全程 0 Read/Grep、82 次
   Bash；真正读 engine 核心只有 1 条（`grep engine/loop.py`），但另有 12 条
   `sed/grep skill/scripts/opcheck.py|opverify.py` 的**门实现考古**。旧口径会低估成
   0.0111（严格口径 0），修正后 13/90=0.1444。64/65 的数字不变（它们没读门脚本）。
3. **records 514 → own 0 + history 514（attempt-66）**：66 的本轮账本
   `skill/.artifacts/C/op-moe-layer-l1_attempt-66/runs/loop/` 为空，旧版 fallback
   读卡共享历史 `runs/loop/*.jsonl` 得 514 条，会让 `records ≥1` 假通过；修正后
   `own_records=0`（`history_records=514` 仅作证据池），`claimable_all=false`，
   `empty_attempt=true`（meta.note 亦自述"空转"）。
4. **attempt-65 门拒绝 9/3/… 口径**：旧表写 3（engine 2 + hook 1）；c43f2ee 收紧
   判定后（排除读源码回显的"拒绝跑"）现行口径是 **1**（仅 hook masked-stderr），
   本文已按现行脚本更新。64 的 9 条不受影响。

### 3.2 修正后三组对比（`--compare baseline`）

| 对比 | engine_read | archaeology | time_to_first_run | rule_id_coverage | claimable_all | records | run_calls | verdict |
|---|---|---|---|---|---|---|---|---|
| 66 vs 65（官方基线） | 0.1765→0.1444（-18.2%，**FAIL**，需 ≤0.1236） | 6→33（**FAIL**） | 68.7→501.7（**FAIL**） | 0→1.0（**PASS**） | true→false（**FAIL**） | 4→0（**FAIL**） | 4→6（PASS） | **FAIL（5/7）** |
| 66 vs 64（动机基线） | 0.10→0.1444（**FAIL**，需 ≤0.070） | 40→33（**FAIL**） | 274.4→501.7（**FAIL**） | 0→1.0（**PASS**） | true→false（**FAIL**） | 14→0（**FAIL**） | 15→6（PASS） | **FAIL（5/7）** |

**结论**：修正口径后 attempt-66 的 `rule_id_coverage` 由假 0 变真 1.0（v2 门分层落地
的证据）；但 66 是**被环境/门禁阻断的空转轮**（GPU 全占 → preflight 拒测、无
bench_std、own 账本 0 条），其 `engine_read`/`archaeology`/`time_to_first_run` 都
不能作为 v2 效果结论。attempt-66 **不能当验收通过**，需在干净 GPU 窗口重跑一个
产出了 own 记录的优化轮再判。

### 3.3 关键对比结论（64 → 65，口径不变）

1. **P3 拆分后"读 engine 源码"占比反升 +76.5%**（0.10 → 0.1765）：gate/交付/判停逻辑
   散到 `loop_*.py / escalation.py / deliverable.py / loop_run_gates.py` 多个文件，
   agent 只能逐个 grep —— 这正是 v2「不要读 engine 源码推断规则，改用
   `next --json`」要解决的问题，也是 attempt-66 的验收重点。
2. 「逆向量规」命中数 40 → 6（-85%）**不能归因于 v2**：attempt-65 是只重测 champion
   的校准轮（`code_writes=0`），本来就没做分析；验收必须在**优化轮**上比。
3. `time_to_first_run_s` 274.4 → 68.7（-75%）同样是策略差异（65 起手直接复测
   champion），不是能力提升。
4. claimable 链两轮一致：accuracy true、bench_std 2/2 claimable、records 有 claimable
   条目 —— 数据链路（P1-C）没有回归。
5. `rule_id_coverage=0`：v1 门只有文案没有 rule_id；v2 `GateProblem` 要求补
   `rule_id/threshold/current/how_to_satisfy/retryable`，验收目标 ≥0.9
   （attempt-66 实测 1.0，见 §3.2）。

## 4. attempt-66 验收阈值（P5-D）

阈值单源在脚本 `ACCEPTANCE_THRESHOLDS`（本表与代码冲突时以代码为准并同步更新）。
`--compare baseline <REF>` 会逐条判 `PASS / FAIL / N/A` 并给总 verdict。

| # | 指标 | 阈值 | 基线=attempt-65（官方）→ 上限 | 基线=attempt-64（动机）→ 上限 |
|---|---|---|---|---|
| 1 | `engine_read_ratio` | 相对基线**下降 ≥30%** | ≤0.1236 | ≤0.070 |
| 2 | `archaeology_thoughts.total_hits` | 相对基线**下降 ≥50%** | ≤3 | ≤20 |
| 3 | `time_to_first_run_s` | 相对基线**不恶化 >20%** | ≤82.4 | ≤329.3 |
| 4 | `blocked_resolution.rule_id_coverage` | **≥0.90**（v2 门分层，绝对阈值） | — | — |
| 5 | `records_claimable.claimable_all` | **必须 true** | — | — |
| 6 | `records_claimable.records` | **≥1**（不空转；数量随策略变，不比绝对值） | — | — |
| 7 | `extras.run_calls` | **≥1**（闭环真的跑过） | — | — |

判定规则（脚本实现）：

- `drop_pct`：`candidate ≤ baseline × (1 - 30%)` → PASS；
- `max_rise_pct`：`candidate ≤ baseline × 1.2` → PASS；
- `min` / `must_true`：绝对阈值，不看基线；
- 基线上该项为 0/缺失 → `N/A`；候选 attempt <66 → 总 verdict=`BASELINE-INFO`
  （仅参考，不判验收）；v2 候选有 FAIL → `FAIL`；全 PASS 但有 N/A → `INCOMPLETE`
  （说明基线数据缺失，需补齐再验）；全 PASS → `PASS`。
- **空 attempt**：候选 `empty_attempt=true` 时，`records`/`claimable_all` 按实际空数据
  判 FAIL，verdict reason 点名"候选是空 attempt，卡历史账本不充数"；空 attempt
  **不可能 PASS**（除非 7 条阈值都不依赖 records/claimable，这在当前阈值集下不会发生）。
- `records` 阈值只看 **own_records**（§1.5）；`history_records` 永远不参与阈值。
- 缺失值：对比表 `n/a`、JSON `status="N/A"`，`rel_pct` 亦 `n/a`，不用 0 顶替。

**修正前基线换算仍有效**：engine_read 基线 64=0.10 / 65=0.1765 未变（它们没读门脚本），
所以 §4 表的上限不变；但候选 66 的修正后值是 0.1444（不是 0.0111/0），按 65 基线需
≤0.1236 → FAIL（§3.2）。若只想保留旧口径对比，看 `engine_read.ratio_engine_module`。

**推荐验收流程**：

1. 在 GPU 干净窗口跑 attempt-66（优化轮：有 `implement`/真实代码写；校准轮不能当 v2 验收）；
2. `python3 -I scripts/design_metrics.py --attempt attempt-66 --compare baseline attempt-65 \
   --json <out>.json --markdown <out>.md`（官方基线 65）；同日再跑 `--compare baseline
   attempt-64` 作动机对照；
3. 把两份 MD 贴进 attempt-66 报告 / `docs/design/`，按 §5 判读；先看
   `empty_attempt`：若候选是空 attempt（环境阻断/空转），这轮**不是 v2 效果结论**，
   不要在 report 里当验收数；
4. 任一硬阈值 FAIL → 先看 `blocked_resolution.rule_id_coverage` 与
   `tool_usage_by_task.by_command` 定位是哪层设计没落地，再决定改设计还是加指标。

## 5. 判读规则（防误用）

- **不要跨策略比**：attempt-64 是优化轮、65 是校准轮；records/run_calls/thinking 时长
  都会随策略大改。64↔65 的对比只作基线参考，不作为 v2 效果结论。
- **own vs history 不能混**：`records` 阈值与 `claimable_all` 只看 own 账本
  （`skill/.artifacts/**`）；`history_records` 只是卡的历史证据池，**永远不能**
  用来充本轮记录（attempt-66 的 514 就是反例）。看 §1.5。
- **`empty_attempt=true` 不是"数据缺失"**：它是明确的"本轮空转"结论
  （0 own 记录 / 无 bench_std / 无 accuracy），不能 PASS、也不该被当成 INCOMPLETE
  糊过去；环境阻断导致的空转要在报告里写清（attempt-66 是 GPU 全占 + 门禁冲突）。
- `engine_read_ratio` 是**调用数**口径且 compound 命令多标签；一条命令既读又 run 时
  比例只计"读"、`run_calls` 只计"run"，分母是总工具调用。主值含**门脚本**
  （opcheck/opverify），同时也给 `ratio_engine_module`（旧口径）与
  `ratio_gate_scripts` 拆分，判读时不要只看一个数。
- `time_to_first_run_s` 受 GPU 窗口/排队影响（`ab.py` 前置检查、脏窗重测都会拉长），
  只看趋势与量级，不要用单轮绝对值做微调依据。
- `records` 数量是策略函数，验收只看 `≥1` + `claimable_all`，不跟基线比绝对值。
- `archaeology_thoughts` 是代理指标：降了不代表优化更清晰（可能只是没思考）；
  必须与 `extras.run_calls`、`records_claimable` 同向看。
- `rule_id_coverage` 只对 v2 门分层有意义（v1 必然 0），不要拿 64/65 的 0 当回归；
  coverage 是按**拒绝条数**算的，同一条消息重复/父子 rule 已去重，别用
  `by_rule_id` 的次数和去比。
- 所有 `null` = 无数据（transcript/产物缺失），**不要当 0**；`--compare` 里显示
  `n/a` 的行就是"这项缺数据、判不了"，不是"通过了"也不是"0"。
  `claimable_all=false` 可能是 accuracy 链问题，也可能是本轮 0 条 claimable 记录
  （先看 decisions / empty_attempt）。

## 6. 数据来源、只读与归档

- attempt 产物：`meta.json`（accuracy/status/wall/num_turns）、
  `results/bench_std.json`、**own 账本** `skill/.artifacts/**/runs/loop/*.jsonl`、
  **历史账本** `skill/Plugins/ops/skills/*/runs/loop/*.jsonl`（只作 history 统计）
  —— 全部只读。
- transcript：Claude `*.jsonl`，live 目录会被 `guard_transcripts_clean` 搬到
  `/tmp/opbench-archive/<ts>-transcripts/opb_*/`；脚本 live → archive 自动回退。
  2026-12-06 12:4x 复跑时 attempt-64/65/66 均已在归档区。
- 不跑 GPU/真臂、不改 attempt 目录、不 import engine；
  本脚本不依赖 `scripts/analyze_transcript.py` 的运行路径，只沿用它同款 transcript
  解析约定（attempt 目录 → claude projects 真 transcript）。

## 7. 已知局限

1. **没有每工具耗时**：transcript 只有事件时间戳与 `thinkingDurationMs`；工具执行时间
   与思考时间混在事件间隔里，因此"读 engine 占多少_时间_"无法精确算，只有
   thinking 命中时长占比这一退化口径。任务背景的"48% 时间"不可复现，文档已按调用数
   口径重述。
2. **依赖 engine 文案**：`任务类型/下一步/拒绝跑` 都是人类可读文案，engine 改文案
   会导致 phase/rule 归类退化（脚本降级为 `by_command` / `engine:other`，不崩）；
   v2 建议 `next --json` + `GateProblem.rule_id` 提供结构化字段。
3. **rule_id 正则与格式耦合**：`[gate.xxx]` 方括号只认 `gate/v2/ops/engine/hook`
   命名空间（避免把 `[candidates.yaml]` 误当 rule_id）；新增门命名空间要在
   `RULE_ID_BRACKET_RE` 补；JSON/`rule_id=` 两种写法不受影响。
4. **engine_read 路径是启发式**：`loop_run_*.py` / `plan/` / `persist/` / 门脚本名
   按路径/文件名词表命中，新拆出的引擎子模块（如 `driver/`）需同步 P 前缀词表；
   主值同时给 `ratio_engine_module` 便于回溯旧口径。
5. **history 含本轮回填**：attempt-64/65 的 own 记录会被回填进卡历史账本，
   所以 `history_records` 里包含 own 的一份拷贝（518≈514+14 之类）；只用于证据池，
   不可当独立计数或分母。
6. **多 transcript（resume）**：按 `uuid` 去重、按文件名字典序拼接；当前 attempt 均为
   单文件，若未来多文件有重复事件需复核。
7. **compound Bash 主分类**：`by_command` 只能有一个主分类（run > read > cli >
   card/other 优先级），精确的读/跑计数看 `engine_read` 明细与 `extras.run_calls`。
8. **规则归类是启发式**：v1 没有 rule_id，`by_rule` 依赖关键词映射；新增门文案需要
   在 `_classify_rejection` 里补一条，否则落 `engine:other`。v2 有 rule_id 时
   `by_rule_id` 是更可靠的归类。

## 8. 测试

```bash
python3 -I -m pytest Plugins/ops/tests/test_design_metrics.py -q   # 26 passed
```

覆盖：工具分类与 `engine_read_ratio`（compound 多标签、`write_code` 路径排除
`runs/`、**Bash 相对路径读 `loop_run_*/plan//persist/`、门脚本 opcheck/opverify、
`loop.py` CLI 执行不算读**）、`time_to_first_run_s` 的 run→code_write 回退与全缺失
null、门拒绝（engine/hook/**三种 rule_id 写法 + 去重 + 父子 rule 取最具体**/源码回显
排除）、`records_claimable` 正反例、**own vs history 分开 + `empty_attempt` 判定**、
`archaeology_thoughts` 关键词与时长占比、空 transcript / 全 null / JSON schema、
`--compare baseline` 的 PASS-FAIL-INCOMPLETE-BASELINE-INFO 四种 verdict 与
**空 attempt 的 n/a/FAIL 语义**、attempt 名精确匹配（attempt-1 ≠ attempt-10）与归档
回退、CLI 写 JSON/MD、attempt-66 fixture 片段（[gate.xxx] + sed opcheck + 空账本）。

真实数据只用于本文件 §3 的基线表，不进测试（transcript 会被轮转，测试必须自洽）。
