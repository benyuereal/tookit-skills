# P4-C 交接：next 阻塞可解释 + 反「门禁考古」引导

> 任务：task-68（P4-C 轨，容器分支开发，不推 main）
> 分支：`wip/p4-next-explain`（独立 clone `/workspace/p4c`，base main `41ca65b`）
> 时间：2026-12-06 10:0x–11:0x｜未跑 GPU/真臂（attempt-65 运行期间只做代码+CPU 测试）

## 1. 一句话

把「引擎为什么阻断」从**源码里的隐含逻辑**变成**产物里的五字段**（`blocked[]`），
并在 4 个 agent 必读入口 + 1 个 hook 里加「不要逆向门禁」的硬规则；
所有门拒绝文案统一 `[rule_id]` + 满足方式。

根因证据见 `updates/handoff/ATTEMPT-64-GATE-ANALYSIS.md`（attempt-64：90 次调用里 55 次
在读文件、10 次读引擎源码、5 次用 `OPS_GATE_PERF_EVIDENCE=off`、3 次改 `purpose` 绕门）。

## 2. JSON 契约：`blocked`（next / status）

每条**恰好五字段**（顺序即契约）：

```json
{
  "rule_id": "gate.perf_evidence.pmc",
  "threshold": "direction 要求的 PMC 证据必须存在且新鲜（runs/pmc/*.json，指纹对得上源码）",
  "current": "卡里没有任何 PMC 记录（runs/pmc/ 空）",
  "how_to_satisfy": "调 MCP 工具 `pmc_counters` 真采（落 runs/pmc/<ts>.json）",
  "retry_hint": "采完直接重跑同一条 `loop.py run`"
}
```

- `next --json`：顶层 `blocked: [..]`（由 `plan/blocked.py::attach()` 在**唯一出口**挂上）。
- `status --json`：顶层 `blocked: [..]` + `next.blocked`；比 next 多算**运行期阻塞**：
  性能证据缺项（`perf_evidence.check`，与 run 门同源）、脏分母/脏窗口、预算过低、
  队列里的非 normal purpose 诊断件。
- 人读 `next` / `status` 也会印「阻塞（报告 rule_id，不要读 engine/ 源码、不要绕门）」
  + 每条 阈值/当前/满足/重试（最多 4 条，其余指向 `--json`）。

**规则目录**：`Plugins/ops/engine/plan/blocked.py::RULES`（单一来源，50+ 条）：
`gate.*`（门禁）、`task.*`（上游产物）、`analyze.*`、`champ.*`、`perf.*`、
`env.*`/`budget.*`、`stage.*`（pipeline 出口门）。未知 rule_id 也有非空兜底文案
（不许输出「缺证据/被拒」式空话）。

## 3. 改动文件（全部显式路径提交）

新增：
- `Plugins/ops/engine/plan/blocked.py` —— 规则目录 + 归类 + 合并 + 渲染（纯函数，不读盘）
- `Plugins/ops/prompts/CLAUDE-HARD-RULES.md` —— 可粘进 harness `CLAUDE_MD` 的硬规则段
- `Plugins/ops/tests/test_p4c_blocked.py` —— JSON 五字段/归类/attach/真实卡 CLI + 快照
- `Plugins/ops/tests/test_p4c_prompt_rules.py` —— prompt/brief/CLAUDE/门文案硬规则锚点
- `Plugins/ops/tests/test_p4c_archaeology.py` —— 门禁考古（5 次读触发一次 WARN，不拦）
- `Plugins/ops/tests/fixtures/p4c_blocked/{next,status}_moe_blocked.json` —— blocked 快照
- `updates/handoff/ATTEMPT-64-GATE-ANALYSIS.md` —— 时间线/后门/矛盾/建议（12 条）

修改：
- `Plugins/ops/engine/plan/decisions.py` —— `_plan_next_impl` 唯一出口 `attach(blocked)`
- `Plugins/ops/engine/plan/context.py` —— `mk(blocked=...)`；perf 门出口带
  `perf.target_not_met`（threshold/current 取 `perf_targets` 的真数）
- `Plugins/ops/engine/loop_views.py` —— next/status 的 JSON `blocked` + 人读阻塞段；
  `_gate_blockers()` 把 run 前会撞的 perf 证据门/脏窗口/预算提前算出来
- `Plugins/ops/engine/perf_evidence.py` —— problem 带 `rule_id`；
  `block_message` 统一 `[rule_id]` + 满足方式/重试；**删掉 `OPS_GATE_PERF_EVIDENCE=off`
  宣传文案**（后门官方化的源头）
- `Plugins/ops/engine/persist/brief.py` —— brief「⚡ 本轮第一件事」加 blocked 摘要 +
  硬规则（attempt-64 的 brief 只给结论、不给「规则从哪来」）
- `Plugins/ops/hooks/ops_gate.py` —— ① 门禁考古检测（连续读 escalation/perf_targets/
  opt_matrix/loop_run_* ≥3 次 → 一次性 WARN + 引导，**不拦**；状态按 attempt cwd）；
  ② 所有门拒绝文案统一 `[rule_id]` + 满足方式/重试；③ `OPS_GATE_PERF_EVIDENCE=off`
  使用即 log+WARN（仍放行，测试需要）
- `Plugins/ops/pipeline/stage_registry.py` —— `GateResult` 加 `rule_ids`/`how_to_satisfy`，
  所有失败出口走 `_fail()`：reason 首行 `[stage.*]` + 满足方式
- `Plugins/ops/instrument/prompts/session_start.md` —— SessionStart 注入硬规则（agent 必读）
- `Plugins/ops/instrument/prompts/student.md` —— 实现者 persona 硬规则
- `Plugins/ops/prompts/stages/blocked.md` —— blocked 阶段模板加 rule_id/满足方式
- `Plugins/ops/tests/fixtures/char_snapshots/*` —— **重生成 11 条**（next_json/status_json
  各 5 条：3 卡 + history_moe；status_plain 3 条：moe/flash/silu 的 status 人读页新增「阻塞」段），
  其余 18 条逐字节未变

## 4. 怎么验证

```bash
# 新测试（CPU，无 GPU）
python3 -m pytest Plugins/ops/tests/test_p4c_blocked.py \
  Plugins/ops/tests/test_p4c_prompt_rules.py \
  Plugins/ops/tests/test_p4c_archaeology.py -q

# 真实卡 JSON 契约
python3 -I Plugins/ops/engine/loop.py -C Plugins/ops/skills/op-moe-layer-l1 next --json \
  | python3 -c 'import json,sys;d=json.load(sys.stdin);print(json.dumps(d["blocked"],ensure_ascii=False,indent=1))'
python3 -I Plugins/ops/engine/loop.py -C Plugins/ops/skills/op-moe-layer-l1 status --json \
  | python3 -c 'import json,sys;d=json.load(sys.stdin);print(len(d["blocked"]), [x["rule_id"] for x in d["blocked"]])'

# 门禁考古：同一 cwd 连喂 5 次 Read 事件，应只在第 3 次输出一次 additionalContext 且 exit 0
# （见 test_p4c_archaeology.py）

# char 快照自洽（重生成后必须自己跟自己一致）
python3 -m pytest Plugins/ops/tests/test_characterization.py -q
```

快照重生成：
`OPS_P4C_REGEN=1 python3 -m pytest Plugins/ops/tests/test_p4c_blocked.py -q`
（char 的用 `OPS_CHAR_REGEN=1`）

## 5. 已知边界 / 与其他轨道的交叉

1. **harness 的 `CLAUDE.md` 模板不在本仓库**（`toolkit-opbench/harness/arms/c.py::CLAUDE_MD`），
   超出 P4-C 写权范围。本轨把硬规则落进运行时真正会注入的
   `instrument/prompts/session_start.md` + `student.md` + `brief.py`，并在
   `prompts/CLAUDE-HARD-RULES.md` 给出可粘贴段。**harness 侧建议补丁**（P4-D 起 arm 前）：
   在 `CLAUDE_MD.format(...)` 里加一段：
   ```
   ## 硬规则：不要逆向门禁
   规则不在 engine/ 源码里。判据用 `loop.py next --json` / `status --json` 的
   `blocked[]`（rule_id/threshold/current/how_to_satisfy/retry_hint）；
   被拒按 `[rule_id]` 满足并在报告写 rule_id，改 purpose / 加 OPS_GATE_*=off /
   复制产物都算绕门。
   ```
   模板文本见 `Plugins/ops/prompts/CLAUDE-HARD-RULES.md`。
2. **`brief.py` 在 `engine/persist/`**：task-68 要求「brief 模板加硬规则」，brief 的
   faststart 生成器就在这里（`scripts/brief.py` 只写卡内文件，不在 arm 冷启动路径上）。
   改动只加文案，不接判定。
3. **`stage_registry.py` 在 `pipeline/`**：task-68 写的是「stage_registry 门消息」；
   本轨只改文案/字段，不接运行时（pipeline 仍是影子链路）。
4. **与 P4-A/P4-B 的交叉**：
   - 后门 2/3（purpose 白名单）属 P4-B（task-67），本轨只删「off 宣传文案」+ 加 WARN；
     `blocked[]` 里的 `gate.purpose_exempt` 只是告知「诊断件不可 claim」，**不是**强制；
   - 脏分母基准（C1）属 P4-A（task-66），本轨只把 `gate.dirty_denominator` /
     `gate.noise` 的 rule_id 与「等窗口重测」写进目录，不改判定；
   - `perf_evidence.py` / `ops_gate.py` 与 P4-B 可能同改（它要移除 off 提示）：以本分支为准
     的改动已在 handoff 说明，合并时保留 P4-B 的白名单逻辑即可。
5. **C9/C10 类引擎判定问题不在本轨范围**（结构上限 vs 70% 目标、失败候选撤下已 claimable
   交付物、next fix 的 opcheck.py 路径）：已列进 ATTEMPT-64 分析的「建议」表，留给 P4-A/引擎修复。
6. 测试基线：新 clone 缺卡内未跟踪 `runs/` 数据时，`test_stage_registry`/`test_scheduler_shadow`
   各有 2 条**环境性**失败（与 main 基线一致，p4c-base 已复核）；char 29 条在干净 clone 通过
   （含重生成的 8 条）。

## 6. 验证结果（容器 CPU 实测，未跑 GPU/真臂）

新测试：
- `test_p4c_blocked.py`：**19 passed**（含 2 条真实卡 CLI 快照 + regen 后自洽）
- `test_p4c_archaeology.py` + `test_p4c_prompt_rules.py`：**15 passed**
- `test_characterization.py`：重生成 11 条快照后 **29 passed**（regen 后再跑一遍仍 29 passed）

全量（`pytest Plugins/ops/tests Plugins/ops/hooks -q`）：**1602 passed / 9 skipped / 10 failed**
（13m46s）。10 条失败全部归类、**0 条由本分支代码引入**：

| 类别 | 条数 | 说明 | 反证 |
|---|---|---|---|
| ENV-1 | 4 | `test_stage_registry`(2) + `test_scheduler_shadow`(2)：干净 clone 缺卡内**未跟踪** `runs/` 数据（真实卡没有历史证据） | main 基线 clone（`/workspace/p4c-base`）同样 4 failed |
| ENV-2 | 5 | `baseline_ref` / `card_index` / `depth_rules` / `evidence` / `ingest_check`：干净 clone 缺未跟踪卡数据/映射文件 | main 基线 clone 同样 5 failed |
| 工具假象-1 | 1 | `test_code_map`：macOS `tar` 同步时产生 `._*.py`（AppleDouble），被当成新模块 | 删除 `._*` 后 **1 passed** |
| 工具假象-2 | 1 | `test_hook_assembly`：容器里 `SKILL_ROOT` 指向主仓库、而 REPO 是本 clone，两边 hook 文件自然不同 | `OPBENCH_SKILL_ROOT=/workspace/p4c` 下 **27 passed** |

即：合入 main 后（SKILL_ROOT 与本树一致、无 `._*`、容器有卡内 runs 数据）上述 10 条均不出现。

**仍未覆盖**：`engine/loop_gates.py` / `loop_run_gates.py` 的 run 期拒绝文案还没有
`[rule_id]` 前缀（那两文件属 P4-A/P4-B 写权，本轨不碰）。`blocked[]` 已给出这些门的
rule_id（`gate.language` / `gate.direction_sealed` / `gate.perf_evidence.*` /
`gate.isa_expect` / `gate.dirty_denominator` / `gate.noise` / `gate.champion_remeasure`），
P4-A/B 落地时直接引用 `plan.blocked.RULES` 即可统一。

## 7. 分支/提交

- 分支：`wip/p4-next-explain`（base `41ca65b`）
- commit：见最终回复 / `git log --oneline -1`
- push：只推该分支；**未推 main**。
