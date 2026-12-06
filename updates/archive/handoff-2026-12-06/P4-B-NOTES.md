# P4-B 手记：purpose 豁免后门封死（task-67）

**分支**：`wip/p4-purpose`（base `main@41ca65b`，独立 clone `/workspace/p4b`，**未推 main**）
**日期**：2026-12-06
**环境**：容器 `qwen38-yuebin-dflash2`；**未跑 GPU/真臂**（attempt-65 在跑），只用 CPU 测试道。

## 0. 一句话

`purpose` 从「agent 可以随手写的元数据」变成**受 schema 约束、只在语言/层级两轴放行、
证据与主张面全关的豁免声明**；claim/promote/report/冠军/方向预算/bench_std 全部封死，
且 `next` 不会再推荐豁免件去「实现/claim/promote」。

## 1. 后门是什么（attempt-64 证据链）

- `purpose: ablation` 的候选在 `escalation.gate_problems()` 里直接 `return []`
  → 跳过**语言轴**（强制 HIP）与 **P 层/跳级门**；两处 `loop_gates` 门
  （方向预算 `budget_problems`、瓶颈归因 `bottleneck_problems`）也按 ablation 放行；
- `purpose: calibration` 只豁免了语言轴，但 `_language_exempt()` 与
  `deliverable` 的 claimable 判定都把 `CALIBRATION_ONLY` 当**可 claim 判定**；
- 两条都缺：`claim/promote/report` 没有按 purpose 硬拒；账本记录不带 purpose
  ⇒ `champion_of()`/atlas/方向证伪回写/层统计都吃不到任何信号；
- `OPS_GATE_PERF_EVIDENCE=off` 写在 `perf_evidence.block_message()` 的错误文案里，
  agent 照着用可关证据门（attempt-64 实测使用）。

## 2. 白名单（唯一判据源：`engine/purpose_policy.py`，新增）

| purpose | 语义 | 语言/层级门 | claim/promote/冠军 | 方向 refute | bench_std 可 claim |
|---|---|---|---|---|---|
| 缺省 / `performance` / `normal` | 正常优化候选 | 正常拦 | ✅ | ✅ | ✅ |
| `ablation` | 消融对照（产出 attribution） | 豁免 | ❌ | ❌ | ❌（文件保留审计、shapes 清空） |
| `calibration` | 校准复测/认证（不声称收益） | 豁免 | ❌ | ❌ | ❌（同上） |
| 其它值 | **schema 错误** | 加载期 `SystemExit` | —— | —— | —— |

`normal` 是 `performance` 的别名；缺省 = `performance`。

## 3. 越权阻断点（逐条对应 task-67 要求）

| 要求 | 落点 |
|---|---|
| 白名单 / schema 校验 | `engine/card.py::normalize_candidates` → `purpose_policy.normalize_document()`；非法 purpose、豁免件 `status∈{adopted,accepted,verified}` → fail-closed |
| 强制记录 `purpose`+`exempt_reason` | 加载期自动补 `exempt_reason`（不空着）；账本**唯一写入口** `loop_ledger.append_record()` → `purpose_policy.annotate_record()` |
| 判定归一（不写 best/冠军） | 豁免记录的判定在落盘前归一：ablation→`ABLATION_ONLY`（任何判定），calibration 的 `ACCEPTED*`→`CALIBRATION_ONLY`；`falsified=None`。`champion_of()`/atlas/`is_accepted()` 全部自然拒 |
| 不参与 claim | `loop_gates.claim_gate()` 加 `purpose_exempt`；`loop_actions.cmd_claim()` 硬拒（verdict 仍为 `FAIL`，reasons=`purpose_exempt`，JSON 契约不变） |
| 不参与 promote | `loop_base.promote_base()`（run 内晋升）与 `loop_promote.cmd_promote()` 双重硬拒 |
| report 硬拒 | `loop_actions.cmd_report()` 排除豁免记录（全被排除时 rc=1 + 说明） |
| 不改 candidate status | `loop_actions.cmd_verify/adopt` 对豁免件硬拒（adopted=交付主张） |
| 不消耗方向 refute | 判定归一 + `loop_base._bump_direction_refutes()` 显式跳过 + `cmd_direction_refuted()` 对豁免件硬拒 |
| 不进 bench_std 可 claim 列表 | `deliverable.finalize_bench_std()` 按记录 purpose 撤下；**全部**因 purpose 撤下时保留文件（`shapes=[]`、`claimable=false`、`detail.delivery_blocked_by_purpose`）供认证链审计，其余情形仍按 P1-C 改名 `.rejected.json` |
| run 交付参数 | ablation 带任何交付参数（`--bench-std/--deliver/--report/--e2e/--promote-to-card`）拒跑；calibration 只拒 `report/e2e/promote-to-card`，`--bench-std/--deliver` 允许写但会被对账成不可 claim |
| `next` 不推荐实现 | `engine/nextstep.py::plan_next()` 后置 `_purpose_exempt_guard()`：计划若在 `implement/claim/promote` 引用豁免候选 → 用「队列去掉豁免件」重算（不改 `engine/plan/`），差异写 `detail.purpose_guard`；`ab_test`（跑校准）保持放行 → gate 允许 vs next 放行一致 |
| 删除 off 提示 | `engine/perf_evidence.py` 错误文案不再教后门；`docs/design/*` 不再出现该开关原文；`hooks/ops_gate.py` 的开关**仅 pytest 生效**，arm 内出现 → 忽略并落 `.claude/ops_perf_evidence_warn` + stderr WARN |

## 4. 改动文件

新增：
- `Plugins/ops/engine/purpose_policy.py`（唯一判据源，含 schema 校验/记录标注/文案）
- `Plugins/ops/tests/test_purpose_exemption.py`（62 条：白名单/记录归一/主张面/交付面/next 一致性/off 后门）

修改（engine）：
- `card.py`（加载期 schema + 自动登记 `exempt_reason`）
- `loop_output.py`（策略 re-export，测试/其它层取白名单的唯一入口）
- `loop_run_gates.py`（run 期豁免登记提示 + 交付参数硬拒/提示）
- `loop_base.py`（晋升硬拒、方向证伪跳过、合成 calibration 候选带 `exempt_reason`）
- `loop_ledger.py`（落盘前强制标注 purpose/归一判定）
- `loop_gates.py`（claim_gate `purpose_exempt`）
- `loop_actions.py`（claim/report/verify/direction-refuted 硬拒）
- `loop_promote.py`（promote 硬拒）
- `deliverable.py`（bench_std 按 purpose 对账）
- `escalation.py`（语言/层级门的豁免判据统一走 purpose_policy，ablation/calibration 一致）
- `nextstep.py`（next 的 purpose guard；不改 `engine/plan/`）
- `perf_evidence.py`（删 off 提示文案）
- `hooks/ops_gate.py`（off 开关仅 pytest 生效 + arm WARN）

prompts/知识：
- `prompts/stages/*.md`（5 个）与 `instrument/prompts/session_start.md` 增硬规则：禁止用 purpose 绕门
- `skills/op-moe-layer-l1/knowledge/brief.md` 增「purpose 纪律」
- `docs/design/GATES-LAYERING.md`、`docs/design/P5-TASK-PROMPTS.md`：不再散播 off 开关原文

测试适配（语义变更所致，非放宽）：
- `tests/test_claim_perf_gate.py`：真卡 clone 里 `impl-hip` 是 calibration 豁免件，claim 会被 purpose 硬拒；本用例测的是**性能门**，记录/断言 tag 换成 performance 候选 `impl-fastmath`
- `scripts/gen_code_map.py`（`OPS_REPO_ROOT` 可覆盖 + 登记新模块）、`docs/CODE_MAP.md`（重生成）

## 5. 测试

容器 `/workspace/p4b`（CPU 道，未跑 GPU/env 真臂用例，避免污染 attempt-65）：

```
pytest Plugins/ops/tests/test_purpose_exemption.py -q          → 62 passed
pytest Plugins/ops/tests Plugins/ops/hooks tests -q \
       -m "not env and not slow and not gpu"                   → 1580 passed / 10 failed / 9 skipped
```

10 个 failed 全部是 **clean main@41ca65b 同样失败**的既有环境项（在 `/workspace/p4b-base`
同为 12 failed，含本分支已修掉的两条 ordering/junk 假红）：

```
test_baseline_ref.py            （clean clone 缺账本/base 证据）
test_card_index.py              （路径漂移）
test_depth_rules.py / test_evidence.py / test_ingest_check.py（clean clone 缺卡内产物）
test_scheduler_shadow.py ×2 / test_stage_registry.py ×2     （clean clone 缺真实产物）
hooks/test_hook_assembly.py::test_staged_copy_contains_the_hook_script
        （装配代码从另一份仓库 /workspace/toolkit_skills 取源，非本分支文件；
          合 main 后自动恢复 —— P4-C 改 hooks 也会命中同一条）
```

注：`test_workflow_chain` 的 GPU 用例（`pytest.mark.env`）**未在本次复跑**；
P4-B 改动里 calibration 的 `--bench-std` 语义变化已用离线 `deliverable` 单测覆盖。

## 6. 回滚

- 单点回滚：`git revert <commit>`；分支未推 main，不影响 main。
- 行为回退代价：purpose 白名单是**加载期** fail-closed —— 旧卡若写了非法 purpose
  会直接拒（当前仓库 5 张卡实测只有 performance/ablation/calibration 三种值，无风险）。
- 与 P4-A/P4-C 的合并：本分支不改 `loop_run_eval.py`（P4-A）/`engine/plan/`（P4-C）；
  `hooks/ops_gate.py`、`nextstep.py` 有小改动，和 P4-C 同文件不同区域，按行合并即可。

## 7. 已知边界

- `escalation._load_candidates()` 直接读 YAML（不经 `card.py`），所以豁免 `exempt_reason`
  自动登记只在走 `card.load_candidates` 的路径可见；门层只用 purpose 判据，不依赖该字段。
- `calibration` 的 bench_std 会计数字仍写进交付物（认证链需要），但 `shapes=[]` +
  `claimable=false` + `detail.non_claimable`，**不在可 claim 列表**；下游若只看
  `shapes[]` 则读到空列表，不会误 claim。
- `probe` 本身永不 claimable，未额外加 purpose 判定。
