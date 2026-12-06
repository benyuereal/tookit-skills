# P1-B：Blackboard 只读影子（build / render / shadow_compare）

日期：2026-12-06
轨：P1-B（task-37）　基线：tookit-skills HEAD 0b3ddb4
交付：`Plugins/ops/pipeline/shadow.py`、`Plugins/ops/tests/test_blackboard_shadow.py`、本文件。

## 一句话

把卡面产物（roofline / 账本 / base.json / knowledge / candidates）**只读**投影成 P0-D 的
`Blackboard`，渲染 brief/status/stage 三视图，并用 `shadow_compare()` 与旧渲染逐项对账：
**2 张真实卡 `ok=True`、`unexplained=0`，但 `diff_zero=False`（8/6 条已解释漂移）** ——
差异全部来自下面这些字段/枚举缺口，没有一条是影子自己重算了数字。

## 做了什么（纯新增，接线开关属于 P2）

| 文件 | 内容 |
|---|---|
| `Plugins/ops/pipeline/shadow.py` | `build_blackboard(card, stage=, plan=, roofline=)`、`render_brief/status/stage(target[, stage_spec])`、`shadow_compare(card)`、`ledger_records(card)`、`roofline_view(card)`；复用 P0-D 的 dataclass + `render()`，**不复制渲染逻辑** |
| `Plugins/ops/tests/test_blackboard_shadow.py` | 17 个用例（moe + flash-mla + silu）：合法性/JSON 往返、只读指纹、不 print、roofline 同源、账本同源、best 三源最小值、三视图行数与差异、stage 三态、对账解释完备、plan 注入、缺产物降级 |
| 本文件 | 对账结果 + 字段缺口 + P2 接入顺序 |

纪律：不改 loop/nextstep/persist/hooks/stop，不碰 P1-A/C/D/E scope；engine 侧只**经
`_loader` 只读加载** `card.py` / `perf_targets.py` / `stage_prompt.py` / `scripts/brief.py`。
`build_blackboard` 出来的黑板 `validate()==[]`（否则直接 `raise_if_invalid()` 炸），
JSON 可往返，构建前后卡面产物 sha256 不变（测试锁）。

## 对账结果（2026-12-06 实测，数据是当天活卡）

| 卡 | ok | match | explained | unexplained | brief/status/stage 行数 |
|---|---|---|---|---|---|
| op-moe-layer-l1 | ✅ True | 10 | 8 | **0** | 47 / 10 / 38（上限 60/40/60） |
| op-flash-mla | ✅ True | 12 | 6 | **0** | 46 / 10 / 38 |

`shadow_compare()` 的 `diffs[i].status`：`match` / `explained`（允许漂移且带原因）/
`unexplained`（bug，`ok=False`）。`diff_zero=False` 是**如实结论**，不是失败：
P0-D 的枚举/字段还没覆盖旧渲染的全部口径，差异逐条可解释。

### moe 的 8 条 explained（每条都有 `explain` 文本）

1. `roofline.binding_view`：perf_targets 判 `occupancy`，Blackboard.BINDINGS 8 值里没有 →
   渲染 `unknown`（**不静默翻译**）。
2. `roofline.stored.achieved_tf`：存量 54.73（旧口径）vs 冻结口径 89.665288 —
   ADR-001 漂移，影子只承载 `roofline_view`。
3. `roofline.stored.binding`：存量 `occupancy` vs 渲染 `unknown`（同 ①）。
4. `best.knowledge.pub-2048`：knowledge 0.15712 vs Blackboard 0.156959（取三源最小者，
   来自更新的 `baselines/base.json`）。
5. `candidates.ids`：旧 brief 数 candidates 段 22 条；Blackboard 承载 13 条（9 条候选
   `level` 缺失被跳过，见下）。
6. `candidates.count`：22 vs 13（同上）。
7. `stage.best_ms`：旧 `stage_prompt` 回退 knowledge `0.1571` vs Blackboard `0.1570`。
8. `stage.ledger_n`：旧 `_ledger_n` 数所有非空行（370）vs 账本 reader 只收有 tag 的
   测量记录（369，与 `loop.py::_status_records` 同契约）。

### flash-mla 的 6 条 explained

`best.ms` / `best.base_json.ms`：base.json 0.23024 vs Blackboard 0.22528（knowledge 冠军）；
`candidates.ids` / `candidates.count`：13 → 4（9 条候选无 `level`）；
`stage.ledger_n`：25 vs 24（同 moe ⑦）；`brief.best_ms`：0.2302 vs 0.2253。

## 字段缺口（旧渲染有 / Blackboard 无，按 P2 建议顺序）

| id | 缺口 | 旧渲染来源 | 现在怎么办 | P2 建议 |
|---|---|---|---|---|
| `binding_enum` | 两套 binding 枚举：`blackboard.BINDINGS` 8 值 vs `perf_targets.BINDING_VALUES` 10 值（多 `occupancy`/`mixed`，少 `dispatch`） | brief/status 渲染 `occupancy` | 越界 → `unknown` + warnings 点名 | **先做**：枚举单源化（contracts 引用 perf_targets 或反之）+ migration 断言；否则 moe 这类卡永远显示 unknown |
| `denominator_legacy` | rank-3「`roofline.achievable_tf` 旧 schema」没有对应 policy | roofline_view rank3 | 承载 `dense_reference` + 告警（不抬 `quality=unknown`） | 加 `legacy_roofline` 档或逼卡迁到 `roofline_inputs.kwargs` |
| `next_action` | `engine/nextstep.plan_next()` 的下一步/命令 | loop status | `None`（plan_next 2–6s 且会 print，shadow 不跑） | loop.py 调完把 `plan=` 传给 `build_blackboard`（**本模块已支持**，测试覆盖 run/stop/未映射三态） |
| `stop_policy` | 4 处判停逻辑 | escalation/perf_targets/ops_stop | 恒 `continue`（plan 注入时翻译 nextstep 的 stop，有损） | P1-A 完成后注入 `decide()`；`StopState.reason` 需要更细枚举 |
| `action_kinds` | `ActionKind` 无 implement/explore/fix/sediment | plan_next 12 类 action | 映射不了的 `next_action=None` + 告警（**不硬塞**） | 扩 ActionKind + 唯一映射表；`Action` 加 requires_artifact |
| `ledger_total` | 账本全量条数/轮次 | brief 的「N 条 / M 轮」 | `history` 只载最近 5 条 + warnings | Blackboard 增 ledger 摘要字段（total/rounds/last_ts） |
| `round_best` | 「本轮最好」只在 history 窗口内算 | brief 有全账本摘要 | 窗口外冠军 → `本轮最好 —`（moe 实测） | 增 `round_best`（账本 ACCEPTED 最小值，与 best 同源不同口径） |
| `refutes` | 候选/方向的 refutes 计数（22 条 moe 带计数） | candidates.yaml `refutes` | 只保留方向名 → warnings | `CandidateState` 加 `refutes:int`（默认 0，schema 兼容） |
| `stage_spec_source` | 没有真实 StageSpec 注册表（`tools/registry.py` 只有 ToolSpec） | `prompts/stages/*.md` + 手写字段 | `stage_spec=None` → 入口/出口/门渲染 `—` | P0-B registry 增 stage 段；shadow 从 registry 读 |
| `budget` | 预算余量（OPBENCH_DEADLINE_TS / started_at 推算） | loop status | 无字段，warnings 说明 | P1-A 或新 BudgetState |
| `evidence_freshness` | 证据新鲜度（ISA 早于被测源码 → 旧 brief 标「已过期」） | brief 的 ISA 直方图行 | evidence 只有 sha256/ts | 复用 `ToolSpec.freshness`（source_sha/ttl_s） |
| `variant_runnability` | 账本最快但 `_common.py::VARIANTS` 里没有的冠军 | brief 显式告警 | `BestKnown` 无 runnable 字段 | `BestKnown.runnable` 或 evidence 里 impl 指纹比对 |

另外两个**数据侧**缺口（不是 schema，但会吃掉候选数）：
`candidates.yaml` 的 candidates 段里，moe 有 9/22、flash 有 9/13 条没有 `level`；`methods` 段无 level/方向。
shadow 不编 level，一律跳过并告警 → Blackboard 候选数比旧 brief 少。P2 要么让卡补
`level`，要么在 `card.py::normalize_candidates` 定一个**声明式默认**（例如从
`directions[].level` 回退，现状已做；仍缺的落数据）。

## P2 接入顺序（建议，按依赖排序）

1. **枚举单源**（`binding_enum` + `denominator_legacy`）：否则任何卡渲染都不是旧渲染的
   值，diff 永远解释不完。先加枚举 migration 断言（旧值必须能读），再改渲染。
2. **loop.py 注入 plan / stop**：`bb = build_blackboard(card, stage=plan["stage"],
   plan=plan)`；`status` 的「下一步/命令/停止」改读 `bb.next_action` / `bb.stop`。
   这一步不改输出格式，只把 Shadow 的字段和现有 nextstep 对齐（先 diff，不切默认）。
3. **`scripts/brief.py` 加 `OPS_BB=1` 影子调用**（**本次未做，见下**）：默认 0 不改变
   任何输出，只把 `shadow_compare()` 的 counts/sha 写一行日志；真臂跑 1–2 轮确认
   diff 清单稳定不抖。现有 brief 快照/契约测试（`test_brief_digest.py` 等）必须全绿。
4. **`loop.py status` 双渲染**：同样 OPS_BB=1 只写对账日志；stage 视图先传
   `stage_spec=None`（入口/出口显示「—」），等 5 完成后再生效。
5. **stage_spec 注册表**（P0-B 扩展）→ shadow 从 registry 生成 StageSpec，stage 视图
   的入口/出口/门/模板才不再是 `—`（在这一条完成前 stage 视图先按 `—` 渲染）。
6. **字段补全**（按痛点）：`CandidateState.refutes` → `round_best/ledger 摘要` →
   `budget` → `evidence_freshness`；每项先加带默认值的 schema 字段（`from_dict` 兼容）。
7. **P1-A stop_policy 接入**：`StopState` 改成 `decide()` 的输出；shadow 不再翻译 plan 文本。
8. **收敛后切默认**：当 `shadow_compare()` 对全部卡 `diff_zero=True`（或 explained 仅剩
   已声明的 knowledge/证据分离差异），把 `OPS_BB` 默认改 1、旧路径保留 `OPS_BB=0` 回滚。

## 为什么没动 `scripts/brief.py`（可选接线）

task-37 的接线是**可选**项，且 `scripts/brief.py` 同时在 **P1-D（task-39）** 的写范围内
（P1-D 要把它迁移到 `perf_targets.roofline_view()` + constants 单源）。P1-B 的纪律是
「不碰 P1-A/C/D/E 文件」，并发改同一文件会互相覆盖，故本轨只交付可接线的 API +
本文件里的接线方案。P2 实施时的最小 diff：

```python
# scripts/brief.py::build_ctx() 末尾（OPS_BB=1 才跑，默认不改变任何输出）
if os.environ.get("OPS_BB") == "1":
    try:
        from pipeline import shadow                      # scripts/ 需把 Plugins/ops 入 sys.path
        rep = shadow.shadow_compare(Path(card))
        print("[bb] ok=%s match=%d explained=%d unexplained=%d brief_sha=%s"
              % (rep["ok"], rep["counts"]["match"], rep["counts"]["explained"],
                 rep["counts"]["unexplained"], rep["views"]["brief"]["sha256"][:12]),
              file=sys.stderr)
    except Exception as exc:                             # 影子坏了不许影响简报
        print("[bb] shadow failed: %s" % exc, file=sys.stderr)
```

## 复现 / 测试

```sh
cd /workspace/tookit-skills
python3 -m pytest Plugins/ops/tests/test_blackboard_shadow.py -q
# 17 passed

python3 -m pytest Plugins/ops/tests/test_blackboard_shadow.py \
    Plugins/ops/tests/test_blackboard_render.py Plugins/ops/tests/test_pipeline_contracts.py \
    tests/test_roofline_consistency.py Plugins/ops/tests/test_brief_digest.py -q
# 141 passed
```

手工对账：

```python
import sys; sys.path.insert(0, "Plugins/ops")
from pathlib import Path
from pipeline import shadow
card = Path("Plugins/ops/skills/op-moe-layer-l1")
print(shadow.render_brief(card))
print(shadow.shadow_compare(card)["counts"])   # {'match': 10, 'explained': 8, 'unexplained': 0}
```

## 已知风险 / 诚实清单

1. **卡是活文档**（attempt 在跑、别的轨在改卡）：测试全部相对实时 `roofline_view()` /
   账本计算，不写死 ms；`shadow_compare` 的 explained 条数会随数据变化（断言的是
   「有解释且 unexplained=0」，不是固定条数）。
2. **engine 依赖是只读加载**（`_loader` 同 key 缓存，与 loop.py 共用），但 pipeline 包
   本身仍不 import engine；以后若把 shadow 挪进 engine，需要重新评估循环依赖。
3. `perf_targets.roofline_view()` 自己会对旧字段漂移告警（moe 的 54.73），shadow 把
   这些告警**只作为 diff 的 explain 依据**，不重复塞进 Blackboard.warnings（避免上下文
   重复占行）。
4. 本模块**不判停、不出下一步、不判阶段**：`stop`/`next_action`/`stage` 三处要么默认
   /要么由调用方注入，要么是保守推断（都写进 warnings）。这三件是 P1-A/P2 的职责。
