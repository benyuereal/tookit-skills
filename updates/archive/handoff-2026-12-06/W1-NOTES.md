# W1 交接：`next --json` 增加 v2 shadow 块（默认 shadow）

> 轨：W1（`docs/design/V2-WIRING-PLAN.md`）｜任务：task-99｜分支：`wip/w1-next-v2`
> base：main `ea3d60f`｜**不推 main**｜性质：运行时接线（只读影子，默认开启、可关）

## 0. TL;DR

- `loop.py next --json` 新增 `"v2": {...}` 只读影子块；**旧字段一字不改、只追加在末尾**。
- 开关：`OPS_V2` 未设/`shadow`（默认）/`next` → 输出；`off` → 不输出；`prompt` 属 W2 → W1 不输出（stderr 告警）；非法值 → 回退 shadow + 告警。
- 纯只读（卡面产物 sha256 前后不变）、不 print、不跑 GPU；任何异常降级 `{"ok": false, "error": ...}`，**不改 rc**。
- 本分支改 4 个文件（2 新增 + 1 改 + 本文件）；4 条 `next_json` char 快照**待安静窗口 regen**（本轮故意未做，attempt-66 占用 GPU）。

## 1. 变更文件

| 文件 | 类型 | 说明 |
|---|---|---|
| `Plugins/ops/engine/v2_shadow.py` | 新增 | `build_blackboard(card)` / `shadow_next(card)` / `next_block(card)` / 开关解析 |
| `Plugins/ops/engine/loop_views.py` | 改 | `cmd_next` 的 `--json` 分支附加 `v2`；新增 `_next_v2_block()` 兜底 |
| `Plugins/ops/tests/test_v2_next_shadow.py` | 新增 | 30 条离线验收（无 GPU） |
| `updates/handoff/W1-NOTES.md` | 新增 | 本文件 |

不动 `loop_run_*` / `nextstep` / `persist` / `hooks` / 卡数据。

## 2. v2 块 schema（实测样例，`op-moe-layer-l1`）

```json
{
  "v2": {
    "ok": true,
    "schema": 1,
    "mode": "shadow",
    "signature": {"blocked": false, "has_baseline": false, "has_champion": true,
                  "has_impl": false, "has_isa": true, "has_pending_candidates": true,
                  "has_records": false, "has_roofline": true, "has_spec": true,
                  "has_verdict": false, "stopped": false},
    "decision": {"task_type": "implement", "actionable": true, "blocked": []},
    "execution": {"kind": "agent", "executable": false, "gate": "",
                  "blocked": ["executor.upstream.missing.route_decision",
                              "executor.upstream.missing.plan"]},
    "prompt": {"key": "has_champion", "available": true, "lines": 57,
               "chars": 2413, "sha256": "<64 hex>"},
    "blocked": ["executor.upstream.missing.route_decision",
                "executor.upstream.missing.plan"],
    "notes": ["shadow_only: 组合层不执行、不写盘（P5-F 验收口径）"],
    "render_ms": 168.9
  }
}
```

- 来源唯一：`pipeline.shadow.build_blackboard(card)` → `pipeline.compose.plan_next(bb)`，本模块只做摘要（不重算指标、不嵌 prompt 正文）。
- 实测块大小 **≈890 B / 卡**（3 卡 872–873 B，含 mode；硬预算 2048 B，测试锁）。
- `signature` 是 P5-B 的 11 个布尔，原样透传；`blocked`（顶层）是 decision→execution→compose 汇总的 rule_id 列表。
- 未做 V2-WIRING-PLAN 里的 `diff{task_type,blocked,explained,unexplained}`：task-99 验收只要求上述摘要字段；diff 对账需先合 FIX4 producer 闭合，留 W1.5/W2。

## 3. 开关矩阵（`OPS_V2`）

| 值 | v2 键 | 行为/告警 |
|---|---|---|
| 未设 / 空 | 输出 | `mode="shadow"`（默认档） |
| `shadow` | 输出 | 同上 |
| `next` | 输出 | `mode="next"`；W2 才让 decision 成为权威（W1 与 shadow 同摘要） |
| `off` | **不输出** | 不构建 Blackboard、零开销（最低回滚档） |
| `prompt` | 不输出 | stderr `[v2] OPS_V2=prompt 属 W2 档，W1 暂不接线...`（避免提前改 prompt 路径） |
| 其它非法值 | 输出 | 回退 `shadow` + stderr `[v2] invalid OPS_V2=... → 回退 shadow`（fail-safe） |

告警只走 **stderr**；stdout 仍是单行 JSON 契约（`| tail -1 | jq` 不受影响）。

## 4. 降级行为（不许改 rc / 旧字段）

| 场景 | 行为 |
|---|---|
| `build_blackboard` / `compose.plan_next` 抛异常 | `v2 = {"ok": false, "error": "Type: msg"}`；rc 与旧字段不变 |
| `v2_shadow.py` 加载失败 | `OPS_V2=off` → 不输出；否则 `{"ok": false}`；rc 不变 |
| 裁剪部署没有 `v2_shadow.py` | 不输出（等同 off），不报错 |
| 非法 env | 回退 shadow + stderr 告警，rc 不变 |

## 5. 只读与性能（容器实测，无 GPU）

- 只读：`shadow_next` 前后 7 类卡面静态产物（candidates/roofline/knowledge/base/...）sha256 全等；stdout 空（无 print）。
- `shadow_next` 墙钟：moe ≈169 ms / flash ≈89 ms / silu ≈22 ms（含首次 import 与卡产物读取；`compose.plan_next` 本身 0.001–0.11 s）。
- `next --json` 端到端：CLI 手工验证见 §7。
- stderr 噪声：构建会加载卡 `candidates.yaml`/purpose_policy，stderr 可能出现 `[purpose] ...` 行（stdout 干净，不影响取数）。这是上游既有行为，本轮不吞。

## 6. 测试（容器内，`HIP_VISIBLE_DEVICES=` 置空，无 GPU）

```sh
cd /workspace/w1
python3 -m pytest Plugins/ops/tests/test_v2_next_shadow.py -q
# 30 passed in 0.51s

python3 -m pytest Plugins/ops/tests/test_compose.py \
  Plugins/ops/tests/test_blackboard_shadow.py \
  Plugins/ops/tests/test_blackboard_fields.py \
  Plugins/ops/tests/test_decision_table.py \
  Plugins/ops/tests/test_executor.py \
  Plugins/ops/tests/test_constants_single_source.py -q
# 162 passed, 2 skipped
```

覆盖：v2 schema/三卡字段形状、moe 关键 rule_id、只读+静默、3 类异常降级、开关 8 组表驱动、`off` 不输出且不构建、`shadow/next` 输出、`prompt` 不输出、旧字段**逐字节**一致（去掉 `v2` 后与 off 输出相同、`v2` 只追加末尾）、v2 失败 rc 不变（run=0 / fix=1）。

CLI 契约回归（同环境跑）：

```sh
python3 -m pytest Plugins/ops/tests/test_json_contract.py \
  Plugins/ops/tests/test_p4c_blocked.py Plugins/ops/tests/test_plan_cmd_contract.py -q
# 20 passed, 1 failed
```

唯一红：`test_p4c_blocked.py::test_status_json_blocked_snapshot`（`status.blocked` 快照
期望 `gate.perf_evidence.pmc` 在 index 1、实际 `gate.perf_evidence.isa` 在前）。
**该红在干净 main `ea3d60f` 上逐字复现**（`git worktree add /tmp/w1-main ea3d60f` 同命令跑，
同样 1 failed）→ 基线/环境差异，**与 W1 无关**（W1 只改 `next --json`，不碰 `status`）。

## 7. CLI 手工端到端（对照 `off` / 默认 shadow）

容器内实跑（GPU 不可见：`HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=`，不碰 GPU/真臂）：

```sh
cd /workspace/w1
OPS_V2=off python3 -I Plugins/ops/engine/loop.py -C Plugins/ops/skills/op-flash-mla next --json >/tmp/off.json
env -u OPS_V2 python3 -I Plugins/ops/engine/loop.py -C Plugins/ops/skills/op-flash-mla next --json >/tmp/on.json
```

实测输出：

```
rc_off=0 rc_on=0
wall_off_ms=8026 wall_on_ms=8067 delta_ms=+41   # 端到端含 preflight/torch；v2 增量 ~41ms
off has v2: False | off keys: 19 on keys: 19
v2 ok/mode/schema: True shadow 1
v2 decision: implement execution: agent
v2 exec blocked: ['executor.upstream.missing.route_decision', 'executor.upstream.missing.plan']
v2 prompt lines: 57 | v2 block bytes: 859
old fields byte-identical (off vs on-minus-v2): True
v2 appended at tail (append-only): True
```

stderr 有上游既有 `[purpose] ...` 告警（off/on 都有；stdout 仍只有一行 JSON）。

## 8. **待 regen：next_json char 快照（本轮故意未做）**

- 原因：**attempt-66 正在跑（GPU 被占用）**，静默窗口不可得；本轮全程未跑 GPU/真臂，char 快照不重生成。
- 会变化的快照（4 条，均为新增 `v2` 键，属**有意变更**）：
  `Plugins/ops/tests/fixtures/char_snapshots/{history_moe,op-moe-layer-l1,op-flash-mla,op-silu-mul}__next_json.txt`
- 安静窗口操作（最终 main 工作树，不在灰分支做）：
  ```sh
  OPS_CHAR_REGEN=1 python3 -m pytest Plugins/ops/tests/test_characterization.py -q
  git diff Plugins/ops/tests/fixtures/char_snapshots/   # 逐条 review：只许 4 条 next_json 多出 "v2" 键
  ```
  其余 21 条必须逐字节不变；快照单独 commit 并写明「W1 有意附加 v2 块」。
- 观察口径：regen 前 char 测试在该分支会有 4 条 expected-fail（不是回归）。

## 9. 与 W2 的接口 / 后续

- 唯一入口 `v2_shadow.next_block(card) -> (block|None, warning)`；W2 若要 `prompt` 档输出，把 `"prompt"` 从 `FUTURE_MODES` 移到 `OUTPUT_MODES` 即可。
- `OPS_V2=next` 的「decision 权威化 + legacy 旧值」在 W2 的 `loop_views`/`wire.py` 做，本轨只保证 `mode` 透传。
- 若 W4 的 `next` 墙钟门（≤+20%）告警：按 V2-WIRING-PLAN 上 `pipeline/wire.py` 的 5s 缓存（本轨未引入，避免新增文件超 scope）。
- 回滚：revert 本分支 commit；运行时最低档 `OPS_V2=off`。

## 10. 分支 / commit

- 分支：`wip/w1-next-v2`（base main `ea3d60f`）
- commit：见分支 tip（`git log --oneline -1 wip/w1-next-v2`）；**未推 main**
- 改动：`Plugins/ops/engine/v2_shadow.py`（新增）、`Plugins/ops/engine/loop_views.py`（+28 行：新增 `_next_v2_block` + JSON 分支接线）、
  `Plugins/ops/tests/test_v2_next_shadow.py`（新增 30 条）、本文件
