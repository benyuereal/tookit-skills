# W2-NOTES：stage_prompt 接入 v2 render_prompt（shadow 附加段）

- 任务：task-100（W2 轨）
- 分支：`wip/w2-prompt`（base = main `5190cf6`，含 opt-playbook；**不推 main**）
- 日期：2026-12-06
- 开关：`OPS_V2=prompt`（默认 off；灰度值来自 `docs/design/V2-WIRING-PLAN.md` W2）
- 回滚：不设该 env 即回到 v1（零代码回滚）；或 revert 本分支 commit

## 1. 做了什么

`Plugins/ops/engine/stage_prompt.py`（唯一运行时改动，+83/-2 行）：

1. `render_stage_block()` 的 v1 渲染逻辑**逐字节保留**：先算出旧的 `block`，随后
   `if not _v2_enabled(): return block` —— 默认路径连 v2 栈都不 import。
2. 仅当 `OPS_V2` 去空白/小写后**恰好等于** `prompt` 时，在旧模板之后追加：
   - `\n\n` 分隔 + 一行抬头 `## v2 prompt（shadow：OPS_V2=prompt；旧模板为主内容，异常自动降级）`
   - `shadow.build_blackboard(card, plan=plan)` → `compose.plan_next(bb)` 的整轮
     `prompt`（`pipeline.render.render_prompt` 产物，≤100 行；即包含 instrument、
     upstream 缺口 rule_id、工具、gate、命令、重试提示）。
3. **降级链**：缺 `pipeline/` 包 / 缺 prompt 模板 / Blackboard 非法 / 渲染异常
   → `_render_v2_segment` 捕获一切异常返回 `""` → 原样返回旧 `block`。
   不抛、不 print、不写盘、不改 rc（本函数只有 str 返回值，没有 rc 出口）。
4. 行数上限双保险：取 `compose.MAX_PROMPT_LINES`（=render 的 100）与
   `_V2_MAX_LINES` 的较小者；超限只裁追加段尾部并留「已截断」标记，绝不动旧模板。

`Plugins/ops/tests/test_stage_prompt_v2.py`（新，17 条）：
默认逐字节 golden / 非 prompt 取值不追加 / 默认不碰 v2 栈 / 显式开启追加
（含 instrument·上游缺口 rule_id·工具·gate·命令断言）/ 行数 ≤100 / 预算同源 /
`FileNotFoundError`·任意异常·`render_prompt` 缺失·空 prompt 四条降级 / 超长裁剪。

未改：loop/nextstep/persist/hooks、char 快照、卡数据、`max_lines` 旧语义。

## 2. 默认不变验证（核心验收）

### 2.1 真实卡 `loop.py status` 逐字节比对（op-moe-layer-l1）

同一条命令，分别在**改前（git checkout 原文件）**与改后运行：

```sh
cd /workspace/w2
PYTHONPATH=/workspace/w2/Plugins/ops \
  python3 -I Plugins/ops/engine/loop.py -C Plugins/ops/skills/op-moe-layer-l1 status
# 改前: rc=0, 86 行  -> /tmp/status_old.txt
# 改后: rc=0, 86 行  -> /tmp/status_new.txt
cmp /tmp/status_old.txt /tmp/status_new.txt   # => 无输出（BYTE_IDENTICAL）
```

### 2.2 char 快照（默认 shadow ⇒ 0 diff）

`python3 -m pytest Plugins/ops/tests/test_characterization.py -q`
→ **27 passed / 2 failed**（146.98s）。

2 条红**与本次改动无关**，实测在**未改动的 pristine main 文件**上同样红：

```
FAILED ...::test_snapshot[history_moe__status_json]
FAILED ...::test_snapshot[op-moe-layer-l1__status_json]
```

diff 只有 `knowledge/brief.md` 行数 `约 172 行` vs `约 178 行`（快照待 W0 统一
regen 的已知基线问题；`V2-WIRING-PLAN.md` §3 W0 已列为待重生成）。3 张卡的
`status_plain`（含 stage 模板块）全部 passed。

## 3. 显式开启验证（真实卡 `status`，`OPS_V2=prompt`）

```
base:            rc=0, 86 行
OPS_V2=prompt:   rc=0, 145 行
插入位置:        base 第 50 行后（旧 stage 模板块 `</next>` 之后、工具段之前）
前缀:            base[:50] == v2[:50]                     ✅
后缀:            base[50:] == v2[50+59:]                   ✅（工具/收尾段不变）
追加段:          59 行 ≤ 100                               ✅
段首:            ## v2 prompt（shadow：OPS_V2=prompt；…）
内容:            # 算子优化执行 prompt（task=implement · phase=implement · prompt_key=has_champion）
                 ## 3. 本步任务：implement（instrument：objective/steps/acceptance/output_contract）
                 ## 4. 任务卡：上游 route_decision ❌ / plan ❌ + rule_id=upstream.*.missing
                 工具（required）：derive_hip_plan, isa_probe；optional：ablate
                 gate：s4_implement_gate（hook：_tool_gate, _perf_evidence_gate）
                 命令：写 impl/注册 variant → …；重试：可重试；retry_max=2…
stderr:          与默认一致（940 B，无新增打印）            ✅
墙钟:            base 28.94s / v2 27.40s（噪声内；status 本身被 plan_next ~13s 主导）
```

## 4. 测试结果（容器内）

```sh
# 新增
python3 -m pytest Plugins/ops/tests/test_stage_prompt_v2.py -q            # 17 passed (0.24s)
# 相关回归（stage_prompt/compose/blackboard/render/constants）
python3 -m pytest Plugins/ops/tests/test_stage_prompt_v2.py \
  Plugins/ops/tests/test_constants_single_source.py \
  Plugins/ops/tests/test_compose.py \
  Plugins/ops/tests/test_blackboard_render.py \
  Plugins/ops/tests/test_render_task_card.py -q                           # 183 passed (22.67s)
# char
python3 -m pytest Plugins/ops/tests/test_characterization.py -q           # 27P/2F（2F 为既有基线，见 §2.2）
```

## 5. 已知边界 / 风险

1. **追加的是整轮 prompt（100 行预算内）**，含全局硬规则与状态模板的重复信息。
   若 W2 灰度期嫌长，可改为只追任务卡段（`render_task_card`，≤40 行）——
   改动点只有 `_render_v2_segment` 里取 `result.prompt` 一行，语义不变。
2. **`status` 墙钟**：v2 段在拿到 `plan` 后还要 `build_blackboard`+`compose`
   （真实卡实测 +0.1~0.2s；不含 plan_next 本身）。未加缓存；W1 的 wire.py
   若落地可直接复用其 5s 缓存。
3. **v2 task 与旧 plan 可能不同**（影子层按 Blackboard 重算 decision）：
   真实卡实测旧 plan=`implement`、v2 prompt_key=`has_champion`/`task=implement`
   一致；合成卡会出现 `task=analyze` 差异 —— 这正是 W1→W4 要收集的 diff，
   本段只追加、不改旧结论，因此不构成行为变更。
4. `render_stage_block` 模板缺失时返回 `""`（旧语义），此时**不追加** v2 段
   —— 与「缺文件降级旧输出」一致。
5. 未跑 GPU/真臂；attempt-66 不受影响（本改动默认关闭，且仅 status 展示路径）。

## 6. 交付

- 分支：`wip/w2-prompt`（base main `5190cf6`；**不推 main**）
- 文件：
  - `Plugins/ops/engine/stage_prompt.py`（+83/-2 行）
  - `Plugins/ops/tests/test_stage_prompt_v2.py`（新，17 条）
  - `updates/handoff/W2-NOTES.md`（本文件）
- commit / push：见最终回复与 `git log`。
