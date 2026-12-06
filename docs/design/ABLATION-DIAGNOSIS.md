# 归因消融（ablation / attribution）为什么没起作用

> ABLATION-DIAG 轨诊断报告 · 2026-12-07 · base `main@1f45005` · 分支 `wip/ablation-diag`
>
> 结论先行：**消融在这套引擎里不是「没被用」，而是「用了也拿不到东西」。**
> 冠军链会在 ⑥ 无条件派发一条 `rc=2` 的墓碑命令，落盘目录永远为空，
> 而唯一的消费方连现存记录都读不懂。修完这三环之后消融才**第一次**具备可用性；
> 但即便如此，它对「越过 champion」这个主目标的价值仍然有限（见 §6，诚实结论）。

---

## 1. 事实澄清（先把题面里的前提校正掉）

| 题面说法 | 实测 | 证据 |
|---|---|---|
| attempt-66/68/69/71 transcripts | **attempt-71 不存在**；实际存在的末位是 attempt-70（attempt-66/67/68/69/70） | `ls -d /workspace/claude-session/runs/arm-C/moe-layer-l1-opt/attempt-*` → 到 70 |
| ablate 调用次数「几乎没被用过」 | **0 次**（四份 transcript 全部零调用） | §2.1 |
| `engine/ablate.py`、`engine/attribution.py` 已删 | ✅ 已删；但 `engine/ablate.py` **保留了 CLI 形状 + rc=2 墓碑**，而 `plan_ablate` 仍在派发它 | `loop.py:7110 _retired_ablate`、`plan/plans.py:993` |
| 只剩 `scripts/tools/ablate.py` | ✅ 但它**单独跑是好的**（`--help` rc=0、`--selftest` 8/8 PASS、真卡能出报告） | §2.3 |

> 另一条题面没提、但更致命的：`scripts/attribution.py` 与 `inspiration` 层的
> `instrument/prompts/task/attribution.txt` 是**另一套语义**（按 stage 切时间片做归因），
> 与 `ablate` 的「冠军 top-2 改动消融」不是同一件事。两者混在一个名字下，
> 也是 agent 不知道「该用哪个」的原因之一。

---

## 2. 实测：到底有没有被调用

### 2.1 四份 transcript 的 ablate 工具调用次数 = 0

扫描器按 `tool_use.name` 精确匹配 `ablate|attribution|opt_matrix|selfdev`，
并对 Bash 入参做同样的正则匹配：

| transcript | 行数 | 工具调用总数 | 消融类工具调用 | ablate 相关 Bash |
|---|---|---|---|---|
| attempt-66 | 682 | 90 | **0** | 0 |
| attempt-68 | 507 | 76 | **0** | 0 |
| attempt-69 | 360 | 42 | **0** | 0 |
| attempt-70 | 1595 | 178 | **0** | 0 |

关于原始字符串计数（题面可能由此误判）：
- `attribution` 在 attempt-66 里出现 402 次，但**全部**来自
  `"attributionSkill":"ops:op-moe-layer-l1"` 这类会话元数据 +
  Claude Code 的 git commit 署名系统提示 —— **与消融无关**。
- `ablate` 出现 13 次，全部是 **CLAUDE.md 工具表第 8 行**
  （`| 8 | 消融：哪个改动真有效 | mcp__ops-toolbox__ablate_help |`）
  以及 loop.py `--help` 的子命令列表 —— **都是「被展示」，不是「被调用」**。

> 一句话：agent 看见了这个工具，四次会话里一次都没调。

### 2.2 `next` 从不派发消融？—— 不，它**确实**会派发

这是本次诊断最重要的反转。`plan/plans.py:966 plan_ablate` 在
`_PLAN_STEPS` 里位于冠军链 ⑥（`decisions.py:64`），触发条件清晰：
冠军已定、`runs/ablate/` 没有可测记录、`methods:` 段 ≥2 条。

用最小合成卡（冠军已 ACCEPTED、methods 2 条、无 runs/ablate）实测：

```
next.task_type = ablate
next.cmd       = python3 -I Plugins/ops/engine/loop.py -C <card> ablate --champion ref-heavy --json
why            = 冠军 'ref-heavy' 已定（0.9000 ms，ACCEPTED），但还没有归因（runs/ablate 为空）
```

**但真臂里它从没到过 ⑥** —— 四次 attempt 分别卡在更上游：

| attempt | 真实 `next.task_type` | 为什么没到 ⑥ |
|---|---|---|
| 66 | `deliver` | 冠军判定是 `ACCEPTED_NUMERICS_PENDING_E2E`，卡上没声明 `contract.yaml: e2e:` → 转正链先断 |
| 68 | `fix` | 候选预检 2 个问题 |
| 69 | `fix` | 同 66（缺 e2e 声明） |
| 70 | `deliver` | 同 66 |

转录里的 `下一步：` 行分布（共 10 条）：implement ×5、report ×3、fix ×2，
**ablate ×0**。所以：「路由不派发」这个假设在**真臂**里成立，
但原因不是 `plan_ablate` 不存在，而是**冠军链上游先断了**（缺 e2e 门声明）。

### 2.3 `scripts/tools/ablate.py` 本身可用 —— 单独测是好的

```
$ python3 -I scripts/tools/ablate.py --help          → rc=0
$ python3 -I scripts/tools/ablate.py --selftest      → 8/8 PASS（正向1+反向6+边界1）
$ 对真实 op-moe-layer-l1 卡（read-only）
    基准 impl-a  0.34680 ms / 冠军 impl-kpack 0.15968 ms / 收益 +53.96%
    status no_significant_attribution（冠军不可 claim：baseline 漂移 9.0%）
    rc=1  ← 判据失败，不是崩溃
```

结论：**工具没坏**。坏的是它前后的两环（派发 → 落盘 → 消费）。

---

## 3. 逐条归因判定（题面 a–e）

| # | 假设 | 判定 | 证据 |
|---|---|---|---|
| **a** | 没暴露给 agent | **部分成立（暴露成功，契约错）** | MCP `ablate_help` 已注册、CLAUDE.md 表里有它、四份 transcript 的 tool schema 里都有它。但 `spec` 参数是**必填**（缺则只返回帮助），且 docstring 说 spec 是「要消融的那一项，如 `--spec tile`」—— 而 `ablate.py --spec` 要的是**YAML 文件路径**。实测 `ablate_help(card, spec="tile")` → `ablate: 读不到/解析不了 spec: 'tile'` rc=2。**agent 照文档做必失败。** |
| **b** | 暴露了但 `when` 不清 | **成立（次要）** | `when = "我已经有冠军，但还没弄清收益到底是哪一步带来的"` 本身清楚；但 `prompt = "消融归因：收益来自哪一步（缺 spec 时如实报缺）"` 把「缺 spec」写成了正常状态，等于告诉 agent「这个工具大概跑不了」。加上 a 的实际报错，agent 形成「这工具是坏的」印象。 |
| **c** | 路由不派发 | **真臂成立，引擎不成立** | 引擎有 `plan_ablate` 且合成卡实测会派发；真臂四次都卡在上游（缺 `e2e:` 声明 → `fix`/`deliver`），从没走到 ⑥。**这是「路由被上游饿死」，不是「没有路由」。** |
| **d** | 跑了但结果不反馈 | **成立（最严重，且是硬 bug）** | 消费方 `selfdev.derive_ablation_evidence` 要求 `runs/ablate` 记录里 changes 带 `attribution_ms` + `contributed`。仓库里**唯二**真实存在的 ablate 记录（op-silu-mul / op-flash-mla，均 2026-12-05）实测派生结果为 `None` —— **反馈 100% 断裂**。记录写了没人读得懂。 |
| **e** | 实现本身不可用 | **成立（最致命）** | `loop.py ablate` 是 `_retired_ablate`：打印「ablate 能力已下线」并 **rc=2**。而 `next` 派发的正是这条命令。实测：`next` 说 ablate → 照抄执行 → rc=2 → `runs/ablate/` 不增长 → 下一轮 `next` **还是** ablate。三轮循环验证：`task_type` 恒为 ablate，`runs/ablate` 文件数恒为 0。**冠军链永久死循环。** |

### 3.1 根因排序（按对「消融不起作用」的贡献）

1. **e — 派发的是墓碑**：`loop.py ablate` rc=2，`plan_ablate` 却照派。这是死锁，
   任何守规矩的 agent 在 ⑥ 都会空转一轮然后跳过。**直接消除「用了没用」。**
2. **d — 反馈字段不兼容**：即使记录存在，消费方也读不出 `method_id`/`verdict`。
   现存两条真实记录双双返回 `None`。**直接消除「用了也不影响决策」。**
3. **a+b — 暴露契约自相矛盾**：spec 必填 + 文档把「改动名」写成 spec，
   而真实 API 要 YAML 路径。**直接消除「想用也用不对」。**
4. **c — 上游先断**：缺 `contract.yaml: e2e:` 让冠军永远停在
   `ACCEPTED_NUMERICS_PENDING_E2E`，冠军链根本进不到 ⑥。
   **这是消融「没被触发」的表面原因，但即使修好也不会让消融产生价值**（见 §6）。

---

## 4. 落地方案（≤3 条，按性价比排序；本次已落地前 2 条）

### ✅ 方案 1（已落地）：把 `loop.py ablate` 从墓碑恢复成真编排

| 项 | 内容 |
|---|---|
| 改什么 | 新增 `Plugins/ops/engine/ablate.py`（817 行，从 `f8f0f051^` 恢复 + 修补）；`Plugins/ops/engine/loop.py:7110` 的 `_retired_ablate` 改为转发 `_engine("ablate").cmd_ablate(a)` |
| 怎么改 | 恢复的模块**只编排不判定**：挑 top-2 改动 → 生成 spec → 子进程调 `scripts/tools/ablate.py`（唯一判据）→ 缺件记 `None`（不记 0）→ `append_ablate()` 落 `runs/ablate/<date>.jsonl`。修补了 3 个 bug：① `_repo_root` 在临时卡上解析错（`scripts/tools/ablate.py` 找不到 → 永远 `ablate_error`）② `_baseline_tag` 会写出账本里不存在的 baseline（`SpecError`）③ `cmd_ablate` 依赖已删除的 `selfdev.json_flag/emit_contract`，改为复用 `__main__._json_line` |
| 预期效果 | `next` 派发的 ablate 命令 rc=0、真落记录、`ablate_state` 判定 `done` 后**链会前进**（实测：第二轮 `task_type` 从 ablate → implement） |
| 风险 | 低。纯旁路：只在 `ablate` 子命令被调用时生效；判据仍单源（`scripts/tools/ablate.py`）；缺件不编数。**唯一真实风险是它会让冠军链从「卡死」变成「推进」**，从而暴露下游更多既有问题（例如全 `all_missing` 时会转成「先造消融件」的 implement 任务）—— 这是正确行为，但会消耗 agent 预算。用 `--limit` 硬上限 2 控制成本。 |

### ✅ 方案 2（已落地）：修 MCP 暴露契约 —— `ablate_help` 不给参数也真跑

| 项 | 内容 |
|---|---|
| 改什么 | `scripts/mcp_toolbox_server.py` 的 `ablate_help`：去掉 `spec` 必填，改成 `changes` 可选；新增 `_ablate_champion()` 从 `loop.py status --json` 的 `best`/`knowledge` 自动认冠军 |
| 怎么改 | 默认路径 = 自动认冠军 → 直接调 `loop.py ... ablate --champion <tag>` → **返回真归因结果**（不是用法说明）。`changes` 给了就透传 `--changes`。认不出冠军时明确说「先去测冠军」，不再说「你缺 spec」 |
| 预期效果 | 实测三张真卡零参数调用都返回真结果：op-silu-mul（2 项可测，`fusion.single_pass` +0.09696 ms）、op-flash-mla（1 可测 1 缺件，如实 `None`）、op-moe-layer-l1（2 项全缺件 → `all_missing` + 明确下一步） |
| 风险 | 低。冠军发现走 `status --json` 单一真源，不复制算法。潜在风险：`status --json` 在极不完整的卡上可能拿不到 `best`（此时退回 knowledge，再退回明确报错）。 |

### ⏸ 方案 3（设计完成，**未落地** —— 建议下一轮做）：把 `all_missing` 变成「自动造消融件」的闭环

| 项 | 内容 |
|---|---|
| 改什么 | `Plugins/ops/engine/plan/plans.py:542 plan_implement(phase="champion_ablate")` |
| 怎么改 | 现在它只**文字建议**「把 `<冠军>-no-<方法>` 各实现一个变体并登记进 `_common.VARIANTS`」，然后等 agent 自己动手。改成：读 `methods:` 段，若卡里已有对应实现骨架（`kernels/` 或 `baseline_history.yaml` 里能找到方法痕迹），生成**具体的变体注册 patch**（YAML/源码片段）直接写进 `candidates.yaml` 的 `candidates:` 段，让下一轮 `next` 直接派 `run <champion>-no-<method>` |
| 预期效果 | 消除「知道要做消融件但没人做」这一步。当前 `all_missing` → implement 的转换是**纯文字**，agent 仍然要自己发明怎么造消融件（真臂里多次没做） |
| 风险 | 中。自动改卡是写操作，必须 fail-closed（找不到方法痕迹就不生成）、必须可回退（只 append 到 `candidates:`，不改 `methods:`）。**建议先只在 `purpose: calibration` 的卡上开。** |

---

## 5. 真臂验证设计（可量化判据）

**目标**：用一次 attempt 证明「消融起作用了」，而不是「消融被调用了」。

### 5.1 前置条件（不满足就别开臂，否则测的是别的断点）

1. 目标卡必须**已声明 `contract.yaml: e2e:`**（否则冠军永远 `PENDING_E2E`，
   冠军链进不到 ⑥ —— 66/69/70 就是这么失败的）。
2. 卡必须有 ≥2 条 `methods:`（`plan_ablate` 的硬前提）。
3. 开臂前记录基线：`ls <卡>/runs/ablate/ | wc -l`（记 `N0`）。

### 5.2 一次 attempt 内必须观测到的 4 个事件（全部可从产物核验）

| # | 判据 | 怎么核验 | 通过线 |
|---|---|---|---|
| **V1** | `next` 派发过 ablate | transcript 里出现 `task_type: "ablate"`（或 `下一步：消融`） | ≥1 次 |
| **V2** | ablate **命令真跑通** | transcript 里该命令的 `tool_result` 的 rc == 0（不是 2、不是超时） | rc==0 |
| **V3** | `runs/ablate/` 增长 | `ls <卡>/runs/ablate/*.jsonl \| wc -l` 从 `N0` 增长 | 新增 ≥1 条 |
| **V4** | 记录**被消费** | 落盘记录里 `measurable_n > 0` **且** `selfdev.derive_ablation_evidence(card, champion)` 返回非 `None` | method_id 非空 |

> V1–V3 只证明「工具能用」；**V4 才是「归因起作用」的判据**。
> 如果 V4 失败（必然 `all_missing`），说明卡上根本没有消融件 ——
> 此时应该判「**验证未达成，且暴露了方案 3 的必要性**」，而不是判通过。

### 5.3 「结果影响了下一轮决策」的量化判据（V5，最有价值）

要证明归因**真的改变了行为**，需要跨轮对照：

| 观测点 | 期望 |
|---|---|
| 归因结果 `contributed=true` 的 method | 该 method 出现在下一轮 `next` 的 `required_actions` 或候选 `next_variant` 里 |
| 归因结果 `contributed=false` 的 method | 该 method 对应方向**不再被派发新候选**（或 `next` 明确说明为什么仍要试） |
| 反向对照 | 把 `runs/ablate/` 清空重跑同一段决策，`next` 输出**必须不同**（证明归因是真输入，不是装饰） |

**成本上界**：一次 attempt 的 ablate 最多跑 2 项（`TOP_N=2` 硬上限），
每项只读已有账本、不跑 bench → 额外 GPU 成本 ≈ 0，只消耗 agent 的决策时间。

### 5.4 建议的真臂配置

```
臂：C（带 skills）
卡：op-silu-mul（该卡已有 2 条真实 ablate 记录 + 2 个 methods，最容易达成 V1–V4）
前置：contract.yaml 里 e2e: 已声明
对比臂：同一卡跑一次把 runs/ablate/ 清空的会话，验证 §5.3 的反向对照
预算：不用加；ablate 是纯读
```

---

## 6. 诚实结论：消融在本任务形态下价值有限

**先说「为什么修」**：不修会**死锁**——`next` 会永久派发一条 rc=2 的命令。
这是纯粹的工程 bug，与「消融有没有用」无关，必须修。已修。

**再说「修好了能带来什么」**：

1. **消融回答的是「已赢的东西里哪一项在起作用」，不是「下一步该做什么」。**
   本次真臂的核心困境是**赢不了 champion**（attempt-66/68/69/70 全部
   `未产出超越 champion 的实现`，`bench_std.json` 一个都没生成）。
   消融在「还没有冠军 → 没有可归因对象」时**结构性不适用**。
   `preflight_ablate` 甚至会直接拒绝（「冠军 tag 没有 run 记录」）。

2. **本卡的收益来源本来就只有一个维度。** op-moe-layer-l1 的 `methods:` 只有
   2 条（`memory.coalesced_access` / `latency.waitcnt_pipeline`），而真实收益
   来自 `impl-kpack` 的 k-pack 布局（一个大的结构性改动）。
   把「2 个正交小改动」做消融，能得出的结论无非「两个都有一点」——
   对「下一步该换结构还是换库」没有指导力。**这正是它价值有限的核心原因。**

3. **消融的成本不在 GPU，而在 agent 的推理预算。** 造消融件（每项一个
   `-no-<method>` 变体并跑账）是真成本；而真臂的预算大头已经被
   「先突破 champion」吃掉了。**在没赢之前做消融是错位的优先级。**

**所以本报告的建议是**：
- **保留并修好**（已做）——因为不修是死锁，且修好后它是「赢了的那些轮」的必要
  收尾动作（否则说不清收益来源，也就无法沉淀成可复用知识）。
- **但不要把它当成提升手段**。真正提升靠的是 §4 方案 3（把分析变成候选）和
  更上游的 e2e 声明问题（`fix`/`deliver` 卡住四次 attempt 的元凶）。
- **不建议为了「让消融被调用」而降低它的触发门槛。** 按 `has_champion` 触发是对的；
  强行在无冠军时派发只会多一轮空转。

---

## 7. 本次落地清单（分支 `wip/ablation-diag`）

| 文件 | 变更 | 说明 |
|---|---|---|
| `Plugins/ops/engine/ablate.py` | **新增 817 行** | 冠军 top-2 消融编排层（只编排不判定），恢复自 `f8f0f051^` 并修 3 个 bug |
| `Plugins/ops/engine/loop.py` | +15/−3 | `_retired_ablate` → 真转发 |
| `scripts/mcp_toolbox_server.py` | +21/−6 | `ablate_help` 自动认冠军 + 不给参数也真跑 |
| `Plugins/ops/tests/test_ablation_diag.py` | **新增 239 行 / 8 用例** | 覆盖路由（派发命令非墓碑 / 落记录后能前进）、反馈（selfdev 能派生 / 缺件记 None）、暴露（签名 / 冠军自检 / 兜底 / 无冠军文案） |
| `scripts/gen_code_map.py` + `docs/CODE_MAP.md` | +1 行 / 重新生成 | 新模块必须登记进代码地图（`test_code_map` 会红） |

### 测试结果

| 项 | 结果 |
|---|---|
| 新增用例 | **8 passed** |
| 全量默认套件 | `504 passed, 1 failed` —— 那 1 个是 `test_gates.py::test_gate_s1_scenarios`，**改动前就红**（基线同样是 1 failed/496 passed） |
| char 快照 | 改动前后**都是 5 failed / 21 passed** —— 与本次改动无关（快照漂移源于真卡状态变化） |
| 0 回退 | 只新增文件 + 旁路转发；未改动任何判据、未改卡数据、未改 `runs/` 排除逻辑 |

### 未做 / 已知限制

- **未跑真臂**（按任务约束）。§5 是可执行的验证设计，但 V4 在当前卡上
  **大概率会失败**（op-moe-layer-l1 的 2 个 methods 都没有消融件）——
  这本身就是「该先做方案 3」的证据。
- **未落地方案 3**（自动造消融件）。它需要写卡，风险中，建议单独一轮。
- `scripts/attribution.py`（按 stage 切时间片的另一套归因）**未纳入本报告**——
  它与 `ablate` 同名不同义，建议后续在工具清单里改名区分（例如
  `attribution_timeline`），否则 agent 会继续在两者之间混淆。
