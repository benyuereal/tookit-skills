# FRAMEWORK-ABSORB 报告

> 任务：task-135（FRAMEWORK-ABSORB 轨）。分支 `wip/framework-absorb`，base main `1f45005`。
> 日期：2026-12-07。执行者：fwabsorb（子代理）。
> 详细对照表与「不吸收」清单见 [`docs/design/FRAMEWORK-GAP.md`](../docs/design/FRAMEWORK-GAP.md)。

---

## 0. 一句话

精读参考仓后确认：**我们不缺工具，缺的是归因链的最后一公里。**
真臂 attempt-66/68/69/70/71 里 `ablate` **一次都没被真正调用**，
根因是两条独立断链（命令恒失败 + 测了也不进决策），已**修复**并接线；
其余对照组明确列出 10 项「不吸收」及理由。

---

## 1. 精读结论（`cuda-optimized-skill` @ `5e4d1a7`）

对方**不是一个框架，是一套「把优化写成可验证实验」的工作流 + 三张表**：

- **三张表**（真正值钱）：`method_registry` 75+31 条、ISA 签名 66+31 条、
  `metric_registry` 15 条，每条带 `trigger_metric / trigger_direction /
  required_features / not_applicable`。**这两张我们已经抄过并带 provenance**
  （`Plugins/ops/references/method_registry.json`、
  `references/isa_signatures/dcu_isa_signatures.json` 2.1-merged，记了
  `source_commit: 5e4d1a7` 与逐文件 sha256）。
- **测量物身份绑定**（`experiment-artifacts.md:11-24` + `sass_check.py:291-301`）：
  bench JSON 必须回传 `source_sha256`，ISA 证据必须绑定「量过的那份产物」。
  我们的五元组（`engine/caliber.py`）比它强，但 ISA↔产物是**可选**字段，不是硬门。
- **重复测量硬门**（`experiment.py:70-100`）：≥5 真实样本 / CV≤10% /
  `average_ms` 与样本均值对齐。我们的 **3×MAD 比 CV 更稳**，但缺
  **样本级可审计**（只落 median/mad，事后看不出双峰）。
- **它没有的东西**（我们已领先）：卡（跨 run 沉淀）、知识/证据分离、
  自动搜索（`design_space` 486 组合枚举）、真臂 telemetry（`design_metrics.py`）。

对照表 18 项：**5 项我们已抄/领先、3 项判据层更强、2 项 P0 缺口、3 项 P1、3 项 P2，
其余 10 项明确不吸收**。

**clone 限制**：容器内 `git clone --depth 1 https://github.com/...` 失败
（`GnuTLS recv error (-110): TLS connection non-properly terminated`；
重试与 `GIT_HTTP_VERSION=HTTP/1.1` 均无效）。改用容器内**已有的完整 clone**
`/tmp/cuda-opt-skill`（同 remote、`5e4d1a7`、5.2MB、135 文件），复制为
`/tmp/ref-cuda-opt-skill` 后逐文件精读。仓内容与 GitHub HEAD 的差异**未核验**。

---

## 2. 归因消融为什么一直没作用（专项分析）

### 2.1 实测事实（不是推断）

| 证据 | 方法 | 结果 |
|---|---|---|
| 真臂日志里有没有调用 ablate | 扫 `/workspace/claude-session/logs/armC-att*.log` 正则 `loop.py.*\b(ablate\|paired)\b` | **attempt-22~71 全部 0 次** |
| 有没有产出归因记录 | 扫 `runs/arm-*/*/attempt-*/**/runs/ablate/*.jsonl` | 有 100 个文件，但 attempt-66~70 的 op-silu-mul/flash-mla 文件 **mtime 全是 `2026-12-05 12:50:46`**（镜像继承），**本轮 0 条新增** |
| 归因结果长什么样 | 读 attempt-70 的 `runs/ablate/20261205.jsonl` | `status=partial/all_missing`、`measurable_n=0/1`、`script_status=no_significant_attribution`、**每项 `claimable=False`** |
| 方法级状态 | `selfdev.derive_ablation_evidence` | 有可测记录时能派生 `effective`，但 `claimable=False` 时 `candidate_state` 仍 `unverified_methods` |
| 命令本身 | `loop.py -C <卡> ablate --champion impl-a --json` | **rc=2**：`ablate 能力已下线（engine/ablate.py 删除）` |
| `next` 会不会派发 | `loop.py -C <fixture> next --json`（冠军已定、`runs/ablate` 空） | `task_type=ablate`，`cmd=... loop.py ... ablate --champion v-impl --json` |

### 2.2 两条断链（根因）

**断链 A · 命令恒失败。** `f8f0f051`（2026-12-06，「删除 dead 模块批 A」）把
`engine/ablate.py`（781 行）与 `engine/paired.py`（482 行）整删，CLI 改成
`_retired_ablate` → `return 2`。但调度链**全都还在指着它**：

- `engine/plan/decisions.py::_PLAN_STEPS` 里 `plan_ablate` 必然被走到；
- `engine/plan/tasks.py::ablate_state` 读 `runs/ablate/*.jsonl` 判 `done`；
- `plan_plans.py::plan_ablate/champion_ablate` 据它派发 `implement`；
- `engine/selfdev.py::derive_ablation_evidence → candidate_state` 靠它推进方法状态；
- `engine/ctx.py` 的 ABLATING 阶段、`prompts/tasks/ablate.md`、
  `tools/registry.py::ablate`、`tasks/ablate/task.py` 的 command 串。

**结论**：`next` 给出的是一条**保证失败**的命令。agent 再听话也不可能产生归因 ——
**"归因没被用"的第一因是它跑不通**，不是 agent 不主动。

**断链 B · 测了也不进决策。** `ablate_state` 的 done 判据是
`measurable_n > 0`（2026-12-03 的死锁6 修复只走到这一步）。但
**"测到数" ≠ "有可 claim 的归因"**：attempt-70 的 op-silu-mul
`measurable_n=2`、两项 `claimable` 全 False（`script_status=no_significant_attribution`，
原因跨 `event_isolated`/`event_batched` 与 baseline 漂移）。
旧判据回 `done=True` ⇒ next 认为归因完成、直接跳 promote/claim，
而 `candidate_state` 永远停在 `unverified_methods`。
**引擎把"测了"读成"归因成立"** —— 这是「归因结果没有反馈到决策」的第二因。

### 2.3 为什么 agent 不走（逐条排除）

| 假设 | 判定 | 证据 |
|---|---|---|
| 工具没暴露？ | **不是**（暴露了，但跑不通） | `tools/registry.py:280-292` 有 `ablate` spec、`mcp_name="ablate_help"`；`toolbox --all` 会列；`next` 会派发 |
| 太复杂？ | **部分**：`scripts/tools/ablate.py` 要手写 `--spec`（`baseline`+`champion`+每项 `derived_from`/`numerically_valid`） | attempt-70 的 `runs/ablate` 记录是旧编排（`engine/ablate.py` 删前）写的，字段齐；删后没人能生成 spec |
| 结果无反馈到决策？ | **是，且是第二因** | 见 §2.2 断链 B |

### 2.4 让消融归因真正可用（3 条，按性价比）——**全部已落地**

| # | 方案 | 解决 | 状态 |
|---|---|---|---|
| 1 | **恢复 `engine/ablate.py` 编排层**（判据仍只有 `scripts/tools/ablate.py` 一份）：找记录 → 生成 spec → 调判据 → 合并缺件 → 落 `runs/ablate/`；`loop.py ablate` 接回；加 `--write-spec` 通道 | 断链 A | **已落地** |
| 2 | **`ablate_state` 判据提到 `claimable≥1`** + `plan_implement("champion_ablate")` 新增 `not_claimable` 出口（派发「对齐口径重测」+ 三条 manual_steps，而不是静默跳过） | 断链 B | **已落地** |
| 3 | （P1，未落地）`ablate` 的 spec 由 `next` **自动生成**（已实现 `--write-spec`，但还没接进 `plan` 的 command） | 复杂度 | **半落地**（通道在，接线是下一步） |

---

## 3. 吸收项（6 条）与「不吸收」（10 项）

完整表在 [`FRAMEWORK-GAP.md`](../docs/design/FRAMEWORK-GAP.md) §3/§4。摘要：

| # | 吸收项 | 优先级 | 状态 |
|---|---|---|---|
| 1 | 归因编排层（让 `next` 派发的命令跑得通） | **P0** | **已落地** |
| 2 | 「测了但不可 claim」变成可执行下一步 | **P0** | **已落地** |
| 3 | 样本级可审计（`samples_ms` 上行 + `bimodal_suspect`） | P1 | 未落地（方案已写） |
| 4 | 「什么时候必须去看」的触发器（`evidence.due` rule_id） | P1 | 未落地（方案已写） |
| 5 | 多 shape 冠军单一算法（接线 `geomean.py`） | P2 | 未落地（方案已写） |
| 6 | ISA 证据与「量过的产物」硬绑定（`OPS_ISA_STRICT`） | P2 | 未落地（方案已写） |

**不吸收（10 项，理由详见 GAP §4）**：
三轴 Δ + axis budget 硬校验 · near_peak 硬停 · 方法状态机四桶 ·
P1..P42 方法预算 schema · K 分支共享方法的 prose 约束 ·
`workload_model(dims)` 前置契约 · NVIDIA 专属（NCU/SASS/TMA/WGMMA/tcgen05）·
HCU-Knowledge/KernelWiki 查证路径（**无权限**）· 固定编排参数（4 分支/12h/多 Agent）·
汇编/代码对象恢复与二进制补丁。

---

## 4. 已落地项与证据

### 4.1 落地 1 —— `engine/ablate.py`（新增 752 行，编排层）

**文件**：`Plugins/ops/engine/ablate.py`（新）、`Plugins/ops/engine/loop.py`（改）。

**边界（刻意不做）**：
- **不复制判据**：`attribution = ms_ablated − ms_champion`、3×MAD 显著性、可 claim 口径、
  `share` 加总 [0.8,1.2] —— 全部只有 `scripts/tools/ablate.py` 一份。
  测试 `test_spec_never_copies_judgement` 断言 spec 条目键集合**恰好**是
  `{id, tag, derived_from, numerically_valid, share, delta_ms}`，没有 `significant/claimable`。
- **不补测**：缺消融件 → `attribution` 键**不出现**（不是 None、不是 0）。
- **不写 `runs/loop/`**：只写 `runs/ablate/`。
- **不改冠军实现**。

**接线**（`loop.py`）：
```python
"ablate": _cmd_ablate}          # 原 _retired_ablate
def _cmd_ablate(a):             # 转调 _engine("ablate").cmd_ablate(a)
```
parser 新增 `--write-spec`（只生成 spec，不调判据、不落账）。

**实测（fixture 卡，`/tmp/ablfix`）**：
```
$ loop.py -C /tmp/ablfix/card ablate --champion v-impl
冠军 v-impl  0.80000 ms（基线 ref-heavy）
改动        消融 tag             ablated  attribution  share  判定
m.one      v-impl-no-m.one       0.87500  +0.07500     0.500  contributed=True（ok）
m.two      v-impl-no-m.two       0.87500  +0.07500     0.500  contributed=True（ok）
status ok —— 全部改动都有可 claim 的归因（判据脚本 status=ok）
记录：/tmp/ablfix/card/runs/ablate/20261207.jsonl
```
```
$ loop.py -C /tmp/ablfix/card ablate --champion v-impl --json   # 缺件场景
{"ok": true, "action": "ablate", "status": "all_missing", "measurable_n": 0,
 "missing_n": 2, "missing_tags": ["v-impl-no-m.one", "v-impl-no-m.two"],
 "reason": "2 个改动全部没有消融件 ⇒ attribution 全为 None（unknown），不记 0、不算失败；..."}
```

**自检**：`python3 -I -c "...ablate.selftest()"` → `selftest PASS（4 项）`
（缺件记 None / spec 生成 / 全缺件 / 无冠军）。

### 4.2 落地 2 —— 不可 claim 的归因反馈到决策

**文件**：`Plugins/ops/engine/plan/tasks.py`（`ablate_state`）、
`Plugins/ops/engine/plan/plans.py`（`plan_implement("champion_ablate")`）。

**`ablate_state` 新判据**（三层，全部来自记录字段，本函数不重算判据）：
1. `changes[]` 里至少一项 `claimable is True`；
2. 老记录（无 `changes`）：退回 `measured_n>0` **且** `script_status=="ok"`；
3. 其余（含 `claimable` 全 False）一律 `done=False`，并给 `claimable_n` / `blocked_n`。

**实测（attempt-70 真实卡，只读）**：
```
op-silu-mul  改前 done=True  measurable=2  "已有 2 条可测消融记录"
             改后 done=False measurable=2  claimable=0
             "runs/ablate 有 2 条可测记录，但**没有一项可 claim**（判据脚本拒绝：
              跨口径/baseline 漂移/不显著）—— 归因还没成立"
op-flash-mla 改后 done=False claimable=0（同上）
fixture-ok   改后 done=True  claimable=1  "已有 1 条可 claim 的消融归因"   ← 不误伤
```

**`next` 出口**（fixture `/tmp/ablfix/nc2`，模拟「测到但不可 claim」）：
```
task_type=implement
why= 冠军 'v-impl' 已定（0.8000 ms，ACCEPTED），`ablate` 跑过、也测到了数，
     但**没有一项可 claim**（...）—— 归因还没成立，不能拿它当「哪个改动有效」的证据。
     重跑 ablate 只会得到同一结论：问题在**测量口径**，不在编排。先把消融件与冠军
     对齐到同一口径、同一 baseline 再测
detail.ablate_status = not_claimable
manual_steps = [同 measure_mode 重测 / 共用同一次 baseline / 重跑要到 claimable]
```

### 4.3 落地项的真臂验证方案（不是只过单测）

| 阶段 | 做什么 | 通过判据 |
|---|---|---|
| **V1 离线**（已做） | 在 attempt-70 真实卡副本上跑 `ablate` + `next` | `ablate` 能跑（改前 rc=2）；`next` 给 `not_claimable` + `manual_steps` |
| **V2 真臂 1 轮** | 起新一轮 C 臂（同 attempt-70 命令，budget 2400 / max-usd 12） | ① `loop.py ... ablate` 调用数 **≥1**（改前 0）；② `runs/ablate/*.jsonl` **≥1 条新 mtime**（改前 0）；③ `detail.ablate_status` 若出现，随后必须是**同口径 run** |
| **V3 反证** | 同轮检查归因是否真的改变方法状态 | `candidate_state` 从 `unverified_methods` → `effective`/`ineffective`（有 claimable 记录时自愈）；否则说明 manual_steps 措辞不够，下轮改 |
| **失败即查** | V2 的 ablate 调用数仍 0 | 先看 `next --json` 是否被**更早的门**拦下（attempt-70 是 `gate.language`/`gate.preflight` 排在前面）；那是另一回事，不算本项失败 |

`scripts/design_metrics.py` 已提供上述指标的机读口径（`tool_usage_by_task` /
`records_claimable` / `blocked_resolution`），直接可对比 attempt-70 与验证轮。

---

## 5. 测试

| 测试 | 结果 |
|---|---|
| `plugins/ops/tests/test_ablate_chain.py`（**新增 14 条**：判据分流 9 + 链路 2 + 决策反馈 2 + selftest 1） | **14 passed**（fast 层） |
| 同上 `-m integration`（真跑 `loop.py ablate`、真跑 `next` 派发命令） | **2 passed** |
| `ablate.py` 自带 `selftest()` | **4 项 PASS** |
| `pytest Plugins/ops/tests tests`（快层全量） | **516 passed / 1 failed（既有）/ 101 deselected** |
| 既有失败 | `test_gates.py::test_gate_s1_scenarios` —— **改动前就红**（baseline 一致：`1 failed, 502 passed`），与本轮无关 |
| `test_code_map.py` + `test_coverage_guard.py` | **16 passed**（已登记新模块） |
| `test_characterization.py -m char` | **21 passed / 5 failed** —— 失败集合与**改动前基线完全相同**（`history_moe__next_json` / `op-flash-mla__next_json` / `op-flash-mla__status_json` / `op-flash-mla__status_plain` / `op-moe-layer-l1__next_json`，均为既有快照漂移，非本轮引入） |

**characterization 不变的论证**：char 快照在 fixture 卡（无 `runs/ablate`）上渲染
`status/next/queue/toolbox/brief`。落地 1 只改了 `ablate` 命令的分派（此前恒 rc=2，
char 不跑该命令）；落地 2 的 `ablate_state` 只在 `claimable_n==0 and blocked_n>0`
时改变 `done`，而 char fixture 没有 `runs/ablate` ⇒ `hits=0` ⇒ 走原分支。
`test_characterization.py` 的 5 条失败**在改动前就已经存在**（本轮第一步基线
`1 failed, 502 passed` 与 `-m char` 的 5 条失败集合逐条相同）。

---

## 6. 边界与约束遵守

| 约束 | 状态 |
|---|---|
| 分支 `wip/framework-absorb`（base main `1f45005`）、**不推 main** | ✅ 全部提交在该分支 |
| 独立 clone（`/workspace/fwabsorb`） | ✅ 未在 `/workspace/tookit-skills` 上操作 |
| 不改卡数据 | ✅ 所有实验在 `/tmp/ablfix/*` 合成卡与 attempt-70 的**只读副本**上 |
| harness 只读 | ✅ 未改 `/workspace/toolkit-opbench` |
| 容器内跑测试、不跑真臂 | ✅ 真臂只做了 V2/V3 的**方案**，未实际起臂 |
| 纯新增/旁路、0 行为回退 | ✅ 见 §4 各项「零回退论证」 |

---

## 7. 下一步（不在本任务范围）

1. **吸收项 3/4/5/6**（P1/P2）按 GAP §3 的方案排期；每项都要过 §4.3 的真臂验证。
2. **吸收项 2.4-③**：把 `ablate --write-spec` 接进 `plan` 的 command
   （agent 拿到的就是「已生成好的 spec」而不是「自己写 spec」）。
3. **`paired` 的同类断链**：`engine/paired.py` 也在 `f8f0f051` 被删、CLI 恒 rc=2，
   `plan/plans.py::plan_paired` 仍在派发。与本轮 ablate 的**完全同构**，
   修法可直接复用（本轮未做，因为任务限定 ≤2 项）。
4. 真臂 V2/V3 验证要等 GPU 空闲窗口（attempt-70 的教训：争用门会占满整轮预算）。
