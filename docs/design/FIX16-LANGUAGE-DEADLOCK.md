# FIX16 · 「强制 HIP」×「方向预算耗尽」死锁的出口

> 分支：`wip/fix16-language-deadlock`（base main `e861f68`）
> 触发：attempt-68 真臂 **0 记录 / 20 分钟空转**，但 agent **没有绕门**
> 结论：流程规范没问题；问题在**规则没有出口**。本轨补出口，不改门语义。

---

## 1. 死锁图（attempt-68 实测，agent 报告原文）

```
                      卡声明 force_language=hip（业主强制路线，粘性）
                                     │
              ┌──────────────────────┼───────────────────────┐
              ▼                      ▼                       ▼
      gate.language            gate.direction_budget     gate.run_target
   Triton 候选 impl-g2bk32     HIP 侧 5 个方向全 exhausted   run impl-kpack（冠军）
   （gemm2 BK=32）一律拒跑     refutes≥2 / max=2           → 冠军不许重测
              │                      │                       │
              │              唯一未封的 precision-drop       run impl-hip-native
              │              被 contract 排除               → 整层重写不许（只许分段）
              │                      │                       │
              ▼                      ▼                       ▼
        ┌───────────────────────────────────────────────────────────┐
        │            没有任何一条「引擎自己会放行」的命令            │
        │  唯一放行的 purpose=calibration → 撞 gpu.busy（8 卡 HCU 62–100%）│
        └───────────────────────────────────────────────────────────┘
                                     │
                                     ▼
                          空转 20 分钟，0 记录
                    （agent 遵守规范，**没有绕门** —— 这是好现象）
```

**根因不是「门错了」**：每条门都拦得对（HIP 没交付就要求 HIP、冠军重测不出新结论、
整层重写已证伪 7.1x 慢）。根因是**进入死锁后没有任何合法出路**：
`how_to_satisfy` 只说「去声明 language: hip」，而 HIP 路已经全封。

---

## 2. 四条出口（判据唯一实现在 `engine/deadlock.py`）

### 出路 ①：分段 HIP（`branch=segment`）

**触发**：还有**未试且跑得动**的 HIP 分段（如 `impl-hip-gemm2`）。
「跑得动」= 所属 direction **未封** —— 否则 `run` 仍会被方向预算门拒，
那就是又给一条「引擎自己会拒绝的命令」（attempt-66 的老毛病）。

给出：

- 点名 tag（`impl-hip-gemm2`）+ 分段名（`gemm2`）
- 模板文件（`kernels/GEMM1-HIP-PLAN.md`）+ kernel 文件 + 构建脚本
- 五步可直接复制的命令：`derive_hip_plan` → `gen_hip_kernel` → 填 compute → `build.sh` → `run <tag>`
- 明确约束：**不要整层重写**（整层 dense-8× 实测 7.1x 慢）

**为什么这条路最便宜**：分段替换只换一段，其余保持冠军链；整层重写已被证伪两次。

### 出路 ②：诊断通道（`branch=diagnostic`，rule_id `gate.language.diagnostic_optin`）

**触发**：HIP 侧方向**全部** exhausted，且队列里有可跑的非 HIP 候选。

允许非 HIP 候选跑 `loop.py run <tag> --diagnostic`，但**准入两条缺一不可**：

```yaml
- id: impl-g2bk32
  language: triton
  purpose: calibration          # ① 复用 P4-B 豁免集（不新开豁免类别）
  diagnostic_only: true         # ② 显式 opt-in：作者承诺只产诊断数
```

守住的事（复用 P4-B 既有机制，**不新开后门**）：

| 面 | 行为 |
|---|---|
| 判定 | 归一成 `CALIBRATION_ONLY`（`purpose_policy.annotate_record`） |
| claim / promote / 冠军 | 硬拒（`claim_gate` / `cmd_claim` / `cmd_promote`） |
| `bench_std` 可 claim 列表 | 不进（`deliverable.finalize_bench_std` 按 purpose 对账撤下） |
| best / 冠军 | 不写（`_decide_variant` 的 best 跟踪只认 `ACCEPTED_*`） |
| 方向 refute | 不消耗（`falsified=None`） |
| 方向预算门 | **豁免**（诊断轮不是方向探索；否则死锁卡上诊断候选的 direction 正是已封方向，通道又被堵死） |
| 交付类参数 | 硬拒（`--bench-std/--deliver/--report/--e2e/--promote-to-card`） |

**反向护栏**：候选写了 `diagnostic_only: true` 但命令没带 `--diagnostic` → **拒跑**。
否则这条候选会被当正常候选进 claim/冠军链 —— 那就是 P4-B 防的那个后门。

### 出路 ③：方向重开（`branch=swap_library`，rule_id `gate.direction_reopen`）

**触发**：连诊断对照都没有（或 swap-library 本身也封）⇒ HIP 侧无可做实现。

**`exhausted` 方向不自动重开**：必须交**新机制证据**指出旧证伪的**前提**不成立。

```bash
loop.py direction-reopen --direction native-kernel-segment \
  --reason '旧结论按 arch_vgpr=80 判死，新 PMC 实测 64' \
  --evidence 'pmc:arch_vgpr=64（residency_by_vgpr 从 1 变 3）' \
  --evidence 'isa:runs/isa/moe.ISA 出现 v_mfma'
```

**「新机制」口径**（`deadlock.NEW_MECHANISM_TYPES`，单源）：

| type | 为什么算 |
|---|---|
| `pmc` | PMC 计数推翻旧的前提（旧结论按错的 VGPR/驻留数判死） |
| `isa` | 反汇编显示旧结论说「编译器吐不出」的指令族其实可用 |
| `profile` / `source` | 同类客观口径 |
| `cost_account` | 流量账重算推翻旧账 |

**不算的**：`kernel:慢了 3%` / 「再试一次」/ 「或许会更快」—— 单一口径的「更慢」
正是本仓明令不足以否掉方向的（§10.8.1）。旧 `DIRECTION_REFUTED` 记录**不删**
（账本留痕），新记录标 `DIRECTION_REOPENED` + 证据；`refutes` 归零、`status=open`。

换库（`swap-library`）走同一通道：**新机制证据 + `op-constrain` 重定约束**后再登记候选。

### 出路 ④：冠军重测（`--force` / `--recalibrate`，标 `CALIBRATION_ONLY`）

冠军转正后已是 `ACCEPTED`，重测不产生新结论 —— 原实现一律拒。死锁时它却是
**结构上唯一还能跑的动作**。现在两个开关允许，但都必须标 `CALIBRATION_ONLY`：

| 开关 | 语义 | 判定 |
|---|---|---|
| `--force` | 我硬闯已证伪项（旧语义不变） | 仍按实际判定，但会留 `forced=True` |
| `--recalibrate` | **冠军重测校准**（新） | 强制归一成 `CALIBRATION_ONLY`，不写 best、不进 worst、不进 claim |
| `--e2e <cmd>` | **FIX7 转正**（真交付路径） | 优先级最高，`--recalibrate` 不影响它 |

`_champion_remeasure_problem(..., recalibrate=True)` 放行；`_decide_variant` 里
`_recal` 与 `_cal` 同一处置（不写 best、不占 worst）。**与 FIX7 不冲突**：
FIX7 的 `--e2e` 转正豁免在判据里优先级更高，且有独立用例守着。

---

## 3. 实现落点（判据只写一份）

| 文件 | 改动 | 为什么放这里 |
|---|---|---|
| `engine/deadlock.py` **（新）** | 三条出路判据 + 诊断准入 + 重开证据口径 + CLI 拼法 | 一处实现，run/next/status 三处消费，杜绝「两份判据漂移」 |
| `engine/escalation.py` | `gate_problems` 的语言轴拒绝文案追加「【出路（按卡状态自动选，三选一）】」+ `language_exit_for()` 缓存 | 拒绝文案的产出方；出口判据委托死锁模块 |
| `engine/plan/blocked.py` | `gate.language` 的 `how_to_satisfy` 按卡状态渲染；新增 `gate.language.diagnostic_optin` / `gate.direction_reopen` 两条规则；`attach(plan, card=)` 穿卡；`language_exit_detail()` | `next --json` / `status --json` 的 `blocked[]` 五字段唯一出口 |
| `engine/plan/decisions.py` | 把 `card_dir` 传给 `attach` | 语言门出口要按卡算，不能拿卡名当路径 |
| `engine/plan/plans.py` | `detail.language_exit`（escalation / hip 两个 implement 分支） | `next --json` 首屏就能看到出口，不必读 engine/ |
| `engine/loop.py` | `--diagnostic` / `--recalibrate` 参数；precheck 诊断准入 + 反向护栏；方向预算门对诊断轮豁免；`_champion_remeasure_problem(recalibrate=)`；`_decide_variant` 归一；`cmd_direction_reopen` + CLI | 门与命令的落点 |
| `tests/test_fix16_language_deadlock.py` **（新）** | 16 条用例，4 组通道 | 见 §4 |
| `tests/test_fix14_engine_rule_id.py` | rule_id 契约 16 → 18（新增 2 条出口规则号） | 新规则号必须显式登记（防「随手造名字」） |
| `scripts/gen_code_map.py` + `docs/CODE_MAP.md` | 登记新模块 | 新增 .py 不进地图 = 隐身（`test_code_map` 守着） |

**没有改**的事（约束）：卡数据一行没动；其它门（瓶颈/action_class/selfdev/bench 适配器）
语义未改；诊断通道**复用** P4-B 豁免机制而不是新建豁免类别。

---

## 4. 测试（4 通道 × ≥2 用例 = 16 条）

| 组 | 用例 | 锁什么 |
|---|---|---|
| **① language 三分支** | `test_language_exit_segment_when_untried_hip_segment_runnable` | branch=segment + 点名 tag + 模板 + 可跑命令；整层重写不算分段 |
| | `test_language_exit_diagnostic_when_all_hip_directions_exhausted` | branch=diagnostic + 三段明细 + 诊断 CLI；未试但方向已封的分段进 `blocked_segments` 而非分支① |
| | `test_language_exit_swap_library_when_no_hip_direction_left` | branch=swap_library + 重开条件（pmc/isa）+ **不自动重开** |
| | `test_language_exit_is_wired_into_escalation_and_blocked` | run 拒绝文案与 next 出口**同一分支**（同源，不漂移） |
| **② diagnostic 不 claim** | `test_diagnostic_requires_purpose_and_flag` | 准入两条缺一即拒；交付参数硬拒；提示含 `CALIBRATION_ONLY` |
| | `test_run_rejects_diagnostic_without_optin_fields` | 没写 opt-in 字段 → rc=2 + rule_id |
| | `test_run_rejects_diagnostic_with_delivery_args` | `--diagnostic --bench-std` → 拒（诊断数字不进可 claim 交付物） |
| | `test_run_rejects_diagnostic_only_candidate_without_flag` | **反向护栏**：写了 flag 没带命令 → 拒（防后门） |
| | `test_diagnostic_record_never_claimable` | 判定归一 `CALIBRATION_ONLY` + `falsified=None` + claim 硬拒 |
| **③ 方向重开需证据** | `test_reopen_requires_new_mechanism_evidence` | 无证据/旧口径/空/拼错 → 拒；pmc/isa/cost_account → 放行 |
| | `test_direction_reopen_cli_rewrites_card_and_keeps_history` | refutes=0 + status=open + `reopen_note` + `DIRECTION_REOPENED` 记录 + 重开后预算门放行 |
| | `test_direction_reopen_cli_rejects_weak_evidence` | 旧口径 → rc=2 且**卡不变**（重开必须举证成功才生效） |
| | `test_direction_reopen_unknown_direction_is_rejected` | 未知/缺方向 → 拒（不猜、不自动建） |
| **④ 冠军重测标 CALIBRATION_ONLY** | `test_champion_remeasure_allows_force_and_recalibrate` | 默认拒；`--force`/`--recalibrate` 放行；`--e2e` 仍豁免（FIX7 不回归） |
| | `test_recalibrate_marks_calibration_only` | 判定 = `CALIBRATION_ONLY`、不写 best、不占 worst；对照不带开关 ≠ 校准 |
| | `test_recalibrate_flag_is_unique_and_wired_in_cli` | CLI 参数各注册一次（防重复定义）+ e2e 仍在 |

### 测试数字（容器内，2026-12-06）

| 套件 | 结果 |
|---|---|
| `pytest Plugins/ops/tests Plugins/ops/hooks -q`（默认快层） | **1 failed / 460 passed / 1 skipped**（基线 1 failed / 444 passed；失败项 `test_gate_s1_scenarios` 是**既有**红，与 FIX16 无关）⇒ **0 NEW** |
| `pytest Plugins/ops/tests/test_fix16_language_deadlock.py -q` | **16 passed** |
| 特征快照（`-m char`） | **3 failed / 23 passed**；基线（stash 掉本轨改动）**5 failed / 21 passed** ⇒ 严格子集，**0 NEW**（且修好了其中 2 条：`history_moe__next_json` / `op-moe-layer-l1__next_json`） |

### 卡态相关的快照变化（有意，且已收敛到最小面）

只有 **moe 卡**（`op-moe-layer-l1`，即本轨要解的那张死锁卡）的 5 张快照变了；
`op-flash-mla` / `op-silu-mul` 的快照**逐字节不变**（它们是基线里既有的 5 条 staleness，
本轨不碰、也不借机重生成）。moe 卡的变化正是**本轨要交付的行为**：

1. `blocked[]` 里 `gate.language` 的 `how_to_satisfy` / `retry_hint` 换成三选一（死锁卡才有）；
2. `next --json` 的 `detail.language_exit` 新增（**纯新增键**，不删不改既有键）；
3. `status` 首屏输出同样的出口文案。

**首屏行数不变**（逐张快照 `wc -l` 一致）—— 出口信息折叠进既有 `gate.language`
一条，不新增 blocked 条目（否则 4 行渲染会把一条方向预算 caveat 挤出 FIX15 的
60 行上限，agent 反而少看一条真实约束）。

**非死锁卡（`branch=swap_library`）不改静态文案**：那时「实现成 hip 并声明
language」**就是正确答案**，硬塞「三条出路」会让 agent 以为处处是死锁。

---

## 5. 风险与取舍

| 风险 | 处置 |
|---|---|
| 诊断通道被当成「绕语言门的后门」 | 准入两条（purpose + diagnostic_only）+ 交付参数硬拒 + 反向护栏 + 复用 P4-B 的 claim/bench_std 收口；4 条用例守着 |
| `--recalibrate` 被用来把「重测冠军」当收益 | 判定强制 `CALIBRATION_ONLY`、不写 best、不占 worst、claim 硬拒 |
| 方向重开被用来「无脑重试已封方向」 | 只认 pmc/isa/profile/source/cost_account；`kernel:慢` 这类旧口径连 `--evidence` 都进不去；旧证伪记录保留 |
| 出口文案漂移（next 说 A、run 说 B） | 判据在 `engine/deadlock.py` 一处；`language_exit_for()` 缓存同一份；用例 `..._is_wired_into_escalation_and_blocked` 锁同源 |
| 新增 2 个 rule_id 破坏「恰好 16 个」契约 | 显式改契约到 18 并登记（不是放宽断言，是**登记新规则**） |
| 诊断候选的 direction 已封 → 被方向预算门再堵一次 | 诊断轮**不占方向预算**（有用例）；普通 run 预算语义不变 |

## 6. 未做 / 留给后续

- **真臂验证**：任务约束「不跑真臂」。本轨只做单测 + 全量回归；attempt-69 应能
  在同样的死锁卡上走通「诊断通道」或「重开方向」（预期：0 空转）。
- **hook 侧 `gate.run_target`**：`scripts/opgate_checks.py::run_target_problems` 的
  「只许 impl-hip-native」文案仍是写死的（与本轨的 `--diagnostic` 不冲突：
  `--diagnostic` 不走那条判定，但它也**没有**在 hook 侧被显式放行 —— 若 attempt-69
  实测 hook 仍拦 `--diagnostic`，需要下一轨把 hook 也接到 `deadlock.language_exit`）。
  本轨未动 hook：任务给的作用域是 engine + tests + docs。
- `precision-drop` 被 `contract` 排除属于卡数据（业主约束「不改卡数据」）。
