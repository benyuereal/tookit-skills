# 工具注册审计 —— 六层「是否准确注册、是否如预期执行」

> 任务：`task-19`（G·工具注册审计）　审计者：`registry-audit`（子 agent）
> 仓库：`/workspace/tookit-skills`（tookit-skills）+ `/workspace/toolkit-opbench`（opbench）
> 报告路径：`updates/handoff/TOOL-REGISTRY-AUDIT-2026-12-02.md`　**全文只读审计，除本文件外未改任何代码/配置**

---

## 0. 审计时刻状态（重要：状态在审计期间一直在变）

审计全程约 18:08 → 18:36（Asia/Shanghai），期间**有 3 个并发 agent 在改 `engine/loop.py`、`engine/nextstep.py`、`Plugins/ops/hooks/`、`harness/`**（本任务书已预告）。因此本报告给**两个检查点**，并标出哪些结论在两个检查点不同。

| 检查点 | 时刻 | tookit-skills HEAD | 工作树 | toolkit-opbench HEAD | 工作树 |
|---|---|---|---|---|---|
| **C1 起始** | 18:08 | `db62ef07` （2026-12-02 17:59:06 +0800） | clean | `eee12569` （17:37:43） | clean |
| **C2 收尾** | 18:34 | `6c9102b56` （2026-12-02 18:30:43 +0800） | **dirty（12 项）** | `eee12569` | **dirty（`harness/arms/c.py` 已改）** |

**C2 未提交改动清单（tookit-skills，`git status --porcelain` 原样）**

```
 M Plugins/ops/engine/loop.py
 M Plugins/ops/engine/nextstep.py
 M Plugins/ops/hooks/ops_gate.py
 M Plugins/ops/hooks/test_hook_assembly.py
 M Plugins/ops/hooks/test_hook_protocol.py
 M Plugins/ops/tests/test_nextstep.py
 M Plugins/ops/tests/test_ops_gate.py
 M docs/architecture/ARCH-COORDINATOR.md
 M scripts/opgate_checks.py
?? Plugins/ops/hooks/test_ops_gate_rules.py
?? Plugins/ops/tests/test_nextstep_12.py
?? "no tests collected in 0.00s\""
```

**C2 未提交改动清单（toolkit-opbench）**

```
 M harness/arms/c.py
?? tasks/moe-layer-l1-opt/
```

**审计期间发生的、影响结论的变化（按时间）**

| 时刻 | 变化 | 对审计的影响 |
|---|---|---|
| 18:18 | HEAD `db62ef0` → `d241ab6`（删除 10 个死函数） | L5 脚本引用需重算（已按新 HEAD 重跑） |
| 18:23–18:28 | 未跟踪目录 `Plugins/ops/skills/zz-flow-run-bd55a860/`（并发 flow 测试把整张卡拷进 skills 目录，含 `SKILL.md` name 不匹配） | 期间 `check_skill_names.py` **rc=1**；会被插件扫描。~18:28 由测试 `finally` 清理，**C2 已恢复 rc=0** |
| 18:26 | 实测到 `loop.py queue` `KeyError:'tag'` 崩溃（见 L4-P1-2） | 记录为「瞬时状态触发的健壮性缺陷」，C2 仍可复现该代码路径 |
| 18:30 | HEAD → `6c9102b`：**删除 `gate_check.py`**，其 G/H 两条规矩并入 `ops_gate.py` | L3 从「两个 PreToolUse hook 同时 fire」→「只剩一个」 |
| 18:31 | 并发 agent 改 `harness/arms/c.py`：去掉额外 `gate_check` hook，改 `extraKnownMarketplaces` 指 cwd 内 `skill/` | L3 重复挂载问题**在收尾时已消除**（见下） |

> **因此**：L3 的「P1 重复 hook」是 C1 状态下的实测事实，C2 已被并发修复；本报告两态并列，不把已修项算作未决问题。

**C3（报告落库后补记，18:38）**：HEAD 再前进一格 → `0ed669f4`（2026-12-02 18:35:02，`feat(coordinator): nextstep 扩 12 类 task_type + loop.py do 收口 + 修 8 个既有失败`）。即 **C2 里「未提交」的 `engine/loop.py` / `engine/nextstep.py` 改动已在 C3 落库**，故 L4 的「22 个子命令（含 `do`）」结论现在同时成立于 HEAD；`Plugins/ops/hooks/` 与 `scripts/opgate_checks.py` 的改动在 C3 仍是未提交状态（9 项）。C3 复核：`check_skill_names.py` rc=0；`zz-flow-run-*` 再次出现后再次被测试清理（说明该测试污染会反复发生，见 P2-8）。

---

## 1. 结论摘要：六层健康度

| 层 | 总数 | 注册正确 | 孤儿/缺失 | 死链/重复 | 健康度 | 结论 |
|---|---|---|---|---|---|---|
| **L1 Claude Code 工具白名单** | 8 个工具（4 条启动路径） | 8/8 | 0 | 3 条启动路径 allowlist 不一致 | **注册 100%，执行 0%（bypass 模式下不生效）** | ⚠️ 注册对、**不生效** |
| **L2 Skill 注册（169 个 SKILL.md）** | 169 | name 168/169（1 个仓库根豁免）· desc 169/169 | 0 插件孤儿；5 个嵌套 skill 不注册 | 1 组同名（plugin-root） | **可发现 155/155 全部列出（+16 内置 = 171），0 个被静默丢弃** | ✅ 修复保持 |
| **L3 Hook 注册** | 2 条声明（SessionStart + PreToolUse） | 2/2 文件存在 | 0 | C1：PreToolUse 重复 2 条；C2：1 条 | **C2：2/2 声明真实 fire；tests 123 passed** | ✅ C2 已收敛 |
| **L4 `loop.py` 子命令** | 22（C2）/ 21（C1） | 22/22 declared↔handler | 0 声明缺 handler | 0 不可达 | **22/22 `--help` rc=0；15 张卡 ×5 命令实跑通过** | ⚠️ 1 个运行期脆弱点 |
| **L5 `scripts/` 88 脚本** | 88（83 顶层 + 5 模板/spec） | 88/88 有外部引用 | **孤儿 0** | 新增死链 1（瞬时）；基线死链 12 | **88/88 被引用（0 孤儿）** | ⚠️ CI 死链门 rc=1（1 条新增） |
| **L6 `engine/toolbox.py` 12 TOOLS** | 12 | 12/12 | 0 | 0 | **12/12 path 存在 + 12/12 `--help` rc=0 + `--check` PASS** | ✅ 100% |

**合计审计条目：8 工具 + 169 SKILL.md + 2 hook + 22 子命令 + 88 脚本 + 12 toolbox 条目 = 301 项。**
**未决问题：🔴 P0 = 0 · 🟡 P1 = 5 · 🟢 P2 = 8。**（C1 发现的 2 个 P0/P1 级事故级问题在 C2 前已被并发修复，见 §3 顶部）

---

## 2. 主表

| 层 | 工具/条目 | 注册位置 | 注册正确？ | 实测能执行？ | 证据 |
|---|---|---|---|---|---|
| **L1** | `ALLOWED_TOOLS` = Bash/Read/Write/Edit/Glob/Grep/TodoWrite/**Skill** | `toolkit-opbench/harness/launch.py:71` | ✅（`Skill` 在，历史 P0 已修） | ✅ 传给 `claude --allowedTools`（`launch.py:771`） | init 事件 `skills n=41`，25 个 `ops:op-*` 全部列出 |
| **L1** | 非白名单工具是否被挡 | 同上 + `--dangerously-skip-permissions`（`launch.py:775`） | ❌ 白名单在 bypass 模式下**不生效** | ❌ **实测 `WebFetch`（不在白名单）成功执行** | probe4：`TOOL_USE: WebFetch` → `tool_result is_error=False`（失败原因是域名安全校验，非权限拒绝） |
| **L1** | 其余 3 条启动路径 | `Plugins/ops/instrument/claude_agent.sh:18`；`scripts/coordinate.py:272`；`scripts/skill_eval.py:52` | ⚠️ 2 条缺 `Skill`，1 条（skill_eval）只读设计 | 未实测（无调用方） | `--allowedTools Bash Read Write Edit Glob Grep TodoWrite`（无 Skill） |
| **L2** | 25 个 `ops:op-*` skill | `Plugins/ops/skills/<name>/SKILL.md` | ✅ name==目录名 25/25 | ✅ **全部出现在 skill 列表**（含曾丢失的 4 个） | init `skills` 含 `ops:op-moe-layer-l1` / `ops:op-gated-add` / `ops:op-silu-mul` / `ops:op-moe-gating-curated` |
| **L2** | 全量 169 个 SKILL.md | 8 个 `Plugins/<p>/skills/...` + 8 个 plugin-root + 1 仓库根 | ✅ desc 169/169 非空；name 唯一不一致 = 仓库根包级 SKILL.md（`dcu-toolkit-open`，非插件 skill，豁免） | ✅ **可发现 155/155 列出**（全 8 插件，171 = 155+16 内置） | probe3；`check_skill_names.py` → `[ok] ...` rc=0 |
| **L2** | 5 个嵌套 skill | `Plugins/dcu-operators/skills/dcu-coding-skill/skills/*/SKILL.md` | ❌ Claude Code 只扫一层，**不注册** | ❌ 不在列表里（只能人工按路径读） | probe3 列表只有 `dcu-operators:dcu-coding-skill`，无 5 个子 skill |
| **L3** | SessionStart → `ops_session_start.py` | `Plugins/ops/hooks/hooks.json:3` | ✅ 文件存在 | ✅ 实跑 status 0（57–59ms），注入 1042 字符 additionalContext | `--debug=hooks`：`SessionStart:startup [...] finished with status 0` |
| **L3** | PreToolUse → `ops_gate.py` | `hooks.json:13`（matcher `Bash\|Write\|Edit`） | ✅ 文件存在 | ✅ 实跑 status 0（55–80ms）；违规时 rc=2 | probe5：`PreToolUse:Bash [ops_gate.py] finished with status 0` |
| **L3** | PreToolUse → `gate_check.py`（C1 额外挂载） | `harness/arms/c.py` 写入 `settings.local.json` | ❌ C1：与 ops_gate **同一事件双挂**；C2：该脚本已删、c.py 已去掉 | C1 实测两条都 fire；C2 不存在 | C1 probe2：`gate_check.py 52ms` 然后 `ops_gate.py 60ms`（同一次 Bash） |
| **L4** | 22 个子命令（含新 `do`） | `Plugins/ops/engine/loop.py:4682-4896` + handler dict `:4910-4926` | ✅ declared 22 = handler 22，双向无差集；全部函数已定义 | ✅ 22/22 `--help` rc=0；实跑 15 卡 | `declared but NO handler: NONE` / `handler but NOT declared: NONE` |
| **L4** | `queue`（运行期） | 同上 | ⚠️ 代码对「缺 `tag` 的记录」无防护 | ⚠️ C1 18:26 实测崩溃 `KeyError:'tag'`；C2 该数据已消失但代码路径仍在 | `File "loop.py", line 2307, in cmd_queue  done = {r["tag"] ...}  KeyError: 'tag'` |
| **L5** | 88 个 `scripts/*.py` | `scripts/` | ✅ 全部有外部引用（0 孤儿，连「仅被自动生成 CODE_MAP 引用」也是 0） | ✅ 抽样 `--help` 全 rc=0；CI 门在跑 | 覆盖：脚本 86 / docs 84 / updates 74 / 插件代码 68 / SKILL.md 24 / CI 12 |
| **L5** | 文档命令死链门 | `scripts/doc_cmd_check.py` + `docs/deadlink-baseline.json`（CI `.github/workflows/ci.yml:95`） | ⚠️ 基线 12 条（历史，故意不清零） | ❌ **rc=1：新增 1 条** | `扫描 813 个 md；死链 25 条；基线内 12 条，新增 1 条` → `updates/handoff/PLAN-CONSOLIDATE-2026-12-02.md:90` |
| **L6** | 12 条 TOOLS | `Plugins/ops/engine/toolbox.py:97` | ✅ 字段齐、id 唯一、STAGE_ORDER 与 stages 一致 | ✅ `toolbox --check` rc=0；12/12 `--help` rc=0 | `[ok] TOOLS 12 条，path 全部存在` |
| **L6** | `when` ↔ 行为一致性 | 同上 | ✅ 抽查 3/3 一致（distill_knowledge / check_expect / compare_bench） | ✅ docstring 用途与 `what`/`when` 对得上 | 见附录 A6 |

---

## 3. 分层详情

### 3.1 L1 · Claude Code 工具白名单

**声明**（`harness/launch.py`）：

```python
ALLOWED_TOOLS = ("Bash", "Read", "Write", "Edit", "Glob", "Grep", "TodoWrite",
                 "Skill")          # 8 个，Skill 在（历史 P0「169 skill 不可达」已修）
```

**交叉比对（agent 实际读到的 43 个文件：根 CLAUDE.md/AGENTS.md/SKILL.md、`Plugins/ops/SKILL.md`、25 个 ops SKILL.md、`instrument/prompts/*.md`、op-atlas、`harness/arms/c.py` 里的 staged CLAUDE.md 模板）**

- 引用了的工具名：`Bash`、`Write`、`Edit`、`Skill` —— **全部在白名单内** ✅
- 引用但**不在**白名单：无（`AGENTS.md` 的 `Agent`、`SKILL.md` 的 `Agent 侧入口` 是散文，不是工具名）
- 白名单有、但 agent-facing 文档 0 提及：`Read`、`Glob`、`Grep`、`TodoWrite`（4/8）—— 这是正常的基础工具，不是缺陷

**反查「白名单有但从来不用」**：现有运行日志（`toolkit-opbench/runs/*.log`、81 个）是执行器摘要，**不含 stream-json `tool_use` 事件**（实测 `files with tool_use: 0`），因此无法做全量历史工具调用统计。可用的实测样本是本审计的 probe：单会话里 `Bash` 被真实调用、`Skill` 在列表里可用。

**⚠️ 关键发现：白名单在真实启动模式下不生效（P1）**

`launch.py` 头部注释写「**`--allowedTools` 白名单，不用 `--bypassPermissions`**」，但 `build_cmd()` 实际同时传了：

```python
cmd = [CLAUDE, "-p", "--output-format", "json",
       "--allowedTools", *ALLOWED_TOOLS,
       "--dangerously-skip-permissions",     # ← 这一行让白名单变成摆设
       ]
```

实测（probe4，`opb_c` 用户 + 完全复刻 C 臂配置）：要求模型用一个**不在白名单**的工具 `WebFetch`：

```
INIT: tools=27 permissionMode=bypassPermissions
TOOL_USE: WebFetch | {"url": "https://example.com", "prompt": "What is the page title?"}
TOOL_RESULT is_error=False: "Unable to verify if domain example.com is safe to fetch..."
```

→ 工具被调用、没有权限拒绝（失败是网络/域名安全校验），即 **`ALLOWED_TOOLS` 只是声明，不是约束**。CLI 实际注册 27 个工具，其中 19 个在白名单之外，bypass 模式下全部可达。这对三臂实验意味着「工具条件一致」的前提只是文档承诺。

**其他 3 条启动路径（allowlist 不一致，P2）**

| 路径 | allowlist | 差异 | 是否在用 |
|---|---|---|---|
| `harness/launch.py:771` | Bash Read Write Edit Glob Grep TodoWrite **Skill** | 基准 | ✅ 三臂主路径 |
| `Plugins/ops/instrument/claude_agent.sh:18` | Bash Read Write Edit Glob Grep TodoWrite | **缺 Skill** | ❌ 仅 2 份 handoff 文档提到（无代码调用） |
| `scripts/coordinate.py:272` | Read Write Edit Glob Grep Bash | **缺 Skill、TodoWrite** | 未见调用方 |
| `scripts/skill_eval.py:52` | `ALLOW_TOOLS="Skill Read Glob Grep"` + `DENY_TOOLS` | 故意只读（skill 评测） | ✅ 设计如此 |

**落地检查**：`Plugins/ops/hooks/test_hook_assembly.py` 有 3 条防回归断言（`test_skill_tool_is_registered` / `test_allowed_tools_actually_passed_to_cli` / 变异测试）—— C2 实测 `27 passed`。

---

### 3.2 L2 · Skill 注册（169 个 SKILL.md）

**总量分布**

| 插件 | SKILL.md 数 | 其中"真 skill"（`skills/<n>/SKILL.md`） |
|---|---|---|
| dcu-perf | 31 | 31 |
| dcu-inference | 25 | 25 |
| dcu-operators | 25 | 20（+1 中间层 `dcu-coding-skill`，其下 5 个嵌套不算） |
| **ops** | **25** | **25** |
| dcu-env | 24 | 24 |
| dcu-engineering | 12 | 12 |
| dcu-core | 9 | 9 |
| dcu-troubleshooting | 9 | 9 |
| 仓库根 | 1 | 0（包级 SKILL.md） |
| 合计 | **169** | **155** |

**逐项检查结果**

| 检查项 | 结果 | 命令/证据 |
|---|---|---|
| `name` == 目录名 | **168/169 通过**（唯一例外是仓库根 `SKILL.md`，`name: dcu-toolkit-open`，它不在 `skills/<n>/` 下、Claude Code 不加载，属豁免） | `python3 -I scripts/check_skill_names.py` → `[ok] 所有 SKILL.md 的 name 都与目录名一致` rc=0 |
| 历史 4 个 name 不匹配（`op-moe-layer-l1`/`op-gated-add`/`op-silu-mul`/`op-moe-gating-curated`） | ✅ 已由 `59cd968` 修复，C2 全部出现在列表 | init `skills` 列表逐个可见 |
| `description` 缺失/为空 | **0/169** | 解析 frontmatter 统计 |
| description < 20 字符 | 2/169（`dcu-topology` 14 字、`dcu-inference-optimization` 14 字）—— 非空，不影响注册（P2） | 同上 |
| frontmatter 缺失/未闭合 | 0/169 | 同上 |
| 插件孤儿（目录存在但 marketplace 未声明） | **0/169**：marketplace 声明 8 个插件，`Plugins/` 恰好 8 个目录，互相一一对应 | `plugin.json` 8 个、`marketplace.json` 8 项，`source` 均指向存在的目录 |
| `plugin.json` 是否显式列 skills | 8/8 **都不含 `skills` 键** → 由 Claude Code 自动发现 `skills/<n>/`（该版本的正常约定，不是缺陷） | `keys=[...] skills_key=False` |
| 同名 skill | 1 组：`dcu-env`（`Plugins/dcu-env/SKILL.md` 与 `Plugins/dcu-env/skills/dcu-env/SKILL.md`）。前者是 plugin-root，不会被注册为 skill → 无实际冲突（P2） | 解析结果 |
| 非 `skills/<n>/` 布局的 SKILL.md | 14 个：8 个 plugin-root + 1 仓库根 + 5 个嵌套 | 见下 |

**实测：Claude Code 到底列出多少（这是本层的核心验收）**

| 场景 | 命令 | 列出数 | 构成 |
|---|---|---|---|
| 只装 ops 插件（= C 臂实际配置） | `claude -p --plugin-dir <repo>/Plugins/ops` | **41** | **25 个 `ops:op-*` 全部在列** + 16 个内置 skill |
| 装全部 8 个插件 | `claude -p --plugin-dir <repo>/Plugins` | **171** | **155 个真 skill 全部在列** + 16 个内置 |
| 数学对账 | 169 − 9（plugin-root+仓库根）− 5（嵌套）= 155 | ✅ 155 + 16 = 171 | 与实测完全吻合 → **0 个被静默丢弃** |

**结论：修复后 25/25 个 ops skill 全部可见（含曾经被静默丢弃的 4 个），155/155 个可发现 skill 全部注册。**

**⚠️ 遗留：5 个嵌套 skill 不可达（P1，dcu-operators 域）**

```
Plugins/dcu-operators/skills/dcu-coding-skill/skills/dcu-dispatcher/SKILL.md
                                                         dcu-hip-reference/
                                                         dcu-code-migrator/
                                                         dcu-ci-testcase/
                                                         dcu-triton-kernel/
```

其上层 `dcu-coding-skill/SKILL.md:61` 明确写「**五个子 skill 全部在包内 `skills/` 下平铺**」——即作者认为它们是可被 agent 发现/调用的 skill。但 Claude Code 只扫 `Plugin/skills/<name>/SKILL.md` 一层，这 5 个**不会出现在任何 skill 列表**（probe3 实测只列出 `dcu-operators:dcu-coding-skill`）。要么改成 5 个顶层 skill 目录，要么在 `dcu-coding-skill/SKILL.md` 里写明「必须按路径 `cat`，不可用 Skill 工具」。

**审计期噪声（已自愈，记录在案）**：18:23 出现未跟踪目录 `Plugins/ops/skills/zz-flow-run-bd55a860/`（并发 flow 测试把整张卡拷进 skills 目录；卡内 `SKILL.md` 的 name 仍是 `op-moe-layer-l1`），期间 `check_skill_names.py` **rc=1**、且会被 `--plugin-dir` 扫描到；~18:28 由测试 `finally` 清理，C2 `git status` 已无此目录。**建议**：测试产物不要落在 `Plugins/ops/skills/` 下（P2）。

---

### 3.3 L3 · Hook 注册

**声明源有 2 处，实测 2 处都真实加载：**

1. `Plugins/ops/hooks/hooks.json`（插件自带，Claude Code 自动发现）：

```json
{"hooks": {
  "SessionStart": [{"hooks": [{"type":"command",
      "command":"python3 ${CLAUDE_PLUGIN_ROOT}/hooks/ops_session_start.py"}]}],
  "PreToolUse": [{"matcher":"Bash|Write|Edit","hooks":[{"type":"command",
      "command":"python3 ${CLAUDE_PLUGIN_ROOT}/hooks/ops_gate.py"}]}]}}
```

2. `harness/arms/c.py::stage_files()` 写入的 `.claude/settings.local.json`：
   - **C1**：`PreToolUse` matcher=`Bash` → `<cwd>/skill/Plugins/ops/hooks/gate_check.py`
   - **C2（未提交）**：**不再挂任何 hook**，只留 `enabledPlugins` + `extraKnownMarketplaces`（指向 cwd 内 `skill/`）

**实测 A：C1 状态下两条 PreToolUse 是否都跑（重复挂载）**

`--debug=hooks` 原始日志（probe2，同一次 Bash 工具调用）：

```
[DEBUG] Hooks: PreToolUse:Bash [python3 .../hooks/gate_check.py] finished with status 0 (52ms)
[DEBUG] Hooks: PreToolUse:Bash [python3 .../hooks/ops_gate.py] (plugin ops@inline) finished with status 0 (60ms)
```

→ **同一个事件、同一次工具调用，两个独立 hook 进程都执行**（settings 的先、插件的后）。两个 hook 各自实现一套命令解析与门禁判定，重复且存在漂移风险。**这是 C1 下的 P1 问题；C2 已被并发 agent 修复。**

**实测 B：C2 状态下真实 hook 清单（最终验收）**

复刻 C2 的 `c.py` 配置（marketplace 指 cwd 内 `skill/`）+ `launch.py` 的 `--plugin-dir`，probe5：

```
[DEBUG] Hooks: SessionStart:startup [python3 /tmp/probe5/skill/Plugins/ops/hooks/ops_session_start.py] (plugin ops@inline) finished with status 0 (58ms)
[DEBUG] Hooks: PreToolUse:Bash [python3 /tmp/probe5/skill/Plugins/ops/hooks/ops_gate.py] (plugin ops@inline) finished with status 0 (55ms)

plugins: [('ops','ops@inline'), 3 个 builtin]
skills n=41   tools n=27
```

→ **恰好 2 个 hook 注册、2 个都 fire、PreToolUse 只剩 1 个，重复消除** ✅。hook 路径是 `/tmp/probe5/skill/...`（每 attempt 自己的副本），也验证了「插件全局安装指向 `/tmp/opbench-skill` 旧副本」的问题已解决。
（附带发现：`extraKnownMarketplaces` 那条声明没有产生第二个 plugin 实例，实际加载路径仍是 `--plugin-dir`；属冗余但无害，P2。）

**实测 C：hook 协议直跑（最终 `ops_gate.py`，stdin 喂 PreToolUse JSON）**

| 输入 | 期望 | 实得 | 判定 |
|---|---|---|---|
| Bash `ls -la` | 放行 | rc=0 | ✅ |
| Bash `python3 .../bench/ab.py`（绕过引擎直测） | 拦截 | rc=2 + `{"decision":"block","reason":"ops-gate 拦下了 run_bench_bypass（绕过引擎直接测量）"}` | ✅（C2 新逻辑，从 gate_check 合并而来） |
| Bash `git commit -m x` | 拦截 | rc=2，**但理由是误报**（见 P1-2） | ⚠️ |
| 空 stdin / 非 JSON | 放行（fail-open） | rc=0 | ✅ |
| SessionStart | rc=0 + 合法 JSON | rc=0，`additionalContext` 1042 字符，含 `loop.py` | ✅ |

**测试**：`Plugins/ops/hooks/` 全量 **123 passed**（含 `test_hook_assembly.py` 27 条装配断言，C2 实测）。

**⚠️ 测试盲区（P2）**：`test_hook_assembly.py` 只断言「`settings.local.json` 的 hook + `ALLOWED_TOOLS` 有 Skill」，**没有断言 `hooks.json` 里 SessionStart / PreToolUse 两条注册**。也就是说插件 `hooks.json` 若被改坏，现有 CI 抓不到（本审计是靠 `--debug=hooks` 实跑抓到的）。

---

### 3.4 L4 · `loop.py` 子命令注册

**双向比对（AST 静态解析，C2 工作树）**

```
add_parser 声明：22 条
handler dict ：22 条
declared but NO handler（运行必 KeyError）：NONE
handler but NOT declared（不可达）：NONE
```

| 检查点 | 声明数 | 差异 | 说明 |
|---|---|---|---|
| C1（HEAD `db62ef0`） | 21 | 无 | `status queue report enumerate resume record promote claim next run probe impl-broken direction-refuted stalled refute verify adopt diagnose paired toolbox ablate` |
| C2（工作树） | **22** | 无 | 并发 agent 加上了 **`do`**（`_cmd_do`，`--exec/--json`）；`refute` 是 `help=SUPPRESS` 的旧名迁移提示 |

**逐个 `--help` 实跑**：22/22 **rc=0**；`do` rc=0；未知命令 `nosuchcmd` rc=2（符合 argparse 预期）。

**真实数据实跑（15 张有 `candidates.yaml` 的 ops 卡 × 5 命令）**

| 命令 | 结果 | 说明 |
|---|---|---|
| `queue` | 15/15 rc=0 | C1 时刻曾 2 张卡崩溃，见下 |
| `status` | 15/15 rc=0 | |
| `enumerate` | 15/15 rc=0 | |
| `next` | 15/15 rc=1 | **rc=1 是设计**（「能推进=0，已收敛/需收尾=1」）；但见 P2 |
| `diagnose` | 1×rc=0 + 14×rc=2 | rc=2 是**设计内的拒绝**：「缺 roofline.json → 禁止 explore」，不是崩溃 |

**⚠️ P1：`queue` 对「缺 `tag` 的记录」无防护，并会被门禁误诊为方向预算违规**

18:26 实测（当时 `op-flash-mla`、`op-moe-gating-curated` 的账本里有一条缺 `tag` 的记录）：

```
$ python3 -I .../skills/op-optimize/loop.py -C .../op-flash-mla queue
...
File ".../engine/loop.py", line 2307, in cmd_queue
    done = {r["tag"] for r in read_records(a.card)}
KeyError: 'tag'
rc=1
```

`read_records()` 只跳过 JSON decode 失败的行走（`except json.JSONDecodeError`），**不校验记录有没有 `tag`**。触发链：

```
某条账本记录缺 tag（测试/手工/旧格式写入）
  → loop.py queue KeyError（rc=1）
  → ops_gate.py 的 C 门 check_budget 把 rc!=0 当成「方向预算违规」
  → 结论：全仓 git commit 被 hook 拦下，且给出的原因是错的（「方向预算违规」）
```

C2 该脏记录已消失（15/15 恢复正常），但**代码路径仍在**（C2 工作树仍可复现 `git commit` 误拦，见 L3 实测 C 第 3 行）。建议 `read_records` 跳过缺 `tag` 的记录，或 `cmd_queue` 用 `r.get("tag")`；同时 `check_budget` 应区分「队列有违规」与「引擎崩了」。

**⚠️ P1：`ops_gate.py` 的 C 门仍通过 deprecated shim 调 `queue`**

`scripts/opgate_checks.py:160`：

```python
loop = self.skills / "op-optimize" / "loop.py"      # ← deprecated shim
subprocess.run([sys.executable, "-I", str(loop), "-C", str(card), "queue"], ...)
```

引擎已迁到 `Plugins/ops/engine/loop.py`，shim 只做 `runpy` 转发并在 stderr 打 `[deprecated]`；门禁因此多一层间接、且把「引擎崩溃」误报成「方向预算违规」。应直连 `engine/loop.py`（`ops_gate.py:41` 的 HELP 文案也还指向 shim，P2）。

**⚠️ P2：`next` 的退出码白名单没跟上新 action**

```python
return 0 if plan.get("action") in ("run","baseline","implement","explore") else 1
```

C2 的 `next` 会给出 `ablate` / `diagnose` 等 action（都带可复制命令 = 可推进），但不在白名单 → 返回 1（语义是「已收敛」）。脚本化调用方（按注释「脚本化调用靠它判断是否继续」）可能因此提前收工。

---

### 3.5 L5 · `scripts/` 88 个脚本的「谁在用」

**总量**：`scripts/` 下 111 个跟踪文件 = **88 个 `.py`**（83 个顶层 + 5 个 `templates/`、`specs/`）+ 23 个模板/文档。任务书的「88 个脚本」对得上。

**引用覆盖（谁在用）**

| 引用方类别 | 引用了多少个脚本 |
|---|---|
| 其他脚本（`scripts/*.py` 互调） | 86 / 88 |
| `docs/` | 84 / 88 |
| `updates/`（handoff/ roadmap 等） | 74 / 88 |
| 插件代码（`Plugins/**/*.py`） | 68 / 88 |
| 插件文档（SKILL.md / references） | 44 / 88 |
| `SKILL.md` | 24 / 88 |
| CI（`.github/`、`.gitlab-ci.yml`） | 12 / 88 |
| 入口文档（CLAUDE.md / AGENTS.md） | 7 / 88 |

**孤儿脚本：0/88** —— 每个脚本至少有一处外部引用；即使剔除「只被自动生成的 `docs/CODE_MAP.md` 引用」这一弱引用，孤儿仍是 **0**。

**死链（以仓库自己的 CI 门为准，最强证据）**

```bash
$ python3 -I scripts/doc_cmd_check.py --baseline docs/deadlink-baseline.json
扫描 813 个 md；死链 25 条；跳过占位符 40 条
基线内 12 条，新增 1 条
NEW-DEAD updates/handoff/PLAN-CONSOLIDATE-2026-12-02.md:90  .../loop.py
rc=1
```

- **基线 12 条**：`docs/deadlink-baseline.json` 明确登记的历史死链（`scripts/branch_explore.py`、`scripts/ledger.py`、`scripts/sediment.py`、`scripts/model_golden.py`、`scripts/roofline_check.py`、`scripts/migrate_action_class.py`、`scripts/check_baseline_fair.py`、`scripts/check_multiround.py`、`scripts/ab.py`、`bench/bench.py`、`Plugins/ops/skills/op-sparse-mla/bench/ab.py`、2 条 `skill/Plugins/ops/../scripts/*` 路径）—— **门禁只保证「不再新增」，不要求清零**，属正常债务（P2）。
- **新增 1 条**：`updates/handoff/PLAN-CONSOLIDATE-2026-12-02.md:90`，该文件是并发 agent 刚写/正在写的 handoff 文档（`updates/` 不在本次只读例外内但**不是本报告产生**）。**这是 C2 时点 CI 会红的唯一原因**；若该文件定稿前修正路径即消失。
- `Plugins/ops/tests/test_doc_links.py`：**8 passed**（文档链接一致性测试本身通过）。
- `python3 -I scripts/card_sync.py --check`：`✓ 5 个位置一致`（CLAUDE.md 说的「新卡登记 5 个位置」一致性检查通过）。

> 说明：本审计自己的启发式扫描还发现 36 处「根文档提到但脚本不存在」、86 处「插件 skill 文档相对路径」；逐条核对后绝大多数是 (a) `updates/handoff` 历史记录里**正在描述**某个死链（如 `docs/judgment/DEBT.md:10` 明写「`scripts/ab.py` 不存在」）、或 (b) skill 包内相对路径／上游仓库脚本。以仓库自己的 `doc_cmd_check` 基线为准更准确，故主结论采用它。

---

### 3.6 L6 · `engine/toolbox.py` 的 12 条 TOOLS

**自检**：`python3 -I engine/loop.py -C /tmp/nonexistent-card toolbox --check` → `[ok] TOOLS 12 条，path 全部存在`，**rc=0**（`toolbox.check()` 会同时校验：字段齐全、id 唯一、`STAGE_ORDER` 与 `TOOLS[*].stages` 完全一致、每 stage 3–N 条）。

| # | id | path | 存在 | `--help` rc | engine 层 |
|---|---|---|---|---|---|
| 1 | distill_knowledge | scripts/distill_knowledge.py | ✅ | 0 | - |
| 2 | card_doctor | scripts/card_doctor.py | ✅ | 0 | - |
| 3 | explore | scripts/explore.py | ✅ | 0 | - |
| 4 | design_space | scripts/design_space.py | ✅ | 0 | - |
| 5 | check_means | scripts/check_means.py | ✅ | 0 | - |
| 6 | check_expect | scripts/check_expect.py | ✅ | 0 | - |
| 7 | isa_probe | scripts/isa_probe.py | ✅ | 0 | - |
| 8 | measure_mode | scripts/measure_mode.py | ✅ | 0 | - |
| 9 | ablate | scripts/ablate.py | ✅ | 0 | ✅ `Plugins/ops/engine/ablate.py` 存在 |
| 10 | check_diagnosis | scripts/check_diagnosis.py | ✅ | 0 | - |
| 11 | check_closed_loop | scripts/check_closed_loop.py | ✅ | 0 | - |
| 12 | compare_bench | scripts/compare_bench.py | ✅ | 0 | - |

**STAGE 覆盖**：`no_candidate` 5 条 / `has_candidate` 4 条 / `has_champion` 5 条，与 `STAGE_ORDER` 逐项一致（`check()` 强制）。

**`when` 与行为一致性（抽查 3 条，读 docstring 核对）**

| id | `what` / `when` | docstring 实际用途 | 一致？ |
|---|---|---|---|
| distill_knowledge | 「从账本蒸馏历史最好成绩」/「status 说共记录 0 条时判断有没有历史」 | 从 `<card>/runs/loop/*.jsonl` 蒸馏 `knowledge/best_known.json`，明确写「修：本轮没账本≠没有历史」 | ✅ |
| check_expect | 「候选的 expect 必须是数值」/「还没确认 expect 能被机器校验」 | 「`calibrate.py` 要算预测 vs 实际比值，前提 expect 能解析成数；实测 7 条记录 0 条可校准」 | ✅ |
| compare_bench | 「两份 bench_std 是否可比」/「还没确认是不是同一件事」 | 「只认五元组，缺一即拒收；2026-12-01 三臂表三列都有数但没有一列可比」 | ✅ |

**小注（P2）**：`ablate` 的 `cmd` 含 `--spec ...` 占位符、`compare_bench` 的 `cmd` 用 `A.json B.json` 占位——作为「模板命令」可接受，但不是可直接粘贴执行的命令；`isa_probe` 的示例参数路径 `/opt/dtk/lib/hipblaslt/library/extop_gfx928.co` **实测存在**。

---

## 4. 分级问题清单

### 🔴 P0（会导致 agent 用不了 / 用在错的）—— **0 条（C2 时点）**

历史 P0 均已修复并复核：`ALLOWED_TOOLS` 缺 `Skill`（✅ 现有）；4 个 SKILL.md `name` ≠ 目录名（✅ `59cd968` 修复，C2 实测 25/25 可见）。

> 审计期间曾出现 2 个**事故级**问题，均在 C2 前由并发 agent 修复，未留到收尾：
> 1. `gate_check.py` 被删的瞬间，旧的 `c.py` 仍把 PreToolUse 指向它 → 若先删脚本再改 `c.py`，C 臂每个 Bash 调用都会因 `python3 <缺失文件>` 以 **rc=2** 退出而被判为 BLOCK（全臂卡死）。实际两个改动落在同一提交窗口（18:30 删、18:31 改 c.py），C2 probe 验证正常。
> 2. 两个 PreToolUse hook 同挂（C1 实测），已合并为 1 个。

### 🟡 P1（注册了但重复/冗余，或注册正确但不生效/运行期会崩）

| # | 问题 | 位置 | 证据 | 影响 |
|---|---|---|---|---|
| 1 | **`ALLOWED_TOOLS` 在真实启动模式下不生效**：`--dangerously-skip-permissions` 与 `--allowedTools` 同时传，bypass 模式下白名单形同虚设；且 `launch.py` 头部注释声称「不用 bypassPermissions」，与代码矛盾 | `harness/launch.py:14`（注释）/ `:775`（参数） | probe4：非白名单工具 `WebFetch` 被调用且返回 `is_error=False`；init `permissionMode=bypassPermissions`, `tools=27` | 三臂工具条件实际不受控，实验可比性被削弱 |
| 2 | **`loop.py queue` 对缺 `tag` 的记录崩溃（`KeyError:'tag'`）**，并经 `ops_gate` 的 C 门被误诊为「方向预算违规」→ **误拦全仓 `git commit`** | `engine/loop.py:2307`（`cmd_queue`）、`read_records():671`、`scripts/opgate_checks.py:160-169` | 18:26 实测 `KeyError: 'tag'` + rc=1；C2 直跑 `git commit` 仍被 rc=2 拦下且理由含该 traceback | 账本一条脏记录 → 全仓提交被锁 + 误导性诊断 |
| 3 | **5 个嵌套 skill 不注册**（`dcu-coding-skill/skills/*`），但上层 SKILL.md 称它们是「五个子 skill」 | `Plugins/dcu-operators/skills/dcu-coding-skill/skills/` | probe3（全 8 插件）只列出 `dcu-operators:dcu-coding-skill`，无 5 个子 skill；`dcu-coding-skill/SKILL.md:61` | agent 按说明找不到这 5 个 skill |
| 4 | **`ops_gate.py` 的 C 门仍走 deprecated shim** `skills/op-optimize/loop.py` 调 `queue` | `scripts/opgate_checks.py:160`；`ops_gate.py:41` 的 HELP 文案同样指向 shim | 阻断原因里出现 `[deprecated] 已迁到 engine/loop.py` + `runpy` traceback | 多一层间接；引擎崩溃被误报成「方向预算违规」；文档命令指向弃用入口 |
| 5 | **C1：两个 PreToolUse hook 同挂**（`gate_check.py` + `ops_gate.py`），同一次 Bash 两者都 fire | C1 `harness/arms/c.py` settings；`Plugins/ops/hooks/hooks.json` | probe2 debug：`gate_check 52ms` → `ops_gate 60ms` | **C2 已修复**（gate_check 删除、逻辑并入 ops_gate、c.py 去掉额外 hook）；列在此仅为留痕，不计未决 |

### 🟢 P2（孤儿但无害 / 文档陈旧 / 冗余）

| # | 问题 | 证据 | 备注 |
|---|---|---|---|
| 1 | 其余 3 条启动路径 allowlist 不一致：`instrument/claude_agent.sh` **缺 Skill**；`scripts/coordinate.py` 缺 Skill/TodoWrite；`skill_eval.py` 故意只读 | 见 L1 表 | 前两者无代码调用方（仅 handoff 文档提及），属沉睡风险 |
| 2 | `docs/ARCH-SUMMARY.md:38` 仍写 `ALLOWED_TOOLS = Bash, Read, Write, Edit, Glob, Grep, TodoWrite`（**无 Skill**），与同文件第 50 行「本轮已修：加 Skill」自相矛盾 | grep | 陈旧文档 |
| 3 | `ops_gate.py:41` 的 HELP 仍让用户跑 deprecated shim | 代码 | 与 P1-4 同源 |
| 4 | 8 个 plugin-root `SKILL.md` + 1 个仓库根 `SKILL.md` 不注册为 skill（设计如此），其中 `dcu-env` 名字与 `skills/dcu-env` 重复 | L2 解析 | 无实际冲突 |
| 5 | 2 个 skill 的 `description` 只有 14 字符（`dcu-topology`、`dcu-inference-optimization`） | L2 统计 | 非空，不丢 |
| 6 | `test_hook_assembly.py` **不覆盖** `hooks.json` 的两条注册（只测 settings hook + ALLOWED_TOOLS） | 读测试 + 123 passed | 插件 hooks.json 改坏时 CI 抓不到 |
| 7 | `next` 退出码白名单不含新 action（`ablate`/`diagnose`…）→ 返回 1（=收敛）但实际有下一步 | `engine/loop.py` `cmd_next` 末行 | 脚本化调用方可能提前停 |
| 8 | 测试产物/临时文件污染仓内目录：18:23 `Plugins/ops/skills/zz-flow-run-*`（~18:28 自愈）；C2 工作树有怪文件 `"no tests collected in 0.00s\""`；opbench 有未跟踪 `tasks/moe-layer-l1-opt/` | `git status` | 期间会让 `check_skill_names.py` rc=1、被插件扫描到 |
| 9 | 12 条历史死链在 `docs/deadlink-baseline.json`（故意不清零） | `doc_cmd_check` 输出 | 设计如此，仅记录 |
| 10 | C2 新增 1 条死链（并发 agent 正在写的 handoff 文档） | `updates/handoff/PLAN-CONSOLIDATE-2026-12-02.md:90` | 定稿前修掉即消失 |

---

## 5. 验收自查

- [x] 六层全部覆盖（L1–L6），无跳过
- [x] 每个「注册正确」结论都贴了命令 + 输出（附录 A）
- [x] 每个孤儿/死链/重复结论都有 grep 或门禁输出证据
- [x] 实测：`--debug=hooks` 抓到真实运行的 hook 清单（C1 两条 / C2 一条）；真实 `claude -p` 会话抓 init 事件核 skill/tool 注册；`--help` 全跑；15 卡 × 5 命令实跑
- [x] 报告注明审计时刻 HEAD + 未提交改动清单（§0）
- [x] **只读**：除本文件外未改任何代码/配置。
      唯一审计副作用：按协议直跑 `ops_gate.py` 时，它**按自身设计**往 `runs/ops-gate.jsonl` 追加了 3 条运行日志
      （`**/runs/` 在 `.gitignore:5`，非跟踪文件），除此之外无写入。

---

## 附录 A · 核实命令与关键输出

### A1 · L1 白名单

```bash
# 声明
$ grep -n "ALLOWED_TOOLS" -A3 /workspace/toolkit-opbench/harness/launch.py
71: ALLOWED_TOOLS = ("Bash", "Read", "Write", "Edit", "Glob", "Grep", "TodoWrite",
72-                 "Skill")

# 是否真的传给 CLI
$ grep -n "allowedTools\|dangerously" /workspace/toolkit-opbench/harness/launch.py
771:        "--allowedTools", *ALLOWED_TOOLS,
775:        "--dangerously-skip-permissions",

# 真实会话 init 事件（probe，tsoc.env）
INIT: skills=41 tools=27 permissionMode=bypassPermissions
TOOLS: ["Task","Bash","CronCreate",...,"Skill",...,"WebFetch","WebSearch","Workflow","Write"]

# 反证：非白名单工具可执行（opb_c + bypass + 同一 ALLOWED_TOOLS）
TOOL_USE: WebFetch | {"url": "https://example.com", "prompt": "What is the page title?"}
TOOL_RESULT is_error=False: "Unable to verify if domain example.com is safe to fetch..."
```

### A2 · L2 Skill 注册

```bash
$ python3 -I scripts/check_skill_names.py
[ok] 所有 SKILL.md 的 name 都与目录名一致          # rc=0

$ git ls-files | grep -c 'SKILL\.md$'
169
# name!=dirname 仅：SKILL.md (root) name='dcu-toolkit-open'  → 包级，非插件 skill
# description 缺失 0；<20 字符 2；frontmatter 缺失 0；插件孤儿 0
```

```text
# probe：只装 ops（= C 臂配置）
skills n=41   → 25 个 ops:op-* 全在（含 op-moe-layer-l1 / op-gated-add / op-silu-mul / op-moe-gating-curated）
plugins: [{"name":"ops","path":".../Plugins/ops","source":"ops@inline"}]

# probe：装全部 8 插件
skills n=171  = 155 真 skill + 16 内置
数学：169 − 9(plugin-root+root) − 5(嵌套) = 155   ✅ 0 丢弃
```

### A3 · L3 Hook

```bash
# 声明
$ cat Plugins/ops/hooks/hooks.json     # SessionStart→ops_session_start.py ; PreToolUse(Bash|Write|Edit)→ops_gate.py
$ ls Plugins/ops/hooks/*.py
ops_gate.py  ops_session_start.py  (C1 时还有 gate_check.py，C2 已删)

# C1：同一次 Bash 调用，两条 PreToolUse 都跑
[DEBUG] Hooks: PreToolUse:Bash [python3 .../hooks/gate_check.py] finished with status 0 (52ms)
[DEBUG] Hooks: PreToolUse:Bash [python3 .../hooks/ops_gate.py] (plugin ops@inline) finished with status 0 (60ms)

# C2：复刻最终 c.py 配置，只剩一条 PreToolUse
[DEBUG] Hooks: SessionStart:startup [python3 /tmp/probe5/skill/Plugins/ops/hooks/ops_session_start.py] ... status 0 (58ms)
[DEBUG] Hooks: PreToolUse:Bash [python3 /tmp/probe5/skill/Plugins/ops/hooks/ops_gate.py] ... status 0 (55ms)
plugins: [('ops','ops@inline'), 3 builtin]   skills n=41   tools n=27

# 协议直跑（最终 ops_gate.py）
Bash ls -la                      → rc=0（放行）
Bash .../bench/ab.py             → rc=2 {"decision":"block","reason":"ops-gate 拦下了 run_bench_bypass..."}
Bash 'git commit -m x'           → rc=2（理由误报，见 P1-2）
空 stdin                          → rc=0（fail-open）
SessionStart                     → rc=0，additionalContext 1042 字符，含 loop.py

$ python3 -m pytest Plugins/ops/hooks/ -q
123 passed in 2.98s
```

### A4 · L4 子命令

```text
add_parser 声明：22（C1: 21）    handler dict：22（C1: 21）
declared but NO handler: NONE    handler but NOT declared: NONE
全部 handler 函数已定义（cmd_status ... cmd_ablate / _cmd_do / lambda:_engine(...)）

$ for c in <22 个子命令>; do python3 -I .../engine/loop.py $c --help; done
→ 22/22 rc=0（do rc=0；nosuchcmd rc=2）

# 15 张卡 × 5 命令
queue 15/15 rc=0 · status 15/15 · enumerate 15/15 · next 15/15 rc=1(设计)
diagnose 1×rc=0 + 14×rc=2（设计：缺 roofline.json 拒绝）

# C1 18:26 崩溃复现（瞬时脏数据触发）
KeyError: 'tag'  @ engine/loop.py:2307  cmd_queue  done = {r["tag"] for r in read_records(a.card)}
```

### A5 · L5 脚本

```bash
$ git ls-files scripts/ | grep -c '\.py$'
88        # 83 顶层 + 5 templates/specs

# 引用覆盖（0 孤儿）：其他脚本 86 / docs 84 / updates 74 / 插件代码 68 / 插件文档 44 / SKILL.md 24 / CI 12 / 入口文档 7

$ python3 -I scripts/doc_cmd_check.py --baseline docs/deadlink-baseline.json ; echo rc=$?
扫描 813 个 md；死链 25 条；跳过占位符 40 条
基线内 12 条，新增 1 条
NEW-DEAD updates/handoff/PLAN-CONSOLIDATE-2026-12-02.md:90  .../loop.py
rc=1

$ python3 -m pytest Plugins/ops/tests/test_doc_links.py -q
8 passed in 0.08s
$ python3 -I scripts/card_sync.py --check
✓ 5 个位置一致（只检查，未写）
```

### A6 · L6 toolbox

```bash
$ python3 -I Plugins/ops/engine/loop.py -C /tmp/nonexistent-card toolbox --check
[ok] TOOLS 12 条，path 全部存在            # rc=0

# 12/12 条：
#   path 全部 exists=True；python3 -I <script> --help 全部 rc=0
#   ablate 的 engine 层 Plugins/ops/engine/ablate.py 存在
# STAGE：no_candidate 5 / has_candidate 4 / has_champion 5，与 STAGE_ORDER 一致

# when 一致性抽查 3/3：
#   distill_knowledge  「from runs/loop → knowledge/best_known.json」✅
#   check_expect       「expect 必须是数值，否则 calibrate 不可用」✅
#   compare_bench      「只认五元组，缺一即拒收」✅
# isa_probe 示例参数 /opt/dtk/lib/hipblaslt/library/extop_gfx928.co 实测存在
```

### A7 · 审计用 probe 的环境说明（可复现）

- 远程：`ssh root@10.20.100.15` → `docker exec -i qwen38-yuebin-dflash2`
- Claude CLI：`/opt/opbench-node/bin/claude` → `2.1.332 (Claude Code)`
- 鉴权：`/workspace/tsoc.env`（`ANTHROPIC_BASE_URL` + `ANTHROPIC_AUTH_TOKEN`），模型 `deepseek-v4.1-flash-1017`
- 探针一律跑在 `/tmp/probe*/`，用 `opb_c` 用户 + `--dangerously-skip-permissions`（复刻 C 臂），**不触碰仓库**
- `--debug=hooks --debug-file <path>` 抓 hook 装载/执行；`--output-format stream-json --verbose` 的 init 事件给 `tools` / `skills` / `plugins` / `permissionMode`
