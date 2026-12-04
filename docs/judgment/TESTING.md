# TESTING · 四层测试体系（L0 / L1 / L2 / L3）

> **核心口诀：如果这个问题不需要 Claude 开口就能回答，就不要让 Claude 开口。**
>
> 测试分层的唯一判据是「要不要花 token 让模型回答」。能由脚本回答的问题
> （解析对不对、文件在不在、退出码是不是 2）一律进 L0/L1/L2；只有「真实模型
> 会不会按流程做事」才进 L3。反着用 —— 拿 L3 去测一个 `assert os.path.isfile`
> 能回答的问题 —— 就是把钱烧在语义检查上，而且一次跑 40 分钟。

> 2026-12-02 立项背景（见 `docs/ARCH-SUMMARY.md`）：我们原来只有「176 个
> pytest」这一层，没分层、缺「已知会错 fixture 必须被拒」的负例；Hook 刚有
> 第一个成员（`Plugins/ops/hooks/ops_gate.py`），没有 L1/L2 覆盖。
> 本文档把四层定下来，并给出每层的命令、成本与现有覆盖。

**目录**

- [1. 四层总览](#1-四层总览)
- [2. L0 · 脚本自测](#2-l0--脚本自测)
- [3. L1 · Hook 协议契约（不调模型）](#3-l1--hook-协议契约不调模型)
- [4. L2 · 装配验证（不调模型）](#4-l2--装配验证不调模型)
- [5. L3 · 真模型流程（付费层）](#5-l3--真模型流程付费层)
- [6. CI 执行顺序（从便宜到贵）](#6-ci-执行顺序从便宜到贵)
- [7. 现有「176 个 pytest」归类](#7-现有176-个-pytest归类)
- [8. 负例纪律与变异验证](#8-负例纪律与变异验证)
- [9. 环境要求](#9-环境要求)
- [10. 维护指引（新增测试放哪里）](#10-维护指引新增测试放哪里)
- [11. 已知欠账（2026-12-02）](#11-已知欠账2026-12-02)

---

## 1. 四层总览

| 层 | 测什么 | 调模型吗 | 成本 | 命令 | 现有覆盖（2026-12-02 实测） |
|---|---|---|---|---|---|
| **L0** | 脚本纯函数 / 静态契约 / 数据与文档一致性 | ❌ 否 | 免费；毫秒～分钟级 | `python3 -m pytest Plugins/ops -q` | **1459 例**（2026-12-02 实测收集，含并行任务新增；hook 三文件另列） |
| **L1** | Claude Code Hook 协议契约（stdin 形状 / 退出码 / decision JSON / 失败开放） | ❌ 否 | 免费；**秒级** | `python3 -m pytest Plugins/ops/hooks/test_hook_protocol.py -q` | **37 例**（`hooks/test_hook_protocol.py`） |
| **L2** | 装配：settings / matcher / 路径存在 / 工具白名单 / 知识库 / 产物链顺序 | ❌ 否（scripted，不调模型） | 免费；**秒级**（约 2.4s，含 38MB 拷贝） | `python3 -m pytest Plugins/ops/hooks/test_hook_assembly.py -q` | **20 例**（`hooks/test_hook_assembly.py`）+ 流程测试 `tests/test_workflow_chain.py` |
| **L3** | 真实 Claude 是否加载 Skill、是否按流程走、三臂对比；**agent 是否真的采了 PMC** | ✅ **是** | **付费**：API token（历史单臂约 $5 量级；PMC L3 是极小分析题，约 $0.1–0.3/次）+ GPU 墙钟 | 三臂：`cd /workspace/toolkit-opbench && python3 -m harness.launch --task <任务> --arm C`；PMC：`OPS_L3=1 python3 -m pytest Plugins/ops/tests/test_perf_l3_real_claude.py -q -s` | 三臂跑批 A/C/D（非 pytest）+ **PMC L3（2026-12-02 新增）** |

一句话记住四层的边界：

- **L0 = 逻辑对不对**（给定输入，函数返回什么）；
- **L1 = 接线对不对**（Claude Code 触发 hook 的那条 stdin/退出码通道）；
- **L2 = 装配对不对**（配置里挂的东西是否真的存在、真的被传下去、真的能拦）；
- **L3 = 模型对不对**（只有「模型会不会主动做某事」才值得开模型）。

---

## 2. L0 · 脚本自测

**测什么**

- 引擎纯函数与契约：`loop.py` / `iterate.py` / `ablate.py` / `ledger.py` /
  `claim` 五项审计 / 六道门 / `paired` / `floor` 等；
- 数据与文档一致性：`op-atlas` 卡索引、`opmanifest`、`entry_contract`、
  `json_contract`、`results_schema`、`doc_links`、`version_single_source`；
- Hook 的**判定逻辑**：`scripts/opgate_checks.py::Checks` 的检查函数（G/H 两条
  流程规矩也在其中）+ `ops_gate._worth_checking` 预筛，直接断言返回值（59 例，见下）。

**不调模型、不需要 GPU、不需要网络。**

**命令**

```bash
# 全量 L0（pytest.ini 的 testpaths 就是 Plugins/ops）
python3 -m pytest Plugins/ops -q

# 只看 hook（L0 59 + L1 37 + L2 27 = 123 例，约 3s）
python3 -m pytest Plugins/ops/hooks/ -q

# 单文件
python3 -m pytest Plugins/ops/tests/test_loop.py -q
```

**覆盖重点：`Plugins/ops/hooks/test_ops_gate_rules.py`（59 例）**

`ops_gate.py` 是**唯一**的 PreToolUse hook；其中两条流程规矩（G/H，2026-12-02
从 `gate_check.py` 合并进来、原 hook 已删），L0 直接测判定：

| 规矩 | 已知会错的 fixture（真实违规形态） | 期望 |
|---|---|---|
| ① 测量只能走 `loop.py` | 直接跑 `bench/ab.py` / `acc_probe.py`（含 `&&`、`;`、引号、绝对路径、`bash -lc`、管道） | exit 2 + 「禁止直接调用测量脚本」 |
| ② 优化实验前要有 roofline | `direction=optimization` 且缺 `roofline.json` / `layer=unknown` / `layer=measured` / 坏 JSON / 自造 layer | exit 2 |
| ② 豁免 | `direction=baseline` 且没有 roofline | exit 0 |
| ② 放行 | `layer=implementation/compute/memory/...`（已知枚举） | exit 0 |
| 退化输入 | 空事件 `{}` / 无 `tool_input` / 空 stdin | exit 0（没有动作可判，不能锁死会话） |
| 坏 stdin | 非 JSON stdin | exit 2（失败关闭：门禁自己坏了不能静默放行） |
| 参数形态 | `-C <卡>` 与 `-C=<卡>` 都要解析出卡路径 | 两种写法同样判 |

**负例纪律**：每个 BLOCK 用例的输入都是「已知会错」的真实违规形态，漏放行立刻红；
`TestAssertionsReallyRed` 再把断言助手本身拿反例跑一遍（放行当阻断断言必须抛
`AssertionError`），证明断言不是永真装饰。

---

## 3. L1 · Hook 协议契约（不调模型）

**测什么** —— `Plugins/ops/hooks/test_hook_protocol.py`（37 例），全部走真子进程
（stdin → 退出码 → stdout/stderr），不 mock，测的就是 Claude Code 触发 hook 的那条路：

| 契约 | 断言 | 防什么回归 |
|---|---|---|
| 阻断 | `exit=2` + stdout `{"decision":"block","reason":...}` + stderr 也带原因 | 纯函数对、main() 接线错 → 线上不生效 |
| 放行 | `exit=0`，stdout/stderr 都不出现 decision | 放行也拦 / 输出误导客户端 |
| 事件路由 | `hook_event_name != "PreToolUse"` ⇒ 一律放行 | 在 PostToolUse 上拦已跑完的命令 |
| 缺事件名 | 默认按 PreToolUse 处理（fail-closed） | 客户端不传事件名 → 主保护失效 |
| `tool_input` 形状 | 是字符串时：普通命令不崩，违规命令照样拦 | 非常规客户端/别的工具把 hook 打崩或绕过 |
| 非事件 stdin | 空 / `null` / 数组 ⇒ **不能 exit 2** | 把「没有事件」误判成动作而锁死 |
| 坏 stdin | 非 JSON ⇒ **exit 2 失败关闭** | 解析异常被当放行（ops_gate 既有设计） |
| 命令形态 | matcher=Bash 下 `&&`、`;`、引号、绝对路径、管道都要命中 | 正则只认一种写法就漏 |
| 退出码集合 | 合法事件只允许 0 / 2 | 别的码 = hook 出错被当放行，门禁静默失效 |

**命令**

```bash
python3 -m pytest Plugins/ops/hooks/test_hook_protocol.py -q   # 约 0.5s
```

**不需要 GPU / 网络 / API key。**

---

## 4. L2 · 装配验证（不调模型）

L2 回答的不是「逻辑对不对」，而是「配置里挂的东西真的接上了吗」。两块：

### 4.1 Hook 装配 —— `Plugins/ops/hooks/test_hook_assembly.py`（27 例）

被测对象是三臂执行器的 `harness/arms/c.py::stage_files(tmpdir)`（在
`/workspace/toolkit-opbench`，与本仓库同级；用 `OPBENCH_ROOT` 覆盖路径）。
它在每个臂的 cwd 里生成 `skill/` 副本 + `.claude/settings.local.json` + `CLAUDE.md`。

| 断言 | 防什么回归 |
|---|---|
| 调 `stage_files(tmpdir)` 生成 settings | 装配代码本身跑不起来 |
| `settings.local.json` 启用 ops，且 `extraKnownMarketplaces` 指向**本臂 cwd 的 `skill/` 副本** | 回落到全局 marketplace（实测是 `/tmp/opbench-skill` 12-01 旧副本）→ SessionStart 注入旧引擎路径 |
| `settings.local.json` 里**没有** `hooks` 段 | 重新挂第二个 PreToolUse hook → 与插件 ops_gate 同时 fire |
| staged 副本 `hooks/hooks.json`：PreToolUse **有且只有一个** hook；command 展开 `${CLAUDE_PLUGIN_ROOT}` 后指向存在的 `ops_gate.py` | 路径写死/写错/两个 hook 并存 → 门禁失效或重复 |
| `gate_check.py` 在仓库与 staged 副本里都必须不存在 | 文件还在 → 以后又被挂回去 |
| `hooks.json` 的 SessionStart 仍指向 `ops_session_start.py` | 只顾合并 PreToolUse，把入口注入弄丢 |
| `launch.py` 源码 `ALLOWED_TOOLS` 含 `"Skill"`（AST 解析），且 `*ALLOWED_TOOLS` 真的传给 `--allowedTools` | 2026-12-02 根因复现：168 个 SKILL.md 写好但 Skill 工具没注册（550 次工具调用 0 次加载） |
| `SKILL.md` 数量 > 100（仓库 168 个；staged 副本同量级） | ignore 规则太狠 / 知识库被搬空 |
| 用 settings 里那条 command 跑真进程：直跑 bench ⇒ exit 2；baseline ⇒ exit 0；优化缺 roofline ⇒ exit 2 | 配置路径对、文件在，但装配后行为不对 |
| **变异验证（in-memory，不碰仓库文件）**：删 PreToolUse / 改 matcher / 加第二个 hook / settings 里重挂 hooks / marketplace 指错 / 改不存在路径 / 去掉 `"Skill"` / 知识库计 0 ⇒ 断言助手必须抛 `AssertionError` | 断言写太松，坏装配也能绿 |

> **跨仓库前置**：L2 需要同级的 `toolkit-opbench`（`OPBENCH_ROOT` 可覆盖）。
> 找不到时测试**报错而不是 skip** —— 装配缺了是事故，不是「环境不支持」。

### 4.2 流程测试 —— `Plugins/ops/tests/test_workflow_chain.py`

测产物链的**顺序**（定口径 → 复现基线 → 定位瓶颈 → 列候选 → 单实验 → 记账），
用 scripted/fake 输入，不调模型。归 L2：它同样在问「装配出来的流程顺序对不对」，
而不是「模型会不会自己这么做」。**该文件由并行的流程测试任务落地，本文档按层归位。**

### 4.3 顺带一提：opbench 侧 `--dry-run`

`harness.launch --dry-run` 只展开 cwd、生成命令、写 attempt meta，不调模型 ——
也是 L2 级别的装配冒烟（可用来确认 C 臂 cwd 里的 hook/skill/CLAUDE.md 都出现了）。

**命令**

```bash
python3 -m pytest Plugins/ops/hooks/test_hook_assembly.py -q   # 约 2.4s
```

---

## 5. L3 · 真模型流程（付费层）

**测什么** —— 只有这类问题值得让 Claude 开口：

- 加了 `Skill` 工具后，C/D 臂**会不会真的调用 Skill**（历史 8 个会话、约 550 次
  工具调用里 0 次）；
- hook 挂上后，agent **会不会真的被拦住**（不绕过 `loop.py` 直跑 bench）；
- 三臂（A 裸 CC / C 带插件 / D SkillHub）在同一题、同一预算下的 Δ；
- 产物是否按链产出（`results/bench_std.json` → `report.md`，且数字过 `claim` 审计）。

**成本**：API token 按量计费（历史实测单臂约 $5 量级）+ GPU 墙钟（默认
`--budget 1800` 秒/臂）。**不要在无卡机器上跑。**

**命令**（在 `/workspace/toolkit-opbench`，需要 GPU + `claude` 登录态 + API key）

```bash
# 单臂单题（先做这个：验证 Skill 路径通不通，再谈三臂）
python3 -m harness.launch --task moe-gating-l1 --arm C --budget 1800

# 一轮多题（run_arm.sh <ARM> <DEV>）
./run_arm.sh C 0

# 改实验条件（如白名单）后必须三臂一起重跑，否则 Δ 不可用
```

**纪律**：L3 是「合并前/发版前」档，不是每次提交都跑；能用 L0–L2 回答的问题
不许下沉到 L3。

### 5.1 PMC L3：agent 是否真的采了 PMC（2026-12-02 新增，pytest）

业主 2026-12-02 追加的硬验收：「得让他通过跑 claude 实测一下真正跑到了 PMC 分析，
不是我们单元测试」。

**为什么单列**：本仓 `scripts/pmc.py` / `pmc_probe.py` / `op-profiling/tools/pmc_collect.py`
三件都在，但 `harness/arms/c.py` 的 CLAUDE.md 里 grep `pmc|hipprof|profiling` = 0 命中
⇒ 真实优化会话里 agent **从不知道有 PMC**（和「Skill 没注册」同一个病）。
单元测试只能证明「函数能跑」，证明不了「agent 会调用」，所以必须真开一次模型。

```bash
# 默认 skip（不烧钱）。只在改动了 PMC 采集链路 / op-profiling 文案后跑一次：
OPS_L3=1 python3 -m pytest Plugins/ops/tests/test_perf_l3_real_claude.py -q -s
```

**成本**：单次约 **$0.1–0.3、2–10 分钟**（最小分析题；§5 的 $5 量级是完整优化题）。
每次会话带 `--max-budget-usd 0.5` 封顶；主会话超时（默认 300s，`OPS_L3_TIMEOUT` 可调）
还没写出 `evidence.json` 时，会用一条**针对性续跑**（只补写 evidence，默认 240s，
`OPS_L3_FOLLOWUP_TIMEOUT`）——模型单轮没做完是常态，续跑是「补最后一步」，不是重做。
需要 `/opt/opbench-node/bin/claude` + 用户 `opb_c` + 一份 `/tmp/opb-env-opb_c-*` 环境文件
（含 `ANTHROPIC_*`，可用 `OPS_L3_ENV_GLOB` 覆盖）。**默认不进 CI**。

**判据（全部看 transcript，不看模型自述）**：

- `~/.claude/projects/<slug>/*.jsonl` 里出现同时含 `hipprof` 与 `--pmc` 的 Bash 调用；
- workspace 里有 `evidence.json`：`tool == "hipprof"`（不许是 xprof——本机没有）、
  `source_csv` 存在、`kernels[].lds` 是 PMC CSV 里的真实数字（>0，且 `wave_size=64`）；
- 证据归档到 `runs/l3/pmc-claude-<ts>/`（`runs/` 是 gitignored 运行态目录）。

**失败时不许伪造**：把 transcript 路径写进断言信息，如实报「文档改了但 agent 仍未调用」。

### 5.2 GPU 用例与 marker 约定

- 需要真 GPU 的用例标 `@pytest.mark.gpu`，无卡时在用例内**声明式 skip**
  （`torch.cuda.is_available()` 为假即 skip）——这是 task-24 对采卡类用例的明确要求；
- 但**工具不可用不是 skip**：本机 `xprof/xcompute/xcu` 不存在时，XCompute 用例
  **必须断言**「明确报不可用 + 落 `explicit-unavailable` 证据」（`tool` 为 null），
  不许静默跳过、不许拿别的工具冒充；
- `@pytest.mark.l3` 的用例默认 skip（`OPS_L3=1` 才跑）；两个 marker 已登记进
  `pytest.ini`，不再触发 `PytestUnknownMarkWarning`。

---

## 6. CI 执行顺序（从便宜到贵）

| 档位 | 什么时候 | 命令 | 成本 | 跑什么 |
|---|---|---|---|---|
| **① 秒级快档** | 每次提交（pre-commit，或 CI 第一步） | `python3 -m pytest Plugins/ops/hooks -q` | **3.0s**（实测 123 passed） | L0 hook 判定 59 + L1 37 + L2 27 |
| **② 免费全量档** | 每次 push / CI | `python3 -m pytest Plugins/ops -q` | 约 6 分钟，免费 | 全量 L0（实测 1450 passed + 9 skipped） |
| **③ 付费合并档** | 合并前 / 发版前 / 改实验条件后 | 单臂验证 → 三臂跑批（见 §5） | 数十分钟 + token | L3（模型到底会不会按流程走） |
| **④ 按需** | 改动 `Plugins/dcu-*` 时 | 手动跑对应插件的测试 | 免费 | 71 个 dcu-* 测试文件（不在默认 `testpaths`） |

规则：

1. **先跑 ①，绿了才跑 ②**；② 里既有欠账（见 §9）与本轮新增无关，先看
   `short test summary info` 是不是同一个已知失败集；
2. ③ 必须基于全部免费档全绿 + 单臂验证通过，否则三臂重跑是白烧钱；
3. 任何「这条断言能不能用脚本回答」的疑问，先按口诀下沉一层，不要默认开模型。

---

## 7. 现有「176 个 pytest」归类

**先澄清口径**：`docs/ARCH-SUMMARY.md` 里写的「176 个 pytest」是**测试文件数**
（`find Plugins -name 'test_*.py' | wc -l`），不是用例数。`pytest.ini` 的
`testpaths = Plugins/ops`，默认只收集 ops 插件 —— 2026-12-02 实测收集 **1459 条用例**（含并行任务
新增，数量会继续变）。`find Plugins -name 'test_*.py'` 实测 **181** 个文件：

| 位置 | 文件数 | 层 | 说明 |
|---|---|---|---|
| `Plugins/ops/tests/` | 101 | **L0** | 引擎/契约/账本/门禁/atlas/driver-fake/ingest/forge/文档链接……默认 CI 主仓 |
| `Plugins/ops/skills/*/tests/` | 6 | **L0** | 各 skill 的 adapter 合约测试 |
| `Plugins/ops/hooks/`（本轮新增 3 个） | 3 | **L0 / L1 / L2** | `test_ops_gate_rules.py`(59) / `test_hook_protocol.py`(37) / `test_hook_assembly.py`(27) |
| `Plugins/dcu-perf/` | 59 | **L0** | 域 skill 的静态/单元测试；**不在默认 testpaths**，改该插件时手动跑 |
| `Plugins/dcu-troubleshooting/` | 6 | **L0** | 同上 |
| `Plugins/dcu-operators/` | 3 | **L0** | 同上 |
| `Plugins/dcu-core/` | 2 | **L0** | 同上 |
| `Plugins/dcu-env/` | 1 | **L0** | 同上 |
| **合计** | **181**（2026-12-02 实测；并行任务持续新增） | — | ops 110 + dcu-* 71 |

其它层的文件：

| 文件 | 层 | 说明 |
|---|---|---|
| `Plugins/ops/hooks/test_hook_protocol.py` | **L1** | Hook 协议契约 |
| `Plugins/ops/hooks/test_hook_assembly.py` | **L2** | 装配 + 变异验证 |
| `Plugins/ops/tests/test_workflow_chain.py` | **L2** | 流程/产物链顺序测试（并行任务落地） |
| 三臂跑批（`toolkit-opbench` 的 `harness/`，非 pytest） | **L3** | A/C/D 真模型对比 |

`Plugins/ops/tests/` 里 99 个文件按被测对象可再分：引擎与循环（`test_loop`、
`test_iterate_*`、`test_ablate*`、`test_self_iteration`、`test_self_evolve`、
`test_closed_loop`、`test_resume`…）、账本与审计（`test_ledger`、`test_claim_gate`、
`test_evidence`、`test_caliber_stamp`…）、契约（`test_opmanifest`、
`test_entry_contract`、`test_json_contract`、`test_results_schema`…）、门禁
（`test_ops_gate`、`test_anticheat`、`test_floor_block`、`test_guard`…）、
卡与 atlas（`test_atlas_*`、`test_card_*`…）、driver/fake 与 ingest/forge
（`test_driver_fake`、`test_ingest*`、`test_forge_step`、`test_variant_forge`…）、
文档与版本单一来源（`test_doc_links`、`test_version_single_source`）。
**这些全部是 L0**：不调模型、不需要 GPU。

---

## 8. 负例纪律与变异验证

### 8.1 为什么必须有「已知会错」的 fixture

只测「会通过」的测试是装饰：把实现改坏它照样绿。本仓库的规矩：

1. 每条 BLOCK 规矩都要有**已知违规**的 fixture（真实形态，不是编造），断言必须拦；
2. 断言助手本身要拿反例跑一遍（`pytest.raises(AssertionError)`），证明它真会红；
3. L2 的装配断言要能在**故意改坏的产物**上红（删 PreToolUse / 改 matcher /
   加第二个 hook / marketplace 指错 / 改不存在路径 / 去掉 `"Skill"`）—— 用内存里
   deepcopy 的假配置，**不碰仓库真实文件**；
4. **禁止用 `pytest.skip` 绕过**：环境不满足就红，装配缺失是事故不是「不支持」。

### 8.2 手工变异验证 runbook（验收同款）

```bash
# ① 把退出码协议改坏：BLOCK=2 → BLOCK=0（0 等于门禁失效）
sed -i 's/^BLOCK = 2$/BLOCK = 0/' Plugins/ops/hooks/ops_gate.py
python3 -m pytest Plugins/ops/hooks/ -q
#   实测：19 failed, 104 passed  ← 必须红，红了才说明测试不是装饰
#   （阻断类断言全红：退出码协议被改，门禁等于失效）
git checkout -- Plugins/ops/hooks/ops_gate.py

# ② 还原后必须绿
python3 -m pytest Plugins/ops/hooks/ -q
#   实测：123 passed in 2.99s

# ③ 白名单变异：去掉 "Skill" → L2 的 test_mutation_removing_skill_turns_assertion_red
#    在套件内自动完成（in-memory），无需手工改源码
```

> 2026-12-02 实测记录（`test_ops_gate_rules` 落地后）：改 `BLOCK = 0` 后
> `19 failed, 104 passed`（3.04s）；用备份还原（sha256 `70b11482…` 一致）后
> `123 passed`（2.99s）。

---

## 9. 环境要求

| 层 | Python | GPU | 网络 / API key | 备注 |
|---|---|---|---|---|
| L0 | 3.10+ | ❌ | ❌ | 纯 stdlib + pytest |
| L1 | 3.10+ | ❌ | ❌ | 真子进程跑 hook 脚本 |
| L2 | 3.10+ | ❌ | ❌ | 需要同级 `toolkit-opbench`（约 38MB 拷贝，秒级） |
| L3 | 3.10+ | ✅ DCU | ✅ API key + `claude` 登录态 | `toolkit-opbench` + opbench 用户 |

**L0/L1/L2 在无卡机器上必须能跑** —— 它们只依赖 `python3` 标准库、文件系统和
子进程，不 import torch / 不调 `hy-smi` / 不访问网络。本仓库测试环境：
Python 3.10.12、pytest 9.1.1。

`pytest.ini` 两个固定项别动：`testpaths = Plugins/ops`（默认只收 ops）和
`--import-mode=importlib`（仓库里多张卡有同名 `test_adapter.py`，默认 prepend
模式会互相覆盖，表现为「单独跑通过、全仓收集错误」）。

---

## 10. 维护指引（新增测试放哪里）

| 新增的东西 | 放哪 | 层 | 命名 |
|---|---|---|---|
| 纯函数/静态检查/契约 | `Plugins/ops/tests/` | L0 | `test_<被测对象>.py` |
| Hook 判定逻辑 | `Plugins/ops/hooks/test_ops_gate_rules.py` | L0 | 追加用例，负例 fixture 必须带 |
| Hook 协议/退出码/事件形状 | `Plugins/ops/hooks/test_hook_protocol.py` | L1 | 走真子进程 |
| 装配（settings/白名单/知识库） | `Plugins/ops/hooks/test_hook_assembly.py` | L2 | 断言写成可单测的 `_assert_*` 纯函数 + 变异用例 |
| 流程/产物链顺序 | `Plugins/ops/tests/test_workflow_chain.py` | L2 | scripted，不调模型 |
| 真模型行为/三臂对比 | `toolkit-opbench` + L3 跑批 | L3 | 不写成 pytest（付费且慢） |

三条硬要求：

1. 每个断言上方写一行注释：**这条防的是什么回归**（没有注释的断言 = 没人知道
   它在保护什么，坏了就容易被删）；
2. BLOCK/拒绝类断言必须配「已知会错」的输入，且证明断言在错误实现上会红；
3. 不许 `pytest.skip`；不许「只断言函数被调用」这类不看行为的断言。

---

## 11. 已知欠账（2026-12-02）

- **全量 L0 不是全绿**：`python3 -m pytest Plugins/ops -q` 实测
  1274 passed / **8 failed** / 9 skipped（320.56s，跑在本轮新增用例之前）。
  8 个失败全部在 `Plugins/ops/tests/test_nextstep.py`（`nextstep` 路由规则与
  测试期望不一致，属既有欠账，与本轮测试分层无关）。修掉之前，免费全量档
  只能按「失败集是否与已知一致」判断。
- `Plugins/dcu-*` 的 71 个测试文件不在默认 `testpaths`；直接跨插件收集有
  63 个 import 错误（依赖各自插件运行环境），故未纳入每提交 CI。
- L3 的单臂验证（`Skill` 是否真被调用、hook 是否真拦住）尚未跑 —— 这是
  `docs/ARCH-SUMMARY.md` §7 的关键验收，改实验条件后三臂必须一起重跑。
