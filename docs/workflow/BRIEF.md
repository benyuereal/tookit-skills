# BRIEF —— 卡的「工作简报」：沉淀，不是每次生成

> 业主原话（2026-12-03）：
> 「可以先写好一个 brief.md。另外**怎么从我们的工作中沉淀**一下 brief.md，**不能每次都生成吧**」

一句话：**`knowledge/brief.md` 是一张卡的长期资产，和 `knowledge/best_known.json` 同类 ——
人工区由人写死，机器区每次从**已有数据**重算，同状态两次逐字节相同。**

**目录**

- [1. 为什么需要它（实测数据）](#1-为什么需要它实测数据)
- [2. 分区契约（唯一契约，改这里之前先读）](#2-分区契约唯一契约改这里之前先读)
- [3. 四个 auto 区各写什么](#3-四个-auto-区各写什么)
- [4. 幂等（为什么同状态两次逐字节相同）](#4-幂等为什么同状态两次逐字节相同)
- [5. 泄题纪律（**2026-12-03 业主明确要求，最容易被违反的一条**）](#5-泄题纪律2026-12-03-业主明确要求最容易被违反的一条)
- [6. 用法](#6-用法)
- [7. 接线（三处）](#7-接线三处)
- [8. 数据源（全部只读，不跑 bench、不连 GPU）](#8-数据源全部只读不跑-bench不连-gpu)
- [9. 测试与验收](#9-测试与验收)
- [10. 已知限制（没做到 / 有风险）](#10-已知限制没做到--有风险)

---

## 1. 为什么需要它（实测数据）

wave3（budget 900s）的时间线：`04:59 起步 → 09:53 第一次 run（已过 10 分钟）→ 13:55 预算耗尽`。
**67% 的预算在读文件**，必读合计 **1410 行**：

| 文件 | 行数 |
|---|---|
| `CLAUDE.md` | 167 |
| `task.md` | 98 |
| `auto-iteration/SKILL.md` | 235 |
| `impl.py` / `kernels.py` | 195 / 215 |
| `_common.py` | 315 |
| `bench/ab.py` | 236 |
| `candidates.yaml` | 124 |
| `roofline.json` | 178 |
| `contract.yaml` + `best_known.json` | 100 |

实际读了 **2786 行（2 倍）**。更糟的是 **预算加倍后结果反而变差**：

| 臂 | budget | 交付 | pub-2048 |
|---|---|---|---|
| wave3 | 900s | 自己写的 `scripts/moe_impl.py` | **0.1772** ✅ |
| 本轮 | 1800s | `baselines/impl.py`（基线自己） | **0.1946** ❌ |

信息越多它读越久 —— **信息过载是真的**。所以要用一份 ≤80 行的简报替代「通读」，
并且**这份简报必须逐轮变准，而不是每轮重新生成一份摘要**（会漂、会漏、会丢掉上一轮的结论）。

---

## 2. 分区契约（唯一契约，改这里之前先读）

```markdown
# <卡名> 工作简报

<!-- auto:begin summary -->
（机器：当前最强 / 账本规模 / 分析层记录 / 候选与口径 / 变体清单）
<!-- auto:end summary -->

## 这张卡是什么（**人工维护**）
（人：算什么、流水线、起点是哪个实现。机器一个字都不碰）

<!-- auto:begin reusable -->
（机器：上一轮成果 + 怎么用 + 起点不是终点）
<!-- auto:end reusable -->

<!-- auto:begin tried -->
（机器：从 strategy_memory 同步的 ineffective/failed 负知识）
<!-- auto:end tried -->

<!-- auto:begin rounds -->
（机器：最近 3 轮结论）
<!-- auto:end rounds -->

## 怎么改（**人工维护**）
（人：先改哪里、什么已经死了、验收口径）
```

### 硬约束

| # | 约束 | 由谁保证 |
|---|---|---|
| 1 | `<!-- auto:begin X -->` 与 `<!-- auto:end X -->` **之间**机器可改；**区间外一个字都不许动** | `brief.manual_sha()` 渲染前后比对，不一致**拒绝写入** |
| 2 | **≤ 80 行** | 超过 `LINE_LIMIT` 时 `main` 返回 3、`update_card` 报 `over_limit` |
| 3 | **给人工区留余量**（`MANUAL_HEADROOM = 6`）：auto 区不许吃满上限 | 超过 `LINE_LIMIT - MANUAL_HEADROOM` 时 warn（仍写盘）|
| 4 | 每条结论**可指到证据** | `文件:行号` / `runs/loop/xxx.jsonl:N`，渲染时现算行号 |
| 5 | 四对标记必须**各出现一次且成对** | 缺了直接报错退出，**不猜、不重建** |
| 6 | 老简报只有三对标记时 | `insert_missing_sections()` 自动补一段空 `reusable`，余下不动 |

---

## 3. 四个 auto 区各写什么

### `summary` —— 现在的最强是哪条

要求：**只有一个「当前最强」**。历史 `best_known.json` 的数降级成「参考（旧口径）」，
因为两个"最强"并排，agent 无法判断哪个是准的（2026-12-03 业主审阅指出）。

两条**必需的诚实**：

* 账本里更快、但**不在 `_common.py::VARIANTS`** 的冠军 → 单独标 `⚠️ 当前不可运行，别追它`。
  （真臂踩过：`impl-b` 0.1755 跑不了 → `ablate` 必失败 → agent 从零重写，丢了 0.9% 的差距。）
* 分析层数字一律标 **「分析输出，非定论」**；`pmc_crosscheck` 与叙述矛盾时，
  **只报「两份数据不一致」+ 去哪查，不给结论**（见 §5 泄题纪律）。

### `reusable` —— 上一轮成果，**可直接用、不用自己查**

这一段是全套机制里价值最高的一段。数据来源与因果：

> staged 里多了 `impl-d`（上轮冠军 0.1772）→ agent 花 **14 分钟**搞清「impl-d 是谁、
> 能不能用、怎么注册」（transcript 里被提及 **33 次**，读了 `_common.py` 315 行 +
> `impl-d.py` 23KB）→ **+848s 才第一次 run** → 最后 2 分钟才开始改 → 交默认 `impl-a`（0.1946）。

**结论：把文件丢进 staged 但不说清它是什么，反而拖慢 agent。**

所以这一段必须回答四件事：

1. 上一轮成果是哪个变体、多少 ms、相对基线快/慢多少；
2. **怎么用** —— 完整可复制命令；只说「已注册」等于没说；
3. **已注册 / 未注册** —— 明确写「不用改 `_common.py`」（真臂就在这一步卡了 14 分钟）；
4. **起点不是终点** —— `must_beat` 阈值。不说这条，agent 会「跑一遍 → 交数 → 收工」，
   这正是 `must_beat` 修掉的那个坑（轮 7 交付 10/10 全是基线自己的数，0/10 达标）。

阈值**必须**取自 `tasks/<task>/definition.json` 的 `must_beat`
（= `toolkit-opbench/harness/launch.py::enforce_progress` 的硬判据：交付每个 shape 的
`median_ms` 必须**严格小于**阈值，否则 `status=no_progress`）。
读不到才退回 `best_known` 推算，并**必须标注** `（从 best_known 推算，非任务硬阈值）`——
编一个和判分不一致的阈值比不给更糟。

没有持久化变体时输出 `（无，本轮从基线开始）`，**不留空**。

### `tried` —— 负知识（试过不行的）

从 `knowledge/strategy_memory.json` 的 `ineffective` / `failed` 条目同步，带行号证据。
开头固定一行免责声明：**每条只否定它自己那种改法，不构成「瓶颈是什么」的结论**。

### `rounds` —— 最近 3 轮

轮次规则与 `engine/loop.py::round_stats` **完全一致**（`(card, shape, direction, tag)`
首次出现算一轮），否则 brief 说「9 轮」而 `status` 说「10 轮」—— 两个数打架比没有数更糟。

---

## 4. 幂等（为什么同状态两次逐字节相同）

* 不取 `now()`，所有时间来自数据本身；
* 所有集合排序（变体、失效路线）；
* 轮次去重规则与引擎同源；
* 写盘走 `_write_atomic`（同目录临时文件 + `fsync` + `os.replace`，
  与 `engine/persist.py` 的 B4 冠军持久化同风格）。

验收：连跑两次 → 全文 `sha256` 与人工区 `manual_sha` 都不变。

---

## 5. 泄题纪律（**2026-12-03 业主明确要求，最容易被违反的一条**）

> 「照抄 task.md 的错话『LDS 64KB 卡住』，实际是 VGPR....但是**我们也不要泄题**，
> 告诉 skills 是哪里的问题，**让他自己摸索**」

| | 例子 | 可否写进 BRIEF |
|---|---|---|
| ❌ **正解** | 「瓶颈是 VGPR，该压 VGPR」 | **不许** |
| ❌ **错误结论** | 「LDS 64KB 卡住驻留」（照抄错话） | **不许** |
| ✅ **只报矛盾** | 「`task.md:24` 的说法与 `roofline.json::pmc_crosscheck` 的 PMC 实测值**不一致**，先把两边对一遍再定方向」 | 可以 |
| ✅ **负知识** | 「BK=32 实测慢 2.2%」+ 免责声明「只否定这一条改法」 | 可以 |

判断标准一句话：**可以写「什么试过不行」（省试错），不许写「哪里是瓶颈、该怎么改」（给答案）。**
「发现文档说的和实测不符」本身就是核心能力 —— 给线索、不给结论，反而训练了它。

---

## 6. 用法

```bash
# 首次：用真数据创建（auto 区填实，人工区写骨架，再由人补）
python3 -I scripts/brief.py --card op-moe-layer-l1

# 之后：只更新 auto 区（文件不存在则报错，不新建）
python3 -I scripts/brief.py --card op-moe-layer-l1 --update

# 只看不写 / 机器可读
python3 -I scripts/brief.py --card op-moe-layer-l1 --dry-run
python3 -I scripts/brief.py --card op-moe-layer-l1 --json
```

退出码：`0` = 已是最新（或已写入）；`2` = 参数/数据/标记错误；`3` = 渲染结果超过 80 行。

**「沉淀 > 生成」的字面含义**：`--update` 永不新建 —— 新建只发生在人第一次为这张卡
立简报的时候。自动生成的产物不是「沉淀」，只是又一份要读的文件。

---

## 7. 接线（三处）

### 7.1 staging：`knowledge/brief.md` → `attempt/BRIEF.md`

`toolkit-opbench/harness/launch.py::_stage_card_brief()`：

* 题目 → 卡名映射 `card_for_task()`：① `op-<task_id>` ② 从最长前缀逐段去掉尾巴
  ③ 都不中返回 `None`（**不硬凑** —— 把别张卡的结论喂给 agent 比不给更糟）；
* 找卡按**臂自己的 staged 源优先**（`cwd/skill/` 就是从它拷的 —— 简报与实际在用的卡
  必须同源，否则又是一处「说的和跑的不是同一份」）；
* **复制而不是软链**（臂用户权限边界 700，软链会指到别人读不到的地方）；
* 落位后写进 `meta.json` 的 `staged`（报告里说「先读 BRIEF.md」必须有据）。

### 7.2 每轮写回：`engine/persist.py::_step_brief()`

放在写回链**最后**（它派生自上面几步刚写回的账本/知识，放前面会拿到上一轮的旧数据）。
三条硬约束：

1. **不新建**：卡里没有 `brief.md` → `absent`（不是错误，只是这张卡还没立简报）；
2. **只动 auto 区**：人工区 sha256 不一致 → 拒绝写入 + warning；
3. **失败不进 `errors`**：简报不是证据，写不进去不该把整轮判 invalid；
   但**必须可见** —— 写进 `warnings` 与 `detail["brief"]`，不许静默。

### 7.3 status 第一屏：`engine/loop.py::_brief_line()`

```
简报      knowledge/brief.md（约 77 行，先读这个再动手）
```

**必须在第一屏**：C 臂唯一一次执行 `loop.py` 就是 `status`，读到「待做 0」就走了 ——
它不会再读第二屏。路径优先看 attempt 根（harness 落位的 `BRIEF.md`），其次卡内
`knowledge/brief.md`（直接对着仓库卡跑时）。

---

## 8. 数据源（全部只读，不跑 bench、不连 GPU）

| 数据源 | 用来填 |
|---|---|
| `knowledge/best_known.json` | summary 的「参考（旧口径）」 |
| `runs/loop/*.jsonl` | summary 的当前最强/账本规模/最近一次、rounds、reusable 的相对基线 |
| `knowledge/strategy_memory.json` | tried |
| `roofline.json`（含 `pmc_crosscheck`） | summary 的分析层记录 + 矛盾提示 |
| `candidates.yaml` | 候选数 / 默认 base / 口径 |
| `_common.py::VARIANTS` | 变体清单、reusable 的「已注册」判定 |
| `variants/*.json` | reusable 的成果表（tag / ms / impl_path / entry）|
| `tasks/<task>/definition.json::must_beat` | reusable 的「起点不是终点」阈值 |

---

## 9. 测试与验收

```bash
# 单元：cmd 契约（nextstep 的 cmd 必须可执行）
python3 -m pytest Plugins/ops/tests/test_plan_cmd_contract.py -q

# 简报验收（4 条）
python3 -I scripts/brief.py --card op-moe-layer-l1 --dry-run --json   # 3 分区齐 + 真数据
python3 -I scripts/brief.py --card op-moe-layer-l1 --update           # 4 幂等（连跑两次 sha 不变）
# 5 人工区保护：手工加一行 → --update → 那行还在
# 6 auto 更新：改 strategy_memory 一条 → --update → auto 变、人工区不变
```

实测（2026-12-03，`op-moe-layer-l1` 真卡，账本 184 条 / 9 轮）：

| 验收 | 结果 |
|---|---|
| 首次生成 | 72 行，四区标记各 1 对，auto 区含真数据（0.1772 / 184 条 / 分析层记录）|
| 幂等 | 连跑两次：`manual_sha` 与全文 `sha256` 都不变 |
| 人工区保护 | 手工加一行 → `--update` → 该行仍在，人工区 sha 不变 |
| auto 区更新 | 改 `strategy_memory` 一条 → auto 变、人工区 sha 不变 |
| reusable | 含 `loop.py run impl-d --bench-std ...` 与 `起点，不是终点` + 阈值 |

---

## 10. 已知限制（没做到 / 有风险）

1. **`must_beat` 常读不到**：它在 `toolkit-opbench/tasks/<task>/definition.json`，
   而引擎仓库 `tookit-skills` 里没有 `tasks/`。此时 brief 会退回 `best_known` 推算
   并标注 —— **这不是真正的硬阈值**，实臂里应以 harness 的判分为准。
2. **`reusable` 只列前 3 个持久化变体**（`MAX_REUSABLE`）。变体很多时后面的看不到，
   但完整清单在 `summary` 的变体行里。
3. **行数上限是硬的**：80 行。人工区写多了会顶到上限，`--update` 会报 `over_limit`
   并**拒绝写入** —— 这不是 bug，是设计（超过 80 行就没人读了）。
4. **`rounds` 只显示 3 轮**、`tried` 只显示 6 条，全量在 json 里。
5. **简报不是证据**：不进 loop-evidence 门、不参与 claim / D4 轮次统计。
   它只影响 agent「先读什么」。
