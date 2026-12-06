# brief - module notes (verbatim from scripts/brief.py module docstring)

brief —— 一张卡的 `knowledge/brief.md`：**沉淀，不是每次生成。**

## 为什么要有它（2026-12-03 真臂实测）

wave3（budget 900s）的时间线：`04:59 起步 → 09:53 第一次 run（10 分钟）→ 13:55 预算耗尽`。
**67% 的时间在读文件**，必读合计 1410 行（CLAUDE.md 167 / task.md 98 / auto-iteration 235 /
impl.py 195 / kernels.py 215 / _common.py 315 / bench/ab.py 236 / candidates.yaml 124 /
roofline.json 178 / contract+best_known 100）。

读的量不降，就永远只够跑一轮。但**不能靠每轮现生成一份摘要** —— 那又是一次生成，
会漂、会漏、会把上一轮的结论丢掉。业主的裁定是：

> 「可以先写好一个 brief.md。另外**怎么从我们的工作中沉淀**一下 brief.md，**不能每次都生成吧**」

所以 `brief.md` 是**长期积累、逐轮精炼**的资产，与 `knowledge/best_known.json` 同类：

* **人工区**（这张卡是什么 / 怎么改）—— 人写，脚本一个字都不动；
* **auto 区**（summary / tried / rounds）—— 脚本从**已有数据**机械汇总，同状态两次逐字节相同。

`knowledge/best_known.json` 已验证这条路可行（`scripts/tools/distill_knowledge.py` 从账本
**可复现地**蒸馏，人工核定字段原样保留）。本脚本是同一思路的第二份：蒸馏的是
「这张卡该怎么看」，不是「最好多少 ms」。

## 分区约定（唯一契约）

```markdown
<!-- auto:begin summary -->   ... 机器可改 ...
<!-- auto:end summary -->
## 这张卡是什么（**人工维护**）   ... 人写，机器不碰 ...
<!-- auto:begin reusable -->   ... 机器可改（上一轮成果 + 怎么用 + must_beat）...
<!-- auto:end reusable -->
<!-- auto:begin tried -->     ... 机器可改 ...
<!-- auto:end tried -->
<!-- auto:begin rounds -->    ... 机器可改 ...
<!-- auto:end rounds -->
## 怎么改（**人工维护**）     ... 人写，机器不碰 ...
```

**区间外一个字都不许动**：本脚本只替换 `begin`/`end` 之间那几行；渲染前后对人工区
取 sha256，不一致就**拒绝写入**（那是 bug，不是数据问题）。四对标记必须各出现一次
且成对 —— 缺了直接报错退出，**不猜、不重建**（重建等于把人的修改冲掉）。

**向后兼容**：老 brief.md 只有三对标记（没有 `reusable`）时，`--update` 会自动
**插入**一段空的 reusable（`insert_missing_sections`），其余一个字不动；这样
「加一个 auto 区」不需要人工改所有历史简报。

## 数据源（全部只读，不跑 bench、不连 GPU）

| 数据源 | 用来填 |
|---|---|
| `knowledge/best_known.json` | summary 的「已知最强」 |
| `runs/loop/*.jsonl` | summary 的「账本/轮次/最近一次/本账本最速」、rounds |
| `knowledge/strategy_memory.json` | tried（ineffective / failed） |
| `roofline.json` | summary 的瓶颈与地板 |
| `candidates.yaml` | summary 的候选数 / 默认 base / 口径；reusable 的「候选 id ↔ 变体」映射 |
| `_common.py::VARIANTS` | summary 的变体清单；reusable 的「实现是否存在」判定 |
| `variants/*.json` | reusable 的「上一轮成果」表（tag / ms / impl_path / entry）|
| `tasks/<task>/definition.json::must_beat` | reusable 的「起点不是终点」阈值（需 `--tasks-root` 指向题面根；见「用法」）|

每条结论都带**证据指针**（`文件:行号` 或 `runs/loop/xxx.jsonl:N`），否则就是无据的话。

## 幂等

同状态跑两次 → 输出逐字节相同：不取 `now()`、所有集合排序、轮次去重规则与
`engine/loop.py::round_stats` **完全一致**（`(card, shape, direction, tag)` 首次出现算一轮）。
不一致的话 brief 说「9 轮」而 `status` 说「10 轮」—— 两个数打架比没有数更糟。

## 用法

    python3 -I scripts/brief.py --card op-moe-layer-l1            # 没有就建（人工区写骨架），有就只刷 auto
    python3 -I scripts/brief.py --card op-moe-layer-l1 --update   # 只刷 auto；文件不存在则报错（不新建）
    python3 -I scripts/brief.py --card <卡> --dry-run             # 只打印，不落盘
    python3 -I scripts/brief.py --card <卡> --json                # 机器可读摘要

    # `must_beat`（harness 硬阈值）在**另一个仓库**的题面里，自动搜索链到不了：
    python3 -I scripts/brief.py --card <卡> --update         --tasks-root /workspace/toolkit-opbench/tasks

`--tasks-root` 可重复（多个题面根），也可给 `<仓库>` 或 `<仓库>/tasks`（自动补一级），
还可直接指到某一道题（`.../tasks/<task>`）。**显式给的优先于自动搜索链**；
多道题都写 `must_beat` 时按「卡名互含 → 卡自己的证据 → mtime」排序取第一，
并把选中哪道、依据是什么打到 stderr（阈值是硬判据，选错比不选糟）。
与卡**无关**的题一律不采纳（`runs/persist` 里的 attempt 路径不能证明卡属于那道题）。
读不到时保持原行为：从 best_known 推算并显式标注「非任务硬阈值」，同时列出
扫过的搜索链（便于排查）。

`engine/persist.py` 每轮写回后调的就是 `--update`：**只刷 auto，永不新建**。
新建只发生在人第一次为这张卡立简报时 —— 这是「沉淀 > 生成」的字面含义。

## 退出码

0 = 已是最新（或已写入）；2 = 参数/数据/标记错误；3 = 渲染结果超过 80 行
（拒绝写入，先删重复表述 —— 超过 80 行就没人读，也就失去了意义）。
