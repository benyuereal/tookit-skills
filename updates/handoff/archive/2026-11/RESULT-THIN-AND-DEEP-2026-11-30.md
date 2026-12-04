# RESULT · PLAN-THIN-AND-DEEP 步 1 / 步 2（2026-11-30）

> 范围：§6 排期的**第 1 步（L1 probe + L2 INDEX）**与**第 2 步（D2 任务拆小 + D1 默认 8 轮）**，
> 外加同属"薄"的 L3（核心命令 `--json`）与顶层文档压薄。全部由 4 个子 agent 并行落地，本人复核。

## 一、改了什么

| 项 | 内容 | 验收 |
|---|---|---|
| **L1** | `loop.py probe`：一次出数、**不进账本**、不走六道门、固定 `claimable:false`；复用卡的 `bench/ab.py`；floor 能算则给、算不出 `null` | 5 条测试；真实卡 `decode-m32` 输出纯 JSON |
| **L2** | `scripts/gen_card_index.py`（`--write/--check`）+ `templates/card_index.md`；`op_bootstrap` 建卡自动生成；**23/23 张卡** `INDEX.md`（13 行/份） | `--check` rc=0；8 条测试 |
| **D1** | `iterate --max-rounds` **默认 8**（不 required）；`0` = 跑到自然停（plateau/NO_WORK/impl_fails），硬上限 100 | `grep default=8` ✓ |
| **D2** | `engine/task_split.py`（`next_task` → `{kind,prompt_block,success_check}`）+ `instrument/prompts/task.md`；`prompt.render_student_prompt(task_block=...)`；orchestrator 每轮注入、失败不拖垮整轮 | 6 条测试；op-silu-mul → `kind=register`，**14 行**任务块 |
| **L3** | `enumerate/record` 新增 `--json`；6 个写命令末行 `{ok,action,tag,why}`；`status/run/queue/report/resume` 的 JSON 前缀日志改走 stderr；`run` 的子进程 stdout 也重定向；`next/resume` 单行 JSON | 10 条测试；4 命令 `tail -1` 均可 `json.tool` |
| **文档** | `CLAUDE.md` 106→**49**、`op-optimize/SKILL.md` 239→**198**、`op-bench/SKILL.md` 174→**136**；原文逐字搬进 `docs/operations/HOW-TO-USE.md §八`、`references/loop.md`、`references/judgments.md`（**只搬不删**） | 22 passed（entry_contract+code_map） |
| 附带修复 | `artifact_dir` 对仓外卡返回 `card` 而不是 `card/"runs"`（此前账本落在 `<卡>/runs/runs/loop`，被 `record --json` 的 path 暴露） | 123 passed |

## 二、T1–T7 现状

| # | 指标 | 目标 | 实测 |
|---|---|---|---|
| T3 | `probe` 单次耗时 | ≤30s | **39.8s**（`decode-m32 --rounds 1`，含 ab.py 的 warmup/编译） ❌ |
| T4 | 卡 INDEX 覆盖率 | 19/19 | **23/23** ✅（`--check` rc=0） |
| T5 | 核心命令 JSON | 8 个全有 | `next/status/claim/enumerate/probe/record` 均 ✅，写命令有结构化末行 |
| T7 | 闭环四查 | 4/4 | **2/4**（③ 8/9 交付缺 `generated_by` 或复跑命令；④ 没有"同变体"的引擎对照） |
| T1/T2 | 每轮动作 ≤300 / 90 分钟 ≥4 轮 | — | **未测**：需要一次真实 8 轮跑（卡 0 的 opbench C/moe 刚结束/收尾中，需空卡） |
| T6 | D4 ≥6 | — | 未动（ledger 已接线，需要真跑满 3 轮的卡） |

## 三、没做到的 / 需要知道的

1. **T3 差 10 秒**：`probe` 走的是卡的 `ab.py`，它自带 warmup/编译；扣掉这部分不在 probe 侧。要压到 30s 内需给 `probe` 加 `--no-warmup`（会牺牲首跑稳定性），**没擅自加**。
2. **T1/T2 必须真跑**：改动只把"薄"的工具备齐，动作数是否从 1059 → ≤300 要下一次三臂/iterate 实测。
3. `verify/adopt` 的成功路径只做了最小验证（缺 `--allow-no-record`），失败路径已测。
4. 发现一个既有 bug（未修，超范围）：所有候选都被 refuted、`candidates:` 为 null 时 `cmd_verify` 会 `TypeError`。
5. `memory/ledger.jsonl` 有运行时写入，**未纳入本次提交**。
