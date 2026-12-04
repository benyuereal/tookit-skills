# 分段 Attempt（STAGED-ATTEMPT）可行性评估

> 评估对象：`docs/workflow/STAGED-ATTEMPT.md`（2026-12-04 08:49，WB 起草）
> 评估时间：2026-12-04 09:3x–10:0x
> 结论：**现在不该实现 S（三段编排）。只交了这份评估，没写代码。**
> 两个决策点需业主拍板（见 §5）。

**目录**

- [0. 一句话结论](#0-一句话结论)
- [1. 问题一：谁来跑这三段](#1-问题一谁来跑这三段)
- [2. 问题二：能不能改 `/workspace/toolkit-opbench`](#2-问题二能不能改-workspacetoolkit-opbench)
- [3. 问题三：「出口门不过则停」的语义](#3-问题三出口门不过则停的语义)
- [4. S0 的实现边界（业主点名的第二个决策点）](#4-s0-的实现边界业主点名的第二个决策点)
- [5. 需要业主拍板的两个决策点](#5-需要业主拍板的两个决策点)
- [6. 顺带的评估：`impl` 字段问题对 S3 的影响](#6-顺带的评估impl-字段问题对-s3-的影响)
- [7. 我做了什么 / 没做什么](#7-我做了什么--没做什么)
- [8. 建议的推进顺序（供业主参考，不是我的决定）](#8-建议的推进顺序供业主参考不是我的决定)

---

## 0. 一句话结论

设计本身没有逻辑错误，但它**假设了可以改 `/workspace/toolkit-opbench` 的 `harness/launch.py`**，
而当前那个仓库有 24 项未提交改动、1.5 小时前还在提交，碰它就是制造冲突。
另外 S0 的 120s 预算**装不下**它自己要求的「calibration run」——实测下界 137–207s。
所以「先做 S0」这条最小切片也不成立，改成「先定决策，再实现」。

---

## 1. 问题一：谁来跑这三段

**答案：只能是 harness 起三个 `claude -p` 进程。另外两条路在现有代码上都不成立。**

### 1.1 `advance.py` 循环三次 —— 不可行

`scripts/advance.py` 是**引擎侧**编排器，它只会做一件事：

```
plan → gate(precondition) → loop.py run → judge → replan → stop
```

证据：

- `advance.py:302-309` `loop_run_cmd()` 拼的命令是
  `python3 -I <engine>/loop.py -C <card> run <tags...>` —— **只有 `run` 一个子命令**。
- 全文 grep `claim` / `promote` / `deliver`：**零命中**（`grep -n "claim\|promote\|deliver" scripts/advance.py` 无输出）。
- `Runner` 类（`advance.py:312-336`）只暴露 `precondition()` 与 `loop_run()` 两个方法。

也就是说：要 advance 跑 S3，必须新增 claim/promote/deliver 三类子命令调用，
等于把「六道门 + 五项审计 + 晋升硬门」的执行权从 `loop.py` 拆到编排层。
这与 `docs/architecture/ENGINE.md` 的分层约定（判定只有一处实现）直接冲突 —— 正是仓库反复在修的那类倒退。

### 1.2 harness 起三个进程 —— 可行，但要改另一个仓库

`harness/launch.py` 的结构天然就是「一个 attempt 一个进程」：

- `run_one()`（`launch.py:1204`）把一个 `budget_s` 一路传到 `_execute()`（1476）
  → `_execute_once()`（1600）→ 写成子进程环境变量
  `OPBENCH_DEADLINE_TS` / `OPBENCH_BUDGET_S`（1633-1634、1669-1670）。
  **预算是整臂级、绝对截止时刻，没有任何「段」的概念。**
- `prepare_cwd()`（645-666）每次都新建 `attempt-N`（`_next_attempt()`，192-195）。
  所以「三段 = 三个 attempt 目录」会直接踩三个坑：
  - `select_attempt()`（889-892）**只认 `attempt-1`**，下游评分（`harness/collect.py:28,63`）只读它；
  - `guard_run_tree_clean()`（261-263）的正则是 `attempt-\d+` 严格全匹配 ——
    `attempt-1-s1` / `attempt-1.s1` **全部会被判成"跑批目录被污染"并拒绝开跑**；
  - `_execute()` 的续跑循环（1530-1583）会 `--resume` 12 轮直到出现交付物，
    段边界对它完全不可见。
- `assert_arms_comparable()`（1141-1200）会按题面 `stated budget` 拒绝低于题面的预算，
  **且没有环境变量可以绕**（grep `skip_stated` / `ALLOW_LOW_BUDGET` 均无命中）。
  实测：`gemm-bf16-l1` 的 `stated_budget_s()` = **1800s**，
  `moe-layer-l1-opt-nofeed` = None（题面没写预算）。

### 1.3 agent 自己按提示分段 —— 可行，但等于没机制

现有 harness 的成功判据是「有交付物（`results/*.json` 或 `report.md`）+ 精度对」
（`_has_deliverable()`，2549-2562），`_execute()` 会一直 resume 到交付物出现为止。
**没有任何东西能让 agent 在段边界停下。** 分段靠提示 = 靠自觉，
而 900s 单轮的实测问题恰恰就是「agent 不自觉」（`docs/workflow/BRIEF.md` §1：67% 预算花在读文件）。

### 1.4 结论

三条路里只有第 2 条是真的，而它落在**另一个仓库**。

---

## 2. 问题二：能不能改 `/workspace/toolkit-opbench`

**答案：不能，至少现在不能。**

`git -C /workspace/toolkit-opbench status --short` → **24 项**：

修改（21 个，摘关键）：

```
 harness/arms/c.py              +46 行
 harness/behavioral_probe.py    14 行
 bench/hw/dcu.py                 6 行
 harness/collect.py              8 行
 harness/measure.py              2 行
 harness/multi/{collect,isolation,progress,watch}.py
 run_{arm,batch,fix,std}.sh
 tests/test_reap_orphans.py
 tools/{report_std,task_monitor}.py
```

未跟踪（3 个）：`harness/paths.py`、`tools/safe_rm.py`、`tests/test_safe_rm.py`

时间线：最后一次提交 `57b8872` 是 **2026-12-04 03:56**（约 6 小时前），
但 `harness/launch.py` 的 mtime 是 **03:49**，且 09:41 还有 `runs/c_arm_watch.log` 在写 ——
**对方仍活跃**。

注意一个细节：`launch.py` 本身**不在**未提交列表里（它被 03:56 的 commit 收走了）。
但 `harness/arms/c.py`（+46 行，正是 `stage_files` 那块）和 `harness/collect.py`
都在改。STAGED-ATTEMPT §5.1 要动的 `launch.py`、`harness/arms/*`、`harness/stages/*`
与它们在同一个改动面上。

**判断：现在碰它 = 制造冲突。** 等 opbench 那批改动收敛并提交后再排。

---

## 3. 问题三：「出口门不过则停」的语义

**答案：结束整轮，记 `fail_stage`，不进下一段。**

依据是设计文档自己写死的（§7「不做的事」）：

> - **不许跳过出口门**（门不过就是不过，fail_stage 要如实记）

加上 §2 对 S0 的规定「整轮作废、不计入分母」，语义是一致的：
门 = 整轮的前置条件，不是「这一段跳过继续下一段」。
实现时要落成 `stage_report = {ok: false, fail_stage: "<枚举>", detail: ...}` 并终止编排，
**不能**降级成「warn 后继续」—— 那会让 S1 的 `no_analysis` 被 S2 的「反正跑了」掩盖掉。

---

## 4. S0 的实现边界（业主点名的第二个决策点）

设计要求：**120s，跑一次 calibration run（最简变体，1 iter）**。

实测这个预算**不够**，两个独立原因：

### 4.1 「1 iter」在产品路径上不可达

`loop.py run <calib-tag>` 没有任何 `--iters` 概念。它把测量完全交给卡的 `bench/ab.py`，
而 ab.py 自己把轮数夹死了：

- `op-moe-layer-l1/bench/ab.py:169-170`：`if a.rounds < 3: a.rounds = 3`（硬下限）
- 同卡 `candidates.yaml` 的 `defaults.bench_args` 里硬写了 `--rounds 10`，
  `--shapes pub-2048,pub-4096` → 2 档 × (base + 1 变体) × 10 轮 = **40 次测量**

`op-gemm-bf16/bench/ab.py:110` 走 `max(rounds*7, 21)` 次 event，
`--rounds 1` 也只会变成 21 次。**「1 iter」写不进这张卡。**

### 4.2 实测耗时 137–207s

从真实账本按「同秒成组 = 一次调用」反推（`Plugins/ops/skills/op-moe-layer-l1*/runs/loop/*.jsonl`，
单 tag、1–2 档的完整 `loop.py run`）：

| 时间片 | 时长 |
|---|---|
| 19:06:08 → 19:07:51 | 103s |
| 19:07:52 → 19:09:23（2 档） | 91s |
| 19:09:23 → 19:11:21 | 118s |
| 18:10:04 → 18:11:50 | 106s |
| 18:11:50 → 18:13:28 | 98s |
| 18:13:28 → 18:15:15 | 107s |

再加 bench 入口的固定前置检查：`ab.py` 默认调 `bench_preflight.preflight()`
（`op-moe-layer-l1/bench/ab.py:158-167`），其中设备绑定检查实测 **47.3s**
（`env_probe.probe_bind_modes(0)`，两种绑定方式各编译+跑一次）。

**下界 = 90s（bench）+ 47s（preflight）≈ 137s；典型 160–210s。** 120s 装不下。

> 诚实说明：我尝试直接计时一个最小 calibration run，但把卡复制到 `/tmp` 会被
> `ab.py:30` 的「卡必须在仓库树内」拒绝（rc=1，4s）。我没有在仓库树内建临时卡重跑——
> 那会往真实卡目录写 `runs/`、污染他人正在采的数据。上面的数字来自真实账本时间戳，
> 是可复算的生产值，不是估算。

### 4.3 三个可选修法（需业主选）

| 方案 | 做什么 | 代价 |
|---|---|---|
| **S0-a** | 预算改 180–240s | 不改代码，但 S0 吃掉 S1 的一半预算 |
| **S0-b** | 换成轻量探针：`bench_preflight.preflight()` + 一次 `ab.py --rounds 3 --skip-preflight` | **绕过六道门**（CLAUDE.md 硬规矩 1），且 `--skip-preflight` 的数不可 claim |
| **S0-c** | 只跑 `gpu_guard` + `env_probe` + `loop.py status`（<60s），判「环境可用」而不判「bench 跑通」 | 抓不到 gemm-bf16-l1 那种「账本 0 条」的真问题 |

我倾向 **S0-a**（不动门禁，只承认真实成本），但这是业主的口径决定，我不替他定。

### 4.4 附带发现：S0 的成功会「白送」两个门

即使 S0 通过，它的 calibration 记录会：

1. 落进 `runs/loop/*.jsonl`，被 harness 的 `_loop_evidence()`（`launch.py:2566-2609`，
   按 `ts >= started_at` 过滤）算成「本轮跑过引擎」→ **`enforce_loop_gate` 白过**；
2. 被 `engine/loop.py::round_stats()`（2288-2310）按 `(card, shape, direction, tag)`
   首次出现算成一轮 → **D4 的轮次统计多一轮**。

设计文档只说失败时「不计入分母」，**没说成功时 S0 的记录怎么标记**。
实现前需要定：S0 的记录要不要打 `stage: "s0"` 并被 `round_stats` / `_loop_evidence` 排除。
否则 S0 会让「本轮到底干没干活」这个判据失去分辨力。

---

## 5. 需要业主拍板的两个决策点

### 决策点 A：STAGED-ATTEMPT 的落点在另一个仓库，且那个仓库正被改

- 设计 §5.1 明写落点是 `harness/launch.py` + 新增 `harness/stages/`；
- 该仓库 24 项未提交、6 小时内有提交、09:41 仍有日志在写；
- 任务约束是「动手前先看 git status，有别人的改动就先别碰」。

**要么**等 opbench 收敛（`git status` 干净）再实现，
**要么**明确指定「只改 `launch.py` 且接受与他人改动冲突的风险」。
**要么**改设计：把 S 落在 tookit-skills 侧（例如 `scripts/stage_run.py` 串三次
`loop.py` 子命令，agent 侧只给提示），代价是 1.3 节说的「靠自觉」。

### 决策点 B：S0 的预算 / 判据二选一

见 §4.3 的 S0-a / S0-b / S0-c。**120s + 「calibration run」+「1 iter」三者不能同时成立。**

---

## 6. 顺带的评估：`impl` 字段问题对 S3 的影响

业主提供的数据（293 条账本 `impl` 100% 指向 `bench/ab.py`）我复核并量化了：

```
全仓权威账本（Plugins/ops/skills/*/runs/loop/*.jsonl）：293 条
  impl 含 "bench/ab.py"：293 条（100%）
```

更关键的是**它和 claim 的交叉**（用 `loop.py` 自己的 `claim_gate` 跑 293 条）：

```
claim_gate PASS: 85 / 293 (29.0%)
  失败原因分布：not_significant 160 / evidence_unverified 54 / accuracy_missing 15
这 85 条里，impl 指向 bench/ab.py 的：85 / 85（100%）
这 85 条的 decision：REJECTED_NO_GAIN 43 / PENDING_E2E 21 /
                    VS_TASK_BASELINE 17 / CALIBRATION_ONLY 2 / BITEXACT 1 / REJECTED_ACCURACY 1
```

**结论（对 S3 的直接影响）：**

1. A2 的第 ④ 条硬门（`impl` 必须指向卡内真实实现）**会拒掉 100% 的历史记录**，
   包括当前 base `impl-a`。所以 S3 的出口门 ①（claim 五项 PASS）与 A2 是**同一把锁**：
   **A2 不落地，S3 必然 100% `claim_failed`**。
2. 即使放宽 `impl`，claim PASS 的 85 条里有 43 条是 `REJECTED_NO_GAIN`（更慢），
   本来就不该 promote；17 条 `VS_TASK_BASELINE` 是 A3 要处理的假胜利。
   **真正能被 S3 晋升的候选，在现有 293 条里是 21 条 `PENDING_E2E` + 1 条 `BITEXACT`，
   而 PENDING_E2E 又要 A1 的 e2e 通道** —— 也就是 S3 同时依赖 A1 + A2 + A3。
3. 所以交接文档把 S 排在「依赖 A2 + B2」后面是保守但正确的；
   实际依赖是 **A1 + A2 + A3**（PENDING_E2E 归零需要 A1，claim 五项过需要 A2 的 impl 口径，
   promote 不被假胜利挡住需要 A3）。
4. `impl` 字段本身的修法不是「加门」，是**先改写法**：
   `loop.py:5304` 在 `cmd_run` 里硬编码
   `"impl": "%s/bench/ab.py:_measure  —  变体 %s"`（`card.name` 前缀，从哪都解析不到，
   这正是 `_verify_impl_contract` docstring 自己点名的那个错）。
   改法应复用同文件已有的 `_verify_impl_contract()`（3572）产出的
   `impl_verified{path, entry, sha256}`，把 `impl` 写成**真实实现文件:入口**，
   而不是另写一套判据。**这一步动 `loop.py`，当前被 A2/A3 占用，需排队。**

---

## 7. 我做了什么 / 没做什么

**做了：**

- 读 `docs/workflow/STAGED-ATTEMPT.md` 全文、`scripts/advance.py` 全文、`engine/loop.py` 的
  `next`/`run`/`claim`/`promote` 路径、`engine/ctx.py`、`engine/nextstep.py`（只读）、
  `engine/ledger.py`、`engine/stage_prompt.py`、opbench 的 `harness/launch.py` 与 `arms/c.py`；
- 复核 293 条账本的 `impl` / `claim_gate` / `evidence_kind` 分布（§6 的数字）；
- 实测 `env_probe.probe_bind_modes(0)` = 47.3s；
- 跑全量测试确认基线：**`4 failed, 1652 passed, 10 skipped`（410s）**。
  注意这不是声称的 `9 failed, 1647 passed` —— 期间别的 agent 提交过东西，基线已经移动。
  我**没有改任何代码**，所以这 4 条与我无关（`test_hook_assembly` / `test_hook_protocol` /
  `test_ops_gate_rules` / `test_mlp_gelu_semantics`）。

**没做：**

- **没有实现 S0**（业主要求只交报告）。理由见 §4：120s 装不下，且 S0 的记录标记问题未定。
- **没有实现 `--stage` 参数**（切片 A）。它不是 `advance.py` 的活，落点在 opbench，
  §2 已说明为什么不能碰。
- **没有改 `nextstep.py` / `brief.py` / `signals.py` / `skills/**` / `scriptgen_p0_candidates.py`
  / `bottleneck-surfaces.yaml`** —— 全部按约束避开。
- **没有加账本字段**（`action` / `stage`）。B2 的 `level`/`backend` 由另一 agent 负责，
  但 `action` 与 `stage` 的写入点在 `loop.py`（`append_record` 的调用方），
  当前被 A2/A3 占用。硬要在别处加会变成第二套写入口。
- **没有 commit 任何代码**，只提交了本文件。

---

## 8. 建议的推进顺序（供业主参考，不是我的决定）

1. **先定决策点 A 与 B**（§5）。
2. 若选 S0-a（预算 180–240s）且等 opbench 收敛：
   先在 tookit-skills 侧做一件不依赖 opbench 的事 ——
   给 `loop.py run` 加一个 **`--purpose calibration` 的轻量路径**（跳过 acc 探针、
   强制单档单轮），把 S0 从 160s 压到 60s 以内。这比改 opbench 划算，且只动一个文件；
   但 `loop.py` 当前被 A2/A3 占用，得排队。
3. A1 + A2（含 `impl` 写法修正）+ A3 落地后，再谈 S1/S2/S3 编排。
4. **S3 在此之前不要实现** —— §6 已证明它必然 100% `claim_failed`。
