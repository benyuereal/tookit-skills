# PLAN-AUTONOMY · 让 tookit-skills 自己形成优化闭环

> 2026-12-02。起因：三臂实测里 C 臂（我们的 skills）会做 roofline 分析、会写探针、
> 会量出机会在哪，但**分析完就散**。本文件给：实测时间线、断点定位、缺口清单、改动优先级。
>
> 证据来源：C 臂会话 `8244cab5-*.jsonl`（72 次工具调用，12:01:16→12:38:46）+
> 账本 4 条 + `impl.py` / `scratch/` 的 mtime。全部可复查，不是推断。

---

## 0. 一句话结论

**C 不是没有自主优化能力。它把闭环走到了第 3 格（分析→方向），第 4 格（方向→改码）一步没动。**

最后一个动作是 12:38:28 的「Now let me write the report (hard deliverable), then optimize」——
18 秒后发出下一次模型请求，12:40:54 被 SIGKILL。**最后 2 分 8 秒在等模型响应，不是在优化。**

---

## 1. 实测时间线（本地时间）

| 时刻 | 动作 | 交付前/后 |
|---|---|---|
| 12:01–12:04 | 侦察：找 workload、定位卡、读 SKILL/`_common` | 前 |
| **12:09:24** | **纸面 roofline #1**：12.918 GFLOP→70 TF vs 卡称 239 TF；dense-8 算式否掉 | 前 |
| 12:13:11 | `loop.py next` 打印了带 `--report report.md` 的完整命令 —— **它复制时删掉了 `--report`** | 前 |
| **12:14:20** | **纸面 roofline #2**：内存地板 37µs、算力地板 54µs、3.4× 空间 | 前 |
| 12:22:28–**12:23:30** | 生成 `impl.py`（卡 impl + 内联 kernels，**kernel 逻辑零改动**）；**最后一次写代码** | 前 |
| 12:24:38 | 第一次 run：0.1902/0.3107，但 iters=21<50 被拒（`--rounds` bug，已修） | 前 |
| 12:26:33–**12:27:17** | 第二次 run，56 iters，**bench_std.json 落盘（0.1872 / 0.3078）** | **交付** |
| 12:28:55 | 「Let me write report.md NOW (it's a hard deliverable), then optimize」 | 后 |
| **12:29:10–12:38:46** | **8 次实测探针**（见 §2）——交付前 0 次硬件测量 | 后 |
| 12:33:24 | `claim --tag own` → PASS（五元组报引擎 bug `name 'card' is not defined`，已修） | 后 |
| 12:38:26 | 「**The A gather is the killer**」+ 提出 contiguous-A 实验 | 后 |
| 12:38:28 | 「Now let me write the report, then optimize」→ 18s 后发请求，被 SIGKILL | 后 |

**硬证据**：`impl.py` mtime = 12:23:30.362，之后到 12:40:54 **零写入**；
`scratch/` 里只有探针脚本，没有一份结论 JSON；`report.md` 全程不存在。

---

## 2. 它其实测出了很多（不是没能力）

交付后 8 次探针，得出的数（全部来自 tool_result 原文）：

| 项 | 数值 |
|---|---|
| launch 底座 | 空 kernel ~10µs；nop 阶梯 12.93→63.82µs → **~11µs + ~2µs/kernel**；4 kernel ≈17µs = 180.7µs 的 **~10%，不是杠杆** |
| GEMM 峰值 | BW1101/64CU/L2 8.39MB；`torch.mm` 4096×1024×1024 = **232.6 TF**；4096³ = 310.4 TF |
| 分段（M=2048） | gate 10.64 / **gemm1 91.82** / gemm2 53.68 / combine 11.49 / sum 167.62 µs |
| 分段（M=4096） | gate 16.21 / **gemm1 157.01** / gemm2 93.39 / comb 19.41 / sum 286.03 µs |
| 推导 TF | gemm1 **93.6 TF**、gemm2 80 TF、整层 69 TF vs dense 参考 232.6 TF → **差 2.5×** |
| tile sweep | 最好 **85.37µs**（BM128/BN128/BK32/w8/s2）vs 当前 92µs → **7% 可落地，却被判"flat"** |
| 其他机会 | combine 融进 gemm2 epilogue ≈ 9µs、`y.clone()` 2.4–4.7µs、A 行 compaction —— **三项都没实现** |

**它说要做 vs 实际做了**：

| 说要做 | 实际 |
|---|---|
| 写 report.md（说了 3 次：12:28:55 / 12:30:09 / 12:38:28） | **没写** |
| contiguous-A 实验（「A gather is the killer」） | **没做** |
| tile 调参 | 做了 sweep，**拿到 85.37µs 却没写回 impl.py** |
| fuse combine 进 epilogue | **没做** |

---

## 3. 断点

**「分析→方向」完成了（12:28–12:38），「方向→候选→改码」一步没开始。**

而且不是"时间不够"——12:26 就交付了，剩 14 分钟。是**没有任何东西逼它进入第 4 格**。

---

## 4. 缺口清单（每条都指到引擎里的具体位置）

| # | 缺什么 | 引擎现在有吗 | 补在哪最省事 |
|---|---|---|---|
| 1 | **把分段实测变成候选** | **半有**：`scripts/segment_profile.py` 正好产出"每段耗时+段间空档+固定开销占比"（它手搓的正是这个），但 `loop.py`/`nextstep.py` 都不引用它；`propose.py` 的触发条件是 `pending=0 且 proposed=0`，而本卡 pending=7 条负对照 → **永远轮不到** | `engine/propose.py` 加"读 `scratch/segments.json` → 出 proposed 候选"；`nextstep.plan_next` 放宽触发条件 |
| 2 | **交付后的收尾状态** | **无**：`nextstep.plan_next` 的 action 只有 run/implement/explore/baseline/stop/fix，**没有 report** | 加 action="report"（检测 report.md 缺失 → 给命令），~10 行 |
| 3 | **report 硬门没接在交付路径上** | **有但没接**：`loop.py:4335 --report`、`write_report:2457`、`iterate.py:529-543` 都在；但 C 走的 `--deliver`(4341) 不检查 | **一行**：CLAUDE.md 的交付命令示例加 `--report report.md`（12:13:11 引擎本来打印过，它复制时删了） |
| 4 | **预算/剩余时间感知** | **无**：引擎里 grep 不到 budget/deadline，只有 CLAUDE.md 文本；`meta.json` 有 `budget_s` 但容器内不可见 | harness 注入 `OPBENCH_REMAINING_S` + `loop.py status/next` 打一行剩余；runner 在 T-120s 发提示 |
| 5 | **expect 指向当前最强基线** | **无**：`expect` 是自由文本。C 注册的 `own` 写"比 lightop 原生链快"（3 倍外的对手）被接受 | `candidates.yaml` 加 `expect: {vs: <tag>, delta: <%>}`；`loop.py:519` 附近把 `vs` 与 `base.json` 比对 |
| 6 | **分析结论制品化** | **无**：结论全在 thinking；`scratch/*.py` 只有探针代码、没有 JSON | 交付要求加"`scratch/segments.json` + report 引用它"；`verify`/`claim` 加可选 `--analysis` |
| 7 | **交付数字钉到 impl 文件哈希（产品级 bug）** | **有 bug**：`bench_std.code.impl_sha256 = 8166d0…` 是 **`_common.py`** 的哈希（`_impl_file_for` 在卡没声明 `defaults.impl` 时回落 `card/_common.py`，`loop.py:2202`），真实 `impl.py` 哈希是 `a4a699f3…` → **交付物无法发现 impl.py 交付后有没有变** | `_impl_file_for` 优先认 `--impl-str` 的文件；`impl_sha256` 写 impl.py 的 |

> 顺带：六道门 / claim / 噪声门本身有效。12:27:44、12:27:57 两条 `INCONCLUSIVE`
> 正是 3×MAD 噪声门在正常工作。问题是纪律全在"测量/记账"侧，
> **没有一条在"必须产生第二个候选"侧**。

---

## 5. 外部参考仓库给的答案

研究 `yuguo-Jack/cuda-optimized-skill`（102 个文件全读）后的核心结论：

> **它的闭环不是靠"更强的提示"，而是靠"引擎只提供一条前进边，且那条边要求代码文件"。**

| 机制 | 出处 | 要点 |
|---|---|---|
| 每个子命令吐 `next_step` | `scripts/orchestrate.py:268-280,297-308` | 点名要写哪个文件 + **可复制的下一条命令** |
| 空槽预建 | `orchestrate.py:119-122,134-135` | `branches/b1..bK` 由脚本先建好，打开就看到待填 |
| 缺产物 = 死路 | `orchestrate.py:324-327` + `branch_explore.py:197` | 缺 `methods.json`/kernel → 非零退出 + `stop.json` |
| 硬门只在机器可读物上 | 全仓 grep：`analysis.md` 无任何校验 | prose 不可校验就别当门 |
| 状态机维护者会把 `next_step` 当行为控制器调 | `findings.md:15` | 他们自己复盘过"提示仍指向改代码"这件事 |

**必须避开**：他们「任意失败即终止 run」，和我们「迭代下限/失败也要记账」冲突。
抄「缺产物不能前进」，**不要抄「缺产物就终止」**。

---

## 6. 改动优先级（改我原来的 D1–D7，按 audit 的实测重排）

### 第一批（半天，能端到端验）
- **G7**：修 `_impl_file_for`，让 `impl_sha256` 指向真 impl.py —— 这是**数据完整性 bug**，不修的话所有"交付物对应哪个实现"都不可信
- **G3**：CLAUDE.md 交付命令示例加 `--report report.md`（一行）+ `--deliver` 路径检查 report 存在
- **G2**：`nextstep.plan_next` 加 action="report"
- **G4**：harness 注入 `OPBENCH_REMAINING_S`，`status/next` 打一行"还剩 N 秒"

### 第二批（1–2 天）
- **G1**：`propose.py` 接 `segment_profile.py`，放宽触发条件（pending=0 不是必要条件）
- **G5**：`expect: {vs, delta}`，与 `base.json` 比对
- **G6**：`scratch/segments.json` 成为交付要求的一部分

### 第三批（设计层，需拍板）
- **引擎别再瞎**：把卡的 `knowledge/`（最好成绩 + 五元组）拷进臂，`runs/` 仍排除
  （保证 loop 证据是本轮产物）；`status/next` 用 knowledge 排序，而不是每轮当新卡
- **交付是副产物不是阶段**：每轮 `run` 都带 `--deliver`，`_keep_better` 已保证只有更快才覆盖

---

## 7. 验收标准

同一张卡、同一个 budget，C 臂的账本里**出现 ≥3 条不同 direction 的记录**，
且交付物不是第 1 轮的结果 —— 那才叫闭环。
按 ROADMAP 口径，本轮到目前仍是：4 条记录、**0 轮优化迭代**、0 轮比 r1 快、`CLOSED` = 0。

---

## 8. 今天顺带修的三个引擎 bug（`4cff525`）

| bug | 症状 | 影响 |
|---|---|---|
| `--rounds` 被卡的 `bench_args` 静默覆盖 | CLI 传 8、卡里写 3 → 跑 3 轮 → iters=21 | **直接导致 C 第一次交付被迭代下限门拒收** |
| `cmd_claim` 里 `card` 未定义 | `✗ 数字五元组完整 缺：name 'card' is not defined` | 五元组检查永远抛异常 → 每个 claim 都报缺五元组，即使交付物是齐的 |
| `run` 不带 `--bench-std` 时 `_doc` 未赋值 | `UnboundLocalError` | 数测出来了、账本没有，等于白跑 |