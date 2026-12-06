# 实现状态快照 · 2026-12-04

> **这是一次性状态报告，不是标准。** 2026-12-04 文档重构时从
> [`docs/workflow/OPTIMIZATION-SOP.md`](../../docs/workflow/OPTIMIZATION-SOP.md) §4 移出：
> 内容是 2026-12-03 真臂实测 + 逐节点代码审计的**快照**，带日期才有意义，
> 放进 `docs/` 会让人误以为它是现行标准。现行标准见
> [`WORKFLOW.md`](../../docs/workflow/WORKFLOW.md)（14 步主链）与
> [`OPTIMIZATION-SOP.md`](../../docs/workflow/OPTIMIZATION-SOP.md)（每步规格）。
>
> 图：[`workflow-status-2026-12-04.webp`](../../docs/assets/workflow-status-2026-12-04.webp)

---

## 一、差距表（14 节点逐节点）

![算子优化标准工作流 · 我们的实现版（2026-12-04 状态审计）](../../docs/assets/workflow-status-2026-12-04.webp)

> 上图：**14 节点逐节点着色**（绿 = 已有且真臂验证 / 黄 = 有机制但未接线或需手动 / 红 = 缺失）。
> 原图 `docs/assets/workflow-status-2026-12-04.webp`（业主提供，sha256 `ec9d06be…`）。
>
> 数据来源：2026-12-03 真臂（`moe-layer-l1-opt-nofeed`，budget=900s）+ 逐节点代码审计。
> **核心结论：不缺节点，缺"接电"** —— 13 个注册工具 0 次调用、`loop.py next` 0 次。

| # | 步 | 机制 | 数据 | 接线 | 真臂实测 | 断点性质 |
|---|---|---|---|---|---|---|
| 01 | 环境体检 | `card_doctor`（14 项）| ✅ | ❌ 不在入口、不查 hipprof | 0 次 | 有工具无入口 |
| 02 | 基线+正确性 | `loop.py run` | ✅ | ⚠️ **先计时后校验**（顺序反）| ✅ 4 次 | 顺序要倒过来 |
| 03 | PMC Profiling | `hipprof --pmc` | ✅ 卡里有旧数据 | ❌ **不在 13 工具、不在 status 工具组** | **本轮 0 次采集** | 有工具无入口 |
| 04 | 瓶颈归因 | `roofline.json`（`gaps` 三轴有！）| ⚠️ **叙述错**：写 LDS 64KB，同文件 PMC 说 VGPR | ⚠️ 不刷新、单 shape、无 AI | ✅ 读了但被误导 | **产物有、结论错** |
| 05 | 方法选择 | `method_options`（31）| ⚠️ 无换库档；11/31 trigger 是 `A|B|C` 联合串**永不命中**；死路表读不存在的文件 | ❌ | 0 次 | 工具半坏 |
| 06 | 分支生成 K | `forge_step`+`kernel_scaffold`+`inspect_so`（零件在）| ✅ | ❌ **无编排** | 0 次；agent 自写 `/tmp/sweep.py` | 缺编排 |
| 07 | 分支选优 | ❌ | — | — | 自写 sweep **口径错**（event_isolated 式）→ "12 组全平"假象 | 缺机制+口径错 |
| 08 | 实现+注册 | agent 写 impl | ✅ | ⚠️ 摩擦大（纪律字段/路径坑）| ✅ | 通但摩擦 |
| 09 | 验证收益 | `must_beat` + acc + 3×MAD | ✅ | ✅ | ✅ 判定可信 | **通** |
| 10 | 归因+SASS | `ablate`+`isa_probe`+`inspect_so` | ✅ | ❌ 未接闭环；`candidates.yaml methods=0` → ablate 不可执行 | 0 次 | 有工具没接 |
| 11 | 策略记忆 | ❌ 完全没有（`refuted_methods.json` 不存在）| — | — | 0 次 | **完全空白** |
| 12 | 迭代上限 | budget + `FLOOR_STOP` | ✅ | ⚠️ 无"轮数"概念 | 预算耗尽 | 弱 |
| 13 | 选最优+state | `best_known` + `base.json` + `baseline_history` | ⚠️ **三源冲突** | ❌ 冠军变体不可执行 | 纠结 | 状态不可执行 |
| 14 | 结构化输出 | `runs/` `receipts/` `bench_std` `report.md` | ✅ | ⚠️ **report.md 可 stale**（本轮 0.5687 vs bench_std 0.1779）| — | 交付不一致 |

## 二、三个必须知道的「被误导」现场（本轮实测）

**① roofline 自相矛盾，agent 照错的叙述做，烧掉 1/4 预算**

同一份 `roofline.json` 里：
- 叙述（`layer_why`）：*"128×128×BK64×2stage 的 LDS 64KB 把驻留卡在 1"*
- 同文件 PMC（`pmc_crosscheck`）：`lds_bytes_pmc=32768`、`residency_by_lds=2`、**`likely_limiter="vgpr"`**

agent 照叙述压 tile → 实测 **慢 63.7% / 87.8%**（0.3004 / 0.5687 ms）。

**真因**：VGPR `80 × 512 = 40960 > 32768`，必然只驻留 1 CTA。**LDS 是 32KB，本来够 2 个。**

**② 冠军状态不可执行 → agent 重造轮子**

| 源 | 值 |
|---|---|
| `baselines/base.json` | **impl-b 0.1755**（但 `impl-b` **不在 `_common.VARIANTS`**，源码未持久化）|
| `knowledge/best_known.json` | impl-a 0.1824（**event_isolated 旧口径**）|
| 任务 `must_beat` | 0.1824 / 0.2880 |

引擎据此推 `ablate --champion impl-b` —— **一个跑不了的冠军**。agent 只能从 impl-a 重写。
最终 pub-4096 = 0.2906（差 0.9%），而 **impl-b 的 0.28848 只差 0.17%**。

**③ status 首屏两处"下一步"打架**

同一屏同时出现：
```
下一步    ablate —— 冠军 'impl-b' 已定 …
下一步：
  [1] baseline-ref / [1] impl-a / [5] lightop-persist
可用工具（当前状态：有候选待跑 …）
```
原因：`runnable` 没排除"已跑过的变体"，且 `_stage` 被 `if runnable` 覆盖。
agent 读完这一屏就放弃引擎循环，自己手搓。

## 三、四个断点的修法（按依赖排序）

| 顺序 | 断点 | 修法 | 工作量 |
|---|---|---|---|
| **A** | status 自相矛盾 + roofline 不自洽 + 无路线分流门 | ①`runnable` 排除已跑变体、删重复的"下一步"、`_stage` 只由 `plan_next` 反查 ②`roofline_state` 加自洽门（`min(residency_by_lds, residency_by_vgpr)` 与叙述一致，否则 `blocked_by`）③`status` 显示 `binding=… limiter=… gaps=…` ④补路线分流门（achieved/achievable<0.90 且 gap>1.2 时必须有 `route-eval` 候选） | 1 天 |
| **B** | Strategy Memory 空白 + 冠军不可执行 | ①建 `knowledge/strategy_memory.json` + `refuted_methods.json`（schema 见下）②`run`/`branch` 判定后自动 append ③`method_options` 读它 → `blocked_by` ④`persist` 把冠军源码复制进卡并注册变体 ⑤`nextstep` 在 ablate 前校验变体可运行 | 1–2 天 |
| **C** | K-Branch 无编排 | 新增 `loop.py branch --space`：复用 `forge_step`（含 `inspect_so` 体检 private/VGPR/launch_bounds），**选优复用 `loop.py run` 同口径**（不另写计时器），输出 `runs/branch/` | 2–4 天（依赖 B）|

**Strategy Memory 条目 schema**：
```json
{"scope": "card|global", "binding": "...", "backend": "triton|hip|...",
 "method_id": "...", "params": {...},
 "verdict": "effective|ineffective|failed",
 "evidence": "runs/loop|runs/branch 记录路径", "ts": "..."}
```

**为什么 A 必须先做**：本轮 agent 读到的第一屏就是矛盾的，后面所有行为都是在这个矛盾上滚雪球。

## 四、2026-12-04 变化（上图之后已修掉的部分）

> 上图是 2026-12-03 的快照。以下是之后落地的改动，**上图里标黄/标红的项有变化**。
> 每条都有提交号，可 `git show <sha>` 复核。

| 上图节点/项 | 上图状态 | 现在 | 提交 |
|---|---|---|---|
| **P0 换库**（阶梯里「缺：31 方法里没有这一格」）| 🔴 缺 | ✅ **有候选生成 + 脚手架 + 强制门**：`gen_p0_candidates` 产 4-9 条/卡；`scaffold_p0_variant.py` 生成可编译骨架；`run` 强制核对层与语言 | `a850bb0` `a346bfd` |
| **P 层阶梯**（P0→P4 递进）| 🔴 无调度 | ✅ **level 调度器**：`LEVEL_ORDER` + 同层 2 次 NO_GAIN 强制提层 + 跳级说明；五层模拟实测 P0→P1→P2→P3→P4 全通 | `a850bb0` `28b4c10` |
| **晋升机制**（不许一直在 P0）| 🔴 建议式 | ✅ **强制**：7 条硬标准（E1 无进展 / E2 流水线 / E3 排布 / E4 形态到顶 / E5 SASS 未验证 / E6 归因不成立 / E7 分支未优选）+ 3 道硬门（层/语言/跳级） | `a346bfd` `399a7c6` |
| **换语言**（HIP/CUDA）| 🔴 无配方 | ✅ 结构性天花板 → 强制 HIP；配方见 `op-hip-compile/references/build-recipes.md`（含 hbird-gemm 的 aicc + mllvm 调优 flag）；**普通 elementwise 豁免** | `a346bfd` |
| 04 瓶颈归因（`roofline` 叙述与 PMC 矛盾）| 🟡 产物有结论错 | ✅ 已按 PMC 实测修正（真因 VGPR=80，不是 LDS）：`layer_why` / `ceiling.upgrade_path` 改写，原叙述存 `upgrade_path_before_fix` | `4e18af8` |
| 09 验证收益 | ✅ 通 | ✅ 通（另有 A1 端到端转正通道：`run --e2e`，PENDING_E2E 能转正/否决）| `35654e6` |
| 13 选最优/state | 🟡 三源冲突 | ⚠️ 部分：冠军可执行性与三源冲突仍待做 | — |
| 11 策略记忆 | 🔴 空白 | 🔴 仍空白 | — |
| 06/07 分支编排 | 🔴 缺编排 | 🟡 生成侧有 `gen_level_candidates`（按层出题），**K-Branch 选优编排仍缺** | `28b4c10` |

**新增的一个实测结论（上图没有）**：真臂跑 `moe-layer-l1-opt`（72 turns / 1867s），
引擎给 **10 次 P0 指令**，Claude 一次没做，自己造 `impl_i..impl_p` 在 P2 调参拿
`pub-2048 0.1824→0.1752（-3.9%）` / `pub-4096 +0.35%（噪声内）` 收工，判 `inconclusive`。
⇒ **P 层只靠「建议」无效，必须硬门**（这正是 4.3 里强制晋升机制的由来）。
证据：`updates/handoff/REAL-ARM-P-LEVEL-2026-12-04.md`。

**晋升机制的完整规范**（7 条硬标准 / 3 道强制门 / 换语言配方）：
[`docs/ladder/ESCALATION.md`](../../docs/ladder/ESCALATION.md)。**这张图里「P0 换库」那一格已经补上了**，
并且从「建议」变成了硬门 —— 靠提示词说服不了 agent，只能靠 `run` 拒绝。

