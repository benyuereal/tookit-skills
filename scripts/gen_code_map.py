#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 `docs/CODE_MAP.md` —— 按「我要干什么」找文件，而不是按文件名猜。

## 为什么需要它

`scripts/` 有 110 个 .py，`engine/` 有 54 个模块，`pipeline/` 有 7 个模块。
实测的定位成本：

* 同名文件：`scripts/floor.py`（CLI）与 `engine/floor.py`（库）都在，
  `scripts/*_probe.py` 有 5 个（硬件探针），`engine/probe.py`（采信号）是第 6 个；
* 「算地板」这件事的入口在 `scripts/floor.py`，实现却在 `engine/floor.py`，
  而 `advance.py` 里还留着 `read_roofline()` 的转发 —— 新人（和 agent）
  第一次找一定找错；
* 66 个文件里有一半只有 docstring 才能看出用途，文件名（如 `state.py` /
  `inbox.py` / `recall.py`）完全看不出属于哪条链。

所以本文件**由脚本生成、并由测试守住**（`Plugins/ops/tests/test_code_map.py`）：
新增任何 .py 而不更新地图，测试就红。地图会腐烂，除非有人守。
"""
import ast
from pathlib import Path

# 仓库根 = 本文件（scripts/）的上一级。**不要写死 /workspace/...**
# —— P3 之后仓库会在 clone/容器/验收目录里各有一份，写死会读到别人的树
# （生成器第一次跑就把 /workspace/tookit-skills 的 docs/CODE_MAP.md 覆盖了）。
REPO = Path(__file__).resolve().parents[1]

# 角色分组：每组的顺序 = 一个 agent 实际干活时的顺序
GROUPS = [
    ("① 驱动一次优化（入口）", [
        ("scripts/op_bootstrap.py", "从「一个算子题目」到「一张能跑的卡」：算分母、建 9 个文件、登记进仓库"),
        ("scripts/roofline_inputs.py",
         "推导/补齐 roofline_inputs.json —— 结构性字段从卡内登记算，"
         "实测类写 null 并给测法；--from-ledger 取账本可 claim 的最小实测"),
        ("Plugins/ops/engine/loop.py", "队列 → 单实验 → 机器判定 → 落盘记账。CLI + cmd_run 阶段编排 + 六道门/base/账本/视图/动作为单文件（COMP-ENGINE：loop_*.py 已合并回本文件），也是唯一会跑 bench 的地方"),
        ("Plugins/ops/engine/loop_output.py", "loop 的输出契约 + 公共设施：`--json` 单行契约、给 agent 的命令串格式化、路径/卡读取、measure_mode/caliber/floor/nextstep 加载（P3.3 的 L1 层）"),
        ("Plugins/ops/engine/loop_ledger.py", "loop 的账本/atlas 层：记录读取、测量子进程、噪声隔离、可 claim 口径、atlas 实测/对比写回、追加账本（P3.3 的 L2 层）"),
        ("Plugins/ops/engine/loop_gates.py", "loop 的六道门与主张判定：方向预算/瓶颈归因/done_when/停滞父代/容差/claim_gate/decide/judge/_significant（P3.3 的 L3 层）"),
        ("Plugins/ops/engine/loop_base.py", "loop 的 base 可信性层：best_known 读取、base 来源身份、降级判定、方向证伪回写、promote_base（P3.3 的 L4 层）"),
        ("Plugins/ops/engine/loop_impl.py", "loop 的 impl 契约/报告渲染：报告片段、MCP 证据、证据门、base 健康检查、write_report（P3.3 附加层，计划 §3.2）"),
        ("Plugins/ops/engine/loop_promote.py", "loop 的基线晋升：baseline_history、五元组核对、can_promote、cmd_promote、selfdev 预检（P3.3 附加层，计划 §3.2）"),
        ("Plugins/ops/engine/loop_views.py", "loop 的视图/只读子命令：enumerate/resume/next/status/queue/do 的渲染与提示（P3.3 的 L5 层）"),
        ("Plugins/ops/engine/loop_actions.py", "loop 的一次性动作子命令：probe/record/claim/report/impl-broken/direction-refuted/stalled/refute/verify/adopt/toolbox + e2e 门（P3.3 附加层，计划 §3.2）"),
        ("Plugins/ops/engine/loop_run_gates.py", "loop run 的门阶段（P3.3b）：run_precheck（状态/候选队列/预算/天花板门）+ run_resolve_base（base 角色/自比/冠军/自研预检 + 测量计划）"),
        ("Plugins/ops/engine/loop_run_measure.py", "loop run 的测量/交付阶段（P3.3b）：run_measure（HCU 采样 + repeat_measure）+ run_deliver（收据/bench_std/精度探针）"),
        ("Plugins/ops/engine/loop_run_eval.py", "loop run 的判定/记账阶段（P3.3b）：run_evaluate + 单变体 _decide_variant/_record_variant"),
        ("Plugins/ops/engine/loop_run_final.py", "loop run 的交付/归因阶段（P3.3b）：run_finalize（bench_std 判定对账/方向证伪回写/晋升/报告/JSON）+ run_record_state"),
        ("Plugins/ops/engine/strategy.py",
         "优化策略分情况：baseline 后端（triton/cuda/hip/vendor）+ 性能等级（util）"
         "→ hip-rewrite / port-then-optimize / native-tune / vendor-tune"),
        ("Plugins/ops/engine/deliverable.py", "交付物校验（bench_std/口径/引擎指纹）"),
        ("Plugins/ops/engine/paths.py", "仓库/卡/产物路径解析"),
        ("Plugins/ops/engine/yaml_edit.py", "YAML 文本级编辑（保注释）"),
        ("scripts/analyze_transcript.py",
         "attempt transcript 缺陷分析器（A–J 规则，定时巡检用）"),
        ("scripts/advance.py", "多轮编排：plan → gate → run → judge → record → replan，一轮没人值守也能走完"),
        ("scripts/acceptance_gate.py", "开 C 臂前的「模块化真卡验收闸」：M1 PMC / M2 流水线文档 / M3 ISA / M4 判定链，每模块 1 正 1 反，FAIL 或 SKIP 都不许开 C"),
        ("scripts/tools/explore.py", "没有候选时从通用信号出题（**拟做**，不是待做）。CLI，实现在 engine/propose.py"),
        ("scripts/floor.py", "「还能优化多少」出一个数。CLI，实现在 engine/floor.py"),
    ]),
    ("② 库（engine/，无 CLI）", [
        ("Plugins/ops/engine/card.py", "读算子卡的**唯一入口**：两种 candidates 顶层格式、overlay 合并、五段缺省"),
        ("Plugins/ops/engine/floor.py", "地板唯一实现：derive 模型 → roofline.json → atlas 卡，取不到不抛异常、把缺什么写进 missing"),
        ("Plugins/ops/engine/signals.py", "采信号：derive 几何量 / runs 达成 / 已实现变体 / 方向预算，集中取一次"),
        ("Plugins/ops/engine/propose.py", "信号 → 候选（七条规则）+ 人读渲染。**对外文本是契约**，改话术要当改接口"),
        ("Plugins/ops/engine/ledger.py", "记账：候选计划、判死/停滞流水、overlay、进度文件、judge 判定搬用"),
        ("Plugins/ops/engine/caliber.py", "数字五元组：口径指纹 + 代码 md5 + sclk + 窗口 + 分母；缺一即不可比"),
        ("Plugins/ops/engine/receipts.py", "测量收据的唯一实现：写/读/校验；没收据的数字不能 claim（diagnostic vs claimable 的界）"),
        ("Plugins/ops/engine/decisions.py", "判定字符串的唯一解释处：is_accepted() 排除 ACCEPTED_VS_TASK_BASELINE（只赢题目基线不算接受，防假胜利从冠军层漏回）"),
        ("Plugins/ops/engine/cli.py", "explore / floor 的薄 CLI 层：只解析参数、打印、定退出码"),
        ("Plugins/ops/engine/judge.py", "从 description+shapes 生成 judge、GPU 校准并**冻结容差**（fail-closed）"),
        ("Plugins/ops/engine/ablate.py", "消融流水线：champion 逐项删方法 → 引擎测 → 自动生成 ablate spec（归因仍由 scripts/tools/ablate.py 算）"),
        ("Plugins/ops/engine/attribution.py", "按运行阶段消融归因：六族 × 分段 × 消融轴表 + Attribution 账本（加总对账 / 显著性 / 轴筛选）"),
        ("Plugins/ops/engine/_loader.py", "按路径加载模块的唯一实现（sys.modules 缓存；失败清理缓存）"),
        ("Plugins/ops/engine/guard.py", "命令级守卫：测量只能走 loop.py run；只读查看放行（D1 的代码级强制）"),
        ("Plugins/ops/engine/nextstep.py", "唯一的策略实现：算出「下一步做什么」（run/implement/explore/fix/stop）"),
        ("Plugins/ops/engine/selfdev.py", "自研层纪律：diagnose（layer→next_move）/ 四角色守卫 / cost_account / fusion_check / 三状态 / 两证据门 / batch_standings"),
        ("Plugins/ops/engine/toolbox.py", "引擎工具清单的唯一真源：TOOLS 表（id/what/when/cmd）+ 按 stage 渲染（status 用它把已有工具暴露给 agent）"),
        ("Plugins/ops/engine/persist.py", "写回通道（P0 有状态）：attempt 收尾把账本/receipts/knowledge/base/overlay 幂等回写仓库卡 + 读回验证；失败显式、防泄漏"),
        ("Plugins/ops/engine/strategy_memory.py", "策略记忆数据层：knowledge/strategy_memory.json 的唯一读写入口（load/append/query/as_refuted）；method_options 的死路过滤读它"),
        ("Plugins/ops/engine/paired.py", "四轮 AB/BA 配对测量：奇数轮控→候选、偶数轮候选→控；四轮全过才 improved；每 case 独立 max_regression_pct"),
        ("Plugins/ops/engine/ablate.py", "冠军 top-2 消融**编排**（只编排不判定）：挑改动→生成 spec→调 scripts/tools/ablate.py 单一判据→缺件记 None→落 runs/ablate；下游 selfdev.derive_ablation_evidence 消费"),
        ("Plugins/ops/engine/orchestrator.py", "**循环拥有者**：iterate 控制流 + CLI（可 fake 单测）"),
        ("Plugins/ops/engine/driver.py", "兼容 shim：转发到 orchestrator（旧命令/测试仍可用）"),
        ("Plugins/ops/engine/contract.py", "迭代契约：IterationRecord / Backend 接缝 / 判定与噪声策略"),
        ("Plugins/ops/engine/prompt.py", "给 agent 的结构化 prompt（反馈块 + 落卡硬约束）"),
        ("Plugins/ops/engine/task_split.py", "任务拆小：下一个候选 → 一件 20 分钟能做完的事（register/implement/tune/ablate），文本在 instrument/prompts/task.md"),
        ("Plugins/ops/engine/backends.py", "三类 backend：Fake / WorkspaceGit / ClaudeAgent / EngineEvaluator 的组合门面"),
        ("Plugins/ops/engine/iterate.py", "工作流反转的 CLI：agent 只交实现，测量/判定/记账由引擎做"),
        ("Plugins/ops/engine/purpose_policy.py",
         "purpose 豁免策略的唯一实现：白名单/加载期校验/自动登记/补登提示队列（ablation/calibration 不参与 claim）"),
        ("scripts/coordinate.py", "进程级协调者：在不依赖模型自觉性时验证引擎能否闭环（非产品主路）"),
    ]),
    ("③ 判「对不对 / 算不算数」", [
        ("scripts/coverage_check.py",
         "覆盖率守门（T2）：读 coverage json，按阈值表检查关键模块，红则 rc≠0"),
        ("scripts/opcheck.py", "算子卡的共用检查模板：正确性 / padding / 边界，别再给每张卡抄一份测试"),
        ("scripts/opverify.py", "按 contract.yaml 判定一次 run 是否通过（done_when 的外部裁决点）"),
        ("scripts/check_semantics.py", "比较两个实现前，先断言它们干的活是一样的"),
        ("scripts/check_skill_names.py", "SKILL.md 的 frontmatter name 必须与目录名一致 —— 否则 Claude Code 静默丢弃该 skill（实测 25 个里丢 4 个）"),
        ("scripts/tools/check_means.py", "手工候选必须先写清算理，再开跑"),
        ("scripts/tools/check_expect.py", "候选的 expect 必须是数值（散文要显式带 expect_confidence: low）"),
        ("scripts/check_card_semantics.py", "卡片与源文件语义一致性检查（D8 的机器判据）"),
        ("scripts/check_schema_fields.py", "加字段前先问一句：这个字段 schema 认不认"),
        ("scripts/check_transform.py", "C1 验收：每条 surface 必须能落到「具体改法」"),
        ("scripts/tools/check_diagnosis.py", "诊断记录必须带「假设 → 判定」四字段"),
        ("scripts/check_curriculum.py", "surfaces.yaml 与 curriculum.yaml 的一致性"),
        ("scripts/check_s_direction.py", "找出「S 项满分但整体没变快」的卡（方向门）"),
        ("scripts/anticheat.py", "盲测前的最后一道闸：实现里不许夹带题目特定信息"),
    ]),
    ("④ 量得准（测量原语）", [
        ("scripts/opbench.py", "算子微基准的通用计时与统计（标准库优先，torch 可选）"),
        ("scripts/tools/measure_mode.py", "测量模式的单一真源。**它决定一个结论能不能被 claim**"),
        ("scripts/bench_preflight.py", "跑任何 bench 之前的前置检查。**默认开，不是可选项**"),
        ("scripts/efficiency.py", "MFU / MBU 利用率计算器（分母带来源，放置条件必填）"),
        ("scripts/results_schema.py", "给 perf 实测结果强制加上「运行放置条件」"),
        ("scripts/geomean.py", "跨 shape 的几何平均加速比，作为主指标"),
    ]),
    ("⑤ 看硬件（PMC / 带宽 / ISA / 环境）", [
        ("scripts/pmc.py", "PMC CSV 的可执行解析器（唯一权威实现）"),
        ("scripts/pmc_probe.py", "逐个数一遍：这个 PMC 字段在本机到底采不采得到"),
        ("scripts/pmc_tools.py","PMC/XCompute 工具的探测→真采→证据落盘（「确实分析过」的证据链）"),
        ("scripts/pmc_kernel_driver.py","PMC 采集用的真实 kernel 驱动（从卡内 baselines/impl.py 加载）"),
        ("scripts/probe_pattern.py", "访存 run-length 扫描：拿到「这个访问模式自己的带宽上限」"),
        ("scripts/probe_stream.py", "本机流式带宽实测（只读 / copy / 纯写三种口径分开命名）"),
        ("scripts/bw_calibrate.py", "标定「访存模式 → 可达带宽」的阶梯，产出 bw-ladder.yaml"),
        ("scripts/tools/isa_probe.py", "让 agent 自己能看汇编，而不是靠人肉查一次"),
        ("scripts/env_probe.py", "跑任何 kernel/bench 之前，先确认环境真的能用"),
        ("scripts/gpu_guard.py", "这块卡现在能不能用来做测量"),
        ("scripts/gpu_window.py", "统一回答「现在能不能跑 GPU」：独占标记 + hy-smi 采样 + arm 进程（FIX13；--status/--wait/--hold）"),
        ("scripts/lang_select.py", "这个算子、这个场景，该用什么语言实现"),
    ]),
    ("⑥ 造实现（forge / 骨架 / 设计空间）", [
        ("scripts/kernel_scaffold.py", "从访问模式模板生成**可编译的** kernel 骨架"),
        ("scripts/variant_forge.py", "从现有 Triton 模板生成**参数化变体**"),
        ("scripts/forge_step.py", "「诊断 → 造变体 → 编译 → 测量」里造+编译的那一环"),
        ("scripts/tools/design_space.py", "枚举 tile 配置并预测哪个好"),
        ("scripts/tools/method_options.py", "从方法目录里挑「当前瓶颈轴该试哪些方法」：只排序、不判定"),
        ("scripts/innovate.py", "P0–P3 全失效后的算法级重写候选：gate（P0–P3 否证）+ precondition 三态判定，只排序、不判定"),
        ("scripts/fmla_patch.py", "给 FlashMLA-das 打 d=512 支持补丁"),
        ("scripts/minimal_repro.py", "kernel 崩了/算错了，用递减实验定位到根因"),
        ("scripts/tools/ablate.py", "消融归因（纯读：不跑 bench / 不写 runs/ / 不改卡片）—— **判据唯一实现**（3×MAD）"),
        ("scripts/attribution.py", "阶段消融的 CLI：menu 出本轮该试的轴 / prompt 给 agent / record 写账本 / show 读回"),
        ("Plugins/ops/engine/ablate.py",
         "冠军 top-2 归因的**编排**（FRAMEWORK-ABSORB 恢复）：找记录 → 生成 spec → 调 "
         "scripts/tools/ablate.py 单一判据 → 缺件记 None → 落 runs/ablate/*.jsonl"
         "（next 的 ablate 派发靠它才跑得通）"),
    ]),
    ("⑦ 评分与治理（深度 / 覆盖 / 质量）", [
        ("scripts/self_iteration.py", "「自我迭代能力」评分器（六步链路是否接通）"),
        ("scripts/self_evolve.py", "把这一轮的赢家封存成下一代的基线，再打一轮"),
        ("scripts/calibrate.py", "EV 事前校准：expected_effect 到底兑不兑现"),
        ("scripts/aggregate.py", "按家族聚合，让「哪张卡优化得最好」变成一个可排序的问题"),
        ("scripts/rank_impls.py", "跨实现排序的唯一口径"),
        ("scripts/skill_eval.py", "把 `<skill>/evals/evals.json` 里的用例真的跑一遍"),
        ("scripts/run_evals.py", "evals 静态检查器：结构 + 全库 id 唯一性"),
        ("scripts/design_metrics.py",
         "v2 设计验收指标（attempt 级 telemetry，只读）：engine 读占比 / 首次 run 耗时 / 工具分布"),
        ("scripts/trace_report.py",
         "结构化迭代轨迹的报告器：单 attempt 时间线 / 多 attempt 聚合（rule_id 命中率、"
         "工具分布、耗时分解）；输入 `<attempt>/trace/events.jsonl`"),
        ("scripts/review_apply.py", "把人的审阅结果落到卡片 progress —— **人只有降级权，没有提权**"),
    ]),
    ("⑧ 登记 / 检索 / 索引", [
        ("scripts/card_sync.py", "一张卡要登记的 5 个位置，一个入口全管"),
        ("scripts/gen_card_index.py", "每张卡根目录的 `INDEX.md`（agent 只读这一页）"),
        ("scripts/gen_gaps.py", "生成 op-atlas/gaps.md：已知未覆盖 + 证据缺口"),
        ("scripts/gen_tool_registry.py", "由 tool_probe 的**实跑结果**生成工具注册表"),
        ("scripts/recall.py", "跨卡检索 memory/ledger.jsonl：按 (bound,signal)/card 过滤"),
        ("scripts/state.py", "状态看板：扫 progress.stage，输出阶段分布"),
        ("scripts/ingest.py", "按 ingest/schema.yaml 从外部语料抽吸纳记录"),
        ("scripts/ingest_check.py", "吸纳记录的守卫"),
        ("scripts/inbox.py", "把一次 agent 产出追加成一条**待审记录**（append-only）"),
        ("scripts/opmanifest.py", "执行身份冻结（T10 / P0-1，原 T2，缺陷 D9）"),
    ]),
    ("⑨ 基建 / 工具链", [
        ("scripts/tool_probe.py", "逐个真跑一遍，把工具可用性变成机器判据"),
        ("scripts/opgate_checks.py", "ops 门禁的检查函数（从 hooks/ops_gate.py 拆出来）"),
        ("scripts/json_schema_mini.py", "零依赖 JSON Schema 子集校验器"),
        ("scripts/roofline_golden.py", "模板的**绝对正确性**校验"),
        ("scripts/hygon-upstream-sync.py", "HYGON-AI GitHub 开源上游同步工具（dcu skills 用）"),
        ("scripts/gen_code_map.py", "生成 docs/CODE_MAP.md 本身（按角色分组；由测试守护，不许腐烂）"),
        ("scripts/template_render.py", "scripts 侧的模板渲染器（{{key}} 占位；与 Plugins/ops/instrument 同语义）"),
        ("scripts/backfill_atlas_comparison.py", "一次性回填：已有 event_isolated 实测 → atlas last_verdict.comparison（D3）"),
        ("scripts/tools/check_closed_loop.py", "闭环四查：prompt 携带记录 / KEEP 落点 / 交付可追溯 / 自量 vs 引擎同变体差"),
        ("scripts/card_spec_check.py", "卡 vs 题面：逐条比对输入/形状/dtype/常量/归一化，防止在错题上跑出假赢"),
        ("scripts/smoke_e2e.py", "端到端冒烟：候选→出数→主仓 ledger→证据→claim→计分器，六步串跑"),
        ("scripts/tools/card_doctor.py", "卡片可复核性体检：口径/证据源/候选参数/精度门，离线可跑，有 FAIL 即非零退出"),
        ("scripts/baseline_history.py", "基线晋升历史（跨卡索引）：面对新题先查同族上谁赢过，只读"),
        ("scripts/tools/distill_knowledge.py", "从卡的 runs/loop 账本蒸馏 knowledge/best_known.json（知识/证据分离；幂等，--check 可校验）"),
        ("scripts/opbench_progress.py", "三臂进度一览：status/wall/bench_std/每档 ms+TF，并标 uuid 不合题面与缺 impl"),
        ("scripts/tools/compare_bench.py", "只用五元组判断两份 bench_std 是否可比；缺字段/口径/代码/同频/窗口/分母任一不符即拒收"),
        ("scripts/caliber_stamp.py", "给旧 bench_std 标 comparable=false（不改数字）；缺字段就是不可比，不编造 sclk"),
        ("scripts/doc_cmd_check.py", "文档里的 `python3 -I <path>` 是否存在：把「文档写了但跑不到」变成可执行门禁（--baseline 只报新增）"),
        ("scripts/segment_profile.py", "不改被测实现，按 kernel 拆段 + 量段间空档：回答「固定开销占比」和「该不该换段」"),
        ("Plugins/ops/engine/ctx.py", "runs/ctx.json 与从产物推导当前阶段（phase 真源 = plan_next）"),
        ("scripts/ctx_status.py", "ctx.py 的 CLI 入口（engine 层不放 CLI）"),
        ("scripts/verify_cmd_l4.py", "L4（业务）验证：真跑 plan_next 给的 cmd 并检查产物"),
        ("scripts/brief.py", "从工作沉淀 brief.md：分区 + 幂等 + 人工区保护"),
        ("scripts/tools/pmc_counters.py", "本卡可用 PMC 计数器清单（从 XML 定义解析 + 真机核对）"),
        ("scripts/tools/rocprof_trace.py", "rocprofv2 / hipprof 的统一 trace 包装器（三种模式一个 JSON）"),
        ("scripts/mcp_toolbox_server.py", "MCP 工具服务器：把 engine/toolbox.py 的 17 个工具注册成 Claude Code 可调用的 MCP tools"),
        ("Plugins/ops/engine/tool_evidence.py", "工具输出落盘与格式化：report「依据」段的数据源"),
        ("Plugins/ops/engine/stage_prompt.py", "stage 模板渲染：role/rules/context/next 四段"),
        ("Plugins/ops/prompts/stages/no_candidate.md", "stage 模板：还没有候选"),
        ("Plugins/ops/prompts/stages/has_candidate.md", "stage 模板：有候选可跑"),
        ("Plugins/ops/prompts/stages/has_champion.md", "stage 模板：已有冠军"),
        ("Plugins/ops/prompts/stages/blocked.md", "stage 模板：卡住"),
        ("Plugins/ops/prompts/stages/stop.md", "stage 模板：停止"),
        ("scripts/check_reachability.py", "可达性检查：构造最小状态问 plan_next，替代「真臂碰不碰得到」"),
        ("scripts/gen_p0_candidates.py", "从 registry 生成 P0 换库候选（三级覆盖判据）"),
        ("scripts/layered_report.py", "分层报表 + 跳级检测（P0-P4 五层）"),
        ("scripts/surface_levels.py", "surfaces.yaml 的 level 分布统计（判据脚本）"),
        ("scripts/check_data_contract.py", "数据契约验收：docs/judgment/DATA-CONTRACT-AUDIT.md §五 10 条判据的可执行版"),
        ("scripts/scaffold_p0_variant.py", "P0 换库脚手架：给换库候选生成可填的实现文件 + 两处注册说明"),
        ("scripts/gen_level_candidates.py", "按 P1/P2/P3/P4 层级从 surfaces.yaml 生成候选"),
        ("scripts/send_report_email.py", "定时进展邮件发送器：把巡检结论发到配置的收件人；缺授权码时落盘到 claude-session/reports/"),
        ("Plugins/ops/engine/escalation.py", "P 层与实现语言的强制晋升规则（硬标准 E1-E7 + 强制门）"),
        ("Plugins/ops/engine/deadlock.py",
         "FIX16 死锁出口：gate.language 拒绝时的三段（分段 HIP/诊断通道/方向重开）+ 诊断准入判据 + 重开证据判据"),
        ("Plugins/ops/skills/op-hip-compile/references/build-recipes.md", "HIP/CUDA 编译配方（含 hbird-gemm 高端 flag）"),
        ("Plugins/ops/engine/opt_matrix.py", "传统优化手段阶梯 P0-P3 的可执行决策矩阵（打满即停 + 海光 P2 跳过）"),
        ("Plugins/ops/engine/attribution.py",
         "消融与归因的结构化账本：6 个算子族的分段/消融轴 + 「加总对得上 / 显著才算结论 / 缺数据显式记」三条机器判据"),
        ("Plugins/ops/engine/constants.py",
         "口径常量单源：CU/WAVE、VGPR/LDS 预算、带宽四档（引用 constants.yaml/bw-ladder）"),
        ("Plugins/ops/engine/gpu_window.py",
         "GPU 测量窗口前置检查（FIX10）：被占则快速拒测，给 rule_id/retry_hint/retry_after_s"),
        ("Plugins/ops/engine/trace.py",
         "结构化迭代轨迹的唯一写入实现（TRACE-1）：10 类事件 append 到 "
         "`<attempt>/trace/events.jsonl`；有界队列+后台线程（满则丢）、故障静默降级，"
         "`OPS_TRACE` 默认 on"),
        ("Plugins/ops/engine/perf_evidence.py",
         "性能证据门：按 direction 要求 PMC/ISA/trace 产物 + isa_expect 对账（有证据≠证据支持做法）"),
        ("Plugins/ops/engine/perf_targets.py",
         "每张卡的**性能目标**：从该卡 roofline 推达标线（带宽利用率 / 算力利用率 / 达成率），供 nextstep 的收工门当硬判据 —— 跑赢基线不算交付"),
    ]),
    ("⑩ pipeline/（Blackboard/契约/调度/影子，P0-D/P1/P2/P5/FIX4 新增）", [
        ("Plugins/ops/pipeline/blackboard.py", "Blackboard 单一状态 + brief/status/stage 三种渲染视图（P0-D 骨架，**不接运行时**）"),
        ("Plugins/ops/pipeline/blackboard_build.py", "从卡产物（roofline/账本/base/knowledge/candidates）构建只读 Blackboard（原 shadow.py 构建器，COMP-SURFACE 迁出）"),
        ("Plugins/ops/pipeline/contracts.py", "Stage/Tool/Artifact/Action 契约的唯一形状与枚举单源（P0-D/P2-A）"),
        ("Plugins/ops/pipeline/shadow.py", "**兼容 shim（DEPRECATED）**：re-export blackboard_build（W1/W2 旧 import 路径）；P1-B 对账已删"),
        ("Plugins/ops/pipeline/gates.py", "7 个 gate 纯谓词 + GATES + HOOK_GATE_HINTS + evaluate_gate（P2-B 迁出；stage 机删除后由 task_registry 复用）"),
        ("Plugins/ops/pipeline/stage_registry.py", "**兼容 shim（DEPRECATED）**：只 re-export pipeline/gates 的门；stage 机已删除，见 docs/design/DELSTAGE.md"),
        ("Plugins/ops/pipeline/stop_policy.py", "停止判定的唯一策略：四来源阈值 + 影子对账（P1-A，**影子模式**）"),
        ("Plugins/ops/pipeline/task_registry.py", "P5-A：12 条 TaskSpec 的 **loader**（纯新增，不接运行时）"),
        ("Plugins/ops/pipeline/command.py", "命令模板渲染（FIX4 P1-1）：12 个 task 的 command **唯一**渲染口径"),
        ("Plugins/ops/pipeline/rules.py", "阻塞规则目录（FIX4 P0-2）：decision / executor / compose / render 的**唯一** blocked 来源"),
        ("Plugins/ops/pipeline/producers.py", "产物生产者注册表（FIX4 P0-1）：ArtifactKind → 生产者，tools.collects ↔ TaskSpec.upstream 闭合"),
        ("Plugins/ops/pipeline/decision.py", "P5-B：State signature + 决策表 + ``next_task``（**纯函数、唯一路由、不接运行时**）"),
        ("Plugins/ops/pipeline/executor.py", "P5-E：统一执行器契约 —— TaskSpec → 可审计 ExecutionPlan + downstream 齐全判定（**不执行**）"),
        ("Plugins/ops/pipeline/compose.py", "P5-F：组合层 signature → decision → execution → prompt（影子流水线，不接运行时）"),
        ("Plugins/ops/pipeline/render.py", "P5-C：Prompt 三层组装 + 自动任务卡（纯新增，**不接运行时**）"),
        ("Plugins/ops/engine/v2_shadow.py", "W1 接线：next --json 的 v2 只读影子块（默认开启，OPS_V2=off 关；不 print 不判停）"),    ]),
]


def collect_actual():
    actual = set()
    for p in sorted((REPO / "scripts").glob("*.py")):
        actual.add("scripts/%s" % p.name)
    for p in sorted((REPO / "Plugins/ops/engine").glob("*.py")):
        if p.name == "__init__.py":
            continue
        actual.add("Plugins/ops/engine/%s" % p.name)
    for p in sorted((REPO / "Plugins/ops/pipeline").glob("*.py")):
        if p.name == "__init__.py":
            continue
        actual.add("Plugins/ops/pipeline/%s" % p.name)
    return actual


def first_doc_line(p: Path) -> str:
    try:
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return ""
    for line in (ast.get_docstring(tree) or "").splitlines():
        s = line.strip()
        if s and not s.startswith("#") and not s.startswith("```") \
                and not set(s) <= set("=-"):
            return s[:100]
    return ""


def main():
    # COMP-ENGINE（2026-12-06）：其它压缩轨会删/并文件，GROUPS 里的死链
    # 不应让生成器永久 rc=1（否则地图再也没法自愈）。生成时**过滤**死链并告警；
    # 未分组仍然报错（新增文件必须登记）。想清理 GROUPS 仍建议手动删死链行。
    _alive = [(title, [(rel, desc) for rel, desc in items if (REPO / rel).is_file()])
              for title, items in GROUPS]
    GROUPS[:] = _alive
    listed = {rel for _, items in GROUPS for rel, _ in items}
    actual = collect_actual()
    missing = sorted(actual - listed)
    # 死链 = 地图里写了、但文件不存在。**不能**用 listed - actual 算：
    # GROUPS 里还包含 scripts/tools/*.py、prompts/stages/*.md、skills/*/references
    # 等「有效但不在 collect_actual 强制范围内」的路径 —— 那样会天天误报，
    # 生成器永远 rc=1（2026-12-06 C1 修复）。
    dead = sorted(p for p in listed if not (REPO / p).is_file())
    if missing:
        print("!! 未分组（必须补进 GROUPS）：")
        for m in missing:
            print("   %-40s %s" % (m, first_doc_line(REPO / m)))
    if dead:
        print("!! 地图里有但仓库里没有（死链，必须从 GROUPS 删掉）：")
        for d in dead:
            print("   %s" % d)

    L = []
    L.append("# 代码地图（CODE_MAP）")
    L.append("")
    L.append("> 用途：**按「我要干什么」找文件，不按文件名猜。**")
    L.append(">")
    L.append("> 本文件由 `scripts/`、`Plugins/ops/engine/` 与 `Plugins/ops/pipeline/` 的实际文件生成，")
    L.append("> 并由 `Plugins/ops/tests/test_code_map.py` 守住：新增 .py 而不更新地图，测试会红。")
    L.append("> 地图会腐烂，除非有人守。")
    L.append("")
    L.append("## 一、分层约定（先看这一节，再看表）")
    L.append("")
    L.append("| 位置 | 是什么 | 规矩 |")
    L.append("|---|---|---|")
    L.append("| `Plugins/ops/engine/` | **库** | 少数自带 CLI（`loop.py`/`iterate.py`/`orchestrator.py`/`task_split.py`，都是可运行工具）；其余只做实现，不做 IO 之外的副作用 |")
    L.append("| `scripts/` | **CLI / 一次性工具** | 薄，负责 argparse + 打印 + 退出码；实现尽量沉到 engine/ |")
    L.append("| `Plugins/ops/skills/op-*/` | **卡**（数据 + 该卡的 bench 适配器） | 卡里只放这一张卡独有的东西：contract / shapes / candidates / bench/ |")
    L.append("| `Plugins/ops/pipeline/` | **契约 / 决策 / 影子层** | 形状、渲染、门谓词、决策表；不 import engine、不接运行时 |")
    L.append("| `Plugins/ops/tests/` | **契约测试** | 每条测试对应一条纪律，不是覆盖率 |")
    L.append("")
    L.append("**同名不是笔误，是分层**：`scripts/floor.py` 是 CLI，`engine/floor.py` 是实现；")
    L.append("`scripts/tools/explore.py` 是 CLI，`engine/propose.py` 是实现。找实现去 engine/，找命令去 scripts/。")
    L.append("")
    L.append("## 二、命名约定")
    L.append("")
    L.append("| 前缀 | 含义 | 例子 |")
    L.append("|---|---|---|")
    L.append("| `load_*` | 只读数据，不做判定 | `card.load_candidates` |")
    L.append("| `resolve_*` | 从多个来源合成**一个**值；合不出来不抛异常，把缺什么写进 `missing` | `floor.resolve` |")
    L.append("| `build_*` | 构造（落盘前） | `op_bootstrap.build_card` |")
    L.append("| `check_*` | 返回问题列表，不抛异常 | `budget_problems` |")
    L.append("| `cmd_*` | `loop.py` 的一个子命令 | `cmd_run` |")
    L.append("| `_engine(\"x\")` | 延迟加载兄弟模块，避免包依赖 | 各 CLI 的入口 |")
    L.append("")
    L.append("## 三、我要做什么 → 看哪个文件")
    L.append("")
    L.append("| 我要… | 从这里进 | 说明 |")
    L.append("|---|---|---|")
    entry = [
        ("来一个全新算子（只有题目和数学式）", "`scripts/op_bootstrap.py`", "算分母、建 9 个文件、自动登记；建完就能 `loop run`"),
        ("跑一次实验并记账", "`Plugins/ops/engine/loop.py -C <卡> run <候选>`", "六道门 + 精度门 + 落账 + 写回 atlas"),
        ("让引擎自己多跑几轮", "`scripts/advance.py`", "plan → gate → run → judge → record → replan"),
        ("卡上没有候选了，出几道题", "`scripts/tools/explore.py`", "从 roofline/带宽/占用率出**拟做**；不是待做"),
        ("知道「还能优化多少」", "`scripts/floor.py`", "内存/算力地板 + remaining + gate"),
        ("判一个实现对不对", "`scripts/opcheck.py`", "正确性 / padding / 边界"),
        ("判一次 run 算不算数", "`scripts/opverify.py`", "按 contract.yaml 裁决"),
        ("看硬件还能榨多少", "`scripts/pmc.py` / `probe_pattern.py` / `isa_probe.py`", "PMC / 访存上限 / 汇编"),
        ("查「这个操作以前谁做过」", "`scripts/recall.py`", "跨卡检索"),
    ]
    for what, where, note in entry:
        L.append("| %s | %s | %s |" % (what, where, note))
    L.append("")
    L.append("## 四、全量清单（按角色分组，共 %d 个文件）" % len(listed))
    L.append("")
    for title, items in GROUPS:
        L.append("### %s" % title)
        L.append("")
        L.append("| 文件 | 职责 |")
        L.append("|---|---|")
        for rel, desc in items:
            L.append("| `%s` | %s |" % (rel, desc))
        L.append("")
    L.append("---")
    L.append("")
    L.append("## 五、这张地图怎么维护")
    L.append("")
    L.append("1. 新增 `.py` → 在 `GROUPS` 里加一行（生成器在 `scripts/gen_code_map.py`）；")
    L.append("2. 跑 `python3 -I scripts/gen_code_map.py` 重生成；")
    L.append("3. `pytest Plugins/ops/tests/test_code_map.py` 必须绿。")
    L.append("")
    L.append("测试守两件事：**仓库里每个 .py 都在地图里**、**地图里每个路径都真实存在**。")
    L.append("（`test_code_map.py` 的路径正则认 `scripts/` 与 `engine/`；`pipeline/` 组由生成器的")
    L.append("`missing/extra` 双向检查兜底。）")
    L.append("只守前者会留下死链，只守后者会漏新文件。")
    L.append("")

    out = REPO / "docs/CODE_MAP.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("写出 %s（%d 个文件，%d 行）" % (out, len(listed), len(L)))
    if missing:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
