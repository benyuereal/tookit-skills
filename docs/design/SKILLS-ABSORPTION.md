# SKILLS-ABSORPTION · 非 ops skills 吸收结论与方案

> **轨道**：SKILLS-ABSORB（只读盘点 + 结论；**不动代码 / 不动卡数据**）
> **基线**：`main` = `1f45005`（`docs(updates): 36 份交接按主题合并为 5 份主文档`），分支 `wip/skills-absorb`
> **取数口径**：`git ls-files` / `git grep` / `wc -l` 静态统计（不含被 `.gitignore` 排除的 `**/runs/` 运行态）；
> 注意力成本取 attempt-66/67/68/69/70 的**真实 transcript**（`/tmp/opbench-archive/*-transcripts/opb_c/…`）
> **判定结果**：**吸收 2 / 参考不吸收 12 / 归档不吸收 7**（共 21 个判定项，覆盖 8 个插件域 / 130 个 dcu 顶层 skill）
> **结论先行**：**专注算子优化，不全管。**

---

## 0. 一句话回答业主

**该吸收的只有 2 条，都进 `ops` 既有文件，不新增 skill；其余 12 组只留一行指针、7 组归档。**
理由不是「dcu 域没价值」，而是**它的价值与「算子自动迭代」这条主线不重叠，且已经在稀释测量口径的注意力**——
真臂证据：C 臂 5 轮 **524 次工具调用**，访问 `Plugins/dcu-*` **0 次**，`Skill()` 实际只加载 **2 个 skill**（全在 ops）；
而 `ops` 自己的描述里已经混进 `dcu-*` 名字，`docs/judgment/EVALS.md:41-42` 记录过因此产生的**真实误路由**。

---

## 1. 清单：每个 skill 域的用途、体量、相关性、引用证据

### 1.1 口径说明（先说清任务书那几个数是怎么来的）

任务书给的 `dcu-perf 37.9k / dcu-inference 17.3k / dcu-operators 9.1k / dcu-troubleshooting 5.3k / dcu-core 3.6k`
**不是 md 行数，是 Python 代码行数**（`git ls-files Plugins/<域> | grep '\.py$' | xargs wc -l`）：

| 域 | 任务书数字 | 实测 `.py` 行 | 对得上 |
|---|---|---|---|
| dcu-perf | 37.9k | **37,916** | ✅ |
| dcu-inference | 17.3k | **17,344** | ✅ |
| dcu-operators | 9.1k | **9,074** | ✅ |
| dcu-troubleshooting | 5.3k | **5,264** | ✅ |
| dcu-core | 3.6k | **3,598** | ✅ |

> 口径澄清很重要：按 **md 行数**排，最大的也是 `dcu-perf`（58,365 行），但其中 **6.1 MB 来自 3 个「数据灌水」skill**（§1.3）。
> 后文两套数都给，避免再出现「按哪套口径算」的争论。

### 1.2 八个插件域总表

`git ls-files` @ `1f45005`。`sub-skill` = `Plugins/<域>/skills/*/SKILL.md`（不含域级 SKILL.md、不含 5 个嵌套子 skill）。

| 域 | 用途（一句话） | 文件 | KB | py 行 | md 文件 | md 行 | sub-skill | 与算子自动迭代直接相关 | 被 ops 引用 |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| **ops**（本域） | 一算子一目录：契约/变体/档位/基准/台账 + 引擎 `loop.py` + 3 知识域 | 812 | 5,355 | 63,786 | 285 | 17,394 | 28 | **就是本体** | — |
| `dcu-perf` | 剖析方法论、算子优化闭环、推理优化、LLM benchmark、profiler 分析、PR 优化史 | 253 | 7,972 | **37,916** | 102 | **58,365** | 31 | **部分**（3 组正相关，其余是模型/服务级） | 5 |
| `dcu-inference` | vLLM/SGLang 部署调优、精度定位、自定义算子、MIGraphX、模型部署目录 | 187 | 2,080 | 17,344 | 94 | 27,962 | 25 | 否（框架部署层） | **0** |
| `dcu-operators` | CUDA→HIP 移植、HIP/Triton 开发、kernel wiki、MoE 融合源码索引 | 204 | **10,041** | 9,074 | 93 | 8,299 | 25 | **部分**（移植/开发/wiki 正相关；源码索引是地图） | **6** |
| `dcu-troubleshooting` | XID/SXID、VM fault、crash、分布式 hang、训练/VLLM 精度 | 72 | 441 | 5,264 | 38 | 3,752 | 9 | 否（模型级精度/故障） | 1 |
| `dcu-env` | SSH、环境检测、DTK/驱动、容器、hy-smi、NUMA、RCCL、RoCE、K8s | 117 | 1,641 | 840 | 74 | 8,024 | 24 | 否（一次性环境） | 1 |
| `dcu-core` | 统一路由、多任务编排、HiCache、融合 kernel、微基准、训练手册 | 60 | 427 | 3,598 | 23 | 2,585 | 9 | **部分**（微基准 1 条） | 2 |
| `dcu-engineering` | CI bisect、cherry-pick、代码规范、模型接入 cookbook | 35 | 242 | 80 | 18 | 3,630 | 12 | 否（工程流程） | **0** |

> 注：`dcu-operators` 的 25 个 sub-skill 里含 **5 个嵌套子 skill**（`dcu-coding-skill/skills/*`），故 dcu 顶层 skill = **130**、含嵌套 = **135**。

**规模自检**：`SKILL.md` 共 **171** 个 = 8 个域级 + **158** 个 skill 级（130 dcu 顶层 + 28 ops）+ **5** 个嵌套。
即「skill 数」= **163**（158 + 5 嵌套），**不是文档里写的 146**——这个漂移见 §5-#5。
dcu 全域 **928 tracked 文件 / 22.3 MB**；`ops` **812 文件 / 5.2 MB**（5,355 KB）。

### 1.3 dcu 域的三处体量集中（这是「归档」候选的直接依据）

| skill | 体量 | 内容性质 | 与算子优化相关性 |
|---|---:|---|---|
| `dcu-operators/skills/dcu-coding-skill` | **9.3 MB / 118 文件**（7 个 `shard.sqlite` 共 9.1 MB） | RAG 知识分片（HIP API / CUDA 迁移 / CI 用例），自带 dispatcher + 检索 SPI | 弱：它是**离线代码助手**，与「在卡上跑闭环」是两套体系 |
| `dcu-perf/skills/model-pr-optimization-history` | **3.9 MB / 9 文件**（单文件最大 1.14 MB README） | 上游 vLLM/SGLang PR 优化史原文灌入 | 弱：属「历史阅读材料」，非可执行方法 |
| `dcu-perf/skills/llm-torch-profiler-analysis` | **2.0 MB / 22 文件**（`fuse-overlap-catalog.md` 1.2 MB） | torch profiler 目录/重叠分析大表 | 弱：模型级 profiler |
| **合计** | **≈15.2 MB，占 dcu 全域 68%** | 数据而非方法论 | — |

> **「dcu 域很重」这件事，68% 是这 3 个数据灌水 skill 贡献的**，不是 130 个 skill 平均重。
> 想降仓库体积不必碰 130 个 skill，只需处理这 3 个（但**是否移出 git 需业主确认**，见 §6-Q2）。

### 1.4 引用证据（`git grep`，均排除自身域内的互引）

**域级**（域名字符串出现在该域之外的文件数）：

| 域 | 合计 | ops | scripts/tools | docs/updates | tests | 仓库根 |
|---|---:|---:|---:|---:|---:|---:|
| dcu-perf | 70 | 5 | 1 | 8 | **0** | 6 |
| dcu-env | 57 | 1 | 2 | 7 | **0** | 6 |
| dcu-inference | 41 | **0** | 2 | 8 | **0** | 7 |
| dcu-core | 28 | 2 | 2 | 9 | **0** | 7 |
| dcu-operators | 25 | 6 | 1 | 8 | **0** | 4 |
| dcu-troubleshooting | 15 | 1 | 1 | 7 | **0** | 4 |
| dcu-engineering | 11 | **0** | 1 | 5 | **0** | 4 |

**skill 级**（130 个 dcu 顶层 skill，逐个 `git grep -l -F <name>`）：

- 被 `ops` 引用的：**20 / 130**（`dcu-orchestrator` 4、`dcu-op-optimization` 4、`dcu-tilelang-source` 3，其余 ≤2）
- 被 `tests/` 引用的：**0 / 130**
- 被仓外 harness（`/workspace/toolkit-opbench` 的 `.py`）引用的：**0 / 130**
- 零外部引用的：**0**（都在 dcu 域内部互相引用——说明它们是**自洽体系**，不是孤儿文件）

**`ops`/`scripts`/`tools` 里所有 `dcu-*` 提及只有 19 个文件**，构成很清楚：

```
6 个  tools/dcu-*/package.env            ← 打包登记（7 域 Skill Tool 契约）
3 个  scripts/{README.md,_notes/skill_eval.md,skill_eval.py}  ← 脚本索引 / 评测域过滤
10 个 ops 文件（全部是「一行指针」，没有一段复制正文）：
   Plugins/ops/SKILL.md:26-30,147-148,202-205   # 三域正交 + 分工表
   Plugins/ops/op-atlas/families/comm.md:23     # RCCL 配置 → dcu-env/dcu-rccl-test
   Plugins/ops/skills/hip-kernel/SKILL.md:97-99 # 移植全文 → dcu-cuda-to-hip-port
   Plugins/ops/skills/op-bench/SKILL.md:136     # 热点定位 → dcu-perf/dcu-perf-profiling
   Plugins/ops/skills/op-flash-mla/SKILL.md:192 # indexer 侧 → dcu-operators/dcu-hipdsa-source
   Plugins/ops/skills/op-gate/SKILL.md:98       # 决策标签同源 → dcu-perf/dcu-op-optimization
   Plugins/ops/skills/op-gemm-fp8/SKILL.md:77   # tilelang/kernel-dev
   Plugins/ops/skills/op-stack-design/SKILL.md:73 + references/libraries.md:4,38
   Plugins/ops/skills/perf-roofline/SKILL.md:109 # PMC 采集 → dcu-hipprof
```

**这 10 个文件全是「一行指针」而不是复制正文** —— 说明「ops 与 dcu 正交、只给指针」的设计已在执行。
**本条轨道不需要发明新关系，只需要确认这个边界不要被打破**（§5-#3）。

### 1.5 维护活性（谁还在改）

| 域 | 最后一次 commit | 近 60 天 commit | 总 commit |
|---|---|---:|---:|
| **ops** | 2026-12-06 `60f79aaa` | **762** | 762 |
| dcu-core / dcu-perf | 2026-12-04 `0a4ada64`（ops 改名 auto-iteration 时顺带） | 9 / 9 | 9 / 9 |
| dcu-env / dcu-inference | 2026-12-04 `59b8a2c3`（工作流图文档） | 7 / 7 | 7 / 7 |
| dcu-engineering | 2026-12-04 | 6 | 6 |
| dcu-operators / dcu-troubleshooting | **2026-11-22** `f6865c7f` | 7 / 6 | 7 / 6 |

> dcu 7 域**合计 51 个 commit**，`ops` **762 个**；dcu 域近两周的两次改动都不是内容维护，而是被 ops 改名波及。
> **判定：dcu 域事实上已进入只读状态**——它是「产品交付面」，不是「迭代开发面」。

---

## 2. 判定矩阵（21 个判定项）

判定维度：**关联度**（对「分析→候选→改代码→测量→保留/丢弃」闭环有无实质输入）、**维护成本**（谁改、改一次要同步几处）、
**注意力成本**（会不会被误读/误加载/稀释口径）。每一项只给一个判定，**不给「都重要」这种废话**。

### 2.1 汇总

| 判定 | 项数 | 覆盖 skill 数 | 含义 |
|---|---:|---:|---|
| **吸收** | **2** | 2 | 内容并入 `ops` 既有文件（不新增 skill），成为闭环的一部分 |
| **参考不吸收** | **12** | 61 | 保留原位，`ops` 只维护一行指针；**不复制正文、不进 C 臂可见面** |
| **归档不吸收** | **7** | 72 | 与主线无关或纯数据；建议移出 agent 可见面 / 标注只读，**需业主确认后执行** |

**覆盖算术自检**（按域加总，见 §1.2 的 sub-skill 列）：

```
dcu-core          9 =  R7(1) + R8(1) + R9(1) + R12(6)
dcu-env          24 =  G1(24)
dcu-perf         31 =  R4(3) + R5(1) + R6(1) + R10(24) + G6(1) + G7(1)
dcu-inference    25 =  G2(25)
dcu-operators    25 =  A1(1) + R1(2) + R2(1) + R3(6) + G5(1) + R11(14)
dcu-troubleshooting 9 =  A2(1) + G3(8)
dcu-engineering  12 =  G4(12)
                 ─────────────────────────────────────
                 135 = 吸收 2 + 参考 61 + 归档 72  ✅

其中 135 = 130 顶层 + 5 嵌套（`dcu-coding-skill/skills/*`，算在 R11）。
`ops` 是本域基线，不参与判定。
```

### 2.2 吸收（2 项）

| # | 判定项 | 关联度 / 为什么是该吸收 | 落地方式（含风险） |
|---|---|---|---|
| **A1** | `dcu-operators/dcu-kernelwiki` 的 2 页硬事实 → `hw_kb/hip/gfx938/` 新增 **1 条** 机制 `l2_capacity_no_thrash_cliff`：gfx938 **L2 = 8 MB**（`hipDeviceProp_t.l2CacheSize` 实测），因此**不存在** H100 那种「数据跨 L2 容量 → thrashing 悬崖」相变，据此判定 NVIDIA 侧 TMA prefetch / streaming store / evict-first 类 cache-hint 优化在 BW 系列**无 headroom**；附表记 HBM 144 GB / 800 W / L1 未测（**未测字段一律不许引用**） | **高**：`hw_kb/README.md` 明写「借鉴 ForgeKernel 的 hw_kb」，现有 **10 条**机制，格式/纪律已就位；L2=8MB 直接决定 gemm1/gemm2 的 tiling 与 L2 复用判断，而 `hw_kb` 与 `engine/constants.py` **都没有 L2 这一项**（实测 grep 为空）。「无悬崖」是**证伪型 dead-end**，正是 hw_kb 最看重的一类（`hw_kb/README.md`：「反例我们特意收」） | 照 `hw_kb/TEMPLATE.md` 写（状态/实测值+口径/复现路径/发现于四段）；`hw_kb/hip/gfx938/README.md` 的「已收录」表 +1 行。**口径必须写 `hipDeviceProp_t` 实测**（不是 profiler 推算），与现有条目 `@ event_isolated` 的标注习惯区分开，避免混口径制造新的 38.9/77.9 型矛盾 |
| **A2** | `dcu-troubleshooting/dcu-cudagraph-baked-scalars`（55 行）→ `op-bench` 新增一节「graph replay 的三个静默坑」（① 每 batch 变化的 Python 标量被 capture 烧死 → 静默读错；② tensor 过期（page_table/cache_seqlens）；③ 负收益 graph 先回退再排查），并在 `op-bench/SKILL.md` 判据表加**一行**指针 | **高且被低估**：本卡 bench 明确用 graph replay（attempt-66 题面：`full graph 169.6µs / 空 graph replay 6.2µs`）。若变体把 per-batch 标量传进 kernel 启动参数，**分数会静默错但不会失败**——这是**测量口径级**的正确性陷阱，属 `op-bench` 职责，不是「推理框架故障」。55 行、零维护成本 | 压成 ≤40 行进 `op-bench/references/`（现有 `judgments.md` 是「判据的实测故事」，可并列）；`SKILL.md` 只加 1 行指针；跑 `Plugins/ops/tests/test_doc_links.py` 保绿 |

> 为什么**只**吸收这 2 项：它们是仅有的「能让闭环**测得对**」的输入。其余 dcu 知识解决的是「怎么写/怎么搬/怎么部署/怎么排障」，
> 而闭环缺的是「测量陷阱」与「硬件地板事实」——这两项正好补在缺口上，其余都是**在闭环之外**。

### 2.3 参考不吸收（12 项 / 61 个 skill）

原则：**保留原位 + 只维护指针**。不吸收的具体理由逐条给。

| # | 判定项（skill 数） | 关联度 | 不吸收的理由（维护成本 / 注意力 / 纪律冲突） | 现有指针（不新增） |
|---:|---|---|---|---|
| R1 | CUDA→HIP 移植组：`dcu-cuda-to-hip-port` + `dcu-cuda-hip-port`（2） | 中：只在「换实现形态」时用 | **注意力风险**：两者近同名、职责重叠（801+282 行），`P3-SKILLS-CONSOLIDATION.md:171` 已认定「这本身是一处知识重复」——吸收会把重复带进来。维护：随 DTK/MFMA 变 | `hip-kernel/SKILL.md:97-99` 三行已覆盖 |
| R2 | `dcu-operators/dcu-kernel-dev`（HIP+TileLang 双路径，495 行）（1） | 中：TileLang 路径我们**不用**（`HOW-TO-USE.md:148` 明写「我们只有 HIP 路径」） | **注意力最高**：「算子开发」与 ops 的「算子优化」正面撞词，`HOW-TO-USE.md:157-159` 专门划线「不是替代品也不是上游」——吸收等于自拆边界 | `op-gemm-fp8/SKILL.md:77`、`op-stack-design/references/libraries.md:38` |
| R3 | 源码索引组：`dcu-tilelang-source` / `dcu-lightop-moe` / `dcu-lightop-fusion` / `dcu-deepgemm-arch` / `dcu-hipdsa-source` / `dcu-aiter-source`（6） | 中：「这个库长什么样」 | 维护成本高（上游一变就过期）；正确形态**就是一行指针**，`op-stack-design/SKILL.md:73` 已经是这个形态，再吸收就是复制 | `op-stack-design/SKILL.md:73`、`op-flash-mla/SKILL.md:192`、`op-gemm-fp8/SKILL.md:77` |
| R4 | 剖析组：`dcu-hipprof` + `dcu-perf-profiling` + `dcu-perf-analysis`（3） | 中：「怎么采」「怎么分层」 | **已发生误路由**：`EVALS.md:41-42` 实测问「PMC 怎么判瓶颈」时 `dcu-hipprof`/`dcu-perf-analysis`/`op-roofline` **轮流抢**。且 `dcu-perf-profiling` 大量给的是 rocprof/rocTracer 命令模板，而本机**没有独立 `rocprof` CLI**（`C` 臂 `CLAUDE.md:135` 实测记「✗ xprof / xcompute / xcu / rocprof」，只有 `/opt/dtk/bin/hipprof`；`op-profiling/references/tool-status.md` 的可用性表也只列 hipprof）——吸收一份本机跑不了的命令是负资产 | `perf-roofline/SKILL.md:109`、`op-bench/SKILL.md:136` |
| R5 | `dcu-perf/dcu-op-optimization`（5 步闭环 + 4 实战案例，364 行）（1） | **闭环已被取代** | 它自己写明「`candidates.jsonl` 是历史遗留，现行是 `candidates.yaml`」（SKILL.md:16）。维护成本高（两套闭环要同步）；`ops/SKILL.md:144` 与 `HOW-TO-USE.md:279` 各要写一句「不要用它」——**已经在抢活**。案例是否吸收见 §6-Q3 | `op-gate/SKILL.md:98`（决策标签同源） |
| R6 | `dcu-perf/dcu-perf-cases`（真实案例库，180 行 + references）（1） | 中：案例 = 候选灵感 | 与 `auto-iteration/cases/` 是两套案例库，合并会破坏 ops 的 case 结构；且含绝对 µs/ms，违反 `ops/SKILL.md §六` 的数字纪律 | 无（不新增） |
| R7 | `dcu-core/dcu-orchestrator`（薄编排 + 5 workflow + 30 task yaml）（0→1） | **负**：与 `auto-iteration` 是**两层编排竞争** | `HOW-TO-USE.md:279-282` 明写「不要用它的 auto-iteration 工作流代替，两者不是同一条链，**会各算各的账**」，维护成本最高（30 个 yaml 契约）。**最容易被 agent 误吸** | `ops/SKILL.md:148` 一行 |
| R8 | `dcu-core/dcu-skill-router`（全量路由手册，279 行）（1） | **负**：它的存在依赖「多域都管」 | 它自己的描述里写了实测：**2799 次 skill 加载中 router 只占 29 次 ≈1%**——没人点它，但每次增删 skill 都要改它（维护最贵）。是否保留见 §6-Q4 | 无 |
| R9 | `dcu-core/dcu-kernel-layer-microbench`（kernel 层微基准，55 行）（1） | 中：「整模型里某 kernel 占多少」 | 与 `op-bench` 重叠（`op-bench/SKILL.md:136` 已把它标为「不适用时走它」）；本闭环不做整模型拆分 | `op-bench/SKILL.md:136` |
| R10 | `dcu-perf` 域其余服务级 **24** 个（推理优化 / benchmark / tib 容量规划 / profiler / SGLang 事故 / PR 摘要…，已排除 G6/G7 两个数据大头） | **否**：模型级与服务级 | 维护成本最高（37.9k py 行）；注意力：32 个 skill 是 listing 第二大头。它们的输入是「整模型/整服务」，与本闭环「单算子跑赢」不同层 | `ops/SKILL.md:27` 一句「怎么发现热点 → dcu-perf」 |
| R11 | `dcu-operators` 域其余 **14** 个 = **9 个顶层**（`dcu-aiter-moe` / `dcu-deepep-source` / `dcu-deepgemm-source` / `dcu-flashattn-source` / `dcu-hytlass-source` / `dcu-lightop-source` / `dcu-mhc-kernels-source` / `dcu-triton-kernels` / `dcu-triton-source`）+ **5 个嵌套**（`dcu-coding-skill/skills/{dcu-ci-testcase,dcu-code-migrator,dcu-dispatcher,dcu-hip-reference,dcu-triton-kernel}`，随 G5 一起归档但因是独立 `SKILL.md` 单列于此） | 中：地图类 / 上游源码索引 | 维护成本高；正确形态是指针 | 无（A1 吸收 wiki 增量后即止） |
| R12 | `dcu-core` 域其余 **6** 个：`dcu-hicache` / `dcu-custom-fusion-kernel` / `dcu-offline-container-deps` / `dcu-offline-wheel-install` / `dcu-skill-on-device-verification` / `dcu-train-cookbook` | 低：KV 缓存 / 环境 / 训练 | 与本闭环无接口；环境类是一次性成本（本机已固定 gfx938/`/opt/dtk`），不存在「每轮迭代都要重探」 | 无 |

### 2.4 归档不吸收（7 项 / 72 个 skill）

**「归档」= 移出 agent 可见面 / 标注只读参考域，不等于删**（理由见 §4.3）。

| # | 判定项 | skill 数 | 体量 | 不吸收的理由 | 落地方式（需业主确认） |
|---:|---|---:|---:|---|---|
| G1 | `dcu-env` 域 | 24 | 1.6 MB | 环境是一次性的（本机已固定），`ops` 引用数 = 1（RCCL 一句） | 域级 SKILL.md 顶部加一行「只读参考域，不参与算子优化闭环」 |
| G2 | `dcu-inference` 域 | 25 | 2.1 MB | 框架部署适配，与「单算子跑赢」不同层；`ops` 引用数 = **0** | 同上 |
| G3 | `dcu-troubleshooting` 域（已扣 A2 吸收的 1 个） | 8 | 0.4 MB | 模型级精度/故障；`ops` 引用数 = 1（即 A2 那一个） | 同上 |
| G4 | `dcu-engineering` 域 | 12 | 0.24 MB | CI/cherry-pick/cookbook；`ops` 引用数 = **0**，近 60 天仅 6 commit，py 总量仅 80 行 | 同上 |
| G5 | `dcu-operators/skills/dcu-coding-skill`（顶层 1 个，其实 5 个子 skill 计入 R11） | 1 | **9.3 MB** | 独立代码助手（dispatcher + 检索 SPI + 8.7 MB sqlite），与卡闭环无接口；占 dcu 全域 **42%** | 移出 `Plugins/` 或大数据改本地缓存（见 §6-Q2） |
| G6 | `dcu-perf/skills/model-pr-optimization-history` | 1 | **3.9 MB** | 上游 PR 原文灌入，阅读材料非可执行方法 | 同上 |
| G7 | `dcu-perf/skills/llm-torch-profiler-analysis` | 1 | **2.0 MB** | torch profiler 目录大表（单文件 1.2 MB），模型级 | 同上 |

---

## 3. 注意力成本分析（用真臂 transcript 做证据）

### 3.1 agent 的 skill 发现路径：三步，只有第一步是「全量」

| 环节 | 机制 | 暴露什么 | 证据 |
|---|---|---|---|
| ① plugin 加载 | `claude … --plugin-dir <cwd>/skill/Plugins/ops` | **只有 `ops` 一个 plugin** | `harness/arms/c.py:38`（`PLUGIN_SUBDIR = LINK_NAME/Plugins/ops`）、`launch.py:1003-1004`、attempt-66 `.claude/settings.local.json` 只 enable `ops@dcu-toolkit-marketplace` |
| ② skill listing | 进 system 的 `skill_listing` 附件，**每次 API 请求都带** | 见 §3.2（实测 41 条） | transcript `attachment.type=skill_listing`，`skillCount=41`，`content` = 15,719 字符 |
| ③ 主动加载 | `Skill(skill=…)` | 只加载被点名的 | 见 §3.3（实测 11 次、去重 2 个） |

**关键事实**：C 臂 `stage_files()` 把**整个仓库**（含 7 个 dcu 域，22.3 MB）`copytree` 进 `cwd/skill/`，
但 `--plugin-dir` **只指向 `Plugins/ops`**。所以 dcu 域**进了磁盘、没进上下文**。
这不是 bug 是设计——意味着**「把 dcu 域留在仓库里」对 C 臂的上下文成本是 0**，代价只有拷贝时间与体积（§3.5）。

### 3.2 实测：listing 里到底有多少 skill

| 事实 | 实测值 | 证据 |
|---|---|---|
| listing 条目总数 | **41** | `skillCount=41`，attempt-66/67/68/69/70 **五轮完全一致** |
| 其中 `ops:*` | **28** | 28 个 ops skill 全列 |
| 其中 `dcu-*` | **0** | **一个都没有** |
| 其中内置（dataviz/code-review/init/…） | 13 | — |
| listing 总字符 / ≈token | **15,719 / ≈5.2k** | `content` 长度（3 字符/token 粗算） |
| 其中 ops 部分 | 9,509 字符 | 按条目切分 |
| ops 再拆：17 张算子卡 / 3 知识域 / 8 方法论 skill | 4,848 / 1,497 / 3,164 字符 | 同上 |
| 内置 13 条 | 5,191 字符 | — |

**若 8 域全部对 agent 可见**（`--plugin-dir` 指仓库根，或 7 个 dcu plugin 也 enable）：

| 情形 | listing 条目 | 字符 | ≈token | 相对现状 |
|---|---:|---:|---:|---:|
| 现状（只有 ops） | 41（28 ops + 13 内置） | **15,719（实测）** | ≈5.2k | — |
| 仅 ops 的同法计算值（校准用） | 28 | 9,332（实测 9,509，**偏差 -1.9%**） | — | — |
| 8 域全开（上界：171 个 SKILL.md 全计） | **171** | **≈29.0k**（28,456 × 1.019 校准） | **≈9.7k** | **+85%** |
| 其中 dcu 部分（纯增量） | 142（135 skill + 7 域级入口） | **≈19.1k**（18,713 × 1.019） | **≈6.4k** | 每请求常驻 +6.4k |

> 口径：逐条取 `SKILL.md` 的 `description` 拼成 `- name: desc` 求和。用同一方法算 28 个 ops 条目 = 9,332 字符，而 transcript 实测 = 9,509（deviation **-1.9%**，差在分隔符/转义），故对全量估算乘 1.019 校准。`dcu` 侧 142 个 `SKILL.md`（135 skill + 7 域级），**不含** `ops` 的 29 个。

**「+6.4k token/请求」意味着什么**：它不是一次性成本——listing 在**每次** API 请求的 system 里。
attempt-66 有 200 条 assistant 消息、attempt-70 有 349 条；dcu listing 会让每轮都多付一次。
**而换来的收益是 0**（§3.3）。

### 3.3 实测：agent 真的加载了什么

> **attempt-71 不存在**：`/workspace/claude-session/runs/arm-C/moe-layer-l1-opt/` 最新为 `attempt-70`；
> `/tmp/opbench-archive/` 里 66/67/68/69 有归档 transcript，70 的仍在 `opb_c/.claude/projects/`。
> 因此用 **66/67/68/69/70 五轮**（比任务书要求的 66/68/69/71 多 3 轮样本）。

| attempt | 工具调用 | `Skill()` 次数 | 实际加载的 skill | 触及 `Plugins/dcu-*` 的工具调用 |
|---|---:|---:|---|---:|
| 66 | 90 | 4 | `ops:auto-iteration` ×2、`ops:op-moe-layer-l1` ×2 | **0** |
| 67 | 138 | 1 | `ops:auto-iteration` | **0** |
| 68 | 76 | 2 | `ops:auto-iteration` ×2 | **0** |
| 69 | 42 | 2 | `ops:auto-iteration`、`ops:op-moe-layer-l1` | **0** |
| 70 | 178 | 2 | `ops:auto-iteration`、`ops:op-moe-layer-l1` | **0** |
| **合计** | **524** | **11** | 去重后**只有 2 个 skill** | **0** |

补充证据（逐条可复现）：

1. **`dcu-` 在 transcript 里出现 12–26 次，但全部是 ops skill 描述正文里的顺带提及**
   （例：`op-bench` 的描述写「…走 dcu-kernel-layer-microbench」）。**没有一次是 agent 去查 dcu skill。**
2. **首轮 `input_tokens` = 35,890–36,353**（五轮一致）：`system(6.8k 字符) + tools(83.8k 字符) + 题面`。
   listing 的 5.2k token 已在其中；若再 +6.4k，首轮前缀涨幅 **≈17%**。
3. **`CLAUDE.md` 只点名 2 个 skill**：`ops:auto-iteration`（第 7 行）与 `ops:op-moe-layer-l1`（第 10 行）。
   233 行 / 12,039 字节。**与实际加载完全一致** —— 说明加载行为由 CLAUDE.md 的「第 0 步」硬指令驱动，
   **不是**由 listing 条目数驱动。**条目再多，只要 CLAUDE.md 不给第二选择，agent 就不会去翻。**
4. `SessionStart` hook 只注入 2,262 字节（「这是一个循环，不是一份清单」），**不提任何 dcu skill**。

### 3.4 为什么「多 skill」会稀释注意力：有实测事故

`docs/judgment/EVALS.md:41-42`：

> 反例（实测）：问成「PMC 怎么判瓶颈」时 `dcu-hipprof` / `dcu-perf-analysis` / `op-roofline`
> **轮流来抢**，同一个 skill 连改两版描述都没稳住；把问句落到「TA_* 跨 SE 求和」这种口径名上，一次就固定下来。

这条证据的价值：**它证明稀释不是理论风险，已经发生过，且发生在「同主题跨域近邻」上**。
`dcu-hipprof`（采集）vs `op-profiling`（读数）→ R4；`dcu-op-optimization`（五步闭环）vs `auto-iteration`（六步循环）→ R5；
`dcu-orchestrator`（任务编排）vs `auto-iteration`（执行循环）→ R7 —— 正是这三对。
**dcu 域对 C 臂不可见 = 把这三对近邻物理隔离**，比继续改描述可靠得多。

### 3.5 成本账：把「留在仓库」与「暴露给 agent」分开算

| 成本项 | 留在仓库但不暴露（现状） | 暴露给 agent（若全开） |
|---|---|---|
| 拷贝耗时 | **+0.19 s/attempt**（全量 `copytree` 0.49 s vs 仅 ops 0.30 s，实测） | 同左 |
| 磁盘 | **+22.3 MB/attempt**（`du -sh` 实测各域：640K/444K/2.1M/2.8M/11M/8.6M/696K） | 同左 |
| 上下文 | **0**（`--plugin-dir` 只指 ops） | **+6.4k token/请求常驻** |
| 误路由风险 | **0** | 中（`EVALS.md:41` 已证） |
| 仓库体积 | 22.3 MB（其中 15.2 MB 是 3 个数据大头） | 同左 |

**结论：现状成本只有「0.19 秒 + 22 MB」，可以接受；真正的红线是「不要暴露」。**
所以「归档」不必等于「删」——**先把 `--plugin-dir` 的边界钉死，比搬目录重要得多**（§5-#3 优先级最高）。

---

## 4. 结论：专注算子优化（明确回答业主）

### 4.1 判定

**专注算子优化，不全管。**

三条独立证据指向同一结论：

1. **使用证据**：5 轮 524 次工具调用，dcu 域被访问 **0 次**；实际加载的 skill 只有 **2 个**，全在 `ops`（§3.3）。
2. **维护证据**：dcu 7 域合计 **51** 个 commit vs `ops` **762** 个；dcu 最近两次改动还是被 ops 改名波及（§1.5）。
3. **冲突证据**：ops 与 dcu 的边界已经需要**至少三处专门声明**来维持（`ops/SKILL.md:26-30` 三域正交、`:144` candidates 格式、`HOW-TO-USE.md:279` 不要用 orchestrator）。
   **一个健康的边界不需要反复声明；反复声明说明它靠纪律维持，不靠结构**——所以要用结构（plugin 边界）把它钉住。

### 4.2 推荐聚焦范围

```
C 臂可见（--plugin-dir）            只有 Plugins/ops
  ├── skills/auto-iteration/        ← 流程入口（唯一）
  ├── skills/hip-kernel/            ← 编译/移植
  ├── skills/perf-roofline/         ← 预测/读数
  ├── skills/op-*/ （17 张卡）       ← 算子事实
  ├── skills/{op-bench,op-contract,op-gate,op-profiling,op-roofline,
  │           op-hip-compile,op-source-patch,op-stack-design}
  ├── engine/ hooks/ tools/         ← 引擎与门
  └── hw_kb/（A1 后 10 → 11 条）     ← 硬件机制事实

仓库保留、不进 C 臂可见面（参考：12 组 / 61 skill）
  dcu-perf / dcu-operators / dcu-core  ← 只维护 §1.4 那 10 处一行指针

标注只读 / 移出可见面（归档：7 组 / 72 skill）
  dcu-env / dcu-inference / dcu-troubleshooting / dcu-engineering
  dcu-coding-skill（9.3 MB）/ model-pr-optimization-history（3.9 MB）/ llm-torch-profiler-analysis（2.0 MB）
```

### 4.3 一个反直觉但重要的推论

**「专注」不等于「删掉 dcu 域」。**
dcu 域是**产品的对外交付面**（`marketplace.json` 8 个插件、`.gitlab-ci.yml` 7 个 Skill Tool、`tools/dcu-*/package.env` 6 个包），
它服务的是「**人**问 DCU 怎么用」，不是「**agent** 跑优化闭环」。两种形态可以共存，前提是**物理隔离**。
所以本文所有「归档」都该读作「**标为只读参考 / 移出 agent 可见面**」，而不是「删」。

---

## 5. 实施清单（10 条）+ 风险

> 纪律：**本轮不动代码、不动卡数据**；下表是施工单，每条可单独 commit / 单独回滚。🔒 = 需业主确认。

| # | 动作（改哪个文件 / 迁哪段） | 优先级 | 风险 | 验收 |
|---:|---|---|---|---|
| 1 | **钉边界**（最省事、收益最大）：在 `Plugins/ops/SKILL.md` 与 `harness/arms/c.py` 的 `PLUGIN_SUBDIR` 注释各加一段「为什么只暴露 ops（7 个 dcu 域不进 plugin 面）」，并把本文 §3.3 的实测（0 次访问 / 11 次 Skill 只有 2 个 skill）写进 `docs/judgment/EVALS.md` | **P0** | 低：只加注释/文档。风险是**后人以为是临时决定**——所以必须写清「若将来要暴露，先过 §5-#10 的注意力验收」 | 文档改动；`Plugins/ops/hooks/test_hook_assembly.py` 仍绿 |
| 2 | **A1**：新增 `hw_kb/hip/gfx938/l2_capacity_no_thrash_cliff.md`（照 `hw_kb/TEMPLATE.md`），`hw_kb/hip/gfx938/README.md` 「已收录」表 +1 行 | **P0** | 低：纯新增。风险只在**口径**——L2 是 `hipDeviceProp_t` 实测，与现有条目 `@ event_isolated` 的计时口径不同，必须分字段写明，否则又会出「同一数字两个分母」这类问题 | `hw_kb` 机制 10 → 11 条；四段齐全（状态/实测+口径/复现路径/发现于） |
| 3 | **A2**：把 graph replay 三坑压成 `op-bench/references/graph-replay-traps.md`（≤40 行），`op-bench/SKILL.md` 判据表加 1 行指针 | **P0** | 低：不新增 skill。风险是与 `op-bench/references/judgments.md` 的「判据故事」体例冲突——**先读 `judgments.md`（`## 判据 6` 冷/热两轮）再落位，优先并进那一节而不是另开文件** | `pytest Plugins/ops/tests/test_doc_links.py` 绿；`SKILL.md` 只 +1 行 |
| 4 | **修规模漂移**：`README.md:3`、`SKILL.md:3,36`、`AGENTS.md:6`、`install.sh` 里的「146 个 skill / 141 顶层 + 5 嵌套」按实测改为「**163 个 skill（158 顶层 + 5 嵌套）+ 8 个域级入口 = 171 个 SKILL.md**」 | P1 | 低：纯数字。风险：`skill_lint.py` SK010 校验的是 **marketplace 版本**不是 skill 数，改描述不触碰版本；但 5 处必须同批改，否则又制造一处不一致 | `git grep "146 个"` 归零；`skill_lint.py` 新增违规 0 |
| 5 | **把一句话硬规则提到 `ops/SKILL.md` 顶部**：候选队列/记账/判定只在 `auto-iteration` + `op-gate`；`dcu-op-optimization` 的 `candidates.jsonl` 与 `dcu-orchestrator` 的 auto-iteration 工作流**都不是本域入口** | P1 | 低：现在这话埋在 `:144` 与 `HOW-TO-USE.md:279` 两处，属于「要翻到才知道」。风险：**改 `ops/SKILL.md` 会触碰 P3.5 skills 收敛轨道**，需协调；且**保留原有两处**（冗余指针不删） | 新增 ≤3 行；原两处保留 |
| 6 | 给 G1–G4 四个域的域级 `SKILL.md` 顶部各加一行：`> 本域为只读参考域（产品交付面），不参与 C 臂算子优化闭环；入口见 Plugins/ops/skills/auto-iteration` | P2 | 中：**会被 `skill_lint.py` 的结构/frontmatter 规则扫到**，须先跑 lint 确认不改基线；也是**组织信号**（看起来像降级），非纯技术改动 | lint 新增 0；4 个文件各 +1 行 |
| 7 | 🔒 3 个数据大头（15.2 MB / 68%）移出 git（改发行包附件或本地缓存） | P2 | **高**：① `.gitlab-ci.yml:3` 按「单 skill 归档上限 512 文件」打包，改结构会破 7 域流水线；② `install.sh:519` 遍历 `Plugins/*/` 复制，移走会让安装态缺 skill；③ 历史 commit 仍在，`git clone` 体积**不会立刻降** | 需业主确认；验收 = 7 域 CI 全绿 + `install.sh` 干跑通过 + `git ls-files \| wc -l` 下降 |
| 8 | 🔒 决定 G1–G4 四域（70 个 skill / 4.4 MB）是否继续作为**公开插件**发布 | P2 | **高**：与 ops 引用 1/0/1/0，技术上「可移出」；但它们是 DCU 工具包的**产品主体**，删/移是产品决策 | 需业主确认；本文只给数据 |
| 9 | 🔒 决定 `dcu-op-optimization` 的 **4 个实战案例**（lightop moe_marlin_w4a16 卡死 / FlashAttention 越界 / GLM-5.1 Sparse MLA 开发 / Qwen3 QK-Norm+RoPE+FP8 KV 融合）是否吸收 | P2 | 中：案例有独有价值，但含**绝对 µs/ms**，与 `ops/SKILL.md §六`「只允许物理常数与相对倍数」冲突；直接搬会污染数字纪律 | 需业主确认；若吸收，**必须先抹掉绝对值只留相对倍数与判据** |
| 10 | **建立「暴露 dcu 域」的准入条件**：谁主张暴露，必须先跑 listing 体积对比（+6.4k token/请求）+ 一次路由 eval（`scripts/skill_eval.py --domain ops --domain <dcu域>`）证明没有抢活，并写进 `docs/judgment/EVALS.md §七 扩面顺序` | P3 | 低：纯流程约定 | 文档一条；未来改动可引用 |

**执行顺序**：#1（钉边界）→ #4（修数字）→ #2、#3（两条真吸收）→ #5 → #6 → #7/#8/#9（等业主）→ #10。

---

## 6. 需业主确认（本文不硬判）

| # | 待确认项 | 为什么不判 | 需要的信息 |
|---:|---|---|---|
| Q1 | dcu 7 域是否继续作为**公开产品**发布（决定「归档」能否落地） | 产品定位问题非技术问题 | 「DCU toolkit 是给 agent 用还是给人用」的定位 |
| Q2 | 3 个数据大头（15.2 MB / 68%）能否移出 git | 触碰 CI 打包上限与 `install.sh` 安装态 | 是否接受「安装包外挂数据」 |
| Q3 | `dcu-op-optimization` 的 4 个实战案例是否吸收 | 与 ops 数字纪律冲突（绝对 µs 不许进 skill） | 是否允许破例（或只留相对倍数） |
| Q4 | `dcu-skill-router`（279 行全量路由表）在「专注算子优化」后是否还有必要 | 它是包级文档链一环，删改影响 `marketplace.json`/`AGENTS.md`/`install.sh` 三处 | 是否保留「全量路由」作为对外能力 |
| Q5 | attempt-71 缺失：任务书引用了它，实际不存在 | 无法验证，只能声明 | 若有该轮 transcript 可补进 §3.3（预计结论不变：dcu 域仍 0 次访问） |

---

## 附录 A · 复测命令（所有数字可复现）

```bash
cd <独立 clone>      # 本轨 /workspace/skillsabsorb，base 1f45005
# ① 体量：文件 / KB / py 行 / md 行 / sub-skill
for d in dcu-core dcu-env dcu-perf dcu-inference dcu-operators dcu-troubleshooting dcu-engineering ops; do
  echo -n "$d files=$(git ls-files Plugins/$d | wc -l) "
  echo -n "KB=$(git ls-files Plugins/$d | xargs -d'\n' du -cb | tail -1 | cut -f1) "
  echo -n "py=$(git ls-files Plugins/$d | grep '\.py$' | xargs -d'\n' wc -l | tail -1 | awk '{print $1}') "
  echo -n "mdf=$(git ls-files Plugins/$d | grep -c '\.md$') "
  echo -n "mdL=$(git ls-files Plugins/$d | grep '\.md$' | xargs -d'\n' wc -l | tail -1 | awk '{print $1}') "
  echo "sk=$(git ls-files "Plugins/$d/skills/*/SKILL.md" | wc -l)"
done
# ② 域级引用（排除自身域）
for d in dcu-core dcu-env dcu-perf dcu-inference dcu-operators dcu-troubleshooting dcu-engineering; do
  echo -n "$d "; git grep -l -F "$d" | grep -v "^Plugins/$d/" | wc -l
done
# ③ ops/scripts 里所有 dcu-* 提及（期望 19 个文件）
git grep -l -E 'dcu-(perf|inference|operators|troubleshooting|core|env|engineering)' \
  -- Plugins/ops scripts tools tests
# ④ SKILL.md 总数与深度分布（期望 171 = 8 + 158 + 5）
git ls-files | grep '/SKILL.md$' | wc -l
git ls-files | grep '/SKILL.md$' | awk -F/ '{print NF}' | sort | uniq -c
# ⑤ 维护活性
for d in Plugins/*/; do echo -n "$d "; git log -1 --format='%ad' --date=short -- "$d"; done
for d in Plugins/*/; do echo -n "$d "; git log --oneline -- "$d" | wc -l; done
# ⑥ 体量大头
git ls-files 'Plugins/dcu-*' | xargs -d'\n' du -b | sort -rn | head -8
```

```bash
# ⑦ 注意力成本：从 transcript 直读（容器内）
python3 - <<'PY'
import json,glob
p=glob.glob("/tmp/opbench-archive/*-transcripts/opb_c/*attempt-66/*.jsonl")[0]
for line in open(p,errors="replace"):
    r=json.loads(line); a=r.get("attachment") or {}
    if a.get("type")=="skill_listing":
        n=a["names"]
        print("skillCount=",a["skillCount"],"ops=",sum(x.startswith("ops:") for x in n),
              "dcu=",sum(x.startswith("dcu") for x in n),"chars=",len(a["content"]))
        break
# 期望：skillCount=41 ops=28 dcu=0 chars=15719
PY

# ⑧ 若 8 域全开的 listing 上界（静态估算，见 §3.2）
git ls-files 'Plugins/*/SKILL.md' | wc -l                 # 171
# 逐条抽 frontmatter description 拼 "- name: desc" 求和 → 28,798 字符（dcu 部分 18,997）
```

## 附录 B · transcript 与体量证据路径

| attempt | 路径 | 规模 |
|---|---|---|
| 66 | `/tmp/opbench-archive/20261206_144643-transcripts/opb_c/…-attempt-66/7e27c3fc-*.jsonl` | 682 行 / 90 工具调用 / 4 次 Skill |
| 67 | `/tmp/opbench-archive/20261206_182921-transcripts/opb_c/…-attempt-67/992125f8-*.jsonl` | 1013 行 / 138 调用 / 1 次 Skill |
| 68 | `/tmp/opbench-archive/20261206_185244-transcripts/opb_c/…-attempt-68/05aa43de-*.jsonl` | 507 行 / 76 调用 / 2 次 Skill |
| 69 | `/tmp/opbench-archive/20261206_220318-transcripts/opb_c/…-attempt-69/8da7d542-*.jsonl` | 360 行 / 42 调用 / 2 次 Skill |
| 70 | `/home/opb_c/.claude/projects/…-attempt-70/1970bad6-*.jsonl` | 1595 行 / 178 调用 / 2 次 Skill（**尚未归档**） |
| 71 | **不存在** | 最新 attempt 即 70 |

## 附录 C · 与既有设计文档的关系（不重复、不推翻）

| 文档 | 关系 |
|---|---|
| `docs/design/P3-SKILLS-CONSOLIDATION.md` | 只处理 `ops/skills` 内部 26 → 3 知识域；**本文补它明确排除的「dcu 旧域」**（该文 §4.3「不在本任务写范围」） |
| `docs/design/CLEANUP-SKILLS-DOCS.md` | 该文 §4.3 记「434 个旧版 dcu 域 md，需先确认旧域是否还在维护」；**本文回答了该悬置问题**（§1.5：已进入只读状态） |
| `docs/operations/HOW-TO-USE.md:147-159,277-282` | 已有「哪些该去 dcu 域」「不要用 orchestrator」；**本文不推翻，只是升格为注意力层面的结构结论** |
| `docs/judgment/EVALS.md:41,170` | 提供误路由事故与「146 个 skill 中 19 个带 evals」现状；本文 §3.4 直接引用 |
| `hw_kb/README.md` + `hw_kb/TEMPLATE.md` | 已有「硬件机制知识库」定位与模板；§5-#2 是往它里面 +1 条，不新建体系 |
| `op-bench/references/judgments.md` | 已有「判据的实测故事」体例；§5-#3 优先并进 `## 判据 6` 而非另开文件 |
| `suggest/2026-11-25-hip-vs-triton-first.md` | 「性能题不该默认 Triton」的建议**已被吸收**进 `auto-iteration/SKILL.md §5.1`（四步分流表）；本文不重复处理 |
