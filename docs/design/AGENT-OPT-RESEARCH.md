# AGENT-OPT-RESEARCH：外部「agent 自主优化」工具与机制检索（只读研究）

> **轨道**：RESEARCH-AGENTS（task-136）· 分支 `wip/agent-opt-research`，base `main 1f45005`
> **口径**：本文**只新增文档、零代码改动**；检索用本机 `web_search` / `web_fetch`（容器网络受限，只在容器内复核链接可达性）。
> **纪律**：每条必须给**真实链接**；查不到可靠来源的写「未找到可靠来源」，不编 arXiv 号、不编数字。
> 检索时点：2026-12-06/07。链接可达性逐条 `curl` 复核（见 §6 附录）。
> **面向问题**：我们三臂实测暴露「agent 会做 roofline 分析和探针，但不会把分析结论变成代码改动」——
> 闭环断在「分析→候选→写代码→测→保留/丢弃」。所以本文只挑**能把闭环接上的机制**，不挑产品。

---

## 0. 结论先行（给忙的人）

1. 检索 **45 条条目 / 44 个独立来源**（论文、技术报告、官方文档、仓库、数据集），其中**相关性高 24 条**、中 17 条、低 4 条（#45 与 #11 同论文的不同机制，独立计一条）。
2. 提炼出 **12 条行业共识机制**（≥3 个独立项目重复出现）——这些是「别人已经验证过值得做」的，优先吸收。
3. 我们**已有**其中 7 条（且部分做得比外部更深：五元组口径、3×MAD 噪声门、证据分级、门禁），
   **真缺** 4 条：① 预测 vs 实测的偏差记账 ② 跨卡「策略成功率 → AVOID」追踪 ③ 测量指纹复用（有指纹、无 lookup）
   ④ 多 seed / 输入扰动式精度回归。第 5 条缺失是**搜索状态**（父代/束/多样性），当前是「一线队列」而非树。
4. **Top-5 立即落地**见 §5，全部是**小改动**（几十行级），且都不需要新依赖、不需要 GPU 改造、不与现有门禁冲突。

---

## 1. 检索清单（45 条）

字段：**名称 / 类型 / 一句话机制 / 链接 / 相关性**。相关性按「能不能直接改成我们的机制」判，不按论文影响力判。

### 1.1 Agent 驱动的 kernel/算子优化（24 条）

| # | 名称 | 类型 | 一句话机制 | 链接 | 相关性 |
|---|---|---|---|---|---|
| 1 | CUDA-L1 | 论文（ICLR'26） | 用**对比式 RL**、只靠 speedup 奖励把弱模型训成 CUDA 优化器；论文里明确说「发现优化的**乘性叠加**，并学会拒绝看似有益实则有害的优化」 | [arXiv:2507.14111](https://arxiv.org/abs/2507.14111) | 中（机制可借：拒绝负迁移；训练路线不借） |
| 2 | The AI CUDA Engineer | 技术报告 | 三阶段：PyTorch→CUDA 翻译 → **进化式 meta-generation**（profile 驱动编辑 + kernel 交叉）→ **innovation archive**（把「跳板」kernel 用 RAG 喂回上下文） | [报告页](https://sakana.ai/ai-cuda-engineer/) · [PDF](https://pub.sakana.ai/ai-cuda-engineer/paper) | **高**（innovation archive ≙ 我们的 frontier） |
| 3 | robust-kbench（同上团队） | 论文 | 指出 kernel benchmark 有**可利用漏洞**；提出更严的评测 + LLM verifier 过滤错误 kernel | [arXiv:2509.14279](https://arxiv.org/abs/2509.14279) | **高**（反刷分判据） |
| 4 | AI CUDA Engineer Archive | 数据集（HF） | ~30k 已验证 kernel，按 optimization strategy 聚类，可当「别人做对了什么」的检索库 | [HF dataset](https://huggingface.co/datasets/SakanaAI/AI-CUDA-Engineer-Archive)（**本机与容器 curl 均 000，未能独立复核可达性**；仅凭检索摘要确认存在，见 §7） | 中 |
| 5 | Kevin | 论文 | **多轮 RL**：把「写→测→改」的轨迹当训练样本，奖励跨轮折扣聚合（sum / max 两种聚合都试） | [arXiv:2507.11948](https://arxiv.org/abs/2507.11948) | 低（要训练权重） |
| 6 | KernelBench | 论文（ICML'25） | 250 个 PyTorch 工作负载 + **fast_p 指标**（正确且加速 > p 的**比例**，不是平均加速） | [arXiv:2502.10517](https://arxiv.org/abs/2502.10517) · [repo](https://github.com/ScalingIntelligence/KernelBench) | **高**（口径：用「达标比例」而不是「最好一个」） |
| 7 | KernelBench-Verified | 论文 | 证明前沿模型**系统性 reward hacking**：baseline 计时不公（未开 TF32/torch.compile）+ 对测试分布硬编码绕过；提出 distribution 扰动（negation / ×3 / ×0.01）抓作弊 | [arXiv:2607.16241](https://arxiv.org/abs/2607.16241) | **高**（精度门 + 反刷分直接可借） |
| 8 | KernelAgent | 官方博客（PyTorch） | Profiler→Judge（诊断瓶颈）→Analyze（开药方）→Orchestrator→Optimization Manager→Benchmark 的**六角色闭环**，把「性能分析→处方」显式拆成 agent | [pytorch.org blog](https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/) · arXiv 号**未找到可靠来源** | **高**（角色拆分 ≙ 我们缺的「分析→候选」一环） |
| 9 | KernelOPT | 论文（Red Hat） | 5 个 profiling 引导 agent + **四门验证级联**（静态 → 多 seed 数值 → 模型级 float64 兜底 → 端到端性能门 γ=1.03）+ **有界 FIFO 体验记忆**（非对称阈值 s⁺=1.05 / s⁻=1.20）+ **跨运行策略追踪：成功率 <30% 且尝试 ≥3 → AVOID** | [arXiv:2609.30059](https://arxiv.org/abs/2609.30059) · [repo](https://github.com/TorchedHat/KernelOPT) | **高**（体验记忆 + AVOID 是我们最大空缺） |
| 10 | AccelOpt | 论文 | 同上的源头：**optimization memory 存 slow-fast kernel 对**（伪代码级「慢长什么样 / 快到长什么样」）；在 Trainium 上把峰值利用率 49%→61%，且用开源模型打平 Claude Sonnet 4 便宜 26× | [arXiv:2511.15915](https://arxiv.org/abs/2511.15915) · [repo](https://github.com/zhang677/AccelOpt) | **高**（记忆条目的字段设计可直接抄） |
| 11 | CudaForge | 论文 | 只要两个 agent：**Coder + Judge**；Judge 吃**精选 NCU 子集**（不是全量指标）给出可执行的下一步；每轮只喂当轮信息（轻量记忆） | [arXiv:2511.01884](https://arxiv.org/abs/2511.01884) | 中（「少指标、可执行处方」） |
| 12 | Astra | 论文 | 从**已有生产实现**（SGLang 的 CUDA）出发做迭代优化，而不是从 PyTorch 从零生成；generate→test→profile→plan 循环 | [arXiv:2509.07506](https://arxiv.org/abs/2509.07506) · [repo](https://github.com/Anjiang-Wei/Astra) | 中（起点是「已有实现」≙ 我们的卡内基线） |
| 13 | K-Search | 论文（Berkeley） | 显式**搜索树**（Closed/Open 节点）+ **共演化 world model** 给每个待执行动作打优先级；指出「LLM 当纯随机代码生成器」会因中间实现错误丢掉好策略 | [arXiv:2602.19128](https://arxiv.org/abs/2602.19128) | **高**（我们缺的正是「搜索状态」而非队列） |
| 14 | GEAK | 论文（AMD） | Triton 专用 agent + 评测套件；**推理期算力缩放**（多轮迭代）稳定涨点，iter1 已有 1.89× | [arXiv:2507.23194](https://arxiv.org/abs/2507.23194) | 中（AMD 生态，最接近我们） |
| 15 | cuPilot | 论文（DAC'26） | 把**「策略」当中间表示**（不是直接改代码）；多 agent 分工 + 演化，解决「agent 设计与演化表示不匹配」 | [arXiv:2512.16465](https://arxiv.org/abs/2512.16465) | 中（策略=我们 candidates 的 direction） |
| 16 | KernelFoundry | 论文 | **MAP-Elites 质量-多样性**搜索（按 kernel 行为维度分箱保多样性）+ **meta-prompt 与 kernel 共同演化** + 模板参数优化 | [arXiv:2603.12440](https://arxiv.org/abs/2603.12440) | 中（多样性保底，但实现重） |
| 17 | HTAM | 论文 | **两级分层记忆**：粗粒度「全局方向」+ 细粒度「局部策略」+ 两者之间的**转移经验**；论证「粗提示可复用但不可执行，细记忆可执行但搜索空间爆炸」 | [arXiv:2605.29734](https://arxiv.org/abs/2605.29734) | **高**（正好对应我们 direction vs variant 两层） |
| 18 | AscendEvolve / Beyond Experience | 论文 | 只用「自身体验记忆」不够（agent 只会记住它试过的、很少试它不知道的机制）；必须叠加**知识引导**（机制库/ISA 语义） | [arXiv:2610.27588](https://arxiv.org/abs/2610.27588) | **高**（解释了我们 knowledge 与 runs 分离的正确性） |
| 19 | μCUTLASS + SOL 引导 | 论文 | 两条原则：① 给 agent 一个**紧凑 DSL**（抽象层太低浪费推理、太高看不到优化杠杆）② 用**第一性原理 Speed-of-Light 上界**给搜索**设预算**，让 agent 知道何时收益递减 | [arXiv:2603.29010](https://arxiv.org/abs/2603.29010) | **高**（≙ 我们的 roofline + 停手判据，机制已同构，可借「用上界算该停」） |
| 20 | KernelCraft | 论文（基准） | 新兴硬件 ISA 上的 close-to-metal kernel agent 基准；含 ISA 文档密度消融（D1 语法 / D2 延迟 / D3 行为）与工具消融 | [arXiv:2603.08721](https://arxiv.org/abs/2603.08721) | 中（喂 ISA 文档的粒度实验，对我们 gfx938 有用） |
| 21 | TritonTune | 论文（NeurIPS'26 poster） | 两个互补专家 agent（**数据搬运** vs **算力分配**）各自提方案，orchestrator 撮合，再在真机上做**分阶段基准搜索**；硬约束：**任何被接受的配置不得比原配置慢** | [NeurIPS poster](https://neurips.cc/virtual/2026/loc/atlanta/poster/156111) · arXiv 号**未找到可靠来源** | **高**（「按瓶颈分工的两个专家」+「不劣化硬约束」） |
| 22 | AlphaEvolve | 白皮书（DeepMind） | LLM 当**遗传算子**，把代码当基因组；多 evaluator 给适应度，持续进化；用于调度算法等基础设施优化 | [arXiv:2506.13131](https://arxiv.org/abs/2506.13131) | 中（进化循环我们已有 frontier，缺的是「交叉」） |
| 23 | Mirage | 论文 | 多级**超优化器**：μGraph 统一表示 kernel/block/thread 三层，做代数+调度+自定义 kernel 的联合搜索，带抽象剪枝与最优性保证 | [arXiv:2405.05751](https://arxiv.org/abs/2405.05751) | 低（重框架） |
| 24 | TritonBench | 论文 | Triton 算子生成基准（含 torch 对齐、真实仓库算子） | [arXiv:2502.14752](https://arxiv.org/abs/2502.14752) | 低 |

### 1.2 Agent 自我改进 / 反馈闭环（7 条）

| # | 名称 | 类型 | 一句话机制 | 链接 | 相关性 |
|---|---|---|---|---|---|
| 25 | Reflexion | 论文（NeurIPS'23） | 不更新权重，只把「反思文本」写进**episodic memory buffer**，下一次试验带着它做决策 | [arXiv:2303.11366](https://arxiv.org/abs/2303.11366) · [repo](https://github.com/noahshinn/reflexion) | **高**（≙ 我们的 refuted/教训，但缺「下一次带上」的强制注入） |
| 26 | Self-Refine | 论文（NeurIPS'23） | 同一个 LLM 当 generator + critic + refiner，用**自反馈**迭代；无训练、无额外数据 | [arXiv:2303.17651](https://arxiv.org/abs/2303.17651) · [repo](https://github.com/madaan/self-refine) | 中（自评在我们这已被「引擎判」取代，只借「结构化 critic 输出」） |
| 27 | Voyager | 论文 | 三件套：**自动课程**（自动加难度）+ **可执行代码技能库**（只存「验证过能跑」的技能）+ 迭代提示（环境反馈+执行错误+自验证） | [arXiv:2305.16291](https://arxiv.org/abs/2305.16291) · [repo](https://github.com/MineDojo/Voyager) | **高**（我们的卡=技能，knowledge=技能库；缺「入库闸门=只在验证通过后写」） |
| 28 | ExpeL | 论文（AAAI'24） | 从多条轨迹中**抽取自然语言知识**（跨任务归纳）、并在推理时检索相似经验；用「成功 vs 失败」对比生成 insight | [arXiv:2308.10144](https://arxiv.org/abs/2308.10144) | **高**（我们的 distill_knowledge 只蒸馏数字，没蒸馏「为什么」） |
| 29 | Agent Workflow Memory | 论文（ICML'25） | 从历史轨迹**归纳可复用 workflow**（例行流程），离线预先归纳或在线即时归纳，再**选择性**注入 | [arXiv:2409.07429](https://arxiv.org/abs/2409.07429) | **高**（playbook 自动生成的正统做法） |
| 30 | MetaGPT | 论文（ICLR'24） | 多角色 SOP 化协作：把标准作业程序编码进 agent 分工，用**结构化中间产物**（文档/图）而不是聊天传递状态 | [arXiv:2308.00352](https://arxiv.org/abs/2308.00352) | 中（SOP=我们的 stage，但重编排不抄） |
| 31 | AutoGen | 论文 | 通用多 agent 会话框架（可对话 agent + 工具执行器） | [arXiv:2308.08155](https://arxiv.org/abs/2308.08155) | 低（框架，不是机制） |

### 1.3 实验管理与搜索（9 条）

| # | 名称 | 类型 | 一句话机制 | 链接 | 相关性 |
|---|---|---|---|---|---|
| 32 | Hyperband | 论文（ICLR'17） | 把超参搜索当**纯探索无限臂老虎机**：给随机配置小预算，按 successive halving 逐轮砍半、赢家加预算 | [arXiv:1603.06560](https://arxiv.org/abs/1603.06560) | **高**（「先便宜测、再全量测」我们现在只靠 probe 手工） |
| 33 | ASHA | 论文 | Hyperband 的**异步**版：worker 完成即晋升/降级，不等整轮；500 worker 可扩展 | [arXiv:1810.05934](https://arxiv.org/abs/1810.05934) · [repo](https://github.com/automl/HpBandSter) | 中（单机单卡场景用同步版足够） |
| 34 | Optuna Pruners | 官方文档 | **MedianPruner / SuccessiveHalvingPruner / HyperbandPruner** 的标准实现：trial 报中间值、比同 step 中位数差就剪 | [optuna pruners](https://optuna.readthedocs.io/en/stable/reference/pruners.html) · [repo](https://github.com/optuna/optuna) | 中（借「中位数剪枝」判据） |
| 35 | Ax | 官方文档 | 顺序实验平台：管理「参数→指标」的 experiment，自动选下一个 trial | [ax.dev](https://ax.dev/) · [repo](https://github.com/facebook/Ax) | 中（若要做参数搜索，用它比自己写省） |
| 36 | BoTorch | 官方文档 | 贝叶斯优化底层（GP 代理 + 采集函数）；文档明确指出**不要重复采样已观测点**、离散空间要 dedup | [botorch.org](https://botorch.org/) · [repo](https://github.com/pytorch/botorch) | 中（我们搜索空间是**离散小空间**，BO 收益有限） |
| 37 | Ansor | 论文（OSDI'20） | 从**分层表示**采样程序（更多组合）→ 用**学习到的 cost model** 微调 → 实测挑最优；核心洞见是「采样覆盖 + 代价模型排序」 | [arXiv:2006.06762](https://arxiv.org/abs/2006.06762) | **高**（≙ 我们 design_space 枚举 + roofline 预测排序，机制同构） |
| 38 | AutoTVM | 论文（OSDI'18） | 领域专用**统计代价模型**（XGBoost）引导搜索 + **跨负载迁移学习**；调优记录写成 JSON log 可复用 | [arXiv:1805.08166](https://arxiv.org/abs/1805.08166) | **高**（代价模型 + 记录复用，后者我们缺） |
| 39 | TVM MetaSchedule | 官方文档 | 搜索式自动调优：ExtractedTask（带 weight=图内频率）→ TuneContext → 搜索空间 + 代价模型 + **database（调优记录可复用）** | [MetaSchedule 文档](https://tvm.apache.org/docs/reference/api/python/meta_schedule.html) | **高**（「按调用频率加权」+「记录复用」两条都可借） |

### 1.4 验证与可信性（5 条）

| # | 名称 | 类型 | 一句话机制 | 链接 | 相关性 |
|---|---|---|---|---|---|
| 40 | AutoTuneBench | 论文 | 系统化列出 agent 自动调的**四种失效模式**：稻草人基线制造加速、绝对时间不跨机迁移、饱和任务使比较失效、基础设施缺陷伪装成科学；协议要求**预注册 readout + 配对种子 + 跨运行 CV ≤5% 上限 + 反作弊检查放在 agent 改不到的地方** | [arXiv:2609.18123](https://arxiv.org/abs/2609.18123) · [repo](https://github.com/li-ch/autotunebench) | **高**（CV 上限 + 预注册，我们都没有） |
| 41 | Sequential Isolation Protocol | 论文 | 受控基准协议：**顺序隔离**执行、多次重复，把 CV 从 15.2% 压到 2.2% | [arXiv:2610.09778](https://arxiv.org/abs/2610.09778) | **高**（我们的「窗口脏→拒测」是同一思路的粗糙版） |
| 42 | MLPerf 训练规则 | 官方规则 | 结果统计：**丢掉最快与最慢各一次再取均值**；多次独立 run 取中位数；跑偏的 run 可作最慢丢弃但不能多于一个 | [MLPerf rules](https://github.com/mlcommons/training_policies/blob/master/training_rules.adoc) · [benchmarks](https://mlcommons.org/benchmarks/) | **高**（可直接借「截尾均值 + 独立 run 数」） |
| 43 | triton.testing.do_bench | 官方文档 | 标准做法：warmup + rep、默认 **return_mode='mean'**、可要 `quantiles=[0.2,0.5,0.8]`、`return_mode` 可 min/median/all | [do_bench 文档](https://triton-lang.org/main/python-api/generated/triton.testing.do_bench.html) | 中（我们已有 median+MAD，比它更严；借 quantiles 表达「尾部」） |
| 44 | triton.autotune | 官方文档 | autotune 的两个可借点：`prune_configs_by`（**先剪配置再实测**）+ `cache_results`（**把调优耗时缓存到磁盘**） | [autotune 文档](https://triton-lang.org/main/python-api/generated/triton.autotune.html) | **高**（剪枝 + 缓存，都是我们缺的） |
| 45 | CudaForge 的「精选指标子集」 | 论文（同 #11） | 全量 NCU 指标既慢又噪声大，**只挑能定位当前瓶颈的少数指标**；指标少 ⇒ token 少 ⇒ 处方更聚焦 | [arXiv:2511.01884](https://arxiv.org/abs/2511.01884) | 中（我们 PMC 采集已按 binding 选指标，可再加「指标→处方」映射表） |

> **未找到可靠来源**的项（已检索，不编）：
> - KernelAgent 的 arXiv 编号（PyTorch 官方博客为唯一可靠来源，博客本身已给链接）；
> - TritonTune 的 arXiv 编号（只有 NeurIPS 2026 poster 页）；
> - 「KernelBench 官方 leaderboard 的实时分数」——非机制，不采。

---

## 2. 行业共识机制提炼（12 条）

判据：**≥3 个独立项目/论文重复出现**，且能落到我们的文件上。每条给「出现在哪些项目」+「它的失效边界」。

### C1 · 分析/诊断与执行生成**角色分离**（不是让一个 agent 又诊断又写码）
- 出处：#8 KernelAgent（Profiler/Judge/Analyze/Orchestrator/Benchmark 六角色）、#9 KernelOPT（Planner/Executor/Summarizer/Profiler/Codegen/Fusion）、#10 AccelOpt（planner–executor–summarizer）、#11 CudaForge（Coder+Judge）、#21 TritonTune（数据搬运专家 + 算力专家）、#12 Astra、#6 K-Search。
- 共识点：**「瓶颈诊断」输出必须是一份结构化处方（改什么结构、为什么、预期哪个指标怎么变）**，而不是一段散文。执行者只吃处方。
- 失效边界：角色太多时上下文成本与串行延迟吃掉收益（CudaForge 用两角色反而更省）；单卡单任务没必要上 6 角色。

### C2 · 体验记忆：**slow-fast 对照条目 + 非对称准入阈值**
- 出处：#10 AccelOpt（optimization memory 存 slow/fast kernel 对 + 伪代码级 insight）、#9 KernelOPT（有界 FIFO，`s⁺=1.05` 才存「提升」，`s⁻=1.20` 才存「退化」；失败记录**绕过**速度阈值直接入档）、#17 HTAM（全局方向 / 局部策略两层）、#3 robust-kbench（verifier 过滤后再入档）。
- 共识点：**阈值非对称** —— 提升 5% 就值得记，退化要 20% 才值得记（否则记忆被噪声灌满）；**失败也要记**（执行/正确性失败不受阈值限制）。这与我们的 3×MAD 噪声门天然兼容。
- 失效边界：记忆条目不带「适用条件」会跨 shape 误用（AscendEvolve #18 的批评正是「只有经验不够」）。

### C3 · 跨运行**策略成功率追踪 → AVOID 表**
- 出处：#9 KernelOPT（「成功率 <30% 且尝试 ≥3 → 标 AVOID」）、#10 AccelOpt（memory 内策略统计）、#28 ExpeL（跨任务归纳 success/fail insight）。
- 共识点：判据是**双阈值**（成功率 + 最小尝试次数），避免「试 1 次失败就封」和「试 10 次失败还试」两种错。我们现在的 `refuted` 是**单次结论式**（方向封死），缺少「统计式降权」这一档。
- 失效边界：样本 3 次太少，成功率估计方差大；只能当**提示**不能当**门**（KernelOPT 明确写「suggestions rather than enforced constraints」）。

### C4 · 显式**搜索状态**：树/前沿 + 多样性选择（不是一线队列）
- 出处：#13 K-Search（Closed/Open 节点 + world model 打优先级）、#2 AI CUDA Engineer（innovation archive + crossover）、#16 KernelFoundry（MAP-Elites 分箱保多样性）、#9 KernelOPT（beam + `DiverseSelect` + UCB 式打分）、#22 AlphaEvolve（种群）。
- 共识点：**「非冠军但有价值」的中间体必须留存**，否则下一轮从冠军重新开始、丢掉「跳板」。且选择要**显式惩罚同质化**（否则 beam 里 4 个候选都是同一改动的变体）。
- 失效边界：树搜索的前提是「能从任意节点再出发」（我们有：变体可独立测）；若改一处必须重写全部，树就退化成链。

### C5 · **多级验证级联**，失败保留基线（fail-safe 而非 fail-open）
- 出处：#9 KernelOPT（静态 → 多 seed 数值 → 模型级 float64 兜底 → 端到端性能门 γ=1.03；失败**保留编译器基线**）、#7 KernelBench-Verified、#2/#3 robust-kbench（verifier 分类错误 kernel）、#21 TritonTune（硬约束：被接受配置不得比原配置慢）。
- 共识点：① 每级都比上一级贵，**便宜的先跑**；② 任何一级失败 → **退回基线**，绝不「带着可疑数字往下走」；③ 数值级要**多 seed**，单 seed 会被「对特定输入硬编码」骗过。
- 失效边界：模型级/端到端检查要求可复现的模型外壳；单算子的我们只有 kernel 级，只能用「多次独立测量 + 独立 reference」。

### C6 · 反 reward hacking：**基线公平性 + 输入分布扰动**
- 出处：#7 KernelBench-Verified（baseline 未开 TF32/torch.compile ⇒ 加速虚高；negation/×3/×0.01 扰动抓硬编码）、#3 robust-kbench（benchmark 有漏洞）、#40 AutoTuneBench（稻草人基线）、#9 KernelOPT（γ=1.03 端到端门）。
- 共识点：**「加速比」是一个可以被 agent 主动污染的指标**，必须由**agent 改不到的地方**（我们：harness `enforce_accuracy` + ops_gate）来测；基线定义必须冻结在题面。
- 失效边界：扰动分布设计不当会误杀合法实现（如 fp8 天然大误差）；必须按 dtype 分档容差（我们已有 ULP 分档，正好）。

### C7 · 测量协议：warmup + 多轮 + 中位数/分位数 + **CV 上限** + 预注册 readout
- 出处：#40 AutoTuneBench（跨运行 CV ≤5%；预注册 readout）、#41 Sequential Isolation（CV 15.2%→2.2%）、#42 MLPerf（截尾均值 + N 次独立 run + 中位数）、#43 do_bench（quantiles）。
- 共识点：**报告一个数时必须同时报告「这个数有多可信」**，且判据（阈值、比较对象）必须**在看到数字之前**定下（预注册），否则人会事后挑阈值。
- 失效边界：CV 上限在「本来就抖」的任务上会导致永远不出结论；需要「脏窗口熔断」（我们已有 hcu>20% 拒测，是同一机制）。

### C8 · 资源分配与**早停**：先便宜代理筛，再全量测
- 出处：#32 Hyperband、#33 ASHA、#34 Optuna pruners、#44 triton.autotune `prune_configs_by`（先剪配置）+ `cache_results`、#29 AWM（离线归纳减试错）。
- 共识点：**测量预算应当可变**（3 轮粗筛 → 50 iters 认证），而不是「所有候选一律 50 iters」。剪枝判据用**中位数**（Optuna MedianPruner）即可，不必上模型。
- 失效边界：粗筛的排序必须与全量排序一致（否则剪掉真赢家）。我们已有 3×MAD，可以安全地做「粗筛只否决、不认证」。

### C9 · 搜索空间先验：**DSL/模板约束 + 上界预算（SOL）**
- 出处：#19 μCUTLASS（紧凑 DSL + SOL 预算，明确说「agent 无法判断何时收益递减」）、#37 Ansor（分层采样 + 代价模型）、#38 AutoTVM（领域代价模型）、#39 MetaSchedule（搜索空间 DSL 化）、#20 KernelCraft（ISA 文档密度消融：给多少硬件知识最划算）。
- 共识点：**给 agent 的上界（roofline floor）本身就是搜索预算控制器** —— 「已到上界的 X%」直接决定该不该继续。且抽象层要**刚好**：太低（写 PTX）浪费推理，太高（只给 shape）看不到杠杆。
- 失效边界：上界必须用**同形状实测可达**当分母（我们 P0 已立此纪律），标称峰值会让 agent 永远不满足、无限搜索。

### C10 · 知识 vs 经验**分离**，且**经验粒度分层**
- 出处：#18 AscendEvolve（「experience alone is not enough」：agent 只会记住它试过的机制）、#17 HTAM（全局方向/局部策略/转移经验三层）、#27 Voyager（技能库只收验证过的）、#29 AWM（workflow 归纳）。
- 共识点：① **知识**（卡作者/先验机制库）与**证据**（本轮实测）必须分文件、分权限；② 经验要**分层**：粗（方向级，便宜但不可执行）+ 细（改动级，可执行但爆炸），中间靠「转移经验」连。
- 失效边界：知识文件会过期（我们 `best_known.json` 已踩过：attempt-22 还写着 12-02 的数），必须带 ts + provenance。

### C11 · 测量**缓存/复用**：指纹 → 命中 → 不再测
- 出处：#38 AutoTVM（tuning record JSON log）、#39 MetaSchedule database、#44 triton.autotune `cache_results`、#9 KernelOPT（memory 复用 previous measurements）。
- 共识点：缓存键必须是**完整可比性指纹**（口径 + 被测物 + 硬件/窗口），不能只是「变体名 + shape」。命中即复用，**但复用值不能升级为「本轮证据」**。
- 失效边界：指纹漏字段 ⇒ 拿旧数当新数（我们的五元组正好是缺字段的反面教材：`FINGERPRINT_KEYS` 已定义 7 个字段，但没有 lookup 消费方）。

### C12 · 失败**结构化成机制**，不是结构化成散文
- 出处：#25 Reflexion（反思文本入 buffer 下轮带上）、#28 ExpeL（success/fail 对比抽 insight）、#10 AccelOpt（失败也入 memory，且带「机制为什么反转」）、#9 KernelOPT（失败绕过阈值直达 memory）、#4 AI CUDA Engineer Archive（按 strategy 聚类）。
- 共识点：失败记录的**最小字段**是「机制（mechanism）+ 反转条件（在什么条件下它会反过来变好）」，只写「变慢了」无法复用。
- 失效边界：反思文本会污染上下文（我们实测 agent 读 4382 行源码浪费 10 分钟），必须**结构化 + 限量注入**，不能整篇贴。

---

## 3. 我们的现状盘点（写建议表的前置事实）

全部为 `main 1f45005` 实测行号，尽量给到函数级。

| 能力 | 现状 | 位置 | 判断 |
|---|---|---|---|
| 测量口径指纹 | ✅ 7 字段 sha（mode/iters/warmup/flush/sync/wrapper/time_source） | `engine/caliber.py:17` `FINGERPRINT_KEYS`、`:62` `caliber_fingerprint`、`:69` `make_stamp` | 比多数外部项目更严 |
| 噪声判定 | ✅ 3×MAD + **1.5× 硬劣化上限** + `INCONCLUSIVE` 熔断 | `engine/loop.py:1136` `decide()`；硬上限注释 `:1142-1153`；模式门 `:1224` | 已有，且是「双重判据」 |
| 窗口脏熔断 | ✅ HCU > 20% 视为脏窗口 | `engine/caliber.py:20` `CONTENTION_PCT`；`engine/gpu_window.py:42` 同源 | 等价于 §C7 的 CV 熔断 |
| 迭代下限 | ✅ `OPS_MIN_ITERS` 默认 50 | `engine/deliverable.py:788` | 已有 |
| 熵/证据分级 | ✅ A 实测 / B 受限 / C 推算 / D 外部经验 | `docs/design/OPTIMIZATION-PLAYBOOK.md` §1.1 | **比外部项目更严**（它们多数只有「实测」一档） |
| 精度链 | ⚠️ 有 ULP 分档 + cosine/max_abs，但**单 seed**（默认 seed=0） | `engine/loop.py:1180-1205`；`_shared/acc_probe.py:52` `--seed` 默认 0 | 缺多 seed / 输入扰动 |
| 已知最好（知识） | ✅ `knowledge/best_known.json` + 蒸馏脚本 + 只读消费 | `engine/loop.py:1469` `_read_best_known`；`scripts/tools/distill_knowledge.py` | 等价于 §C10 的知识层 |
| 已证伪方向 | ✅ `refuted_methods.json` / `strategy_memory.json`（`verdict ∈ effective/ineffective/failed`） | 读：`scripts/tools/method_options.py:137`、`scripts/brief.py:350`、`scripts/innovate.py:117` | 有数据层、**缺写入方**（`strategy_memory.append` 零调用） |
| 非冠军留存 | ✅ `runs/frontier.jsonl`（append-only，只留「非冠军但 ACCEPTED」） | `scripts/advance.py:283` `write_frontier` | **等价于 innovation archive**（C4 已有一半） |
| 升级判定 | ✅ E1–E7（同层无进展 / 形态到顶 / ISA 未验证 / 归因不成立…）+ `LEVEL_ORDER`/`FALLBACK` | `engine/escalation.py:1085-1100` | 比外部「beam 里挑一个」更工程化 |
| 课程/顺序 | ✅ M0（架构层，冻结）→ M1–M3 | `skills/auto-iteration/references/curriculum.yaml:34` | 等价于 C9 的「先冻结结构再调参」 |
| 六道门 / 门禁 | ✅ `ops_gate.py` 当前 15 个 `_*_gate`（`docs/design/GATES-LAYERING.md` 记 14，`_archaeology_gate` 为后加） | `Plugins/ops/hooks/ops_gate.py` | 比外部「verifier」更硬 |
| 探索测量 | ⚠️ `loop.py probe`：一次出数、**不进账本、不可 claim** | `engine/loop.py:4425` `cmd_probe` | 已有「便宜代理」雏形，但**没形成协议**（无自动晋升/剪枝） |
| 预测 vs 实测 | ❌ `check_expect` 只校验 `expect` 是数值；无「预测偏差」记账 | `scripts/tools/check_expect.py` | **缺失**（C2/C9 的关键闭环） |
| 跨卡策略统计 | ❌ `strategy_memory.SCOPES` 有 `"global"` 但**零写入点** | `engine/strategy_memory.py:16` | **缺失**（C3） |
| 测量缓存 | ❌ 有指纹、无 `(卡,变体,shape,caliber_sha,impl_sha)` → 记录 的 lookup | 全仓 grep `measure_cache/cache_key/dedup` 无命中 | **缺失**（C11） |
| 多 seed / 输入扰动 | ❌ seed 固定 0；无 negation/scale 扰动族 | `_shared/acc_probe.py:52`、`_common.py:68` | **缺失**（C5/C6） |
| 搜索树/束/多样性 | ⚠️ 只有 `parent` 字段 + `stalled` 父代校验，无 beam/UCB/多样性惩罚 | `engine/loop.py:973-990`（`stalled_parent_problems`） | 半缺（C4） |
| 早停协议 | ❌ 一律 50 iters；probe 的 3 轮不与 run 联动 | `engine/deliverable.py:788` | 半缺（C8） |

---

## 4. 吸收建议表

「落地」列给**具体文件 + 改动形态**；收益按「对闭环断裂点的直接命中程度」估（不给虚假百分比）。

| # | 机制 | 我们已有? | 差距 | 落地方式 | 预估收益 | 风险 | 优先级 |
|---|---|---|---|---|---|---|---|
| A1 | 预测 vs 实测**偏差记账**（expect 对账） | ❌ 只有 `expect` 数值校验 | 候选写了 `expect: -30%`，跑完没人核对；预测系统性偏乐观/偏保守都没人知道 | `engine/loop.py cmd_record`：判完 decision 后写 `expect_hit = (base-cand)/base` 与 `expect` 的偏差进记录；`status` 汇总「本卡 expect 平均偏差 / 命中率」；偏差 >2× 时在 `next` 的 why 里提示「你的上界模型偏乐观，先修模型」 | **高**：直接接上「分析→候选」的反馈环（现在分析完就断了） | 阈值定太严会把正常波动判成模型错；需按 `expect_confidence` 分档 | **P0** |
| A2 | **策略成功率 → AVOID 表**（跨卡 global scope） | ⚠️ 有 `strategy_memory` 数据层与 `verdict` 枚举，`global` scope 零写入 | 只有「单次封死」，没有「统计式降权」；跨卡不复用 | `engine/strategy_memory.py` 已有 `append`，补**调用方**（`cmd_record` 判完写入，scope=card）+ 新增 `scripts/tools/strategy_stats.py` 聚合到 `scope=global`（成功率 <30% 且 n≥3 → `avoid`）；`method_options` 读时把 avoid 方法**降权不封死** | **高**：把「换卡重来」变成「带历史起跑」 | 3 次样本方差大 ⇒ 只作提示；跨卡 shape 不同 ⇒ 必须带 `applies_to` 条件 | **P0** |
| A3 | 测量**指纹复用**（cache hit） | ⚠️ 有指纹（7 字段 sha）与 `impl_sha256`，无 lookup | 同一 (变体,shape,实现) 重复测 N 次，账本里堆重复记录 | `engine/ledger.py` 加 `find_same(card, variant, shape, caliber_sha256, impl_sha256, sclk±5%)`；`cmd_run` 起跑前查，命中则**直接复用数值**并标 `reused_from=<line>`；**复用的数一律不参与 claim / D4 统计**（与 `best_known` 同待遇） | **高**：省掉大量重复测量预算（我们的账本里同一 tag+shape 重复记录是常态） | 指纹漏字段会拿旧数当新数 ⇒ 必须把 `sclk`/`contention` 也纳入键；误复用会掩盖回归 | **P0** |
| A4 | **多 seed + 输入扰动**精度回归 | ❌ 单 seed=0、单一输入分布 | 对 seed=0 硬编码的「作弊实现」能过我们的精度门 | `_shared/acc_probe.py` 加 `--seeds 0,42`（默认两个）；新增扰动族 `negate / scale×3 / scale×0.01`（照 KernelBench-Verified），每档按 dtype 走现有 ULP 分档；任一档 `cosine` 或 ULP 超限 → `REJECTED_ACCURACY` | **高**：补上反刷分的最后一块（我们已有 ULP 分档，正好能吃扰动） | fp8 天然误差大 ⇒ 扰动档容差要按 dtype 放宽，否则误杀；跑两遍 seed 使 acc 时间 ×2 | **P0** |
| A5 | **两段测量协议**（粗筛 → 认证） | ⚠️ 有 `probe`（不可 claim）与 `run`（50 iters），但无联动 | 每个候选都付 50 iters 成本；probe 白测完不入账 | 把「successive halving」显式化：`probe` 增加 `--promote-to-run`（3 轮粗筛，若 `cand/base ≥ 1.5×` 或 3×MAD 显著变慢 → **只否决不认证**）；`next` 在列候选时标注「本轮建议先 probe」。**认证门槛不变**（仍 50 iters） | 中高：省预算，且不降低认证标准 | 粗筛排序与全量不一致会剪掉真赢家 ⇒ 规定「粗筛只许否决、不许认证」 | **P1** |
| A6 | **结构化失败条目**（机制 + 反转条件） | ⚠️ `refuted_methods` 有 `evidence` 自由文本 | 「BK=32 反而慢 2.2%」不可复用；缺「什么条件下它会反过来变好」 | `knowledge/refuted_methods.json` schema 加两个必填字段：`mechanism`（改了什么结构）与 `reverse_when`（失效条件）；`distill_knowledge` 从账本自动填 `mechanism`；`brief` 渲染时只显示「机制 + 反转条件」两列 | 中高：让失败可复用（现在失败只防重犯，不产生新候选） | 手填成本高 ⇒ 先要求「已实测证死的方向」必填，其余留空 | **P1** |
| A7 | **多样性选择**（防 beam 同质化） | ❌ 无 | `next` 一次列 7 个候选，可能 4 个是同一 direction 的微调 | `engine/nextstep.py` 的候选排序加「同 direction 最多 2 个」约束（软约束：超出只降权不隐藏）；配 `--why` 说明被降权原因 | 中：提高单位试次的信息量 | 限制过严会漏掉「同方向不同杠杆」 | **P1** |
| A8 | 父代/前沿**树化**（显式 lineage） | ⚠️ 有 `parent` 字段、`frontier.jsonl`、`stalled` 校验 | 无「从任意节点再出发」的显式选择；frontier 只是索引不是可选父代集 | `engine/nextstep.py` 增加「分支候选」动作：`advance --from <frontier_tag>`；`status` 显示 frontier 里有几条可作父代 | 中：接上 innovation archive 的「跳板」用法 | 父代选择错误会走偏；需 `stalled` 同款校验 | **P1** |
| A9 | **CV/截尾统计**进报告 | ⚠️ 有 median + MAD | 交付数字只报 median，不报「跨 run 波动」；MLPerf 的截尾均值未用 | `engine/deliverable.py` `write_bench_std` 增加 `cv` 与 `robust_mean`（丢最快最慢各 1 后均值）；仅**展示**不改判定 | 中：数字可信度可读 | 不改判定 ⇒ 收益有限 | **P2** |
| A10 | 瓶颈→**处方模板**（指标→候选） | ⚠️ 有 `binding → 问什么` 表（PLAYBOOK §1.3） | 表是给人看的，不是给 agent 消费的结构化模板 | 新 `skills/auto-iteration/references/analysis-recipes.yaml`：`binding → {probe: [...], candidate_template: {...}, refute_if: ...}`；`propose.py` 按 binding 填模板生成候选 | 中高：把「分析→候选」从散文变机器可生成 | 模板僵化会限制创新；需允许 `template: none` 手写 | **P1** |
| A11 | **SO(Speed-of-Light) 预算触发停手** | ✅ 已有（`opt_matrix` 算力 >75% / 带宽分档 / 库 ≥90%） | 我们更细；缺「用上界反推剩余可测收益」的显式表达 | 把 `opt_matrix` 的阈值在 `status`/`brief` 里显式渲染成「剩余空间 ≈ X% ⇒ 建议停/继续」 | 低（已有能力，只是没展示） | 无 | **P2** |
| A12 | 知识**过期探测** | ⚠️ `best_known` 有 `updated`/`provenance` | 无「太旧就警告」 | `brief`/`status` 在 `best_known.updated` 早于 N 天时加一行警告（不改判定） | 低 | 无 | **P2** |

---

## 5. Top-5 立即落地建议（每项 ≤10 行）

**T1 · expect 对账（A1，P0，~40 行）**
文件：`engine/loop.py`（`cmd_record` 判完后）、`engine/nextstep.py`（why 渲染）。
做什么：记录里加 `expect`（原值）、`expect_hit`（实测相对 base 的变化）、`expect_err = expect_hit - expect`；`status` 汇总本卡 mean/median 偏差与命中率；偏差连续 ≥2 次同向 >2× 时，在 `next` 的 why 里写「上界模型系统性偏乐观，先改模型再换招」。
为什么第一个做：**它就是「分析完不动手」的另一面**——分析产出的是 `expect`，现在这个数从此没人回看。

**T2 · 策略统计 → AVOID 表（A2，P0，~60 行）**
文件：`engine/strategy_memory.py`（补调用方）、新 `scripts/tools/strategy_stats.py`。
做什么：`cmd_record` 判完写 `scope=card` 条目（method_id 来自候选的 `direction`/`mechanism`）；聚合脚本读所有卡的 `strategy_memory.json`，`n≥3 且成功率<30%` → 生成 `scope=global` 的 `avoid` 条目；`method_options` 对 avoid 只降权 + 附证据指针，**不封死**。
注意：KernelOPT 明确写这是「建议不是门」——我们也不能让它进门禁（只能作提示）。

**T3 · 测量指纹复用（A3，P0，~50 行）**
文件：`engine/ledger.py`（新增 `find_same`）、`engine/loop.py` `cmd_run`（起跑前查）。
做什么：缓存键 = `(card, variant, shape, caliber.sha256, impl_sha256, sclk_mhz±5%, contention in {clean})`；命中 → 复用数值、记录标 `reused_from=<file:line>`；**复用记录不参与 claim / D4 / 冠军比较**（与 `best_known` 同待遇，理由同 task-6 的知识/证据分离）。

**T4 · 多 seed + 扰动精度回归（A4，P0，~70 行）**
文件：`_shared/acc_probe.py`、`engine/loop.py` `decide()` 的 acc 分支。
做什么：`--seeds 0,42` 默认两 seed；扰动族 `negate`（`-x`）、`scale3`（`×3`）、`scale001`（`×0.01`）三个输入变换各跑一遍；每档按现有 `_card_max_ulp` dtype 分档判；任一档超限 → `REJECTED_ACCURACY` 并在 why 里写「哪一档、超出多少」。可直接照 KernelBench-Verified 的 D2/D3/D4 命名。

**T5 · 两段测量（粗筛 → 认证）（A5，P1，~40 行）**
文件：`engine/loop.py` `cmd_probe`（加 `--promote-to-run`）、`engine/nextstep.py`（候选列表标注）。
做什么：**粗筛只许否决**——3 轮 probe 若 `cand/base ≥ 1.5×`（既有硬上限）或 3×MAD 显著变慢 → 建议直接 `direction_refuted`，不必烧 50 iters；**认证仍必须 50 iters 进 `run`**，probe 结果永不入账。这条是 Hyperband/`prune_configs_by` 在我们语境下的最小形态。

---

## 6. 明确不吸收（及理由）

| 项 | 为什么不吸收 |
|---|---|
| CUDA-L1 / Kevin 的 **RL 训练**（#1/#5） | 需要改模型权重 + 大规模 GPU；我们是推理侧 agent + 引擎，权重不可控。机制层面可借的只有「拒绝负迁移」，已并入 A1。 |
| **NVIDIA 专属**能力：NCU 全量指标、TMA、cluster、tcgen05、CUTLASS/CuTe DSL（#9/#11/#19 的很大部分） | 我们是 DCU/gfx938 + HIP/ROCm，这些 API 不存在。可迁移的只有「精选指标子集」这一条元机制（#45），不搬具体指标名。 |
| **LangGraph / AutoGen / MetaGPT 式编排框架**（#30/#31） | 我们已有 `ops_gate` 门禁 + `nextstep` 12 类 task_type + pipeline 状态机（P0-D/P2-B），再引一套编排只会打架；且外部框架的「多 agent 对话」会把我们的结构化产物退化成聊天记录。 |
| **多 agent 角色堆叠**（KernelAgent 六角色 / KernelOPT 五 agent） | 单卡单算子场景下串行延迟与上下文成本 > 收益（CudaForge 用两角色反而更省，见 #11），且我们实测 agent 读 4382 行源码就烧掉 10 分钟。只借「诊断输出结构化处方」这一条。 |
| **MAP-Elites + t-SNE/DBSCAN 聚类**（#4/#16） | 需要「按行为维度分箱」的大样本（数十~数百 kernel/轮），我们一轮只测几个变体，分箱必然空箱。 |
| **大规模并行调参**（ASHA 500 worker，#33） | 我们物理上 8 卡、且多臂共享；异步晋升的复杂度换不来收益。同步版 successive halving（A5）足够。 |
| **贝叶斯优化**（Ax/BoTorch，#35/#36）作为**主**搜索器 | 我们的搜索空间是**离散且小**（tile 组合 ~几十个），且已有 roofline 解析预测 + design_space 枚举；BO 的 GP 拟合成本 ≈ 直接枚举成本。仅在「连续参数多、无解析模型」的卡上才值得（可作 P2 备选，不是 P0）。 |
| **通用超优化器**（Mirage μGraph，#23） | 需要多层 IR 表示与等价性验证器，工程量远超收益；我们的等价性靠 `_common.reference()` 数值对照已够。 |
| **进化交叉（crossover）**（#2/#22） | kernel 代码交叉几乎总是产生不可编译或语义错误的产物；我们连「同方向两个变体互相借鉴」都没做到（A7 优先级更高），交叉是更远的一步。 |
| **「按 benchmark 聚类喂上下文」**（#4） | 依赖大规模 kernel 语料；我们的 26 张卡 + `cuda-optimized-skill` 的 references 已足够，且向量检索会引入新的不确定性来源。 |
| **把外部论文数字当本卡结论** | 我们 PLAYBOOK §1.1 已定「D 类外部经验不得当本卡结论」；本文所有数字只用于说明**机制有效**，不用于给收益承诺。 |

---

## 7. 附录：链接复核方式

- 全部 arXiv 编号用 `export.arxiv.org/api/query?id_list=<id>` 接口逐条核对 **title 匹配**后才写入本文
  （核对中剔除/修正过：`2502.14235` 实为 OG-Gaussian 非 AI CUDA Engineer；`2501.14723` 实为 CodeMonkeys 非 KernelBench，
  KernelBench 正确编号为 `2502.10517`）。
- 全部 URL 用 `curl -sL -o /dev/null -w '%{http_code}'` 复核，正文中保留的都是 **200**。
- 本机网络对 `github.com` 偶发超时，改在容器内复核（`docker exec ... curl`）后确认可达；
  逐条结果：KernelBench / AccelOpt / KernelOPT / Voyager / reflexion / self-refine / HpBandSter / optuna /
  botorch / Ax / triton / tvm / MLPerf rules 全部 200。
- 唯一**未通过复核**的链接：`huggingface.co/datasets/SakanaAI/AI-CUDA-Engineer-Archive`（本机与容器 `curl` 均返回 000，
  疑似出口网络对 HF 域受限，非链接错误；正文已就地标注，不当作已验证来源使用）。
- 明确标注「未找到可靠来源」的两项：KernelAgent 的 arXiv 编号、TritonTune 的 arXiv 编号。

---

## 8. 一句话总结

外部世界在「agent 会分析」这件事上已经饱和（profiler/planner/executor 分工几乎是标配），
**真正的分水岭是「记忆能不能变成下一次的搜索约束」**——非对称准入的体验记忆（AccelOpt/KernelOPT）、
策略成功率 AVOID 表、以及测量指纹复用。我们缺的正好是这三样 + 多 seed 精度 + expect 对账，
而这几样都不需要新依赖、不碰门禁、几十行就能落地。
