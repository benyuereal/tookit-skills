# HYGON-SKILL-MAP · `cuda-optimized-skill` 架构与流程

> 2026-12-02。来源：`yuguo-Jack/cuda-optimized-skill` @ `5e4d1a78`。
> 数据来自逐文件读源码/文档（`skills/hygon-hip-kernel-optimizer/`，41 文件）。
> 用途：对照我们自己的架构（见 `docs/architecture/ARCHITECTURE.md` 附录 A）。

---

## 一、仓库结构

```
cuda-opt-skill/
├── README.md / README.zh-CN.md / README.hygon-hip-kernel-optimizer.md
├── task_plan.md / findings.md / progress.md     ← 仓库自己的开发日志（不是算子卡）
├── skills/
│   ├── cuda-kernel-optimizer/          30 文件  ← NVIDIA 上游，完整脚本状态机
│   ├── hygon-hip-kernel-optimizer/     41 文件  ← 主优化循环（本文件重点）
│   ├── hygon-triton-kernel-optimizer/  15 文件
│   └── hygon-hip-baseline-generator/    5 文件
├── .codex/skills/remote_work/SKILL.md  227 行（远程编译/测试执行契约）
├── tests/test_hygon_workflows.py       67 KB（~60 个不变量测试）
└── tools/install_hygon_skills.py       三 skill 捆绑安装 + 哈希校验
```

**每个 skill 的固定组成**：`SKILL.md` + `agents/openai.yaml`（触发面）+ `references/`（深度知识，按需读）+ `scripts/`（确定性动作）+ `templates/`（强制输出格式）。

**没有"卡"这种沉淀物** —— 待优化算子以 `baseline.hip` + `ref.py` + `dims` 的形式存在于 run 目录外。
跨会话只留 `experience.md` 轻量入口 + `run/` 原件链接。

---

## 二、hygon-hip-kernel-optimizer 的完整流程

（源图：`README.hygon-hip-kernel-optimizer.md` §当前 HIP 优化流程，Mermaid）

```mermaid
flowchart TD
    A["需求与真实调用链<br/>数值/布局/目标 gfx/工具链"] --> MEM["读取相关历史经验<br/>核对适用条件与原件"]
    MEM --> B{"有可运行基线 + HCU 环境?"}
    B -->|缺基线| C["建保守 HIP 基线<br/>独立 reference + 边界用例"]
    C --> B
    B -->|环境不可用| D["静态准备并记录阻塞<br/>不声称硬件验证"]
    B -->|具备条件| E["冻结 reference/baseline/benchmark/矩阵<br/>跑基线正确性 + 稳定计时"]
    E -->|失败| F["保留日志、修基线或环境<br/>身份变化则新建 run"]
    F -->|可重试| E
    E -->|通过| G["核对热点 + 采集<br/>XProf / hipprof（遇瓶颈必须采集）"]
    G --> H{"按难度/复杂度/收益空间<br/>选择本轮分析（可单项或联动）"}
    H -->|缺观测或采集失败| I["补采或修采集<br/>缺口未解决则诊断保持未完成"]
    I --> G
    H -->|已有证据充分| T{"按证据选实现层次"}
    H -->|空间不清/差距大/停滞| CEIL["上限评估<br/>粗估工作量与匹配吞吐"]
    H -->|交接成本大/结构变化| FUS["融合与数据流分析<br/>省什么 vs 加什么"]
    H -->|源码与实测不符/等待疑点| ISA["汇编流水分析<br/>实际 ISA 对动态热点"]
    CEIL --> SYN["汇成可证伪假设 + 下一项实验<br/>未知项保留原因与重开条件"]
    FUS --> SYN
    ISA --> SYN
    SYN --> T
    T -->|局部| J["策略目录选 1-3 项<br/>每轴≤2，跳过写理由"]
    T -->|结构| ST["独立结构实验<br/>探针/重写/联动改动"]
    T -->|直接控制编译后| ASM["汇编或代码对象实现<br/>核对恢复/ABI/资源/加载"]
    J --> K["串行测候选<br/>正确性 + 多规模回退 + 稳定计时"]
    ST --> K
    ASM --> K
    K -->|全部失败| FK["保留失败记录并修复"]
    FK -->|同轮未关闭| K
    K -->|有合格候选| L["选 champion<br/>与当前 best 做四轮交替独立确认"]
    L --> M["采集 champion + 对比前后原件<br/>ISA/消融/机制复核"]
    M --> N{"正确且配对确认通过?"}
    N -->|是| O["晋级 best"]
    N -->|否| P["记 unconfirmed / not_improved<br/>保留探索分支"]
```

### 关键控制流（`scripts/orchestrate.py`）

```
setup       建 run 目录、校验 baseline + ref 契约
   ↓
open-iter   ★ hardware_gate（建 ctx + 找 ncu，3 次失败即停）
            ★ 在 staging 里 profile 当前 best
            ★ ncu_gate 通过后才 makedirs(itervN)   ← 分析前必须先有测量
            ★ 预建空 branches/b1..bK
   ↓
[agent]     写 analysis.md + methods.json + branches/bK/kernel.<ext>
   ↓
close-iter  ★ 串行跑分支 → 选 champion → 四轮 AB/BA → profile
            ★ ablate 消融 → ISA 验证 → state.py update
            ★ 缺 methods.json → 非零退出 + stop.json（死路，不是警告）
   ↓
finalize    summarize → summary.md + 经验摘要
```

---

## 三、21 个脚本一览

| 脚本 | 做什么 |
|---|---|
| `orchestrate.py` | 端到端编排（setup / open-iter / close-iter / finalize）|
| `state.py` | 全局状态机（selected/effective/ineffective/implementation_failed/unverified + frontier）|
| `run_iteration.py` | 跑一轮 benchmark（或 baseline seed）|
| **`branch_explore.py`** | **K 分支：并行编译 + 串行 bench + 选 champion + 非冠军进 frontier** |
| **`ablate.py`** | **单方法消融归因 `attribution(m)=ms_ablated−ms_champion`** |
| **`paired_measurement.py`** | **四轮 AB/BA 交替 + 每 case 回退上限 + 四轮全过才 improved** |
| **`sass_check.py`** | **ISA 验证（符号唯一匹配，匹配不到不许扫整文件）** |
| `validate_methods.py` | methods.json 对 registry / state / roofline 预算的校验 |
| `roofline.py` | 算 Δc/Δm/Δl + 按比例分配 3 方法预算（每轴 cap=2）|
| `strict_validation.py` | benchmark_gate（六项状态）+ ncu_gate（degraded 必须显式 False）|
| `preflight.py` | 校验 baseline + ref 满足 benchmark 契约 |
| `benchmark.py` | 通用 HIP benchmark + 可选正确性验证 |
| `experiment.py` | CPU 可测的证据门 |
| `isa.py` | 保守 HCU/DCU 汇编发现（不做语义验证）|
| `profile_hipprof.py` / `analyze_sqtt.py` / `analyze_perfetto_trace.py` | profiling |
| `profile_records.py` | 前后 profile 记录分开保存 |
| `summarize.py` | 渲染 summary.md |
| `check_env.py` / `hcu_targets.py` / `workload_suite.py` | 环境 / 目标名 / workload 回归门 |

---

## 四、它最有价值的 6 个机制

| # | 机制 | 出处 | 为什么值钱 |
|---|---|---|---|
| 1 | **分析前必须先测量** | `orchestrate.py:83-142`（ncu_gate 通过才建分支目录）| 从结构上禁止"先写分析后测量" |
| 2 | **缺产物 = 死路** | `orchestrate.py:324-327` + `branch_explore.py:197` | 让"只交分析"从软提醒变成非零退出 |
| 3 | **四轮 AB/BA + 四轮全过** | `paired_measurement.py:83-98` | 单轮会骗；且明说"这是重复性门，不是统计置信区间" |
| 4 | **消融归因** | `ablate.py:8-9,79-109` | 改 3 处快 5%，不知道谁起的作用 |
| 5 | **ISA 符号唯一匹配** | `sass_check.py` | 静态 grep 不算机制证据 |
| 6 | **三分类** | `state.py:299-333` | `effective`（SASS✓+归因>噪声）/ `ineffective`（SASS✓但归因≤噪声）/ `implementation_failed`（SASS✗）|

**外加一条纪律最值钱**（`SKILL.md` §4.1）：

> 「局部收益停滞、多个参数变体表现相近或与可信实现有无法解释的差距时，
> 结合采集结果重新检查当前架构假设，用能区分候选解释的小探针决定继续、换路或停止；
> **不能把扫参饱和直接当作硬件极限。**」

---

## 五、它明确不适用于我们的 8 条

| 不用抄 | 原因 |
|---|---|
| 任意失败即终止整个 run | 和我们的迭代下限/失败也要记账冲突。抄「缺产物不能前进」，不抄「缺产物就终止」|
| 每轮重跑 `hardware_gate` | 我们环境固定，纯开销 |
| 单文件 kernel 契约 | MoE 整层是多 kernel + python 调度，没有单一 `average_ms` |
| SASS 助记符 | 我们是 HIP/DCU，要换 `v_mmac` / `global_load_dwordx4` / `ds_read_*` |
| 四轮 × 多 case × 3 seed 全量配对 | 4×3×3=36 次 bench/候选，我们 40 分钟预算扛不住 |
| 固定 2% 阈值 | 它自己说"不是统计显著性证明"；我们已有 3×MAD，双口径会冲突 |
| 每轮强制 full roofline + 三轴建模 | 重流程；接受"第一轮全量，后续只在瓶颈转移时重算" |
| `analysis.md` 完全不校验 | 我们补一条软校验：缺"代码改动"和"推翻条件"段 → warning |

---

## 六、和我们架构的最大差别

| | hygon | 我们 |
|---|---|---|
| 组织形态 | **Skill 包**（SKILL.md 是执行入口，脚本是确定性动作）| **引擎**（loop.py 4400 行是唯一执行体，脚本 70+）|
| 算子沉淀 | 无"卡"，跨会话只留 `experience.md` | **有卡**（57 张 atlas 卡 + 24 个 op-* 目录）|
| 判定唯一性 | `scripts/` 各有单一实现 | 明确「判定只有一份实现」（`measure_mode.py` 被 import 而非复制）|
| 入口数量 | 1 个（`orchestrate.py`）| **6 个编排器**（见 ARCHITECTURE.md A.4）|
| 暴露面 | SKILL.md 103 行 → 详细指向各 references | 引擎 70 脚本，被测 agent 只被告知 **2 个** |

**→ 我们比它多了"卡"这层沉淀（这是优势），但入口收敛和暴露面比它差得远（这是要补的）。**
