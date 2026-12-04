# 算子优化标准工作流（14 步）· 配色规范

> 图：[`assets/WORKFLOW-V2.png`](assets/WORKFLOW-V2.png)
> 渲染脚本：[`../scripts/render_workflow.py`](../scripts/render_workflow.py)
> 配色来源：参考图 `ref-workflow.jpg` 的**像素采样**（不是肉眼估色）

---

## 一、为什么要重做这张图

旧的 `assets/workflow-status-2026-12-04.webp` 用颜色表达**状态**
（绿=已验证 / 黄=机制未接线 / 红=缺失）。业主指出：

> 「我们的工作流状态必须严格参考这个图片的渲染着色……渲染着色必须用这张图片的，
>  不要有任何偏差，但是我们里面的内容不需要 —— 我们严格用我们的工作流。」

所以新图做了两件事，**互不越界**：

| 维度 | 旧状态图 | 新工作流图（本文件）|
|---|---|---|
| **颜色** | 表达状态（绿/黄/红）| 表达**步骤类别**（7 类语义色，1:1 取自参考图）|
| **内容** | 我们的 14 节点 + 实现状态 | **只有我们的 14 步工作流** |
| 状态信息 | 主色 | 图末一行脚注指向状态图，**不混进颜色** |

---

## 二、参考图配色（像素采样值，**不许改**）

从 `ref-workflow.jpg` 逐框采样填充 / 边框 / 标题字色（JPEG 去噪）：

| 语义 | 填充 | 边框 / 文字 | 参考图里的对应框 |
|---|---|---|---|
| **灰·环境 / 配置** | `#F5F5F5` | `#000000` | Preflight Environment Check · Supports 3 Backend Types |
| **靛蓝·校验** | `#F0EDFE` | `#51499F` | Correctness Validation + Benchmark |
| **绿·测量 / 分析 / 输出** | `#DFF4ED` | `#144736` | NCU profiling · Roofline Gap · Select Best · Structured Outputs |
| **浅蓝·分类 / 选择** | `#E3EFFD` | `#2A4BAC` | Bottleneck Classification · Method Selection |
| **紫·生成 / 探索** | `#E6EFFE` | `#2F1D95` | K-Branch Generation · Branch explore |
| **红·验证 / 记录** | `#FFEDEB` | `#8F0F0E` | Ablation + SASS Validation · Record Strategy Results |
| **橙·知识 / 记忆** | `#FDEDDD` | `#9C5C39` | Knowledge Base · Strategy Memory |
| 白·判定菱形 | `#FFFFFF` | `#000000` | Pass? · Limit reached? |
| 白·拒绝框 | `#FFFFFF` | `#E03131` | Mark rejected |
| 画布 | `#FCFCFC` | — | 背景 |

**采样方法**（可复现）：
1. PIL 打开原图 → 按检测到的框 bbox 取内区
2. 填充 = 内区亮像素众数（避开文字）
3. 边框/标题字 = 内区暗且饱和像素众数
4. 菱形/拒绝框单独取白底 + 黑/红描边

---

## 三、我们的 14 步 → 颜色归类

> 内容严格是我们自己的工作流（`docs/OPTIMIZATION-SOP.md` 的 8 步闭环展开成 14 步）。

| # | 步骤 | 颜色（类别）| 具体做什么 | 引擎落点 |
|---|---|---|---|---|
| 01 | 环境体检 | 灰·环境 | card_doctor 14 项机检 · hipprof/rocprof 可用性 | `scripts/card_doctor.py` |
| 02 | 基线测量 + 正确性 | 靛蓝·校验 | `run --deliver` · base 每轮重测 · acc 对容差 | `engine/loop.py run` |
| — | **正确性通过？** | 白·菱形 | 否 → **标记拒绝**（白·拒绝框）| `decide()` → `REJECTED_ACCURACY` |
| 03 | PMC Profiling | 绿·测量 | hipprof --pmc · 逐 kernel 归因 | `runs/pmc/*.json` |
| 04 | 瓶颈归因（Roofline） | 绿·分析 | `roofline.json`：binding / gaps 三轴 / 天花板 | `skills/op-roofline/derive.py` |
| 05 | 方法选择 | 浅蓝·分类 | method_options → 按 bound 选 class → `analysis.md` | `engine/opt_matrix.py` |
| 06 | 分支生成 K | 紫·生成 | 同一方法 × 不同超参（K-Branch）→ 待测变体 | `scripts/forge_step.py` |
| 07 | 分支选优 | 紫·探索 | 编译 · 正确性 · 同口径 benchmark → 选赢家 | `forge` + `run` 同口径 |
| 08 | 实现 + 变体注册 | 浅蓝·实现 | 写 impl · 注册 `_common.VARIANTS` · candidates 登记 | `engine/persist.py` |
| 09 | 验证收益（硬判据）| 红·验证 | must_beat + acc + 3×MAD 噪声门 → ok / no_progress | `decide()` + `judge()` |
| 10 | 归因 + SASS 验证 | 红·归因 | `ablate` + `isa_probe`（确认优化真进指令）| `engine/loop.py ablate` · `scripts/isa_probe.py` |
| 11 | 记录策略结果 | 红·记录 | effective / ineffective / failed → 账本 + 策略记忆 | `runs/loop/*.jsonl` |
| — | **12 迭代上限到达？** | 白·菱形 | 否（继续迭代）→ 回到 03/04；是 → 往下 | 预算 + 止损 |
| 13 | 选最优 | 绿·输出 | `best_known.json` + `base.json` + `baseline_history` | `knowledge/` · `baselines/` |
| 14 | 结构化输出 | 绿·输出 | `runs/` · `receipts/` · `bench_std.json` · `report.md` | `--deliver --report` |

**旁挂（虚线连主链）**：

| 组件 | 颜色 | 作用 | 现状 |
|---|---|---|---|
| 工具注册表 | 灰·配置 | 13 条工具（能力型 4 / 缺失 6 / 假 4）| `toolbox.py` |
| 知识库 | 橙·知识 | 6 面 × 6 类 · 自检框 · 历史最好成绩 | `knowledge/` |
| 策略记忆 | 橙·记忆 | 本轮 + 全局，避免重复试错 | ❌ **仍空白**（audit 节点 11）|

---

## 四、颜色 → 步骤类别的映射规则（下次加步骤照这个归）

| 如果你要画的是… | 用这个颜色 |
|---|---|
| 环境检查、工具可用性、配置检查 | 灰 `#F5F5F5` |
| 正确性 / 基准 / 准入口 | 靛蓝 `#F0EDFE` |
| 采样、测量、分析、最终产物 | 绿 `#DFF4ED` |
| 分类、选择、实现（写代码）| 浅蓝 `#E3EFFD` |
| 生成候选、探索分支 | 紫 `#E6EFFE` |
| 验证收益、归因、记录结果、拒绝 | 红 `#FFEDEB` |
| 知识、记忆、经验沉淀 | 橙 `#FDEDDD` |
| 判定（是/否）| 白底黑框菱形 |
| 拒绝/终止 | 白底红框 |

**禁止**：用颜色表达状态（那是状态图的职责）；一份图里混两种语义。

---

## 五、重渲染

```bash
# 有中文的系统（macOS / 装了 CJK 字体的 Linux）
python3 scripts/render_workflow.py docs/assets/WORKFLOW-V2.png
```

字体优先级：`Hiragino Sans GB` → `STHeiti Medium` → `DejaVuSans`（兜底，中文会缺字）。
**无 CJK 字体的容器渲染不出中文** —— 实测本仓容器只有 DejaVu，所以图在宿主侧渲染。

---

## 六、与状态图的关系

```
docs/assets/WORKFLOW-V2.png                  ← 本文件：颜色=步骤类别（14 步工作流）
docs/assets/workflow-status-2026-12-04.webp  ← 状态图：颜色=实现状态（绿/黄/红）
```

两张图**并列使用，不互相替代**：
- 想知道「流程长什么样、每步归哪类」→ WORKFLOW-V2
- 想知道「哪一步做到了、哪一步还缺」→ 状态图
