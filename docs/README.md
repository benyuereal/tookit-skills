# 文档站 · 唯一入口

> **先看「我要干什么」，再点进分区。** 每个区都有两份等价入口：Markdown 版 `README.md`（给人和 agent 读、能追溯）与 HTML 版 `index.html`（浏览器双击即开、卡片式导航）。

| 三种进法 | 去哪 |
|---|---|
| 想**点卡片**逛 | [`INDEX.html`](INDEX.html) —— 可视化全局索引（零外链、可离线打开） |
| 想**按任务查表** | 就是本页，往下看 §一 |
| 想**按路径找文件**（不是找概念） | [`CODE_MAP.md`](CODE_MAP.md) —— 自动生成，测试守住不腐烂 |
| 想**按文件/概念查全仓文档** | [`INDEX.md`](INDEX.md) —— 全仓文档地图（分区清单 + P0–P5 设计/验收 + 合并/归档映射） |

**目录**

- [一、我要干什么](#一我要干什么)
- [二、六个分区](#二六个分区)
- [三、目录约定](#三目录约定)
- [四、写作规范（强制）](#四写作规范强制)
- [五、怎么验这套文档没烂](#五怎么验这套文档没烂)
- [六、附录](#六附录)

---

## 一、我要干什么

### 1.1 我要优化一个算子（最常用）

| 我要… | 读这份 | 一句话 |
|---|---|---|
| **从零跑通一遍** | [`operations/HOW-TO-USE.md`](operations/HOW-TO-USE.md) | 三种驱动方式、六个常见坑、什么时候该找别的 skill |
| **按标准动作做** | [`workflow/OPTIMIZATION-SOP.md`](workflow/OPTIMIZATION-SOP.md) | 8 步闭环：先定位、再换库、后改码；没证据的数不进结论 |
| **知道某层该做什么、何时必须停** | [`ladder/TRADITIONAL-MATRIX.md`](ladder/TRADITIONAL-MATRIX.md) | P0–P3 矩阵；打满即停；带宽上限按 M 分档 |
| **知道「跑赢了」算不算交付** | [`ladder/PERF-TARGETS.md`](ladder/PERF-TARGETS.md) | 达标线由 roofline 推；未达标**不许收工**；触顶/达标才许停 |
| **知道何时该晋级 / 换语言** | [`ladder/ESCALATION.md`](ladder/ESCALATION.md) | 7 硬标准 + 3 强制门；语言四档非串行 |
| **做 P4 创新算法** | [`ladder/P4-ALGORITHMS.md`](ladder/P4-ALGORITHMS.md) | 重定义物化边界；L1–L5；推导四角色 |
| **查「这个状态下一步该干什么」** | [`judgment/JUDGMENT-TABLE.md`](judgment/JUDGMENT-TABLE.md) | 17 行判定表（行号被可达性用例引用） |
| **看 14 步工作流图与配色** | [`workflow/WORKFLOW.md`](workflow/WORKFLOW.md) | 图 + 7 类语义色 + 每步引擎落点 |
| **预算不够、要分段跑** | [`workflow/STAGED-ATTEMPT.md`](workflow/STAGED-ATTEMPT.md) | 900s 跑不完全流程 → 三段接力 |

### 1.2 我要改代码 / 加模块

| 我要… | 读这份 | 一句话 |
|---|---|---|
| **搞清系统长什么样** | [`architecture/ARCHITECTURE.md`](architecture/ARCHITECTURE.md) | 唯一架构入口：三层 / 组件图 / 数据流 / 约束 |
| **查边界规则** | [`architecture/ENGINE.md`](architecture/ENGINE.md) | 谁能依赖谁、模块表、引擎不含算子知识 |
| **加 / 改 task_type** | [`architecture/ARCH-COORDINATOR.md`](architecture/ARCH-COORDINATOR.md) | 12 类规格与上下游产物契约（判定表的规格来源） |
| **改 Skill 结构** | [`architecture/SKILL-DESIGN.md`](architecture/SKILL-DESIGN.md) | 三层分离、frontmatter 硬要求 |
| **找某个 .py 在哪** | [`CODE_MAP.md`](CODE_MAP.md) | 自动生成，按角色分组 |
| **看 P0–P5 重构设计与验收** | [`design/2026-12-06-pipeline-blackboard-design.md`](design/2026-12-06-pipeline-blackboard-design.md) | v2 任务模型/Blackboard/门禁设计；验收、审计、清理报告索引见 [`INDEX.md`](INDEX.md) §三 |
| **参考上游实现** | [`architecture/HBIRD-GEMM-PIPELINE.md`](architecture/HBIRD-GEMM-PIPELINE.md) | hbird-gemm 四层流水深度剖析（被 `acceptance_gate.py` 引用） |

### 1.3 我要验收 / 判定「算不算过」

| 我要… | 读这份 | 一句话 |
|---|---|---|
| **查状态 → action** | [`judgment/JUDGMENT-TABLE.md`](judgment/JUDGMENT-TABLE.md) | 目标契约；与代码不一致时以本表为准改代码 |
| **查数据契约** | [`judgment/DATA-CONTRACT-AUDIT.md`](judgment/DATA-CONTRACT-AUDIT.md) | 7 打架 / 6 缺失 / 5 不良 + §五 可执行检查 |
| **写 / 跑测试** | [`judgment/TESTING.md`](judgment/TESTING.md) | L0–L3 四层、CI 顺序、变异验证 |
| **评测 skill 路由** | [`judgment/EVALS.md`](judgment/EVALS.md) | 静态门 + 动态门两层分工与读法 |
| **查开发规范** | [`judgment/STANDARDS.md`](judgment/STANDARDS.md) | 命名 / 结构 / 脱敏红线 |
| **认领技术债** | [`judgment/DEBT.md`](judgment/DEBT.md) | D1 起每条都带机器判据 |

### 1.4 我要交付 / 发版 / 上机

| 我要… | 读这份 | 一句话 |
|---|---|---|
| **交给评测方跑对照** | [`operations/OPBENCH-USAGE.md`](operations/OPBENCH-USAGE.md) | 三臂对照怎么跑、怎么打分才反映能力 |
| **临时文件放哪（必读）** | [`operations/TMP-DIRS.md`](operations/TMP-DIRS.md) | 一次写满根盘导致 5 个子 agent 全挂的教训 |
| **发版前过一遍** | [`operations/RELEASE-CHECKLIST.md`](operations/RELEASE-CHECKLIST.md) | 框架不背、但必须人做的事 |

### 1.5 我要查历史 / 交接

| 我要… | 去哪 | 说明 |
|---|---|---|
| **接手这件事** | [`../updates/handoff/`](../updates/handoff/README.md) | 顶层为在用交接（16 份 + README），更早按月归档（160 份） |
| **看工程演进** | [`../updates/engineering-iteration/`](../updates/engineering-iteration/README.md) | 一个 sprint 一篇复盘 + 路线图版本留存 |
| **翻更早的东西** | [`../updates/archive/`](../updates/archive/README.md) | 2026-12-02 的整体归档 |

---

## 二、六个分区

| 分区 | 目录 | 收什么 | 入口 |
|---|---|---|---|
| **架构与实现** | [`architecture/`](architecture/README.md) | 系统长什么样：结构、边界、数据流、上游实现 | [`index.html`](architecture/index.html) |
| **流程与标准作业** | [`workflow/`](workflow/README.md) | 从需求到交付的标准动作与规格 | [`index.html`](workflow/index.html) |
| **优化手段阶梯** | [`ladder/`](ladder/README.md) | 还能往哪压：P0–P4 × 语言轴 | [`index.html`](ladder/index.html) |
| **判据与规范** | [`judgment/`](judgment/README.md) | 什么算过：判定表、契约、测试、规范、债 | [`index.html`](judgment/index.html) |
| **使用与运维** | [`operations/`](operations/README.md) | 怎么跑起来、怎么交付、怎么发版 | [`index.html`](operations/index.html) |
| **历史留档** | [`../updates/`](../updates/README.md) | 交接与迭代记录（审计轨迹，非指导文档） | [`INDEX.html`](../updates/INDEX.html) |

---

## 三、目录约定

```
docs/
  README.md            ← 本文件：唯一入口（Markdown）
  INDEX.html           ← 全局索引（HTML，卡片式）
  CODE_MAP.md          ← 代码地图（机器生成，路径被 scripts/gen_code_map.py 钉死）
  STATE.md             ← 阶段看板（机器生成，scripts/state.py --write）
  architecture/        ← 架构与实现（含 arch-html/ 里的三张 HTML 图）
  workflow/            ← 流程与标准作业
  ladder/              ← 优化手段阶梯
  judgment/            ← 判据与规范
  operations/          ← 使用与运维
  design/              ← P0–P5 重构设计、验收与清理报告（索引见 INDEX.md §三）
  INDEX.md             ← 全仓文档地图（分区清单 + 合并/归档映射；机器可读）
  arch-html/           ← 架构图（HTML，单文件自包含；内容不随文档重构改动）
  archive/             ← 已冻结的旧文档（含一次性报告、设计演示页）
  assets/              ← 图片资源（被多篇 md 引用）
```

**放文档的规矩**（避免再涨回一坨）：

1. **按语义进分区**，不要新建顶层散文件；实在不确定就放 `operations/` 并在本页补一行。
2. **一次性报告进 `updates/`**，不进 `docs/`（那是交接记录，不是规格）。
3. **做完就归档**：计划 / 审计类文档任务结束后 `git mv` 到 `archive/`。
4. **一个概念只留一份**：两份讲同一件事 → 合并或删旧的（`git mv` 保留历史）。

---

## 四、写作规范（强制）

| 规则 | 内容 | 怎么核 |
|---|---|---|
| **命名** | `.md` 统一 `UPPER-KEBAB.md`；HTML 用小写 `index.html`（全局索引用 `INDEX.html`） | `find docs -name '*.md'` 里不许有小写开头（`README.md` 除外） |
| **长度** | 单篇 **≤ 400 行**；图片 / 图表不受限 | `wc -l` |
| **目录** | ≥3 个二级标题的文档，标题下必须有 `**目录**` 锚点列表 | 本页与各分区页都已加 |
| **例外** | `archive/` 不维护、不限行；`DEBT.md` 是登记册（每条带机器判据，压缩会丢判据） | 文件头已注明 |
| **链接** | 内部相对链接不许断；锚点用 GitHub slug 规则 | 见 §五 |

**超标了怎么拆**：按**章节边界**拆（`ARCHITECTURE.md` 574 → 309 + `ARCHITECTURE-APPENDIX.md` 276），不要按行数硬切；拆出的从属文档在主体里留一行链接。

---

## 五、怎么验这套文档没烂

```bash
# 1) 内部相对链接 + 锚点（自己写的小脚本，遍历 [text](path)）
python3 /tmp/checklinks.py --anchors
# 2) 命名：不许小写开头
find docs -name '*.md' | grep -E '/[a-z]' || echo OK
# 3) 长度：非 archive / 非 DEBT 都不许 > 400 行
find docs -name '*.md' -not -path '*/archive/*'
# 4) 回归
python3 -m pytest Plugins/ops/tests/test_code_map.py Plugins/ops/tests/test_nextstep.py -q
python3 -I scripts/check_reachability.py | grep 可达     # 必须 26/26
```

---

## 六、附录

| 入口 | 说明 |
|---|---|
| [`arch-html/index.html`](arch-html/index.html) | 14 步工作流架构图（单文件 HTML，内容不随本次重构改动） |
| [`arch-html/escalation.html`](arch-html/escalation.html) | 两条晋升轴（P 层 / 语言）的决策子流程 |
| [`arch-html/architecture.html`](arch-html/architecture.html) | 系统静态结构图（`ARCHITECTURE.md` 的可视化版本） |
| [`assets/`](assets/) | 工作流大图（`WORKFLOW.png` 等，被 `OPTIMIZATION-SOP.md` 引用） |
| [`INDEX.md`](INDEX.md) | 全仓文档地图：分区清单 + P0–P5 设计/验收 + 合并/归档映射 |
| [`archive/`](archive/README.md) | 已冻结：一次性盘点 / 修复计划 / 旧口径 / 设计演示页 |
