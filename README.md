# DCU Toolkit Skills（开源版）

海光 DCU（Hygon DCU）测试调优技能集：146 个 skill、8 个插件域（基础环境 / 性能剖析 / 推理框架 / 算子开发 / 算子卡 / 故障排查 / 训练 / 工程实践），
面向 Claude Code / OpenCode 等 Agent 平台的结构化技能包。

- **工具介绍 + 路由表 + 安装与使用**：[SKILL.md](./SKILL.md)（包级总入口，唯一用户文档）
- **跨 Agent 入口**：[AGENTS.md](./AGENTS.md)
- **算子优化引擎（分层与决策路径）**：[docs/architecture/ENGINE.md](docs/architecture/ENGINE.md) ← 想优化算子从这读
- **算子优化 Agent 流程设计（v2.1：State→Task→Decision、12 TaskSpec、prompt 三层）**：[docs/design/2026-12-06-pipeline-blackboard-design.md](docs/design/2026-12-06-pipeline-blackboard-design.md)
- **全仓文档地图（设计 / 验收 / 指标 / 清理 / 评审 / 交接分类）**：[docs/INDEX.md](docs/INDEX.md)
- **测试怎么跑（单元测试容器内先跑 / E2E 最后 / 真臂单独窗口）**：[docs/operations/TESTING.md](docs/operations/TESTING.md)
- **贡献与命名规范**：[docs/judgment/STANDARDS.md](docs/judgment/STANDARDS.md)
- **评测（静态门 + 动态路由评测）**：[docs/judgment/EVALS.md](docs/judgment/EVALS.md)
- **发版检查清单（上机验证/留痕/版本）**：[docs/operations/RELEASE-CHECKLIST.md](docs/operations/RELEASE-CHECKLIST.md)
- **交接说明（评测线现状 + 新增算子卡清单）**：[updates/handoff/](updates/handoff/README.md)（2026-10-30 旧版归档在 [archive/2026-11/](updates/handoff/archive/2026-11/HANDOFF-2026-10-30.md)）
- **许可证**：MIT（[LICENSE](./LICENSE)）
- **上游仓库**：<https://developer.sourcefind.cn/codes/jixx/dcu-toolkit-skills>（open-source 分支）

## 仓库结构（v2）

> 完整目录树与实现状态矩阵：[v2.1 总设计](docs/design/2026-12-06-pipeline-blackboard-design.md) §7 / §9；文档地图：[docs/INDEX.md](docs/INDEX.md)。

```text
Plugins/ops/
  pipeline/                  # 状态/路由/渲染/执行契约（7 模块，纯函数、不执行）
    contracts.py  blackboard.py  task_registry.py  decision.py
    render.py  executor.py  compose.py
  tasks/<task>/task.py       # 12 类 TaskSpec 机器契约（只声明；不写 prompt、无函数/IO/副作用）
  prompts/                   # prompt 三层：global.md + states/<5> + tasks/<12>.md（front-matter=instrument）
  engine/                    # 执行引擎（P3 拆分后）：
                             #   loop.py 门面 + loop_*.py 13 个；persist.py + persist/（12 write step）；
                             #   nextstep.py + plan/；hooks/ops_gate.py（14 道门）；tools/registry.py（20 ToolSpec）
  skills/                    # 17 张算子卡 + 3 个知识域（auto-iteration / hip-kernel / perf-roofline）
scripts/design_metrics.py    # attempt telemetry / P5 验收指标（七指标）
docs/INDEX.md                # 全仓文档地图（分类索引）
```

> 状态：`pipeline/` 中 `contracts`、`blackboard`（及 `stop_policy`、`shadow`）已在 main；
> `task_registry`、`decision`、`render`、`executor`、`compose`、`tasks/`、`prompts/{global,states,tasks}`、
> `scripts/design_metrics.py` 在 P5 分支待合（见 v2.1 §9 实现状态矩阵）。
