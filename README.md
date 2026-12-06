# DCU Toolkit Skills（开源版）

海光 DCU（Hygon DCU）测试调优技能集：146 个 skill、8 个插件域（基础环境 / 性能剖析 / 推理框架 / 算子开发 / 算子卡 / 故障排查 / 训练 / 工程实践），
面向 Claude Code / OpenCode 等 Agent 平台的结构化技能包。

- **工具介绍 + 路由表 + 安装与使用**：[SKILL.md](./SKILL.md)（包级总入口，唯一用户文档）
- **跨 Agent 入口**：[AGENTS.md](./AGENTS.md)
- **算子优化引擎（分层与决策路径）**：[docs/architecture/ENGINE.md](docs/architecture/ENGINE.md) ← 想优化算子从这读
- **贡献与命名规范**：[docs/judgment/STANDARDS.md](docs/judgment/STANDARDS.md)
- **评测（静态门 + 动态路由评测）**：[docs/judgment/EVALS.md](docs/judgment/EVALS.md)
- **发版检查清单（上机验证/留痕/版本）**：[docs/operations/RELEASE-CHECKLIST.md](docs/operations/RELEASE-CHECKLIST.md)
- **交接说明（评测线现状 + 新增算子卡清单）**：[updates/handoff/](updates/handoff/README.md)（2026-10-30 旧版归档在 `archive/2026-11/`）
- **许可证**：MIT（[LICENSE](./LICENSE)）
- **上游仓库**：<https://developer.sourcefind.cn/codes/jixx/dcu-toolkit-skills>（open-source 分支）
