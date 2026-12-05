# char_snapshots —— loop/nextstep/persist 特征测试快照（待 GPU 容器生成）

本目录由 `Plugins/ops/tests/test_characterization.py` 读写：

- 每条用例一个 `<用例id>.txt`，内容 = 两行头（`# rc:` / `# command:`）+ 归一化后的
  stdout（真实卡数据、路径已替换为 `<REPO>`/`<TMP>`）。
- 生成命令（**必须在 GPU 开发容器内**，卡依赖 DTK/torch/tilelang/lightop）：

      OPS_CHAR_REGEN=1 python3 -m pytest Plugins/ops/tests/test_characterization.py -q

  生成期保险：rc<0（进程被信号杀死）的输出**默认拒绝**写入快照；确需记录时显式
  `OPS_CHAR_ALLOW_CRASH=1` 并在 handoff 写明原因。

- 用例清单、归一化规则、A/B 对比方法（worktree / git stash）、每步拆分该跑哪些子集，
  全部写在测试文件模块 docstring 与 `docs/design/P3-SPLIT-PLAN.md`。

## 当前状态

**快照尚未生成**（P3-A 提交时 VPN 断连、生产容器不可达；快照必须在生产容器里生成，
本地 macOS 环境没有 DTK/torch/lightop，输出不代表引擎行为）。

测试文件已按"快照缺失 → 逐条 `pytest.skip`；非规范环境（无 `/opt/dtk`）→ 整文件
`skip`"设计，因此**本目录为空不会让 CI/全量测试变红**。

恢复容器访问后需要补的步骤：

1. `OPS_CHAR_REGEN=1 python3 -m pytest Plugins/ops/tests/test_characterization.py -q`
   （在容器 `/workspace/tookit-skills` 里）；
2. `git diff --stat Plugins/ops/tests/fixtures/char_snapshots/` 逐条 review 后**单独 commit**
   （commit message 标注"P3-A 基线快照"，与任何重构 commit 分开）；
3. 复跑 `python3 -m pytest Plugins/ops/tests/test_characterization.py -q` 确认 0 failed；
4. 跑全量 `pytest Plugins/ops/tests Plugins/ops/hooks -q`。

> 禁止在非规范环境生成快照；禁止用"刷新快照"提交掩盖重构导致的输出变化。
