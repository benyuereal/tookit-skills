# P1-E 交接：静默 except 审计 + Gates 分层设计

> 日期：2026-12-06 · 轨：P1-E · 任务：task-40（低风险，只读审计优先）
> 结论：审计 74 处（engine+scripts 69 / hooks 5）、**13 处 B 类已加 stderr 警告**（4 commit）、回归护栏落地；gates 分层只出设计（14 门 → safety 4 / evidence 3 / stage 4 / 退役 3），**`ops_gate.py` 一行未改**。

## 1. 交付物

| 文件 | 内容 |
|---|---|
| `docs/design/SILENT-EXCEPT-AUDIT.md` | 74 条逐条审计（文件:行 / 函数 / 影响 / A-B-C-D 分类 / 处理），含复现脚本与冻结 marker |
| `docs/design/GATES-LAYERING.md` | 14 门清单 + safety/evidence/stage 映射 + M0-M4 迁移顺序 + 回滚/parity 方案（只设计） |
| `Plugins/ops/tests/test_silent_except_policy.py` | 静默 except 回归护栏（计数不涨 / 必须带 noqa / 文档 marker 自洽） |
| 本文件 | 交接与对其他轨的影响 |

## 2. 审计统计

- 口径：AST `ExceptHandler` 且 `type` 恰为 `Exception`、body 只有 `pass`/`continue`（无日志）。
- engine+scripts **69**（P0-E 报告 67：grep 快照 + 把 hooks 6 处混入口径，不可直接相减）；hooks **5**（约束内不改）。
- 分类：**A 0 / B 16 / C 10 / D 48**。
  - B 16：13 已修（stderr warn，不改控制流），3 未修（全在 P1-D scope：`perf_targets.py:563/1373`、`brief.py:342`）。
  - C 10：证据/验证/账本关键路径，改判据=改行为，本轮不动（清单见审计文档 §6）。
  - A 0：本次复核没有「删掉更安全」的多余防御，全部 catch 都对应真实可失败路径（诚实结论）。
- 修复后静默剩 **56 处**，全部带 `# noqa: BLE001`（其中 5 处是本轮补的意图标记）。

## 3. 修复批（4 个 commit，均已 push）

| commit | 内容 | 验证 |
|---|---|---|
| `b406074` | `loop.py` 6 处：`load_tolerance_json`、`_base_health`×2、`write_report`、`cmd_run`×2 | 34 passed |
| `f331443` | `nextstep._load_candidates`（空列表=引擎瞎）、`ctx.derive_phase` | 110 passed |
| `78ec6cd` | `escalation` 2 处（物理触顶/pool_reasons）+ `import sys` | 38 passed |
| `c2f0c5f` | `mcp_toolbox_server` 3 处证据链；另补 5 处 D 类 `# noqa`（opgate_checks/hygon-upstream-sync/scorecard×2/bw_calibrate） | 10 passed + 105 gate tests |

统一写法：`except Exception as e: print("[warn] <位置>: <缺什么>：%s: %s" % (type(e).__name__, e), file=sys.stderr)` —— 只加输出，返回值/控制流/退出码全不变。

## 4. 回归护栏怎么用

`Plugins/ops/tests/test_silent_except_policy.py`（5 个用例，秒级）：

- 静默数不得 > 文档 marker 的 `silent=56`；
- 每处静默必须带 `# noqa`；
- 静默 handler 里不许出现日志（防分类口径漂）；
- 文档 marker 必须自洽（`audited = silent + fixed`）且基线未被偷偷改大。

**新加宽异常的正确姿势**：收窄异常类型 > 写 stderr/warn > `# noqa: BLE001 — 理由`。若某个 P1 轨在 `engine/`/`scripts/` 新增 `except Exception: pass`，这条护栏会红——这是设计意图，不是 flake。

变异验证（`/tmp` 独立小仓，不碰真仓）：M1 新增无 noqa 静默 → 意图用例红；M2 偷偷调大 marker 基线 → 文档自洽用例红；M3 57 处均带 noqa（只涨计数）→ 计数用例红；复原 → 全绿（3 passed）。

## 5. 对其他 P1 轨的影响 / 交接

- **P1-D（`perf_targets.py` / `brief.py` / `stage_prompt.py`）**：B 类未修 3 处在你 scope 内，建议顺手加同样的 stderr warn；另注意 `engine/print` 与你的 logger 收敛方向——本轮 13 条 warn 用 `print(stderr)`，你迁 logger 时一并迁。若 `engine/constants.py` 新增静默 except，请按 §4 规范加 noqa，否则护栏红。
- **P1-C（`deliverable.py`）**：C 类未修 1 处 `deliverable.py:304`（反射取 runner 失败静默跳变体）留在你 scope 文件里，本轮只审计。
- **P1-A / P1-B（`pipeline/`）**：扫描口径是 `engine/`+`scripts/`，`pipeline/` 不在内，不受影响；若把 pipeline 纳入口径，请同步改审计文档 marker 与测试。
- **gates 分层（P2 入口）**：`docs/design/GATES-LAYERING.md` 的 M0 已完成（名单冻结/映射/回滚方案）；M1 起要改 `hooks/ops_gate.py`，属 P2，需先有决策黄金样例与 parity 脚本。hooks 5 处静默异常在 safety 迁移时一并处理。
- **attempt-63 真臂**：本轮未改任何门/runtime 行为，13 处 warn 只在"异常发生"时输出，正常路径零影响。

## 6. 剩余风险 / P2 backlog

1. C 类 10 处 fail-closed 改造（逐条配变异测试），尤其 `perf_evidence.isa_status`（旧 ISA 风险）与 `nextstep.preflight`（自检失败当通过）。
2. `OPS_DEBUG_STRICT=1`（P0-E 建议）未做：本轮固定 warn，未引入新环境矩阵。
3. hooks 5 处静默异常 + gates 分层 M1-M4。
4. engine 库层 print → logger 收敛时迁移这 13 条 warn。
5. 审计文档行号是 `dfbae18` 时点，修复后已漂 +2~+8；定位请用「文件+函数名」。

## 7. 复现

```bash
cd /workspace/tookit-skills
python3 -m pytest Plugins/ops/tests/test_silent_except_policy.py -q
grep -n "p1e-silent-except-baseline" docs/design/SILENT-EXCEPT-AUDIT.md
git log --oneline -5   # b406074 / f331443 / 78ec6cd / c2f0c5f
```
