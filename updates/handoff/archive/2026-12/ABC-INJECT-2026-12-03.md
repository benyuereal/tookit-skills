# A1–A5 + 工具注入：执行报告（2026-12-03 21:10）

> 业主授权自主执行的批。本文只写**实测数字**与**已做的决定**，不含方案讨论。
> 每 30 分钟一句话进度的最后一条在此。

## 一、A 目标：工作流状态（5 项全完成）

| # | 问题 | 修法 | 验证 |
|---|---|---|---|
| A1 | `loop.py:4681` shape 写成整个 dict | 改用 `_run_shape`（字符串档位名）| 184 条回填，`command` 的 `--shape` 交叉验证 **180/180 一致，0 不一致**（4 条多档无法单值判） |
| A2 | `nextstep.py:168` 写死 `event_isolated` | 调 `measure_mode.claimable`（唯一真源）| 146 条 `event_batched` 从「被静默排除」变为可 claim；可 claim 记录 12 → 20 |
| A3 | `impl-d` 污染 | 删 `impl-d.py`+`impl-d.json`+`_common.py` 三处；base 回退 `impl-a` | VARIANTS 确认无 impl-d；base=impl-a（140 条真实记录 / 2 条 ACCEPTED / 可运行）|
| A4 | brief 的 `registered` 只看 VARIANTS | 改为 `VARIANTS ∩ candidates` 双注册 | 编译通过（variants/ 已空）|
| A5 | 双账本 | 合并前算 count → 去重 → 写回 → 硬断言 | `184+0==184` PASS；`0+4==4` PASS；4 条全重复，无需合并 |

### A3 的额外发现（重要，超出原任务）

清 `impl-d` 时发现**污染面远大于单个变体**：

```
全部 10 条 ACCEPTED 记录的 impl 字段 = op-moe-layer-l1/bench/ab.py:_measure
这是 ab.py 内部的计时循环，不是算子实现；且全部 code=null。
```

尝试给 `champion_of` 加「impl 不能是 `bench/ab.py:_measure`」判据 →
**实测会拦掉全部 10 条 ACCEPTED，工作流退化为 direction（无冠军）** → 回滚。

**根治需改 `loop.py` 写入侧**（写 record 时填 `code.impl_sha256` + 真实 `impl` 路径），
超出本次授权，记录在 `runs/reconciliation-a3-cleanup.log`。

## 二、B 目标：工具调用（注入完成，效果部分达成）

### B1+B2：注入在环境层，不动 prompt

- 位置：`harness/arms/c.py` 的 `CLAUDE_MD` 模板（第 42 行起），`build_prompt` **未动**（仍 `return task_md`）
- 内容：18 个 MCP 工具的「情境 → 工具」对照表 + **硬判据**：
  > 「若你打算用 Bash + python 自写 probe 产数，先停：PMC 计数器与 rocprofv2 trace
  >  是引擎侧已校准的口径，自写脚本的数**不可 claim**」
- 注入段占 CLAUDE.md 的 28%（205 行里的第 57 行起）

**注入生效的实证**（探针）：
```
问模型「你上下文里有没有『你有 18 个专用工具（MCP）』那段？」
答：{"result":"有"}
```

### B3：单臂真跑对照（五个数）

| 指标 | 注入前 attempt-10 | 注入后 attempt-11 |
|---|---|---|
| **n_tool（MCP）** | **0** | **0** |
| 首引擎序号 | 7（19:53 实测）| **5** |
| 首 run 序号 | 19（19:53 实测）| **9** |
| 总调用 | 34（19:53 实测）| 36 |
| 交付 | pub-2048 0.1758 / pub-4096 0.2878 | pub-2048 0.1798 / pub-4096 0.2925 |
| status | ok | invalid:accuracy |

**注**：attempt-10 的五数取自 19:53 的实时采集（其 transcript 已被轮转，事后无法重算）。

### 三档判定（按业主「一次定性」要求）

| 档位 | 判定 | 证据 |
|---|---|---|
| 注册问题 | ❌ 否 | `tools/list` 返回 18 个，握手正常 |
| 暴露问题 | ❌ 否 | 探针：模型能**列出全部 18 个**工具名 |
| **提示问题** | ✅ **是** | 注入后 CLAUDE.md 在上下文里（探针答「有」），但 **n_tool 仍为 0** |

**结论：提示面已做尽。** 模型知道工具有哪些、知道什么时候该用（对照表 + 硬判据），
执行时仍选 Bash。

**唯一剩余的杠杆是强制手段**（hook 拦 Bash+python 自写 probe / 从 `--allowedTools`
移除 Bash），但那是**限制模型能力**，需业主拍板，本次未做。

## 三、验收口径（按业主约束）

**达标必须带 margin；`<0.5%` 一律记 inconclusive，不许记 ✅。**

| 臂 | shape | got | must | margin | 判定 |
|---|---|---|---|---|---|
| attempt-10 | pub-2048 | 0.1758 | 0.1824 | +3.62% | **PASS** |
| attempt-10 | pub-4096 | 0.2878 | 0.2880 | +0.07% | **INCONCLUSIVE** |
| attempt-11 | pub-2048 | 0.1798 | 0.1824 | +1.43% | **PASS** |
| attempt-11 | pub-4096 | 0.2925 | 0.2880 | −1.56% | **FAIL** |

**上一轮我报的「attempt-10 双达标」是错的** —— pub-4096 只有 0.07% margin，
按业主约束应记 **INCONCLUSIVE**。

## 四、改动清单

| 文件 | 行数 | 解锁了什么 |
|---|---|---|
| `engine/loop.py` | +6/−1（A1）| shape 字段回归字符串 schema |
| `engine/nextstep.py` | +562（A2 + ABC 死锁）| claimable 真源；3 个新死锁 fail-closed；首轮冠军口径 |
| `engine/decisions.py` | +38 | `FIRST_CHAMPION_DECISIONS` + `is_first_champion_decision()`（`is_accepted` 未动）|
| `scripts/brief.py` | +38/−11 | registered 双注册校验 |
| `scripts/mcp_toolbox_server.py` | 新增 490 行 | **18 个 MCP tools**（17 引擎工具 + toolbox_list）|
| `scripts/gen_code_map.py` + `docs/CODE_MAP.md` | +2 / 重生成 | 登记 mcp_toolbox_server |
| `harness/arms/c.py`（opbench）| +52 | CLAUDE.md 注入工具清单 + 硬判据 |
| `harness/launch.py`（opbench）| +95 | `_stage_mcp_config` + `--mcp-config` + `ALLOWED_TOOLS` 含 MCP + `ISOLATED_ROOT` 接 paths |
| `tests/test_nextstep.py` / `test_nextstep_12.py` | +25 | 夹具按 fail-closed 新语义更新 |
| `skills/op-moe-layer-l1/` | −590（删 impl-d）| 清污染 |

**净增约 700 行代码 + 净删 590 行污染文件。**

## 五、Commit

| commit | 内容 |
|---|---|
| `e7757e7` | A1-A5（shape/claimable/impl-d/brief/双账本）|
| `093724d` | 死锁 ABC + 首轮冠军口径 + 夹具更新 |

`pytest Plugins/ops/tests -q` → **1487 passed, 0 failed, 10 skipped**

## 六、今天踩过的三个 MCP 坑（都无报错，最难查）

| # | 坑 | 表现 | 诊断难度 |
|---|---|---|---|
| 1 | `.mcp.json` 644 root，臂用户读不到 | `EACCES` → status=error, wall=0.2s | 中 |
| 2 | `--mcp-config` 没传 | 无报错，工具不用 | 高 |
| 3 | **`--allowedTools` 白名单没加 MCP** | **完全静默** | **最高** |

第 3 个最坑：`.mcp.json` 对、`--mcp-config` 传了、server 也拉起来了 —— **但工具不可见，零报错**。

**正确做法（3 处缺一不可）**：
1. `scripts/mcp_toolbox_server.py` 定义 tools（`@mcp.tool()`）
2. `launch.py::_stage_mcp_config` 生成 `.mcp.json` + **chmod 644**
3. `launch.py::ALLOWED_TOOLS` 加 `"mcp__ops-toolbox__*"`

## 七、未解决（明确记录，不静默）

1. **n_tool 仍为 0** —— 提示面已做尽，需强制手段（要业主拍板）
2. **10 条 ACCEPTED 记录的 `impl` 都是计时循环** —— 需改 `loop.py` 写入侧
3. **attempt-11 `invalid:accuracy`** —— pub-4096 精度门未过，需查 acc_probe
4. **C 的 fail-closed 终点**：knowledge 当前最强 == 账本最好那条时停 `direction`，
   幂等不烧 GPU 但**不会自己前进**（要人补输入）
