# FIX17：PMC 证据门死锁 —— 注册 `pmc_collect` 真采集工具

- 分支：`wip/fix17-pmc-tool`（base `main` = `e861f68`）
- 触发证据：attempt-69（agent 照 `how_to_satisfy` 做，`gate.perf_evidence.pmc` 永远不过）
- 验收：容器内完整套件 0 NEW；新增 `Plugins/ops/tests/test_fix17_pmc_tool.py`（22 条）

## 1. 死锁长什么样

| 环节 | 事实 |
|---|---|
| 门提示（改前） | `perf_evidence.py:107` `COLLECT_HINT["pmc"]`：「调用 MCP 工具 `pmc_counters`（真执行，会落盘 `runs/pmc/<ts>.json`，含 geometry / metrics / profiled_source_sha256）」 |
| 提示指向的工具 | `scripts/mcp_toolbox_server.py:356 pmc_counters()` —— 永远只传 `--list`，**无 `--card`、不 profiling、不落盘**，只回 61 条计数器名 |
| 真正能落盘的工具 | `scripts/pmc_tools.py::collect_pmc`（L542；CLI `collect --card … --device … --iters …`）→ 落 `runs/pmc/<ts>.json`（`status=collected`、`profiled_source_sha256`、`profiled_files`） |
| 它是否可见 | `git grep pmc_tools Plugins/ops/tools/registry.py` = **0 命中** → agent 不知道有这个工具 |
| 结果 | `gate.perf_evidence.pmc` 变成死锁：照提示做永远产不出证据，重试只烧预算 |

两个独立的缺口叠加：**真生产者没登记**（发现层）＋**提示指向了不落盘的工具**（指引层）。
只补其中一个都不够：补登记但提示还写 `pmc_counters`，agent 仍然会去调清单工具。

## 2. 改动

### 2.1 registry：新增 `pmc_collect`（真生产者）

`Plugins/ops/tools/registry.py`

```python
ToolSpec(
    id="pmc_collect",
    mcp_name="pmc_collect",
    stages=("profile", "verify"),
    collects="pmc", freshness="source_sha", cost="expensive",
    owner_gate="perf_evidence",
    collects_primary=True,          # runs/pmc/*.json 的唯一真生产者
    when="门要 PMC 证据，但我手里只有计数器清单（pmc_counters 只列列名、不落盘）"
         "—— 必须先真采一次",
    path="scripts/pmc_tools.py",
    cmd="python3 -I scripts/pmc_tools.py collect --card {card} "
        "--device {device} --iters 8",
    tool="hipprof --pmc（rocprof 降级）",
)
```

**关键设计：`collects_primary`。** `pmc` 这个 artifact kind 现在有两条工具：

| 工具 | 干什么 | 落盘 | `collects_primary` |
|---|---|---|---|
| `pmc_counters` | 列本卡有哪些计数器列名（XML 解析） | ❌ | `False` |
| `pmc_collect` | 真跑 hipprof/rocprof 采一次 | ✅ `runs/pmc/<ts>.json` | `True` |

旧 `artifact_tool(kind)` 按 `SPECS` 顺序取第一条 → 永远返回 `pmc_counters` →
「PMC 证据由谁产」这个问题的答案是错的。现在 `artifact_tool()` 优先取
`collects_primary`，于是答案唯一且正确。`registry.validate()` 加三条断言锁死：
`artifact_tool("pmc").id == "pmc_collect"`、`pmc_counters.collects_primary is False`、
`pmc_collect` 必须是 expensive 且声明 `path`。

toolbox 两个 stage 都登记（`has_candidate` 采集、`has_champion` 归因再采），
显示顺序 `pmc_counters`（先看列名）→ `pmc_collect`（再真采）。

`{device}` 占位符的渲染：`toolbox.render_device()` 把它换成 `OPS_GPU`（缺省 `0`），
`render_command()` 与 `detail()` 都过这一层。**留占位符等于命令复制即失败**
—— `{card}` 有模板说明会被替换，`{device}` 是新的可选参数，agent 只会原样执行。

### 2.2 MCP：`pmc_collect(card, device="", iters=8)`

`scripts/mcp_toolbox_server.py` 新增 handler（在 `pmc_counters` 之后）：

- 真转调 `python3 -I scripts/pmc_tools.py collect --card <abs> [--device N] --iters N`
  （timeout 1200s，profiler 会跑几十秒到几分钟）；
- 从输出里抠出落盘路径（人读行 `PMC 证据：<path>` / 异常文案 `证据=<path>`），
  再读那份 JSON 回**摘要**：`status` / `tool` / `kernel` / `profiled_source_sha256` /
  `geometry` / 6 个关键计数器值 / `metrics` 总数 / `next_step`；
- **不回全量**：一份真机 PMC 证据 40–120 KB（`csv_header` 206 列、`csv_metric_row`、
  `counters` 全表），整段进上下文等于让 agent 抓不到重点。摘要 < 3 KB（测试锁）。
- 失败时显式说「这不是已采集，别当过门依据」；`explicit-unavailable` 时正文里带
  `next_step`（装 DTK）。

文件头 `@_tool()` 的注册一致性断言（`_assert_registry_consistent`）自动覆盖新工具，
所以「服务端漏注册 / registry 多登记」在 import 时就崩，不是靠人肉核对。

### 2.3 提示：分清「采集」与「看清单」

`Plugins/ops/engine/perf_evidence.py::COLLECT_HINT["pmc"]`：

> 调用 MCP 工具 `pmc_collect(card, device=0)` —— **真采一次**，落盘
> `runs/pmc/<ts>.json`（含 geometry / metrics / profiled_source_sha256，门按它指纹判新鲜）；
> 只想看本卡有哪些计数器列名用 `pmc_counters`（**只列清单，不落盘**）

同步改的消费点（同一句话的其它副本，否则 agent 会读到互相矛盾的指引）：

| 文件 | 改动 |
|---|---|
| `Plugins/ops/engine/plan/blocked.py` | `gate.perf_evidence.pmc` 的 `how_to_satisfy` 指向 `pmc_collect`；父规则/`stage.s1_evidence`/诊断规则同改 |
| `Plugins/ops/pipeline/gates.py` | `stage.s1_evidence` 的 `_GATE_HOW` 与 s1 拒绝文案 |
| `Plugins/ops/pipeline/producers.py` | `ArtifactKind.PMC` 的真生产者改为 `pmc_collect`（`pmc_counters` 降为次要，landing 写「不落盘，无证据」） |

### 2.4 门：PMC 三态

`perf_evidence.pmc_status()` 从「只看最新一份新不新鲜」改成**三态**：

| state | 依据 | `ok` | rule_id | 满足方式 |
|---|---|---|---|---|
| `collected` | 存在 `status=collected` 且 `profiled_files` 指纹全对（老记录无 `status` 也按 collected 处理，向后兼容） | **True** | — | 免采集，门放行 |
| `stale` | 有 collected 但指纹对不上（源码改过） | False | `gate.perf_evidence.pmc` | 重采一次 |
| `unavailable` | 只有 `status=explicit_unavailable` 的记录 | False | **`gate.perf_evidence.pmc.unavailable`** | **装 DTK（hipprof）后重跑；不要反复重试采集** |
| `missing` | `runs/pmc/` 空 | False | `gate.perf_evidence.pmc` | 调 `pmc_collect` 采一次 |
| `collect_failed` 等 | 采过但没产出有效数据 | False | `gate.perf_evidence.pmc` | 看 `reason` 修采集 |

判定顺序：从新到旧找**能过门的 collected**（先看全部记录，不是只看最新一条 ——
「先不可用、后来装好采到了」要能放行）；没有则 stale（拒，重采）→ unavailable →
failed。三种失败态的 rule_id / hint 各不相同，`EVIDENCE_RULE_ID` 里
`"pmc.unavailable"` 有独立条目，`COLLECT_HINT_ENV` 放环境类文案。

**为什么必须拆出 `unavailable`**：这是 attempt-69 的撞墙方式。环境缺 DTK 时如果
文案仍是「去采一次」，agent 会无限重试一件环境不许可的事。现在它拿到的是
「装 DTK 后重跑 + 在此之前不要反复重试 + 把缺口写进报告」，且 rule_id 不同，
metrics/报告里能一眼分开「没采」与「采不了」。

新 rule_id 已登记进两个规则目录：`engine/plan/blocked.py::RULES`（next/status
的 `blocked[]` 五字段）与 `pipeline/rules.py` 的命名空间约定（`gate.*`）。

## 3. 测试

`Plugins/ops/tests/test_fix17_pmc_tool.py`（22 条，默认道 21 + integration 1）

| 组 | 用例 |
|---|---|
| registry（5） | `pmc_collect` 字段齐全/`when` 是 agent 口吻；`path` 真实存在、`cmd` 是 collect（不是 `--list`）且含 `--card/--device/--iters 8`；`artifact_tool("pmc")` 解析到 `pmc_collect`；`validate()` 通过（21 条）；两个 stage 都登记且 `pmc_counters` 在其前 |
| 命令渲染（1） | `render_command()` 后无 `{device}` 残留 |
| MCP（4） | 注册集合 == `registry.mcp_names()`（21）；handler 真转调 `pmc_tools.py collect`、签名默认值正确、不用 `--list`；摘要含路径/status/指纹/关键计数器且 < 3 KB、不含 `csv_header`/全量 counters；缺文件时给可读错误 |
| 提示（3） | `COLLECT_HINT["pmc"]` 指向 `pmc_collect` + 写明 `pmc_counters` 不落盘；`plan.blocked.RULES["gate.perf_evidence.pmc"]` 同口径；`gate.perf_evidence.pmc.unavailable` 存在且满足方式是「装 DTK / 不要反复重试」 |
| 门三态（8） | collected 新鲜 → 过；missing → 普通 pmc rule_id；unavailable → **独立 rule_id + DTK hint + 与 COLLECT_HINT 文案不同**；stale 指纹 → 拒且提示重采；`collect_failed` 不叫 unavailable；老记录无 `status` 仍算 collected；collected 胜过更早的 unavailable；unavailable 不遮蔽新鲜 collected |
| CLI（1，integration） | 真跑 `loop.py toolbox --all`：`pmc_collect` 在、`pmc_tools.py collect` 在、无 `{device}` 占位符 |

另更新 `tests/test_tool_registry.py` 的两处硬编码计数（20 → 21），语义断言不变。

## 4. 验收数字（容器内，`qwen38-yuebin-dflash2`）

- 基线（`e861f68`，改前）：`pytest -m "not __never__" -q` → **6 failed / 580 passed / 1 skipped**
  （既有红，与本轨无关：`test_characterization` 5 条快照
  `history_moe__next_json` / `op-flash-mla__next_json` / `op-flash-mla__status_json` /
  `op-flash-mla__status_plain` / `op-moe-layer-l1__next_json`，加上
  `test_gates::test_gate_s1_scenarios`。前 5 条是 P3 char 快照待重生成 / 状态机漂移，
  第 6 条是 pipeline gate 期望与实现不一致 —— 都不属于 FIX17）
- 改后：**6 failed / 602 passed / 1 skipped**（failed 集合与基线**逐条相同**，0 NEW；
  passed +22 = 本轨新增用例数）
- 新增文件单独跑：`test_fix17_pmc_tool.py` 22 passed（含 integration 1 条）
- 快照：只重生成**本轨改动导致的** 6 条（`*__toolbox_all.txt` ×3、`op-moe-layer-l1__status_plain`、
  `op-moe-layer-l1__status_json`、`history_moe__status_json`），diff 内容只有
  「20 条→21 条 / 新增 pmc_collect 段 / pmc 提示指向 pmc_collect」。
  **其余 5 条既有红快照故意不重生成** —— 那会把别人未审的状态漂移偷偷冻结。

## 5. 没做的事（诚实边界）

1. **没有真跑一次采集**（本轨不跑真臂）：`pmc_collect` 的 MCP 转调只做了「命令拼对 +
   摘要解析」的离线测试，真机 end-to-end（hipprof 真跑几十秒）留给下一次真臂。
   冒烟依据：`pmc_tools.py collect --help` 与 `probe --json` 都在容器内实测可用
   （`hipprof /opt/dtk/bin/hipprof available=true`）。
2. **CPU/无 GPU 环境下 `explicit-unavailable` 的三态有测、真机 unavailable 无测**：
   真机上 hipprof 存在，走不到 unavailable 分支；该分支由构造记录覆盖。
3. `harness/launch.py` 的 `enforce_accuracy` 等 harness 侧不动（与 FIX17 无关）。
4. 仍未解决：`pmc_counters` 与 `pmc_collect` 都挂在 `perf_evidence` 名下，
   `mcp_tool_owners.evidence_tools()` 因此会同时列出两者；这是有意保留（两者
   都是证据门相关工具），差别由 `collects_primary` 表达。
