# 门禁修复记录（FIX 系列）

> **合并自 8 份原始交接**：FIX6 / FIX7 / FIX8 / FIX9 / FIX10 / FIX13 / REPLAY-FIX14 / REPLAY-FIX15
> **性质**：门禁与引擎缺陷的「症状 → 根因 → 修法 → 验证数字」记录
> **最后更新**：2026-12-06　**基线**：main `1e4b10e7`

---

## 0. 总览

| 编号 | 缺陷 | 根因层 | 状态 | 关键验证数字 |
|---|---|---|---|---|
| FIX9 | `run --help 2>&1` 被当成 tag 拦截 | 门层解析 | ✅ | 21 新回归；related 202 passed；0 新红 |
| FIX7 | 冠军 e2e 转正死锁 | 门 + 引擎 + 自比三层 | ✅ | 修复前 2 problems → 修复后 0 |
| FIX6 | persist 不写回卡根资产 | persist 白名单 | ✅ | 同构夹具 REPRO→PASS；10 条回归 |
| FIX8 | 3 条跨分支「假红」 | 测试夹具 / 过时 | ✅ | 353 passed / 0 failed |
| FIX10 | GPU 争用时不快速拒绝 | 门层 | ✅ | 23 条离线测试 |
| FIX13 | 真臂测量窗口被后台测试抢占 | 跨仓协调 | ✅ | 标记 + 自动避让 |
| REPLAY-FIX14 | `RULE_*` 未单源、拒绝文案无 rule_id | 引擎层 | ✅ | 16 常量 + 18 个 `_reject` 调用点 |
| REPLAY-FIX15 | brief 首屏超长 / tilelang 无探针 | 引擎层 | ✅ | `_FASTSTART_MAX_LINES=60` |

> **共同模式**：多数缺陷不是「规则写错」，而是**同一语义在多处各写一遍**
> （门层 `opgate_checks.py` / 引擎层 `loop.py` / 自比层 `base.json`），改一处漏两处。

---

## 1. FIX9 · `run --help 2>&1` 被当成 tag

### 症状

`loop.py run --help 2>&1` 被 `gate.run_target` 拦下，报「强制 HIP 通道未完成」。
agent 在 attempt-66 的 thinking 里记「hook 连 `--help` 都拦」，随后放弃 `run` → 该轮 0 记录。

### 根因（文件:行）

`scripts/opgate_checks.py::_loop_run_tag()`（`ops_gate.py` 的 `gate.run_target` / 门 H 共用）：

```python
# 旧实现（行 149–171）
for i, tok in enumerate(toks):
    if os.path.basename(tok) not in LOOP_ENTRY_NAMES: continue
    j = i + 1
    while j < len(toks):
        if toks[j] in _CARD_FLAGS: j += 2; continue
        if toks[j] == "run":
            k = j + 1
            while k < len(toks):
                if toks[k] in _CARD_FLAGS: k += 2; continue
                if not toks[k].startswith("-"):   # ← 只按「非 - 开头」取
                    return toks[k]                 # ← 于是 2>&1 被当成 tag
```

token 流 `… run --help 2>&1`：`--help` 以 `-` 开头被跳过 → `2>&1` 被当成 tag →
拿 `2>&1` 去查卡 → `force_language: hip` 误判 → 拦下只读帮助。

### 修法

- tag 只取 `run` 后**第一个非选项 token**
- 且必须出现在任何 shell 分隔符/重定向之前（token 含 `<>|&;` 即参数列表结束）
- `--help` / `-h` 整条命令视为帮助，返回 `None`
- `-C/--card` 的值照旧跳过

### 验证

```
新增 21 条回归（解析 / N 门 / H 门三层）全绿
related 7 文件：202 passed
真 hook 进程 e2e 矩阵：
  run --help 2>&1            旧 rc=2（误拦） → 新 rc=0
  run impl-kpack 2>&1        仍 rc=2（非法 target 仍拒）
  run impl-hip-native 2>&1   rc=0
全量对账：base 2230 passed / 16 failed / 2 errors
          修后 2251 passed / 16 failed / 2 errors（+21 = 新回归）
          失败集合 diff 为空 ⇒ 0 新红
```

---

## 2. FIX7 · 冠军 e2e 转正死锁

### 症状

冠军 `impl-kpack` 判定为 `ACCEPTED_NUMERICS_PENDING_E2E`（微基准数对了、端到端未测）。
`loop.py next` 给出的唯一合法动作是：

```bash
loop.py -C <卡> run impl-kpack --report … --deliver … --e2e '<卡 contract.yaml 的 e2e 命令>'
```

但这条命令被 PreToolUse 的 `[gate.run_target]` 拒掉（attempt-66 transcript 12:23:49）：

```
- [gate.run_target] 强制 HIP 通道未完成：`run impl-kpack` 会被语言门拒（卡声明 force_language=hip）…
- [gate.run_target] 重测 champion `impl-kpack` 不产生新结论（换弱 base 也不行）。
```

→ 引擎的指令被门自己拒；冠军永久停在 PENDING_E2E，整轮 0 记录。

### 根因（三层，逐层复现）

| 层 | 位置 | 问题 |
|---|---|---|
| **门层** | `opgate_checks.py::run_target_problems` | 不看 `--e2e`，把转正当普通 `run <tag>` 判：`force_language: hip` 拒 triton 冠军；`tag == base.json::base` 拒重测 |
| **引擎层** | `loop.py::resolve_base::_champion_remeasure_problem` | 同一语义再实现一遍，即使门放行也会拒 |
| **自比层** | `baselines/base.json::base == impl-kpack` | `next` 的命令不带对照 base → 自己跟自己比 → `_self_compare_problem` 拒；即便放行也只判 INCONCLUSIVE（`--e2e` 只从 PENDING_E2E 转正）|

复现方法：把 `attempt-66/skill` 拷到 `/tmp`，用当前 main 的引擎跑 `loop.py next --json`，
拿到命令后检查 → 返回 **2 problems**，与 attempt-66 red 逐字一致。

### 修法

三层同时放行 `--e2e` 语义（转正不等同于普通 run）。

### 残留

`--e2e` 只从 PENDING_E2E 转正，不改变性能判定。

---

## 3. FIX6 · persist 不写回卡根资产

### 症状

attempt-66「persist ok 但 0 写回」：agent 在 attempt 里改了 `contract.yaml`（加 `e2e:`）、
新增 `e2e_adapter.py`，轮次结束后仓库卡里没有这两样。

### 根因

**不是 P3.4 拆包丢了 step**，而是 persist 的写回白名单**从来就没有「卡根资产」这一类**：
`contract.yaml` 与 `*_adapter.py` 不在 ledger / receipts / knowledge / base / overlay /
候选 / 冠军 / brief / sediment 任何一步里。

### 修法

新增 `_step_card_assets`：

- 只认 `contract.yaml` 与 `*_adapter.py` 两类
- 写前校验
- 仓库更新时拒绝覆盖
- 写后读回
- **`written` 六类协议不变**
- 加 10 条回归测试

### 验证（同构夹具）

```
造「假仓库卡（旧 contract，无 e2e / 无 adapter）」
  + 「attempt 副本（agent 改了 contract 加 e2e:、新增 e2e_adapter.py，mtime 更新）」
  + 1 条账本记录，真调 persist_attempt()

修复前：
  written: {"ledger":1,"receipts":0,"knowledge":false,"base":false,"history":0,"overlay":false}
  detail.card_assets: null
  写回后仓库卡 has e2e field: False
  VERDICT: REPRO（资产丢失 = bug）

修复后：
  detail.card_assets: {"status":"written","wrote":["contract.yaml","e2e_adapter.py"],"count":2}
  写回后仓库卡 has e2e field: True
  VERDICT: PASS
```

另对**真实 attempt-66 副本**做 `dry_run=True` 验证，同样 PASS。

---

## 4. FIX8 · 3 条跨分支「假红」

### 症状

base `a57da12` 上复跑，3 条「跨分支红」实际是 **2 条失败 + 1 条仅在工作树带 `runs/` 时红**
（同一条用例在干净 clone 绿、在活卡工作树红）。**三条全部是测试过时 / 夹具不 hermetic，
无生产代码回归。**

### 分类

| # | 用例 | 性质 | 原因 |
|---|---|---|---|
| 1 | `test_decision_table::test_tasks_injection_uses_p5a_contracts` | **夹具不 hermetic** | 活卡 `runs/` 派生 RECEIPTS + `ledger.total>0` ⇒ 剥掉实现证据后 `has_records=True` 而 `has_impl=False` ⇒ `state.records_without_impl` 状态矛盾 ⇒ Decision blocked、command 为空 |
| 2 | `test_v2_next_shadow::test_shadow_next_moe_key_rule_ids` | **测试过时** | W1 分支 base `ea3d60f` 早于 FIX4；旧断言的是 R1 P1-9 点名的 `executor.upstream.missing.<kind>` 双轨缺陷行为 |
| 3 | `test_stage_prompt_v2::test_prompt_mode_appends_v2_segment` | **测试过时** | W2 分支 base `5190cf6` 早于 FIX4；旧断言 `rule_id=` 依赖 executor 按 SPEC evidence 存在性的双轨校验 |

### 修法

更新 3 个测试文件，**未放宽断言**，新增「旧双轨命名不得回流」护栏与
「真 blocked 三层同一 rule_id」用例。

### 验证

本组 7 文件 **353 passed / 0 failed**。

---

## 5. FIX10 · GPU 争用快速拒测

### 症状

GPU 被占时仍起 bench，浪费 5–10 分钟后才失败（`preflight: 没有干净卡`）。

### 修法

`loop.py run` 在**量之前**先检查 GPU 窗口：

- 被判被占（HCU>20%，或上次 ab 前置检查 rc=2 的窗口标记）→ 立即返回 2
- 打印 `rule_id=gpu.busy` / `retry_hint`（含 `sleep` / `hy-smi` 复采命令）/ `retry_after_s`
- **不起 bench、不写账本、不计方向 refute**
- 安静窗口自动放行
- `next --json` / `status --json` 的 `blocked[]` 与 stage 任务卡同步显示 `gpu.busy` +「等 GPU 窗口」

### 验证（23 条离线测试，不碰 hy-smi/GPU）

- 阈值单源（20 ↔ caliber、10 ↔ `gpu_guard::MAX_UTIL`）
- 高 HCU 拒 / 低 HCU 放行 / 读不到 fail-open / 20% 边界 / env 覆盖 `retry_after_s`
- 标记往返、过期、preflight dirty 的 10%~20% 拒测、安静窗口自动放行并清标记
- `measure` 拒测：`repeat_measure` 0 次调用、无 `runs/loop/*.jsonl`、无 `_ab.json`、
  候选文件逐字节不变、标记落盘
- `cmd_run` 快速拒测后 `evaluate/finalize` 0 次调用（= 不计 refute 的结构证明）

### 证据链

`ATTEMPT-66-DIAGNOSIS.md` §1/§3-R4：12:30:09 `run impl-hip` 落在 12:30:47–12:34:07 的
自家并行 track 抢占窗口（W2 pytest 全量 / P3-A char / DELSTAGE pmc），12:30:44 ab.py
前置检查输出 `[preflight] 卡状态：✗ 没有干净卡（HCU0=100.0%）` → `A/B 失败(rc=2)，没有记录`。

---

## 6. FIX13 · 真臂 GPU 独占标记

### 修法

- 真臂起跑时写跨仓共读的独占标记 `/tmp/opbench-gpu-exclusive.json`，结束就删
- tookit 侧 `scripts/gpu_window.py` 统一回答「现在能不能跑 GPU」
- 后台测试（`scripts/run_unit_container.sh`）看到活跃标记自动 `-m "not gpu and not env"`
- **标记只护真臂测量窗口，不禁止别人用卡**：无标记 + HCU 空 = 任何人可用

### 证据

attempt-67 实测。

---

## 7. REPLAY-FIX14 · RULE 常量单源

### 背景

原 FIX14 的 A/B/C 三项需要**语义等价重建**（不是 cherry-pick）到合并后的单文件 `loop.py`。

### 改动

- 16 个 `RULE_*` 常量 + `_reject()`
- precheck 区 14 处拒绝文案全部带 `[gate.*]`（`_reject` 调用点 **18 个**）
- `design_metrics` 的 compare 标签修复
- 纯数字 attempt 解析 bug 修复
- 测试路径适配（`loop_run_gates.py` → `loop.py`）

---

## 8. REPLAY-FIX15 · brief 首屏与探针

### 为什么重做而不是 cherry-pick

新 main（`1af2b9a`）上只有两处还能直接取：

| 文件 | 原分支改动 | 新 main 状态 | 处理 |
|---|---|---|---|
| `engine/persist/brief.py` | e2e 门契约段 + `_FASTSTART_MAX_LINES=60` + `_trim_to_budget` | merge-base `d41882a` 之后**未变** | 直接 `git checkout` |
| `engine/escalation.py` | tilelang `find_spec` 探针 + `candidates.yaml` `(mtime_ns,size)` 缓存 | 同上**未变** | 直接 checkout（`py_compile` + `ast.parse` 通过，2215 行）|
| `engine/loop_views.py` | `cmd_next` 首屏上限 35 / `cmd_status` 段整块删上限 60 | 文件已并入 `engine/loop.py`（+7747 行），hunk 行号全部失效 | **逐段手工移植**（每步 `py_compile`）|

---

## 9. 遗留问题（跨文档共性）

| # | 问题 | 来源 | 建议 |
|---|---|---|---|
| 1 | `gate.perf_evidence.pmc` 的 `how_to_satisfy` 说「调用 MCP `pmc_counters` 会落盘 `runs/pmc/<ts>.json`」，但该工具**实测只返回 61 条计数器清单，不写文件** | `ATTEMPT-66-DIAGNOSIS` + attempt-69 报告 | 修 MCP 工具真落盘，或改文案指向 `scripts/pmc_tools.py` |
| 2 | 门层 `run_target_problems` 与引擎层 `resolve_base` 语义重复实现 | FIX7 | 抽单一实现 |
| 3 | `purpose=calibration` 豁免虽已收窄（P4-B），但 28 轮里冠军复测仍占 6 轮（22%）| 实测统计 | 复测不计轮次 |
