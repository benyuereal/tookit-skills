# P1-C 交接：bench_std impl 路径 + 非 ACCEPTED 数字口径

- 任务：task-38（P1-C 轨，arm60 attempt-62 残留 ②③）
- 执行者：p1c
- 时间：2026-12-06 02:40–03:15 (+08:00)
- 仓库：`/workspace/tookit-skills`（1b41f71 / 22ca6b9 / 本 notes 提交）
- 环境：node3 · qwen38-yuebin-dflash2 · 验证时 GPU0 空闲（hy-smi HCU 0%），**未起真臂**

## 结论（先看这个）

1. **impl 路径根因**：交付物 `impl` 写的是**卡根相对**路径
   （`baselines/impl-hip-gemm1.py`），而 harness `enforce_accuracy` 按
   **attempt 根**（launch 传进来的 cwd）解析 → `impl 文件不存在` →
   `accuracy.ok=false`，整轮交付物判无效。
   修好后**真跑精度门已验证通过**：`{"ok": true, "cos": 0.999994, ...}`（§4）。
2. **非 ACCEPTED 数字根因**：`write_bench_std` 在判定**之前**写盘（"测到就留痕"），
   于是 REJECTED_ACCURACY 与脏分母 INCONCLUSIVE 的数字也会进
   `results/bench_std.json`。attempt-62 实际落盘的 `bench_std.json` 数字来自
   **REJECTED_NO_GAIN**（1.26456/2.26448 ms；arm60 报告里写的 0.2232/0.3837
   是 17:47 那版账本值，未写进该文件 —— 但机制上 17:47 若带 `--bench-std`
   就会写进去）。现在判定后自动撤下；全撤 → 交付物改名
   `bench_std.rejected.json`（审计保留、harness 不再读）。
3. **可起 attempt-63**：`accuracy.ok=true` 链路已通；若本轮仍没有 ACCEPTED
   记录，就不会留下可 claim 的 bench_std —— **这是有意的**，逼 agent 真拿到
   ACCEPTED 再交付。

## 1. 只读复现（attempt-62 副本；源目录未动）

证据（`/workspace/claude-session/runs/arm-C/moe-layer-l1-opt/attempt-62/`，只读）：

- `results/bench_std.json`：`impl = "baselines/impl-hip-gemm1.py:moe_layer  —  变体 …"`
  （**卡根相对**），数字 pub-2048 1.264558 / pub-4096 2.264477 ms。
- `meta.json`：`accuracy = {"ok": false, "why": "impl 文件不存在：baselines/impl-hip-gemm1.py"}`。
- `skill/Plugins/ops/skills/op-moe-layer-l1/runs/loop/20261205.jsonl` 尾 6 条：
  `INCONCLUSIVE`（17:26，脏分母 1.3424/2.2710）→ `REJECTED_NO_GAIN`（17:36，
  1.2646/2.2645）→ `REJECTED_ACCURACY`（17:47，0.2232/0.3837，max_abs=5.13 /
  cosine=0.783，agent 已回退）。
- 旧 `impl` 按 harness 语义落点 = `attempt-62/baselines/impl-hip-gemm1.py` → 不存在；
  旧引擎在同一张卡（cwd=卡目录）重算 impl 仍是 `baselines/impl-hip-gemm1.py:moe_layer`
  → 说明**只要从卡目录起跑，旧契约必然写坏**。

## 2. 修复

### 2.1 `Plugins/ops/engine/deliverable.py`

- `_harness_impl_base()`（新，L600）：harness 解析 `impl` 的基准目录。
  臂内 `REPO_ROOT` 无 `.git`（`_loader` 回落 `parents[3]`=`<attempt>/skill`）→
  基准 = `REPO_ROOT.parent` = **attempt 根**（与 launch 的 cwd 一致）；仓内 = cwd。
- `_verify_impl_contract()`（L859 起，L874 自证）：写相对路径前**自证**
  「绝对 → 直用；相对 → join(基准)」能落地；相对化不了退**绝对路径**；都不行
  → fail-closed。`impl_verified` 增加 `path_base`（`attempt_root|cwd|absolute`）
  供复测方追溯。
- `is_claimable_decision()`（L1132）：`ACCEPTED*` + `CALIBRATION_ONLY` 可 claim；
  `REJECTED_*` / `INCONCLUSIVE` / `ERROR` / `invalid:*` / 空 → 不可 claim（带人读原因）。
- `finalize_bench_std()`（L1174）：判定后按 `median_ms` **精确匹配**本轮账本记录
  （避开 `--bench-uuid-map` 造成的名字差异），非 claim 档从 `shapes[]` 撤下；
  · 全撤 → 文件改名 `bench_std.rejected.json`（harness 只认 `bench_std.json`，
    数字不再可 claim；audit 留 `detail.non_claimable`）；
  · 混档 → 只留可 claim 档，标 `claimable=false` + `detail.non_claimable`；
  · 对不上账的旧档（上一轮 `_keep_better` 保住的）原样保留；
  · **不改数值语义、不改 schema 键名**（只加说明字段）。

### 2.2 `Plugins/ops/engine/loop.py`

- `cmd_run` 判定循环之后（L5654–5688）：调用 `finalize_bench_std`，把本轮
  `_recs_by_tag` 的记录传进去；对账异常 → **fail-closed 撤下交付物**（宁可没有，
  也不交假账）。正常输出形如
  `[bench_std] ✗ pub-4096（0.383679 ms）判定 REJECTED_ACCURACY —— 数字不可 claim，已从交付物撤下…`
- ⚠️ **事故留痕**：共享工作树里 p1-e 用显式路径提交 `loop.py` 时，把本块
  **尚未提交**的 P1-C 改动一起带进了 **b406074**（内容正确、没有回退）。
  为让 P1-C 可归因，补归属说明并显式提交 **1b41f71**。
  **教训**：多 agent 共用工作树时，`git commit -- <路径>` 只限定路径、**不限定**
  路径内改动的来源；提交前要 `git diff <自己的路径>` 确认只有自己的改动。

### 2.3 `toolkit-opbench/harness/launch.py`

- **未改**（任务允许"如必须"）。harness 解析语义本来就是
  「绝对直用 / 相对 `join(cwd)`」，engine 按它写即可；改 harness 反而扩大风险
  （且与本任务 write scope 外的 task-1 重叠）。已跑 harness 相关测试 12 passed。

## 3. 测试

新增 `Plugins/ops/tests/test_bench_std_contract.py`（314 行 / 20 例，无 GPU）：

- impl 路径：臂布局（`attempt/skill/Plugins/.../<card>`，cwd=卡目录）→ 写
  `skill/Plugins/.../baselines/impl_arm.py`，用**复刻 harness 的解析段**断言可落地；
  仓外卡 → 绝对路径可解析；并断言旧写法在 attempt 根下不可解析（防回归）。
- 可 claim：`is_claimable_decision` 表驱动（5 可 / 6 不可）；
  REJECTED_ACCURACY → `bench_std.json` 消失 + audit 留证；
  REJECTED_NO_GAIN / INCONCLUSIVE 同样撤；全 ACCEPTED → 保留且数值/key 不变；
  混档 → 只留 ACCEPTED 档；对不上账的旧档原样保留；交付物不存在时安全返回。

实测结果：

```
cd /workspace/tookit-skills
pytest Plugins/ops/tests/test_bench_std_contract.py -q
→ 20 passed in 0.56s
pytest Plugins/ops/tests/test_loop.py test_engine_credibility.py test_workflow_chain.py \
       test_closed_loop.py test_bench_std_contract.py -q
→ 62 passed in 56.04s

cd /workspace/toolkit-opbench
pytest tests/test_accuracy_resolution.py tests/test_engine_evidence.py \
       tests/test_deliverable_provenance.py -q
→ 12 passed in 19.52s
```

## 4. attempt-62 副本 before/after（只读验证）

### ② impl 路径

| | impl 文本 | harness 按 cwd 解析 |
|---|---|---|
| before（真臂交付物 / 旧引擎重算） | `baselines/impl-hip-gemm1.py:moe_layer` | **不存在** → `accuracy.ok=false` |
| after（新引擎，cwd=卡目录） | `skill/Plugins/ops/skills/op-moe-layer-l1/baselines/impl-hip-gemm1.py:moe_layer`（`path_base=attempt_root`） | **存在** |

### ③ 可 claim（副本上按真实账本判定对账）

| 用例 | before | after |
|---|---|---|
| A. 真臂交付数字（来自 REJECTED_NO_GAIN） | bench_std.json 存在，2 档可 claim | **撤下** → `bench_std.rejected.json`（claimable=false） |
| B. REJECTED_ACCURACY 版 0.2232/0.3837 | 存在，2 档可 claim | **撤下**，原因="精度门判定实现输出错误…" |
| C. 同数字假设判 ACCEPTED（对照） | — | **保留**，`claimable=true`，2 档不变 |

### ④ harness 精度门真跑（关键，证明修好后 `accuracy.ok=true` 可达）

把副本 `bench_std.impl` 换成本次修复后的写法，在**解码副本**上真跑
`harness.launch.enforce_accuracy("C", cwd=/tmp/p1c-att62-acc, record=…)`
（`HIP_VISIBLE_DEVICES=0`，跑完即止，未写任何仓库/attempt 目录）：

```
accuracy: {"ok": true, "cos": 0.999994, "max_abs": 0.0009765625, "M": 2048,
           "impl": "skill/Plugins/ops/skills/op-moe-layer-l1/baselines/impl-hip-gemm1.py:moe_layer"}
status  : ok
```

修复前同一份副本是 `{"ok": false, "why": "impl 文件不存在：baselines/impl-hip-gemm1.py"}`。

## 5. 对 attempt-63 的影响 / 验收建议

- `accuracy.ok=true` 链路已通（§4④）。
- **行为变化（有意）**：非 ACCEPTED 的 run 不再留下可 claim 的
  `results/bench_std.json`；`run` 输出会打印撤下原因。想交付 → 先拿 `ACCEPTED*`。
- 混档（一档 ACCEPTED、一档被拒）：`shapes[]` 缺档 → harness
  `deliverable_schema` 判 `invalid:deliverable_schema`（**显式 invalid**，不是假 claim）。
  这是已知取舍：宁可显式 invalid，也不让错实现的数字可 claim。
- `CALIBRATION_ONLY` 例外保留（校准基线是真实数值、不声称收益）。
- 未做（明确列）：
  · 未校验「交付时 impl 文件 sha == `impl_verified.sha256`」——attempt-62 里 agent
    测后改过实现（sha 变了），但 harness 精度门会**复跑最终代码**，正确性有兜底；
    若后续要更严可在 finalize 加 sha 对账（需先讨论：改注释也会变 sha）。
  · 未改 harness（不需要）。
- attempt-63 验收仍建议：`accuracy.ok=true` + `bench_std` 数字与账本 ACCEPTED 记录
  一致 + 有可判定记录；性能目标（must_beat 0.15696 / 0.25984）仍靠 kernel 侧。

## 6. 复现/验证脚本

- 引擎补丁：`work/p1c/patch_engine.py`（本地）
- before / after / 精度门：`work/p1c/check_before.py`、`check_after.py`、`acc_check.py`（本地；
  容器内一次性产物在 `/tmp/p1c-att62`、`/tmp/p1c-att62-acc`）
- 源 attempt-62 目录只读，未修改；无残留进程/真臂。
