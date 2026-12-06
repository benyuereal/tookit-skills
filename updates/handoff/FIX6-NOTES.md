# FIX6 NOTES：persist 写回 agent 卡资产（contract e2e / e2e_adapter）

> 轨：FIX6（task-104）· 2026-12-06 · 容器 `node3 / qwen38-yuebin-dflash2`
> 分支：`wip/fix-persist-assets`（push 到 origin，**不推 main**）
> base：`origin/main@b6f61b7`（rebase 后）；fix commit `4559b2a`
> 约束：不改 attempt 目录 / 卡运行数据；不跑 GPU / 真臂；只改 persist + 相关测试。

## 0. 一句话

attempt-66「persist ok 但 0 写回」**不是 P3.4 拆包丢了 step**，而是 persist 的写回
白名单**从来就没有**卡根资产这一类：`contract.yaml`（e2e 门）与 `*_adapter.py`
（opcheck shim）不在 ledger / receipts / knowledge / base / overlay / 候选 / 冠军 /
brief / sediment 任何一步里。补一个 `_step_card_assets`（只认这两类、写前校验、
仓库更新拒绝覆盖、写后读回），**`written` 六类协议不变**，加 10 条回归测试。

## 1. 复现（attempt-66 同构夹具）

脚本：造「假仓库卡（旧 contract，无 e2e / 无 adapter）」+「attempt 副本（agent 改了
contract 加 `e2e:`、新增 `e2e_adapter.py`，mtime 更新）」+ 1 条账本记录，然后真调
`persist_attempt()` 读真文件。

修复前（= attempt-66 现象逐字复现）：

```
== persist ok: True
== written: {"ledger": 1, "receipts": 0, "knowledge": false, "base": false, "history": 0, "overlay": false}
== detail.card_assets: null
== 写回后 仓库卡 has e2e field: False
== 写回后 仓库卡 has e2e_adapter.py: False
== VERDICT: REPRO（资产丢失 = bug）
```

修复后：

```
== persist ok: True
== written: {"ledger": 1, "receipts": 0, "knowledge": false, "base": false, "history": 0, "overlay": false}
== detail.card_assets: {"status": "written", "wrote": ["contract.yaml", "e2e_adapter.py"], "skipped": [], "count": 2}
== 写回后 仓库卡 has e2e field: True
== 写回后 仓库卡 has e2e_adapter.py: True
== VERDICT: PASS（资产已写回）
```

**真实 attempt-66 副本上的 dry-run（只读 attempt；目标仓库用 /tmp 假仓库）**：
修复后 `persist_attempt(..., dry_run=True)` 对**真实 attempt-66** 给出
`card_assets: {"status": "would-write", "wrote": ["contract.yaml", "e2e_adapter.py"], "count": 2}`
（dry-run 后假仓库仍无 `e2e_adapter.py`、contract 仍不含 `e2e:` —— 不落盘）。
即：若当时跑的是修复后的 persist，这两个文件会被写回。

attempt-66 的真实证据（只读核对）：

- `attempt-66/skill/Plugins/ops/skills/op-moe-layer-l1/contract.yaml` 12:22:26 增加
  `e2e:` 门（`opcheck correctness --adapter e2e_adapter`）；`e2e_adapter.py` 12:19:22
  新增（2235 B / 1765 B）；agent 用它验过 champion：pub-2048 cos=0.9999945、
  pub-4096 cos=0.9999944 PASS。
- attempt-66 `meta.persist.cards["op-moe-layer-l1"]`：`ok=true`、`errors=[]`、
  `written` 全 0、`detail.sediment = no-op`（sediment 只认 `.md/.txt`，这两个文件
  天然不在白名单）。
- 仓库卡 `/workspace/tookit-skills/Plugins/ops/skills/op-moe-layer-l1/` 里这两个增量
  不存在（`git log --all -S "e2e_adapter"` 0 命中）→ 下一轮 `run --e2e` 又没命令，
  冠军永远停在 `ACCEPTED_NUMERICS_PENDING_E2E`。

## 2. 根因定位（证据排除「P3.4 拆包回归」假设）

| 检查 | 结果 |
|---|---|
| 拆包前 `persist.py`（`9111938~1`，2888 行）vs 拆包后包 | 顶层函数 **75 vs 75，一个不少**（复核 P3.4 交接） |
| 同一夹具 A/B：拆包前单文件 vs 当前包 | 两次报告与写回文件树**完全相同**，都没写这两类资产（都 `REPRO`） |
| `git log --all -S "e2e_adapter"` / `-S "contract.yaml" -- persist*` | **0 命中**：persist 历史上从未有过卡资产写回代码 |
| `_step_sediment` 白名单 | 只认 `.md/.txt` 文档（`SEDIMENT_DIRS=knowledge,kernels`）；`.yaml/.py` 明确排除 |
| 结论 | **不是拆包回归，是写回能力缺口**：12 个 step 覆盖的是「运行数据 + 知识 + 实现源码」，没有「卡契约 / adapter」 |

为什么之前没暴露：`contract.yaml::e2e` 与 adapter 是 `35654e6`（端到端转正通道）后
才成为「必须跨 attempt 存活的卡资产」；attempt-66 是第一次 agent 真的产出它们，
于是第一次撞上 persist 的缺口。

## 3. 修复

新增 `Plugins/ops/engine/persist/assets.py::_step_card_assets`，接入
`persist/attempt.py` 编排（sediment 之后）：

- **白名单（卡根，不递归）**：`contract.yaml`、`*_adapter.py`（`e2e_adapter.py` /
  `acc_adapter.py`；opcheck `--adapter <name>` 按模块名 import，必须在卡根）。
  其它 `.py` / `.yaml` / 脚本**不回写**：实现源码走冠军/B4 通道，临时探针/bench
  脚本不是卡资产。
- **写前校验**（与消费方同口径，坏文件宁可显式失败也不写进卡）：
  - `contract.yaml`：`yaml.safe_load` 成 dict 且有 `op`（`scripts/opcheck.py::load_card` 同口径）
  - `*_adapter.py`：`compile()` 通过
- **两阶段**：先全部校验、再统一落盘 → 一个坏文件导致**一个都不写**（不留半套）。
- **只写本轮新增/改动**：仓库没有 → 新增；内容一致 → no-op；仓库 mtime **严格更晚**
  → `skipped`「拒绝覆盖」。内容不同而 mtime 相同（同一毫秒落盘；overlay 上实测
  存在 1ms 粒度）时按 attempt 是改动方处理 —— 本 step 的存在理由就是「宁可写回也
  别静默沉没」；只有仓库那份确实更晚才判定为 staging 之后的人工修改。
- **写后立刻读回比对字节**，不一致 → `PersistError`（证据链不能断）。
- **`dry_run`** 只算不落盘；`status` 为 `written` / `would-write` / `no-op`。
- **不改写回协议**：`report["written"]` 仍是原六类键；卡资产结果在
  `detail.card_assets` + `skipped`。门面 docstring 的回写表补一行 + 一节说明。

## 4. 测试

| 项 | 命令 | 结果 |
|---|---|---|
| 新增回归 | `pytest Plugins/ops/tests/test_persist_card_assets.py -q`（连跑 6 次） | **10 passed ×6**（无 flake） |
| persist/回读全套 | `test_persist*.py test_sediment_persist.py test_persist_card_assets.py -q` | **75 passed**（原 65 + 新 10） |
| char 快照 | `pytest Plugins/ops/tests/test_characterization.py -q`（rebase 后 main） | persist 2 条（已按故意变更重生成）**pass**；6 红与基线逐条相同（4 条 `*__next_json` 是 main 上 W1 的 v2 块待统一 regen、2 条 `*__status_json` brief 行数既有偏差） |
| 全量 | `pytest -q --continue-on-collection-errors` | 见 §5 |

新增的 10 条用例（`test_persist_card_assets.py`）锁死：

1. 新增 `e2e_adapter.py` 写回且内容逐字节一致；
2. `contract.yaml` 的 `e2e:` 字段写回；
3. **回归主线**：attempt 前后 `e2e` 字段 + `e2e_adapter.py` 存在且一致（含 staging
   副本 no-op、本轮修改后写回、重复 persist 幂等）；
4. 仓库更新时拒绝覆盖（`skipped` 可见）；
5. 非白名单文件（临时 .py / .sh / 其它 .yaml / bench / kernels）不回写；
6. 坏 contract（YAML 不合法 / 缺 `op`）显式失败且仓库不动；
7. 坏 adapter（语法错）显式失败且不写；
8. 两阶段：一好一坏 → 好的也不写；
9. `dry_run` 零落盘；
10. `persist_attempt` 编排端到端：`detail.card_assets.wrote` 含两文件、`written`
    六类键不变、二次 persist 幂等。

过程中发现并修掉一个**测试夹具级 flake**：`test_invalid_contract_not_written` 第二次
写回时 attempt/repo 两文件落在**同一毫秒**，严格 `mtime >` 判据把它当「仓库更新」
跳过 → 偶发 `DID NOT RAISE`。据此把覆盖判据改成「仓库严格更晚才拒绝」（见 §3），
之后连跑 6 次全绿；该用例本身保留为这条边界判据的回归。

char 快照变更说明：`persist__dry_run.txt` / `persist__real_run.txt` 各 +6 行
（新增 `detail.card_assets: {status: no-op, wrote: [], ...}`），**无其它字节差异**；
用容器内 `OPS_CHAR_REGEN=1 pytest ... -k "persist__"` 重生成（`INT-CHAR-RULES.md`
要求的「故意变更」流程），diff 随 commit 附上。

## 5. 全量测试对账（100% 实测，容器内）

两轮对照（同一容器、同一时刻，`pytest -q --continue-on-collection-errors`）：

| 树 | commit | 结果 |
|---|---|---|
| 干净基线（pristine clone #1） | `main@5190cf6` | **12 failed / 2138 passed / 10 skipped**（1037.83s） |
| 本分支（修复前，含一条测试夹具 flake） | `5190cf6+fix` | 12 failed / 2148 passed / 10 skipped（1041.83s）；其中 1 条是本次修掉的 flake（之后连跑 6 次 10 passed），其余 11 条与基线同集合；基线另有 1 条 `test_p4c_blocked` 波动 |
| 干净基线（pristine clone #2，rebase 目标） | **`main@b6f61b7`** | **15 failed / 2231 passed / 10 skipped / 2 xfailed / 2 errors**（978.85s） |
| 本分支（rebase + flake 修复后，最终） | **`b6f61b7+4559b2a`** | **15 failed / 2241 passed / 10 skipped / 2 xfailed / 2 errors**（996.26s） |

最终对照：两棵树的**失败/报错集合逐条相同**（15 FAILED + 2 ERROR，见上：`test_baseline_ref`、
char `*__next_json`×4 + `*__status_json`×2、`test_code_map`（main 的 `purpose_policy.py`
/`design_metrics.py` 未登记）、`test_depth_rules`、`test_evidence`、`test_ingest_check`、
`test_purpose_exemption`、`test_scheduler_shadow`×2、`test_stage_registry`、
`test_design_consistency`/`test_evidence_producers` 两个 collection error）——
全部是 base 上既有、与 persist 无关。本分支 **0 新增红**，且多出的 **+10 passed**
正好是新加的 `test_persist_card_assets.py`（10 条）。

## 6. 未做 / 风险

- 未把卡资产纳入 `verify_readback` 的 expected（step 内已做写后读回；readback 协议不动）。
- persist 只保证 adapter **语法可 import**；它真能不能跑（torch/GPU/opcheck 契约）
  仍由 attempt 内 `run --e2e` 验证 —— 不能靠 persist 越权判分。
- 保守策略：仓库侧卡资产确实更晚（staging 后被人工改）→ `skipped` 拒绝覆盖。
- 未跑真臂/GPU（按任务约束）；attempt-66 目录只读，未改任何运行数据。

## 7. 提交

- 分支：`wip/fix-persist-assets`（base `b6f61b7`，已 push origin，**不推 main**）
- `4559b2a` fix(persist): 补 agent 卡资产写回（contract.yaml e2e / *_adapter.py）
  ——5 个改动 + 2 个新增（assets.py / test_persist_card_assets.py）+ char 快照 2 条
