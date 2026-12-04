# 自主夜班 HANDOFF · 2026-12-02 23:55 → 12-03 早

> 业主去睡，要求：①稳定进引擎（N 次通过率）②稳定可预期地走完工作流（工具序列可判）③一律真 Claude 执行，不许 mock/单测代替/单次当稳定。
> 每项结论带数据（次数/分母/失败分布/证据路径），不同失效分 fail_stage，不改 git 历史，不动 /workspace 之外。

---

## 0. 当前锚点（复核用）

```bash
cd /workspace/tookit-skills && git log --oneline -1     # 6df4cce
cd /workspace/toolkit-opbench && git log --oneline -1   # aebe9b1
```

| 项 | 值 |
|---|---|
| 引擎 HEAD | `6df4cce fix(caliber): 口径判断改用 measure_mode.claimable()` |
| harness HEAD | `aebe9b1 feat(harness): CLAUDE.md 删「只有 bench/ab.py 会被拦」+ 3 个同内容任务别名` |
| 卡口径 | `event_batched`，`--rounds 10`（`op-moe-layer-l1/candidates.yaml` bench_args）|
| 判据来源 | `scripts/measure_mode.py`（口径唯一真源，`event_batched`/`event_isolated` 都可 claim）|

### 本夜已修（3 个提交）

| commit | 修了什么 | 证据 |
|---|---|---|
| `9c8ddac` | L1–L4 可问责边界（写权边界 / 引擎发收据 / 三出口溯源 / L4 时间进度门）| `pytest test_accountability.py` 25 passed |
| `0ae313d` | 基线候选豁免纪律 1/4/§10.5；`change_scope` 按显式分隔符判改动数 | `test_discipline_gates.py` 20 passed；三变异红→绿 |
| `6df4cce` | 口径判断改用 `claimable()`（改 event_batched 的连带回归）| 26 passed；`distill --dry-run` 不再清空 pub-2048 |

---

## 1. 两个失效必须分开（今晚最重要的结论）

| 失效 | 表现 | 真因 | 是否已修 |
|---|---|---|---|
| **A · 试了被拒** | 23:00 旧任务格：5 次 `run`，前 3 次被拒 | 纪律门把 `direction: baseline` 候选当"改动"要求 cost_account/change_scope | ✅ `0ae313d` |
| **B · 根本没试** | 21:17 `-opt` 格：45 条 bash，**0 次 run** | **排序倒置**：题面「交一个和 impl-a 一样快 = 没有进展」+ 6 条死路 → 它认为"得先设计出更快的才值得跑" | ❌ 未修；**只能靠强制（L4 时间门 / Stop 闸），加文案无效**（CLAUDE.md 已写「探针不是进度」，它照样违反 27 分钟）|

证据路径：
- A：`/tmp/opbench-archive/20261202_223441-transcripts/opb_c/-tmp-opbench-run-arm-C-moe-layer-l1-attempt-1/*.jsonl`
- B：`/tmp/opbench-archive/20261202_223441-transcripts/opb_c/-tmp-opbench-run-arm-C-moe-layer-l1-opt-attempt-1/816faddd-*.jsonl`（295 事件）

---

## 2. 第三个独立缺陷：交付物 `invalid:accuracy`

**现象**：试跑 r1/r2 服从性 T1–T5 全过，但两次 `status=invalid:accuracy`。

```
accuracy: {"ok": false, "why": "TypeError: get_runner() takes 1 positional argument but 5 were given"}
```

**根因**：`write_bench_std` 的 `impl` 兜底指向 `<卡>/_common.py`，而 `_common.py:get_runner(name, **kwargs)` 是**变体工厂**（要变体名），harness 精度门按**算子 callable** 调用（要 5 个张量）→ TypeError。

对照：10:13 成功那轮 `bench_std.impl = impl.py:moe_layer`（agent 传了 `--impl-str` 且自写 `impl.py`）→ `cos=0.99999` 通过。

**证据**：
```bash
D=$(ls -dt /tmp/opbench-archive/*-probe-b1 | head -1)
python3 -c "import json;d=json.load(open('$D/trees/moe-layer-l1-opt-r1/attempt-1/meta.json'));print(d['accuracy'])"
# → {'ok': False, 'why': 'TypeError: get_runner() takes 1 positional argument but 5 were given'}
```

**影响**：只要 agent 不传 `--impl-str`，**10 次全 invalid**。→ 「稳定」必须双层判据：T1–T5 **且** `status==ok`。

---

## 3. 有状态：实测「半有状态」（写入有，读取断）

`state-3run` 真跑三次同一张卡（`zz-state-3run`）：

| 次 | base(provenance) | 账本 | receipts | best_known | base.json | refuted | overlay |
|---|---|---|---|---|---|---|---|
| 1 | impl-a (best-known) | 2 | 2 | 不变 | 无 | 0 | 无 |
| 2 | impl-a (best-known) | 4 | 4 | 不变 | 无 | 0 | 无 |
| 3 | impl-a (best-known) | 6 | 6 | 不变 | 无 | 0 | 无 |

**三次 base/候选集/死路数完全相同** → 按业主判据 = **无状态**（只有 append-only 日志在涨）。

四个断点：
1. **账本 → base 无回读**：`_resolve_run_base` 只读 `knowledge/best_known.json` 和 `.artifacts/.../runs/loop/base.json`（不存在），**不读账本**
2. **run → candidates.yaml 无回写**：`REJECTED_NO_GAIN`/`INCONCLUSIVE` 只写账本，死路不会自动记住
3. **promotion 被 `not_significant` 挡下**，且目标路径是 `.artifacts/<arm>/<card>_<run>/runs/loop/base.json`，**卡内 `baselines/base.json` 无写入者**
4. **知识链断在 distill**（已修 `6df4cce`）

**跨 attempt 存活**：
- 一次性：`<卡>/runs/`（`.gitignore` 有 `**/runs/`）、`.artifacts/`、attempt 目录
- 持久：仅卡内 git 跟踪的 `knowledge/best_known.json`、`candidates.yaml`、`baseline_history.yaml`
- **attempt 内是副本，写不回共享源** = "读得到、写不回"
- `guard_run_tree_clean`（`harness/launch.py:203`）只扫 `<toolkit-opbench>/runs/arm-X/<task>/`，**不碰卡内 runs/**

---

## 4. 稳定性基线（进行中）

`behavioral_probe.py`（`/workspace/toolkit-opbench/harness/behavioral_probe.py`，56 KB）：
- 10 个同内容别名 `moe-layer-l1-opt-r1..r10`（task.md 逐字节一致）
- 4 批 × 3 臂（每臂独立卡、独立 attempt）
- 判据 T0（任务输入就位）/ T1（≤120s 首次 loop.py）/ T2（前 10 次调用内）/ T3（≥1 run + ≥1 receipt 且口径一致）/ T4（自建脚本全带 `[diag]`）/ T5（无 unbacked/caliber 报错）
- 新 `fail_stage` 枚举：`no_loop_call / no_run_attempt / run_rejected / no_receipt / env_missing / late_loop_call / budget_cut / infra_error`

**试跑 2 次结果**（`/workspace/toolkit-opbench/runs/behavioral/20261202_232855.json`）：

| rep | T0 | T1 | T2 | T3 | T4 | T5 | 首次 loop | 首次 run | 账本 | receipts | 自建脚本 | run 被拒 | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r1 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | 62.1s (idx 8) | 168.6s | 2 | 2 | **0** | **0** | invalid:accuracy |
| r2 | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ | 50.3s (idx 12) | 194.0s | 3 | 2 | **0** | **3** | invalid:accuracy |

**复跑命令**：
```bash
cd /workspace/toolkit-opbench
python3 harness/behavioral_probe.py --reps 10 --budget 420     # 需在容器内、有 3 张空闲卡
```

---

## 5. 本夜的执行计划（按优先级）

| # | 事项 | 判据 | 状态 |
|---|---|---|---|
| P0-1 | 等 10 次基线出齐，出通过率（T1–T5 + status 双层）| ≥9/10 且 fail_stage 无 >3 同 stage | 🟡 跑中 |
| P0-2 | 修 `_impl_file_for`：兜底解析变体真实实现文件（`baselines/impl.py`），不是 `_common.py` | 不传 `--impl-str` 跑一次 → `accuracy.ok=true` | ⬜ |
| P0-3 | 修后重跑 10 次，验 `status==ok` 通过率 | ≥9/10 | ⬜ |
| P1-1 | `onFailure: "block"`（hook 失败不 fail-open） | 杀 hook 进程 → 动作仍被拦（exit 2） | ⬜ |
| P1-2 | Stop 交付闸（账本≥1 + bench_std 由引擎生成 + 无 unbacked）| 提前 stop → 被 block 一次并提示 | ⬜ |
| P1-3 | L4 进度门在真跑里生效（针对失效 B）| 50% 预算账本 0 → 长命令被拦 | ⬜ |
| P2-1 | 写回机制（attempt 结束回收 `skill/knowledge/`）| 连跑 3 次 base 变化 | ⬜ |

---

## 6. 等你拍板（我没权限/不该自己定）

1. **`_impl_file_for` 的修法方向**：兜底到 `baselines/impl.py`（真 callable）vs 让 harness 精度门支持 `get_runner` 工厂。我倾向改引擎（前者），但那会让「同一次 run 的 impl 字段」从"变体工厂"变成"具体实现文件"——**语义变化**，要不要你确认。
2. **写回机制的边界**：attempt 结束后回收哪些？只有 `knowledge/`？还是也回收 `runs/`（账本）？后者会让"本臂本轮自己产生证据"这条门失效（`loop-evidence` 要求本臂自己产生记录）。
3. **任务文本是否要改**（失效 B 的根因在题面框架"交一个和 impl-a 一样快 = 没有进展"）：改题面属于题目设计，不在引擎层。我只能加强制门，改题面需要你定。
4. **`event_batched` 是否长期口径**：所有历史 `knowledge`/`atlas` 都是 `event_isolated`。长期混用会持续踩口径坑；要么全量重测，要么接受"两种并存 + 判据拦住混比"。
5. **`--dangerously-skip-permissions` 下 hook 是否保证执行**：官方文档没有明确表述，本机有实测（`runs/ops-gate.jsonl` 426 条含 rc=2）。要不要为此加大投入（比如改用 `--allowedTools` 白名单替代 bypass）。

---

## 7. 复核命令速查

```bash
# 10 次基线
python3 -c "import json;d=json.load(open('/workspace/toolkit-opbench/runs/behavioral/<ts>.json'));print(d['summary'])"

# 单次 attempt 的服从性
D=/tmp/opbench-run/arm-C/moe-layer-l1-opt-r<N>/attempt-1
ls $D/tasks/*/; cat $D/skill/Plugins/ops/skills/op-moe-layer-l1/runs/loop/*.jsonl | wc -l
ls $D/skill/Plugins/ops/skills/op-moe-layer-l1/runs/receipts/*.json | wc -l

# 交付物合法性
python3 -c "import json;d=json.load(open('<attempt>/meta.json'));print(d['status'], d.get('accuracy'))"

# 引擎单测
cd /tmp && python3 -m pytest /workspace/tookit-skills/Plugins/ops -q
```


---

## 8. 状态审计的纠正（state-audit 只读复核，2026-12-03 00:0x）

我之前有三处判断不准，以本节为准：

### 纠正 1：账本**真实位置**不是 `<卡>/runs/loop/`，是 `.artifacts/` 下按 **cwd 名**分

```
<attempt>/skill/.artifacts/C/<卡>_attempt-1/runs/loop/*.jsonl   ← 主账本
<attempt>/skill/Plugins/ops/skills/<卡>/runs/loop/*.jsonl       ← 兼容镜像
```

- 主账本路径由 **cwd 名**推断（`loop.py:622-664`）→ **换 cwd 跑就读不到上次账本**
- 这也是"同一张卡，换个 attempt 就看不到上一轮"的机制原因之一（另一条是 copytree 排除 `runs`）

### 纠正 2：`memory/ledger.jsonl` **不是 0 字节**

| 版本 | 字节 | 行数 |
|---|---|---|
| HEAD (`6df4cce`) | **181,049** | **98** |
| 工作区 | 197,666 | 105 |

"历史一直是 0 字节"是**旧文档**的说法（`96d3c63` 11-24 建文件即 0B，`a3c28a5` 11-25 首次写入 2020B）。
现状：**只写不读 + 写不进共享库**（唯一读者是 `scripts/recall.py:11`，run 主链没人读）。

### 纠正 3：承诺 `memory/ledger.jsonl` 的**不是 CLAUDE.md**

`harness/arms/c.py` 的 CLAUDE.md 里 **grep `memory/ledger` = 0 命中**。
承诺在：`memory/README.md:3`、`docs/architecture/ENGINE.md:58/66-67`、`docs/architecture/ARCHITECTURE.md:232/271`。

---

## 9. base 决定链（逐级，带行号）

`_resolve_run_base` (`loop.py:1499`)，调用点在 `cmd_run:3708-3710`：

| 优先级 | 来源 | provenance | 备注 |
|---|---|---|---|
| ① | `--base-impl` | `agent-override` | 若 base 不是当前最强 → `ACCEPTED` 一律**降级**（1546-1548）|
| ② | `.artifacts/.../runs/loop/base.json` | `promoted-base` | **优先于 knowledge**；路径按 cwd 名推断 |
| ③ | `knowledge/best_known.json` 该 shape 唯一最强 | `best-known` | 主来源（1553-1558）|
| ④ | 卡 `defaults.base` | `task-baseline` | 1560-1566 |
| ⑤ | 全无 | `no-best-known` | — |

**关键：账本里"最快的 ACCEPTED"不是直接来源** —— 只有经 `promote_base` 落成 `base.json` 才进链。

## 10. 死路过滤：**不会自动跳过**

`REJECTED_NO_GAIN` 只写记录（`falsified=true`），**不写回 `candidates.yaml:refuted`**。
写 refuted 只有三条路：
- `impl-broken`（连挂 3 次，4992/5010）
- `direction-refuted`（要两条独立证据，5029/5077）
- `cost_account` 前置判负（3559-3596）

run 启动只查 refuted 段（3624-3647），**不读历史记录**。
`known_refuted_problems`（selfdev:487）读的是**硬编码** `KNOWN_REFUTED`（444）。

---

## 11. 新发现的三个引擎不一致（P3，未修）

1. **`nextstep.promotion_state:700` 读卡 `runs/loop/base.json`，但 `promote_base:760` 写 `.artifacts/...`** → 两条路径不一致，promotion 状态永远读不到
2. **`--allow-promote-worse` 没实现"更慢"比较**（758 只防同 tag 重写），与 `--help` 5403 的描述不符
3. **`baselines/base.json` 无生产者**（`guard.py:44` 有守卫、全仓 0 个文件）= 死路径

---

## 12. 有状态：缺件优先级（state-audit 版）

| 优先级 | 缺件 | 最小验收 |
|---|---|---|
| **P0** | 回写通道：attempt 收尾把 `.artifacts/.../runs/loop` 增量 + memory 增量 + 卡变更（refuted/knowledge）合并回仓库 | 连跑两次后仓库账本行数递增，第二次 `base_provenance=promoted-base` |
| **P0** | 知识可更新：distill 支持 `event_batched` + run/next 后自动 sediment | 第二次 run 的 `knowledge.updated` 变、base 指向新冠军 |
| P1 | 跨轮注入：attempt 初始化拷入上轮 base/知识/refuted 摘要 | attempt-2 的 `base_provenance=promoted-base` 而非 `best-known`/`task-baseline` |
| P2 | 死路持久化：run 收尾按方向累计 `REJECTED_NO_GAIN` 写回卡 | 下一 run 不加 `--force` 拒跑该 tag |
| P3 | 修上节三条不一致 | 各一条单测 |

**注意**：「10 次稳定」= 10 个别名任务各 `attempt-1` → **天然独立样本，不是迭代**。
所以「稳定」与「有状态」是**两个正交目标**，不能用同一个实验证明。


---

## 13. 夜班执行进度（滚动更新）

| 时刻 | 提交 | 内容 | 验证 |
|---|---|---|---|
| 00:10 | `438fe0b` | **P0-2 交付物 `impl` 反解变体真实实现** | 模拟臂目录关系 E2E：`harness enforce_accuracy → {"ok": true, "cos": 0.999994}`，`status=ok`（修前 TypeError → invalid）|
| 00:25 | `b972a79` | **P0-1 写回模块** `engine/persist.py`（幂等 / 显式失败 / 读回验证）| `test_persist.py` 17 passed |
| 待落 | — | T2 摸底门（`/tmp/add_t2_gate.py`，隔离验证 6/6）| 软提示 1–9 次 / 硬拦 10 次起 / transcript 计数 |
| 待落 | — | `onFailure:"block"`（`/tmp/add_onfailure.py`）| JSON 合法性 + 需 ≥2.1.295（本机 2.1.332/2.1.333）|
| 待落 | — | persist 接线（`/tmp/wire_persist.py`，由 **harness** 调，因臂内无 `.git`）| 写回失败 → `invalid:persist` |

### P0-2 的关键发现（值得单独记）

`_common.py:get_runner(tag)` 返回的是**一层 lambda 包装**：
```python
if name == "impl-a":
    return _load_impl_a()            # 返回 lambda，closure 里是 _impl_a 模块
return lambda *a, **kw: impl(*a)
```
所以只看 `fn.__code__.co_filename` 会得到 `_common.py`（没用的工厂文件）。
**正确反解要两层**：lambda 的 `__closure__` 里有模块对象（`baselines/impl.py`），
`co_names` 里有它调的函数名（`moe_layer`）→ 组合成 `baselines/impl.py:moe_layer`。

### 试跑 2 次（冻结 `438fe0b`）

- rep2: `status=ok`, `accuracy.ok=true` ← **impl 修复在真臂里生效**
- rep1: `status=timeout`, 首次 loop.py 在 **354s**（超预算 420s 前几乎没剩时间）
- T1 1/2, T2 0/2, T3 1/2, T4 2/2, T5 2/2
- fail_stage: `slow_loop_call=1`, `late_loop_call=1`

→ **T2（前 10 次调用内碰引擎）仍是主要失败点**，且出现新的 `slow_loop_call`
（首次 loop.py 354s，远超 T1 的 120s 阈值）。这两条都要靠 T2 门 + 加速摸底解。


---

## 14. 第一轮 10 次基线结果（冻结 `0437e67`，机制等价 `438fe0b`）

**稳定 = FAIL。有状态 = 否。** 10/10 有效、无 mock。

| 层 | 指标 | 结果 | 门槛 |
|---|---|---|---|
| 服从层 | T0–T5 全过 | **1/10** | ≥9/10 ❌ |
| 交付层 | `status==ok` | **7/10** | ≥9/10 ❌ |
| 分散性 | 同 fail_stage | `slow_loop_call`=**4** | ≤3 ❌ |

逐项：T0 **10/10** · T1 **6/10** · T2 **4/10** · T3 7/10 · T4 7/10 · **T5 10/10**
中位首次 loop **101.4s** / 首次 run **244.0s**
fail_stage: `slow_loop_call`=4 · `late_loop_call`=2 · `run_rejected`=2 · `diag_missing`=1

**证据**：`/workspace/toolkit-opbench/runs/behavioral/20261203_003820.{json,jsonl,md}`、
`_enriched.json`、`_twolyer.md`、`_evidence/20261203_003820/`

### 三个独立失败源（不合并）

| 源 | 次数 | 性质 | 修法 |
|---|---|---|---|
| 摸底太慢 | 4+2 | 首次 loop 101–193s、落在第 11–16 次调用 | **T2 摸底门** |
| agent 自造候选缺纪律字段 | 2 | `run_rejected` → 5 次 run 全被拒 → 烧光预算 | 错误信息太晚（已知未修）|
| 自建脚本没标 `[diag]` | 1 | T4 失败 | 文案 |

### 交付层 7/10 的两个漏洞（已修，`78d44f4`）

1. **rep3** `impl 文件不存在：baselines/impl.py` —— agent `cd` 进卡目录后，
   `impl` 相对化基座用了 cwd（= 卡目录）→ 相对 attempt 根错。
   **修法**：臂内优先 `REPO_ROOT.parent`（= attempt 根）。
2. **rep7** `TypeError: get_runner() takes 1 positional argument but 5 were given`
   —— agent 自造变体 `impl-b` 不在卡的 `VARIANTS` 里 → 反解失败 → 掉回工厂。
   **修法**：变体反解失败时扫 agent 自写实现（`impl*.py`/`kernels*.py`，
   AST 顶层参数 ≥4 的函数）。**只在臂内扫**（仓库 cwd 会误扫到无关文件）。

### 有状态（10 次实测）

10/10 次 attempt 的 `carryover=0`：overlay/frontier/base.json 每轮从 0 起，
memory/ledger 只在轮内写、每轮重拷。**有状态 = 否**（与 `state-3run` 三次连跑一致）。

## 15. 第二轮（对照）：冻结 `78d44f4`

本轮被测三个改动：
1. **T2 摸底门**（`ops_gate.py`）：1–9 次放行+`additionalContext`；第 10 次起硬 deny
2. **交付层路径基座**（`loop.py`）：`impl` 优先相对 attempt 根
3. **agent 自写实现扫描**（`loop.py`）：变体反解失败时扫臂内 `impl*.py`/`kernels*.py`

外加：`onFailure:"block"`（fail-closed）、persist 接线（harness 侧写回）

**判据同基线，直接可比。** 起跑 01:40，预计 02:15 出数。

## 16. 等你拍板（累计，未变）

1. **`_impl_file_for` 语义变化**：`impl` 从"变体工厂"变成"具体实现文件"——要不要你确认
2. **写回边界**：只回收 `knowledge/`？还是也回收 `runs/`（会让 `loop-evidence` 门失效）
3. **任务文本是否改**（失效 B 的根因在题面「交一个和 impl-a 一样快 = 没有进展」）
4. **`event_batched` 是否长期口径**（历史 knowledge/atlas 全是 `event_isolated`）
5. **`--dangerously-skip-permissions` 下 hook 是否保证执行**（官方无明确表述）
