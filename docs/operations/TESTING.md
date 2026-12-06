# TESTING · 测试在哪跑、按什么顺序跑

> **一句话：单元测试在容器里先跑，E2E 最后跑，真臂另开 GPU 窗口。**
>
> 三层**不并跑**：真臂要独占 GPU 才能量准；E2E 会调 `loop.py` 起子进程；
> 单元测试是全量里最便宜的一层。顺序错了，要么数字脏，要么时间白花。

配套文档：[`docs/judgment/TESTING.md`](../judgment/TESTING.md) 讲「测试分 L0–L3
哪一层」；本文讲**实际操作**——在哪跑、什么顺序、怎么排查。

---

## 1. 三层总览

| 层 | 跑什么 | 在哪跑 | 什么时候跑 | 命令 | 2026-12-06 基线（容器 main `41ca65b`） |
|---|---|---|---|---|---|
| **① 单元测试**（先） | `Plugins/ops/tests/` + `Plugins/ops/hooks/test_*.py` + 根 `tests/` | **容器内** | 每次改动 / push 前 | `bash scripts/run_unit_container.sh --fast`（快速道）<br>`bash scripts/run_unit_container.sh`（全量） | 快速道 collected **1545**（另 deselect 95）；全量基线见 §3.4 |
| **② E2E**（后） | `tests/e2e/`：四条命令链路、状态流、交付物链 | **容器内** | 单元全绿之后、交付/合并之前 | `bash scripts/run_unit_container.sh --e2e` | **26 passed / 0 failed / 89.22s**（无 GPU） |
| **③ 真臂**（单独窗口） | `toolkit-opbench` 的 harness 三臂跑批（真 Claude + 真 GPU） | 节点 GPU 的**独立窗口** | 测试全绿后，且 GPU 空闲 | 见 [`OPBENCH-USAGE.md`](OPBENCH-USAGE.md) | 一次约 30–60 分钟（预算而定） |

**顺序不可交换**：

1. **单元先跑**：它是全量里最便宜的一层，几秒到十几分钟就能发现「引擎/测试被改坏」。
   带着红单元去跑 E2E，E2E 失败到底是真问题还是被单元里的环境红带偏，说不清。
2. **E2E 最后跑**：E2E 更慢（约 1.5 分钟）且跨命令，是「单元都对了，串起来还对不对」。
3. **真臂单独窗口**：真臂要**独占 GPU**；GPU 被其它进程抢 → HCU 抖动 → 测出来的
   数不可比、甚至跑挂。所以真臂不和测试/别人并跑（判据见 §5）。

---

## 2. 为什么所有测试都必须在容器里跑

- **依赖只在容器里**：`/opt/dtk`、`/opt/dtk/lib/python3.10`、PyYAML、torch/hip、
  `hy-smi`、rocprof 等，宿主 node3 上没有；测试会收集失败或跑出假绿。
- **路径是约定死的**：引擎/脚本大量按仓库相对路径与 `/opt/dtk` 绝对路径找输入；
  容器内仓库固定在 `/workspace`（本文以 `/workspace/c4` 为例）。
- **容器名固定**：`qwen38-yuebin-dflash2`。

所以 `scripts/run_unit_container.sh` 默认**自动进容器**：本机有 docker 就
`docker exec`；只有 ssh 时走 `ssh root@10.20.100.15 → docker exec`；在容器里
执行时（`/.dockerenv` 存在）直接本地跑。**不需要你记 docker/ssh 参数。**

---

## 3. ① 单元测试（先跑）

### 3.1 命令

```bash
# 快速道：-m "not slow and not env"（本地迭代默认用这个）
bash scripts/run_unit_container.sh --fast

# 全量：不加 marker 过滤（push/合并前跑）
bash scripts/run_unit_container.sh

# 只跑指定文件/目录（走同样进容器逻辑；不再自动排除 tests/e2e）
bash scripts/run_unit_container.sh --paths Plugins/ops/tests/test_loop.py
bash scripts/run_unit_container.sh --paths Plugins/ops/tests Plugins/ops/hooks

# 宿主上只看命令不跑
bash scripts/run_unit_container.sh --fast --dry-run
```

等价的手工命令（排查用，前提是**已经在容器内**）：

```bash
cd /workspace/c4
python3 -m pytest Plugins/ops/tests Plugins/ops/hooks tests --ignore=tests/e2e -q \
    -m "not slow and not env"
```

### 3.2 输出长什么样（失败时退出码非 0）

```
==============================================================
collected : 1545            ← 本次选择到的用例数（另有 deselected 会标出）
passed    : 1527
failed    : 9
skipped   : 9
duration  : 179.21s
failed 列表（≤10）：
  - Plugins.ops.tests.test_baseline_ref.TestBaselineRef::test_cases_matrix
  - ...
STATUS=FAIL rc=1 log=/tmp/c4-test-artifacts/unit-fast-20261206-110603/pytest.log
junit=/tmp/c4-test-artifacts/unit-fast-20261206-110603/junit.xml
```

（上面是 2026-12-06 容器 main `41ca65b` 的快速道实测；9 条失败是**既有红**，
见 §3.4。数字会随并发负载波动，`STATUS` 才是结论。）

- `collected` 来自独立的一次 `--collect-only`（要更快的近似可加 `--no-collect`）；
- `passed/failed/skipped/duration` 来自 JUnit XML（结构化，不受 `-q` 输出格式影响）；
- `STATUS=COLLECT_FAILED` 表示**收集就挂了**（import 错/路径错），此时不会白跑一遍测试；
- 退出码：`0` 全绿；`1` 有失败；`2` 参数/收集/环境错误；其余透传 pytest。

### 3.3 `--fast` 与 `--full` 的区别

| | `--fast` | `--full` |
|---|---|---|
| marker | `-m "not slow and not env"` | 不过滤 |
| 用途 | 本地每次改动、pre-push 前 | 合并/发版前 |
| 2026-12-06 收集数 | **1545**（另 95 deselected） | 见 §3.4 |
| 说明 | `slow`=单文件 >10s 的重型用例；`env`=依赖 GPU/PMC/DTK/网络/跨仓库 | 隔离的 env 用例也会跑，只是被标了 marker |

### 3.4 基线数字（容器 main `41ca65b`，2026-12-06）

- **E2E**：`tests/e2e` **26 passed / 0 failed / 89.22s**（无 GPU；gpu 用例 1 条被 deselect）。
- **单元快速道**（`--fast`）：collected **1545** / deselect 95，
  **1527 passed / 9 failed / 9 skipped / 179.21s**（容器并发负载下）。
- **全量单元**（`--full`，不加 marker 过滤）：**collected 1640 / 1623 passed /
  8 failed / 9 skipped / 762.12s（12:42）**；比快速道多 95 条 `slow`/`env` 用例
  （这些重型用例占了大半耗时）。**合并/发版前必须看它的 `STATUS`**。

**main 上既有红（与本轨改动无关）**：2026-12-06 在**干净 main clone** 上复跑确认，
下列 9 条在 `41ca65b` 就存在（`git clone --branch main` 后直接跑，未合任何本轨改动）。
快速道见的 9 条里，`test_gate_s1_scenarios` 在**全量**跑里会过（快/全量都是同一份
代码 → 该用例对执行顺序敏感，属 flaky，记在这里而不是当成本轨引入）：

```
Plugins/ops/tests/test_baseline_ref.py::TestBaselineRef::test_cases_matrix
Plugins/ops/tests/test_card_index.py::TestReferencePathsExist::test_repo_paths_in_reference_section_exist
Plugins/ops/tests/test_depth_rules.py::TestDepthRules::test_cases_matrix
Plugins/ops/tests/test_evidence.py::TestEvidence::test_cases_matrix
Plugins/ops/tests/test_ingest_check.py::TestSchemaContract::test_cases_matrix
Plugins/ops/tests/test_scheduler_shadow.py::test_scheduler_task_type_matches_decided_stage
Plugins/ops/tests/test_scheduler_shadow.py::test_s1_caliber_conflict_falls_back_to_s0
Plugins/ops/tests/test_stage_registry.py::test_gate_s0_scenarios
Plugins/ops/tests/test_stage_registry.py::test_gate_s1_scenarios
```

它们由并行清理轨（C1/C2/C3）与引擎修复轨清零；**不要**为了「变绿」删掉它们 ——
先确认是「测试过期」还是「真 bug」，再按 §3.5 的归属处理。

> 数字会随容器并发负载变化（多轨同时跑 pytest 时会慢 2–3 倍），
> **结论只看 passed/failed，不看耗时绝对值**。

### 3.5 新增单元测试放哪

- 引擎纯函数/契约/门禁 → `Plugins/ops/tests/test_<模块>.py`；
- Hook 协议/装配 → `Plugins/ops/hooks/test_*.py`；
- 跨模块契约/注册表一致性 → 根 `tests/`；
- **不要**把「串起来的端到端」写进单元层 → 放 `tests/e2e/`。

---

## 4. ② E2E（最后跑）

### 4.1 命令

```bash
# 默认排除 gpu marker（无 GPU 也能全绿）
bash scripts/run_unit_container.sh --e2e

# 显式包含真卡冒烟（只在干净 GPU 窗口；见 §4.4）
bash scripts/run_unit_container.sh --e2e --gpu

# 直接 pytest（同样要在容器内）
python3 -m pytest tests/e2e -q
```

### 4.2 用例集（26 条）

| 用例集 | 文件 | 覆盖 |
|---|---|---|
| E2E-1 pipeline | `test_e2e_pipeline.py` | 临时卡上 `status --json` / `next --json` / `queue` / `toolbox --all` rc=0；三条 `--json` 的 schema；toolbox 里注册的脚本路径真实存在；只读命令不写账本 |
| E2E-2 状态流 | `test_e2e_state_flow.py` | 逐级加产物：card→analyze→direction→implement→ab_test 的路由；`next` 的 rc 信号；blocked_by/need/manual_steps 可解释 |
| E2E-3 交付物 | `test_e2e_deliverable.py` | mock ab/acc 走通 `write_bench_std → 精度门 → is_claimable → finalize_bench_std`；impl 契约/迭代下限 fail-closed |
| E2E-4 真卡冒烟 | `test_e2e_gpu.py` | 复制真实卡到 tmp 跑一次 `loop.py run`（**gpu marker，默认不跑**） |

### 4.3 三条纪律（改 E2E 必须遵守）

1. **只碰临时卡**：卡在 `tmp_path` 现造/复制（排除 `runs`、`results`、`.artifacts`）；
   **绝不**改仓库真实卡、`runs/` 账本、`memory/ledger.jsonl`。
2. **默认无 GPU**：E2E-1/2/3 不 import torch、不跑 `loop.py run`；只有
   `test_e2e_gpu.py` 打 `@pytest.mark.gpu`，无卡时**声明式 skip**（不假装通过）。
3. **断言契约而非实现细节**：JSON 字段/类型、rc 语义、命令可执行、路径存在。

### 4.4 GPU 用例的三重门（缺一不跑）

1. `scripts/run_unit_container.sh --e2e` 默认 `-m "not gpu"`，只有 `--gpu` 才收集；
2. 环境变量 `OPS_E2E_GPU=1`（防普通全量跑顺手占卡）；
3. `hy-smi` 显示目标卡 HCU < 20%（**脏窗口的数不能进结论**，判据同
   `scripts/bench_abba.sh`）；读不到 GPU/窗口不干净 → skip。

真臂窗口期**不要**跑 E2E-4：它要占一张卡，会和真臂抢。

---

## 5. ③ 真臂（单独 GPU 窗口）

真臂不是 pytest：`toolkit-opbench` 的 `harness.launch` 会起真 Claude 会话 + 真
kernel 编译/测量，单臂预算 30–60 分钟、消耗 API token 与 GPU 墙钟。

**为什么必须单独窗口**

- 真臂量的是 `bench_std` 口径的数：GPU 被别的进程占用 → HCU 抖动 → 同一实现
  两次测出来差几倍，判定（ACCEPTED/REJECTED）失去意义；
- 真臂里的 agent 会跑 `loop.py run` → 卡内 `ab.py` 前置检查在 HCU ≥ 20% 会**拒测**
  （`bench_abba.sh` 同款判据），白烧预算；
- 测试若也在跑 `loop.py run`（E2E-4），会和真臂抢同一张卡。

**窗口检查清单（FIX13 起由工具统一回答，别再手敲 `ps`+`hy-smi`）**

```bash
# 一条命令判定「现在能不能跑 GPU」（rc=0 可用 / rc=3 被占；--json 给脚本）
python3 -I scripts/gpu_window.py --status
# 被占就等安静窗口（默认 600s 超时，退出码仍按 0/3）
python3 -I scripts/gpu_window.py --wait --timeout 900

# 我要占一段跑长测量（写标记 → 跑命令/睡 N 秒 → 结束自动释放）
python3 -I scripts/gpu_window.py --hold --seconds 300 --task <task> --arm C
```

判据（业主 2026-12-06 明确指令）：**没有活跃独占标记 + 没有真臂进程 +
`hy-smi` 连续 2 次 HCU < 10%** = 可用窗口，**任何人可以直接跑 GPU**。
独占标记只护「真臂正在测量」这一段，不是禁止别人用卡（细节见
[`GPU-WINDOW.md`](GPU-WINDOW.md)）。

真臂起跑时 `toolkit-opbench/harness/launch.py` 会自己写
`/tmp/opbench-gpu-exclusive.json`，跑完删；**它被占时 `scripts/run_unit_container.sh`
会自动加 `-m "not gpu and not env"`**（连 `--gpu` / `--e2e --gpu` 也会降级），
所以「真臂期间别跑 GPU 用例」这条纪律现在是机器执行的，不靠人记。

跑批命令、预算参数与结果目录见 [`OPBENCH-USAGE.md`](OPBENCH-USAGE.md)。

---

## 6. 失败排查表（症状 → 原因 → 处理）

| 症状 | 原因 | 处理 |
|---|---|---|
| `✗ 容器里找不到 python3` / `docker: not found` | 宿主既没有容器也没有 ssh 可达性；或手工把脚本拷到宿主直接跑 | 检查 `docker ps`/`ssh root@10.20.100.15`；本机没 docker 时脚本会自动走 ssh；**不要**在宿主直接 `pytest` |
| 收集错误 `ModuleNotFoundError: No module named ...` | 没在容器里 / 不在仓库根 / `--paths` 写错 | 确认 `repo=/workspace/c4`；`--paths` 用仓库相对路径；`STATUS=COLLECT_FAILED` 时先看 `collect.log` |
| `collected : 0` / `no tests ran`（rc=5） | 路径或 `-m` 过滤把用例全排掉（如 `--paths tests/e2e --fast` 但 E2E 无 slow 标记不成立；或 markdown 拼错） | 去掉 `-m` 重试；核对 `deselected` 数 |
| `queue --json` 报 `TypeError: Object of type date is not JSON serializable`（rc=1） | **已知缺陷**（2026-12-06 复现）：真实卡 `candidates.yaml` 里 YAML 日期被解析成 `date` 对象，`_queue_json` 未序列化 | E2E 用合成夹具卡规避；真实卡改用 `queue`（人读）先绕开；修复排进引擎轨（不是测试问题） |
| `next --json` rc=1 但 JSON 正常 | **不是错误**：`next` 的退出码是路由信号——`action` 不在 `run/baseline/implement/explore` 时返回 1（见 `loop_views.py::cmd_next`） | 看 `task_type`/`blocked_by` 判断，不要按 rc 判失败 |
| 测试后仓库真实卡多出目录/记录 | 违反了「只跑临时卡」纪律 | 测试必须用 `tmp_path` 造卡；`memory/ledger.jsonl` 只在「卡在仓库内」时才会被写（引擎已有闸），但仍不许改真实卡 |
| `iters < 50` 拒绝写交付物 | 迭代下限门：少于 50 iters 的数不可比，引擎 fail-closed | 用 `--rounds`/`--iters` 提到 ≥50 再写 `bench_std` |
| E2E 的 `gpu` 用例 skipped | 预期行为：`OPS_E2E_GPU` 未设 / 没有 `hy-smi` / HCU≥20% | 要跑就等到干净窗口并 `OPS_E2E_GPU=1`；否则 skip 是正常态 |
| `STATUS=FAIL` 但失败的都是 `env`/`slow` 标记用例 | 环境红（缺 GPU/PMC/网络/跨仓库装配） | 先用 `--fast` 看是否新引入；确认与 clean main 基线一致；红名单由工作流清理，不要「为绿而删」 |
| 全量跑很久 / 进程被 killed | 多人多轨同时跑 pytest 抢 CPU/内存；或宿主 OOM | 错峰跑；用 `setsid` 后台跑并轮询日志；不要并跑两份全量 |
| 单文件很慢但 `--fast` 很快 | 该文件用例被 `slow` 标记 | 正常：`slow` 只在 `--full` 跑 |

---

## 7. 标记与新增测试的归属

`pytest.ini` 里已登记的 marker（**新增 marker 必须登记，否则 `PytestUnknownMarkWarning`**）：

| marker | 含义 | 默认行为 |
|---|---|---|
| `gpu` | 需要真实 GPU；无卡时用例内声明式 skip | 全量跑会执行，但无卡自动 skip；E2E 跑法默认 `-m "not gpu"` |
| `slow` | 单文件 >10s 的重型用例（子进程/编译/全仓扫描） | `--fast` 排除 |
| `env` | 依赖外部环境（GPU/PMC/DTK/网络/跨仓库装配） | `--fast` 排除 |
| `integration` | 跨仓库/端到端装配（依赖 toolkit-opbench 或真实卡） | 默认照跑 |
| `l3` | 真跑付费 Claude 会话；`OPS_L3=1` 才执行 | 默认 skip |

归属规则：

- 纯函数/契约/门禁 → `Plugins/ops/tests/`（单元）；
- Hook 协议/装配 → `Plugins/ops/hooks/`（单元）；
- 跨模块注册表/口径一致性 → 根 `tests/`（单元）；
- **串起来的命令行/状态流/交付物链** → `tests/e2e/`（E2E）；
- 真臂跑批 → 不写 pytest，走 harness（L3，见 `docs/judgment/TESTING.md`）。

---

## 8. 产物、清理与资源

- 默认产物目录：`/tmp/c4-test-artifacts/<unit-fast|unit-full|e2e>-<时间戳>/`，
  含 `collect.log`、`pytest.log`、`junit.xml`；可用 `--out DIR` 或
  `OPS_TEST_ARTIFACTS` 改。
- **`/tmp` 在根盘上，写满会连累所有人**（见 [`TMP-DIRS.md`](TMP-DIRS.md)）：
  跑完清旧产物：`rm -rf /tmp/c4-test-artifacts/unit-* /tmp/c4-test-artifacts/e2e-*`。
- 测试的临时卡都在 pytest 的 `tmp_path` 下，pytest 会自动清理；**不要**手工去
  改/删别人的 `/tmp/pytest-of-*`。

---

## 9. 相关文档

- [`docs/judgment/TESTING.md`](../judgment/TESTING.md) —— 四层测试体系（L0/L1/L2/L3）与判据
- [`tests/e2e/README.md`](../../tests/e2e/README.md) —— E2E 目录结构与设计纪律
- [`docs/design/TEST-CLEANUP.md`](../design/TEST-CLEANUP.md) —— tookit 测试清理
- [`OPBENCH-USAGE.md`](OPBENCH-USAGE.md) —— 真臂三臂跑批怎么跑
