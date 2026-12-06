# tests/e2e · 端到端测试（容器内跑，无 GPU 可全绿）

> 单元测试在 `Plugins/ops/tests/`；这里是**串起来之后**才暴露的问题。
> 跑法与顺序见 [`docs/operations/TESTING.md`](../../docs/operations/TESTING.md)。

## 一条命令

```bash
# 容器内（或宿主经 scripts/run_unit_container.sh 自动进容器）
bash scripts/run_unit_container.sh --e2e          # 默认排除 gpu marker
bash scripts/run_unit_container.sh --e2e --gpu    # 真卡冒烟（仅干净 GPU 窗口）

# 直接 pytest 也可以（同样在容器内）
python3 -m pytest tests/e2e -q
python3 -m pytest tests/e2e -q -m gpu -s          # 需要 OPS_E2E_GPU=1 + 空闲窗口
```

## 文件与用例

| 文件 | 用例 | 守什么 | 要 GPU |
|---|---|---|---|
| `test_e2e_pipeline.py` | E2E-1 | 临时卡上 `status --json` / `next --json` / `queue` / `toolbox --all` 全链路 rc=0 + JSON schema + toolbox 路径真实存在 + 只读命令不写账本 | ❌ |
| `test_e2e_state_flow.py` | E2E-2 | 四张逐级加产物的临时卡：card→analyze→direction→implement→ab_test 的路由、`next` 的 rc 信号、blocked 可解释（blocked_by/need/manual_steps） | ❌ |
| `test_e2e_deliverable.py` | E2E-3 | mock ab/acc 走通 `write_bench_std → 精度门 decide → is_claimable_decision → finalize_bench_std`；impl 契约与迭代下限 fail-closed | ❌ |
| `test_e2e_gpu.py` | E2E-4 | 复制真实卡到 tmp 跑一次 `loop.py run` 冒烟（三重门：gpu marker + `OPS_E2E_GPU=1` + HY-SMI 空闲） | ✅ |

`conftest.py` 里的 `make_card(state=...)` 是状态签名夹具（bootstrap / analyze /
blocked / direction / implement / runnable），全部落在 `tmp_path`。

## 三条纪律（新增用例必须遵守）

1. **只碰临时卡**：卡在 `tmp_path` 现造或复制；**绝不**改仓库真实卡、`runs/` 账本、
   `memory/ledger.jsonl`。loop.py 对「卡不在仓库内」会自动关掉 memory 索引，
   但复制/写入仍要显式排除 `runs`、`results`、`.artifacts`。
2. **默认无 GPU**：E2E-1/2/3 不 import torch、不跑 `loop.py run`；
   需要真卡的用例放 `test_e2e_gpu.py` 并打 `@pytest.mark.gpu`（无卡声明式 skip，
   不假装通过）。
3. **断言契约而不是实现细节**：JSON 字段/类型、rc 语义、命令可执行、路径存在。
   判定器内部怎么实现不在这里锁（那是 `Plugins/ops/tests/` 的事）。

## 已知限制

- 夹具卡是**专为 E2E 造的最小卡**，不是任何真实算子卡：
  真卡的 `queue --json` 当前在「YAML 里带日期对象」时会 TypeError（见
  `docs/operations/TESTING.md` §6 排查表），E2E 因此不用真实卡当夹具。
- E2E 不覆盖性能数字；「数字对不对」由真臂 + `bench_std` 链 + 人工窗口保证。
