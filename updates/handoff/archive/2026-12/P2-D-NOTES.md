# P2-D（op-roofline 模型迁 constants 单源）交接 · 2026-12-06

**状态：完成。** 7 个公开模型（P1-D 点名的 4 个 + 同目录 3 个遗留）的
CU 数 / 带宽档 / VGPR·LDS 预算全部改为从 `Plugins/ops/engine/constants.py`
单源 import，本地字面量删除；新增"模型输出与 constants 同源"测试 19 条；
真实卡数据上 36 个用例输出与迁移前**逐字段一致**（唯一预期差异见 §4）。

## 1. 迁移点（删掉的字面量 → 现在从哪来）

| 模型 | 删掉的本地字面量 | 现在 |
|---|---|---|
| `attention_decode.py` | `CU_COUNT=64`、`PEAK_BW_GBS=1730.0` | `constants.CU_COUNT`、`bw_peak_gbs("rw_2to1")` |
| `elementwise.py` | `CU_COUNT=64`、`WAVE_SIZE=64`、`PEAK_BW_GBS=1730.0`、`VGPR_PER_CU=262144`、`LDS_PER_CU=65536` | `CU_COUNT`、`bw_peak_gbs("rw_2to1")`、`VGPR_BUDGET`（262144 是错误推导，见 §4） |
| `matmul.py` | `CU_COUNT=64`、`WAVE_SIZE=64`、`PEAK_BW_GBS=1730.0`、`VGPR_PER_CU=196608`、`LDS_PER_CU=65536` | `CU_COUNT`、`WAVE_SIZE`、`VGPR_BUDGET`、`LDS_BUDGET`、`bw_peak_gbs("rw_2to1")` |
| `reduce_lastdim.py` | `WAVE_SIZE=64`、`PEAK_BW_GBS=1680.0`、`LDS_PER_CU=65536` | `WAVE_SIZE`、`LDS_BUDGET`、`bw_peak_gbs("rw_1to1")` |
| `grouped_gemm.py` | `CU_FALLBACK=64`、`WAVE_SIZE=64`、`LDS_PER_CU=65536`、`PEAK_READ_GBS=1870.0`、`PEAK_WRITE_GBS=1692.0`、resident 公式里的裸 `65536` | `CU_COUNT`、`WAVE_SIZE`、`LDS_BUDGET`、`VGPR_PER_CU`、`bw_peak_gbs("read_only"/"write_only")` |
| `sparse_mla.py` | `CU_FALLBACK=64`、`VF_LIMIT=196608`、`VF_LIMIT_NO768=65536`、`LDS_PER_CU=64*1024`、`WAVE=64` | `CU_COUNT`、`VGPR_BUDGET`、`VGPR_BUDGET_NON_768`、`LDS_BUDGET`、`WAVE_SIZE` |
| `mqa_logits.py` | `CU_FALLBACK=64` | `CU_COUNT`（别名导入，设备查询仍优先） |

共 **7 个模型 / 27 处字面量**。`_calibrate_grouped_gemm.py::CU_COUNT=64` **故意保留**：
它是校准脚本的**输入**（真实 `multi_processor_count` 实测值），保持独立避免自证循环；
`derive.py` 也不把它当模型（`_` 开头）。

## 2. 导入机制（为什么这样写）

models 被 `derive.py::_load_model()` 以**文件路径**加载（不是包，没有相对 import），
所以每个模型在文件头按路径定位 engine 再按仓库既有消费方约定导入：

```python
_ENGINE = _Path(__file__).resolve().parents[3] / "engine"   # <ops>/engine
if str(_ENGINE) not in _sys.path:
    _sys.path.insert(0, str(_ENGINE))
from constants import (  # noqa: E402
    CU_COUNT, LDS_BUDGET, VGPR_BUDGET, WAVE_SIZE, bw_peak_gbs,
)
```

- 相对定位在两种布局下都成立：仓库 `/workspace/tookit-skills/Plugins/ops/...` 与
  真臂副本 `<attempt>/skill/Plugins/ops/...`（engine 目录随 skill 树一起拷）。
- **单源不复制**：模型不再持有任何硬件字面量；`engine/constants.py` 自己从
  `op-roofline/constants.yaml` / `op-atlas/bw-ladder.yaml` /
  `op-hip-compile/inspect_so.py` 读权威值（P1-D 已建）。
- 失败模式是**大声报错**（`ModuleNotFoundError`），不会静默回退到旧字面量 ——
  这是刻意的：若有人单独分发 op-roofline skill，必须把 `engine/constants.py`
  及其权威源一起带上（本 skill 的 `derive.py` 本来就依赖仓库内 constants.yaml，
  不是真正 standalone）。
- 未改 engine 一行（任务约束），只"读取 constants"。

## 3. 测试

### 3.1 新增 `Plugins/ops/skills/op-roofline/tests/test_models_constants_single_source.py`（19 passed）

| 类 | 守什么 |
|---|---|
| `TestSingleSourceDeclaration` | 每个公开模型必须 `from constants import`；`CU_COUNT=64` 这类定义消失；tokenize 扫代码：1730/1680/1870/1692/196608/262144/65536 **一个都不许出现**（注释/docstring 历史说明豁免） |
| `TestValuesMatchConstants` | 模型暴露常数 == `engine/constants.py`（含 `VGPR_BUDGET`≠262144、`bw_peak_gbs` 四档） |
| `TestRealCardOutputsUnchanged` | 真实卡形状下关键预测字段 == 迁移前（36 用例的黄金值，容差 1e-6 ≪ 0.1%） |
| `TestMutationProvesSingleSource` | **变异测试**：把 `sys.modules["constants"]` 换成哨兵值（CU=32 / 带宽 999/888/900/800 / LDS=32768…）后重载模型，常数与输出必须跟着变（CU 减半 ⇒ decode `predicted_util` 上升；带宽分母 999 ⇒ elementwise util 上升）；还原后重新加载 == 真实值 |

> 变异测试是关键：只比"等于 64"证明不了同源（硬编码也等于 64），
> 换掉单源后输出跟着变才证明真的 import 了。

### 3.2 相关既有测试（全绿）

- 模型/常数/roofline 相关 10 个文件（`test_model_constants` / `test_matmul_model` /
  `test_reduce_lastdim_model` / `test_attention_decode_model` / `test_sparse_mla_model` /
  `test_peak_constant` / `test_roofline_sync` / `test_missing_data_blocks` /
  `test_constants_single_source` / `test_efficiency`）：**71 passed**
- `test_perf_tools.py` + 根 `tests/test_roofline_consistency.py`：**25 passed**
- `templates.py --selftest`：**PASS（6 项）**

### 3.3 derive / 真实卡校准（迁移前 vs 迁移后逐字节/逐字段）

`/tmp/p2d` 下用同一脚本在容器内跑迁移前/后各一遍：

| 产物 | 结果 |
|---|---|
| `derive.py --list` | SAME（7 模型） |
| `derive.py matmul -C op-gemm-bf16 --shape prefill-8k --json` | max_rel_diff=0，unexpected=0 |
| `derive.py grouped-gemm -C op-moe-layer-l1 --shape pub-2048` | max_rel_diff=0，unexpected=0 |
| `derive.py sparse-mla --s 32 --h 16 …` | max_rel_diff=0，unexpected=0 |
| `derive.py attention-decode --model-args …` | max_rel_diff=0，unexpected=0 |
| `derive.py elementwise -C op-silu-mul --shape s0 --json` | 仅 `/result/resources/by_vgpr` 25→19（§4 预期） |
| `derive.py mqa-logits --s 1 --h 32 …` | SAME |
| `models/_calibrate_grouped_gemm.py --json`（真实 moe 实测输入，自带 23 项判定） | **23/23 PASS**，迁移前后输出 SAME |

## 4. 输出一致性（真实卡数据，≤0.1% 验收）

7 模型 / 36 个真实卡用例（来源：`op-gemm-bf16` / `op-rmsnorm-fused` / `op-silu-mul` /
`op-moe-layer-l1` / `op-flash-mla` / `op-mqa-logits` 的 `shapes.yaml` /
`roofline_inputs.json` + auto-iteration case 006/008 同机实测锚点）：

```
max_rel_diff        = 0.24   （仅 elementwise resources.by_vgpr，见下）
unexpected_changes  = 0
allowed_changes     = 5      （全部是 elementwise/*/resources/by_vgpr：25 → 19）
missing/added       = 0/0
```

**唯一预期差异**：`elementwise.resources.by_vgpr` 25→19。
P1-D 已点名 `VGPR_PER_CU=262144` 是"64 CU × 65536 × 4 lane"的**错误推导**
（把 CU 数乘进了每 CU 的寄存器堆），正确预算 768-VGPR 模式是 196608。
本形状下 `resident` 仍由线程上限（2048/BLOCK=8）封顶 = 8，
所以 `cta_per_cu` / `util` / `predicted_us` / `peak_gbs` 等**预测输出全不变**，
只有这个诊断量被纠正。这属于修 bug，不是回归。

## 5. 剩余未迁移项（诚实清单）

1. **算力峰值 279 TF 仍是 3 处本地字面量**：`attention_decode.PEAK_TF_BF16`、
   `matmul.PEAK_TF_BF16`、`grouped_gemm.LARGE_SHAPE_ACHIEVABLE_TF`。
   原因：`engine/constants.py` 目前**不导出**算力峰值（P1-D 只收了 CU/带宽/VGPR/LDS）；
   任务约束"不改 engine（只读取 constants）"，所以没动。
   建议 P3：在 `engine/constants.py` 加 `BF16_GEMM_PEAK_TF`（从
   `constants.yaml::compute.bf16_gemm_peak_tf` 读），再把 3 处迁过去。
2. `sparse_mla` / `mqa_logits` 的 `bw_gbs=1634.0` 默认值是**实测观测带宽**（不是
   bw-ladder 四档之一，属"某次测量值"），`mqa_logits.peak_tf=579.7` 是 fp8
   achievable（engine/constants.py 未导出）、`clock_ghz=1.15` 同理 —— 都不在本次
   口径（CU/带宽档/VGPR/LDS）内，保留并已在这两文件里注明来源。
3. `_calibrate_grouped_gemm.py::CU_COUNT` 见 §1，故意独立。
4. `matmul._legality` 的 `255` 是**单线程寄存器编号上限**（ISA 口径），与
   `constants.VGPR_PER_THREAD_CAP=256`（数量口径）语义不同，未迁。

## 6. verify 命令（容器内 `/workspace/tookit-skills`）

```bash
# 新增同源测试
python3 -m pytest Plugins/ops/skills/op-roofline/tests/test_models_constants_single_source.py -q
# 相关既有测试
python3 -m pytest Plugins/ops/tests/test_model_constants.py Plugins/ops/tests/test_matmul_model.py \
  Plugins/ops/tests/test_reduce_lastdim_model.py Plugins/ops/tests/test_attention_decode_model.py \
  Plugins/ops/tests/test_sparse_mla_model.py Plugins/ops/tests/test_peak_constant.py \
  Plugins/ops/tests/test_roofline_sync.py Plugins/ops/tests/test_missing_data_blocks.py \
  Plugins/ops/tests/test_constants_single_source.py Plugins/ops/tests/test_efficiency.py -q
# derive / 校准
python3 Plugins/ops/skills/op-roofline/derive.py --list
python3 -I Plugins/ops/skills/op-roofline/templates.py --selftest
python3 Plugins/ops/skills/op-roofline/models/_calibrate_grouped_gemm.py     # 23/23 PASS
# 真实卡输出一致（复跑迁移前后快照比对）
python3 /tmp/p2d/capture_models.py /tmp/p2d/after.json
python3 /tmp/p2d/diff_outputs.py /tmp/p2d/baseline.json /tmp/p2d/after.json
```

## 7. 提交

只 add 显式路径（不含任何别的 WIP）：

```
Plugins/ops/skills/op-roofline/models/attention_decode.py
Plugins/ops/skills/op-roofline/models/elementwise.py
Plugins/ops/skills/op-roofline/models/grouped_gemm.py
Plugins/ops/skills/op-roofline/models/matmul.py
Plugins/ops/skills/op-roofline/models/mqa_logits.py
Plugins/ops/skills/op-roofline/models/reduce_lastdim.py
Plugins/ops/skills/op-roofline/models/sparse_mla.py
Plugins/ops/skills/op-roofline/constants.yaml
Plugins/ops/skills/op-roofline/tests/test_models_constants_single_source.py
updates/handoff/P2-D-NOTES.md
```

改动量：8 个已跟踪文件（+170/−50）+ 1 个新测试文件。未碰 engine 逻辑、
未碰 P2-A/B/C scope、未改任何卡内数据（`roofline.json` 只读）。
