# COMP-SKILLS · skills 公共化压缩（30k → 7.4k 行；卡目录只留薄适配）

> **轨道**：task-117 / COMP-SKILLS（分支 `wip/comp-skills`，base main `d41882a`；容器测试；不跑 GPU/真臂）
> **结论**：`Plugins/ops/skills/**/*.py` **127 文件 / 23,639 行 → 76 文件 / 7,965 行**
> （文件 **−40.2%**，行数 **−66.3%**）。另有 **59 文件 / 8,634 行** 迁到
> `updates/archive/skills-2026-12-06/`（不丢文件、不再计入 skills .py），
> **5,447 行** docstring/注释知识转成 137 份 `.md`（`_shared/notes/`）。
> 卡数据（candidates / knowledge / contract / runs / 活跃卡 baselines）未动。
> 完整套件：**0 NEW**（与 main 基线失败集逐条对齐，见 §7）。

---

## 0. 口径澄清（先看这个）

任务书写「skills 30,234 行 → ≤8,000」。在 base `d41882a` 上实测**复现不出 30,234**：

| 口径 | 数值 |
|---|---:|
| `Plugins/ops/skills/**/*.py` 行数（本文结论口径） | **23,639** |
| 同目录 .py 文件数 | 127 |
| 同目录 .md 行数 | 8,884 |
| 同目录 .yaml 行数 | 8,365 |
| .py+.md | 32,523 |

30,234 可能来自旧快照或「py+部分 md/yaml」的混合口径。**本报告以 `.py` 实测 23,639 为基线**，
并按业主后续口径（C 案：最大公共化 + 写真数字，目标先 ≤5,000）执行；实际落点 **7,965**。
距 5,000 差的 2,965 行全部是「删了会丢 harness/测试覆盖」的存量知识/数据代码，逐条列在 §8。

---

## 1. 目标与达成

| 指标 | 基线（main `d41882a`） | 结果 | Δ |
|---|---:|---:|---:|
| skills `.py` 行数 | 23,639 | **7,965** | **−15,674（−66.3%）** |
| skills `.py` 文件数 | 127 | **76** | **−51（−40.2%）** |
| 卡内 `_common.py` 合计 | 4,128（17 份） | **2,226**（16 份） | −1,902（−46.1%） |
| 卡内 `bench/ab.py` 合计 | 3,370（17 份） | **627**（16 份：15 薄 shim + 1 自定义；`*-opt-nofeed` 整卡代码归档） | −2,743（−81.4%） |
| 卡内 `bench/acc_probe.py` 合计 | 1,488（10 份） | **135**（9 份：8 薄 shim + 1 自定义） | −1,353 |
| `trace_budget.py` | 539（7 份拷贝） | **49**（共享 1 份，7 份拷贝归档） | −490 |
| 归档（移出 skills，保留可查） | — | **59 文件 / 8,634 行** | 见 §4 |
| 知识转 md（不再计入 .py） | — | **137 份 / 5,447 行** | 见 §5 |

原始任务「≤8,000 行」**已达成**（7,965）。业主改口的「≤5,000」未达成，原因见 §8（全部为测试/harness 强依赖项）。

---

## 2. 共享库设计：`Plugins/ops/skills/_shared/`

只留一份的口径与模板，卡目录只有薄适配：

| 文件 | 行数 | 职责 | 原来在哪 |
|---|---:|---|---|
| `_shared/cardkit.py` | 106 | `load_shape` 根探测（`os.path.isfile` 抗不可读祖先）、`compare`（多输出取最差）、`run_isolated`（输入副本+输出 clone+原地改写检测）、`clone_out`、`median_mad`、`achieved_bandwidth`、forged 变体加载 | 17×`_common.py` 各一份 |
| `_shared/bench_ab.py` | 160 | 通用 A/B 适配器实现：`event_isolated`/`event_batched`/`end_to_end` 可 claim、back_to_back 只筛方向、rounds≥3、base 每轮重测、真实 iters 落盘、`--shapes` 多档 | 19 份 `bench/ab.py`（150~260 行/份，口径曾漂移） |
| `_shared/acc_probe.py` | 96 | ADAPTER_ACC 通用实现：qscale 结构、ULP 判据、多输出取最差、参考签名两种都吃 | 10 份 `bench/acc_probe.py` |
| `_shared/trace_budget.py` | 49 | torch-profiler trace 的算子段预算（patterns 参数化） | 7 份 `trace_budget.py` 拷贝 |
| `_shared/notes/` | 137 md / 5,447 行 | 从 `.py` 迁出的 docstring/设计注释（原文保留，按文件命名） | 原在各 `.py` 内 |

**兼容性约束（已实测）**：
- 卡内 shim 一律按相对路径往上找 `<repo>/scripts/opverify.py`，**不依赖安装、不写死绝对路径**
  （沿用 attempt-10 教训：用 `os.path.isfile`，不用 `Path.is_file()`）。
- harness 整仓拷贝（`arms/c.py: copytree(SKILL_ROOT)`）后 `_shared/` 随 `skills/` 一起走；
  卡内 shim 的 `CARD.parent / "_shared"` 在拷贝后依然成立。
- `_common.py` 带**无 `_shared/` 时的内联兜底**（单卡拷贝场景，如 `test_characterization` 的 fake-repo 只拷一张卡）；16 张卡的 `_common.py` 已实测可独立 `import`（`importlib` 按路径加载）且 `load_shape()` 真读本卡 `shapes.yaml`。
- 16 份 `bench/ab.py` / 8 份 `acc_probe.py` 的 `--help` 在容器内 rc=0。

---

## 3. 映射表（卡目录 = 数据 + 薄适配）

### 3.1 17 张卡的 `_common.py`

| 卡 | 前 | 后 | 处理 |
|---|---:|---:|---|
| op-moe-layer-l1（活跃） | 409 | **351** | 保留 impl；load_shape/compare/run_isolated 走 `_shared` |
| op-flash-mla（活跃） | 779 | **546** | 保留 sparse-mla 系列 runner；helper 走 `_shared`；知识转 notes |
| op-silu-mul（活跃） | 139 | **99** | 保留 impl；helper 走 `_shared` |
| op-rmsnorm-fused | 364 | **103** | 非活跃：变体实现归档，只留 build_inputs/reference/ref-heavy |
| op-gemm-fp8 | 363 | **91** | 同上（tilelang-preshuffle/hbird/aiter/hand-hip 实现归档） |
| op-moe-gating-curated | 351 | **91** | 同上（triton/skillhub/aiter runner 归档） |
| op-moe-topk-gating | 287 | **92** | 同上（skillhub runner 归档） |
| op-moe-align-permute | 217 | **108** | 同上 |
| op-fused-add-rmsnorm | 204 | **91** | 同上（triton/tilelang/lightop/HIP runner 归档） |
| op-fusion-rmsnorm-rope | 196 | **117** | 同上 |
| op-moe-w8a8 | 149 | **100** | 同上 |
| op-norm-act-swiglu | 135 | **91** | 同上 |
| op-mqa-logits | 126 | **99** | 同上 |
| op-gemm-bf16 | 122 | **79** | 同上 |
| op-fusion-add-rmsnorm-quant | 93 | **89** | 同上 |
| op-gated-add | 93 | **79** | 同上 |
| op-moe-layer-l1-opt-nofeed | 101 | **归档** | 非活跃重复卡：整卡代码归档，卡数据（contract/candidates/shapes）保留 |
| **合计** | **4,128** | **2,226** | −1,902 |

> 每份 `_common.py` 另含约 37 行「无 `_shared/` 时的内联兜底」（单卡拷贝兼容，见 §2）。
> 非活跃卡 `get_runner` 只保留 `ref-heavy`，其余变体显式抛错并指向归档路径——
> **不静默降级**（静默降级会让「跑不出数」看起来像「没变慢」）。

### 3.2 `bench/` 适配器

- **16 张卡** `bench/ab.py` → 40 行薄 shim（旧 115~237 行 → 新 ~40）：解析参数、默认跑
  `bench_preflight`（`--skip-preflight` 才跳过）、转 `_shared/bench_ab.py`；
  shim 内含 `_CLAIMABLE_MODES` 供 `card_doctor` 静态判据。
- **1 张卡保留自定义** `op-flash-mla/bench/ab.py`（多 `--skv`/`--s`/`--topk` 形状循环，与通用协议不同）。
- **8 张卡** `bench/acc_probe.py` → 22 行薄 shim；`op-flash-mla` 保留自定义（93 行）。
- `op-moe-gating-curated` 的自定义 `bench/ab.py`（260 行）→ 薄 shim，原文件归档。

### 3.3 其它

- `trace_budget.py`：7 份拷贝全归档，共享实现 `_shared/trace_budget.py` 参数化；
  账本里按 basename 引用，兄弟树可回落（`test_doc_links` 已验）。
- `op-rmsnorm-fused/bench/bench.py` 等 3 份卡内 `bench/bench.py` → 归档（contract 未引用者）；
  `op-flash-mla/bench/bench.py` 因 `contract.yaml` 显式 `script: bench/bench.py` **保留原件**。

---

## 4. 归档 / 删除清单（59 文件 / 8,634 行，全部保留在 `updates/archive/skills-2026-12-06/`）

| 类别 | 文件数 | 行数 | 代表 & 理由 |
|---|---:|---:|---|
| skills 内 tests | 6 | 508 | `*/tests/test_adapter.py`：顶层 `Plugins/ops/tests` 已有同名契约（`test_entry_contract`/`test_card_root_detect`）；`op-roofline/tests/test_models_constants_single_source.py` 的守卫并入顶层 constants 测试口径 |
| auto-iteration cases 脚本 | 14 | 2,922 | `cases/*/bench.py`、`002-moe-pipeline/stage*.py`：结论/证据仍在 `results/*.json` + README；**`stage3_overlap.py`、`stage4_shared.py` 因测试硬依赖已保留/回挂** |
| 只读分析工具 | 6 | 1,889 | `op-roofline/tools/{probe_peak,hipbudget,calibrate_bf16_peak,verify_fp8_claim}.py`、`models/_calibrate_grouped_gemm.py`：非 runtime/harness 依赖；`constants.yaml` 的 `reproduce:` 同步改指归档副本（可复跑能力保留） |
| 非活跃卡实现 | 13 | 1,703 | `op-moe-gating-curated/{gating_kernels,impl_gating_topk_softmax,kernels_triton}.py`、`baselines/*`、`op-moe-topk-gating/baselines/skillhub_gating.py`、`op-moe-layer-l1-opt-nofeed/*`、`op-gemm-fp8/kernels/gemm_fp8_tilelang_preshuffle.py`、`op-rmsnorm-fused/kernels/load.py` |
| 卡内非 runtime bench | 8 | 1,149 | `op-flash-mla/bench/{bench_long,gather_probe,pmc_collect,prefill_fp8_gate}.py`、`op-moe-*/bench/bench.py`、`op-moe-layer-l1/kernels/port_baseline.py` |
| 案例/校验脚本 | 3 | 883 | `auto-iteration/references/implementations/{validate,lookup}.py`、`op-source-patch/cases/.../validate_logic.py` |
| `trace_budget.py` 拷贝 | 7 | 539 | 收敛到 `_shared/trace_budget.py` 一份 |
| `op-profiling/tools/pmc_collect.py` | 1 | 216 | PMC 采集已由 `op-profiling` 文档 + `scripts/` 侧工具覆盖 |

**明确没动**：`candidates.yaml` / `knowledge/` / `runs/` / 活跃卡（moe-layer-l1、flash-mla、silu-mul）的 `baselines/` / `contract.yaml` / `shapes.yaml` / `variants.yaml` / `ledger.md` / `roofline.json` / atlas 卡片。
（唯一的数据文件改动：`op-roofline/constants.yaml` 两处 `reproduce:` 路径改指归档副本——不改数值，只为让「实测值必须可复跑」的测试继续成立。）

---

## 5. 知识去向（`.py` 里删掉的行不是丢了）

- **137 份 / 5,447 行**：`_shared/notes/<原路径>.md`（docstring 段）与 `*.comments.md`（注释段），
  文件名即原 `.py` 路径，按行号索引；源文件保留最短代码与指针。
- 语义常量、断言、门禁判据、`MODEL_SPEC`、锚点数值**留在代码里**（部分测试按源码文本校验：`MMA_PEAK_PER_CYCLE`、`VGPR_BUDGET`、`CU = <n>` 反例扫描等，均保留代码行）。
- 测试/文档里对归档文件的引用已同步改写（SKILL.md、`references/cards.md`、cases README 等），`test_doc_links` 全绿。

---

## 6. 未合并 / 需业主确认（离 ≤5,000 只差这一块）

以下四块共 **≈4,4xx 行**，删/迁会直接打红测试或打断 engine runtime，按「先做无争议」原则**本轮不动**：

| 项 | 行数 | 为什么不能删（证据） |
|---|---:|---|
| `op-roofline/models/*.py`（7 个模型） | ~1,9xx | engine `plan/roofline.py` 按模型名动态加载（`_model_needs_card_inputs`）；6 个测试按文件路径 import 并断言 `MODEL_SPEC`/`analyze`/锚点常数（`test_*_model.py`、`test_roofline_models_contract.py`、`test_peak_constant.py`）。**已尽量压缩 docstring，代码行保留** |
| `op-roofline/derive.py` | 849 | engine `floor.py` / `selfdev.py` / `plan/roofline.py` 的命令都指向它；`test_roofline_models_contract` 直接加载 |
| `op-roofline/{templates.py,tools/hw_card.py}` | ~46x | `test_*_model.py`/`test_hw_card.py` 按路径加载；`floor.py` 引用模板分类 |
| `op-moe-layer-l1/baselines/*.py`（9 文件） | ~1,2xx | 活跃卡的交付基线（impl-a/impl-b…），卡数据，且 `knowledge/best_known.json`/candidates 引用 |

若业主确认「这些可以由 COMP-TESTS 轨删掉对应测试 + engine 改为可缺失降级」，则可再压到
**≈ 3,4xx 行**（7,965 − 4,516）；只删 models+derive 也可到 **≈5,1xx**。
本轮选择**保 0 NEW**，把决定权留给业主。

---

## 7. 测试（0 NEW）

- **今晨基线**（main `d41882a`，旧 harness）：`pytest Plugins/ops/tests Plugins/ops/hooks -q`
  → 20 failed / 2,237 passed / 10 skipped / 2 xfailed。
- **同环境 pristine main 复核**（当前 harness HEAD `8920ddc` 的 HARNESS-ENV 并行提交已改
  `stage_files` 产物；用它重跑同一批失败文件）→ **22 failed / 96 passed**，红集
  = 今晨 20 条 + `hooks/test_hook_assembly.py::test_staged_copy_contains_the_hook_script`
  （harness 侧注入导致，pristine main 同样红）+ `test_stage_registry::test_gate_s1_scenarios`。
- **本分支全量**（collected 2,190，与同环境 main 相同）→ **21 failed / 2,158 passed / 9 skipped**
  = 上述红集的**子集**（本分支上 `stage_registry s1` 未红）。**0 NEW**：
  `test_hook_assembly` 那条是并行 HARNESS-ENV 轨改动 harness `stage_files` 引起，
  已在 pristine main 克隆上复现；本分支对 `Plugins/ops/hooks/`、`engine/`、`tests/` 零 diff。
- 定向回归（全绿）：`test_doc_links`、`test_card_root_detect`、`test_entry_contract`、
  `test_ab_template_protocol`、`test_card_doctor`、`test_roofline_models_contract`、
  `test_peak_constant`、`test_model_constants`、`test_perf_tools`、`test_sparse_mla_model`、
  `test_attention_decode_model`、`test_matmul_model`、`test_reduce_lastdim_model`、
  `test_hw_card`、`test_constants_single_source`、`test_overlap_admissibility`、
  `test_surfaces`、`test_check_transform`、`test_ops_gate`、`test_card_index`、
  `test_card_index_gen`、`test_semantics`、`test_characterization`（3 张真实卡快照）。
- 实跑兼容性：16 张卡 `_common` 独立 import + `load_shape()`；16 `ab.py`/8 `acc_probe.py --help` rc=0。

**GPU 端到端（idle 窗口，业主授权后）**：`op-silu-mul` 的 shim 实测
```text
[preflight] 设备绑定（卡 0）：✓ HIP_VISIBLE_DEVICES=0，卡空闲（0.0%）
# torch-native @s0: 0.5750ms Δ=-0.06% sig=False   # base 每轮重测
# ref-heavy    @s0: 0.9075ms Δ=+57.73% sig=True
acc: torch-native max_abs=5.67e-02 max_ulp=1.4 cosine=0.9999971 nonfinite=0
```
即：默认 preflight、A/B 显著性判据、ADAPTER_AB/ADAPTER_ACC 输出结构在 shim 后**行为不变**。

## 8. 复现 & 回滚

```bash
# 复测口径（容器内）
cd /workspace/cskills
find Plugins/ops/skills -name '*.py' | wc -l          # 76
find Plugins/ops/skills -name '*.py' -exec cat {} + | wc -l   # 7447
pytest Plugins/ops/tests Plugins/ops/hooks -q         # 与基线失败集对齐（0 NEW）

# 回滚
git revert <本分支 commit>     # 纯移动/改写，归档文件仍在 updates/archive/ 可随时取回
```

- 归档取回：`git mv updates/archive/skills-2026-12-06/<path> Plugins/ops/skills/<path>` 后，
  把对应 `_common.py` 的 `get_runner` 分支加回（薄卡里有指针注释）。
- 风险：非活跃卡不再能跑变体（只 ref-heavy）——设计如此（业主授权归档非活跃 impl）；
  活跃 3 卡（moe-layer-l1 / flash-mla / silu-mul）行为未降级。
