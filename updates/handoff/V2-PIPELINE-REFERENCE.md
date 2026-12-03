# v2 参考架构：自动算子优化流水线（业主提供，2026-12）

> 来源：v2_en_arch 流程图。
> **用途**：与 `OPT-WORKFLOW-REFERENCE-2026-12-03.md`（方法论）互补 ——
> 这份是**流水线结构**，那份是**优化手法与优先级**。

## 主流程（13 个节点 + 3 个判定点）

```
┌─────────────────────────────────────┐
│ ① Preflight Environment Check       │
│    GPU · nvcc · ncu · input files   │
└──────────────┬──────────────────────┘
               ▼
┌─────────────────────────────────────┐
│ ② Correctness Validation + Benchmark│
│    Baseline latency · correctness   │
└──────────────┬──────────────────────┘
               ▼
        ┌─────────────┐   No
        │ ③ Pass?     ├──────────▶ ┌──────────────────┐
        └──────┬──────┘            │ Mark rejected    │
               │ Yes               │ Terminate process│
               ▼                   └──────────────────┘
┌─────────────────────────────────────┐
│ ④ NCU profiling (best input)        │
│    --set full · full report         │
└──────────────┬──────────────────────┘
               ▼
┌─────────────────────────────────────┐
│ ⑤ Roofline Gap Calculation          │
│    Δ_c · Δ_m · Δ_l · axis budget    │
└──────────────┬──────────────────────┘
               ▼
┌─────────────────────────────────────┐
│ ⑥ Bottleneck Classification         │
│    & Diagnosis                      │
│    Compute · Memory · Latency       │
└──────────────┬──────────────────────┘
               ▼
┌─────────────────────────────────────┐
│ ⑦ Method Selection + Opt Plan       │
│    Priority scan → analysis.md      │
└──────────────┬──────────────────────┘
               ▼
┌─────────────────────────────────────┐
│ ⑧ K-Branch Operator Generation      │
│    Same method · different          │
│    hyperparameters × K              │
└──────────────┬──────────────────────┘
               ▼
┌─────────────────────────────────────┐
│ ⑨ Branch explore: Select Winner     │
│    Compile · Validate · Benchmark   │
└──────────────┬──────────────────────┘
               ▼
┌─────────────────────────────────────┐
│ ⑩ Ablation + SASS Validation        │
│    Attribution · instruction        │
│    signature check                  │
└──────────────┬──────────────────────┘
               ▼
┌─────────────────────────────────────┐
│ ⑪ Record Strategy Results           │
│    effective · ineffective · failed │
└──────────────┬──────────────────────┘
               ▼
        ┌─────────────────┐  No (continue iterating)
        │ ⑫ Limit reached?├────────────┐
        └────────┬────────┘            │
                 │ Yes                 │
                 ▼                     │
┌─────────────────────────────────────┐│
│ ⑬ Select Best Version               ││
│    summary.md + state.json          ││
└──────────────┬──────────────────────┘│
               ▼                       │
┌─────────────────────────────────────┐│
│ ⑭ Structured Outputs                ││
│    .ncu-rep · bench · iteration     ││
└─────────────────────────────────────┘│
                                       │
        ◀──────────────────────────────┘
        （回到 ④ 或 ⑦ 继续迭代）
```

## 三个旁挂组件（虚线连入）

| 组件 | 内容 | 连到哪 |
|---|---|---|
| **Supports 3 Backend Types** | CUDA · CUTLASS · Triton；**自动检测后端类型** | ④ NCU profiling（按后端选 profiler 输入）|
| **Knowledge Base** | catalog · tcu guide · **sass signatures** | ④ / ⑦（方法选择时查知识）|
| **Strategy Memory** | **Current round + global memory**；**Avoid repeated trial and error** | ⑪ 写入 / ⑧ 读取（生成分支时避开已失败的）|

## 与我们现有八步的差异（关键）

| v2 节点 | 我们有没有 | 差距 |
|---|---|---|
| ① Preflight 环境检查 | ⚠️ 有 `card_doctor`，但不查 nvcc/ncu 可用性 | 要加环境体检 |
| ② **先校验正确性再 benchmark** | ⚠️ 我们是**先跑再校验**（accuracy 在收尾）| **顺序倒过来了**：算错的实现测出来的时间没意义 |
| ④ profiling | ✅ `hipprof --pmc` | 需手动触发 |
| ⑤ **Roofline Gap = Δ_c · Δ_m · Δ_l** | ⚠️ 只有 `binding` 标签，**没有三个 Δ 分解** | **缺 gap 分解**（这是 v2 的核心：量化每个轴的差距）|
| ⑥ 瓶颈分类 | ✅ `binding` ∈ compute/memory/latency/occupancy | 但我们的 occupancy 是第四类，v2 只有三类 |
| ⑦ 方法选择 + plan → `analysis.md` | ✅ `method_options` | **缺 plan 产出物**（没有 `analysis.md`）|
| ⑧ **K-Branch 生成**（同方法 ×K 超参）| ❌ **没有** | **重大缺口**：我们是 agent 手工扫参（`/tmp/sweep.py`），没有系统化分支生成 |
| ⑨ **分支探索选优** | ❌ 没有 | 同上 |
| ⑩ **Ablation + SASS 验证** | ⚠️ 有 `ablate` + `isa_probe`，但**没接进闭环** | `isa_probe` 能真出反汇编（已实测），但 loop 不用它 |
| ⑪ **Strategy Memory**（effective/ineffective/failed）| ❌ 没有 | **这就是我们一直说的「有状态」**：`knowledge/refuted_methods.json` 本卡不存在 |
| ⑫ 迭代上限 | ⚠️ 有 budget，但没有"迭代轮数"概念 | |
| ⑬ 选最优版本 + `state.json` | ⚠️ 有 `knowledge/best_known.json` | 缺 `state.json` |
| ⑭ 结构化输出 | ⚠️ 有 `runs/` `bench_std.json` | 缺 `.ncu-rep` 等价物（PMC 原始）|

## 三个最有价值的、我们完全没有的

1. **⑧⑨ K-Branch 生成 + 选优** —— "同一方法、不同超参、生成 K 个分支、编译/验证/测速选最优"
2. **⑪ Strategy Memory** —— 记录 effective/ineffective/failed，**避免重复试错**
3. **⑩ SASS 验证** —— 用汇编确认"你声称的优化真的发生了"（我们 `isa_probe` 已具备能力，但没接）

## 与我们实测数据的对应（重要）

`tool-research` 2026-12-03 实测发现：
- **本卡瓶颈是 VGPR（80×512=40960），不是 LDS（实测 32KB，够 2 CTA）**
- `roofline.json` 里「LDS 64KB 卡住 1 CTA」这句话**是错的**
- Triton **无法把 VGPR 压到 <64**（`waves_per_eu` 1–4 恒 79，`maxnreg` 不支持）
- → **只能换 HIP 手写 / tilelang，用 `__launch_bounds__` + 自选线程数精确控 VGPR**

**这条正好对应 v2 的 ⑧⑨ K-Branch**：如果有了分支生成机制，就能系统化试
「256 线程 × acc 128×64」这类组合，而不是靠 agent 手写 sweep。
