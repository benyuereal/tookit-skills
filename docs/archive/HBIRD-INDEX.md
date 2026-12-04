# HBIRD GEMM 流水线 · 代码索引与 agent 用法

> 从 `HBIRD-GEMM-PIPELINE.md` 拆出（2026-12-04 文档规范化）。
> 主体见 [../architecture/HBIRD-GEMM-PIPELINE.md](../architecture/HBIRD-GEMM-PIPELINE.md)。

---

## 11. 代码 / 文档索引（行号已核实）

| 内容 | 位置 | 核实 |
|---|---|---|
| 单 CTA 流水主体（BODY 宏）| `kernels/prefill256_fp8.hip:154-188` | ✅ 首行确认是 `// One pipeline body: ...` |
| prologue + 主循环 | `kernels/prefill256_fp8.hip:259-271` | ✅ 首行确认是 `// prologue: stage 0 <- block 0` |
| 3-buffer 读取设计说明 | `kernels/prefill256_fp8.hip:36-43` | ✅ 注释确认 2.171→2.106→2.109 ms |
| decode 同构体 | `kernels/decode128_fp8.hip:87-107`（209 行）、`kernels/decode_common.cuh`（428 行）| ✅ |
| B 预取 / split-K 范围 / epilogue | `decode_common.cuh:49-61`、`:69-73`、`:140-428` | ✅ 文件 428 行 |
| pack（A / B 交织）| `prefill256_fp8.hip:48-130` | ✅ 文件 507 行 |
| plan / 网格 / 均衡 launch | `src/dispatch.cpp`（1113 行，`dec_plan_for` / `dec_slots` / balanced grid）| ✅ |
| 设计推演与闭路实验 | `docs/DESIGN.md`（6219 行）Phase 5/6/8/9/10；尤其 **9.7（1 CTA/CU 27.5%）**、8.2、8.6 | ✅ 章节确认 |
| 一页版图（六机制 + 数据）| `docs/arch-html/architecture.html`（1287 行，66 KB）| ✅ |
| bf16 相关（含两段 launch、prefetch）| **`docs/bf16.md`**（364 KB）| ⚠️ 原摘要写 `docs/bf16_decode.md`，实际文件名是 `bf16.md` |
| 数字与分母规则 | `docs/DESIGN.md:2142-2148`（分母换算）、`docs/measurements/raw/*.jsonl`（原始记录）| ✅ |
| 平衡点 367 FLOP/B | `686.5 TF ÷ 1870 GB/s` | ✅ 686.5 TF 与 1870 均在 `DESIGN.md` 出现 |

**原文里没有、我按实际修正的**：
- `docs/perf.md` **不存在** → 分母规则实际在 `DESIGN.md:2142-2148`
- `docs/bf16_decode.md` **不存在** → 实际是 `docs/bf16.md`

---

## 12. 怎么让 agent 用上这份文档

| 场景 | 让它读哪节 |
|---|---|
| 想理解「为什么我们的 gemm1 只能 1 CTA/CU」| §10.1（B 不该进 LDS）+ §6（27.5%）|
| 想改 epilogue 的 store 效率 | §10.2 + §3 L4 |
| 想判断「是不是该继续扫 tile」| §9（什么形状下已不是带宽瓶颈）+ §10.6 |
| 想学「约束链怎么推 tile」| §6 + §7 时间账本 |
| 不熟悉术语 | §8 |

**接进 agent 可见路径**：
- `Plugins/ops/references/implementations/registry.yaml` 的 hbird 条目加 `pipeline_doc: docs/architecture/HBIRD-GEMM-PIPELINE.md`
- `auto-iteration/references/implementations/STUDY-METHOD.md` 的"结构六字段"里补一条「流水层级」
