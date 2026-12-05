# 优化手段阶梯（P0–P4 + 语言轴）

> **这一层是「怎么把算子压到硬件顶」的完整手段集合。**
> 入口只有这一个文件 —— 想知道某个阶段做什么、什么条件必须停，看这里分流。

← [文档站首页](../README.md) · 浏览器版：[index.html](index.html) · 全局索引：[../INDEX.html](../INDEX.html)

**目录**

- [一张图（两条独立轴）](#一张图两条独立轴)
- [三份规格（对应三个模块）](#三份规格对应三个模块)
- [三条硬纪律（跨三份规格）](#三条硬纪律跨三份规格)
- [历史](#历史)

## 一张图（两条独立轴）

```
方法轴（做什么）                              语言轴（用什么写）
P0 换库 / 编译 / 精度                          triton
P1 融合 / 消中间写回 / 消 launch      ⇅        tilelang
P2 访存 / 并行度微调（海光近死路）              hip（常规终点）
P3 ISA / 指令级榨取                            asm（仅必要时）
P4 创新算法（重定义物化边界）
```

**两轴不冲突**：P4 + triton 合法，P2 + hip 合法。任一轴晋升都不"消耗"另一轴。
门禁消息带轴标签：`【P 轴】` / `【P 轴·跳级】` / `【语言轴】`。

## 四份规格（对应四个模块）

| 想做 | 读这份 | 代码 | 一句话 |
|---|---|---|---|
| **知道某层具体做什么 / 什么时候必须停** | [`traditional-matrix.md`](TRADITIONAL-MATRIX.md) | `engine/opt_matrix.py` | P0–P3 传统手段矩阵，每动作带止损条件；带宽上限按 M 分档（M=1→95%，M≥160→70%）；海光 DCU 跳过 P2 tiling |
| **知道什么时候该晋级 / 换语言** | [`escalation.md`](ESCALATION.md) | `engine/escalation.py` | 7 条硬标准（E1–E7）+ 3 道强制门（层/语言/跳级）；语言四档非串行 |
| **知道「跑赢了」算不算交付** | [`PERF-TARGETS.md`](PERF-TARGETS.md) | `engine/perf_targets.py` | 达标线由 roofline 推（带宽按 M 分档、达成率 ≥0.70）；未达标不许 stop，触顶/达标才许停 |
| **P4 创新算法怎么做** | [`p4-algorithms.md`](P4-ALGORITHMS.md) | `references/p4-algorithmic.yaml` | 统一逻辑「重定义物化边界」；五层边界 L1–L5；推导四角色（定义性/约束性/验证性/指导性） |

配套数据（都在 `Plugins/ops/skills/auto-iteration/references/`）：

| 文件 | 内容 |
|---|---|
| `ceiling-by-m.yaml` | 带宽触顶阈值按 M 分档（可配置）|
| `p4-algorithmic.yaml` | 14 个 P4 算法 pattern（L1×2 / L2×5 / L3×5 / L4×1 / L5×1）|
| `bound-to-class.yaml` | bound → 允许的攻击面 class（含「为什么 memory 不试 precision」的理由）|
| `surfaces.yaml` | 17 条手法（带 level / class / check / transform）|

配套文档：

| 文档 | 关系 |
|---|---|
| [../workflow/OPTIMIZATION-SOP.md](../workflow/OPTIMIZATION-SOP.md) | **流程** SOP（8 步闭环）；阶梯是「每一步里面能用的手段」|
| [../judgment/JUDGMENT-TABLE.md](../judgment/JUDGMENT-TABLE.md) | 状态 → action 的 18 行判定表 |
| [`../../Plugins/ops/skills/op-hip-compile/references/build-recipes.md`](../../Plugins/ops/skills/op-hip-compile/references/build-recipes.md) | HIP/CUDA 编译配方（含 hbird-gemm 的 aicc 调优 flag）|

## 四条硬纪律（跨四份规格）

1. **打满即停**：HBM 带宽 > M 分档阈值 / 算力 > 75% / 库 ≥ 理论 90% → 停止调优，收尾（交付/沉淀/stop）
2. **触顶不晋级**：物理触顶后不再要求换语言或提层（再往上也是白费）
3. **缺数据不猜**：利用率算不出来标 `unknown`，不是假装达标
4. **没打满不许停**：跑赢基线不是交付判据；未达 roofline 目标且未触顶 → 继续换结构压（`perf_targets.gate`），不是收工

## 历史

- 2026-12-04：从散落的 4 份文档（ESCALATION / TRADITIONAL-OPTIMIZATION-MATRIX /
  P4-INNOVATIVE-ALGORITHMS / 部分 OPTIMIZATION-SOP）收敛成 `docs/ladder/` 子树。
  原文件用 `git mv` 迁移，历史可追溯。
