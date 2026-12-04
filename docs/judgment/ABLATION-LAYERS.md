# 消融方案 · 按技术栈分层

> 用途：定义**消融轴**（ablation axis）的分层与判据，作为 `ablate` 环节的设计依据。
> 与现有 `P0–P4`（`escalation.py:76 LEVEL_ORDER`）是**正交的两个维度**：
> `P` 轴 = 「先试哪一层」，本文 = 「在同一层里怎么消融出归因」。
> 与代码不一致时，以本文为准改代码；本文要改，先改这里再改代码。

**目录**

- [0. 为什么需要这份文档](#0-为什么需要这份文档)
- [1. 与现有 P 轴的关系（不要混）](#1-与现有-p-轴的关系不要混)
- [2. 七层消融轴](#2-七层消融轴)
- [3. 开关登记表（消融实验的输入）](#3-开关登记表消融实验的输入)
- [4. 方法论（决定结论可不可信）](#4-方法论决定结论可不可信)
- [5. 产出形态](#5-产出形态)
- [6. 与现有代码的接线](#6-与现有代码的接线)
- [7. 待办](#7-待办)

---

## 0. 为什么需要这份文档

现有 `ablate` 只支持**一种**消融形态：

```python
# ablate.py:245
def ablation_tags(champion_tag, methods):
    return ["%s-no-%s" % (champion_tag, m["id"]) for m in normalize_methods(methods)]
```

即「冠军，但删掉方法 X」。这对 **P2（执行配置层）** 的改动是对的
（删掉 tile 调整，看慢多少），但对其它层**根本不成立**：

| 层 | 为什么「删掉 X」不成立 |
|---|---|
| 指令层 | 不能「删掉 mma 指令」——那就不是同一个算子了 |
| 图/编译层 | 融合边界的消融是**逐算子拆出**，不是删一个方法 |
| 运行时层 | 消融是「单流 vs cudaGraph」，**模式切换**不是删除 |
| 精度层 | 产出是**帕累托曲线**，不是「快了多少」 |
| 服务层 | 消融在**框架配置**上，不在卡里 |

⇒ 需要一个按层组织的消融轴定义，`ablate` 按层选对应的消融形态。

---

## 1. 与现有 P 轴的关系（不要混）

```
P 轴（escalation.py）        本文章节              关系
─────────────────────────  ────────────────────  ──────────────────────
P0 换库                     §2.7 系统/服务层       部分重叠（换实现栈）
P1 融合/布局                §2.3 图/编译层         P1 ⊂ 本文 §2.3 + §2.5
                           §2.5 内存系统层
P2 执行配置                 §2.2 Kernel 层         等价
P3 ISA                     §2.1 指令/硬件层       等价
P4 创新性算法               §2.6 精度/数值层       部分重叠
（P 轴无）                  §2.4 运行时/调度层     **本文独有**
（P 轴无）                  §2.6 精度/数值层完整    **本文独有**
（P 轴无）                  §2.7 系统/服务层        **本文独有**
```

**两条轴不互相消耗**（与 `escalation.py:69` 的「两轴不冲突」同一纪律）：
P 轴晋升不改变本文的层归属，反之亦然。

**注意覆盖缺口**：本文的 §2.4 / §2.6 / §2.7 在 P 轴里**没有对应档位** ——
意味着 `P0–P4` 的调度器永远不会把 agent 推到这三层。这是**已知缺口**，见 §7。

---

## 2. 七层消融轴

每层格式统一：**消融轴 / 典型条件档 / 判据 / 本仓现状**。

### 2.1 指令 / 硬件层（对应 P3）

| 消融轴 | 典型条件档 | 本仓现状 |
|---|---|---|
| 计算单元选择 | CUDA core vs tensor core（`v_mmac`）vs SFU | `compute.mmac_tensor_core` ✅ |
| 快速近似指令 | `expf` vs `__expf`、精确除法 vs 乘逆 | `compute.fast_math_intrinsics` ✅ |
| 访存指令 | 普通 load / `buffer_load` / `ds_read` / async copy | `memory.global_to_lds_async` ✅ |
| 向量宽度 | 32b / 64b / 128b / 256b | `vmem-vector-width`（surfaces）✅ |
| LDS 读形态 | 普通 vs `ds_read_matrix_trans_format` | `memory.ds_read_matrix_layout` ✅ |

**判据**：`isa_probe --expect <指令正则>` 出现次数变化 + PMC 计数变化。

⚠️ **近似指令类消融必须同时报误差指标** —— 性能收益和精度损失成对出现，
只报速度不报误差等于隐藏代价。

**本仓实物证据**：`moe_w8a8_fp8_32x256x128_TN_BF16_UP.co.ISA` 里有
64 条 `v_mmac_f32_16x16x32_fp8_fp8` —— 「计算单元选择」这个轴的实例。

### 2.2 Kernel 层（对应 P2）

| 消融轴 | 典型条件档 | 本仓现状 |
|---|---|---|
| tiling | BM/BN/BK 各档 | `occupancy` transform.candidates ✅ |
| 流水级数 | `num_stages` 1/2/3/4 | `prefetch-depth` ✅ |
| split-K | S=1/2/4/8 | `split_k_streamk` ✅ |
| occupancy / 寄存器压力 | 每 CU 驻留 1/2/3 CTA | `register_pressure_control` ✅ |
| warp 专门化 | 生产者/消费者分工 | ⚠️ 无独立方法 |
| grid 映射 | 线性 / 蛇形 / band | `grid-tail` ✅ |

**交互项最多的一层**：`tile × stage × 寄存器上限` 互相约束
（LDS 预算 = `(BM*BK + BK*BN)*2B*stages ≤ 65536`）。
建议：**关键组合小规模全因子，其余单开关**。

**本仓血的教训**（`roofline.json::pmc_crosscheck`）：
```
lds_bytes_model = 65536  vs  lds_bytes_pmc = 32768   ← 模型与实测差 2 倍
residency_by_lds = 2     vs  residency_by_vgpr = 1   ← 两资源给的驻留档不同
```
⇒ 消融不能只信模型，**必须以 PMC 实测为准**。

### 2.3 图 / 编译层（部分对应 P1）

| 消融轴 | 消融方式 | 本仓现状 |
|---|---|---|
| **融合边界** | 全融合 → 逐算子拆出（每拆一个测一次，画衰减曲线） | `fusion-boundary` ✅ 方法有，**逐拆曲线无** |
| 布局变换 | 有无 layout propagation / 转换点 | `layout-pack` ✅ |
| 调度重排 | 图序执行 vs 拓扑重排 / 关键路径优先 | ⚠️ 无 |
| 常量折叠 / 代数化简 | 逐 pass 开关 | ⚠️ 无（依赖编译器，源码级不可控） |
| 编译期特化 | 动态 shape vs 编译期常量 vs padding 特化 | ⚠️ 无独立方法 |
| Cost model 选型 | 启发式 vs ML vs 穷举（搜索空间也要消融） | ⚠️ 无 |

**融合边界的特殊形态**：消融**不是「删一个」而是「拆一个」**，
且结论是一条**衰减曲线**（拆第 1 个损失多少、拆第 2 个累计损失多少）。
`ablate.py` 现在的 `-no-<method>` 形态表达不了，见 §6。

### 2.4 运行时 / 调度层（P 轴无对应）

| 消融轴 | 典型条件档 | 本仓现状 |
|---|---|---|
| Stream / Graph | 单流 vs 多流 vs `cudaGraph` vs PDL 依赖启动 | ⚠️ 卡里实现了 graph，但**无消融方法** |
| 并发策略 | kernel 串行 / 固定资源分割 / 动态抢占 | ⚠️ 无 |
| 优先级 / 隔离 | green context / MPS 粒度 | ⚠️ 无 |
| 异步化 | 同步发射 vs 异步 + 事件同步 | ⚠️ 无 |

**本仓已有强证据**：`moe-layer-l1/impl.py:10-13` 把 4 个 launch 捕获进一个 CUDA graph：

```
# The four launches are captured into one CUDA graph and replayed.
# At M=2048 ... the graph is worth ~1.6x there; at M=4096 the launches
# hide behind the GPU and the graph is neutral.
```

⇒ **graph 这个轴的消融天然存在**（`impl.py` 的 `_eager()` 就是现成对照组），
但引擎里**没有对应的方法 id**。

### 2.5 内存系统层（部分对应 P1）

| 消融轴 | 典型条件档 | 本仓现状 |
|---|---|---|
| L2 策略 | 默认 vs 持久化窗口（+ 命中率扫描） | `slc-policy` ✅（已证伪 -13%） |
| Cache hint | `__ldg` / streaming hint / evict policy | `memory.cache_policy_glc_slc` ✅ |
| 分配器 | `cudaMalloc` vs 池化 vs 虚拟内存 API | ⚠️ 无 |
| 预取距离 | 提前量 N 档 | `prefetch-depth` ✅（已证伪） |
| 对齐 / 向量化 | stride 对齐 32/64/128B | `memory.aligned_layout_transform` ✅ |

### 2.6 精度 / 数值层（部分对应 P4）

| 消融轴 | 典型条件档 | 本仓现状 |
|---|---|---|
| 量化 | fp8 e4m3/e5m2 / int8 / int4 × 粒度 | `compute.mixed_precision_fp8_bf8` ✅ |
| 近似算法 | 完整 vs 分块近似 | `precision-drop` ✅ |
| 累加精度 | fp16 / fp32 累加器 | ⚠️ 无独立方法 |

**产出形态不同**：不是「快了多少」单指标，而是**误差-性能帕累托曲线**。

**本仓已有决策**：
- `docs/judgment/STANDARDS.md` —— bf16 bit-exact 是硬闸门（用户 2026-11-09 裁定）
- 有损档（bf16 planes）已 defer（用户 2026-10-31 裁定）

⇒ 这层消融**必须带容差裁定**，不能只看速度。

### 2.7 系统 / 服务层（P 轴无对应，且**不在卡内**）

| 消融轴 | 说明 | 本仓现状 |
|---|---|---|
| batch 策略 | static / continuous / chunked prefill | ⚠️ 属推理框架 |
| prefill-decode 分离 | PD 分离 vs 混布 vs 混合 | ⚠️ 同上 |
| 投机机制 | 关 / 开（accept rate 联动看） | ⚠️ 同上 |
| 并发数 / 迭代级调度 | vLLM 式调度器逐特性开关 | ⚠️ 同上 |
| 通信 | TP / PP / EP 逐并行度消融 | ⚠️ 同上 |

**根本约束**：`Plugins/ops` 的 `ablate` 只处理**单算子卡**，
而这张表每项都是**框架级**配置。要么落到 `dcu-inference` 域，
要么作为 ops 卡的「上游约束」记录，**不能假装在卡内消融**。

---

## 3. 开关登记表（消融实验的输入）

> **这是本方案能否落地的关键**：消融实验由**配置驱动生成**，不靠事后补文档。

### 现有可用的开关（`method_registry.json` 31 条 + `surfaces.yaml` 17 条）

| 开关名 | 默认值 | 条件档位 | 层 |
|---|---|---|---|
| `occupancy.tile` | `BM=128,BN=128,BK=64` | BM 256/128/64、BN 128/256 | §2.2 |
| `occupancy.stages` | `2` | 1/2/3/4 | §2.2 |
| `occupancy.num_warps` | `8` | 4/8/16 | §2.2 |
| `split-k.S` | `1` | 1/2/4/8 | §2.2 |
| `graph.enabled` | `True` | True/False（`impl.py` 有 eager 对照） | §2.4 |
| `precision.dtype` | `bf16` | bf16/fp8-e4m3/fp8-e5m2 | §2.6 |
| `precision.accum` | `fp32` | fp16/fp32 | §2.6 |
| `slc.policy` | 默认 | 默认/持久化窗口 | §2.5 |
| `lds.read_form` | 普通 | 普通/`matrix_trans_format` | §2.1 |

### 缺口（有轴无开关）

| 层 | 缺的开关 |
|---|---|
| §2.1 | 向量宽度、快速近似指令（需编译期开关） |
| §2.3 | 融合边界逐拆、调度重排、cost model |
| §2.4 | stream 模式、异步化、green context |
| §2.5 | 分配器、cache hint |
| §2.7 | 全部（不在卡内） |

---

## 4. 方法论（决定结论可不可信）

**这七条不是建议，是本仓已踩过坑的纪律。**

### ① 分层做，不要跨层混
一次消融只动**一层的一个开关**，其余层固定。否则交互效应分不清。

反例（本仓真实）：`task.md` 说「BK=32 反而慢 2.2%」——
但那次同时降了 LDS 又改了 stage，**无法判断是哪个导致的**。

### ② 区分「单开关收益」和「组合收益」
报告时标注**交互项符号**（正/负协同）。负交互组合**重点标出**——
那是「两个改动单独都赚，合起来亏」。

### ③ 收益区间意识
每个结论附「**在什么负载/形状下成立**」。**batch 扫描是必选项** ——
`impl.py` 自己写着：graph 在 M=2048 worth ~1.6x，在 M=4096 neutral。

### ④ 统计纪律
- 随机顺序（ABBA，不能固定 A 先 B 后）
- 独立进程（一双测一个进程）
- 丢预热（本仓用 10 次）
- bootstrap 置信区间
- **小于噪声的收益报「无显著差异」而不是报数字**

本仓实现：`loop.py::_significant()`（3×MAD 门）。

### ⑤ 冻结 + out-of-sample
调出来的组合在**留存负载**上复验，防止「消融表是看着结果挑出来的」。

### ⑥ 脏窗口不可测
`bench/ab.py` 的 `preflight` 检查 HCU 占用；**没干净卡就拒绝测**
（不是加 `--skip-preflight`）。实测今天 8 张卡全 100% 时被正确拦住。

### ⑦ 归因不等于收益
`ablate` 的产出是「哪个改动贡献了多少」，**不是「下一步该改什么」**。

---

## 5. 产出形态

### ① 贡献分解表

| 优化 | 层 | 贡献 ms | 占总收益 % | 形状 | 交互 |
|---|---|---|---|---|---|
| 去 clone | §2.4（发射/拷贝） | 0.006 | 12% | pub-2048 | — |
| 融合 gate | §2.3 | … | … | … | 与 swiglu 正协同 |

### ② 帕累托曲线
- **精度-性能**：§2.6 的产出形态
- **延迟-吞吐**：§2.7 / §2.4 的产出形态

本仓已有帕累托数据点（`roofline.json`）：
```
achievable_tf = 133.7 (grid bound) / 90.0 (occupancy bound)
measured_tf   = 89.67              ← 贴着 occupancy 上限
```

---

## 6. 与现有代码的接线

### 现状
```python
# ablate.py:245 —— 只能表达一种消融
def ablation_tags(champion_tag, methods):
    return ["%s-no-%s" % (champion_tag, m["id"]) ...]
```

### 建议扩展（**未实现，等拍板**）
```python
ABLATION_KINDS = {
    "remove":    "<champion>-no-<method>",    # §2.2：删掉这个改动
    "toggle":    "<champion>-<axis>=<value>", # §2.4/§2.5：开关切档
    "split":     "<champion>-split-<k>",      # §2.3：拆第 k 个
    "precision": "<champion>-<dtype>",        # §2.6：精度档位
}
```

**为什么现在不实现**：
1. `toggle`/`split` 需 `_common.VARIANTS` 支持**参数化变体**（现只有静态名）
2. `split` 需内核拆分能力（`impl.py` 是 4 个 launch，天然可拆）
3. 每条都要在 `run` 的门禁里加对应判据

### 与 `nextstep` 的关系
ablate 分支（2026-12-04 修）已在 `all_missing` 时改推 `implement`
（造消融件），不再死循环。接上 `ABLATION_KINDS` 后应按**轴类型**给不同提示。

---

## 7. 待办

| # | 事项 | 阻塞 |
|---|---|---|
| 1 | **P 轴补 §2.4 / §2.6 / §2.7 档位** | 调度器现在永远推不到这三层 |
| 2 | `ABLATION_KINDS` 落地 | 需参数化变体支持 |
| 3 | §2.3 融合边界**逐拆曲线** | 需内核拆分 + 多次测量编排 |
| 4 | 开关登记表 → 配置驱动生成实验 | 需先定 schema |
| 5 | §2.7 服务层归属 | **需业主裁定** |
| 6 | `graph` 轴（§2.4）登记成方法 id | `impl.py` 已有 eager 对照，只差登记 |

### 需业主裁定

| 问题 | 选项 |
|---|---|
| §2.7 服务层要不要进 ops 引擎？ | A 不进（归 `dcu-inference`）／B 进（只记配置，不消融算子） |
| §2.3 融合边界逐拆要不要现在做？ | A 现在（能出衰减曲线）／B 等参数化变体就绪 |

---

**版本**：v1 / 2026-12-04
**依据**：`escalation.py:55`（P 轴）、`method_registry.json`（31 方法）、
`surfaces.yaml`（17 攻击面）、`ablate.py:245`（现有消融形态）
