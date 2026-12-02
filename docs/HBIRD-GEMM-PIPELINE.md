# HBIRD-GEMM 流水线手册 —— 总结 + 快速索引

> **来源**：业主对 `/workspace/hbird-gemm` 的完整分析（2026-12-02），本文落地成文档。
> **所有行号已核实**（见 §11 的「核实记录」）。
> **用途**：① 快速查「某个机制在哪、数值多少」② 讲清 `8×重读 / 同步 / epilogue` 三个概念
> ③ **对我们 MoE 有什么直接用得上的**（§10）。
>
> **它是什么**：一个**带宽利用率被抠到 90.8%** 的 decode GEMM 实现的完整设计推演。
> **它不是什么**：不是能直接抄的代码（HIP + 手写汇编 + 特定 tile），是**设计约束链的解法样本**。

---

## 0. 一句话结论

> decode 形状下算术强度只有 **60–243 FLOP/B**，本机平衡点是 **367 FLOP/B**
> （686.5 TF ÷ 1870 GB/s）→ **本质是带宽问题，不是算力问题**。
>
> 整套流水线的目标只有一个：**让权重流（B）以接近 HBM 流式峰值的速率、只读一遍地流过，
> 把 A 的 8 倍重复读、同步、epilogue 全部藏进这条流里。**
>
> M≤32 时 gate_up 做到 **1699 GB/s payload = 90.8%**（kernel-only **93.9%**）。

---

## 1. 快速索引：我想知道什么，去哪看

| 我想知道… | 看本文 | 原文位置（已核实） |
|---|---|---|
| 单 CTA 的 k 维流水怎么写 | §3 L1 | `kernels/prefill256_fp8.hip:154-188`（BODY 宏）、`:259-271`（prologue+loop）|
| 为什么用 3 个读 buffer 而不是 2 或 4 | §4.3 | `prefill256_fp8.hip:36-43`（注释里就写着 2.171→2.106 ms）|
| tile 为什么是 256×256、1×8 分波 | §6 约束链 | `docs/DESIGN.md:327-328` |
| B 流 1171→1545 GB/s 怎么来的 | §5 ① | `DESIGN.md:475`、`:798`（粒度表 1280/640/…/16 KB）|
| 1 CTA/CU 到底亏多少 | §6 | `DESIGN.md:970-986`（**＋586 µs，＋27.5%**）|
| epilogue 怎么从 0.203 降到 0.10 ms | §3 L4 | `DESIGN.md:147-165` |
| split-K 什么时候值得 | §3 L4 | `DESIGN.md:1204+`（Phase 11）、`decode_common.cuh:69-73,140-214` |
| 分母 1870 和 1687 能不能混 | §9 | `DESIGN.md:2142-2148`（**不能，混了虚高约 11%**）|
| 什么形状下它已经不是带宽瓶颈 | §9 | `DESIGN.md:1020-1042`（M=128，75.5%）|
| **对我们的 MoE 有什么用** | **§10** | — |
| 术语（stage/in-flight/RAW/WAR/plane/ksum…）| §8 | — |

---

## 2. 四层流水总览

「流水线」不是某一个循环，而是**四层叠起来**：

```
┌─────────────────────────────────────────────────────────────────┐
│ L2  pack 层：把「几百条私有流」变成「少量长流」                   │
│     A pack（每次调用，3.2–6.8 µs）   B pack（每权重，缓存 wsB）   │
├─────────────────────────────────────────────────────────────────┤
│ L1  单 CTA 的 k 维软件流水（核心）                                │
│     A: global → LDS 直搬（不经过 VGPR）                          │
│     B: global → VGPR 直搬（永不碰 LDS、不过 barrier）             │
│     3 个 A 读 buffer，领先 2 步，每读 32 行 sub-quarter           │
│     每 128-k 一次 barrier（不是每 64-k）                          │
├─────────────────────────────────────────────────────────────────┤
│ L3  网格 / plan 层：让 HBM 吃到 2 CTA/CU                          │
│     均衡网格（每 CU 17 个 32 列 band）                            │
│     bf16 用两段 launch（peel + 尾 launch）                        │
├─────────────────────────────────────────────────────────────────┤
│ L4  尾处理：epilogue / split-K / ksum                             │
│     epilogue: LDS 往返把 8 B store 加宽成 64 B 一行               │
│     split-K: 只买并行度，不重读 B；ksum 一次性缩放+舍入           │
└─────────────────────────────────────────────────────────────────┘
```

**核件（kernel）之间的流水**（容易被忽略）：

```
A pack (per call) ─┐
B pack (per weight, cached) ─┼→ GEMM (split slices, 1 或 2 launch) → ksum (thin-N)
                   ┘
```
- B 打包按权重缓存（`wsB`），A 打包每次调用一次 → 所以 **prod 与 kernel-only 分两列报**
- A pack 单独 launch 有 **7–9 µs 固定成本**，文档明确它应 **fuse 进产生 activation 的地方**
- bf16 的 `o_proj` 用 **depth-2 B prefetch（四槽 ring）**：77.7→73.9 µs，**只对 o_proj 开**，其它形状负收益

---

## 3. 逐层展开

### L1 · 单 CTA 的 k 维软件流水（核心）

范式在 `kernels/prefill256_fp8.hip:154-271`，decode 五个 tile 共用同一套
（`decode128_fp8.hip:87-107`、`decode_common.cuh`）。

```
prologue:  COPY_K(0) → A stage0 ;  BLOAD(0) → B slot0 ;  vmcnt(0) ;  __syncthreads()

loop kk（每轮吃两个 64-wide k-block = 128 k）:
  BODY(ST=0, NX=1, k):
    COPY_K(k+1)  → stage1        # 下一块的 A 用 global→LDS 直搬
    BLOAD (k+1)  → slot1         # 下一块的 B 直搬 VGPR
    RD_A(0..7) 与 SQ_MMAC(0..7) 交错
      # 每读一个 32-row sub-quarter(8 dwords) 就喂 8 个 mmac
      # s_waitcnt lgkmcnt(2) 保持 2 个 LDS 读在飞
    lgkmcnt(0) ; vmcnt(0) ; __syncthreads()   # 每 128-k 只一次 barrier
  BODY(ST=1, NX=0, k+1): 同理
```

**四个关键点**：

1. **A 走 LDS，且是 global→LDS 直搬**（`buffer_load_dwordx4 ... offen lds`，`prefill256_fp8.hip:227-237`），
   **不经过 VGPR 中转**。
   因为 1×8 分波下 8 个 wave 每个都要读全部 256 行 → 一个 CTA 每 k-block 要发 **128 KB 的 LDS 读**
   （全 GEMM 16.8 GB，是 A 的 8 倍）。**LDS 是唯一付得起 8 倍重复读的路径** ——
   直读 global 实测 **4.403 ms**，pin 到 L1 也要 **3.749**（`DESIGN.md:103-108`）。

2. **B 直进 VGPR，永远不碰 LDS、不过 barrier**。
   每个 wave 独占 32 列，B band 不相交 → **零 B 重复**。B 按 mmac fragment order 打包，
   每 lane 每 k-block 的 32 B 是连续的两条 16 B load（`prefill256_fp8.hip:239-251`）。

3. **细粒度 A 读流水：不是「双缓冲」就完事**。
   早期用 2 个读 buffer 时，第 s+1 步的读会打到第 s 步 mmac 还在消费的 buffer → **WAR stall**，
   LDS 读全暴露在 8 个 in-flight mmac 后面。
   改成 **3 个读 buffer、领先 2 步、每次读 32 行 sub-quarter（8 dwords）**，
   24 dwords 反而比原来 32-dword 双缓冲**更省寄存器**（`prefill256_fp8.hip:36-43`；
   **2.171 → 2.106 ms**；4 buffer 无增益 2.109）。

4. **一个 barrier 覆盖 2 个 k-block / 128 k**，256 行 tile 每 wave 每 barrier 做 64 个 mmac。
   barrier 在 gfx938 上不可再降（无 named/async barrier），成本在于 8-wave CTA
   把两个 wave 锁在同一个 SIMD 上。

> **本质**：生产者在循环顶部先发、消费者在上一级 stage 上算，同步只发生在 128-k 边界。

### L2 · pack 层（让 copy 免费）

| pack | 做法 | 效果 |
|---|---|---|
| **B pack 交织** | 从 group-major 改成 **k-block 交织**：每个 256 列组的同一个 k-block 在内存里连续 | 同网格同字节，只换地址映射 → **B 流 1171 → 1545 GB/s**（`prefill256_fp8.hip:70-88`）。粒度 1280/640/…/16 KB = 1171/1277/…/1545，**最细一档最优** |
| **A pack** | 让一个 wave 的 64 lane 读 **1024 连续全局字节**，1:1 映射到 1024 连续 LDS 字节 | 不打包、直接用 raw A 偏移 → 同一条指令变成 16×64 B、相隔 8192 B 的碎片，copy 从「完全隐藏」变成 **~0.73 ms 暴露流量**（`DESIGN.md:267-287`）。pack 本身 1.25 TB/s，已贴流式峰值 |

### L3 · 网格 / plan 层（HBM 要 2 CTA/CU 才饱和）

- **时间按 64 CTA 一轮量化**，136 个 tile 塞不进 128 个常驻槽位（64 CU × 2 CTA/CU）
  → 半机跑第二轮
- **均衡网格**把每个 CU 调成正好 17 个 32 列 band（每 CTA 8/9 band）：
  M=128 gate_up **158.9 → 133.0 µs**（kernel-only 155.3→129.0），核心 **396 → 547 TF**（`DESIGN.md:1240-1250`）
- **bf16 侧用两段 launch**：先 peel `floor(nb/64)*64` 个 band（S=1），余数用 `S=64/r` 的尾 launch，
  **两个 launch 都不付残缺轮**（`docs/bf16.md`）

### L4 · 尾处理

**epilogue**

1×8 split 下每 lane 每 fragment 只有**一行 4 个 bf16（8 B）**。
直写只有 **660 GB/s，0.203 ms** —— 就是当时整个差距。
做法：先把缩放结果写进 wave-private **2 KB LDS slab**（借用已死的 A stage，**无需 CTA barrier**），
再一次 `lgkmcnt` 后按 **4 lane × 16 B = 64 B 一行**发 store → **0.203 → 0.10 ms**。

> **实验结论很重要**：赢的是「**先算完再批量发**」这个结构，**不是 16 B 宽度本身**
> （三种写法的 store 指令数完全相同，`DESIGN.md:147-165`）。

**split-K**

thin-N（down / o_proj）只有 20–80 个 n-tile，**K 是唯一自由维**。
split 把 K 切片写 **fp32 planes**，`ksum_kernel` 求和、一次性缩放+round 成 bf16
（`decode_common.cuh:69-73,140-214`）。代价只有 planes 流量，**s=1 与 s>1 逐位相同**。
plan 用三条上界把 s 卡在实测最优（`DESIGN.md:634-680`）。

---

## 4. 三个核心概念（业主特别要求讲清）

### 4.1 概念一：8 倍重复读（A 的 8× duplication）

**它指的不是 8 次 DRAM 读，是 8 次 LDS 读。**

```
每个 k-block:
  global → LDS：  A[256,64] 只搬 1 次，16 KB（fp8）
  8 个 wave 各自从 LDS 读完整 256 行：  16 KB × 8 = 128 KB LDS 读
```

累计到 8192³：
- A 本体 64 MB
- 每个 N-tile 的 CTA 都要读同一份 A 行块，32 个 N-tile → **全局读约 2 GB（32×）**
- 再乘 8 个 wave → **16.8 GB 的 LDS 读流量**

**为什么明知重复还要这么干**：另一个选择（按行切，每 wave 32 行 × 全部 256 列）会让 **B 重复 8 次**。
而 B 是权重流，decode 阶段真正的大头（M≤128 时 B 占 payload 90%+）。
**宁可重复小的、可缓存的 A，也绝不重复大的、要流式读的 B。这是整个设计的第一性取舍。**

同理 A 必须走 LDS：它是那个「搬一次、广播 8 次」的共享缓冲。

### 4.2 概念二：同步（两件完全不同的事）

**① `s_waitcnt`：单个 wave 等自己的内存操作**

- `vmcnt(n)`：等全局内存，最多允许 n 个未完成
- `lgkmcnt(n)`：等 LDS，最多允许 n 个未完成

只管**当前 wave 自己**，不跨 wave。用途是控制在飞的操作数
（`lgkmcnt(2)` = 保持 2 个 LDS 读还没回来就去算）。

**② `__syncthreads()` / `s_barrier`：整个 CTA 的会合点**

A 的 global→LDS 拷贝是 512 线程合作完成的。wave 0 的 mmac 要用的数据，
可能是 wave 3 搬进来的。所以必须有 CTA 级会合，保证：

- **RAW**：拷贝完成之前，任何 wave 不能读这个 stage
- **WAR**：所有 wave 读完当前 stage 之前，下一块拷贝不能覆盖它

**为什么 barrier 贵**：8-wave CTA 把 2 个 wave 放在同一个 SIMD 上，
barrier 要等最慢的 wave，同 SIMD 上另一个 wave 也跟着停。
实测 64 个 barrier 值 **0.163 ms**；同样指令流在 4-wave CTA 上只要 **0.059 ms**。

**③ 还有一个「寄存器级 WAR」—— 它才是 A 读流水的由来**

即使没有 CTA barrier，单个 wave 内部也有冲突：2 个读 buffer 时，
第 s+1 步的 RD_A 要写回第 s 步 mmac 还在读的 buffer → 硬件记分牌让这条读等到
8 个在飞 mmac 消费完才发，读延迟完全暴露。改成 **3 buffer、领先 2 步**后冲突消失。

> **小结**：同步 = 用「等」换取「正确」；流水的艺术是让「等」尽量少、尽量被别的活盖住。

### 4.3 概念三：epilogue

K 循环结束时，每个 lane 的寄存器里躺着 **128 个 fp32 累加值**。epilogue 要做：
乘 per-token scale、四舍五入成 bf16、写 C、如果是 split-K 切片则写 fp32 plane。

**为什么它天然容易慢**：

1. **没有计算可以藏它了** —— k-loop 里 store 可以躲在 mmac 后面；epilogue 是最后一段，
   所有 CTA 几乎同时到达，形成一条暴露的尾巴
2. **fragment 布局不友好** —— 1×8 split 下每 lane 每 fragment 只有一行 4 个 bf16（8 B）
3. **split-K 的 epilogue 更重** —— 每切片写一份 fp32 plane，ksum 再读回，
   等于 2s 份 plane 流量 + 一个独立 kernel。窄 N 形状里能占整个 cell 的 **35–39%**

---

## 5. 带宽利用率的六个来源

| # | 机制 | 数字 |
|---|---|---|
| ① **打包布局** | B 从 group-major 改 k-block 交织，只换地址映射 | **1171 → 1545 GB/s** |
| ② **A 打包让 copy 免费** | 64 lane 读连续 1024 字节 → 1:1 映射到 LDS | 不做则暴露 **~0.73 ms**；pack 本身 1.25 TB/s |
| ③ **不重读**（A 的 8× 落在 L2）| 一次 51200×5120 launch 读 263.7 MB、写 13.1 MB，payload 275.9 MB | A 的重复读 **82% 命中 L1**，其余 L2，**没有一字节落到 DRAM** |
| ④ **常驻度与网格** | HBM 要 **2 CTA/CU** 才饱和；均衡网格；两段 launch | 158.9→133.0 µs；396→547 TF |
| ⑤ **split-K 只买并行度** | K 切片写 fp32 plane，ksum 求和 | 代价只有 planes 流量；s=1 与 s>1 **逐位相同** |
| ⑥ **epilogue LDS 往返** | 先写 2 KB wave-private slab，再 64 B 一行发 store | **0.203 → 0.10 ms**（赢在结构不是宽度）|

---

## 6. 约束链：为什么是这个形状（不是随便选的 tile）

```
64 KB LDS/CU、32 KB/CTA → 2×16 KB stage（BK=64）、2 CTAs/CU
        ↓
768 VGPR/SIMD、4 wave/SIMD → 累加器 128 f32/lane → tile 256×256
        ↓
wave split 1×8 → A 读重复 8×
        ↓
barrier 数由 stage 数决定，成本是「两 wave 共 SIMD」的锁，不可删
```

**关键代价**：**1 CTA/CU 实测贵 27.5%**（`DESIGN.md:970-986`：**＋586 µs**，
核心从 516 TF 掉下来）。
**第二块 CTA 藏的不是 epilogue，是整条流水。**
所以任何「更大 tile 换更少 wave」的方案，**必须先还回 27.5%**。

---

## 7. 时间账本（8192³）

| 项目 | 时间 | 对应概念 |
|---|---|---|
| mmac 纯发射下限 | 1.6017 ms | 算力上限（686.5 TF）|
| + C store | +0.206 ms | epilogue 的暴露部分 |
| + barrier | +0.217 ms | 同步成本 |
| + A 的 LDS 读 | +0.131 ms | 8× 重复读的代价 |
| **重叠后实际** | **≈ 2.01 ms** | 流水把它们盖住一部分 |

**decode 形状的账本不同**：算力不是瓶颈，**B 的 DRAM 流**才是。
所以那里的「利用率」指 **payload 带宽利用率**：
- M≤32：gate_up **1699 GB/s = 90.8% of 1870**（kernel-only 93.9%）
- M=128：**75.5%**，此时瓶颈变成**网格量化和 epilogue 尾巴**，不再是带宽

---

## 8. 术语小词典

| 术语 | 含义 |
|---|---|
| **CTA / CU / wave / SIMD** | CTA = 线程块（512 线程 = 8 wave）；CU = 计算单元（本机 64 个）；wave = 64 lane 锁步执行单元；SIMD = CU 内 4 条执行通道 |
| **stage / 双缓冲** | LDS 里为 A 准备的两块；一块在算、一块在搬 |
| **prologue** | 主循环前的预热：搬第 0 块 A/B，等完，同步一次 |
| **in-flight** | 已发射未完成的内存操作；`waitcnt` 控制允许几个在飞 |
| **RAW / WAR** | 读后写 / 写后读冲突；流水线要避免「读没到的数据」和「覆盖还在读的 buffer」|
| **split-K** | 把 K 切 S 段并行，各写一份 fp32 plane，最后 ksum 求和；**只为买并行度** |
| **plane / ksum** | split-K 的中间结果缓冲 / 汇总 kernel（同时做缩放和一次性 bf16 舍入）|
| **payload** | `M*K + N*K + 2*M*N`：A 读一次 + B 读一次 + C 写一次的最小字节数 |
| **util A** | 实际 payload GB/s ÷ **1870 GB/s** |
| **L2-resident** | 数据小到能常驻 L2，重复读不落到 DRAM |
| **算术强度 / 机器平衡点** | FLOP/byte；本机 686.5 TF ÷ 1870 GB/s ≈ **367 FLOP/B** |
| **常驻槽位 / occupancy** | 一个 CU 同时能放几个 CTA；这里 **2–3** 个，**低于 2 个 HBM 就喂不饱** |

---

## 9. 实测边界（避免把「极致」说过头）

| 形状 | 数值 | 此时瓶颈是什么 |
|---|---|---|
| **M≤32** | gate_up **1699 GB/s = 90.8%** payload（kernel 93.9%）| 真正的「贴着流式峰值」|
| **M=128** | **75.5%** | **不是带宽** —— 是网格量化 + epilogue 尾巴。窄 cell（qkv/o_proj）的损失 **35–39%** 来自 **split-K epilogue 往返**，不是 mmac 核（`DESIGN.md:1020-1042`）|

**分母必须一起报**：

- bf16 用 **1870 GB/s**（流式读，denominator A）
- fp8 打包 fragment 探针自己的上限是 **1687 GB/s**（denominator B，90.2% of A）
- **两个不能混算，混了会虚高约 11%**
- 换算：`% of A = 0.902 × % of 1687`；**不要把数字在两者之间搬**（`DESIGN.md:2142-2148`）

---

## 10. ★ 对我们 MoE 的直接启示

我们 MoE 的 gemm1 现状：**LDS 64 KB → 1 CTA/CU**，`binding=occupancy`，
`layer=implementation`（`roofline.json` 实测残差 0.4%）。

### ⚠️ 10.0 先更正：PMC 实测推翻了下面 §10.1 的结论（2026-12-02 20:16）

真跑 `hipprof --pmc` 采到我们自己的 kernel，**限制项是 VGPR，不是 LDS**：

| kernel | lds 实测 | arch_vgpr | wgr | 按 LDS 驻留 | 按 VGPR 驻留 | 限制项 |
|---|---|---|---|---|---|---|
| `_gemm1_swiglu` | **32768 B** | **80** | 512 | **2 CTA** | **1 CTA** | **VGPR** |
| `_gemm2` | **32768 B** | **84** | 512 | **2 CTA** | **1 CTA** | **VGPR** |
| `_gate_route` | 12288 B | 80 | 128 | 5 CTA | 6 CTA | LDS |
| `_combine` | 0 | 36 | 256 | — | 7 CTA | — |

算术（每 CU：LDS 65536 B / VGPR 65536）：
- `_gemm1`：按 LDS `65536 // 32768 = 2`；按 VGPR `65536 // (512 × 80) = 1`
- **→ 要 2 CTA/CU，VGPR 必须从 80 降到 ≤64**（512 × 64 × 2 = 65536 刚好）

**四条被推翻的结论**：

1. **模型高估 LDS 一倍**：`(BM*BK + BK*BN) × 2B × stages` 算出 65536，
   实测 **32768**。Triton 实际没占那么多。
2. **§10.1 的「B 挪出 LDS → 2 CTA/CU」不成立**：LDS 已经 32KB 且本来就能放 2 CTA。
   而且 B 进 VGPR 会让 VGPR 压力**更大**，方向反了。
3. **gemmstudy 的「B 直入 VGPR 不进 LDS」**：LDS 那一半已不成立；VGPR 那一半起反作用。
4. **opt 的「BK=32 更慢」反而被解释了**：降 LDS 不解决 VGPR 瓶颈。

**正确方向**（方法目录里的对应项）：
- `compute.register_pressure_control`（**VGPR/SGPR 压力控制**）← 现在的第一候选
- `memory.lds_bank_conflict`（实测 `SQ_LDS_BANK_CONFLICT=75776` 不低）
- `latency.waitcnt_pipeline`（`SQ_WAIT_INST_LDS` 是 `GRBM_COUNT` 的 19.5 倍）

**hbird 的教训仍然有效，但要用对地方**：它的 32KB/CTA → 2 CTA/CU 这条是真的，
只是**我们已经在 32KB**，卡在 VGPR —— 而 hbird 的 768 VGPR/SIMD × 4 wave 预算
恰好是"用 VGPR 换 A 读重复"的设计，跟我们属于**同一个约束下的不同取舍**。

---

### 10.1 最直接的一条：B 不该进 LDS（**已被 §10.0 推翻，保留作为推理记录**）

| | hbird | 我们（Triton MoE gemm1）|
|---|---|---|
| A | 进 LDS（global→LDS 直搬）| 进 LDS |
| **B** | **直进 VGPR，永不碰 LDS** | **进 LDS** |
| LDS 占用 | 2 stage × 16 KB = **32 KB** | A 16KB + B 16KB per stage × 2 = **64 KB** |
| 驻留 | **2 CTA/CU** | **1 CTA/CU** |

**如果把 B 从 LDS 拿掉，我们 LDS 从 64 KB 降到 32 KB → 就能到 2 CTA/CU。**
而 hbird 实测 **1 CTA/CU 贵 27.5%** —— 这就是我们的损失上限。

> **但注意**：opt 之前试过 BK=32（LDS 32KB）**反而慢 2.2%**。
> 区别在于：BK=32 是**缩小 tile**，hbird 是**同样的 tile、把 B 挪出 LDS**。
> 两者 LDS 都到 32KB，但一个减了计算量/增加了迭代次数，一个没有。
> **这就是「换实现形态」而不是「调参数」的区别。**

### 10.2 其次：epilogue 的 LDS 往返

我们的 `combine` 段 + `gemm2` 输出，可能正处在「store 窄、被依赖链串起来」的状态。
hbird 的做法（先写 wave-private LDS slab，再批量发宽 store）**可以借鉴到 Triton 的 epilogue**：
Triton 的 `tl.store` 布局对不齐时会有类似问题。

**关键**：赢的是「**先算完再批量发**」这个结构，不是 16 B 宽度本身。

### 10.3 可以试着量一下的：每 128k 一次 barrier

hbird 每 **128-k** 一次 barrier（两个 k-block 合一个）。
我们 Triton `BK=64, num_stages=2` 大概率是**每 64-k 一次** → barrier 数是它两倍。
Triton 不直接暴露 barrier，但 `num_stages` 和 `BK` 的组合会影响这个比例。

**→ 用 PMC 的 `SQ_WAIT_INST_LDS` / barrier 相关计数验证，而不是猜。**

### 10.4 网格层：我们的 320 CTA 够，但每 CU 只驻留 1

- 我们真实 launch **320 CTA / 64 CU = 5 waves**，**每 CU 1 CTA 驻留**
- hbird 的教训：**低于 2 CTA/CU HBM 就喂不饱**；均衡网格能到 396→547 TF
- **→ 我们的方向不是「加 CTA」，是「让每 CU 驻留 2 个」**（= 降 LDS）

### 10.5 什么不能直接搬

| 不能搬 | 原因 |
|---|---|
| 手写汇编 / `buffer_load_dwordx4 ... offen lds` | 我们是 Triton，没有这个控制力 |
| 256×256 tile + 1×8 分波 | 由 VGPR 约束链推出来的，我们的 tile 是 128×128 |
| 两段 launch / peel | 需要我们自己控制 launch 边界（`advance.py` 层面可行）|
| pack 交织 | 需要改权重内存布局（我们权重是外部给的，不一定能改）|

### 10.6 一句话

> **我们的 gemm1 卡在 1 CTA/CU，hbird 给了两个同构的证据：
> 「B 挪出 LDS」能到 2 CTA/CU；「1 CTA/CU 贵 27.5%」是我们的损失上限。
> 而我们已经试过的 BK=32 之所以没用，是因为它缩的是 tile，不是 LDS 归属。**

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
| 一页版图（六机制 + 数据）| `docs/architecture.html`（1287 行，66 KB）| ✅ |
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
- `Plugins/ops/references/implementations/registry.yaml` 的 hbird 条目加 `pipeline_doc: docs/HBIRD-GEMM-PIPELINE.md`
- `op-optimize/references/implementations/STUDY-METHOD.md` 的"结构六字段"里补一条「流水层级」
