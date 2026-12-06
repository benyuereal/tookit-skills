# auto-iteration case 索引（11 个完整案例）

> 2026-12-06 文档收敛：原 11 个 `cases/*/README.md` + `cases/knowledge-audit.md`
> （合计约 1,490 行）**合并成这一份索引**；原文逐字归档到
> `updates/archive/skills-2026-12-06/cases/`，需要复现细节时按下面的链接查原文。
> 每个 case 目录里的 `bench.py` / `stage_timing.py` / `results/` / `reproduce.sh` 等
> **原位保留、命令可复跑**——本索引只压掉重复叙述，不删可执行资产。
>
> 读法：先看「问句」判断像不像自己的场景 → 看「关键结论」拿到可迁移的判据 →
> 需要抄格式/复跑时读归档原文与脚本。**案例的结论都带「未测定项」**：没测过的不许当结论用。

## 总表

| # | 一句话 | 关键结论（数字均为本机实测） | 复跑 |
|---|---|---|---|
| 001 | SwiGLU 融合 vs 分拆 | 融合 1.5696 ms vs 分拆 3.5242 ms = **2.25×**；达成率 0.46 ⇒ 没到顶 | `bench.py` |
| 002 | MoE pipeline 段级拆解 | 两个 GEMM 占 89.2%（P 档）；段占比先于优化；融合/重叠三条路各被证伪 | `stage_timing.py`、`stage3_overlap.py`、`stage4_shared.py` |
| 003 | rope 带宽只有峰值两成 | 根因=每线程连续字节太少（向量宽度不足）；放大规模/固定开销/freqs 开销均排除 | `bench.py` |
| 004 | MHA prefill 的上限 | 达成率随 S 从 0.31 升到 0.62；GQA 砍 KV 读 4× 只快 3.6% ⇒ **瓶颈在算力侧** | `bench.py` |
| 005 | bf16 GEMM 的 M 拐点 | 小 M 访存受限、大 M 达峰 0.78~0.87；`torch.mm` 比 `F.linear` 稳定快 8~10% | `bench.py` |
| 006 | MLA 吸收式 decode | 达成率是 KV 长度/batch 的函数：短 KV 0.07~0.12、长 KV+大 B 到 0.35 | `bench.py` |
| 007 | MLA 非吸收 vs 吸收式 | 等 FLOPs 下 flash_attn 快 **4.54×**；吸收式分步做 prefill 慢 5.70× | `bench.py` |
| 008 | paged decode 上限 | flash_attn decode 只到 0.01~0.03 of peak，比 MLA 吸收式差一个数量级 ⇒ 不适合当 primary | `bench.py` |
| 009 | top-k block 选择 | 数据量 ≪ launch 开销 ⇒ 判据换「离 launch 地板多远」；实测 0.77~1.06× launch，已无空间 | `bench.py` |
| 010 | FP8 GEMM 上限 | hipBLASLt 无方案、aiter opus 有；49.8 TF / nominal 560 TF = **8.9%**，约 11 倍空间 | `bench.py` |
| 011 | launch 成本不是常数 | 真空 launch **10.6 µs**，`constants.yaml:43 µs` 实际对应 grid=8192；高估 4 倍 | `bench.py` |
| — | 知识层价值审计 | 知识层参与 7/11（64%）关键决定，主要价值是**防方向性错误** | 原文归档 |

> 复跑统一在仓库根：`python3 Plugins/ops/skills/auto-iteration/cases/<case>/<脚本>`。
> 各 case 的完整叙述（分轮表格、口径推导、未测定清单）见归档原文。

---

## 001 · SwiGLU 融合 vs 分拆 —— 场景驱动的完整优化链

**问句**：「场景 → 优先攻击面 → 实测 → 结论」整条链怎么走通？

**关键结论**：

- 先判场景 `bandwidth-bound` → 攻击面 `fusion-boundary` → 定位 `lightop.FuseBiasSwiGLU`；
- 融合 1.5696 ms vs 分拆 3.5242 ms = **2.25×**，3×MAD 显著；
- 分母按访存比选：读 2 : 写 1 ⇒ 用 copy 峰值 1125 GB/s（不是只读 1728）；
- 达成率 0.46 ⇒ **没到顶**，下一个攻击面已列出（vectorize-width / coalesce-check）；
- 坑：25MB buffer 测带宽得到 4571 GB/s 是 L2 假象 —— 带宽数字必须 ≥1GB buffer。

**原文**：[001-swiglu-fused-vs-split/README.md](../../../../../updates/archive/skills-2026-12-06/cases/001-swiglu-fused-vs-split/README.md)
· 脚本：[001-swiglu-fused-vs-split/](001-swiglu-fused-vs-split/)

## 002 · MoE pipeline 段级拆解（MegaMoE 式融合的可行性排查）

**问句**：MoE 整层能不能收进一个持久化算子、消掉中间落盘？先要什么数据？

**关键结论**：

- **先要段占比，不是优化**：P 档 gate_up 47.8% + down 41.4% + combine 6.8%；
- 融合三个入口全不可用；重叠只有真 DMA 引擎能成立（D2D copy 不成立）；
- 共享专家并发实测 **0.0% 重叠**，「做了也没用」；
- 拐点 M* 的分段路径可测、融合侧不可用 —— 结论按档位分开写；
- 坑：同一轮里把「没做」写成「做了没用」会被审计打回（原文 §4）。

**原文**：[002-moe-pipeline/README.md](../../../../../updates/archive/skills-2026-12-06/cases/002-moe-pipeline/README.md)
· 脚本：[002-moe-pipeline/](002-moe-pipeline/)

## 003 · rope 的带宽只有峰值两成 —— 追根因

**问句**：rope 实测 360 GB/s（0.21 达成率），根因是什么？能不能修？

**关键结论**：

- 根因 = **每线程连续处理的字节太少**（向量宽度不足）：带宽随 D 近似线性 189→346→561；
- 排除固定开销（放大 S 不改善）、排除 freqs 开销（占主字节 0.008）；
- 同字节 copy 能到 1271 GB/s ⇒ 是访问模式问题不是内存系统问题；
- 修法属改 kernel（source-patch），本轮**只定位不修**；未测定项明确列出。

**原文**：[003-rope-bandwidth/README.md](../../../../../updates/archive/skills-2026-12-06/cases/003-rope-bandwidth/README.md)
· 脚本：[003-rope-bandwidth/](003-rope-bandwidth/)

## 004 · MHA prefill 的上限在哪 —— 先量到顶，再谈优化

**问句**：`mha-prefill`（draft）在本机到底能到多少？值不值得继续优化？

**关键结论**：

- 分母同进程重测：bf16 峰值 310.8 TF（旧 constants 185 TF 是错的）；
- 达成率随 S：1024→0.31、2048→0.47、4096→0.57、8192→**0.62**；
- 非 causal 只高 12% ⇒ causal 三角块跳过有效、无残余浪费；
- GQA 把 KV 读砍 4× 只快 3.6% ⇒ **瓶颈在算力/指令侧，不在访存**；
- `F.scaled_dot_product_attention` 比 flash_attn 慢 1.58× ⇒ primary 选 flash_attn；
- varlen 与固定 batch 同量级 ⇒ 不需要为变长单独设计。

**原文**：[004-mha-prefill-ceiling/README.md](../../../../../updates/archive/skills-2026-12-06/cases/004-mha-prefill-ceiling/README.md)
· 脚本：[004-mha-prefill-ceiling/](004-mha-prefill-ceiling/)

## 005 · bf16 GEMM 的 M 拐点 —— 同一张卡，小 M 与大 M 是两个算子

**问句**：`gemm-bf16` 在哪个形状受什么约束？

**关键结论**：

- 拐点由两条地板交叉点决定、随 N 移动：K=N=4096 时 M≈256，N=14336 时 M≈512；
- 小 M（<128）达成率 0.00~0.16 且带宽只到 0.30 ⇒ 受访存模式限制，不是算力；
- 大 M（≥2048）达成率 0.78~0.87 ⇒ 基本到顶；
- 同形状换调用路径：`torch.mm(a, b.t())` 比 `F.linear` 稳定快 8~10%（四档一致）。

**原文**：[005-bf16-gemm-shape-crossover/README.md](../../../../../updates/archive/skills-2026-12-06/cases/005-bf16-gemm-shape-crossover/README.md)
· 脚本：[005-bf16-gemm-shape-crossover/](005-bf16-gemm-shape-crossover/)

## 006 · MLA 吸收式 decode —— 达成率随 KV 长度走

**问句**：`mla-absorb` 在不同 KV 长度 / batch 下分别到什么水平？

**关键结论**：

- 达成率是 KV 长度与 batch 的函数、不是算子的常数：KV=2048/B=1 只有 0.07~0.12，KV=32768/B=32 到 0.35~0.36；
- 耗时由总 KV token 数决定，与 batch 怎么切无关；
- 同字节 copy 能到 1227 GB/s、MLA 只到 407 ⇒ 差距在访问模式（page 表 + 不连续块）；
- 坑（本 case 的记账错误）：循环变量残留导致分子分母口径不一致，算出 1666 GB/s > 峰值 1584 —— 同类错误第三次，故本 case 加了硬自检 `check_ceiling()`；
- 坑：`get_mla_metadata()` 返回的 meta 绑定 batch，复用会 assert。

**原文**：[006-mla-decode-absorb/README.md](../../../../../updates/archive/skills-2026-12-06/cases/006-mla-decode-absorb/README.md)
· 脚本：[006-mla-decode-absorb/](006-mla-decode-absorb/)

## 007 · MLA 非吸收 vs 吸收式 —— 同一库，两个形态差 4.5 倍

**问句**：需要完整注意力权重时，MLA 非吸收路径的效率代价有多大？

**关键结论**：

- 判据必须**等 FLOPs**（D=576 没有现成 flash_attn 对照）：两边都构造约 309 G FLOPs；
- 等 FLOPs 下 flash_attn 181.3 TF vs flash_mla 非吸收 39.9 TF ⇒ **快 4.54×**；
- 吸收式无法代替非吸收做 prefill：512 个 query 分步比一次做完慢 5.70×；
- 非吸收在 q_len≥64 后稳定在 0.13 of peak，不随规模改善。

**原文**：[007-mla-full-vs-absorb/README.md](../../../../../updates/archive/skills-2026-12-06/cases/007-mla-full-vs-absorb/README.md)
· 脚本：[007-mla-full-vs-absorb/](007-mla-full-vs-absorb/)

## 008 · paged decode —— flash_attn 的 decode 路径在本机是坏档

**问句**：`paged-attention-decode` 的 primary（flash-attn）在 decode 形状到底能到多少？

**关键结论**：

- 硬前提：`block_size` 必须被 64 整除（报错文案写 gfx936，实际 gfx938）；
- paged 比连续 KV 慢 1.60×，但**两者都慢**：paged 21 GB/s / 连续 33 GB/s；
- decode 达成率只到 0.01~0.03 of peak，且与 query 数无关；同机 MLA 吸收式能到 0.35（case 006）⇒ 差一个数量级；
- 落点：`flash-attn` 从 primary 降级，`modify_path` 改成「换实现」而不是「调参数」。

**原文**：[008-paged-decode-ceiling/README.md](../../../../../updates/archive/skills-2026-12-06/cases/008-paged-decode-ceiling/README.md)
· 脚本：[008-paged-decode-ceiling/](008-paged-decode-ceiling/)

## 009 · top-k block 选择 —— 达成率判据不适用，该用「离 launch 地板多远」

**问句**：`topk-block-index` 只有 1.6 MB 输入，带宽/算力达成率还有意义吗？

**关键结论**：

- 判据要换：数据量比 launch 开销小 1~2 个数量级 ⇒ 看「离 launch 地板多远」；
- 实测 0.77~1.06× launch（空 kernel 43.2 µs）⇒ **已经没有可优化空间**；
- 专用 kernel 比 `torch.topk` 快 3.05~5.11×（三档全部显著）⇒ primary 选 lightop 是对的；
- 硬前提：`page_table` 必须 2D 且 `stride(1)==1`；
- 可迁移：本机每次 launch ≈43 µs —— N 个串行小 kernel 的融合理论上限 = N×43 µs。

**原文**：[009-topk-block-index/README.md](../../../../../updates/archive/skills-2026-12-06/cases/009-topk-block-index/README.md)
· 脚本：[009-topk-block-index/](009-topk-block-index/)

## 010 · FP8 GEMM —— aiter opus 只到 nominal 的 8.9%，还有 11 倍空间

**问句**：`gemm-fp8` 卡写「gfx938 上 FP8 无方案（hipBLASLt）」——对吗？能到多少？

**关键结论**：

- hipBLASLt 确实无方案（确认卡里说法）；但 **aiter `gemm_a8w8_opus` 有**，卡里结论过时；
- aiter opus 六形状收敛在 47.8~49.7 TF；同库 fp8/bf16 = 1.98× ⇒ 本机是 2:1 双速率、有原生 fp8 路径；
- fp8 nominal 560 TF（业主确认）⇒ 49.8/560 = **8.9%，约 11 倍空间**；
- 旧 constants.yaml 的 540 TF 是错的：来源是「kb 记录反推」，没有脚本、无法复跑；
- 卡里「无方案」改成「hipBLASLt 无，aiter 有」，primary 从 tilelang 改 aiter。

**原文**：[010-fp8-gemm-ceiling/README.md](../../../../../updates/archive/skills-2026-12-06/cases/010-fp8-gemm-ceiling/README.md)
· 脚本：[010-fp8-gemm-ceiling/](010-fp8-gemm-ceiling/)

## 011 · launch 成本不是常数（实测）

**问句**：`constants.yaml` 的 `launch.floor_us = 43` 对应什么？

**关键结论**：

- 真空 launch 只有 **10.6 µs**；43 µs 实际对应 **grid=8192** —— 我们高估了 4 倍；
- 结论：报「离 launch 地板多远」时必须写清 grid/块大小，不能拿一个常数当所有形状的地板。

**原文**：[011-launch-floor/README.md](../../../../../updates/archive/skills-2026-12-06/cases/011-launch-floor/README.md)
· 脚本：[011-launch-floor/](011-launch-floor/)

## 附 · 知识层价值审计（原 `cases/knowledge-audit.md`）

10 个 case 事后审计：知识层参与 **7/11（64%）** 的关键决定，但纯粹靠它定案的只有 4 条；
主要价值是**防止方向性错误**（别直接改 kernel、别指望同引擎重叠），不是告诉你优化点在哪。
它没有回答「没有知识层会不会一样好」——那需要 A/B（协议在原文文末，需独立执行者）。

**原文**：[knowledge-audit.md](../../../../../updates/archive/skills-2026-12-06/cases/knowledge-audit.md)
