# 候选从哪来（按可信度排序）

1. **实测证据**：PMC / mem-only / 消融已经指出某个单元或某段代码 —— 最高优先级。
2. **结构推理**：从寄存器预算、LDS 容量、带宽模型算出来的可行性边界。算出来「不可能」的要立刻记进证伪清单（例：`Q(128 VGPR) + acc_o(128 VGPR) = 256` ⇒ bm64/thr256 必然溢出，与写法无关）。
3. **外部经验**：别人实现里的写法。**最低优先级** —— 本机 ISA 可能根本没有那条指令（实测 gfx938 没有 `ds_read_b64_tr_b16`，而在 gfx90a/gfx950 上有）。

## 引擎级候选：先按 trace kernel 名查表，不要从 tile / occupancy 起手

有些改动不在单个 kernel 内，而在**引擎怎么选 kernel、怎么摆布局**。它们的候选不该
从 `surfaces.yaml` 的通用攻击面里猜，而应由 trace 里的 kernel 名直接触发：

| trace 信号（可 grep 的 kernel 名） | pattern | 先做什么 |
|---|---|---|
| `mqa_logits_*`（prefill）/ `paged_mqa_logits`（decode）占该桶 ≥25%，且输出只用于 top-k 选择 | `indexer-score-precision-drop` | 打分 BF16 → INT8（`lightop::mqa_int8::m64` / `paged_mqa_logits_int8`）；附带把 gather+topk-transform 融成 `kpool_topk_kernel` |
| decode 同时出现 `decode_gather_and_up_convert*` 与 `flash_mla_dsa_decode_*`，时间接近、带宽都吃不满 | `sparse-mla-fp8-direct` | 给 `sparse_fp8` 加 rope-less `NOPE512`（行宽 528 B）直接吃 fp8 KV，删掉中间 gather |

**完整可执行配方**（信号阈值、逐条 where、验收、回退、坑）在
`../../op-source-patch/references/engine-recipes.yaml`，执行走 `op-source-patch` 六步。
两条都属于 `optimization-rules.yaml` 的结构变换（`precision_path` / `layout_pack` /
`fusion_boundary`），不是调参；候选里不要写成「调 tile 试试」。

两条最容易把结论带偏的前置判断：

- **先算 HBM 通过次数，再谈 launch 数。** 把 gather 与 up-convert 融成一个 kernel 只少一次
  launch，不改变「fp8 读 → bf16 写 → bf16 读」三遍 HBM 的本质；删掉中转才是收益来源。
- **「换了 dtype 反而慢」先手算「行宽 × M-block 数」。** `sparse_fp8` 的 `BLOCK_M=16` 让每个
  M-block 独立 CTA 各读一遍 topk KV；h_q=64 时 NMB=4，字节比 bf16 还多，慢是分块重复读，
  不是 dtype。h16（NMB=1）才反转。

## 反直觉清单（本项目实测，可直接迁移）

- 「把小 tile 合成大 tile 更高效」→ 错。4 路切分是**寄存器生命周期分段**；合并后生命周期全程重叠，直接顶爆 VGPR 上限（spill 30，慢 2.12×）。
- 「减少指令数就能提速」→ 错。删掉最大的一块 VALU（每块每线程 32 条 mul）只换回 1.1%。
- 「某段指令占比 N% ⇒ 删掉省 N%」→ 错。它可能已经被重叠吃掉了（那一处删掉反而慢 1.1%）。
- 「把寄存器数组搬到 shared 换 occupancy」→ 通常错。LDS 流量正是另一侧要砍的东西，两条方向互相打架。
- 「工具算出来的 occupancy 是可信的」→ 先反验常数。`VF_LIMIT=65536` 让 2 CTA/CU 显示成 1，据此下的「无 CTA 可切」结论整条是错的。**判据：常数若推出物理不可能（0 个 CTA、占用率 >100%），先判常数错，不判数据错。**
- 「状态标了 adopted 就等于可用」→ 错。代码可能在后续清理里被删掉了（清理实验脚手架时把某个已 adopted 变体的实现一起带走，状态却一直停在 adopted，下一次以为它能用）。**判据：状态要能被机器验证——文件在不在、跑不跑得起来；验证不了就降级成 `recorded`。**
- 「历史数字可以跨会话比」→ 错。同一 kernel 两次会话差 10%（flash_mla 0.6454 vs 0.7193）。**只比同一张表内的比值，基线每次现测。**
- 「低占用的收益可以按比例外推」→ 错。同一 kernel 1→2 CTA/CU 是 68%，换一个 kernel 只有 27.5%；外推只能当上界。

## 隔离一个变量

比「多试几次」有用得多：改一个**不改变语义**的量，让输出 bit-identical，只留一个变量在动。例：动态 LDS 申请量 28672→40960（kernel 只读前 28672）强制 1 CTA/CU，就单独量出了 occupancy 的敏感度。同类：改 launch 配置不改 kernel 逻辑、改分配不改算法。

## 判死的写法

只写「试过，慢」的条目等于没写——下一个模型还会再试一遍。写**机制**（为什么慢、被什么挡住、在什么条件下会反转），机制能迁移到别的算子，结论不能。

---

# 候选 schema（2026-12-02 吸收 V4.1 + EXECUTION-PLAN §10）

> 这一段是**机器会校验的字段**。校验实现在 `engine/selfdev.py`（判据唯一一份），
> 入口是 `loop.py run` 的前置校验；缺字段会被拒跑并说明缺哪个。

## 必填（性能候选）

| 字段 | 含义 | 引擎怎么用 |
|---|---|---|
| `id` | 候选 id（≠ 变体名）| 账本 tag 的登记名 |
| `direction` | 攻击面 id（要出现在 `surfaces.yaml`，或在卡里声明 `parent_surface`/`class`）| 方向预算、binding 匹配 |
| `variant` | 已实现的变体名 | `run` 只测已实现变体 |
| `action_class` | 动作类（见 `bound-to-class.yaml` 的 `bound_to_class`）| 天花板约束 |
| `class` | 攻击面类（residency/pipeline/layout/…）| binding 匹配 |
| `purpose` | `performance` / `calibration` | calibration 豁免成本账与收益声称 |
| `expect` / `expect_basis` | 可机检的预期 | `check_expect` 拦散文 |
| **`change_scope`** | **单个改动名**（如 `g1.BK`、`fuse-gate`）| 纪律 4：一次只改一个；逗号/加号多改动直接拒跑 |
| **`expected_evidence`** | 预期看到**什么证据**（不是预期多快）| §10.5 |
| **`precise_target_evidence`** | 精确到哪个指标/哪一行 | §10.5 |
| **`cost_account`** | 成本账（见下）| 纪律 1：**先算再试** |

### `cost_account`（纪律 1，最高价值）

```yaml
cost_account:
  saves: {bytes_saved: null, kernels_removed: 1, traffic_pct: 0.0}
  adds:  {bytes_added: 4194304, kernels_added: 1, notes: "atomic RMW + zeros"}
  fits:  {lds_kb: 32, vgpr_est: 120, cta_per_cu: 2}
  verdict: net_negative        # net_positive | neutral | net_negative | unknown
  basis: "combine 现状 20.97MB；bf16 atomic = 清零4.19 + RMW16.78 = 20.97MB 持平，
          且 RMW 每字节代价 > 纯 store → 持平也输"
```

**`verdict: neutral | net_negative` 的候选 → 引擎直接判 refuted（依据写进 `refuted:`
段），不消耗实验轮次。** 这正是 opt 否掉「combine 融 gemm2」的方式 —— 一次实验都没跑。

### `fusion_check`（纪律 2，`class: fusion` 必填五问）

```yaml
fusion_check:
  saves: "..."              # 实际能省什么（多个消费者的数据不能全算已消除）
  adds: "..."               # 消费者重算/布局交换/同步/地址计算
  fits: "..."               # 寄存器/LDS/workspace/grid/occupancy 放得下吗
  recompute_vs_store: "..." # 保存还是重算
  concurrency_real: "..."   # 并发是否真实（双 stream 只测竞争倾向，不算证据）
```
缺任一问 → 拒绝跑。**`fusion_check` 不允许机器派生**（超参扫描不可能产生融合类）。

### 条件必填

| 字段 | 何时必填 | 枚举/写法 |
|---|---|---|
| `skipped_reason` | 跳过了更高优先项（`skipped:` / `skipped_priority:` 非空）| `already_selected` / `arch_incompatible` / `no_trigger` / `insufficient_evidence` |
| `retry_reason` | 重试之前失败过的方法（`retry:` / `retry_of:` 非空）| 一句话：**这次为什么不一样** |

## `forge: manual`（结构路线）

- `advance.py` 的 `forge_next()` 只会自动生成**同方法超参变体**（Triton 模板 + patch）。
- **结构改动**（如 grid 形状重排、换实现形态）必须由 agent 手写：候选里标
  `forge: manual`，实现完再登记 `variant`，`advance.py` 会照常批跑它（不经过 forge）。
- 结构路线**每条单独归因，不许混算**：不同结构路线各自跑 `record`，
  不要用一个合并 tag 报平均收益。

## 机器生成的 forge 变体（`_auto`）

`forge_next` 生成的同方法超参变体没有人工核算的成本账。引擎会派生纪律字段：

- `cost_account._auto: true`，且 `verdict` **只能是 `unknown`**（派生判断不许有判
  refuted 的权力）；依据写明「仅改超参 X，不改字节量/kernel 数」。
- `change_scope: forge:<patch keys>`、`expected_evidence: "K 组并排、expect=0%（未实测）"`。
- `_auto` 条目**不许进 `knowledge/`**，也不许在 report 里当「已验算过成本账」引用。
- 若 forge 出了 `class: fusion` → **直接拒绝并报错**（forge 有问题，不自动补）。

## 结果状态（§10.7 三状态，不止 INCONCLUSIVE）

记录里 `candidate_state` 字段：

| 状态 | 含义 |
|---|---|
| `unconfirmed` | 没有新鲜对照（`base_source: ledger`，用了历史/账本数）|
| `not_improved` | 重复结果落入噪声（INCONCLUSIVE / NO_GAIN）|
| `unverified_methods` | 有 ACCEPTED 但缺消融/机制证据（ablate 未做或 `attribution: None`）|

## 四种起点角色（hygon §3；引擎常量在 `engine/selfdev.py` 的 `ROLES`）

| 角色 | 是什么 | 可变吗 |
|---|---|---|
| 数学 oracle | `_common.reference()`（fp32 逐专家）| **永不变化**，正确性唯一锚 |
| 冻结测速基线 | `baselines/impl.py`（impl-a）| 冻结；**改 benchmark 也要重测** |
| 当前已确认 best | 账本 ACCEPTED + claim PASS 的最好实现 | 可作下一轮起点 |
| 探索中实现 | 未验证候选（explore/forge 产物）| 不进交付、不进 best |

**违规示例（引擎硬门拦）**：把当前 best 当 oracle 比正确性；用候选替换 baseline
后拿新 baseline 算 Δ。`selfdev.guard_role_write()` 对写 oracle/基线文件的动作直接拒绝。

## 冠军 / frontier 从账本派生

- 批跑（`advance.py` 一次把 top-K 交给 `loop.py run`）后，**所有变体都已进账本**。
- 冠军 = 本批 records 里 ACCEPTED 且 `cand_ms` 最小的；frontier = 同批其余记录。
- 派生函数：`engine/selfdev.py::batch_standings(records, tags)`。状态是明确的：
  `champion` / `noise_tie`（前两名差异在噪声内 → 用 `loop.py paired` 复测）/
  `no_accepted` / `no_records`。

### `runs/frontier.jsonl` 是**索引**，不是第二份真相

`advance.py` 批跑结束会把「非冠军但 ACCEPTED」append 到 `<卡>/runs/frontier.jsonl`，
每条含 `ts / tag / ms / ratio / decision / why`。

**判据（可机检）**：

| | 账本 `runs/loop/*.jsonl` | 索引 `runs/frontier.jsonl` |
|---|---|---|
| 角色 | **唯一真相**（append-only，不可重算）| 派生视图（**删掉不丢任何事实**）|
| 谁写 | `loop.py`（引擎判定后落盘）| `advance.py`（批跑后从账本派生）|
| 能重建吗 | 不能（实测事实）| **能**（从账本 + batch_standings 重算）|
| 漂移风险 | — | 有，所以**只用于人读/回看，不作为判据输入** |

**→ 不许让任何判定读 `frontier.jsonl`**：冠军、claim、promote 一律读账本。
frontier 只回答「这一批里还有哪些败者值得回看」。

> 2026-12-02 修正：原文写「不建 frontier.json」，是因为当时担心第二份真相漂移。
> 实现后确认：只要**判定链不读它**，它就是纯索引，不构成漂移风险。

## 负结论（`direction-refuted`）要两条独立证据（§10.8.1）

单一口径的「更慢」不足以否掉一个方向。合法组合：

```bash
# 两条不同口径
loop.py -C <卡> direction-refuted <tag> --why "机制：..." \
  --evidence "kernel:gemm1 单 kernel 只快 0.84%" \
  --evidence "e2e:端到端反而慢 3.2%"
# 或一条结构性流量账（0 次实验）
loop.py -C <卡> direction-refuted <tag> --why "机制：..." \
  --evidence "cost_account:bf16 atomic 20.97MB = 现状 20.97MB，RMW 更贵"
```

`validity`（口径/入口/无 JIT 重编译）由 T-D 的口径门负责，与本条配合使用。

---

## 附：失败分类（原文：`references/failure-taxonomy.md`，2026-12-06 合并进本文件）

> 原文已并入本文（标题降两级）。失败分类挂在候选结论上：判死前先分清是实现类还是方法类。

一次实验失败，归因只有两种，**命令不同、后果不同**：

| 什么时候用 | 命令 | 方向预算 | 上限 |
|---|---|---|---|
| **实现写坏了**：编译不过 / 布局推断拒绝 / 锚点没落上 / 算错 / 崩。这次没跑对，说明不了这条攻击面不行 | `impl-broken <tag> --why "..."` | **不动** | 连挂 3 次 ⇒ 该实现判死（进 `refuted`，`kind: impl`） |
| **攻击面不成立**：跑通了，但结论是这条路不行，且 `why` 写清了会连带杀掉哪一族 | `direction-refuted <tag> --why "..."` | +1 | 2 次 ⇒ 封方向，`run` 拒绝再受理该方向的任何候选 |
| 结构上直接否掉一条路、手上没有具体实现 | `direction-refuted --direction <id> --why "..."` | +1 | 同上 |

**为什么要拆。** 把实现的 bug 记成方向证伪，等于用一个实现错误处死一整条路。
本项目 27 条实现级判死里没有一条证伪了攻击面本身（每条都是自己的机制挂掉：溢出 / LDS 超限 /
布局拒绝 / 就是慢），所以 `directions` 里三个方向的 `refutes` 全是 0 —— **不是没试过，是没试死过方向**。

`loop.py` 强制三件事（都不是「希望模型记住」）：

1. `pending` 候选要声明 `direction`；没声明 / 拼错 / 挂在已封方向上 ⇒ **`run` 直接拒绝**（rc=2），
   因为「2 次封方向」对它是空转，规则等于没有；
2. 已判死的 tag `run` 拒跑；真要重跑必须 `--force`，并在记录里写清为什么这次不一样；
3. `queue` 有任何预算违规就 rc=2 —— PreToolUse hook 直接拿它当门禁用。

schema（三段；已判死只有 `refuted` 一个落点）：

```yaml
directions:
  - id: raise-heads-per-wave
    statement: "抬 heads/wave 到 16，稀释「每 wave 重读整块 KV」"
    status: open          # open | exhausted（到 2 次证伪由脚本改）
    refutes: 0

candidates:
  - id: bm64_vgpr_squeeze
    direction: raise-heads-per-wave   # pending 必填，否则 run 拒跑
    status: pending                   # pending | adopted | verified（终结态由 verify 裁决）
    priority: 1
    expect: "判据三条同时成立：scratch==0 且 heads/wave==16 且 DRAM≤500 MB"
    done_when: 'python3 -I scripts/opcheck.py correctness --contract "$OPS_CARD/contract.yaml" --shape decode-glm53 --variants hip-glm'
                                      # adopted 必填：完成判定的外部裁决命令（verify 跑它，rc=0 才 adopted）
    fails:                            # impl-broken 追加；连挂 3 次判死
      - "2026-10-28 编译不过：layout 冲突"

refuted:                              # 别重开；why 写机制
  - id: merge
    kind: impl            # impl（实现判死）| direction（方向证伪）| claim（历史诊断类）
    direction: fuse-kv-splits
    why: "慢 2.12×，VGPR 256 / spill 30。4 路切分是寄存器生命周期分段：4 个小 buffer 顺序复用同一批 VGPR，合成 1 个大 buffer 后生命周期全程重叠，顶爆 256 上限。"
    on: 2026-10-27
```

> **计数的权威点在 yaml，不在 `runs/`**：`refutes` / `fails` 存在 `candidates.yaml`，`runs/loop/*.jsonl` 只是事件流水——`**/runs/` 在 `.gitignore` 里，计数若从流水推导，删一次 `runs/` 就等于把方向预算清零、把死马全部复活。

**`why` 写机制，不只写结论。**「merge 慢 2.12×」只挡住 merge 这一个变体；「合并 buffer ⇒ 生命周期重叠 ⇒ 溢出」能挡住后面所有同类想法（`kv4`、`g2s` 都是同一个死法，提前识破能省三轮）。老命令 `refute` 已拆掉（只剩 rc=2 迁移提示），它原本把「实现写坏」和「方向不成立」记成同一件事，正是本节要消掉的歧义。

#### 方法类失败（与实现类区分）

实现类失败：这次没跑对，改代码重试即可。
**方法类失败：测量方法本身有问题，重试多少次都是噪声——必须先修方法。**

| id | 失败 | 判据 | 修法 |
|---|---|---|---|
| `M-1` | 重叠度测量两侧量级不匹配 | `min(t_a,t_b)/max(t_a,t_b) < 0.2` | 调到同一量级；确实做不到则写 WAIVER 三项 |
| `M-2` | 无对照组的阴性结论 | 「A+B 不重叠」但没有「已知能重叠」的对照 | 补 D2H+GEMM 对照，证明方法有效 |
| `M-3` | 带宽分母用小 buffer | buffer < 1GB 时实测带宽虚高（25MB 测出 4571 GB/s） | 一律用 ≥1GB buffer |
| `M-4` | 用标称值做分母 | 标称 1100 vs 实测 1724 | 分母必须现测并写进 scope |
| `M-5` | 跨库比较当精度比较 | fp8 49.8 对 bf16 274 → 得出「fp8 慢 5.5×」 | 判精度必须**同库同形状**；跨库比只能判库的质量 |
| `M-6` | 把 impl_measured 当硬件上限 | 把某实现的 49.8 TF 写成「fp8 峰值 540→49.8」 | 三类口径分开：nominal / achievable / impl_measured |
| `M-7` | 单轮采样当峰值 | 11 次中位数撞上偶发高值 → 310 TF，多轮后 279 | 峰值必须多轮独立采样取峰值中位数 |
| `M-8` | 算出的值超过峰值仍当结论 | 1666 > 1584 GB/s、1.8× bf16 峰值 | `floor_status` 超 peak×1.02 返回 `impossible` |

**这几条都各犯过一次以上**（M-1 两次、M-3 一次、M-4 反复、M-5/6/7/8 在 2026-11-23 同一天内全犯过）。
共同点：教训被写成了散文，没被固化成检查。
所以每一条现在都有对应的脚本断言或测试。

**M-5/M-6/M-7 是同一起事故的三个侧面**，值得完整看一遍：
先是跨库比较（M-5）得出「fp8 慢 5.5×」，再把这个实现值当硬件上限（M-6），
而那个用来比的 bf16 峰值本身还是单轮采样撞出来的（M-7）。
三个错误叠在一起，结论方向完全反了（11 倍空间 → 已到顶）。
现在分别有 `quant.md` 判据、`test_peak_constant.py` 的 caliber 检查、
以及「多轮采样」方法约束兜底。

详见 [`rewrite-catalog.md`](rewrite-catalog.md) 第三部分「重叠结论的准入条件」。
