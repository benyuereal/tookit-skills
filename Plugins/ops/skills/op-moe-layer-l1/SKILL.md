---
name: op-moe-layer-l1
description: "整层 MoE（E=8, topk=2, H=1024, I=512）。输入 x[M,H] / gate_w[E,H] / w1,w3[E,I,H] / w2[E,H,I]，输出 y[M,H]。gfx938 已实测 26 轮，起点实现见 baselines/impl.py。"
---

# moe-layer-l1

## 数学

```
g   = softmax(x @ gate_w.T, -1)            # [M, E]
idx = topk(g, 2)                           # [M, 2]
w   = gather(g, idx);  w /= w.sum(-1, keepdim)   # 归一化路由权重 [M, 2]
a   = silu(x @ w1[e].T) * (x @ w3[e].T)    # 每个 (token,k) 对一条 [·, I]
y   = Σ_k w[:,k] · (a @ w2[e].T)           # [M, H]
```

## 实测起点（**先看这里，别从零建立基线**）

| 口径 | pub-2048 | pub-4096 |
|---|---|---|
| lightop 原生链（题面参考） | 0.943 ms | 1.356 ms |
| `baselines/impl.py`（= impl-a，**本卡起点**） | **0.182–0.188 ms** | 待测 |

- impl-a 的数是 50 iters / `event_isolated` 的中位数，出自仓库里本卡的
  `runs/loop/20261202.jsonl`（26 条）。**该目录不会拷进你的工作目录**
  —— 扫不到是正常的，直接以上表的数为起点，别去 `find` 它。
- **sclk 会漂（实测见过 600 / 1200 MHz）**，跨轮比较必须带 `sclk_mhz`，否则不可比。
- 你的活是**在 impl-a 之上继续压**，不是重建基线。

## 45 分钟怎么花

1. `cat baselines/impl.py` —— 这是能跑的起点，直接复制到自己目录上改。
2. 先跑通再谈快：`python3 -I ../../engine/loop.py -C . run <tag> --iters 50`
3. 一次只动一个方向，写进 `candidates.yaml` 的 `expect:`（必须能判真假）。
4. 报数带五元组；**`iters < 50` 引擎直接拒收**，不会进交付物。

## 纪律

- **不要读本目录以外的历史目录**（`*.archived*`、别的 `attempt-*`）：工具链已禁止，
  而且那里的数是过期快照（实测有一份 0.5298 ms 被误当成"历史最好"，
  比真起点慢 2.8 倍）。
- 每次对比必须 base 重测。
- 基线以 `candidates.yaml` 的 `defaults.base` 为准。

## 已知可压的地方

- gate 段（softmax+topk）在 impl-a 里约占 30%；lightop 的 `moe_fused_gate`
  只支持 E≥128、topk∈{7,8,14,22}，对本题 E=8/topk=2 不可用。
- 专家 GEMM 被 topk 打散成 8 份，M 变小、张量核吃不满 —— 值得试的方向是
  稠密 8×（全专家都算，用多余算力换张量核占用）。
- 量级参考：M=2048 约 12.9 GFLOP，impl-a 跑到 ~70 TF，本机实测大 GEMM 可到
  239 TF。**这是量级，不是承诺**，压实测数。

## 状态

已实测 26 轮（账本在仓库 `runs/loop/20261202.jsonl`，本目录不拷）。已登记进
`data/ops/registry.json`、`Plugins/ops/SKILL.md` 索引表、
`Plugins/ops/op-atlas/INDEX.md`；状态变化要三处一起改，
`python3 -I scripts/card_sync.py` 会核对。
