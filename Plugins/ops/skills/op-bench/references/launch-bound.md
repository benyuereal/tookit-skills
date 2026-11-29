# launch-bound / dispatch-bound 算子：口径把 Python 也算进成绩

> 来源：2026-11-29 opbench 三臂（裸 CC / toolkit-skills / SkillHub）moe-gating 题复盘。
> 结论先行：**同一个 GPU kernel，包装层不同，成绩差 2 倍。**

## 一、三道算术

题面口径：`torch.cuda.Event` 对包住**一次**算子调用，每轮前 flush 32 MiB L2，取 median。
形状：E=64, K=8, fp32；decode M=128、prefill M=8192。

| 臂 | 实现 | 输出 buffer | launch | decode-128 | prefill-8192 |
|---|---|---|---|---|---|
| A 裸 CC | `aiter.topk_softmax` | 缓存复用 | 直接调 | 22.2 µs | 23.5 µs |
| C 本 skill | 同一 kernel | **每次 `torch.empty`×2** | 直接调 | 44.3 µs | 44.2 µs |
| D SkillHub | 自写 Triton | 调用方预分配 | **预绑定 launcher** | **9.3 µs** | 21.8 µs |

## 二、拆解（同机、同口径、各 100 次中位）

```
M=128 : 预分配调 aiter           25.1 µs
        + 2 次 torch.empty       44.6 µs   (+19.5)
        + 3 次 torch.empty       49.8 µs
M=8192: 预分配 28.9 µs；+2 alloc 45.6 µs  (+16.7)
```

Triton 侧（D 的 report 实测）：裸 `kernel[grid](...)` 派发 **21.6 µs**，
预绑定 launcher **5.9–7.3 µs**；GPU-only（graph 回放）decode 的 bitonic sort 只要 **3.87 µs**。

**所以 C 的 44 µs 里，GPU 只占约 11 µs，其余是两次分配 + 派发。** 这题比的不是 kernel。

## 三、什么时候该怀疑自己是 launch-bound

1. 有效字节很小（判据：`bytes / peak_bw` 远小于一次 launch 的成本，如 < 5 µs）；
2. `M` 小（decode 档常见）或算子本身只有 1–2 个 pass；
3. 同一个 kernel：graph 回放里 ~10 µs，按调用口径测出来 ~40 µs —— 差在 CPU 侧。

## 四、做法（按收益排序）

| # | 动作 | 典型收益 |
|---|---|---|
| 1 | 输出 buffer 按 `(shape, device)` 缓存（或接受调用方传入 out） | −16~−20 µs |
| 2 | Triton 预绑定 launcher（按 `(shape, 指针)` 解析一次，之后闭包重发） | −14 µs（21.6→6~7） |
| 3 | 小 M 换算法：64 lane 一次 bitonic sort，比 8 轮 argmax 快（3.87 vs 5.16 µs） | −1.3 µs |
| 4 | 大 M 换算法：融合 `(value,index)` 单次归约，比 max-then-argmax 少一半归约树 | −3.5 µs |

## 五、反面教训

C 臂的实现注释里**已经写明**「每次新分配约 7.4 µs，是本实现多出来的开销」，
但把这当成「调用方持有返回值」的取舍，没有回到入口去改 —— 90 分钟预算花在归因脚本上。

**纪律**：口径里既然包含包装层，**先把包装层做对，再谈 kernel**；
「我算过这笔开销」不等于「这笔开销可以付」。
