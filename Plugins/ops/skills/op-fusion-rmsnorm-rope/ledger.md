## 轮 1 · 建工坊（2026-11-26）

**做法**：从 `fusion-rmsnorm-rope` 卡片出发，建 contract / shapes /
candidates / roofline / bench / _common.py。

**状态**（无决策·建模）：
只建了骨架，**还没有跑过任何测量**。
reference 已写，但没有可竞速的候选，所以本卡当前：
  ✅ 能验正确性
  ❌ 不能出性能结论
  ❌ 不能算 S 项（三形状都没有可跑的候选）

**为什么先建不先跑**：
巡检单的发现是对的 —— 53 张卡里只有 3 个「能开工的工坊」。
E4 推不动的真原因是这个，不是 GPU。
建工坊是纯 CPU 活，GPU 满的时候正好做。

**下一步**：
  1. 跑 `bench/ab.py --variants ref-heavy --shape tiny` 验通链路
  2. 实现 torch-unfused 作为对照组
  3. 核对 lightop 是否有 rope 融合算子（**不要假设**）

### 轮 1（NEUTRAL）
- 判定：**stalled**（NEUTRAL）
- 候选：`hip-fused-single-pass`
- 改动：无
- 测量：cand=0.05215999856591225 ms / base=0.6343989968299866 ms / vs_base=None
- claim：FAIL；噪声底 None

### 轮 1（NEUTRAL）
- 判定：**stalled**（NEUTRAL）
- 候选：`hip-fused-single-pass`
- 改动：无
- 测量：cand=0.04848000034689903 ms / base=0.5902400016784668 ms / vs_base=None
- claim：FAIL；噪声底 None

### 轮 1（KEEP）
- 判定：**adopt**（KEEP）
- 候选：`hip-fused-single-pass`
- 改动：无
- 测量：cand=0.05119999870657921 ms / base=0.6203200221061707 ms / vs_base=None
- claim：PASS；噪声底 None

### 轮 1（REVERT）
- 判定：**refute**（REVERT）
- 候选：`hip-fused-single-pass`
- 改动：无
- 测量：cand=None ms / base=None ms / vs_base=None
- claim：SKIPPED；噪声底 None

### 轮 1（REVERT）
- 判定：**refute**（REVERT）
- 候选：`hip-fused-single-pass`
- 改动：无
- 测量：cand=None ms / base=None ms / vs_base=None
- claim：SKIPPED；噪声底 None

### 轮 1（REVERT）
- 判定：**refute**（REVERT）
- 候选：`hip-fused-single-pass`
- 改动：无
- 测量：cand=None ms / base=None ms / vs_base=None
- claim：SKIPPED；噪声底 None
