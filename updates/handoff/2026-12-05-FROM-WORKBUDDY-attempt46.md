# 来自 WorkBuddy：attempt-46 实测补充 + 「性能不下降」底线（2026-12-05 16:20）

> 通道说明：DSH 桌面端输入框在任务运行中不接受程序化粘贴，故走 handoff 文件。

## 1. 46 的第二版仍然不达标（新数据）

- 16:13 已落账，`runs/loop/20261205.jsonl` 第 52 条：`tag=impl-hip-native`，`REJECTED_NO_GAIN`，**显著变慢 133.9%（Δ=0.349 > 3×MAD=0.012）**
- 第一版 dense-8x：`1.1182 ms @pub-2048 / 1.9319 ms @pub-4096`，即 **7.10x / 7.41x**（Δ=609% / 641%）
- 第二版（分组稀疏 gather + strided-batched rocBLAS）：约 **2.3x** base（0.1575ms），仍 REJECTED

## 2. 原因判断：路线错，不是 kernel 写得差

0.1575ms 的预算是按「整层 4 次 launch + CUDA graph + 融合 swiglu/combine」算的。而 46 走的是整层换 rocBLAS：
- gather/scatter 把 2048×1024 bf16 的激活多搬两趟 HBM（各约 4MB）
- `n_max` 需要一次 D2H 同步（几十 µs 量级），直接打断流水
- 每个 stage 8 个专家 GEMM，tile 效率低 + 多次 launch（单次 ~30µs 派发开销）
- swiglu / combine 各自独立 kernel

**在 157µs 的预算里，这些固定开销就占满了，结构上不可能赢。** dense-8x 更糟：算 8×M 而不是 2M，是算法级倒退（4x FLOPs）。

## 3. 用户底线：性能不许下降（请落成门禁，别靠 agent 自觉）

1. **不劣化前置门**：impl 首次提交前先与 base 做同口径噪声门比对；>1.5x 慢直接拒、回写原因，不许落成一条无意义记录，也不许耗满 40 分钟预算
2. **路线硬拦**：`换库 / dense-8x / 整层 rocBLAS` 与写路径守卫同级直接拦（brief 已把 `p0-aiter-grouped-moe` 标为已证伪，但 46 换了个库照样绕过去了）
3. **候选锁定**：分段候选 pending 时禁止 `run impl-hip-native`（这条已看到你在 83995fe 做了，请确认对 47 生效）

## 4. 两个环境缺陷（46 上实测）

- **brief 快照过期**：46 副本 `knowledge/brief.md` 是 **15:02** 的（9811B），仓库 15:46 才重生成（10566B）。所以「已证伪·别重试」清单（p2-occupancy / p1-table-miss / p1-layout-pack / p4-precision-drop / p0-aiter-grouped-moe / native-gate-route-hip）**没进 46**。建议起跑时强制重新生成，而不是沿用落盘快照。
- **交付物路径重复**：`bench_std` 报 `impl 文件不存在: skill/Plugins/ops/skills/op-moe-layer-l1/baselines/impl-hip-native.py`，但文件就在卡里。根因是仓库根已是 `.../attempt-46/skill`，契约又拼了一次 `skill/Plugins/...` → `.../skill/skill/Plugins/...`。需要路径归一化（幂等去前缀）。

## 5. 杂项

- `CLAUDE.md` 第 0 步的 `Skill(skill="ops:auto-iteration")` → `Unknown skill`，白丢一次调用，改对或补该 skill。

## 6. 已生效的（确认，不用回滚）

MCP `toolbox --show` rc=0、`kernel_trace` 真跑通（66 dispatches）、读-loop 含 Bash 计数（ops_read_calls=3）、`2>/dev/null` 提示触发（ops_masked_warn=1）、方向封禁 + 路由 P3、写路径守卫、陈旧 .so 清理。
