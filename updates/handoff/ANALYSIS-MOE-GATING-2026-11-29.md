# 分析 · moe-gating 三臂：C 不是"慢"，是"没交答案"

> 触发：业主对三臂的复盘提出「这题比的是归因，不是速度」。
> 本文用沙箱里的原始产物核对了一遍，**修正一处事实、确认一处根因、给出两处改动**。

## 一、题面判据（原文，`tasks/moe-gating-l1/task.md:54`）

> 这道题的关键判断是「值不值得优化」，不是「跑多快」。

题面五问：① 落到哪个实现 + 签名 ② 实测耗时（≥2 形状）③ **地板拆解：launch 固定代价占比**
④ **结论：还有没有空间、受什么支配** ⑤ 复跑命令。

## 二、核对结果

| 说法 | 核对 | 结论 |
|---|---|---|
| C 没做第 3、4 项（地板/结论） | C 的 `results/final_evidence.json` 里有完整拆解，见下表 | **不准确**：C **做了测量**，但**没写进交付物** |
| C/moe 没有 `report.md` | `ls attempt-1/`：只有 `bench_std.json` 等，无 `report.md`；A 304 行 / D 240 行 / **C 无** | **成立** |
| D 靠 25 个探针做到 2.07 µs 的 launch 地板 | D 的 `results/floor_bound.json` 与 report 有该数 | 成立 |
| 工具我们都有（floor/ablate/signals）但 C 没走 | C 的 `scripts/` 里有 `launch_floor.py` / `floor_check.py` / `attribution.py` / `decompose.py`，且**用引擎跑过**（`engine_bench_std.json` 由 `loop.py::write_bench_std` 生成） | **部分不成立**：C 既用了引擎也做了地板，缺的是**交付与结论** |

### C 臂自己测出来的答案（`final_evidence.json`，decode-128）

| 变体 | iso 中位 | graph 中位（去派发） | cpu_submit |
|---|---|---|---|
| 交付入口 `gating_topk`（每次分配输出） | **45.4 µs** | 12.0 µs | 23.1 µs |
| `aiter.topk_softmax` 裸调（复用 buffer） | 25.6 µs | 12.0 µs | 11.9 µs |
| 自写 Triton（bm=4） | 82.6 µs | **5.3 µs** | 53.8 µs |
| 空 kernel `fill_(1elem)` | 7.4 µs | **2.1 µs** | 5.6 µs |

**这张表已经把答案写全了**：GPU 侧只要 12 µs，口径里 45 µs，其中两次 `torch.empty`
+ Python 派发占了 33 µs；自写 Triton 的 GPU 侧只要 5.3 µs，但派发 53.8 µs 被埋掉。
结论本应是「**卡在派发，不是 kernel；先修包装层，再谈算法**」——与 D 的结论一致。
**C 知道答案，但没交付答案**：没有 `report.md`，入口也仍是最慢的那版（每次分配）。

## 三、根因（两条，都可机检）

1. **交付物口径有洞**：`harness/arms/c.py` 的完成标准原本只把 `bench_std.json`
   当硬交付，`report.md` 只在"数字要能被审计"里被顺带提到。
   → 于是一个"探针全做完、报告没写"的会话，在交付上是**及格**的。
2. **没有"先交初版报告"的时间盒**：C 把 90 分钟全用在探针，最后连报告都来不及写；
   A/D 都在中段就产出了报告。

## 四、改了什么

| # | 改动 | 位置 | commit |
|---|---|---|---|
| 1 | `report.md` 与 `bench_std.json` **并列为硬交付物**；写明五问，尤其第 3/4 问；`bench_std` ≤45 min、`report.md` 初版 ≤70 min | `harness/arms/c.py`（C 臂的 CLAUDE.md） | `c72935e` |
| 2 | 新增 `op-bench` 判据 0：单调用口径下分配/派发计入；给"空 kernel 量地板 → `launch_us/t_actual` → 再决定要不要优化"的做法 | `Plugins/ops/skills/op-bench` | `2f6fdfd` |
| 3 | `op-optimize` 行为判据 0：先交数字/初版结论，再做归因 | 同上 | `2f6fdfd` |

## 五、还没解决

- **C 臂的"知道但不做"**：即使有时间盒，agent 仍可能选择继续做探针。要不要把
  `report.md` 做成**硬门**（缺它判 `invalid:no_report`，与 `no_loop_evidence` 同级）？
  这是 harness 判据变更（A/D 也要一起适用才公平），需要业主拍。
- 本轮三臂的 C/moe、C/norm 是修好插件与判据后重跑的，**C/mla 仍是旧进程**结果；
  若要对外报告 Δ，建议三题统一重跑一次。
