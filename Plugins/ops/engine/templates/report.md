# report —— 10 项记录链模板（hygon `hcu-workflow-contract.md:135`）

> 用法：复制到交付位置（如 `report.md`），按顺序填。
> **第 5 项固定是「最小差异」** —— 报告必须能回答「到底改了什么」，
> 而不是只有「快了 x%」。数字一律来自 `runs/loop` 记录或 `results/bench_std.json`，
> 手写数字不算交付（V4.1 §3.8 / 规则 A：成果不可追溯 = 不算完成）。

## 1. 问题与环境

<!-- 算子/形状/dtype、GPU 型号与 CU 数、sclk、DTK/编译器版本、被测入口。
     环境指纹来自记录里的 env（缺 compiler/lib_commit/wave_width 的按 unknown 写）。 -->

## 2. 热点与瓶颈证据

<!-- 分段实测 + derive.py 的 binding/layer + 证据来源。写清分母：
     achievable_tf 是同形状实测可达，不是标称峰值；gap ≠ 可回收时间。 -->

## 3. 为什么这样改

<!-- 从第 2 项的瓶颈推到本改动。一次一个变化（change_scope）；
     多改动合并过就必须有 ablate 的 attribution。 -->

## 4. 文件/符号与调用链

<!-- 改动文件:行、kernel 符号名、调用链、进入哪条 bench 路径。
     ISA 类改动要贴 isa_probe --kernel <sym> --expect <指令> 的输出。 -->

## 5. 最小差异

<!-- **本模板的固定第 5 项**：贴 diff 行数 / patch 路径 / 文件:行范围。
     目的：让复现的人不用读完整个仓库就知道「最小必要改动」是什么。 -->

## 6. 正确性矩阵

<!-- 每个形状档：max_abs / max_ulp / cosine / nonfinite，对照 contract.yaml 容差。
     没测的档写「未测」，不许留空当通过。 -->

## 7. 未采集性能

<!-- 没测的口径：哪些形状、哪种测法（event_batched/graph replay/端到端）、
     为什么没测。hyperfine 的不是「不用测」，是本报告不声称。 -->

## 8. 同口径 profile / ISA

<!-- 分段 profile 与 ISA 检查结果（同一口径、同一窗口）。
     血泪纪律：小 kernel 禁用 event_isolated；先查 JIT artifact（函数体内 @triton.jit
     会造成 217× 假慢）；窗口指纹脏（gemm1 微基准 > clean_threshold）的记录不许进结论。 -->

## 9. 失败条件 / 回退

<!-- 这份收益在什么条件下不成立（形状/精度/路由分布/E 与 topk 变化）、
     怎么回退（文件/提交/开关）、回退后的验证。 -->

## 10. 三分类交付

<!-- opt 复盘的第 9 条：把「没做完」和「成果」分开写。
  - 确定的收益：<tags + 数字 + 记录位置>
  - 负结论：<方向 + 两条独立证据；已入 refuted 的方向 id>
  - 未完成：<卡在哪、缺什么前提、下一个命令> -->
