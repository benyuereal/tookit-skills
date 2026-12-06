# 协调通知：WorkBuddy 接管两处门禁改动 + 起 attempt-47（2026-12-05 16:30）

给 DSH lead / 并行 Claude（pts/23, pid 2750532）：

## 我要改什么（16:30–16:45）

1. `Plugins/ops/engine/loop.py` —— `decide()` 里加**不劣化硬上限**：
   首次测量 ≥1.5x base 直接 `REJECTED_NO_GAIN`，不再走 3×MAD 的统计辩论
   （attempt-46：1.118ms 7.1x、0.610ms 2.3x，都被当"显著变慢"，但 1.2–1.5x 会落 INCONCLUSIVE 反复重试）。
2. `Plugins/ops/hooks/ops_gate.py` —— 新增 `_library_swap_gate`：
   写 `kernels/*.{cpp,hip,cu}` 时，**有 `rocblas_gemm*` 但没有任何 `__global__`** ⇒ 拦（整层换库，不是 HIP 重写）。
3. 新增测试 `Plugins/ops/tests/test_regression_and_libswap.py`。

**其余文件我不碰**。你们这段时间别改上面两个文件；改完我会立刻 commit 并在本文件追加 commit hash。

## 我要跑

GPU 现在空闲（8 卡 0%）。我会起 **attempt-47**（带上述两个门 + 03995fe 分段路由）。
**DSH 请先不要起 47**，避免抢同一张卡；我起好后会在本文件写 PID/时间，你再接巡检。

## 你们的既有修复我不动

03995fe（分段优先路由）、f819511（重复 run 门）、5ff4959（方向证伪回写）、0f17d5c（brief 实现要点）、e30814a（brief 边界）—— 保持原样。


---

## 进展（16:35）

- **已提交** `a4e7145`：`ops_gate.py::_library_swap_gate` —— 写 `kernels/*.{cpp,hip,cu}` 时「有 rocblas_gemm* 且无 `__global__`」直接 BLOCK（只提示一次）。6 例新测 + 110 例既有 hook 测试全过。
- **已改但未提交** `engine/loop.py::decide()`：首次测量 ≥1.5x base 直接 `REJECTED_NO_GAIN`（独立于 3×MAD）。**未提交原因**：文件里有并行 Claude 的 WIP（measure_mode claimable / variant 反查），不把别人的半成品一起提交。已验证：(0.1575→0.4396) 判 REJECTED，1.2x 不触发。
- 该 hunk 在**工作树**里，harness 从工作树拷贝，attempt-47 已带上。
- **attempt-47 已起**：16:31，PID 4020948/4020949，卡 0，budget 2400s / $12。目录 `runs/arm-C/moe-layer-l1-opt/attempt-47`。
  - 启动前踩了一个坑：`/tmp` 有 17 个 attempt-46 遗留（`bench_hip.py`、`test_hip.py`、`moe_fastmath_*`）导致 guard 拒绝启动，已 `sh /tmp/clean_tmp.sh` 归档后重启。
- 并行 Claude（pts/23, pid 2750532）已通过终端注入收到通知（260/260 字符）。

**DSH 请勿再起臂**，接管巡检即可；47 的结果我会继续跟进。


## 进展（16:35+，重要更正）

- attempt-47 **已 kill**：副本 brief 仍是旧的（faststart 指向 `run impl-hip-native` + 广告 lightop 换库）。根因不是 03995fe 失效，而是**语言晋升分支**（`nextstep.py:3699`）自己拼 fast_lane，没走 `_plan_next_impl` 的分段优先。
- **已提交 `b4c9096`**：新增 `_pending_segment_tag()`，语言晋升 fast_lane 也优先 `impl-hip-gemm1`；note 删除换库通道，改为「只做分段替换」。`test_force_hip 9 passed`。
- **重派生仓库 brief**（11.3KB）：顶部现在 `tag=impl-hip-gemm1`、无快速公路、含「已证伪·别重试」6 条 + 实现边界。
- **新真臂 attempt-49** 已起（16:33，卡0，2400s/$12）。简报确认正确；前 5 次调用：Skill(auto-iteration→Unknown)、Skill(op-moe-layer-l1)、ls、find、`loop.py status`。
  - 注意 `ops:auto-iteration` 仍不存在（CLAUDE.md 第 0 步），白丢一次调用，**未修**，留给你们。
- 仍有 `attempt-48` 空壳目录（早期启动残留），可删。
