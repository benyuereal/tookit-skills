# branch - module notes (verbatim from scripts/branch.py module docstring)

branch —— K-Branch 运行器的**生成骨架**：空间 → 生成 → 体检。

它是什么、不是什么
------------------
是：把「同一方法 × K 组超参」变成一个**可落盘、可体检、可交给引擎去测**的分支列表：
    1. **展开空间**：`--space` 的笛卡尔积 → 组合列表；超 `--max-branches` 截断并告警
    2. **生成分支**：triton 走**基准实现源码的文本参数替换**；hip 走 `forge_step`
       （kernel_scaffold 模板 → hipcc 编译 → inspect_so 体检）；每个分支落在
       `<卡>/../branch-<tag>/<组合hash>/`（**不写进卡目录**，不污染卡）
    3. **体检**：Triton 分支必须过 `python3 -m py_compile`；HIP 分支必须过
       `inspect_so` 的 private==0 / VGPR<=256 / threads 与 `__launch_bounds__` 一致，
       不过的分支 `status=failed`，**不进入候选**

不是（这是本文件与 loop.py 的分工，不要在这里补）：
    - **不实现计时**。选优必须复用 `loop.py run` 的同口径（event_batched、同批 base
      重测、50 iters、L2 flush 在 event 对之外、acc_probe、3×MAD），另写计时器就是
      重犯 `/tmp/sweep.py` 那次「12 组全平」的口径错误。
    - **不调 loop.py**：本文件只产出「可测的东西 + 体检证据」，不跑实验、不判定。
    - **不写 runs/**：账本/交付物只能由引擎写（见 engine/receipts.py 的写权边界）。
    - 不选优、不排序、不宣布结论。`design_space.py` 的模型预测不准，这里也**不用它选优**。

为什么 Triton 分支用「文本参数替换」而不是重新生成
------------------------------------------------
上一轮 agent 的真实 baseline 是 `baselines/impl.py` 里手写的 Triton kernel + `CFG`
dict；`BM`/`BK`/`num_warps` 这些旋钮就写在源码文本里（如 `g1=dict(BM=128, ...)`）。
从零生成一个 Triton 骨架（kernel_scaffold 的 triton 模板只有 reduce-lastdim）会得到
**另一个实现**，测出来的差异里混着结构差异，不是「同方法 × K 超参」。
所以这里只做**最小、可审计**的替换：把 `<参数>=<数字>` 换成新值，其余一个字不动。
找不到锚点（参数名根本不在源码里）→ `Unsplittable`，明确失败，绝不糊弄一个假分支。

用法
----
    python3 -I scripts/branch.py --card <卡目录> --tag <候选tag> \
        --space '{"g1.BM":[64,128,256],"backend":["triton"],"threads":[128,256]}' \
        --max-branches 6 [--dry-run] [--json]

空间语义
--------
- `backend` 是**维度**（必须是 `triton` 或 `hip`），不写默认 `["triton"]`；
  它不进分支的 `params`，但进组合 hash（同参数不同 backend 是两个分支）。
- 其它键是**参数轴**，值必须是整数；键支持 `作用域.参数` 形式（如 `g1.BM`），
  只替换该作用域（`g1=dict(...)`）里的锚点；不带作用域表示替换源码中**全部**
  同名锚点（如 `BM` 会把 g1/g2/comb 的 `BM=` 一起换掉）。
- 名字大小写敏感（`BM` ≠ `bm`），因为它是源码里的字面量。

交付给 loop.py 接线的契约（本文件**只保证**这些）
----------------------------------------------
- 分支目录：`<卡>/../branch-<tag>/<组合hash>/`
- 每分支落 `branch.json`（id/backend/params/status/failed_why/impl_path/entry/health）
- Triton：`<分支目录>/<基准文件名>`（如 `impl.py`），兄弟 `.py`（如 `kernels.py`）原样复制
- HIP：`<分支目录>/<hash>.hip` + `<分支目录>/<hash>.so`
- `entry`：Triton 分支用 `_common.py` 里 `m.<fn>` 的引用 + AST 推断（如 `moe_layer`）；
  HIP 分支用模板的 host 入口（fused-add-reduce → `fused_rms_launch`）
- 选优留给 loop.py：`loop.py run <branch-tag> --impl-str <impl_path>:<entry>` 同口径测

退出码
------
0  至少一个分支 `ready`（或 fatal 之前的正常完成）
1  所有分支都 `failed`（JSON 仍会完整打印，**不崩**）
2  参数/卡/空间非法（fatal）
