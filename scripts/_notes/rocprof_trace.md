# rocprof_trace - module notes (verbatim from scripts/tools/rocprof_trace.py module docstring)

rocprof_trace —— `rocprofv2` / `hipprof` 的**统一 trace 包装器**（三种模式，一个 JSON）。

## 三种模式（都是本机实测可跑的真工具，不是别名）

| mode | 真命令 | 产出 | 用在 |
|---|---|---|---|
| `kernel-trace` | `rocprofv2 --kernel-trace -d <out> <cmd>` | 每次 launch 一行（grid/workgroup/耗时） | 单 kernel dispatch 归因 |
| `att` | `rocprofv2 -i <cfg> --plugin att <ISA> --mode off <cmd>` | `*.att` 原始指令级 trace + `*_kernel.txt` | **SQTT 等价物**（AMD ATT） |
| `kernel-stack` | `hipprof --kernel-stack --hip-trace -d <out> <cmd>` | `*.hipstack.csv`（调用栈） | 谁调它 / 调用链 |

统一输出：`<out>/trace.json`（schema 见下），stdout 也打印摘要。**人读细节留在原件里**，
本脚本只做「归一化 + 结论」，不改写工具数据。

## 关于 ATT（重要，别再把「跑不通」说成「不存在」）

* `--plugin att` **真存在**：`rocprofv2 --help` 列出 `att`，`libatt_plugin.so` 存在，
  采集真的产出 `.att` 二进制（本机实测 85 KB / shader-engine）。
* **后处理跑不通**：`libexec/rocprofiler/att/att.py` 第 8 行 `import matplotlib.pyplot`，
  本机 DTK 的 python3 没装 matplotlib → 采集完成后的分析阶段 `ModuleNotFoundError`。
  所以本脚本用 `--mode off`（只采集、不分析），把**采集成功/分析缺失**分开报：
  `collect.ok=true` 而 `analyze.ok=false`，`known_issue` 写明缺什么。
* ISA 文件用 `dccobjdump --inputs=<bin> --recompile` 生成（落 cwd 的 `<name>-gfxNNN-0.s`），
  ATT 的第一个位置参数就是它。

## 用法

    # 1) kernel 级 dispatch trace（最常用）
    python3 -I scripts/rocprof_trace.py --mode kernel-trace --out /tmp/kt \
        -- python3 -I scripts/pmc_kernel_driver.py --card <卡>

    # 2) 指令级 trace = SQTT 等价物（--isa 不给就自动 dccobjdump 抽）
    python3 -I scripts/rocprof_trace.py --mode att --out /tmp/att -- /tmp/hello

    # 3) kernel 调用栈
    python3 -I scripts/rocprof_trace.py --mode kernel-stack --out /tmp/ks -- /tmp/hello

    # 只看工具在不在 / 参数长什么样（不烧卡）
    python3 -I scripts/rocprof_trace.py --probe
    python3 -I scripts/rocprof_trace.py --mode att --help-tool

退出码：0 成功；1 工具跑了但没产出（含 ATT 分析缺失）；2 用法错误；3 工具不可用；4 参数校验失败。
