# pmc_tools - module notes (verbatim from scripts/pmc_tools.py module docstring)

pmc_tools —— PMC / XCompute 性能分析工具的 **探测 + 采集 + 证据落盘**。

业主验收原话：「我们需要看到**确实进行 PMC 分析了，确实进行 XCompute 等工具分析了**」。

## 为什么需要这个模块（现状缺口）

本仓已有三件东西，但没有一件产生「工具真的被调过」的证据：

  · `scripts/pmc.py`        —— 只解析 CSV（吃文件，不调工具）
  · `scripts/pmc_probe.py`  —— 只核对字段可用性（吃文件，不调工具）
  · `op-profiling/tools/pmc_collect.py` —— 能调 hipprof，但止于「产出 CSV」，
                             不落结构化证据，不记工具真名/命令/返回码/源码 sha

后果：「PMC 分析过」只能靠人声称，或者「看起来跑过」。本模块把这条链补成
**可核验的证据链**：

    探测（哪个工具真存在、真能 `-h`）
      → 采集（真调；留命令/返回码/工具自己的日志签名）
      → 解析（交给唯一权威 `scripts/pmc.py`，**不重写解析**）
      → 落盘 `<卡>/runs/pmc/<ts>.json`
        （含 `tool` 真名 / `source_csv` / `csv_sha256` / `profiled_source_sha256` /
          `gpu_fingerprint` / `collector_overhead_s` / `analysis_status`）

## 诚实性（本模块最重要的约束，比「跑通」重要）

1. **工具不存在 ⇒ `status: "explicit_unavailable"` + 明确报错**。
   **绝不**生成假 CSV、绝不静默返回空、绝不用别的工具冒充（`tool` 只写真调用的那个）。
2. 本机实测：`hipprof`（`/opt/dtk/bin/hipprof`）与 `rocprof`
   （`/opt/dtk/rocprofiler/bin/rocprof`，**不在 PATH**）可用；
   `xprof` / `xcompute` / `xcu` **不存在** ⇒ XCompute 证据链恒为
   `explicit_unavailable`，直到装上（探测是运行时的，装了自动转 available）。
3. CSV 必须由工具产出：证据带 `tool_signature`（hipprof 的 `HIP_PROF:process begin`、
   rocprof 的 `RPL: profiling`）+ `csv_sha256`；没有签名 ⇒ 判 `collector_unverified`，
   **不写 collected**（这是防「假 CSV」的硬闸门）。
4. `analysis_status: "not_reviewed"`：**采集完成 ≠ 分析完成**（沿用 profile_records.py
   的状态机语义，见 cuda-opt-skill 的 `experiment-artifacts.md`）。

## 2026-12-03 补充：XProf/XCompute/SQTT 不存在，但有等价能力（**不改上面的历史结论**）

上面的结论 2 仍然成立 —— `xprof` / `xcompute` / `xcu` 本机确实不存在，
`collect_xcompute()` 仍应落 `explicit_unavailable`。**本轮新增的是「那拿什么替代」**：

1. **`SQTT` 也不存在**（`find /opt /usr/local /workspace -name "*sqtt*"` 0 结果）。
   但 **`rocprofv2 --plugin att`** 真存在、真能采：它产出 `.att` 原始指令级 trace
   （本机实测：`vadd` kernel 在 2 个 shader engine 上各出 380+ KB）。
   **AMD ATT = Advanced Thread Trace，就是 RDNA/CDNA 的 SQTT 同族能力** ——
   所以「要看指令级执行流」这件事，本机是**能做到**的，别再答「没有」。
   包装器：`scripts/tools/rocprof_trace.py --mode att`（`--mode off` = 只采集不分析）。
   *已知缺陷（**两个依赖，不是一个**）*：ATT 的 python 后处理 `att.py`
     (a) 第 12 行 → `trace_view` → `drawing` → `import matplotlib.pyplot`，
         本机 DTK 的 python3 没装 matplotlib；
     (b) 第 58–63 行 `ROCPROFV2_ATT_LIB_PATH` 指向
         `/opt/dtk/rocprofiler/lib/hsa-amd-aqlprofile/librocprofv2_att.so`，
         **该文件本机不存在**（`find / -name "librocprofv2_att*"` 0 结果）。
     ⇒ **逐指令 CSV 出不来**，但 `.att` 原件可核验。
     注意：只说「装 matplotlib 就行」是**错的**，两个都补上才行。
     这是「工具存在但后处理缺依赖」，不是「工具不存在」。
2. **XCompute 的 section 视图（speed_of_light / memory_workload / occupancy）**
   仍然没有等价物 —— 这层是分析侧 GUI，本机没有。**别拿 ATT 冒充它**：
   ATT 回答「指令执行流」，XCompute 回答「哪个 section 是瓶颈」，两件事不同。
   近似替代：`kernel_trace`（dispatch 级耗时占比）+ `pmc_counters` + `hipprof --pmc`
   的 206 列计数器，「按 section 归类」这步仍缺。
3. 新增两条真工具入口（都在 `engine/toolbox.py` 注册）：
   * `kernel_trace`：`rocprofv2 --kernel-trace` —— 每次 launch 的 grid/耗时/占用；
   * `pmc_counters`：`scripts/tools/pmc_counters.py` —— 本卡可用 PMC 计数器清单
     （从 `gfx_metrics.xml` / `metrics.xml` 解析；`--verify` 可与
     `rocprof --list-basic` 的 1645 条真机枚举核对）。
   **本机实测**：四个 XML 里都没有 `gfx938` 段（`grep -c gfx938` 全 0），
   只能按家族回退到 `gfx9`；回退事实在输出里**逐条标记**，不冒充原生定义。

## 用法

    python3 -I scripts/pmc_tools.py probe                 # 探测 PMC + XCompute（不烧卡）
    python3 -I scripts/pmc_tools.py probe --json
    python3 -I scripts/pmc_tools.py collect --card Plugins/ops/skills/op-moe-layer-l1 --device 7
    python3 -I scripts/pmc_tools.py xcompute --card <卡>    # 不可用 ⇒ explicit-unavailable 证据
    python3 -I scripts/pmc_tools.py selftest              # 无 GPU 自检

    # 2026-12-03 新增（等价能力，不是 XCompute 的替代品）
    python3 -I scripts/tools/pmc_counters.py --list              # 本卡 PMC 计数器清单
    python3 -I scripts/tools/rocprof_trace.py --mode kernel-trace --out /tmp/kt -- <cmd>
    python3 -I scripts/tools/rocprof_trace.py --mode att --out /tmp/att -- <cmd>   # = SQTT 等价物

退出码：0 成功；1 采集/解析失败；2 用法错误；3 工具不可用（explicit-unavailable）。
