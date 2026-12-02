# 性能分析工具链：PMC 真跑 · 三轴 gap（advisory）· XCompute 明确不可用

> 2026-12-02 · task-24（D·性能分析工具链）
> 业主验收原话：「我们需要看到**确实进行 PMC 分析了，确实进行 XCompute 等工具分析了**」。
>
> **本文所有数字都来自本次真跑的产物**（`<卡>/runs/pmc/<ts>.json` + 原始 CSV），
> 命令、返回码、工具自己的日志签名、CSV 指标行全部贴在下面，可直接复跑核对。
> 工具不可用的部分**如实写 explicit-unavailable 并给出探测输出**——诚实比好看重要。

## 0. 结论先行

| 项 | 结论 | 证据（本机真实路径） |
|---|---|---|
| **PMC 真跑** | ✅ `hipprof --pmc --pmc-type 3` 跑通，采到卡内真实 Triton kernel **`_gemm1_swiglu`** | `Plugins/ops/skills/op-moe-layer-l1/runs/pmc/20261202T193649.json` + `…-raw/pmc.csv`（54,562 B / **206 列**） |
| **三轴 gap** | ✅ `gaps={compute:0.5808, memory:0.8089, latency:0.0093}`，`gap_kind="advisory"`，**无 `near_peak` 判据** | `Plugins/ops/skills/op-moe-layer-l1/roofline.json` |
| **PMC↔模型交叉核对** | ⚠️ 实测 `lds=32768` ≠ 模型公式 65536；`arch_vgpr=80 × 512 线程` ⇒ **驻留短板可能是 VGPR 而不是 LDS** | `roofline.json.pmc_crosscheck` |
| **XCompute** | ❌ 本机**没有** `xprof`/`xcompute`/`xcu` ⇒ **证据链 explicit-unavailable**（不假装跑通） | `…/runs/xcompute/20261202T194130.json` |
| **rocprof** | ✅ 存在于 `/opt/dtk/rocprofiler/bin/rocprof`（**不在 PATH**）且真跑通过；一次 9 个 metric 会 `Context Create failed`，4 个可以 | 见 §2.3 |
| **L3（真 claude）** | ✅ **1 passed**（259.9s）：transcript 里出现 `hipprof --pmc`；agent 产出 `evidence.json` 含真实 `lds=32768` | `runs/l3/pmc-claude-20261202T200130/`（见 §6） |
| **单元测试** | ✅ `pytest Plugins/ops/tests/test_perf_tools.py -q` → **9 passed** | §7 |

## 1. 工具探测（先探测，再采集）

一条命令（**不烧卡**）：

```bash
python3 -I scripts/pmc_tools.py probe
```

本机真实输出（2026-12-02 19:26 前后，node3 / 容器 `qwen38-yuebin-dflash2`）：

```text
PMC 工具：
  hipprof  available=True  path=/opt/dtk/bin/hipprof
  rocprof  available=True  path=/opt/dtk/rocprofiler/bin/rocprof
  primary=hipprof
XCompute 工具：
  xprof    available=False path=None
  xcompute available=False path=None
  xcu      available=False path=None
  available=False  why=本机没有 xprof / xcompute / xcu 任一可执行文件（已查 PATH 与
  /opt/dtk/bin、/opt/hyhal/bin）—— XProf 采集与 XCompute 分析都不可用。
  XCompute 的 section 视图无法产出，PMC 证据链只能走 hipprof。
```

判据不是「文件存在」就算可用：`probe_tool()` 会真跑 `-h` 并把工具有没有 `--pmc`
（hipprof）或 `pmc/metrics.xml`（rocprof）写进 `signature_hits`；探测不到就
`available=False` + 记录搜过哪些路径。**本机结论：PMC 只有 `hipprof` 可用；
XProf/XCompute 不可用。**

## 2. PMC 真跑（验收核心）

### 2.1 真跑命令（封装版，一条命令从采集到证据）

```bash
python3 -I scripts/pmc_tools.py collect \
  --card Plugins/ops/skills/op-moe-layer-l1 --device 7 --iters 6 --roofline
```

它实际执行的工具命令（证据 JSON 的 `command_str`，逐字）：

```text
/opt/dtk/bin/hipprof --pmc --pmc-type 3 -o pmc \
  /usr/bin/python3 -I /workspace/tookit-skills/scripts/pmc_kernel_driver.py \
  --card /workspace/tookit-skills/Plugins/ops/skills/op-moe-layer-l1 --iters 6
```

被采集的 kernel **不是 mock**：`scripts/pmc_kernel_driver.py` 加载卡自己的
`baselines/impl.py`（Triton 写的 gemm1_swiglu / gemm2 / combine），按 `pub-2048`
形状跑真实 MoE 层。所以 PMC 采到的就是 `roofline.json` 建模的那个 kernel。

工具自己的日志（证据 `tool_log_excerpt`，**签名 `HIP_PROF:process begin` 是硬闸门**，
没有它就不许写 `collected`——这是防「假 CSV」的机制）：

```text
kernel_driver card=op-moe-layer-l1 shape={'M': 2048, 'H': 1024, 'I': 512, 'E': 8, 'TOPK': 2} \
  device=BW1101 median_us=5862.71 min_us=5691.66
kernel_driver out=[2048, 1024] first_call_s=1.03
HIP_PROF:on Wed Dec  2 19:36:51 2026
HIP_PROF:process id '2273729'
HIP_PROF:db file 'pmc.db'
HIP_PROF:out put file 'pmc'
HIP_PROF:profiling ' /usr/bin/python3 -I …/scripts/pmc_kernel_driver.py --card … --iters 6'
HIP_PROF:process begin
HIP_PROF:process end run total cost:44(s)
HIP_PROF:finish
```

> ⚠️ `median_us=5862.71` 是**开着 profiler 时的耗时**（串行重放 + 记录开销），
> **不能当性能结论**。证据里把 `collector_overhead_s`（44.43 s）与
> `timing_caliber` 单列，最终收益一律用未开 profiler 的 `op-bench` 计时。

### 2.2 CSV 是真实的（206 列，含放置条件真值）

```text
Index,KernelName,gpu-id,queue-id,queue-index,pid,tid,grd,wgr,lds,scr,arch_vgpr,
accum_vgpr,sgpr,wave_size,sig,GRBM_COUNT,GRBM_GUI_ACTIVE,SQ_ACTIVE_INST_VALU,
SQ_INSTS_FLAT_LDS_ONLY,SQ_INSTS_LDS,SQ_INSTS_VALU,SQ_INSTS_VMEM_RD,…
```

解析器（`scripts/pmc.py`，**唯一权威实现，本模块不重写解析**）选中的稳态行
（`row_mode=steady`：单次 GRBM 最小的行，避开首次 launch 虚高 ~40%）：

| 列 | 值 | 列 | 值 |
|---|---|---|---|
| Index | 30 | GRBM_COUNT | 148,599 |
| KernelName | `_gemm1_swiglu` | SQ_INSTS_VALU | 2,512,064 |
| grd | 163,840 | SQ_INSTS_LDS | 632,832 |
| wgr | 512 | SQ_LDS_BANK_CONFLICT | 75,776 |
| **lds** | **32,768** | SQ_WAIT_INST_LDS | 2,896,465 |
| **arch_vgpr** | **80** | TA_TA_BUSY（跨实例求和） | 3,693,233 |
| sgpr | 32 | TCP_TCP_TA_DATA_STALL_CYCLES | 57,543 |
| **wave_size** | **64** | TCC_HIT / TCC_MISS | 938,372 / 264,838 |
| scr | 0 | BeginNs → EndNs | …599333 → …697092（97,759 ns） |

CSV 共 61 行数据、`_gemm1_swiglu` 占 13 次 launch；`grp` 维 163,840 = 320 CTA × 512 线程，
与模型 `launch_ctas=320` 对得上。

### 2.3 另外验证过的采集路径：`rocprof`（存在但有限制，如实记）

`rocprof` 不在 PATH，但存在且能跑通（4 个 metric 的批）：

```bash
/opt/dtk/rocprofiler/bin/rocprof -i roc.txt -o roc_out.csv python3 /tmp/pmcout1/_smoke.py
```

```text
RPL: on '261202_191332' from '/opt/dtk/rocprofiler' in '/tmp/rocprofout1'
RPL: profiling '"python3" "/tmp/pmcout1/_smoke.py"'
RPL: input file 'roc.txt'
RPL: output dir '/tmp/rpl_data_261202_191332_2234643'
smoke done (1024, 1024)
ROCPRofiler: 7 contexts collected, output directory /tmp/rpl_data_…/input0_results_…
File 'roc_out.csv' is generating
```

产出的 CSV（`roc_out.csv`，12,536 B）表头：

```text
Index,KernelName,gpu-id,queue-id,queue-index,pid,tid,grd,wgr,lds,scr,arch_vgpr,
accum_vgpr,sgpr,wave_size,sig,obj,GRBM_COUNT,SQ_INSTS_VALU,SQ_INSTS_LDS,SQ_INSTS_VMEM_RD
```

GEMM 那一行（真实值）：`grd=32768 wgr=256 lds=28672 arch_vgpr=80 sgpr=112 wave_size=64
GRBM_COUNT=106997 SQ_INSTS_VALU=707072 SQ_INSTS_LDS=393216 SQ_INSTS_VMEM_RD=98304`。

**限制（实测，已写进探测 notes）**：一次请求 9 个 metric（`GRBM_COUNT TCC_MISS
TCP_TCP_TA_DATA_STALL_CYCLES TA_TA_BUSY SQ_INSTS_VALU SQ_INSTS_LDS
SQ_LDS_BANK_CONFLICT SQ_WAIT_INST_LDS`）会：

```text
9 metrics
Error: Context Create failed
/opt/dtk/rocprofiler/bin/rocprof: line 300: … Aborted (core dumped)
```

⇒ rocprof 只作**降级路径**（`ROCPROF_METRIC_BATCHES` 分批）；本仓主路径是 hipprof
（一次给 206 列，含 gap 需要的 TCC_MISS / TA_* / TCP_*）。

### 2.4 证据文件（结构化，可核验）

`<卡>/runs/pmc/20261202T193649.json` 的关键字段（全部真实值）：

```json
{
  "schema": 1, "kind": "pmc", "status": "collected",
  "tool": "hipprof", "tool_path": "/opt/dtk/bin/hipprof",
  "tool_signature": "HIP_PROF:process begin", "returncode": 0,
  "kernel": "_gemm1_swiglu", "launches": 13, "row_index": 30, "row_mode": "steady",
  "cu": 64, "wall_ns": 97759.0,
  "source_csv": "…/runs/pmc/20261202T193649-raw/pmc.csv",
  "csv_bytes": 54562, "csv_columns": 206,
  "csv_sha256": "…", "profiled_source_sha256": "02679bad5dea275f…",
  "profiled_files": [
    {"rel": "scripts/pmc_kernel_driver.py", "sha256": "7696f345…"},
    {"rel": "Plugins/ops/skills/op-moe-layer-l1/baselines/impl.py", "sha256": "3bef54fa…"},
    {"rel": "Plugins/ops/skills/op-moe-layer-l1/baselines/kernels.py", "sha256": "5d271466…"}
  ],
  "gpu_fingerprint": {"before": {"hcu_pct": 15.6, "sclk_mhz": 1350, "contended": false},
                      "after":  {"hcu_pct": 0.0,  "sclk_mhz": 1200, "contended": false},
                      "same_window": true},
  "collector_overhead_s": 44.43,
  "timing_caliber": {"kernel_event": "CUDA event（只对账）", "pmc_wall": "dispatch 跨度",
                     "collector_overhead_s": 44.43,
                     "note": "采集有开销：采集中的耗时不能当性能结论"},
  "analysis_status": "not_reviewed",
  "parser": {"parser": "scripts/pmc.py", "sha256": "a38d56eb…", "row_mode": "steady"}
}
```

三条纪律落在字段上：
① `tool` 只写真调用的工具名（本机没有 xprof，写 xprof 就是造假）；
② `profiled_source_sha256` 绑定「采的就是这份源码」（`code-object 分析只接受源码与
二进制 hash 匹配的产物；旁边同名 .so 不是证据`）；
③ `analysis_status: "not_reviewed"`——**采集完成 ≠ 分析完成**。

## 3. 三轴 gap（advisory，不是判据）

### 3.1 输出（`<卡>/roofline.json`，真实值）

```json
{
  "gaps": {"compute": 0.5808, "memory": 0.8089, "latency": 0.0093},
  "gap_kind": "advisory",
  "gap_note": "只用于排序，**不用于宣布 bound / near_peak**；三轴都小也不许 early-stop（到顶由 op-gate 两级天花板门另判）",
  "gap_semantics": "Δ = 该轴上未达成比例（0=已贴该轴估计上限，1=完全未利用）；大 ⇒ 建议先看该轴。advisory，不是判据",
  "gaps_degraded": false,
  "gap_order": ["memory", "compute", "latency"],
  "gap_evidence": {
    "compute": {"value": 0.5808, "unit": "ratio",
                "denominator": {"kind": "same_shape_achievable_tf", "tf": 213.9, "source": "调用方传入（同形状实测可达）"}},
    "memory":  {"value": 0.8089, "unit": "ratio",
                "denominator": {"kind": "streaming_read", "gbps": 1870,
                                "source": "constants.yaml:memory.stream_read_peak（纯读档，与 write 1692 不可混用）"},
                "measured": {"dram_read_bytes": 33787648, "read_gbs": 357.3,
                             "time_ns": 94560,
                             "time_caliber": "PMC dispatch 跨度 EndNs-BeginNs（不是 bench 耗时）"}},
    "latency": {"value": 0.0093, "unit": "ratio",
                "denominator": {"kind": "cu_x_grbm_cycles", "value": 9174912},
                "aux_metrics": {"sq_wait_inst_lds_per_grbm": 20.44,
                                "sq_wait_inst_lds_per_cu_cycle": 0.319,
                                "note": "wave 级等待事件，未归一成 fraction；只作相对比较"}}
  }
}
```

### 3.2 公式与语义（为什么这么算）

借鉴 cuda-optimized-skill 的 Δc/Δm/Δl（`roofline.py:84-162`）与它的 DCU 移植版
`hygon-hip-kernel-optimizer/scripts/roofline.py:19-46` 的 `compute_deltas`，**只借语义**：

- **Δc = 1 − achieved_tf / achievable_tf**（分母=同形状实测可达，已被 discipline ① 闸门检查）
- **Δm = 1 − 内存地板/实测**。有 PMC 时：`ΣTCC_MISS×128B ÷ (EndNs−BeginNs) ÷ 1870 GB/s`
  （只计读 ⇒ 是内存利用率下界、Δm 上界）；无 PMC 时用必要字节下限模型
  （读 1870 / 写 1692 两档分母，**不混用**）。
- **Δl = Σ TCP_TCP_TA_DATA_STALL_CYCLES / (CU × GRBM_COUNT)**，即有分母的 stall
  fraction（TA 数据缺失停顿周期占比）。无 PMC ⇒ `None` + `gaps_degraded=true`
  （**未知不是 0**；不许拿指令条数冒充）。

**为什么不抄它的 near_peak 硬 early-stop**：它自己的 DCU 移植版已经把它废了
（`hygon/scripts/roofline.py:100-102` 固定 `near_peak:False` / `bound:"unresolved"` /
`budget_kind:"advisory_maximum"`），且本仓 OP-GATE-001 明文规定「当前结构到顶 ≠ 物理到顶」。
所以本模型**不输出 `near_peak` 布尔、不 early-stop**：`advisory_axis_order()` 只返回排序 +
`blocks: false`；三轴都 0 也只是排序，不是停。测试
`test_no_near_peak_boolean` / `test_gaps_used_only_for_ordering` 把这条钉死。

### 3.3 PMC 真的参与了分析：模型假设被实测打上一个问号

`roofline.json.pmc_crosscheck`（由 PMC 的 `lds/arch_vgpr/wgr/wave_size` 直接计算）：

```json
{"tool": "hipprof", "kernel": "_gemm1_swiglu",
 "lds_bytes_model": 65536, "lds_bytes_pmc": 32768, "lds_match": false,
 "wave_size_model": 64, "wave_size_pmc": 64, "wgr_threads_pmc": 512, "arch_vgpr_pmc": 80,
 "residency_by_lds": 2, "residency_by_vgpr": 1, "likely_limiter": "vgpr",
 "min_residency_bound": 1,
 "note": "PMC 实测放置条件 vs 模型公式；不一致 ⇒ 回模型核对，不许在此改判据"}
```

读法：模型按 `(BM·BK + BK·BN)×2B×stages` 估出 64 KB LDS 并据此判「1 CTA/CU」；
**实测这个 Triton kernel 只用 32 KB LDS**，但 `80 VGPR × 512 线程 = 40,960 VGPR/CTA`
在 65,536 VGPR/CU 的预算下**只够 1 个 CTA** ⇒ 驻留短板更像 VGPR。这是**证据不是结论**
（768-VGPR 模式预算不同，未验证），所以只写进 `pmc_crosscheck`，**不改** `resident`
判据——避免第二套真值源。这条正是「PMC 不只是采了，还真被用来对账」的证明。

## 4. XCompute：本机不可用（explicit-unavailable，不假装）

`python3 -I scripts/pmc_tools.py xcompute --card Plugins/ops/skills/op-moe-layer-l1`
落盘 `…/runs/xcompute/20261202T194130.json`：

```json
{
  "kind": "xcompute", "status": "explicit_unavailable",
  "tool": null, "tool_path": null,
  "why": "本机没有 xprof / xcompute / xcu 任一可执行文件（已查 PATH 与 /opt/dtk/bin、/opt/hyhal/bin）—— XProf 采集与 XCompute 分析都不可用。XCompute 的 section 视图无法产出，PMC 证据链只能走 hipprof。",
  "probed": {"xprof": {"available": false, "path": null, "error": "not found（试过 /opt/dtk/bin/xprof, /opt/hyhal/bin/xprof, xprof）"},
             "xcompute": {"available": false, "path": null, "error": "not found（试过 /opt/dtk/bin/xcompute, xcompute）"},
             "xcu": {"available": false, "path": null, "error": "not found（试过 /opt/dtk/bin/xcu, xcu）"}},
  "impact": "XCompute 的 section 视图（speed_of_light / compute_workload / memory_workload / occupancy / scheduler_statistics）无法产出；本仓的 PMC 证据链改走 hipprof",
  "reference_commands": ["xprof --devices 0 --kernels <kernel> --dispatches 3 --sections speed_of_light,memory_workload,occupancy --output-dir profile/base python repro.py",
                          "xprof --devices 0 --kernels <kernel> --dispatches 3 --metrics SQ_WAVES,SQ_INSTS_VALU,L2CacheHit --output-dir profile/m python repro.py",
                          "xcu --list-sections"],
  "next_step": "装 DTK 的 XProf/XCompute（或 xcu）后重跑；探测是运行时的，装了自动转 available",
  "analysis_status": "not_reviewed"
}
```

**这就是「XCompute 等工具分析」的诚实答案**：本机没有这套工具，所以证据链是
**explicit-unavailable**；探测输出、参考命令、装好后怎么重跑全部留档。
`test_xcompute_available_or_explicit_unavailable` 断言它**明确报不可用**
（`ToolUnavailable` message 带 `explicit-unavailable`），不是 skip、不是静默。

## 5. 变异验证（证明测试真的会红）

把 `scripts/pmc_tools.py` 的采集改成「不调工具、直接生成假 CSV」：

```python
# MUTATION：不真调工具
fake = os.path.join(raw_dir, "pmc.csv")
open(fake, "w").write("Index,KernelName,GRBM_COUNT,lds,wave_size\n0,fake_kernel,1000,1,64\n")
rc, log = 0, ""
csvs = [fake]
```

```text
$ python3 -m pytest Plugins/ops/tests/test_perf_tools.py -q \
      -k "collects_real_csv or evidence_written"
… CollectorUnverified: 采集未通过工具签名校验（tool=hipprof，
  期望 ('HIP_PROF:process begin', 'HIP_PROF:finish')）；CSV=…/pmc.csv
short test summary info
ERROR Plugins/ops/tests/test_perf_tools.py::test_pmc_collects_real_csv
ERROR Plugins/ops/tests/test_perf_tools.py::test_pmc_evidence_written
```

⇒ **第 5/6 条（`test_pmc_collects_real_csv` / `test_pmc_evidence_written`）变红**，
证明「假 CSV 不调工具」骗不过这条证据链。验证后已还原（`grep -c MUTATION` = 0）。

## 6. L3：真 Claude 会话是否真的调了 PMC

**为什么必须 L3**：本仓 `scripts/pmc.py` / `pmc_probe.py` / `pmc_collect.py` 三件都在，
但 `harness/arms/c.py` 的 CLAUDE.md 里 grep `pmc|hipprof|profiling` = 0 命中 ⇒ 真实优化
会话里 agent **从不知道有 PMC**。单元测试只能证明「函数能跑」，证明不了「agent 会调用」。

实现见 `Plugins/ops/tests/test_perf_l3_real_claude.py`（`@pytest.mark.l3`，默认 skip，付费）：

```bash
OPS_L3=1 python3 -m pytest Plugins/ops/tests/test_perf_l3_real_claude.py -q -s
```

它做的事：造一个最小环境（真 GPU kernel + 明确要求采 PMC 的 `CLAUDE.md`）→
以 `opb_c` 用户真跑 `/opt/opbench-node/bin/claude -p …` → **从 transcript 核验**：

- `~/.claude/projects/<slug>/*.jsonl` 里必须出现同时含 `hipprof` 与 `--pmc` 的 Bash 调用；
- workspace 里必须有 `evidence.json`：`tool == "hipprof"`、`source_csv` 存在、
  `kernels[].lds` 是 PMC CSV 里的真实数字（>0、`wave_size == 64`）；
- 证据归档到 `runs/l3/pmc-claude-<ts>/`（`runs/` 是 gitignored 运行态目录）。

**本次真跑结果（2026-12-02 20:01–20:05，`1 passed in 259.88s`，成本约 $0.1–0.3）**：

```text
$ OPS_L3=1 python3 -m pytest Plugins/ops/tests/test_perf_l3_real_claude.py -q -s
L3 PASS：agent 真调了 PMC；证据归档 /workspace/tookit-skills/runs/l3/pmc-claude-20261202T200130
1 passed in 259.88s (0:04:19)

会话 1：wall_s=222.0，rc=claude_rc=1   （模型自己采了 PMC，但没在预算内收尾）
会话 2：wall_s=37.7， rc=claude_rc=0   （续跑：只补写 evidence.json，37 秒完成）
transcript（2 份）：
  …/home/.claude/projects/-tmp-pmc-l3-20261202T200130/caa7ad7a-….jsonl
  …/home/.claude/projects/-tmp-pmc-l3-20261202T200130/f0206f10-….jsonl
```

agent 实际执行的 PMC 命令（从 transcript 的 Bash tool_use 里原样抽出）：

```bash
timeout 900 /opt/dtk/bin/hipprof --pmc --pmc-type 3 -o results/ python3 kernels/work.py 2>&1 | tail -40; echo "=== EXIT: $? ==="
```

agent 产出的 `evidence.json`（**数字全部来自真 CSV**，不是小编写）：

```json
{"tool": "hipprof",
 "source_csv": "results/pmc_results_2365209.csv",
 "kernels": [
   {"short_name": "distribution_elementwise_grid_stride_kernel (normal_kernel / nullary)",
    "lds": 0, "wave_size": 64, "arch_vgpr": 48, "sgpr": 48, "dispatches": 2, "grid": 163840},
   {"short_name": "Cijk_Ailk_Bljk_BBH (Tensile GEMM)",
    "lds": 32768, "wave_size": 64, "arch_vgpr": 128, "sgpr": 112, "dispatches": 20, "grid": 32768}
 ]}
```

⇒ **真实 Claude 会话在明确要求下确实调了 `hipprof --pmc` 并解析了 CSV**，
而不是「文档里写了但没人用」。

## 7. 测试与回归

```bash
# 本任务新增（9 条：gap 3 + PMC 4 + XCompute 2）
python3 -m pytest Plugins/ops/tests/test_perf_tools.py -q     # 9 passed（含真 GPU 采集）
# L3（付费，默认 skip）
OPS_L3=1 python3 -m pytest Plugins/ops/tests/test_perf_l3_real_claude.py -q -s
# 全量（不新增失败）
python3 -m pytest Plugins/ops -q
```

| 用例 | 断言什么 | 要不要 GPU |
|---|---|---|
| `test_gaps_present_and_advisory` | `gaps` 三键 + `gap_kind=advisory` + 每轴 definition/source/scope | 否 |
| `test_no_near_peak_boolean` | 输出里**没有** `near_peak`/`early_stop` 判据字段 | 否 |
| `test_gaps_used_only_for_ordering` | 给不给 PMC，`binding/layer/consumer_actions` 完全一致；三轴全 0 也不 block | 否 |
| `test_pmc_tool_available_or_explicit_unavailable` | 探测有路径/帮助输出；清空候选 ⇒ 抛 `explicit-unavailable` | 否 |
| `test_pmc_collects_real_csv` | 真跑 hipprof → CSV ≥100 列、含 `lds/wave_size/SQ_LDS_BANK_CONFLICT`、指标行真实 | **是** |
| `test_pmc_evidence_written` | `<卡>/runs/pmc/*.json`、`tool=hipprof`、`source_csv` 存在、`analysis_status=not_reviewed` | **是** |
| `test_pmc_evidence_has_source_sha` | `profiled_source_sha256` 与源码、`csv_sha256` 与 CSV 都对得上 | **是** |
| `test_xcompute_available_or_explicit_unavailable` | 三工具逐个 `available=false` + 明确报不可用 | 否 |
| `test_xcompute_evidence_written` | 落 `explicit_unavailable` 证据（`tool=null`、why、参考命令） | 否 |
| `test_perf_l3_real_claude.py::test_agent_actually_runs_pmc` | 真 Claude 会话 transcript 必须含 `hipprof --pmc`，且产出含真实 lds 的 evidence.json（`@pytest.mark.l3`，默认 skip） | **是**（真 claude + GPU） |

## 8. 复现

```bash
# 1) 探测（不烧卡）
python3 -I scripts/pmc_tools.py probe
# 2) 真采（GPU；先 hy-smi 挑空闲卡）
python3 -I scripts/pmc_tools.py collect --card Plugins/ops/skills/op-moe-layer-l1 --device 7 --roofline
# 3) XCompute（本机落 explicit-unavailable 证据）
python3 -I scripts/pmc_tools.py xcompute --card Plugins/ops/skills/op-moe-layer-l1
# 4) 用已有证据重算 roofline.json
python3 -I scripts/pmc_tools.py apply-roofline --card Plugins/ops/skills/op-moe-layer-l1
# 5) 单测
python3 -m pytest Plugins/ops/tests/test_perf_tools.py -q
```

## 9. 已知边界（不许当成结论的部分）

1. **采集窗口的耗时不是性能结论**：`median_us=5862.71` 是开着 profiler 的数；
   最终收益用未开 profiler 的 `op-bench` 计时。证据里两个字段分开存。
2. **GPU 共享**：本次采集窗口 `--device 7`，前 HCU 15.6% / sclk 1350 → 后 0% / sclk 1200；
   `gpu_fingerprint` 记录同窗口前后快照与 `contended` 标记（阈值 20%）。
   被占窗口的数据要打折——PMC 计数器本身按 kernel 统计，但 stall 类指标会被抬高。
3. **Δm 只计读**（TCC_MISS×128B），是利用率下界 / Δm 上界；写流量未计。
4. **Δl 只覆盖 TA 数据停顿一路**，不含依赖/发射等待（本机 PMC CSV 没有可比分母计数器）。
5. **PMC 交叉核对只写证据不改判据**：`lds_match=false` 是「回模型核对」的信号；
   `residency_by_vgpr` 用的是 `constants.yaml:vgpr_per_cu=65536`（非 768-VGPR 模式），
   768-VGPR 预算未验证。
6. **XCompute 的 section 视图确实缺失**：本机无 `xprof/xcompute/xcu`；
   装好后 `pmc_tools.py probe/xcompute` 会自动转 available（探测是运行时的）。
7. **L3 的失败模式要知道**：模型单轮不保证一次做完（本次会话 1 用 222s 采完 PMC 但没收尾，
   会话 2 用 37s 只补写 evidence）。所以 L3 测试带一条**针对性续跑**（不是重做），
   每会话 `--max-budget-usd 0.5` 封顶；默认 skip（`OPS_L3=1` 才跑），不进 CI。
8. **`runs/` 不入库**（`.gitignore: **/runs/`）：证据文件物理存在
   `Plugins/ops/skills/op-moe-layer-l1/runs/{pmc,xcompute,l3}/`，但按仓库纪律是
   运行态产物；入库的是**采集器 + 证据 schema + 测试**，可用 §8 复跑重生成。
