# roofline_inputs - module notes (verbatim from scripts/roofline_inputs.py module docstring)

roofline_inputs —— 给「逐卡参数」型 derive 模型补 `<卡>/roofline_inputs.json`。

## 为什么需要（2026-12-04 业主指令）

业主：「不要强依赖卡里面的测试的性能数据。没有性能数据我们可以测试一下，
千万不要让我们流程走不动。比如说 pmc、isa 等数据，可以被测量出来的，
都不要被强依赖，没有就测量。」

现状：`grouped_gemm` 模型的 `MODEL_SPEC['args']` 里大多数字段（E/H/I/M/TOPK/
tile/cu_count）在卡里**本来就写着**（shapes.yaml / roofline_inputs.json 的
同类卡 / baselines 的 config），只有 `achievable_tf` / `measured_us` /
`route_counts` 是「实测类」。原来 `nextstep.analyze_cmd` 见缺
`roofline_inputs.json` 就给**空命令** + need，于是 op-moe-topk-gating /
op-moe-w8a8 这类卡在 analyze 一步**走不动**（实测）。

本脚本把「能推导的字段」从卡里读出来，把「能测量的字段」标成**测法命令**：

  · 能从卡里抄的：E/H/I/M/TOPK（shapes.yaml params / definition.json axes）、
    tile（baselines 的 config 或同族卡已登记值）、cu_count（constants.yaml）、
    pattern（contract.yaml 的 shapes 推访存模式）、bytes_mb（op_bootstrap 的
    access-pattern 算法）
  · 需要实测的：measured_us（→ 跑一次基线，runs/loop 里已有就取最好）、
    achievable_tf（→ calibrate_bf16_peak.py，同形状 dense 实测）、
    route_counts（→ 跑一遍 build_inputs + gate 读 bincount）

## 两种模式

    python3 -I scripts/roofline_inputs.py --card <卡>              # 只打印推导结果 + 缺什么
    python3 -I scripts/roofline_inputs.py --card <卡> --write      # 写 <卡>/roofline_inputs.json
    python3 -I scripts/roofline_inputs.py --card <卡> --write --from-ledger  # measured_us 取账本最好

`--write` 写出来的 `measured_us` / `achievable_tf` / `route_counts` 为 **null**
（= 未知，不是 0）—— 这是 derive 明确要求的「没测就写 null」。这样命令能跑、
产物能出，只是 binding 会判 unknown、layer 判 measured，**如实反映「还没测」**，
而不是让整条链停住。

**不编数**：本脚本只填「从卡里读得到的」与「从其它登记处抄得到的」，
任何需要测的量一律写 null 并打印测法。想填实测值就走 `--from-ledger` / 手填。
