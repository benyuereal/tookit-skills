# pmc_probe - module notes (verbatim from scripts/pmc_probe.py module docstring)

pmc_probe —— 逐个数一遍：这个 PMC 字段在本机到底采不采得到。

为什么必须有这个工具
--------------------
`scripts/pmc.py` 里有一个 COUNTERS 元组，但那个元组只说明**解析器知道这些名字**，
不说明**本机采得到**。这两件事被混为一谈过：
`surfaces.yaml` 的 check 字符串里写着 `pmc: GRBM_COUNT / SQ_WAVES`，
`op-profiling/references/cards.md` 说 occupancy 用 `SQ_WAVES ÷ GRBM_COUNT`，
而 `SQ_WAVES` 在这台机器的 PMC CSV 里**根本不存在**。

后果是决策树里写了采不到的指标，agent 拿 0 当「没问题」——这是最难发现的一类错。

本工具的判据
------------
对一个真跑出来的 PMC CSV 逐列核对，输出三态：
  present   列存在且有非零值           → 可以写进判据
  all_zero  列存在但全为 0             → **不一定可用**：可能真没发生，也可能没启用
  missing   列不存在                   → 本机采不到，判据里不许出现

`all_zero` 单列出来是刻意的：把它当 0 直接下结论，就是把「没采到」当成「没发生」。

顺带发现（2026-11-24 实测）
--------------------------
CSV 自带 `grd`（网格）、`wgr`（每工作组线程数）、`lds`、`arch_vgpr`、
`accum_vgpr`、`sgpr`、`wave_size` 这几列——**G5 的放置条件可以直接从 PMC CSV 取真值**，
不必依赖编译产物 `.so` 还在不在。这比 `inspect_so.py` 更贴近「这次测量实际跑的是什么」。

用法
----
    # 采一份（注意：本版 hipprof 不认 `--` 分隔符，直接跟命令）
    HIP_VISIBLE_DEVICES=6 hipprof --pmc --pmc-type 3 -o /tmp/pmcout/x python3 my.py

    python3 -I scripts/pmc_probe.py /tmp/pmcout/x.csv
    python3 -I scripts/pmc_probe.py /tmp/pmcout/x.csv --json
    python3 -I scripts/pmc_probe.py --selftest
