# ablate - module notes (verbatim from scripts/tools/ablate.py module docstring)

ablate.py — 消融归因（纯读：不跑 bench / 不写 runs/ / 不改卡片）。

attribution(m) = ms_ablated(m) - ms_champion（公式借 v7.1；实现不借它：
min(ms) 选冠军、无 MAD 噪声门、不认 measure_mode 三处都会把噪声变成结论）。
每个 tag 取 runs/loop 最新记录；显著性复用 engine/loop.py 的 _significant()
（= judge() 的 3×max(MAD)），可 claim 性复用 scripts/measure_mode.py ——
判据只有一份实现。spec 格式见 --selftest 的 _case。
用法: python3 -I scripts/ablate.py --card <卡> --spec /tmp/x.yaml [--json]
退出码: 0 ok；1 unexplained / no_significant_attribution；2 用法/spec/数据错误。
