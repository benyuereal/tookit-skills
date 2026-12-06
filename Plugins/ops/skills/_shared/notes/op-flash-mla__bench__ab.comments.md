# op-flash-mla/bench/ab.py 的注释段（迁出 .py，COMP-SKILLS）

### line 1

#!/usr/bin/env python3

### line 2

# -*- coding: utf-8 -*-

### line 19

#: _measure 的附带信息（单轮内真实迭代次数）。交付物的 iters 下限门要它。

### line 76

# **默认跑前置检查**（scripts/bench_preflight.py）。

### line 77

# 2026-11-25 的 5 小时根因是「设备绑定方式」问题 —— 纯 torch 探活查不出，

### line 78

# 必须用自定义 kernel 试。默认检查是为了不依赖「谁记得跑」。

### line 94

# 命令行覆盖：让 loop.py 的 --s/--topk/--nvalid/--heads 能真正生效

### line 101

# measure_mode 必须可选：aiter/loop 的 claim 只在 event_isolated 口径下成立

### line 102

# （hcu 后端 kernel 间会重叠，背靠背对内联实现系统性有利）。

### line 103

# 2026-12-05：本卡原先把口径写死成 back-to-back，于是所有 run 都只能

### line 104

# INCONCLUSIVE —— 有实测收益也 claim 不了。

### line 136

# `_name` 是**档位名**（shapes.yaml 的键），账本蒸馏/knowledge 门

### line 137

# 按它归档；缺了它记录会被判「不属于任何形状」（实测：flash-mla 的

### line 138

# 记录 shape='' ⇒ distill 永远认不出，best_known 恒空 ⇒ promote 不可达）。

### line 139

# `_name` 要**带上区分参数**：同一个档位名（decode-glm53）在不同 S 下

### line 140

# 耗时差 3 倍（S=32 0.23ms vs S=128 0.71ms）。只写档位名会让归因

### line 141

# 把两个形状的数放在一起比（实测：ablate 拿 S=128 的消融件去比

### line 142

# S=32 的冠军，得出 3 倍的假归因）。

### line 181

# 逐位一致性由 accuracy probe 判；这里不猜

### line 190

# 单轮真实迭代数在跑完才知道 —— 必须在这里回填，不能在构造 out 时取（那时还是 0）。

