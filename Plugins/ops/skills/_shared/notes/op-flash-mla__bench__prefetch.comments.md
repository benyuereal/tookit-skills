# op-flash-mla/bench/prefetch.py 的注释段（迁出 .py，COMP-SKILLS）

### line 1

#!/usr/bin/env python3

### line 43

# 两种块索引写法：no-split 内核用 `i_i * BI`，split 内核先算 `idx_in_split = i_i * split_stride + split_idx * BI`。

### line 44

# 认不出的写法一律跳过（宁可不动，也不能把 copy 挪到循环开头而 gather 还用旧索引——那会静默算错）。

### line 67

# 1) 只改写 spilt0~2 的 gather 索引；mask 初始化、spilt3/tail 仍用当前块

### line 68

#    （spilt3/tail 是寄存器直喂 MMA，搬 shared 会慢 1.7×）

### line 69

#    先改这一段再搬 copy —— copy0 在前面插入会挪动所有偏移

### line 71

# 2) 原来在全部 gather 之后的三个 copy 挪到循环体开头（读上一轮预取到的寄存器）

### line 134

# 只在需要跑数值时导入 torch / 卡片工具

