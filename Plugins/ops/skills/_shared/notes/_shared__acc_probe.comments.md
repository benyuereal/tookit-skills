# _shared/acc_probe.py 的注释段（迁出 .py，COMP-SKILLS）

### line 59

# loop.py 在卡没声明 defaults.acc_args 时退回 sparse-mla 参数（--qscale/--skv）：

### line 60

# 对逐元素/归约算子无意义，但不能因此报错（报错会让 acc 静默为空）。

### line 95

# 单个变体跑不起来不是整份探针的失败：nonfinite=-1 让 loop.py 看见

### line 96

# "这个 tag 没测成"，而不是假装它过了。

