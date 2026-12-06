# op-rmsnorm-fused/kernels/load.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-rmsnorm-fused/kernels/load.py:3

手写 HIP kernel 的最小加载链路（编译 + ctypes 调用）。

## 为什么有这个文件

`op-hip-compile` 讲的是「编译调优」，但没有「从零把第一个 HIP kernel 跑起来」的模板。
结果是 agent 第一次写 HIP 时要自己解决编译 + 加载 + stream 匹配三件事，
而这三件事各自都能卡住人。本文件把它压成 20 行。

## 用法

    from load import load_kernel
    fn = load_kernel("fused_add_rmsnorm_reg.hip", entry="fused_rms_launch")
    fn(x.data_ptr(), r.data_ptr(), w.data_ptr(), y.data_ptr(), ro.data_ptr(),
       M, H, 1e-6)

## 三条必须知道的事（都是本仓踩出来的）

1. **编译期常量必须走 -D，不能运行期传**。`VEC` 若作为函数参数，
   `xv[]/rv[]` 会计出到私有内存（实测 private 0→528B，慢 3.3 倍，且不报错）。
2. **`private` 必须为 0**。溢出到私有内存的 kernel 跑得动、算得对、就是慢 ——
   这种退化在跑分里看起来只是「这个方向不行」，会让人把对的改法判成错的。
3. **stream 用默认流**。kernel 里的 `<<<grid, block>>>` 走默认流，与 torch 的
   默认流一致；要换流必须显式传，不要假设。


### Plugins/ops/skills/op-rmsnorm-fused/kernels/load.py:66

从源码读 `#define NAME val` —— 用来校验 Python 侧的假设与 kernel 里的一致。

    这个函数存在的理由：kernel 里的 THREADS/VEC 是**生成时固化**的，
    Python 侧按 H == THREADS*8*VEC 做前置检查。两者若不一致，
    检查放过了、kernel 却会越界 —— 而且不报错，只算错。
    

### Plugins/ops/skills/op-rmsnorm-fused/kernels/load.py:81

编译并返回可调用的 ctypes 函数。

    check_health=True 时若 private>0 直接抛 —— 见上文第 2 条。
    
