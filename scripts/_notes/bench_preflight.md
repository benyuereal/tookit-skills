# bench_preflight - module notes (verbatim from scripts/bench_preflight.py module docstring)

bench_preflight —— 跑任何 bench 之前的前置检查。**默认开，不是可选项。**

## 为什么要有它

2026-11-25 的 5 小时，根因是 `cuda:N`(N>=4) 让自定义 kernel 崩。
工具里没有任何地方在「跑 bench 之前」检查这个。
`env_probe.py` 写出来了，但**如果没人记得跑它，等于没写**。

判决：把它接进 bench 入口，默认执行。想跳过必须显式 `--skip-preflight`，
而那个开关只在「已经手工验过环境」时才该用。

## 三层检查，按代价从低到高

1. **设备绑定**（~10 秒）：cuda:N vs HIP_VISIBLE_DEVICES + cuda:0 对照
   —— 最贵的一坑，最便宜的一查
2. **构建产物**（~1 秒）：传给 bench 的 .so 比源码新吗？符号在吗？
3. **卡干净**（~2 秒）：委托 gpu_guard（使用率 / 可分配）

## 用法（在 ab.py 的 main 里）

    from bench_preflight import preflight
    preflight(device=a.device, sources=[("kernels/x.so", "kernels/x.hip")])

返回 True 表示可以继续。**任何一项失败都返回 False，不抛异常** ——
让调用方决定是退出还是显式跳过。
