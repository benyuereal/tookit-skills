# HIP 编译 FAQ（真臂踩过的坑，按出现顺序）

> 目的：aicc/hipcc 的错误信息不友好，这里把「已经踩过、有确定修法」的坑列出来，
> 别让 agent 每次重新试。来源：attempt-38/43/46 真实构建日志。

## 1. bf16 类型

- **必须** `#include <hip/hip_bfloat16.h>`；可用类型名 `hip_bfloat16`，
  `__hip_bfloat16` 在部分 DTK 是未定义别名。
- `hip_bfloat16(float)` 是 **explicit** 构造：`hip_bfloat16 x(f)` 或 `static_cast<hip_bfloat16>(f)`；
  不能 `hip_bfloat16 x = f`。
- 常用转换：`__bfloat162float(x)`、`hip_bfloat16(f)`、`hip_bfloat162` 打包（2 个 bf16 一条 32 位。
- 不要用 `torch` 的 bf16 类型进 device code。

## 2. 编译命令（卡内 `build.sh` 已封装）

```
aicc -O3 --offload-arch=gfx938 -fPIC --shared \
     -mllvm=-support-768-vgprs=true \
     -I third_party kernels/moe_ops.cpp -o kernels/libmoe_ops.so
```
注意：
- `SRC=... OUT=... bash kernels/build.sh`（env 形式，别用位置参数）
- 需要 >256 VGPR 时必须 `-mllvm=-support-768-vgprs=true`（否则编译失败/被截断）
- 生成的 `.so` 会写进 `kernels/`，**别提交**（.gitignore 已排除）

## 3. ctypes / 入口

- 入口函数用 `extern "C"`，签名固定（见 README）：返回 int，0=成功
- `hipStream_t` 从 torch 取：`torch.cuda.current_stream().cuda_stream`
- Python 侧 `ctypes.CDLL(path)`，`argtypes=[c_void_p,...]`，别传 tensor 对象
- 设备端不要用 `new/delete`、`std::vector`、异常

## 4. 常见错误对照

| 错误 | 修法 |
|---|---|
| `__hip_bfloat16 was not declared` | `#include <hip/hip_bfloat16.h>` + 用 `hip_bfloat16` |
| `no matching constructor` | 显式 `hip_bfloat16(f)`（explicit 构造）|
| `undefined reference to moe_gate_route` | .so 没编译进去/入口名不一致；用 `nm -D libmoe_ops.so | grep moe` 核对 |
| `invalid device function` | `--offload-arch` 与卡不符（gfx938）|
| `ld.lld: error: undefined symbol` | 缺 `-fPIC --shared` 或 host 侧缺 `-I third_party` |
| VGPR 超限 / 编译慢 | 加 `-mllvm=-support-768-vgprs=true`；或降 tile |

## 5. 验证顺序（别跳）

1. `bash kernels/build.sh` 出 `.so`
2. `nm -D kernels/libmoe_ops.so | grep moe` 确认入口存在
3. 小 M 冒烟（`M=64`）对 numpy/torch 参考，再跑 `loop.py run impl-hip-gemm1`
4. `runs/pmc/` 看 LDS wait / 占用是否按计划下降
