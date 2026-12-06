# HIP / CUDA 编译配方（换语言时用这套）

> 来源：本仓现有卡（`op-rmsnorm-fused/kernels/load.py`、`op-fused-add-rmsnorm`）的
> 实测可用命令，以及 `/workspace/hbird-gemm/scripts/build*.sh` 的高端 flag。
> **换语言是硬标准触发的**（见 `engine/escalation.py`），不是随手换。
>
> ## ⚠️ 语言阶梯（四档，非串行）
>
> ```
> triton  →  tilelang  →  cuda/hip  →  asm（仅在必要时）
> ```
>
> · **不是串行**：GEMM / attention / MMA 这类高性能算子**可以直接上 HIP**
>   （业主：必须榨干硬件利用率，先走 DSL 只是浪费轮次）
> · `cuda` 与 `hip` 同一档：本机 gfx938 + DTK，CUDA 无原生路径（HIPIFY 纯搬运）
> · `asm` 只在**编译器被证明做不到**时才用（SASS 里缺你声称的指令 / 热循环仍有分支）
> · 到了 HIP 后继续推进靠**换层 / 换算法**

---

## 一、判断要不要换语言

| 现象 | Triton 能做到吗 | 换语言？ |
|---|---|---|
| `pipeline` 类：barrier 位置 / 流水深度 / LDS 双缓冲 | ❌ 编译器自己排 | **必须换 HIP** |
| `layout` / `residency` 类：LDS swizzle、寄存器分配、驻留档 | ❌ 不可控 | **必须换 HIP** |
| `isa-policy` 类：矢量宽度、分支特化、指令选择 | ❌ 不可控 | **必须换 HIP** |
| `precision` 类：fp8 细粒度缩放 | ❌ 不可控 | **必须换 HIP** |
| `memory-path` / `tier` 类 | ✅ 能表达 | 不换 |
| **普通 elementwise**（silu/add/mul/rmsnorm/swiglu/rope…） | ✅ 够用 | **不换**（换语言没有收益） |

硬标准的机器判据见 `engine/escalation.py` 的 E1–E7。

---

## 二、基础配方（本仓卡已实测可用）

```bash
hipcc -O3 --offload-arch=gfx938 -fPIC -shared \
      kernels/<name>.hip -o kernels/<name>.so
```

**关键点**
- `--offload-arch=gfx938` —— 本机就是 gfx938（不写会用默认架构，产物跑不起来）
- `-fPIC -shared` —— 必须出 `.so`，Python 侧用 `ctypes.CDLL` 加载
- `-O3` —— 必须；`-O2` 实测慢 5-15%
- 编译产物 `.so` 的 sha256 会进账本 `caliber.artifact_sha256`（「旁边同名 .so 不算证据」）

### 动态编译封装（推荐照抄 `op-rmsnorm-fused/kernels/load.py`）

```python
HERE = Path(__file__).resolve().parent
ARCH = "gfx938"


def compile_kernel(src, so=None, defines=None, force=False):
    """.hip → .so。defines 走 -D（编译期常量）。"""
    src, so = Path(src), Path(so or Path(src).with_suffix(".so"))
    if so.is_file() and not force and so.stat().st_mtime > src.stat().st_mtime:
        return so
    cmd = ["hipcc", "-O3", "--offload-arch=%s" % ARCH, "-fPIC", "-shared",
           "-o", str(so), str(src)]
    for k, v in (defines or {}).items():
        cmd += ["-D%s=%s" % (k, v)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("hipcc 失败：\n%s\n%s" % (p.stdout, p.stderr))
    return so
```

### 编译后必做：资源画像自检

```bash
python3 -I Plugins/ops/skills/op-hip-compile/inspect_so.py kernels/<name>.so --json
```

看 **`private` 段必须为 0**（有 private 段 = 溢出到 scratch，性能会掉一档）。
同时拿 `vgpr` / `lds_bytes` 口径判断驻留 —— 这是 hint 层看不到的真实资源占用。

---

## 三、高端配方（GEMM 类，借鉴 hbird-gemm）

`/workspace/hbird-gemm/scripts/build.sh` 用的是 **`aicc`**（不是 `hipcc`）+
一串 `-mllvm` 调优 flag。适合 **MFMA/MMAC 密集型**（GEMM、MoE grouped GEMM）：

```bash
/opt/dtk/bin/aicc -O3 --offload-arch=gfx938 -fPIC --shared \
  -mllvm=-enable-latency-hack=true \
  -mllvm=-mmac-latency=5 \
  -mllvm=-ds-load-store-latency=6 \
  -mllvm=-disable-machine-sink=True \
  -mllvm=-check-valu-data-forward-hazards=0 \
  -mllvm=-disable-cluster-lds-memops=true \
  -mllvm=-amdgpu-disable-backoff-barrier=false \
  -mllvm=-support-768-vgprs=true \
  -mllvm=-hcu-update-wait-by-reverse-search=true \
  -mllvm=-hcu-pre-emit-load-store-opt=false \
  -I<repo>/third_party \
  kernels/<name>.hip -o kernels/<name>.so
```

**每个 flag 解决什么**

| flag | 作用 |
|---|---|
| `-mmac-latency=5` / `-ds-load-store-latency=6` | 告诉调度器 MMAC / LDS 的真实延迟（默认值偏乐观，导致流水排得太紧） |
| `-support-768-vgprs=true` | 允许用满 768 VGPR（大 tile GEMM 必须，否则寄存器溢出） |
| `-disable-cluster-lds-memops=true` | 关掉 cluster LDS 合并（大 tile 下反而更慢） |
| `-amdgpu-disable-backoff-barrier=false` | 开 backoff barrier（减少无谓等待） |
| `-enable-latency-hack=true` | 用延迟模型重排指令 |
| `-hcu-update-wait-by-reverse-search=true` | 反向搜索更新 waitcnt 深度 |
| `-check-valu-data-forward-hazards=0` | 关掉 VALU 前递冒险检查（信任手写流水） |

> **不要一次全开**。逐个加、每次编译后跑 `inspect_so.py` 看 vgpr/private 变化，
> 再用 `loop.py run` 判定 —— 这是 hbird-gemm 的做法（见其 `experiments/`）。

---

## 四、换语言之后必须做的事

1. **候选声明语言**：`candidates.yaml` 里给候选加 `language: hip`（或 `cuda`）。
   强制门 `escalation.gate_problems()` 会核对 —— **不声明 = 拒绝跑**。
2. **编译产物身份进账本**：`loop.py run` 会采 `.so` 的 sha256 进
   `caliber.artifact_sha256`；改了源码没重编会被判 `measured_binary_missing_or_changed`。
3. **SASS 验证**：`python3 -I scripts/tools/isa_probe.py kernels/<name>.so --json`
   → 写进 `<卡>/runs/isa/<ts>.json`（`patterns` 字段）。
   硬标准 E2/E3/E7 读这个文件；**没证据不会替你编结论**。
4. **重跑 next**：`required_language` 变 hip 后，`next` 会给换语言配方；
   完事后 `run` 的强制门放行。

---

## 五、常见坑

| 坑 | 现象 | 修法 |
|---|---|---|
| 忘了 `--offload-arch=gfx938` | `no kernel image available` | 加上 |
| 只编了 `.hip` 没编 `.so` | `implementable_variants` 认为「没实现」 | `bash kernels/build.sh` |
| 改了源码没重编 | 账本 `artifact_sha256` 对不上，判 `measured_binary_missing_or_changed` | 重编 |
| private 段 > 0 | 性能比预期低一档 | 降 tile / 加 `-support-768-vgprs` |
| `dccobjdump` 不含 gfx938 | `--architecture` 报错 | 用 `hipcc --save-temps` 拿中间 ISA |

---

## 附：本机实例 —— 手写 HIP 的 aicc 配方（原文：`../op-flash-mla/dev/COMPILE.md`，2026-12-06 合并进本文件）

> 这是**一台机器、一套编译器**的可复现实例，不属于可迁移方法；换语言整份作废。原文并入，标题降两级。

> 本文件是**某一台机器、某一套编译器**的可复现配方，不属于算子卡的可迁移方法。
> 换语言（Triton / CUDA / 别家 HIP）时整份作废，只需要保留下面两条**原则**：
>
> 1. **镜像对标实现的实际编译选项，而不是抄一份静态 flag 列表。** 对标实现（这里是 tilelang JIT）
>    的选项由代码在运行时拼出来，可能带条件项；漏一条就可能慢 10%+，且**数值完全一致**，
>    所以只有逐 flag A/B 才找得到。
> 2. **怀疑 codegen 时读二进制，不要读源码猜。** `llvm-readelf --notes <.so>` 看内嵌设备 ELF 的
>    `.text` 大小 / VGPR / SGPR，用 VGPR 反推每 CU 能驻几个 CTA。

#### 为什么必须用 aicc

`aicc`（DTK 自带，`/opt/dtk/bin/aicc`）是本机 tilelang JIT 实际调用的编译器；
**hipcc（后端 dcc/lld）拒收这批 `-mllvm` 项**（报 `Unknown command line argument`）。
flag 本质是后端 LLVM 的指令调度 / 延迟建模 / 寄存器预算（mmac 与 LDS 延迟建模、
768 VGPR 预算、waitcnt 时机），**不改变数值**（与无 flag 路径输出位级一致）。

#### canonical 构建命令（GLM 档，11 条 flag）

```bash
/opt/dtk/bin/aicc -x hip --offload-arch=gfx938:sramecc+ -std=c++20 -O3 \
  -I $TILELANG_HYGON_ROOT/src \
  -mllvm=-enable-latency-hack=true -mllvm=-mmac-latency=5 \
  -mllvm=-ds-load-store-latency=6 -mllvm=-disable-machine-sink=True \
  -mllvm=-check-valu-data-forward-hazards=0 -mllvm=-disable-cluster-lds-memops=true \
  -mllvm=-amdgpu-disable-backoff-barrier=false -mllvm=-support-768-vgprs=true \
  -mllvm=-hcu-update-wait-by-reverse-search=true -mllvm=-hcu-pre-emit-load-store-opt=false \
  -mllvm=-enable-hcu-approx-func-fp-math=true \
  dev/sparse_mla_hip_glm.hip -shared -fPIC -o dev/libsparse_mla_hip_glm.so
```

前 10 条是 `tilelang/contrib/hcu.py: get_hcu_compile_flags()` 的无条件项；
第 11 条是 **pass_configs 条件项**：`TL_ENABLE_FAST_MATH` 打开时追加
`-enable-hcu-approx-func-fp-math`（`hcu.py:271`），而 `sparse_mla_fwd` 的 `@tilelang.jit`
正是开了 FAST_MATH。漏掉它 S=128/320k 从 0.810 变 0.952 ms（1.16×，两版输出位级一致）。

WDRA 对应项（`-mllvm=-vgpr-greedy-alloc-mode=local-wave`）实测 **+1.2% 更慢，不要加**。

#### 「同体不同速」三步排查

1. `get_kernel_source()` 导出对标 kernel 源码，与手写体做 token diff；
2. `llvm-readelf --notes <.so>` 读内嵌 GPU ELF 的 `.text` 大小 / VGPR / SGPR 对照；
3. 同进程 A/B 逐 flag 变体（见 `candidates.yaml: kernel_body_bytecopy_needs_flag_mirror`）。

#### 两条配套事实

- **内层 KV gather 用 `tl::hcu_buffer_load`**（单条向量化硬件 `buffer_load_dwordx4` + buffer
  描述符 + 硬件 OOB clamp，`-1` 哨兵自动 0-fill 免分支）；标量 global load 循环恒定慢
  **~1.35×/CTA** 且 S=128 落后 flash_mla 13%。两条路径**位级一致**，纯速度差异。
  可迁移的原则：**gather 用硬件向量化 + 硬件越界钳位，别在 kernel 里手写分支做哨兵**。
- 设备头只 include 真实 tilelang device 头 `tl_templates/hcu/{common,gemm,reduce,barrier}.h`；
  `copy.h` 混入本机 DTK 没有的 async builtins（`__builtin_amdgcn_asyncmark` 等）会编译失败，
  所以 kernel 里 verbatim vendor 了 `copy.h` 的两个顶层 `hcu_buffer_load/hcu_buffer_store`
  包装（真正的搬运原语 `make_wave_buffer_resource` + `*_impl` 在
  `core/arch/amd_buffer_addressing.hpp`，`common.h` 已引入）。
