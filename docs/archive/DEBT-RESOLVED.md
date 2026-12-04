# 技术债（已结案）· D13–D24

> 从 `docs/judgment/DEBT.md` 拆出（2026-12-04 文档规范化：单文档 ≤400 行）。
> 这些条目**已结案**，保留作为调查记录；未结条目仍在 `../DEBT.md`。

---

## D13 · FlashMLA-das 的 fp8 kernel 只支持 d=576，GLM-5.3 需要 512

**发现**：2026-11-25，读 `/workspace/FlashMLA-das` 源码时。

### 症状

`csrc/api/dense_decode_kvfp8_hip.h:75` 的 API 契约：

```cpp
TORCH_CHECK(head_size_k == 576 || head_size_k == 512,
            "Only head_size_k == 576 or 512 is supported");
```

**但 kernel 层只实例化了 576**：

```bash
$ grep -o '<[^>]*>' csrc/extension/*.cu | sort -u
<bfloat16_t, 576> <bfloat16_t,bfloat16_t,576>
<float_e4m3_t,bfloat16_t,576> <half_t, 576>
```

`flash_fwd_mla_kernel_fp8_hip.h:2925` 更硬：

```cpp
template<typename T, typename To, int Headdim>
void run_mha_fwd_splitkv_mla_fp8(...) {
    static_assert(Headdim == 576);          // ← 传 512 直接编不过
    using Kernel_traits = ...<576, 16, 64, 4, ...>;   // ← 内部还硬编码 576
```

### 影响

**GLM-5.3 flash 的 d_qk == d_v == 512（无 rope 尾），用不了 fp8 路径。**

- DeepSeek DSA / V4.1 是 576（512 latent + 64 rope tail）—— 它们能用
- GLM-5.3 是 512 —— **API 说支持，底层没有**

### 处理

已改（2026-11-25）：

1. `csrc/extension/flash_fwd_mla_kernel_fp8.h` —— 把函数内 5 处 `<576, ...>` 改成
   `<Headdim, ...>`，`static_assert` 放开到 `576 || 512`
2. `csrc/extension/flash_fwd_mla_fp8_gfx938.cu` —— 加 512 的模板实例化
3. 同步 `_hip.h`（hipify 产物，构建时会重新生成，但本地编译需要）

**注意**：改的是 `.h` / `.cu` 源文件，**不是 `_hip.h`**。
第一版改错了对象（改了 hipify 出来的 `_hip.h`），后来发现 `setup.py` 只编 `.cu`。

### 待验证

- [ ] 编译通过（进行中）
- [ ] d=512 路径在 GLM-5.3 形状上正确性通过
- [ ] 性能对比：fp8 512 vs bf16 512

**这是「API 契约与实现不一致」的实例**，和 D10（卡片 math 与源实现不符）同类。

---

## D14 · FlashMLA fp8 的 d=512 编译通过但运行 VMFault（D13 的后续）

**状态**：🔴 **未解决**。已定位到 3 个层次，修了 2 个，第 3 个没找到。

### 已修的（两个真实 bug）

**① kernel 名字硬编码** —— `flash_fwd_mla_kernel_fp8_hip.h:2892`

```cpp
std::string kernel_name = params.is_causal ?
    "_ZN5flash..._qkvfp8ILi576ELi16E...Lb1E..." :   // ← 写死 ILi576E
    "...";
status = hipModuleGetFunction(&flash_mla_func, mod, kernel_name.c_str());
status = hipModuleLaunchKernel(flash_mla_func, ...);   // ← 返回值没检查
```

512 的 kernel 编译出来了，但按 576 的名字查不到句柄。返回值没检查，
拿 `nullptr` 去 launch → 崩在 AQL 层，只看到垃圾 `grid.z = 3000719448`。

修：名字按 `Kernel_traits::kHeadDim` 动态拼 + 加空句柄检查。

**② 模板参数名** —— 那个作用域里没有 `Headdim`，只有 `Kernel_traits`。
错误用 `Kernel_traits::kHeadDim`。

### 未解决的（第 3 层）

修完上面两个后，**512 仍然 VMFault**，但错误形态变了：

```
>>>>>>>> KERNEL VMFault !!!! <<<<<<
```

不再是垃圾 grid（说明句柄对了），是 kernel 内部越界。

### 已排除

| 假设 | 排除方式 |
|---|---|
| 模板没实例化 | `nm -D` 有 44 个 `ILi512E` 符号 |
| `kHeadDimV <= kHeadDim` 不满足 | 512 <= 512 ✓ |
| stride 按 576 算 | `params.q_row_stride = q.stride(-3)` 是动态的 |
| smem 布局写死 | `SmemLayoutQ/O` 由 `kHeadDim`/`kHeadDimV` 模板化 |
| asm 特化路径的问题 | `FLASH_MLA_ENABLE_ASM=0` 也崩 |
| 512 与 576 的平台差异 | 576 同参数跑通（`out (1,32,64,512)`） |

### 进展：主 kernel 已跑通，combine 仍崩（2026-11-25 20:15）

修完上面两个后重测，**形态再变一次**：

```
✓ d=512 跑通! out: (1, 32, 64, 512)      ← 主计算 kernel 成功返回
>>>>>>>> KERNEL VMFault !!!! <<<<<<       ← 之后 combine 阶段崩
```

用 `FLASH_MLA_DEBUG_SMEM=1` 打开诊断后主 kernel 就过了（说明 smem 没超），
所以 **smem 假设排除**，问题精确定位到 **combine 阶段**。

### 对照组（同机同代码）

| d_qk | 主 kernel | combine | 完整流程 |
|---|---|---|---|
| 576 | ✓ | ✓ | **✓ out (1,32,64,512)** |
| 512 | ✓ | ✗ VMFault | ✗ |

**576 用完全相同的改动跑通** —— 所以不是我改动引入的，
是 512 路径本身有未适配处。

### 下一步的精确方向

`flash_fwd_splitkv_mla_combine_kernel` 在 `flash_fwd_mla_kernel.h:4300`
（注意：fp8 路径复用的是 bf16 的 combine，不是独立的）。

它用 `row_offset_lseaccum = split_offset * hs + hs_idx`，
其中 `split_offset` 来自 `num_splits` 前缀和、`hs = params.h * params.seqlen_q`。

**最可疑的假设**：576 时 `d_v(512) < d_qk(576)` 严格成立，
512 时两者相等 —— 任何 `if (d_v < d_qk)` 的分支都不会进。
要在 `compute_attn_*` 里搜这类分支。

### 教训

**「编译通过 + API 文档说支持」不等于「能跑」。**
这个 fp8 kernel 的 512 支持是半截图：模板参数化了、实例化加了、
API check 写了，但查表那一步漏了，而且错误检查也没有。
第一个错误（崩溃）完全没有指向性 —— 只看到垃圾 grid 值。

**判断一段「已支持某形状」的代码能不能信，必须真跑一次。**

---

## D14 结案 · 根因不是 d=512，是 H≥64 走了未初始化指针的分支

**结论先行**：把 `d_qk` 改成 512 完全是被冤枉的。
真正的原因在 **API 层一个 `if/else` 只在一个分支里初始化了指针**。

### 根因（一行代码）

`csrc/api/dense_decode_hip.h:166`（修复前）：

```cpp
if ((num_heads_q < 64 && num_heads_k == 1) || num_heads_k > 1 || arch.is_gfx928()) {
    params.tile_scheduler_metadata_ptr = (...)->data_ptr();   // ← 只有这里赋值
    ...
} else {
    // 从来不赋值
}
...
run_mha_fwd_splitkv_mla_fp8(...);   // 第 87 行却直接用
```

fp8 主 kernel 第一件事就是解引用它
（`flash_fwd_mla_kernel_fp8_hip.h:2615`）：

```cpp
int *p = params.tile_scheduler_metadata_ptr + partition_idx * TileSchedulerMetaDataSize;
int4 meta = *(reinterpret_cast<int4 *>(p));   // 未初始化 → VMFault
```

**H ≥ 64 走 else 分支 → 指针是调用方残留值 → VMFault。**

### 怎么定位到的（这段比结论值钱）

前 8 个假设全错，包括我自己写的「d_v < d_qk 分支」。
真正把它逼出来的是**按变量扫参数**，不是按猜测改代码：

| SQ | H | SKV | 结果 |
|---|---|---|---|
| 16 | **32** | 32768 | ✓ |
| 16 | **32** | 65536 | ✓ |
| 32 | **64** | 32768 | ✗ |

`SKV` 翻倍没事、`H` 从 32 到 64 就崩 —— 分界点精确落在
代码里的 `num_heads_q < 64` 上。**这个 64 是源码里的字面量，
不是硬件限制，所以它一定是代码分支，不是形状问题。**

### 过程中两个把自己带偏的坑

**① 设备端 printf 在崩溃时丢失。**
我在 combine kernel 里加 printf 定位，`.so` 里确实有字符串（`strings` 6 处），
但运行时一个字都没打出来。原因是 kernel 崩了，设备端缓冲区直接丢弃。
**结论：崩溃场景下 printf 不可靠，不能用「没输出」推断「没执行到」。**

**② `_hip.h` 是 hipify 产物，和 `.h` 要手工同步。**
我改了 `.h` 没同步 `_hip.h`，编译用的却是 `_hip.h`，白等一轮编译。
而且两边字段名/id 可用性不同（`.hip` 里没有 `getenv`，`params` 里叫 `d` 不叫 `d_qk`）。

### 教训

1. **「改 A 之后 B 崩了」不等于「A 导致 B 崩」。**
   我花了两轮在 d=512 上找原因，实际和 512 无关。
   应该更早做「只改 H」这个单一变量对照。

2. **同一份 `params`，两个分支只初始化一半，是这类 bug 的温床。**
   共同字段应该在 if 之前赋值。已按此修复。

3. **报错信息越少，越要先做「变量扫描」而不是「代码猜测」。**
   `KERNEL VMFault` 没有任何信息量，此时逐个参数二分比读代码快。

---

## D15 · 编译缓存与手工补丁的时序陷阱（本次实际踩到）

**现象**：改了 `dense_decode_hip.h` 的修复，`--check` 确认补丁在文件里，
编译也报成功，但跑起来仍然 VMFault。反复两次。

**根因**：`setup.py build_ext` 按时间戳决定是否重编。观察到的时序：

```
21:16:23  补丁写入 dense_decode_hip.h
21:16      api_hip.o 已编译完成（早于补丁，内容不含修复）
           → 链接成功、运行崩溃、看起来"修了没用"
```

注意 `ls` 只显示到分钟，肉眼看不出先后。

**判据（必须机器化）**：

```bash
# 改完源文件后，先确认 .o 比源文件新
[ build/.../api_hip.o -nt csrc/api/dense_decode_hip.h ] || rm -f build/.../api_hip.o
```

**已做**：`scripts/fmla_patch.py --check` 确认补丁在文件里。
**待做**：把「`.o` 必须比源文件新」也加进 `--check`，否则还是靠人看。

## D15 附带：文件"神秘消失"两次

同一份改动两次从工作区消失，`cp` 备份救回。**未查明原因** ——
那次仓库有一次 `clone: from github.com:HYGON-AI/FlashMLA-das.git`
（reflog 可见），怀疑是自动化流程重新拉取覆盖，但没有确证。

**应对**：`fmla_patch.py` 让补丁可重现，备份放 `/workspace/.fmla_patch_backup/`。
**不要**在没确认的情况下假设改动能留住。

---

## D16 · 验证器本身失效：`--check` 报"补丁在"，其实没打

**这是今天最严重的一个 bug，因为它是"守门人"自己坏了。**

### 现象

```
$ python3 -I scripts/fmla_patch.py --check
✓ 未初始化指针（H>=64 崩溃的根因）      ← 说补丁在
$ grep -c "两个分支都必须赋值" csrc/api/dense_decode_hip.h
0                                        ← 其实不在
```

### 根因（一行判据写得太聪明）

第一版 `_already_applied()` 的判据是「取 new 里最长的一行代码，
它在文件里就算打过补丁」：

```python
code = [ln.strip() for ln in new.splitlines()
        if ln.strip() and not ln.strip().startswith("//")]
return max(code, key=len) in s
```

问题在于**这个补丁的 new 里，最长的那行本来就存在于原文件**——
补丁只是把

```cpp
params.tile_scheduler_metadata_ptr = (...)->data_ptr();
```

从 `if` 里面复制到 `if` 之前。所以：

```
new in s         : False   ← 补丁确实没打
old in s         : True    ← 锚点还在，铁证
_already_applied : True    ← 但启发式说"打了"
```

### 为什么没被 selftest 抓到

当时的 5 项 selftest 测的是「未打补丁时 check 返回 False」，
用的是 `PATCHES[1]`（`static_assert` 那个补丁），它的 new 只有一行、
且那行确实不存在于原文件。**用另一个补丁测，测不出这个补丁的 bug。**

### 修复

1. **判据顺序改对**：`old in s` 优先 —— 锚点还在就一定没打，
   不允许被任何启发式覆盖。
2. 加第 6 项 selftest，专门复现「old 还在但某行已存在」这个场景。

### 教训

**「验证器通过」本身需要被验证，而且要用会失败的输入验。**
如果 selftest 只用一种补丁形态，它就是在测自己的实现细节，不是在测判据。

这和 `D12`（gpu_guard 把可用卡全判死）是同一类错误：
**判据写反/写松，比没有判据更危险 —— 因为它会让人以为已经检查过了。**

---

## D17 · 改了一整天的文件，编译器从来没读过

**这是今天所有「修了还崩」的总根因，D14/D15/D16 都是它的下游。**

### 事实

```
$ head -1 csrc/api/dense_decode_hip.h
// !!! This is a file automatically generated by hipify!!!

$ cat csrc/api/api.cpp          # setup.py 编的是这个
#include "dense_decode.h"       # ← 不带 _hip

$ cat csrc/api/api_hip.cpp      # 这个没人编
#include "dense_decode_hip.h"
```

`setup.py` 的 sources 里只有 `csrc/api/api.cpp`。
它 include 的是 **`dense_decode.h`**（原始文件）。
`dense_decode_hip.h` 是 hipify 的产物，**不参与编译**。

我改的是后者。所以：

- 补丁「消失」= hipify 重新生成时覆盖
- 编译成功 = 编的是没改过的 `.h`
- 修了还崩 = 修复从未存在

### 我是怎么发现得这么晚的（这才是要记的）

中间有多次信号，都被我误读了：

| 信号 | 我的误读 | 实际含义 |
|---|---|---|
| 文件被还原成 13066 字节 | 「有进程在覆盖」 | hipify 重新生成 |
| `_hip.h` 和 `.h` 内容一样 | 「需要手工同步」 | 它是从 `.h` 生成的 |
| `.so` 里没有我的字符串 | 「printf 没 flush」 | 那条路径没被编译 |
| 每次 git status 都干净 | 「改动被外部抹了」 | 生成物本就不该进版本库 |

**最关键的一条**：`ls csrc/api/` 时我看到 `dense_decode.h` 和
`dense_decode_hip.h` 并排，默认理解成「源文件 + hip 移植版」，
而没想到**编译只取其中一个**。花 30 秒看 `api.cpp` 的 include 就能确认。

### 教训

1. **改一个文件之前，先确认它参与编译。**
   `grep -r "你的文件" setup.py` 或看入口文件的 include，
   比读两个小时代码有用。

2. **`_hip` / `_generated` / `__pycache__` / `.pb.h` 这类后缀，
   默认视为不可手改。** 文件名里的 `_hip` 和首行的
   "automatically generated" 都是明示。

3. **「改动消失」不该被当作外部干扰。**
   当时更可能的解释是「这不是源文件」。我花了太久才想到这一层。

---

## D18/D19/D20 · FlashMLA H>=64 路径：三个真实但不足的修复

**状态**：修了三个独立 bug，H=64 仍然崩。**问题未解决。**

### 三个 bug（都是真的，都已验证修复生效）

| | 问题 | 证据 |
|---|---|---|
| D18 | 空 optional 被无条件解引用 | gdb: `this=0x2`，崩溃从 CPU 侧消失 |
| D19 | `partition_block_nums` 未初始化 | 实测从 `1680831347` 变为 `0` |
| D20 | combine 启动条件漏了 H>=64 走 else 分支 | 条件求值确认现在会执行 |

### 但仍然崩

```
H=32 ✓   H=63 ✓   H=64 ✗
```

三个修复都在文件里（`grep -c "D18\|D19\|D20"` = 4），
每个都验证过生效，H=64 依然在 `D sync` 阶段 SIGSEGV。

### 这说明什么

**`num_heads_q >= 64` 这条路径有多个独立缺陷，不是一处 bug。**
这是「从未被真正跑通的代码路径」的典型特征 —— 修好一个，
下一个才暴露出来。三个都修完还有第四个、第五个。

### 建议的后续做法（不是继续逐个揪）

1. **先确认这条路是否真的需要走。**
   GLM-5.3 的 MLA 头数是多少？如果线上实际是 32 或 128，
   而 64 只是测试用的形状，那这条路径可能根本不必修。

2. **如果是必须的，应该值初始化整个结构体**：
   ```cpp
   DenseAttnDecodeParams params{};   // 加一对花括号
   ```
   这一改能让所有未初始化字段问题一次性消失，
   比逐个补丁可靠。风险是可能改变某些依赖「读垃圾值」的
   隐式行为（虽然那本来就是 bug）。

3. **拿一份上游能跑 H=64 的版本做对照。**
   如果有任何一个版本在 H=64 上是正常的，
   `git bisect` 或直接 diff 能省掉所有这些猜测。

### 我在这上面犯的错

一开始假设是「一个 bug」，于是每次修完都期待「这次该好了」，
结果反复落空。**更早意识到「这是多条独立缺陷」会省很多时间** ——
判据是：修好一个后崩溃点没有消除，就该立刻改变假设，
而不是继续在同一个方向上找第二处。

---

## D22 · FlashMLA H=64 收口为 known-issue（1 小时时限已到）

**状态**：🟡 **KNOWN-ISSUE，未解决。** 2026-11-25 23:05–00:05 计时。

### 确定的事实（都是实验得出的，不是推断）

| 实验 | 结果 | 排除了什么 |
|---|---|---|
| H=32/63 vs H=64/65/96 | 63 通、64 崩 | 与 H 的具体大小无关，是 `< 64` 这个分支 |
| SKV=1024/4096/16384 | 全崩 | 与序列长度无关 |
| gdb 栈 | rocr VMFaultHandler | GPU 端越界，非 CPU |
| `FLASH_MLA_SKIP_COMBINE=1` | **仍崩** | **问题在主 kernel，不在 combine** |
| `Traits_Block_M_64` 的 576 断言 | 该模板未被使用 | 不是这条路径 |

### 已修但不足以解决（4 个独立 bug，都真实存在）

| | 问题 | 验证方式 |
|---|---|---|
| D18 | 空 optional 被无条件解引用 | gdb `this=0x2`，崩溃点前移 |
| D19 | `partition_block_nums` 未初始化 | 实测 `1680831347` → `0` |
| D20 | combine 启动条件漏 H≥64 | 条件求值确认会执行 |
| D21 | `DenseAttnDecodeParams params{}` 值初始化 | 已加 |

**四个都修了，仍崩。** 且 `SKIP_COMBINE` 实验证明 D20 修的那个不是本条崩溃的原因。

### 下一步该查什么（给接手的人）

1. **`gfx93::run_flash_splitkv_mla_kernel` 内部。** `SKIP_COMBINE=1` 仍崩，
   说明越界发生在这个函数启动的 kernel 里。它在 H=32 时被跳过（走 `if` 分支），
   H=64 时才第一次真正执行 —— **很可能是从未被跑通过的代码**。

2. **`num_splits=1` 这个边界。** H=64 实测 `num_splits=1`、`use_split_kv=0`，
   此时主 kernel 的分片逻辑可能假设 `num_splits > 1`。

3. **找一份能跑 H=64 的上游版本。** 如果有，diff 比继续猜快得多。

### 我在这条路上的失误（4.5 小时，D13→D22）

- **改错了文件**（D17）：一整天在改 hipify 生成物
- **假设「一个 bug」**：修好一个后崩溃点没消除，就该立刻改假设，我却继续找第二处
- **过早宣布根因**：D14/D15/D16 三次说「找到了」，全错
- **gdb 用得太晚**：它在 5 分钟内给出了 D18 的答案，前面 3 小时都在读代码推测

**最重要的一条**：`SKIP_COMBINE` 这种对照实验，花 2 分钟就能排除一个方向，
我应该早点做，而不是连着修了 D19/D20 两个不相干的问题。

---

## D24 · 自研 kernel 在 HCU[4-7] 上 Invalid address access（厂商库与 torch 正常）

**状态**：🔴 未解决。2026-11-26 02:55 发现。

### 现象（同一份代码，只换设备）

| 实现 | HCU[0] | HCU[4] |
|---|---|---|
| 纯 torch（`(x*2).sum()`） | ✓ | ✓ |
| `lightop-fused`（厂商库） | ✓ | ✓ 0.0309ms |
| `fused-add-rmsnorm` 的 HIP kernel | ✓ | ✓ 0.0456ms |
| **`rmsnorm-fused` 的 `fused-hip-reg`** | ✓ | ✗ Invalid address access |
| **`rmsnorm-fused` 的 `fused-3pass-triton`** | ✓ | ✗ Invalid address access |

### 这条排除了什么

- **不是设备坏了**：同一张 HCU[4] 上纯 torch 和厂商库都正常
- **不是环境问题**：`fused-add-rmsnorm` 的 HIP kernel 在 HCU[4] 上正常
- **不是我们全仓库的问题**：只有 `op-rmsnorm-fused` 的自研变体崩

### 剩下的可能（未验证）

1. **`rmsnorm-fused` 的 kernel 有越界访存**，只是 HCU[0-3] 上恰好没踩到。
   `Invalid address access` 是典型的越界症状。
2. **两批卡的硬件/驱动细节不同**（HCU[0-3] vs [4-7] 可能是不同 NUMA 或固件版本），
   让一个未定义行为从「侥幸不崩」变成「必崩」。

### 为什么这条值得单独记

它在 HCU[0-3] 上**一直是绿的**，所有历史测量都在那些卡上做的。
如果 kernel 真有越界，那些数据虽然数值上可能没问题，
但**基础是不稳的** —— 换个卡就崩。

### 下一步

1. 用 `hip-memcheck` 或类似工具在 HCU[0] 上先扫一遍越界
   （即使不崩，工具也能报）
2. 查 `fused_add_rmsnorm_reg.hip` 的 grid/block 计算，
   特别是 `BLOCK_ROWS` 与 `M` 不是整数倍时的边界处理
3. 同时在 HCU[0] 和 HCU[4] 上跑同一个正确性用例，对比输出

**在此之前，`op-rmsnorm-fused` 的所有性能数字都只在 HCU[0-3] 上成立，
不应视为可移植的结论。**

---

## D24 更新 · 已定位到最小复现：64 线程 + `__shfl_down` 在 HCU[4-7] 上崩

**这是 2026-11-26 04:00 的新结论，推翻了我之前的判断。**

### 最小复现（35 行，与 rmsnorm-fused 无关）

```cpp
#include <hip/hip_runtime.h>
__global__ void k64(float* o) {
  float a = threadIdx.x;
  for (int s = 32; s > 0; s >>= 1) a += __shfl_down(a, s);
  if (threadIdx.x == 0) o[blockIdx.x] = a;
}
extern "C" void run(float* o, int g) { k64<<<g, 64>>>(o); }
```

```
HCU[0]  o[0] = 2016  ✓ 正确（0+1+...+63）
HCU[4]  dumped core  ✗
```

**没有 rmsnorm、没有 uint4、没有 share memory、没有 syncthreads。**
只有 64 个线程和一次 64 宽 wave 的 shuffle 归约。

### 这条排除了什么（推翻我之前的记录）

| 我之前说的 | 现在知道 |
|---|---|
| 「`rmsnorm-fused` 的 kernel 有越界访存」 | 错。最小复现里没有任何访存 |
| 「`op-rmsnorm-fused` 的问题」 | 错。这是**平台级**问题 |
| 「`.so` 与源码不一致」 | 已验证：强制重编后仍崩 |

### 两个待验证的方向

1. **`__shfl_down` 在 64 宽 wave 上的 offset 上限。**
   ROCm 文档里 `__shfl_down` 的 offset 是 [0, 31]（32 宽 wave 语义）。
   在 64 宽 wave 上传 32 可能越界读 lane 64-95 —— 那超出 warp 范围。
   **这最可能是根因。** 正确写法应该是 offset 从 32 开始但只对前 32 lane，
   或者用 `wavefront` 大小宏而不是硬编码。

2. **为什么 HCU[0-3] 上没崩。**
   同样越界，一批卡崩、一批卡不崩 —— 典型的未定义行为。
   可能两批卡固件/驱动版本不同，对越界 shuffle 的容忍度不同。

### 影响面（比原来想的大）

**所有用 `THREADS=64` 或小于 wave 大小、且用 `__shfl_down` 跨 32 归约的 kernel
都受影响。** 需要全仓库扫一遍。

### 下一步

1. 验证 offset >= wave/2 是否是根因（改成 `warpSize/2` 起步）
2. 全仓 grep `__shfl_down`，检查有没有超过 31 的 offset
3. 把「`__shfl_down` offset 不得超过 warpSize/2 - 1」写进 hw_kb

---

## D24 最终结论 · HCU[4-7] 上任何自定义 kernel 都崩（平台问题，非本仓代码）

**2026-11-26 04:15，经过 6 层递减的最小化实验得出。**

### 实验链（每一步都比上一步更小）

| # | 测试对象 | HCU[0] | HCU[4] |
|---|---|---|---|
| 1 | `rmsnorm-fused` / hip-reg | ✓ | ✗ |
| 2 | 强制重编后的同 kernel | — | ✗ |
| 3 | 35 行 `__shfl_down` 归约 | ✓ 2016（正确） | ✗ |
| 4 | 去掉 shuffle，空 kernel + 64 线程 | ✓ | ✗ |
| 5 | 32/128/256 线程空 kernel | — | ✗ 全崩 |
| 6 | **预编译的 `mr2.so`（别的算子，昨天还能跑）** | ✓ | ✗ |

第 6 条是决定性的：**同一个 `.so` 文件，02:49 在 HCU[4] 上跑出 0.0456ms，
04:10 再跑就 dump core。** 文件没变、代码没变、命令没变。

### 排除的假设（全部有实验支撑）

- ❌ `rmsnorm-fused` 的 kernel 有越界 → 最小复现里没有任何访存
- ❌ `__shfl_down` offset 超过 32 → offset=1 也崩，改成 31 也崩
- ❌ 线程数不匹配 wave 大小 → 32/64/128/256 全崩
- ❌ `.so` 与源码不一致 → 强制重编后仍崩
- ❌ 本仓库的代码问题 → 别的算子的 `mr2.so` 同样崩

### 剩下的解释

1. **HCU[4-7] 驱动/固件状态异常**，只有纯 torch 路径（走 at::native）能工作，
   自定义 `.so` 加载的 kernel 一律失败。
2. **同一进程跨设备跑自定义 kernel 会污染状态** ——
   实测 HCU[0] 单独正常，但先跑 HCU[4] 之后再跑 HCU[0] 也崩。

### 这是一条环境问题，我修不了

需要：重置 HCU[4-7] 的设备状态，或重启容器。
纯 torch 能跑不代表卡可用 —— 这是我这几轮反复判断错误的根源。

### 判断卡是否可用的正确方法（修正 gpu_guard）

```python
# 不够：显存够 + 使用率低
# 必须：跑一个自定义 kernel 并 sync
# 代价高，但这是唯一可靠的判据
```

`gpu_guard.py` 目前只检查使用率和显存分配，
**它能放过一张「能分配显存但跑不了 kernel」的卡**。
这是已知缺陷，应记为新债务。

### 这一晚的判断错误清单（供复盘）

1. 「d=512 是根因」→ 错，是 H>=64 分支
2. 「改了一整天的文件」→ 对，但后面又基于它做了 3 个错误推断
3. 「HCU[4-7] 设备坏了」→ 对了一半，但用错了判据
4. 「是 rmsnorm-fused 的越界」→ 错，最小复现推翻了
5. 「gpu_guard 报可用就能用」→ 错，它探不出这个

**共有规律：我多次在「一个观察」上直接下结论，而没有做递减实验。**
第 6 层实验（用别的算子的 .so）5 分钟就能做完，我花了 90 分钟才想到。

---

## D24 更正 · 不是平台问题，是 `cuda:N`（N>=4）直接指定设备号会崩

**2026-11-26 04:25。上一条结论（「平台问题，修不了」）是错的，已更正。**

### 决定性实验

```bash
# 直接指定设备号
python3 -c "... device='cuda:4' ..."          -> dumped core

# 用环境变量重映射
HIP_VISIBLE_DEVICES=4 python3 -c "... device='cuda:0' ..."  -> OK
```

**同一张卡、同一个 `.so`、同一个 kernel。** 唯一差别是设备号的传递方式。

重映射后跑真实负载也正常：
```
auto-fusedadd-h4096-t64-v8  0.0410ms  1.4971x  （HCU[0] 上是 0.0488ms，同量级）
```

### 根因

用 `cuda:4` / `--device cuda:4` 直接指定 4 号及以后的设备时，
自定义 `.so` 里的 kernel 拿到的设备上下文有问题（具体是 runtime 还是驱动层未查）。
`HIP_VISIBLE_DEVICES=4` 把物理 4 号映射成逻辑 0 号，就绕过了。

**纯 torch 路径不受影响**，所以之前 `(x*2).sum()` 能跑，这是误导我判断成「平台坏了」的原因。

### 影响的不是环境，是我们全仓库的调用习惯

`bench/ab.py` 的 `--device cuda:N` 参数，在 N>=4 时会触发这个问题。
**这意味着过去所有在 HCU[4-7] 上通过 `--device` 做过的测量都不可信**
（幸好从记录看，大部分测量都在 HCU[0] 上做的）。

### 修法

`ab.py` 不应该把 `cuda:N` 直接传给 torch，而应该：

```python
# 错误（N>=4 时自定义 kernel 会崩）
dev = "cuda:%d" % args.device

# 正确：要么只允许单卡 + 环境变量，要么显式设置后重新初始化
os.environ["HIP_VISIBLE_DEVICES"] = str(args.device)
# 然后一律用 cuda:0
```

### 这条我该多早想到

上一轮我做了 6 层递减实验，一路挖到「空 kernel 都崩」，
**却没有试一次「换个方式指定同一张卡」**。

递减实验只减了「被测对象」的复杂度，没减「调用方式」这个变量。
第 7 层应该是：**同样的事，换一种做法还行不行。**

教训：当结论是「环境/平台坏了」时，先问一句
**「有没有可能只是我用错了？」** —— 换一个参数传递方式，
成本 10 秒，可能省掉一整轮错误判断。

---

## D24 收尾 · 影响面确认：只有手写 HIP kernel 的算子受影响

修完 `op-rmsnorm-fused/bench/ab.py` 后，同条件测了其他 6 个算子
（`--device cuda:5`，同样参数）：

```
op-moe-topk-gating     OK
op-moe-w8a8            OK
op-rmsnorm-fused       OK   <- 修过
op-fused-add-rmsnorm   OK
op-sparse-mla          OK
op-gemm-fp8            OK
```

**其他算子不受影响。** 原因：

- `fused-add-rmsnorm` 的 HIP kernel 通过 `_hip_runner` 调用，
  也在 `cuda:N` 下跑，但**没崩** —— 说明不是「所有手写 HIP kernel」都中招
- 更可能的原因是 `rmsnorm-fused` 的 kernel 用 `THREADS=64`（单 wave），
  对设备上下文更敏感；`fused-add-rmsnorm` 用 `THREADS=256`（4 wave）

**这条未验证，但提供了一个可检验的假设**：
小 block（<= 1 个 wave）的 kernel 在 `cuda:N`（N>=4）下更易出问题。

### 当前的正确处理

不管根因是什么，**用 `HIP_VISIBLE_DEVICES` 重映射 + `cuda:0` 是安全的做法**，
已应用到 `op-rmsnorm-fused/bench/ab.py`。其他算子暂不改动 ——
它们目前没问题，改了反而引入未验证的变化。

### 遗留待查

- 为什么 `THREADS=64` 的 kernel 在 `cuda:4` 下会崩，`THREADS=256` 不会
- 这是驱动 bug 还是我们的 kernel 有隐藏的未定义行为
