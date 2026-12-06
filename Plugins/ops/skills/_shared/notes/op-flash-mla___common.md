# op-flash-mla/_common.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-flash-mla/_common.py:2

op-flash-mla 的公共装配：形状加载、输入构造、参考实现、变体适配。

bench/ 与 tests/ 都从这里取，避免各写一套口径。

典型用法：
    from _common import load_shape, build_inputs, ref_fp32_chunked, get_runner


### Plugins/ops/skills/op-flash-mla/_common.py:34

从档位参数取 (d_qk, d_v, tail_dim)。

    缺省 = 576 / 512 / 64（DeepSeek DSA）。GLM5.3 flash 写 `d_v: 512, tail_dim: 0`，
    即 q/kv 宽 512、无 rope 尾、out 宽 512。
    

### Plugins/ops/skills/op-flash-mla/_common.py:46

MLA 惯例 sm_scale = 1/sqrt(d_qk + tail_dim) = 1/sqrt(d_v + 2*tail_dim)。

    576/64 -> 1/sqrt(640)（= 常量 SM_SCALE）；512/0 -> 1/sqrt(512)。
    

### Plugins/ops/skills/op-flash-mla/_common.py:97

按档位参数构造 q/kv/indices。返回 (q, kv, indices, meta)。

    两种索引池口径，**由 `pool` 参数选**，默认沿用厂商惯例：

    `pool=window`（默认，对齐厂商自带测试 tilelang_sparse_fwd 的
    test_sparse_mla_fwd / benchmark_glm51）：
      - 第 t 行只从 `[0, t+q_start)` 里选，取 randperm 的前 topk 个（**乱序**，不排序）；
      - caveat **这不是生产口径**：S=32 时 working set 只有 ~4.8 MB、S=4096 也只有 ~9.4 MB，
        全在 L2 里；而生产 decode（ctx=320k）是从整个 377 MB 池随机取。
        只把池从 377 MB 缩到 2.4 MB，flash_mla 快 1.83×、tilelang 只快 1.03×
        ⇒ 用这个口径测出的跨实现比值**系统性低估 tilelang**（fm 是内存受限的一方）。
        判 GEMM 效率用它（热工作集下才有 135 TF）；**跨实现比站位必须用 full**。

    `pool=full`（生产口径，真随机池）：
      - 每行都从 `[0, SKV)` 全池随机取 topk 个 ⇒ working set ≈ SKV×d×2 字节。
      - 跨实现站位、任何「我们领先/落后 x 倍」的结论都必须用这个口径。

    `pad_position=head` 只用于探测边界（tilelang 变体在这种布局下结果错误，见 ledger.md）。
    

### Plugins/ops/skills/op-flash-mla/_common.py:176

分块 fp32 参考。一次性构造 [S, SKV] 分数矩阵会 OOM，必须分块。

    宽度从张量本身取（d_qk = q.shape[-1]），输出宽度取 d_v（缺省 = 常量 DV）。
    因此 576/512 与 GLM5.3 的 512/512 共用这一份，不需要两份参考。
    

### Plugins/ops/skills/op-flash-mla/_common.py:268

把一块同尺寸显存填成 NaN 再释放，逼后续 torch.empty 复用到它。

    为什么必须做：tilelang/flash_mla 的 wrapper 都用 torch.empty 建输出，**kernel 没写到的
    位置会保留上一次的旧值**。我们踩过：同一个 head-layout 输入两次跑出不同结论，
    一次是真结果、一次是上一次的 tail 结果，vs 参考的误差看起来只有 2e-3。
    毒化后若出现 NaN 就说明该位置没被写。
    

### Plugins/ops/skills/op-flash-mla/_common.py:284

可信调用：毒化输出缓冲 + 给变体独立输入副本，返回 (out, 被原地改写的输入名列表)。

    两份防护缺一不可，都是踩出来的：
      - 输出：wrapper 用 torch.empty 建输出，kernel 没写到的位置保留旧值，
        漏写看起来像「对了」（见 poison_output）。
      - 输入：flash_mla.flash_mla_sparse_fwd 会把 indices 规范化后**原地写回**
        （有效索引挪到前部、-1 挪到队尾，实测幂等、q/kv 不动）。多个变体共用同一份
        indices 时，先跑的那个会改掉后跑那个的输入 —— 曾把「tilelang 前置 -1 输出恒 0」
        的失败掩盖成「两种布局都一致」。
    

### Plugins/ops/skills/op-flash-mla/_common.py:350

该变体「运行时实际加载」的产物。拿不到就是空列表 —— **不猜路径**。

    优先读 tilelang JITImpl 的 `_kernel_cache`（每个 kernel 的 adapter.libpath 就是
    它真正 dlopen 的那份 .so）；读不到再退回 /proc/self/maps 的增量（只取编译缓存
    目录下的，避免把 torch/tvm 的公共库也记成「算子产物」）。
    

### Plugins/ops/skills/op-flash-mla/_common.py:390

返回 fn(q, kv, idx) -> out[S,H,d_v]。失败时抛异常，由调用方记 skipped。

    `d_v` / `sm_scale` 缺省 = 常量 DV(512) / SM_SCALE(1/sqrt(640))，即 DeepSeek DSA 口径；
    GLM5.3 flash（d_qk == d_v == 512，无尾）用 `_common.sm_scale_for(params)` + d_v=512 传入。
    

### Plugins/ops/skills/op-flash-mla/_common.py:578

强制指定 num_split 直接调内核，用于 split_invariance。返回 fn(q,kv,idx)->out。

    `d_v` / `tail_dim` 缺省 512 / 64（DeepSeek DSA）；GLM5.3 传 tail_dim=0。
    

### Plugins/ops/skills/op-flash-mla/_common.py:685

当场读 sclk/mclk 与 CU 数。

    为什么必须在采集时读、而不是事后补：derive.py 的算力地板 ∝ 1/sclk，
    sclk 在 0.6/1.15 GHz 两档之间切换时算力地板差 1.9×，足以让 cost_bound
    从 memory 翻到 compute。事后探测的时钟解释不了当时测的耗时。

    读不到时返回 unavailable 并写明原因，**不伪装成 unknown 字符串**。
    
