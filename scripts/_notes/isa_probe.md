# isa_probe - module notes (verbatim from scripts/tools/isa_probe.py module docstring)

isa_probe —— 让 agent 自己能看汇编，而不是靠人肉查一次。

为什么必须有这个工具
--------------------
v5.1 §四发现：ISA 层不是「没有」，是**被文档写死了**——
`isa-census.md` 把 `library_gfx938`（不存在的目录）当真实路径，
`tool-status.md` 把 `dccobjdump` 标成 degraded（用错参数），
于是 agent 读完判定「反汇编不可用」，永远只走 PMC。
而 PMC 的三个关键计数器采不到（`SQ_LDS_BANK_CONFLICT` 恒 0、`SQ_WAVES` 缺列）。

**诊断链断在 D2→D4**：PMC 说「有 stall」，只有 ISA 说「为什么 stall」。

之前我手工跑了几条 dccobjdump 拿到 188487 B 的 .ISA —— 那是**一次性的数据**，
不是能力。下一个 kernel 来了，agent 还是不会。

本工具把那次手工流程固化成命令：输入任意 `.co` / `.so` / `.hip`，输出结构化诊断。

用法
----
    # 直接分析已有的 .co
    python3 -I scripts/isa_probe.py /opt/dtk/lib/hipblaslt/library_bw_nmz/extop_gfx938.co

    # 分析我们自己的 .so（自动抽内嵌 ELF）
    python3 -I scripts/isa_probe.py build/ship.so --kernel gemm_kernel

    # 只统计某个符号块，并检查声称的指令真的出现在里面（匹配不到 → exit 2，不扫整文件）
    python3 -I scripts/isa_probe.py x.co --kernel my_kernel --expect ds_read,v_mmac
    python3 -I scripts/isa_probe.py x.co --list-symbols

    # 从源码编出来再分析
    python3 -I scripts/isa_probe.py k.hip --build --arch gfx938

    # 方法 → ISA 签名表（method_id 来自 references/isa_signatures/dcu_isa_signatures.json）
    # 必须配 --kernel 绑定符号块；结果 {matched, missing, verdict} 落盘到 --out
    python3 -I scripts/isa_probe.py k.so --kernel my_kernel         --method memory.lds_tiling --out runs/isa/isa_check.json

    # 测量物身份绑定：源码 sha / 产物 sha 与构建收据不符 → exit 2 +
    # measured_binary_missing_or_changed（旁边同名 .so 不算证据）
    python3 -I scripts/isa_probe.py k.so --src k.hip         --verify-identity --expect-src-sha <sha> --expect-artifact-sha <sha>

    # 机器可读
    python3 -I scripts/isa_probe.py <target> --json

纪律（写进输出，防止误读）
--------------------------
**静态计数 ≠ 动态权重。** 本工具回答「代码长什么样」，不回答「跑起来占多少时间」。
GEMM 主循环的 load 每 K-step 都发生，epilogue 的 store 每 tile 才一次——
静态比例 32:9 完全可能对应动态占比 <5%。
正确顺序：`isa_probe` 生成假设 → PMC 定级 → A/B 裁决。

**指令命中 ≠ 性能收益。** `--method` 的 verdict=effective 只回答
「对应指令在**这个符号块**里出现了」，不回答「这个改动让 kernel 更快」。
方法是否有效由 PMC 定级 + A/B 裁决；ISA 只是证据链的第一环。

**方法匹配必须绑定符号。** `--method` 不带 `--kernel` → exit 2（不扫整文件）；
`--expect` 不带 `--kernel` → exit 2（旧版是静默忽略 claims —— 这是最容易骗过人的一条）。
