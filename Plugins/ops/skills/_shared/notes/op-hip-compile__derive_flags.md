# op-hip-compile/derive_flags.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-hip-compile/derive_flags.py:2

从对标实现（tilelang JIT）推导手写 HIP kernel 的 aicc 编译命令行。

为什么需要它：对标实现的 `-mllvm` 集合是**运行时**按 arch + pass_configs 拼出来的
（`tilelang/contrib/hcu.py: get_hcu_compile_flags`），不是静态列表；其中还有条件项
（`TL_ENABLE_FAST_MATH` → 追加 `-enable-hcu-approx-func-fp-math`）。抄一份固定列表必然漂，
漏一条可能慢 10%+ 而数值完全不变。本工具直接调用同一个函数，保证「镜像」是逐字的。

用法：
  python3 derive_flags.py --arch gfx938 --fast-math
  python3 derive_flags.py --arch gfx938 --fast-math --wdra
  python3 derive_flags.py --arch gfx938 --fast-math --hip dev/x.hip --out dev/libx.so
  python3 derive_flags.py --arch gfx938 --sniff /path/to/ref_kernel.py
  python3 derive_flags.py --arch gfx938 --print-static     # 无 tilelang 时的参考（带警告）

前置：tilelang 源码可导入（设 TILELANG_HYGON_ROOT，或已 pip 安装）；aicc 在 PATH
（`/opt/dtk/bin`），否则 `get_hcu_compile_flags` 会按 DTK 判定直接返回 []。

退出码：0 成功；2 无法导入 tilelang；3 推导出的 flag 为空（多半是 aicc 不在 PATH）。

