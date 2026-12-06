# fmla_patch - module notes (verbatim from scripts/fmla_patch.py module docstring)

fmla_patch —— 给 FlashMLA-das 打 d=512 支持补丁。

## 为什么要有这个脚本（不是为了省事）

2026-11-25 踩了两次：

  ① **改错了文件**：一直在改 `dense_decode_hip.h`，而它是 hipify 自动
     生成的（文件第一行就写着）。setup.py 编的是 api.cpp，
     include 的是不带 `_hip` 的 `dense_decode.h`。
     也就是说：**改了一整天，编译器从来没读过那个文件。**
     每次"改动消失"都是 hipify 重新生成覆盖了它。
  ② 改了 `csrc/extension/flash_fwd_mla_kernel_fp8.h` 但没同步 `_hip.h`
     （hipify 产物），编译用的是 `_hip.h`，等于没改

**凡是「手工编辑 → 编译 → 发现没生效」的循环，都应该变成幂等脚本。**
这样至少能一行命令确认「补丁在不在」。

## 用法

    python3 -I scripts/fmla_patch.py --check     # 只检查，不修改（退出码 0=全在）
    python3 -I scripts/fmla_patch.py --apply     # 打补丁（幂等）
    python3 -I scripts/fmla_patch.py --selftest
