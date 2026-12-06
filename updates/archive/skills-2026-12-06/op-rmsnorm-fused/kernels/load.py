#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import ctypes
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCH = "gfx938"

def compile_kernel(src, so=None, defines=None, force=False):
    """.hip → .so。defines 走 -D（编译期常量，见上文第 1 条）。"""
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

def inspect_so(so):
    """读编译产物的资源画像。**private 必须为 0**。"""
    spec = HERE.parents[1] / "op-hip-compile/inspect_so.py"
    if not spec.is_file():
        return None
    p = subprocess.run([sys.executable, "-I", str(spec), str(so), "--json"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        return None
    import json
    ks = json.loads(p.stdout).get("kernels") or []
    return ks[0] if ks else None

def read_defines(src):
    import re
    out = {}
    for m in re.finditer(r"(?m)^#define\s+(THREADS|VEC|WARPS)\s+(\d+)",
                         Path(src).read_text(encoding="utf-8")):
        out[m.group(1)] = int(m.group(2))
    return out

def load_kernel(src, entry, defines=None, force=False, check_health=True):
    so = compile_kernel(src, defines=defines, force=force)
    if check_health:
        prof = inspect_so(so)
        if prof and int(prof.get("private") or 0) > 0:
            raise RuntimeError(
                "%s 的 private=%dB > 0：寄存器数组溢出到私有内存，慢 3.3 倍且不报错。"
                "常见原因：数组索引用了运行期变量（如 `for j < vec` 而非 `j < VEC`）。"
                % (Path(src).name, prof["private"]))
    lib = ctypes.CDLL(str(so))
    fn = getattr(lib, entry)
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_int,
                                           ctypes.c_float]
    fn.restype = None
    return fn

if __name__ == "__main__":
    # 自检：编译本目录的 kernel 并打印资源画像
    for hip in sorted(HERE.glob("*.hip")):
        so = compile_kernel(hip)
        prof = inspect_so(so)
        print("%-32s %s" % (hip.name, prof))
