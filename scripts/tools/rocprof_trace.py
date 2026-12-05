#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""rocprof_trace —— `rocprofv2` / `hipprof` 的**统一 trace 包装器**（三种模式，一个 JSON）。

## 三种模式（都是本机实测可跑的真工具，不是别名）

| mode | 真命令 | 产出 | 用在 |
|---|---|---|---|
| `kernel-trace` | `rocprofv2 --kernel-trace -d <out> <cmd>` | 每次 launch 一行（grid/workgroup/耗时） | 单 kernel dispatch 归因 |
| `att` | `rocprofv2 -i <cfg> --plugin att <ISA> --mode off <cmd>` | `*.att` 原始指令级 trace + `*_kernel.txt` | **SQTT 等价物**（AMD ATT） |
| `kernel-stack` | `hipprof --kernel-stack --hip-trace -d <out> <cmd>` | `*.hipstack.csv`（调用栈） | 谁调它 / 调用链 |

统一输出：`<out>/trace.json`（schema 见下），stdout 也打印摘要。**人读细节留在原件里**，
本脚本只做「归一化 + 结论」，不改写工具数据。

## 关于 ATT（重要，别再把「跑不通」说成「不存在」）

* `--plugin att` **真存在**：`rocprofv2 --help` 列出 `att`，`libatt_plugin.so` 存在，
  采集真的产出 `.att` 二进制（本机实测 85 KB / shader-engine）。
* **后处理跑不通**：`libexec/rocprofiler/att/att.py` 第 8 行 `import matplotlib.pyplot`，
  本机 DTK 的 python3 没装 matplotlib → 采集完成后的分析阶段 `ModuleNotFoundError`。
  所以本脚本用 `--mode off`（只采集、不分析），把**采集成功/分析缺失**分开报：
  `collect.ok=true` 而 `analyze.ok=false`，`known_issue` 写明缺什么。
* ISA 文件用 `dccobjdump --inputs=<bin> --recompile` 生成（落 cwd 的 `<name>-gfxNNN-0.s`），
  ATT 的第一个位置参数就是它。

## 用法

    # 1) kernel 级 dispatch trace（最常用）
    python3 -I scripts/rocprof_trace.py --mode kernel-trace --out /tmp/kt \\
        -- python3 -I scripts/pmc_kernel_driver.py --card <卡>

    # 2) 指令级 trace = SQTT 等价物（--isa 不给就自动 dccobjdump 抽）
    python3 -I scripts/rocprof_trace.py --mode att --out /tmp/att -- /tmp/hello

    # 3) kernel 调用栈
    python3 -I scripts/rocprof_trace.py --mode kernel-stack --out /tmp/ks -- /tmp/hello

    # 只看工具在不在 / 参数长什么样（不烧卡）
    python3 -I scripts/rocprof_trace.py --probe
    python3 -I scripts/rocprof_trace.py --mode att --help-tool

退出码：0 成功；1 工具跑了但没产出（含 ATT 分析缺失）；2 用法错误；3 工具不可用；4 参数校验失败。
"""
import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: 工具路径（顺序 = 优先级；绝对路径优先，再退回 PATH）。
TOOLS = {
    "rocprofv2": ("/opt/dtk/rocprofiler/bin/rocprofv2", "rocprofv2"),
    "hipprof": ("/opt/dtk/bin/hipprof", "hipprof"),
    "dccobjdump": ("/opt/dtk/bin/dccobjdump", "/opt/dtk/llvm/bin/dccobjdump", "dccobjdump"),
}
#: mode → 承载它的工具（报告里写清「这个 mode 是谁跑的」）。
MODE_TOOL = {"kernel-trace": "rocprofv2", "att": "rocprofv2", "kernel-stack": "hipprof"}
#: ATT 采集配置：只要一行 `att: TARGET_CU=<n>`。**实测**：多写 `PERFCOUNTER=` 会被
#: rocprofv2 报 `Error: Invalid parameter value ...`（小写/大写都试过），
#: 所以这里只写 TARGET_CU（它真的驱动采集），别的留空不猜。
ATT_CFG_DEFAULT = "att: TARGET_CU=1"
#: ATT 后处理的**两个**硬依赖，本机都缺（2026-12-03 实测，两条都要看到）：
#:   1. `att.py:12` → `trace_view` → `drawing` → `import matplotlib.pyplot`
#:      ⇒ 本机 DTK 的 python3 没装 matplotlib；
#:   2. `att.py:58-63` → `ROCPROFV2_ATT_LIB_PATH` 指向
#:      `/opt/dtk/rocprofiler/lib/hsa-amd-aqlprofile/librocprofv2_att.so`
#:      ⇒ **这个文件本机不存在**（`find / -name "librocprofv2_att*"` 0 结果）。
#: 所以「装上 matplotlib 就行」是**错的** —— 两个都补上才能出逐指令 CSV。
#: 但**采集链路不依赖这两个**：`.att` 原件由 libatt_plugin.so 直接落盘（已实测）。
ATT_ANALYZE_DEPS = (
    ("matplotlib", "import matplotlib.pyplot（经 trace_view→drawing）"),
    ("/opt/dtk/rocprofiler/lib/hsa-amd-aqlprofile/librocprofv2_att.so",
     "ROCPROFV2_ATT_LIB_PATH 指向的 ISA 解析库（ctypes CDLL 加载）"),
)
ATT_KNOWN_ISSUE = (
    "ATT 后处理（att.py）缺**两个**依赖：(1) python 的 matplotlib；"
    "(2) ROCPROFV2_ATT_LIB_PATH 指向的 /opt/dtk/rocprofiler/lib/hsa-amd-aqlprofile/"
    "librocprofv2_att.so（本机不存在）。所以只有**原始 .att 采集**可用、逐指令 CSV 不可用；"
    "两个都补上后把 --mode 从 off 改成 file 才出逐指令输出。"
)
#: 本机关键事实（--probe 与 trace.json 里都带上，防止再有人去找不存在的工具）。
ABSENT_TOOLS_NOTE = (
    "XProf / XCompute / SQTT 三个名字在本机**不存在**（已 find /opt /usr/local /workspace 全为 0 结果）。"
    "SQTT 的等价能力是 `rocprofv2 --plugin att`（AMD ATT = Advanced Thread Trace）。"
)


# --------------------------------------------------------------------------- #
# 基础
# --------------------------------------------------------------------------- #
def iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def which(candidates):
    for c in candidates:
        if os.path.isabs(c):
            if os.path.isfile(c) and os.access(c, os.X_OK):
                return c
        else:
            found = shutil.which(c)
            if found:
                return found
    return None


def tool_path(name):
    return which(TOOLS[name])


def run(cmd, timeout=1200, env=None, cwd=None):
    """跑命令，返回 `(rc, stdout+stderr)`；不抛（调用方看 rc）。"""
    e = os.environ.copy()
    if env:
        e.update({k: str(v) for k, v in env.items()})
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           env=e, cwd=cwd)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "超时（%ss）" % timeout
    except OSError as exc:
        return -1, "%s: %s" % (type(exc).__name__, exc)


def _tail(text, n=15):
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    return "\n".join(lines[-n:])


def _write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- #
# 探测
# --------------------------------------------------------------------------- #
def probe():
    """逐工具真实探测：存在性 + `--help` 能否输出 + 关键能力行。**不烧卡**。"""
    out = {"probed_at": iso(), "absent_tools_note": ABSENT_TOOLS_NOTE, "tools": {}}
    for name in ("rocprofv2", "hipprof", "dccobjdump"):
        p = tool_path(name)
        info = {"path": p, "available": False, "probe_cmd": None,
                "rc": None, "excerpt": "", "capabilities": []}
        if p:
            cmd = [p, "--help"] if name != "hipprof" else [p, "-h"]
            rc, txt = run(cmd, timeout=60)
            info.update(probe_cmd=" ".join(cmd), rc=rc,
                        excerpt=_tail(txt, 25) if name == "hipprof" else txt[:2000])
            if name == "rocprofv2":
                info["capabilities"] = [k for k in
                                        ("--kernel-trace", "--sys-trace", "--plugin", "att",
                                         "--hip-trace", "-i", "--list-counters")
                                        if k in txt]
            elif name == "hipprof":
                info["capabilities"] = [k for k in
                                        ("--kernel-stack", "--pmc", "--hip-trace",
                                         "--output-type", "--hsa-trace")
                                        if k in txt]
            else:
                info["capabilities"] = [k for k in
                                        ("--recompile", "--list-elf", "--inputs")
                                        if k in txt]
            # 判据：可执行 + 帮助有内容（rocprofv2/hipprof 的 --help 返回码是 1，只看输出）
            info["available"] = bool(txt.strip())
        out["tools"][name] = info
    # ATT 专有信息：插件库 + 分析脚本 + 缺失依赖
    att = {"plugin_so": None, "att_py": None, "needs": [], "missing": [],
           "collect_ok": None, "analyze_ok": None, "known_issue": ATT_KNOWN_ISSUE}
    for so in ("/opt/dtk/rocprofiler/lib/rocprofiler/libatt_plugin.so",):
        if os.path.isfile(so):
            att["plugin_so"] = so
            break
    for py in ("/opt/dtk/rocprofiler/libexec/rocprofiler/att/att.py",):
        if os.path.isfile(py):
            att["att_py"] = py
            break
    att["needs"] = ["numpy", "matplotlib", "websockets"]
    py = sys.executable
    for mod in att["needs"]:
        rc, _ = run([py, "-c", "import %s" % mod], timeout=30)
        if rc != 0:
            att["missing"].append(mod)
    # 第二个依赖：ISA 解析库（不是 python 模块，是 .so，要单独查）
    att["att_lib"] = None
    att["att_lib_expected"] = ("/opt/dtk/rocprofiler/lib/hsa-amd-aqlprofile/"
                               "librocprofv2_att.so")
    for cand in (att["att_lib_expected"],):
        if os.path.isfile(cand):
            att["att_lib"] = cand
            break
    if not att["att_lib"]:
        att["missing"].append("librocprofv2_att.so")
    att["analyze_ok"] = not att["missing"]
    out["att"] = att
    out["ready"] = {m: bool(tool_path(MODE_TOOL[m])) for m in MODE_TOOL}
    return out


def att_help_excerpt():
    """`rocprofv2 --plugin att --help` 的真实输出（证明 ATT 存在，即便它崩了）。"""
    p = tool_path("rocprofv2")
    if not p:
        return {"available": False, "rc": None, "output": "rocprofv2 不可用"}
    rc, txt = run([p, "--plugin", "att", "--help"], timeout=60)
    return {"available": True, "rc": rc, "cmd": "%s --plugin att --help" % p,
            "output": txt[:4000],
            "note": ("本机实测 rc=1 且尾部是 ModuleNotFoundError: matplotlib —— "
                     "**不是 ATT 不存在**，是 ATT 的 python 后处理缺 matplotlib。"
                     "采集链路（libatt_plugin.so + .att 产物）可用。")}


# --------------------------------------------------------------------------- #
# 各 mode 的解析器（只做归一化，不改数据）
# --------------------------------------------------------------------------- #
def _f(v, cast=float):
    try:
        return cast(v)
    except (TypeError, ValueError):
        return None


def parse_kernel_trace(out_dir):
    """`results_*.csv` → 每次 dispatch 一条 + 按 kernel 聚合。"""
    rows, files = [], []
    for path in sorted(glob.glob(os.path.join(out_dir, "results_*.csv"))):
        files.append(path)
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                start, end = _f(r.get("Start_Timestamp"), int), _f(r.get("End_Timestamp"), int)
                rows.append({
                    "dispatch_id": _f(r.get("Dispatch_ID"), int),
                    "kernel": (r.get("Kernel_Name") or "").strip(),
                    "grd": _f(r.get("GRD"), int), "wgr": _f(r.get("WGR"), int),
                    "lds": _f(r.get("LDS"), int), "scr": _f(r.get("SCR"), int),
                    "vgpr": _f(r.get("Arch_VGPR"), int),
                    "acc_vgpr": _f(r.get("ACCUM_VGPR"), int),
                    "sgpr": _f(r.get("SGPR"), int), "wave_size": _f(r.get("Wave_Size"), int),
                    "gpu_id": _f(r.get("GPU_ID"), int), "queue_id": _f(r.get("Queue_ID"), int),
                    "start_ns": start, "end_ns": end,
                    "dur_ns": (end - start) if (start is not None and end is not None) else None,
                })
    agg = {}
    for r in rows:
        a = agg.setdefault(r["kernel"], {"kernel": r["kernel"], "launches": 0,
                                         "total_ns": 0, "min_ns": None, "max_ns": None,
                                         "grd": r["grd"], "wgr": r["wgr"], "lds": r["lds"]})
        a["launches"] += 1
        d = r["dur_ns"] or 0
        a["total_ns"] += d
        a["min_ns"] = d if a["min_ns"] is None else min(a["min_ns"], d)
        a["max_ns"] = d if a["max_ns"] is None else max(a["max_ns"], d)
    kernels = sorted(agg.values(), key=lambda a: -a["total_ns"])
    for a in kernels:
        a["avg_ns"] = round(a["total_ns"] / a["launches"], 1) if a["launches"] else None
    total = sum(a["total_ns"] for a in kernels)
    for a in kernels:
        a["pct"] = round(100.0 * a["total_ns"] / total, 2) if total else None
    return {"source_files": files, "dispatches": rows, "kernels": kernels,
            "n_dispatches": len(rows), "n_kernels": len(kernels),
            "total_kernel_ns": total}


def parse_kernel_stack(out_dir):
    """`*.hipstack.csv` → 每个 kernel 的调用链。

    ## CSV 的真实语义（2026-12-03 实测，别搞混两列）

    列：`pid,index,str_name,stack_sq,addr,addrname`

      · `index`    —— **dispatch 序号**（同一次 kernel 的不同 launch 各占一组）
      · `stack_sq` —— **栈深**（1 = 最内层，越大越外层）

    一个 kernel 有 N 次 launch 时，会有 N 组独立的 `stack_sq=1..D`：
    本机实测 `_gate_route` 有 594 行 = 6 次 launch × 18 帧/次 之外的组合，
    共 108 行（6 组 × 18 帧）。所以**不能按 kernel 名把所有行堆一条链**，
    那会得到「depth=108、全是 depth=1」的错链（我第一版就踩了这个坑）。

    正确做法：按 `(kernel, index)` 分组，每组是一条真实调用链；
    `frames` 取**第一条链**做代表，`chains` 给出全部链的数量与去重后的形状。
    """
    groups, files = {}, []
    for path in sorted(glob.glob(os.path.join(out_dir, "*.hipstack.csv"))):
        files.append(path)
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                k = (r.get("str_name") or "").strip()
                idx = _f(r.get("index"), int)
                frame = {"depth": _f(r.get("stack_sq"), int), "addr": r.get("addr"),
                         "frame": (r.get("addrname") or "").strip()}
                groups.setdefault(k, {}).setdefault(idx, []).append(frame)
    stacks = []
    for k, by_idx in groups.items():
        chains = []
        for idx in sorted(by_idx):
            fr = sorted(by_idx[idx],
                        key=lambda x: (x["depth"] if x["depth"] is not None else 0))
            chains.append({"dispatch_index": idx, "depth": len(fr), "frames": fr})
        # 代表链 = 最长的那条（信息最多），同长取第一个
        longest = max(chains, key=lambda c: c["depth"]) if chains else None
        stacks.append({"kernel": k, "chains": len(chains),
                       "depth": longest["depth"] if longest else 0,
                       "frames": longest["frames"] if longest else [],
                       "dispatches": [c["dispatch_index"] for c in chains]})
    stacks.sort(key=lambda x: (-x["depth"], -x["chains"], x["kernel"]))
    kernels = []
    for path in sorted(glob.glob(os.path.join(out_dir, "*.hipkernel.csv"))):
        files.append(path)
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                name = (r.get("Name") or "").strip()
                if name == "Total" or not name:
                    continue
                kernels.append({"kernel": name,
                                "calls": _f(r.get("Calls"), int),
                                "total_ns": _f(r.get("TotalDurationNs"), int),
                                "avg_ns": _f(r.get("AverageNs"), int),
                                "pct": _f(r.get("Percentage"))})
    return {"source_files": files, "stacks": stacks,
            "kernels": sorted(kernels, key=lambda x: -(x["total_ns"] or 0)),
            "n_kernels": len(stacks)}


def parse_att(out_dir, isa_path=None):
    """ATT 采集产物 → 每个 shader engine 的 `.att` 大小 + kernel 名 + 分析缺失原因。"""
    files = []
    for path in sorted(glob.glob(os.path.join(out_dir, "*.att"))):
        files.append(path)
    kernels_txt = sorted(glob.glob(os.path.join(out_dir, "*_kernel.txt")))
    kernels = []
    for path in kernels_txt:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line:
                    kernels.append(line)
    sizes = {os.path.basename(p): os.path.getsize(p) for p in files}
    nonempty = {k: v for k, v in sizes.items() if v > 64}
    log_path = os.path.join(out_dir, "collect.log")
    log = ""
    if os.path.isfile(log_path):
        with open(log_path, encoding="utf-8", errors="replace") as f:
            log = f.read()
    # 分析阶段失败原因：**两个依赖都查**，不能只看日志。
    # 为什么：att.py 在 `import` 阶段就因 matplotlib 崩了（第 12 行），
    # 根本走不到第 63 行 `CDLL(librocprofv2_att.so)` —— 只读日志会漏报第二个。
    # 所以「日志证据」+「静态存在性」两边都要，缺一不可。
    missing = []
    if "No module named 'matplotlib'" in log:
        missing.append("matplotlib")
    if "librocprofv2_att.so" in log and "cannot open shared object file" in log:
        missing.append("librocprofv2_att.so")
    for mod in ("matplotlib",):                      # python 模块：静态复查
        if mod not in missing:
            rc, _ = run([sys.executable, "-c", "import %s" % mod], timeout=30)
            if rc != 0:
                missing.append(mod)
    lib = ("/opt/dtk/rocprofiler/lib/hsa-amd-aqlprofile/librocprofv2_att.so")
    if "librocprofv2_att.so" not in missing and not os.path.isfile(lib):
        missing.append("librocprofv2_att.so")        # .so：静态复查
    analyze_error = "+".join(missing) if missing else None
    return {
        "source_files": files,
        "att_files": sizes,
        "nonempty_att_files": nonempty,
        "shader_engines_with_data": len(nonempty),
        "kernels": kernels,
        "isa": isa_path,
        "analyze_error": analyze_error,
        "analyze_deps_missing": missing,
        "known_issue": ATT_KNOWN_ISSUE if missing else None,
        "raw_note": ("原始 .att 是 ATT 的二进制 wave 记录（不是文本）；"
                     "逐指令解析需要 att.py 的 numpy/ctypes 后处理，"
                     "而它卡在 %s。" % ("+".join(missing) or "未识别的依赖")),
    }


# --------------------------------------------------------------------------- #
# 采集
# --------------------------------------------------------------------------- #
def extract_isa(binary, workdir, arch="gfx938"):
    """`dccobjdump --inputs=<bin> --recompile` → 反汇编文本（落 cwd，所以给 cwd）。"""
    dcc = tool_path("dccobjdump")
    if not dcc:
        return None, "dccobjdump 不可用"
    os.makedirs(workdir, exist_ok=True)
    rc, txt = run([dcc, "--inputs=%s" % os.path.abspath(binary),
                   "--target=%s" % arch, "--recompile"], timeout=300, cwd=workdir)
    cand = sorted(glob.glob(os.path.join(workdir, "*-%s-*.s" % arch)))
    if not cand:
        cand = sorted(glob.glob(os.path.join(workdir, "*.s")))
    if not cand:
        return None, "dccobjdump 没产出 .s（rc=%s）：%s" % (rc, _tail(txt, 5))
    return cand[0], "dccobjdump --recompile（rc=%s）" % rc


def collect(mode, out_dir, target, isa=None, att_cfg=None, timeout=1200, env=None):
    """真跑一次采集。返回 `{ok, rc, cmd, log_tail, artifacts, ...}`。**不猜结果**。"""
    os.makedirs(out_dir, exist_ok=True)
    t = MODE_TOOL[mode]
    exe = tool_path(t)
    if not exe:
        return {"ok": False, "reason": "%s 不可用" % t, "cmd": None, "rc": None}
    if mode == "kernel-trace":
        cmd = [exe, "--kernel-trace", "-d", out_dir] + list(target)
        rc, log = run(cmd, timeout=timeout, env=env)
        art = parse_kernel_trace(out_dir)
        # 2026-12-04 修：rocprofv2 常以 rc=1/2 退出但**数据已写出**
        # （实测 attempt-25：rc=2 但 dispatches=33、kernels=8、分布完整）。
        # 以数据为准，rc 只记录不判死。
        ok = art["n_dispatches"] > 0
        return {"ok": ok, "rc": rc, "cmd": cmd, "log_tail": _tail(log),
                "artifacts": art, "reason": None if ok else "没产出 dispatch 行（rc=%s）" % rc}
    if mode == "kernel-stack":
        cmd = [exe, "-d", out_dir, "-o", os.path.join(out_dir, "stack"),
               "--kernel-stack", "--hip-trace"] + list(target)
        rc, log = run(cmd, timeout=timeout, env=env)
        art = parse_kernel_stack(out_dir)
        ok = art["n_kernels"] > 0          # 同上：以数据为准
        return {"ok": ok, "rc": rc, "cmd": cmd, "log_tail": _tail(log),
                "artifacts": art,
                "reason": None if ok else "没产出调用栈（rc=%s）" % rc}
    if mode == "att":
        cfg_path = os.path.join(out_dir, "att.cfg")
        with open(cfg_path, "w", encoding="utf-8") as f:
            f.write((att_cfg or ATT_CFG_DEFAULT) + "\n")
        isa_path = isa
        isa_how = "--isa 指定"
        if not isa_path:
            isa_path, isa_how = extract_isa(target[0], os.path.join(out_dir, "isa"))
        if not isa_path:
            return {"ok": False, "rc": None, "cmd": None,
                    "reason": "拿不到 ISA 文件（%s）" % isa_how, "artifacts": None}
        # --mode off：只采集、不分析 —— 分析阶段缺 matplotlib（见 ATT_KNOWN_ISSUE）
        cmd = [exe, "-i", cfg_path, "--plugin", "att", isa_path,
               "--mode", "off", "-d", out_dir] + list(target)
        rc, log = run(cmd, timeout=timeout, env=env)
        with open(os.path.join(out_dir, "collect.log"), "w", encoding="utf-8") as f:
            f.write(log or "")
        art = parse_att(out_dir, isa_path)
        art["isa_how"] = isa_how
        # **采集成功的判据是产物**，不是 rc：ATT 的分析阶段崩了也是 rc=1，但 .att 有数据
        collect_ok = art["shader_engines_with_data"] > 0
        analyze_ok = "Enabling ATT Tracing" in (log or "") and not art["analyze_error"]
        why = None
        if not collect_ok:
            why = "没有任何非空 .att 产物（rc=%s）" % rc
        elif not analyze_ok:
            why = "采集成功但分析缺失：%s" % ("+".join(art["analyze_deps_missing"]) or "未知")
        return {"ok": collect_ok, "collect_ok": collect_ok, "analyze_ok": analyze_ok,
                "rc": rc, "cmd": cmd, "log_tail": _tail(log), "artifacts": art,
                "reason": why, "known_issue": ATT_KNOWN_ISSUE if not analyze_ok else None}
    raise ValueError("未知 mode：%r" % mode)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="rocprofv2 / hipprof 统一 trace 包装器（kernel-trace / att / kernel-stack）",
        epilog="ATT 是 SQTT 的等价物（AMD Advanced Thread Trace）。" + ABSENT_TOOLS_NOTE)
    ap.add_argument("--mode", choices=sorted(MODE_TOOL), default=None,
                    help="kernel-trace | att（=SQTT 等价物）| kernel-stack")
    ap.add_argument("--out", default=None, help="输出目录（默认 /tmp/rocprof-trace-<ts>）")
    ap.add_argument("--isa", default=None, help="att 模式的 ISA 文件（不给就 dccobjdump 抽）")
    ap.add_argument("--att-cfg", default=None,
                    help="att 模式采集配置单行（默认 %r）" % ATT_CFG_DEFAULT)
    ap.add_argument("--arch", default="gfx938", help="抽 ISA 用的架构（默认 gfx938）")
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    ap.add_argument("--probe", action="store_true", help="只探测工具（不烧卡）")
    ap.add_argument("--help-tool", action="store_true",
                    help="打印 `rocprofv2 --plugin att --help` 的真实输出")
    ap.add_argument("target", nargs=argparse.REMAINDER,
                    help="-- 之后是被采集的命令")
    a = ap.parse_args(argv)

    if a.probe:
        p = probe()
        print(json.dumps(p, ensure_ascii=False, indent=2) if a.json else
              "tools:\n" + "\n".join(
                  "  %-11s available=%-5s %s" % (k, v["available"], v["path"])
                  for k, v in p["tools"].items())
              + "\natt: plugin_so=%s\n     missing=%s\nready=%s\n%s"
              % (p["att"]["plugin_so"], p["att"]["missing"], p["ready"],
                 p["absent_tools_note"]))
        return 0 if all(v["available"] for v in p["tools"].values()) else 3

    if a.help_tool:
        h = att_help_excerpt()
        print(json.dumps(h, ensure_ascii=False, indent=2) if a.json
              else "cmd: %s\nrc: %s\n%s\n\n%s"
              % (h.get("cmd"), h.get("rc"), h["output"], h.get("note", "")))
        return 0 if h["available"] else 3

    if not a.mode:
        ap.print_help()
        return 2
    target = [x for x in a.target if x != "--"]
    if not target:
        ap.print_help()
        return 2
    out_dir = a.out or "/tmp/rocprof-trace-%s" % datetime.now().strftime("%Y%m%d-%H%M%S")

    res = {"schema": 1, "kind": "rocprof_trace", "mode": a.mode, "tool": MODE_TOOL[a.mode],
           "tool_path": tool_path(MODE_TOOL[a.mode]), "target": target,
           "out_dir": out_dir, "ts": iso(), "absent_tools_note": ABSENT_TOOLS_NOTE}
    got = collect(a.mode, out_dir, target, isa=a.isa, att_cfg=a.att_cfg,
                  timeout=a.timeout)
    res.update(got)
    res["trace_json"] = os.path.join(out_dir, "trace.json")
    _write_json(res["trace_json"], res)
    res["trace_json"] = res["trace_json"]

    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print("mode=%s tool=%s rc=%s ok=%s" % (a.mode, res["tool"], res.get("rc"),
                                               res.get("ok")))
        if res.get("reason"):
            print("  why: %s" % res["reason"])
        art = res.get("artifacts") or {}
        if a.mode == "kernel-trace":
            print("  dispatches=%s kernels=%s total=%.1f us"
                  % (art.get("n_dispatches"), art.get("n_kernels"),
                     (art.get("total_kernel_ns") or 0) / 1000.0))
            for k in (art.get("kernels") or [])[:8]:
                print("    %-52s n=%-3s avg=%8.1f us  %5.1f%%"
                      % (k["kernel"][:52], k["launches"],
                         (k["avg_ns"] or 0) / 1000.0, k["pct"] or 0))
        elif a.mode == "kernel-stack":
            print("  kernels-with-stack=%s" % art.get("n_kernels"))
            for k in (art.get("stacks") or [])[:5]:
                print("    %-52s depth=%s" % (k["kernel"][:52], k["depth"]))
        else:
            print("  att files=%d  non-empty=%d  isa=%s"
                  % (len(art.get("att_files") or {}),
                     art.get("shader_engines_with_data") or 0,
                     os.path.basename(art.get("isa") or "-")))
            if art.get("analyze_error"):
                print("  ! 分析缺失：%s（采集本身 OK，见 trace.json 的 known_issue）"
                      % art["analyze_error"])
        print("  trace.json: %s" % res["trace_json"])
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
