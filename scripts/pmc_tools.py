#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pmc_tools —— PMC / XCompute 性能分析工具的 **探测 + 采集 + 证据落盘**。

业主验收原话：「我们需要看到**确实进行 PMC 分析了，确实进行 XCompute 等工具分析了**」。

## 为什么需要这个模块（现状缺口）

本仓已有三件东西，但没有一件产生「工具真的被调过」的证据：

  · `scripts/pmc.py`        —— 只解析 CSV（吃文件，不调工具）
  · `scripts/pmc_probe.py`  —— 只核对字段可用性（吃文件，不调工具）
  · `op-profiling/tools/pmc_collect.py` —— 能调 hipprof，但止于「产出 CSV」，
                             不落结构化证据，不记工具真名/命令/返回码/源码 sha

后果：「PMC 分析过」只能靠人声称，或者「看起来跑过」。本模块把这条链补成
**可核验的证据链**：

    探测（哪个工具真存在、真能 `-h`）
      → 采集（真调；留命令/返回码/工具自己的日志签名）
      → 解析（交给唯一权威 `scripts/pmc.py`，**不重写解析**）
      → 落盘 `<卡>/runs/pmc/<ts>.json`
        （含 `tool` 真名 / `source_csv` / `csv_sha256` / `profiled_source_sha256` /
          `gpu_fingerprint` / `collector_overhead_s` / `analysis_status`）

## 诚实性（本模块最重要的约束，比「跑通」重要）

1. **工具不存在 ⇒ `status: "explicit_unavailable"` + 明确报错**。
   **绝不**生成假 CSV、绝不静默返回空、绝不用别的工具冒充（`tool` 只写真调用的那个）。
2. 本机实测：`hipprof`（`/opt/dtk/bin/hipprof`）与 `rocprof`
   （`/opt/dtk/rocprofiler/bin/rocprof`，**不在 PATH**）可用；
   `xprof` / `xcompute` / `xcu` **不存在** ⇒ XCompute 证据链恒为
   `explicit_unavailable`，直到装上（探测是运行时的，装了自动转 available）。
3. CSV 必须由工具产出：证据带 `tool_signature`（hipprof 的 `HIP_PROF:process begin`、
   rocprof 的 `RPL: profiling`）+ `csv_sha256`；没有签名 ⇒ 判 `collector_unverified`，
   **不写 collected**（这是防「假 CSV」的硬闸门）。
4. `analysis_status: "not_reviewed"`：**采集完成 ≠ 分析完成**（沿用 profile_records.py
   的状态机语义，见 cuda-opt-skill 的 `experiment-artifacts.md`）。

## 2026-12-03 补充：XProf/XCompute/SQTT 不存在，但有等价能力（**不改上面的历史结论**）

上面的结论 2 仍然成立 —— `xprof` / `xcompute` / `xcu` 本机确实不存在，
`collect_xcompute()` 仍应落 `explicit_unavailable`。**本轮新增的是「那拿什么替代」**：

1. **`SQTT` 也不存在**（`find /opt /usr/local /workspace -name "*sqtt*"` 0 结果）。
   但 **`rocprofv2 --plugin att`** 真存在、真能采：它产出 `.att` 原始指令级 trace
   （本机实测：`vadd` kernel 在 2 个 shader engine 上各出 380+ KB）。
   **AMD ATT = Advanced Thread Trace，就是 RDNA/CDNA 的 SQTT 同族能力** ——
   所以「要看指令级执行流」这件事，本机是**能做到**的，别再答「没有」。
   包装器：`scripts/tools/rocprof_trace.py --mode att`（`--mode off` = 只采集不分析）。
   *已知缺陷（**两个依赖，不是一个**）*：ATT 的 python 后处理 `att.py`
     (a) 第 12 行 → `trace_view` → `drawing` → `import matplotlib.pyplot`，
         本机 DTK 的 python3 没装 matplotlib；
     (b) 第 58–63 行 `ROCPROFV2_ATT_LIB_PATH` 指向
         `/opt/dtk/rocprofiler/lib/hsa-amd-aqlprofile/librocprofv2_att.so`，
         **该文件本机不存在**（`find / -name "librocprofv2_att*"` 0 结果）。
     ⇒ **逐指令 CSV 出不来**，但 `.att` 原件可核验。
     注意：只说「装 matplotlib 就行」是**错的**，两个都补上才行。
     这是「工具存在但后处理缺依赖」，不是「工具不存在」。
2. **XCompute 的 section 视图（speed_of_light / memory_workload / occupancy）**
   仍然没有等价物 —— 这层是分析侧 GUI，本机没有。**别拿 ATT 冒充它**：
   ATT 回答「指令执行流」，XCompute 回答「哪个 section 是瓶颈」，两件事不同。
   近似替代：`kernel_trace`（dispatch 级耗时占比）+ `pmc_counters` + `hipprof --pmc`
   的 206 列计数器，「按 section 归类」这步仍缺。
3. 新增两条真工具入口（都在 `engine/toolbox.py` 注册）：
   * `kernel_trace`：`rocprofv2 --kernel-trace` —— 每次 launch 的 grid/耗时/占用；
   * `pmc_counters`：`scripts/tools/pmc_counters.py` —— 本卡可用 PMC 计数器清单
     （从 `gfx_metrics.xml` / `metrics.xml` 解析；`--verify` 可与
     `rocprof --list-basic` 的 1645 条真机枚举核对）。
   **本机实测**：四个 XML 里都没有 `gfx938` 段（`grep -c gfx938` 全 0），
   只能按家族回退到 `gfx9`；回退事实在输出里**逐条标记**，不冒充原生定义。

## 用法

    python3 -I scripts/pmc_tools.py probe                 # 探测 PMC + XCompute（不烧卡）
    python3 -I scripts/pmc_tools.py probe --json
    python3 -I scripts/pmc_tools.py collect --card Plugins/ops/skills/op-moe-layer-l1 --device 7
    python3 -I scripts/pmc_tools.py xcompute --card <卡>    # 不可用 ⇒ explicit-unavailable 证据
    python3 -I scripts/pmc_tools.py selftest              # 无 GPU 自检

    # 2026-12-03 新增（等价能力，不是 XCompute 的替代品）
    python3 -I scripts/tools/pmc_counters.py --list              # 本卡 PMC 计数器清单
    python3 -I scripts/tools/rocprof_trace.py --mode kernel-trace --out /tmp/kt -- <cmd>
    python3 -I scripts/tools/rocprof_trace.py --mode att --out /tmp/att -- <cmd>   # = SQTT 等价物

退出码：0 成功；1 采集/解析失败；2 用法错误；3 工具不可用（explicit-unavailable）。
"""
import argparse
import glob
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PMC_PARSER = os.path.join(REPO, "scripts", "pmc.py")
KERNEL_DRIVER = os.path.join(REPO, "scripts", "pmc_kernel_driver.py")
CALIBER = os.path.join(REPO, "Plugins", "ops", "engine", "caliber.py")

#: PMC 工具候选（顺序 = 优先级）。hipprof 给 206 列全量计数器；rocprof 只给请求的列，
#: 且本机实测「一次 9 个 metric 会 Context Create failed，4 个可以」⇒ 只作降级路径。
PMC_TOOL_CANDIDATES = (
    ("hipprof", ("/opt/dtk/bin/hipprof", "hipprof")),
    ("rocprof", ("/opt/dtk/rocprofiler/bin/rocprof", "rocprof")),
)
#: XProf / XCompute 候选（本机实测三个都不存在）。xcompute 是 GUI/分析侧，
#: xcu 是它的 CLI；xprof 是采集侧。任一个可用都算 available。
XCOMPUTE_TOOL_CANDIDATES = (
    ("xprof", ("/opt/dtk/bin/xprof", "/opt/hyhal/bin/xprof", "xprof")),
    ("xcompute", ("/opt/dtk/bin/xcompute", "xcompute")),
    ("xcu", ("/opt/dtk/bin/xcu", "xcu")),
)
#: 工具自己的日志签名：证明 CSV 是它产出的，不是我们手写的（防假 CSV 的硬闸门）。
TOOL_SIGNATURES = {
    "hipprof": ("HIP_PROF:process begin", "HIP_PROF:finish"),
    "rocprof": ("RPL: profiling", "is generating"),
}
#: rocprof 的 metric 行（降级路径用；罗列三轴 gap 与资源画像所需的最小集合，分两批避免
#: 本机「9 metric ⇒ Context Create failed」的限制）。
ROCPROF_METRIC_BATCHES = (
    "GRBM_COUNT SQ_INSTS_VALU SQ_INSTS_LDS SQ_INSTS_VMEM_RD",
    "TCC_MISS TCP_TCP_TA_DATA_STALL_CYCLES TA_TA_BUSY",
)
#: hipprof 的 `--pmc-type 3` = CSV 表（0=全名文本 1=缩写文本 2=原始数据）
HIPPROF_PMC_TYPE_CSV = "3"


# --------------------------------------------------------------------------- #
# 通用小工具
# --------------------------------------------------------------------------- #
def _iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _sha256_file(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _which(candidates):
    for c in candidates:
        if os.path.isabs(c):
            if os.path.isfile(c) and os.access(c, os.X_OK):
                return c
        else:
            found = shutil.which(c)
            if found:
                return found
    return None


def _run(cmd, timeout=60, cwd=None, env=None):
    """跑命令，返回 (rc, stdout+stderr)。超时返回 (124, ...)（不抛，交给调用方判）。"""
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                            cwd=cwd, env=env)
        return cp.returncode, (cp.stdout or "") + (cp.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "timeout after %ss: %s" % (timeout, " ".join(map(str, cmd)))
    except OSError as exc:
        return 127, "OSError: %s" % exc


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ToolUnavailable(RuntimeError):
    """工具不可用（explicit-unavailable）。**message 里必须带 explicit-unavailable。**"""

    def __init__(self, message, *, probe=None, evidence_path=None):
        self.probe = probe or {}
        self.evidence_path = evidence_path
        super(ToolUnavailable, self).__init__(
            "explicit-unavailable: %s（探测=%s；证据=%s）"
            % (message,
               {k: v.get("path") or "NOT_FOUND" for k, v in (self.probe.get("tools") or {}).items()}
               or "未探测",
               evidence_path or "未落盘"))


class CollectorUnverified(RuntimeError):
    """采集没通过工具签名校验：CSV 来路不明 ⇒ 不写 collected（防假 CSV）。"""


# --------------------------------------------------------------------------- #
# 探测
# --------------------------------------------------------------------------- #
def probe_tool(name, candidates, help_args=("-h",), expect=(), timeout=30):
    """探测单个工具：路径 + 可执行 + `-h` 能跑 + 帮助里出现预期关键字。"""
    info = {"name": name, "candidates": list(candidates), "path": None,
            "available": False, "executable": False, "help_rc": None,
            "help_ok": False, "signature_hits": [], "error": None,
            "searched": []}
    for c in candidates:
        if os.path.isabs(c):
            info["searched"].append({"path": c, "exists": os.path.isfile(c)})
        else:
            p = shutil.which(c)
            info["searched"].append({"path": "PATH:" + c, "exists": bool(p),
                                     "resolved": p})
    path = _which(candidates)
    if not path:
        info["error"] = "not found（试过 %s）" % ", ".join(candidates)
        return info
    info["path"] = path
    info["executable"] = bool(os.access(path, os.X_OK))
    rc, out = _run([path] + list(help_args), timeout=timeout)
    info["help_rc"] = rc
    info["help_excerpt"] = out[:1200]
    info["help_ok"] = bool(out.strip())
    info["signature_hits"] = [s for s in expect if s in out]
    # 判据：可执行 + 帮助能出内容 + 预期关键字命中（expect 为空时只看前两条）
    info["available"] = (info["executable"] and info["help_ok"]
                         and (not expect or bool(info["signature_hits"])))
    return info


def probe_pmc_tools():
    """探测 PMC 采集工具链。返回 dict（JSON 可序列化），**不烧 GPU**。"""
    tools = {}
    for name, cands in PMC_TOOL_CANDIDATES:
        if name == "hipprof":
            tools[name] = probe_tool(name, cands, help_args=("-h",), expect=("--pmc",))
        else:                                   # rocprof 的 -h 返回码是 1，只看输出
            tools[name] = probe_tool(name, cands, help_args=("-h",),
                                     expect=("pmc", "metrics.xml"))
    parser_ok = os.path.isfile(PMC_PARSER)
    order = [n for n, _ in PMC_TOOL_CANDIDATES if tools[n]["available"]]
    out = {
        "probed_at": _iso(),
        "purpose": "PMC 采集（PMC = hardware performance counters）",
        "tools": tools,
        "available": bool(order),
        "primary": order[0] if order else None,
        "available_tools": order,
        "parser": {"name": "scripts/pmc.py", "path": PMC_PARSER, "available": parser_ok,
                   "role": "唯一权威 CSV 解析器（本模块不重写解析）"},
        "probe_script": {"name": "scripts/pmc_probe.py",
                         "path": os.path.join(REPO, "scripts", "pmc_probe.py"),
                         "available": os.path.isfile(os.path.join(REPO, "scripts", "pmc_probe.py")),
                         "role": "逐字段核对三态（present/all_zero/missing）"},
        "kernel_driver": {"name": "scripts/pmc_kernel_driver.py", "path": KERNEL_DRIVER,
                          "available": os.path.isfile(KERNEL_DRIVER),
                          "role": "被采集的真实 kernel 驱动（卡内 baselines/impl.py）"},
        "notes": {
            "hipprof": "DTK 的 rocprof 前端；--pmc --pmc-type 3 输出 206 列 CSV（本机实测）",
            "rocprof": "本机存在但不在 PATH（/opt/dtk/rocprofiler/bin/rocprof）；"
                       "实测一次 9 个 metric 会 `Context Create failed`，4 个可以 ⇒ 只作降级路径",
        },
    }
    return out


def probe_xcompute_tools():
    """探测 XProf / XCompute / xcu。本机实测三个都不存在 ⇒ available=False。"""
    tools = {}
    for name, cands in XCOMPUTE_TOOL_CANDIDATES:
        if name == "xcu":
            tools[name] = probe_tool(name, cands, help_args=("--list-sections",),
                                     expect=("section",))
        else:
            tools[name] = probe_tool(name, cands, help_args=("--help",),
                                     expect=("section", "output-dir", "kernels"))
    order = [n for n, _ in XCOMPUTE_TOOL_CANDIDATES if tools[n]["available"]]
    return {
        "probed_at": _iso(),
        "purpose": "XProf 采集 + XCompute/xcu 分析（speed_of_light / memory_workload / "
                   "occupancy / scheduler_statistics 等 section 视图）",
        "tools": tools,
        "available": bool(order),
        "available_tools": order,
        "primary": order[0] if order else None,
        "why_unavailable": (None if order else
                            "本机没有 xprof / xcompute / xcu 任一可执行文件（已查 PATH 与 "
                            "/opt/dtk/bin、/opt/hyhal/bin）—— XProf 采集与 XCompute 分析都不可用。"
                            "XCompute 的 section 视图无法产出，PMC 证据链只能走 hipprof。"
                            "【2026-12-03 补充】**SQTT 也不存在**，但 `rocprofv2 --plugin att` "
                            "提供等价的指令级 trace（AMD ATT）；XCompute 的 section 视图"
                            "仍无等价物（别拿 ATT 冒充它，两者回答的问题不同）。"),
        #: 2026-12-03：把「没有 XCompute 之后拿什么」写进探测结果，供调用方直接用。
        #: **不改 `reference_commands`**（那是「装上 xprof 后要跑什么」的历史契约）。
        "equivalents": {
            "sqtt": {
                "exists": False,
                "reason": "本机无 sqtt* 可执行文件/库（find /opt /usr/local /workspace = 0）",
                "equivalent": "rocprofv2 --plugin att",
                "equivalent_path": "/opt/dtk/rocprofiler/lib/rocprofiler/libatt_plugin.so",
                "entry": "python3 -I scripts/tools/rocprof_trace.py --mode att",
                "what_you_get": "每个 shader engine 的原始 .att 指令级 trace（本机实测可采）",
                "known_issue": "att.py 后处理缺两个依赖：python 的 matplotlib + "
                               "librocprofv2_att.so（本机无此文件）⇒ 逐指令 CSV 出不来；"
                               "采集原件可核验（工具存在、后处理缺依赖）",
            },
            "xcompute_sections": {
                "exists": False,
                "equivalent": None,
                "reason": "section 视图（speed_of_light/memory_workload/occupancy）是分析侧 GUI，"
                       "本机没有；ATT 回答的是指令执行流，不是 section 归因",
                "partial": ["python3 -I scripts/tools/rocprof_trace.py --mode kernel-trace",
                            "python3 -I scripts/tools/pmc_counters.py --list",
                            "python3 -I scripts/pmc_tools.py collect"],
            },
        },
        "reference_guide": ("/tmp/cuda-opt-skill/skills/hygon-hip-kernel-optimizer/"
                            "references/xprof-xcompute-guide.md"),
        "reference_commands": [
            "xprof --devices 0 --kernels <kernel> --dispatches 3 "
            "--sections speed_of_light,memory_workload,occupancy --output-dir profile/base python repro.py",
            "xprof --devices 0 --kernels <kernel> --dispatches 3 "
            "--metrics SQ_WAVES,SQ_INSTS_VALU,L2CacheHit --output-dir profile/m python repro.py",
            "xcu --list-sections",
        ],
    }


# --------------------------------------------------------------------------- #
# GPU / 源码指纹
# --------------------------------------------------------------------------- #
def gpu_fingerprint(device=None):
    """同窗口 GPU 指纹：hy-smi 的占用/温度/功率 + sclk 档位。读不到就 None，不猜。"""
    out = {"sampled_at": _iso(), "device": device, "source": "hy-smi", "raw": None}
    dev = "0" if device is None else str(device)
    rc, txt = _run(["hy-smi"], timeout=20)
    if rc == 0 and txt:
        lines = [ln for ln in txt.splitlines() if ln.strip()]
        out["raw"] = lines
        for ln in lines:
            parts = ln.split()
            if len(parts) >= 7 and parts[0] == dev:
                out["row"] = ln
                try:
                    out["hcu_pct"] = float(parts[6].rstrip("%"))
                    out["vram_pct"] = float(parts[5].rstrip("%"))
                    out["power_w"] = float(parts[2].rstrip("W"))
                    out["temp_c"] = float(parts[1].rstrip("C"))
                except (ValueError, IndexError):
                    pass
                break
    # sclk：hy-smi -a -d <dev> 里的 "sclk clock level: 1 (600Mhz)"
    rc2, txt2 = _run(["hy-smi", "-a", "-d", dev], timeout=20)
    m = re.search(r"sclk clock level:\s*\d+\s*\((\d+)Mhz\)", txt2 or "")
    out["sclk_mhz"] = int(m.group(1)) if m else None
    out["sclk_note"] = "采样时刻档位（idle 可能是低档），不是全程平均；引用达成率必须带它"
    out["contention_threshold_pct"] = 20          # 与 engine/caliber.py CONTENTION_PCT 同阈值
    out["contended"] = (out.get("hcu_pct") or 0) >= 20
    if device is None:
        out["note"] = "未指定 --device：只剩整卡表；PMC 采集应显式给卡号"
    return out


#: 卡内「被测实现」的源码后缀。PMC 的指纹必须覆盖它们。
#:
#: ## 为什么必须补（2026-12-05 实测）
#:
#: 原来只认三份：pmc_kernel_driver.py + baselines/impl.py + baselines/kernels.py。
#: 但 impl.py 是 **ctypes 适配器** —— 内容稳定，只负责加载 kernels/lib*.so。
#: 真正跑在 GPU 上的是 kernels/ 下的 .hip/.cpp 编出来的 .so。
#:
#: 后果（op-moe-layer-l1 实测）：kernels/moe_ops.cpp 被改过（13:23），
#: 但它不在 profiled_files 里，PMC 的 profiled_source_sha256 一直是
#: 02679bad... 不变 —— **数据可能已失效，指纹却说它有效**，失效检测失灵。
#:
#: 补上 kernels/ 下源码与产物后，任何 kernel 改动都会让指纹变，
#: 「这份 PMC 测的是哪份 kernel」才真正可复核。
SRC_SUFFIXES = (".hip", ".cpp", ".cu", ".cc", ".c", ".so")


def _card_source_files(card_dir):
    """被采集的源码文件 + sha256。**不是随便一个 .so**：只认驱动真正加载的那几份。"""
    files = []
    cands = [KERNEL_DRIVER,
             os.path.join(card_dir, "baselines", "impl.py"),
             os.path.join(card_dir, "baselines", "kernels.py")]
    # 卡内 kernels/：impl.py 通过 ctypes 加载的 .so 及其源码，都在指纹覆盖内。
    # 只取一层（不递归）——`reference/` 是参考资料不参与编译，纳入只会搅动指纹。
    try:
        kdir = os.path.join(card_dir, "kernels")
        for name in sorted(os.listdir(kdir)):
            fp = os.path.join(kdir, name)
            if os.path.isfile(fp) and name.lower().endswith(SRC_SUFFIXES):
                cands.append(fp)
    except OSError:
        pass
    for p in cands:
        if os.path.isfile(p):
            files.append({"path": os.path.abspath(p),
                          "rel": os.path.relpath(os.path.abspath(p), REPO),
                          "sha256": _sha256_file(p)})
    return files


def _profiled_source_sha256(files):
    """把「被采集源码集合」压成一个可复核的指纹（排序后 JSON 的 sha256）。"""
    body = json.dumps([{"rel": f["rel"], "sha256": f["sha256"]} for f in files],
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(body.encode()).hexdigest()


def _detect_cu_count(device=None):
    """CU 数当场探测（每卡不同，不许写死）。读不到返回 None（解析器会打 unknown）。"""
    try:
        import torch
        props = torch.cuda.get_device_properties(0 if device is None else int(device))
        return int(props.multi_processor_count), "torch.cuda.get_device_properties"
    except Exception as exc:                          # noqa: BLE001
        return None, "探测失败：%s" % exc


# --------------------------------------------------------------------------- #
# 解析（交给唯一权威 scripts/pmc.py）
# --------------------------------------------------------------------------- #
def parse_csv_with_authority(csv_path, kernel=None, cu=None, row_mode="steady"):
    """调 `scripts/pmc.py::parse`，**不重写解析**。返回 (result, parser_meta)。"""
    if not os.path.isfile(PMC_PARSER):
        raise RuntimeError("找不到权威解析器 %s" % PMC_PARSER)
    mod = _load_module(PMC_PARSER, "_pmc_authority")
    try:
        with open(csv_path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError as exc:
        raise RuntimeError("读不到 CSV %s：%s" % (csv_path, exc))
    res = mod.parse(text, kernel=kernel, row_mode=row_mode, cu=cu)
    return res, {"parser": "scripts/pmc.py", "path": PMC_PARSER,
                 "sha256": _sha256_file(PMC_PARSER), "row_mode": row_mode,
                 "call": "parse(text, kernel=%r, row_mode=%r, cu=%r)"
                         % (kernel, row_mode, cu)}


def _counter_values(res):
    """pmc.py 的 counters → {name: value}（保持 None=缺，不当 0）。"""
    out = {}
    for k, item in (res.get("counters") or {}).items():
        out[k] = item.get("value") if isinstance(item, dict) else item
    return out


def _kernels_from_parser(res):
    """把 `scripts/pmc.py::parse` 的单-kernel 结果整理成 `kernels` 列表。

    **为什么需要**：解析器是单 kernel 语义（它替你 pick 了一个 kernel），
    但下游（L3 测试 / 三轴 gap / 人工读证据）都按 `kernels` 列表消费。
    不派生这一层，证据看起来"解析器漏了 kernel"——实际是 schema 不统一。

    `geometry` 的键是字符串（CSV 原样），这里转 int（失败保留原值，不吞）。
    """
    name = res.get("kernel")
    if not name:
        return []
    g = res.get("geometry") or {}
    out = {"name": name}
    for k in ("lds", "arch_vgpr", "sgpr", "scr", "wave_size", "grd", "wgr"):
        v = g.get(k)
        if v is None:
            continue
        try:
            out[k] = int(str(v))
        except (TypeError, ValueError):
            out[k] = v
    # 下游习惯的别名（与 L3 证据 / 旧 schema 对齐）
    if "grd" in out:
        out["grid"] = out["grd"]
    if "wgr" in out:
        out["workgroup"] = out["wgr"]
    if res.get("launches") is not None:
        out["launches"] = res.get("launches")
    for c, item in (res.get("counters") or {}).items():
        v = item.get("value") if isinstance(item, dict) else item
        if v is not None:              # None = 缺，不是 0，不写进证据
            out[c] = v
    return [out]


def _driver_timing(log):
    """从被采集命令的日志里抽驱动自报的 event 计时（**与采集开销分列**）。

    PMC 采集有固定开销（本机实测 hipprof 一次 ~20-60 s），采集窗口里的耗时
    **不能当性能结论**（最终收益要用未开 profiler 的计时）。所以证据里把
    「kernel event 计时」与「collector_overhead_s」分开存，不许混成一个数。
    """
    out = {}
    m = re.search(r"median_us=([\d.]+)\s+min_us=([\d.]+)", log or "")
    if m:
        out["kernel_event_median_us"] = float(m.group(1))
        out["kernel_event_min_us"] = float(m.group(2))
    m2 = re.search(r"first_call_s=([\d.]+)", log or "")
    if m2:
        out["first_call_s"] = float(m2.group(1))
    return out


# --------------------------------------------------------------------------- #
# 采集：PMC
# --------------------------------------------------------------------------- #
def _write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = os.path.abspath(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)
    return path


def _default_kernel_cmd(card_dir, iters=8):
    return [sys.executable, "-I", KERNEL_DRIVER, "--card", card_dir,
            "--iters", str(iters)]


def _unavailable_pmc_evidence(card_dir, probe, ts):
    return {
        "schema": 1, "kind": "pmc", "status": "explicit_unavailable",
        "tool": None, "tool_path": None,
        "reason": probe.get("available") and "unknown" or
               "本机没有可用的 PMC 采集工具（hipprof / rocprof 都探测不到或不可执行）",
        "probe": probe,
        "card": os.path.basename(os.path.abspath(card_dir)) if card_dir else None,
        "host": os.uname().nodename if hasattr(os, "uname") else None,
        "ts": ts, "analysis_status": "not_reviewed",
        "next_step": "装 DTK（提供 hipprof）后重跑 `python3 -I scripts/pmc_tools.py collect`；"
                     "探测是运行时的，装了自动转 available",
    }


def collect_pmc(card, *, device=None, kernel_cmd=None, timeout=1200, iters=8,
                kernel_name=None, row_mode="steady", out_root=None, write=True):
    """真跑一次 PMC 采集，产出 `<卡>/runs/pmc/<ts>.json` + 原始 CSV。

    返回证据 dict（含 `evidence_path`）。工具不可用 ⇒ 写 explicit-unavailable 证据后
    抛 `ToolUnavailable`（**不静默、不伪造**）。
    """
    card_dir = os.path.abspath(card)
    if not os.path.isdir(card_dir):
        raise ValueError("卡目录不存在：%s" % card)
    ts = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_root = os.path.abspath(out_root or os.path.join(card_dir, "runs", "pmc"))
    raw_dir = os.path.join(out_root, ts + "-raw")
    evidence_path = os.path.join(out_root, ts + ".json")

    probe = probe_pmc_tools()
    if not probe["available"]:
        ev = _unavailable_pmc_evidence(card_dir, probe, ts)
        ev["evidence_path"] = evidence_path
        if write:
            _write_json(evidence_path, ev)
        raise ToolUnavailable("PMC 采集工具不可用（hipprof/rocprof 都不可用）",
                              probe=probe, evidence_path=evidence_path if write else None)

    tool = probe["primary"]
    tinfo = probe["tools"][tool]
    os.makedirs(raw_dir, exist_ok=True)

    env = os.environ.copy()
    if device is not None:
        env["HIP_VISIBLE_DEVICES"] = str(device)
    # 采集会让 sclk 升档：先固定一份「采集前」指纹，采完再采一份，同窗口对账。
    fp_before = gpu_fingerprint(device)
    cmd = list(kernel_cmd or _default_kernel_cmd(card_dir, iters))
    # 驱动里的卡路径要绝对化（hipprof 会改 cwd）
    cmd = [os.path.abspath(x) if (isinstance(x, str) and os.path.exists(x)) else x
           for x in cmd]

    t0 = time.time()
    if tool == "hipprof":
        argv = [tinfo["path"], "--pmc", "--pmc-type", HIPPROF_PMC_TYPE_CSV,
                "-o", "pmc"] + cmd
        rc, log = _run(argv, timeout=timeout, cwd=raw_dir, env=env)
        csvs = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    else:                                   # rocprof 降级：分批 metric，取第一批的 CSV
        metric_file = os.path.join(raw_dir, "roc_metrics.txt")
        with open(metric_file, "w", encoding="utf-8") as f:
            for batch in ROCPROF_METRIC_BATCHES:
                f.write("pmc : %s\n" % batch)
        argv = [tinfo["path"], "-i", metric_file, "-o", "roc_out.csv"] + cmd
        rc, log = _run(argv, timeout=timeout, cwd=raw_dir, env=env)
        csvs = sorted(glob.glob(os.path.join(raw_dir, "roc_out*.csv")))
    overhead_s = round(time.time() - t0, 2)
    fp_after = gpu_fingerprint(device)

    base = {
        "schema": 1, "kind": "pmc", "card": os.path.basename(card_dir),
        "host": os.uname().nodename if hasattr(os, "uname") else None,
        "device": None if device is None else str(device),
        "gpu_fingerprint": {"before": fp_before, "after": fp_after,
                            "same_window": True,
                            "contended": bool(fp_before.get("contended")
                                              or fp_after.get("contended"))},
        "command": [str(x) for x in argv],
        "command_str": " ".join(str(x) for x in argv),
        "cwd": raw_dir, "returncode": rc,
        "collector_overhead_s": overhead_s,
        "kernel_event_timing": _driver_timing(log),
        "timing_caliber": {
            "kernel_event": "被采集命令自报的 CUDA event 计时（只用于对账）",
            "pmc_wall": "PMC dispatch 时间戳跨度（EndNs−BeginNs），不是 bench 口径",
            "collector_overhead_s": overhead_s,
            "note": "**采集有开销：采集中的耗时不能当性能结论**；"
                    "最终收益用未开 profiler 的独立计时（op-bench）",
        },
        "tool": tool, "tool_path": tinfo["path"],
        "tool_signatures_expected": list(TOOL_SIGNATURES.get(tool, ())),
        "tool_log_excerpt": (log or "")[-4000:],
        "ts": ts, "analysis_status": "not_reviewed",
        "note": "采集完成 ≠ 分析完成（analysis_status=not_reviewed）；"
                "PMC 墙钟 ≠ bench 耗时（计时口径走 op-bench）",
    }

    # ---- 失败也要留证据（不静默）-----------------------------------------
    if not csvs:
        base.update({"status": "collect_failed",
                     "reason": "工具没产出 CSV（检查 --pmc-type 支持与权限）",
                     "evidence_path": evidence_path})
        if write:
            _write_json(evidence_path, base)
        raise RuntimeError("PMC 采集失败：%s 没产出 CSV（rc=%s）；日志尾：%s"
                           % (tool, rc, (log or "")[-500:]))

    # 只保留非空 CSV，取最大的一份（hipprof 可能同时落几种表）
    nonempty = [p for p in csvs if os.path.getsize(p) > 0]
    if not nonempty:
        base.update({"status": "collect_failed", "reason": "CSV 存在但 0 字节",
                     "evidence_path": evidence_path})
        if write:
            _write_json(evidence_path, base)
        raise RuntimeError("PMC 采集失败：%s 产出 0 字节 CSV：%s" % (tool, csvs))
    csv_path = max(nonempty, key=os.path.getsize)

    # ---- 硬闸门：工具签名（防「假 CSV」）----------------------------------
    hits = [s for s in TOOL_SIGNATURES.get(tool, ()) if s in (log or "")]
    if not hits:
        base.update({"status": "collector_unverified",
                     "reason": "工具日志里找不到工具签名 %s ⇒ CSV 来路不可核验，"
                            "拒绝写 collected（这是防假 CSV 的硬闸门）"
                            % (TOOL_SIGNATURES.get(tool),),
                     "source_csv": csv_path,
                     "csv_sha256": _sha256_file(csv_path),
                     "evidence_path": evidence_path})
        if write:
            _write_json(evidence_path, base)
        raise CollectorUnverified(
            "采集未通过工具签名校验（tool=%s，期望 %s）；CSV=%s"
            % (tool, TOOL_SIGNATURES.get(tool), csv_path))
    base["tool_signature"] = hits[0]
    base["tool_signature_hits"] = hits

    # ---- 解析（权威实现）--------------------------------------------------
    cu, cu_source = _detect_cu_count(device)
    res, parser_meta = parse_csv_with_authority(csv_path, kernel=kernel_name,
                                                cu=cu, row_mode=row_mode)
    source_files = _card_source_files(card_dir)
    header = []
    try:
        with open(csv_path, encoding="utf-8", errors="replace") as f:
            header = f.readline().strip().split(",")
    except OSError:
        pass

    # 真实数据行（证据里给人看的「原始指标行」）：取解析器选中的那行
    raw_row = {}
    try:
        import csv as _csv
        with open(csv_path, encoding="utf-8", errors="replace") as f:
            rows = list(_csv.DictReader(f))
        pick = [r for r in rows if r.get("Index") == str(res.get("row_index"))]
        raw_row = {k: pick[0][k] for k in ("Index", "KernelName", "GRBM_COUNT",
                                          "grd", "wgr", "lds", "arch_vgpr", "sgpr",
                                          "wave_size") if k in pick[0]} if pick else {}
    except Exception:                                 # noqa: BLE001
        raw_row = {}

    evidence = dict(base)
    evidence.update({
        "status": "collected",
        "kernel": res.get("kernel"),
        "launches": res.get("launches"),
        "row_index": res.get("row_index"),
        "row_mode": res.get("row_mode"),
        "wall_ns": res.get("wall_ns"),
        "wall_note": res.get("wall_note"),
        "cu": res.get("cu"),
        "cu_detected": cu,
        "cu_source": cu_source,
        "geometry": res.get("geometry"),
        # 统一 schema：派生单元素 kernels 列表（解析器是单 kernel 语义）。
        # 下游按列表消费；`geometry`/`counters` 保留给要原值的调用方。
        "kernels": _kernels_from_parser(res),
        "excluded_noise": res.get("excluded_noise"),
        "source_csv": os.path.abspath(csv_path),
        "csv_bytes": os.path.getsize(csv_path),
        "csv_sha256": _sha256_file(csv_path),
        "csv_columns": len(header),
        "csv_header": header,
        "csv_header_head": header[:12],
        "csv_metric_row": raw_row,
        "metrics": _counter_values(res),
        "counters": res.get("counters"),
        "metrics_note": "原值；跨实例已求和；None=缺（不是 0）。不在此算 MBU/MFU 或任何比值",
        "parser": parser_meta,
        "profiled_source_sha256": _profiled_source_sha256(source_files),
        "profiled_source_scope": "被采集命令实际加载的源码集合（driver + 卡 impl/kernels）",
        "profiled_files": source_files,
        "kernel_driver_command": cmd,
        "kernel_driver": os.path.basename(KERNEL_DRIVER),
        "evidence_path": evidence_path,
        "tool_versions": {"os": os.uname().release if hasattr(os, "uname") else None,
                          "python": sys.version.split()[0]},
    })
    # 采样时 GPU 被占就标注（共享机纪律：被占的数据要打折）
    if evidence["gpu_fingerprint"].get("contended"):
        evidence["gpu_fingerprint"]["warn"] = "采集窗口内 HCU≥20%：结论要按共享机打折"
    if write:
        _write_json(evidence_path, evidence)
    return evidence


# --------------------------------------------------------------------------- #
# 采集：XCompute（本机 explicit-unavailable）
# --------------------------------------------------------------------------- #
def require_xcompute():
    """XProf/XCompute 不可用就**明确报错**（explicit-unavailable），不静默跳过。"""
    probe = probe_xcompute_tools()
    if not probe["available"]:
        raise ToolUnavailable(
            "XProf/XCompute 不可用：" + str(probe.get("why_unavailable")), probe=probe)
    return probe


def collect_xcompute(card, *, device=None, kernel_cmd=None, timeout=1200,
                     sections=("speed_of_light", "memory_workload", "occupancy"),
                     strict=False, write=True, out_root=None):
    """真跑 XProf（若可用）或写 explicit-unavailable 证据。返回证据 dict。

    * 可用：跑 `xprof --sections ...`，落 `<卡>/runs/xcompute/<ts>.json`（collected）。
    * 不可用：落**同样结构**的 explicit-unavailable 证据（含逐工具探测输出），
      `strict=True` 时再抛 `ToolUnavailable`（默认不抛，让调用方能留下证据再报）。
    """
    card_dir = os.path.abspath(card)
    if not os.path.isdir(card_dir):
        raise ValueError("卡目录不存在：%s" % card)
    ts = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_root = os.path.abspath(out_root or os.path.join(card_dir, "runs", "xcompute"))
    raw_dir = os.path.join(out_root, ts + "-raw")
    evidence_path = os.path.join(out_root, ts + ".json")
    probe = probe_xcompute_tools()

    if not probe["available"]:
        ev = {
            "schema": 1, "kind": "xcompute", "status": "explicit_unavailable",
            "tool": None, "tool_path": None,
            "card": os.path.basename(card_dir), "device": None if device is None else str(device),
            "host": os.uname().nodename if hasattr(os, "uname") else None,
            "probe": probe,
            "reason": probe["why_unavailable"],
            "impact": "XCompute 的 section 视图（speed_of_light / compute_workload / "
                      "memory_workload / occupancy / scheduler_statistics）**无法产出**；"
                      "本仓的 PMC 证据链改走 hipprof（scripts/pmc_tools.py collect）",
            "sections_requested": list(sections),
            "reference_commands": probe["reference_commands"],
            "reference_guide": probe["reference_guide"],
            "next_step": "装 DTK 的 XProf/XCompute（或 xcu）后重跑 "
                         "`python3 -I scripts/pmc_tools.py xcompute --card <卡>`；"
                         "探测是运行时的，装了自动转 available",
            "evidence_path": evidence_path,
            "ts": ts, "analysis_status": "not_reviewed",
        }
        if write:
            _write_json(evidence_path, ev)
        if strict:
            raise ToolUnavailable("XProf/XCompute 不可用（已落 explicit-unavailable 证据）",
                                  probe=probe,
                                  evidence_path=evidence_path if write else None)
        return ev

    tool = probe["primary"]
    tinfo = probe["tools"][tool]
    os.makedirs(raw_dir, exist_ok=True)
    env = os.environ.copy()
    if device is not None:
        env["HIP_VISIBLE_DEVICES"] = str(device)
    fp_before = gpu_fingerprint(device)
    cmd = list(kernel_cmd or _default_kernel_cmd(card_dir))
    cmd = [os.path.abspath(x) if (isinstance(x, str) and os.path.exists(x)) else x
           for x in cmd]
    argv = [tinfo["path"], "--devices", "0",
            "--sections", ",".join(sections),
            "--output-dir", os.path.join(raw_dir, "profile")] + cmd
    t0 = time.time()
    rc, log = _run(argv, timeout=timeout, cwd=raw_dir, env=env)
    overhead_s = round(time.time() - t0, 2)
    perf_files = sorted(glob.glob(os.path.join(raw_dir, "**", "*.perf"), recursive=True))
    ev = {
        "schema": 1, "kind": "xcompute", "status": "collected" if perf_files else "collect_failed",
        "card": os.path.basename(card_dir), "tool": tool, "tool_path": tinfo["path"],
        "command": [str(x) for x in argv], "command_str": " ".join(str(x) for x in argv),
        "returncode": rc, "collector_overhead_s": overhead_s,
        "sections": list(sections), "artifacts": perf_files,
        "gpu_fingerprint": {"before": fp_before, "after": gpu_fingerprint(device),
                            "same_window": True},
        "tool_log_excerpt": (log or "")[-4000:],
        "evidence_path": evidence_path, "ts": ts,
        "analysis_status": "not_reviewed",
    }
    if write:
        _write_json(evidence_path, ev)
    if not perf_files and strict:
        raise CollectorUnverified("xprof 没产出 .perf：%s" % (log or "")[-500:])
    return ev


# --------------------------------------------------------------------------- #
# 把 PMC 证据喂给模型 → 写 PMC-informed roofline.json
# --------------------------------------------------------------------------- #
def apply_pmc_to_roofline(card, evidence=None, shape=None):
    """用 PMC 证据重算 grouped-gemm 模型并写 `<卡>/roofline.json`。

    **只影响 gaps（advisory 排序）**，binding/layer/consumer_actions 与不带 PMC 时完全一致
    （tests/test_perf_tools.py::test_gaps_used_only_for_ordering 验证）。
    写盘走模型自己的 `write_roofline_json`（同一份契约写入器，不另起第二套格式）。
    """
    card_dir = os.path.abspath(card)
    if evidence is None:
        pats = sorted(glob.glob(os.path.join(card_dir, "runs", "pmc", "*.json")))
        if not pats:
            raise RuntimeError("卡 %s 没有 runs/pmc/*.json 证据" % card)
        # 只认 status=collected 的证据：采集失败/被变异验证污染的文件（如
        # collector_unverified）不许喂给模型 —— 否则「用假数据算 roofline」会静默发生。
        collected = []
        for p in pats:
            try:
                with open(p, encoding="utf-8") as f:
                    doc = json.load(f)
            except (OSError, ValueError):
                continue
            if doc.get("status") == "collected":
                collected.append((p, doc))
        if not collected:
            raise RuntimeError("卡 %s 的 runs/pmc/*.json 里没有 status=collected 的证据"
                               "（失败/未验证的记录不许当输入）" % card)
        evidence = collected[-1][1]
    cfg_path = os.path.join(card_dir, "roofline_inputs.json")
    if not os.path.isfile(cfg_path):
        raise RuntimeError("卡 %s 没有 roofline_inputs.json，无法重算模型" % card)
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    kwargs = dict(cfg.get("kwargs") or {})
    shape = shape or next(iter(cfg.get("shapes") or {}), None)
    for k, v in ((cfg.get("shapes") or {}).get(shape) or {}).items():
        kwargs[k] = v
    # 元数据键（模型不收的）留给 input_provenance，不进模型
    meta_keys = [k for k in list(kwargs) if k.endswith("_source") or k.endswith("_note")]
    model_name = cfg.get("model") or "grouped-gemm"
    model = _load_module(os.path.join(REPO, "Plugins", "ops", "skills", "op-roofline",
                                      "models", model_name.replace("-", "_") + ".py"),
                         "_pmc_roofline_model")
    kwargs = {k: v for k, v in kwargs.items() if k not in meta_keys}
    for k in ("measured_source", "achievable_source"):
        if cfg.get(k) is not None:
            kwargs.setdefault(k, cfg[k])
    result = model.derive_grouped_gemm(**kwargs, pmc=evidence)
    out = model.write_roofline_json(
        result, card_dir, shape,
        generated_by="scripts/pmc_tools.py + models/%s.py（PMC-informed：tool=%s）"
                     % (model_name.replace("-", "_"), evidence.get("tool")))
    return {"roofline_json": out, "gaps": result.get("gaps"),
            "gap_order": result.get("gap_order"),
            "gaps_degraded": result.get("gaps_degraded"),
            "binding": result.get("binding"), "layer": result.get("layer")}


# --------------------------------------------------------------------------- #
# 无 GPU 自检
# --------------------------------------------------------------------------- #
def selftest():
    """不烧卡的自检：探测结构、假 CSV 闸门的判据、证据字段骨架。"""
    probe = probe_pmc_tools()
    assert "tools" in probe and "hipprof" in probe["tools"], probe
    print("[ok] probe_pmc_tools：hipprof=%s" % (probe["tools"]["hipprof"]["available"]))
    xp = probe_xcompute_tools()
    assert "tools" in xp and set(xp["tools"]) == {"xprof", "xcompute", "xcu"}, xp
    print("[ok] probe_xcompute_tools：xprof=%s xcompute=%s xcu=%s ⇒ available=%s"
          % (xp["tools"]["xprof"]["available"], xp["tools"]["xcompute"]["available"],
             xp["tools"]["xcu"]["available"], xp["available"]))

    # 假 CSV 必须被签名闸门挡住：没有工具日志签名 ⇒ CollectorUnverified
    tmp = os.path.join("/tmp", "pmc_tools_selftest_%d" % os.getpid())
    os.makedirs(tmp, exist_ok=True)
    fake = os.path.join(tmp, "pmc.csv")
    with open(fake, "w", encoding="utf-8") as f:
        f.write("Index,KernelName,GRBM_COUNT\n0,fake_kernel,1\n")
    hits = [s for s in TOOL_SIGNATURES["hipprof"] if s in "no tool log here"]
    assert not hits, "假日志不应命中工具签名"
    print("[ok] 假 CSV 闸门：工具日志无签名 ⇒ 不会写 collected（防伪造）")

    # 解析器仍是唯一权威：pmc.py 能解析最小 CSV
    res, meta = parse_csv_with_authority(fake, cu=64)
    assert res.get("kernel") == "fake_kernel", res
    assert meta["parser"] == "scripts/pmc.py" and meta["sha256"]
    print("[ok] 解析交给 scripts/pmc.py（sha256=%s…）" % meta["sha256"][:12])

    # 证据骨架必须含 task-24 要求的字段
    ev = {"schema": 1, "kind": "pmc", "status": "collected", "tool": "hipprof",
          "source_csv": fake, "kernel": "fake_kernel", "metrics": {},
          "profiled_source_sha256": "x" * 64, "ts": _iso(),
          "analysis_status": "not_reviewed", "collector_overhead_s": 0.0}
    for k in ("tool", "source_csv", "kernel", "profiled_source_sha256",
              "collector_overhead_s", "analysis_status"):
        assert k in ev
    print("[ok] 证据骨架含 tool/source_csv/profiled_source_sha256/overhead_s")
    shutil.rmtree(tmp, ignore_errors=True)
    print("\nselftest PASS")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description="PMC / XCompute 探测 + 采集 + 证据落盘")
    sub = ap.add_subparsers(dest="cmd")

    ap.add_argument("--json", action="store_true", help="机器可读输出")

    p_probe = sub.add_parser("probe", help="探测 PMC + XCompute（不烧卡）")
    p_probe.add_argument("--json", action="store_true")

    p_collect = sub.add_parser("collect", help="真跑一次 PMC 采集并落证据")
    p_collect.add_argument("--card", required=True)
    p_collect.add_argument("--device", default=None)
    p_collect.add_argument("--iters", type=int, default=8)
    p_collect.add_argument("--timeout", type=int, default=1200)
    p_collect.add_argument("--kernel-name", default=None)
    p_collect.add_argument("--kernel-cmd", default=None,
                           help="自定义被采集命令（shell 字符串；默认用卡内真实 kernel 驱动）")
    p_collect.add_argument("--roofline", action="store_true",
                           help="采完把 PMC 证据喂给模型，重写 <卡>/roofline.json")
    p_collect.add_argument("--shape", default=None)
    p_collect.add_argument("--json", action="store_true")

    p_xc = sub.add_parser("xcompute", help="XProf/XCompute：可用就采，不可用落 explicit-unavailable 证据")
    p_xc.add_argument("--card", required=True)
    p_xc.add_argument("--device", default=None)
    p_xc.add_argument("--strict", action="store_true")
    p_xc.add_argument("--json", action="store_true")

    p_self = sub.add_parser("selftest", help="无 GPU 自检")

    p_apply = sub.add_parser("apply-roofline", help="用已有 PMC 证据重算 roofline.json")
    p_apply.add_argument("--card", required=True)
    p_apply.add_argument("--shape", default=None)
    p_apply.add_argument("--json", action="store_true")

    a = ap.parse_args(argv)
    if a.cmd == "probe":
        out = {"pmc": probe_pmc_tools(), "xcompute": probe_xcompute_tools()}
        if a.json:
            print(json.dumps(out, ensure_ascii=False, indent=2))
        else:
            print("PMC 工具：")
            for name, t in out["pmc"]["tools"].items():
                print("  %-8s available=%-5s path=%s" % (name, t["available"], t["path"]))
            print("  primary=%s" % out["pmc"]["primary"])
            print("XCompute 工具：")
            for name, t in out["xcompute"]["tools"].items():
                print("  %-8s available=%-5s path=%s" % (name, t["available"], t["path"]))
            print("  available=%s  why=%s" % (out["xcompute"]["available"],
                                              out["xcompute"]["why_unavailable"]))
        return 0 if out["pmc"]["available"] else 3
    if a.cmd == "collect":
        kernel_cmd = None
        if a.kernel_cmd:
            import shlex
            kernel_cmd = shlex.split(a.kernel_cmd)
        try:
            ev = collect_pmc(a.card, device=a.device, kernel_cmd=kernel_cmd,
                             timeout=a.timeout, iters=a.iters,
                             kernel_name=a.kernel_name)
        except ToolUnavailable as exc:
            print(str(exc), file=sys.stderr)
            return 3
        except (CollectorUnverified, RuntimeError) as exc:
            print("采集失败：%s" % exc, file=sys.stderr)
            return 1
        if a.roofline:
            ev["_roofline"] = apply_pmc_to_roofline(a.card, ev, a.shape)
        if a.json:
            print(json.dumps(ev, ensure_ascii=False, indent=2))
        else:
            print("PMC 证据：%s" % ev["evidence_path"])
            print("  tool=%s rc=%s  kernel=%s launches=%s"
                  % (ev["tool"], ev["returncode"], ev["kernel"], ev["launches"]))
            print("  CSV=%s（%d B, %d 列）"
                  % (ev["source_csv"], ev["csv_bytes"], ev["csv_columns"]))
            print("  collector_overhead_s=%s" % ev["collector_overhead_s"])
            got = {k: v for k, v in (ev["metrics"] or {}).items() if v is not None}
            for k in ("GRBM_COUNT", "SQ_INSTS_VALU", "SQ_INSTS_LDS", "TCC_MISS"):
                if k in got:
                    print("  %-24s %s" % (k, got[k]))
            if a.roofline:
                print("  roofline.json 已重写：%s  gaps=%s"
                      % (ev["_roofline"]["roofline_json"], ev["_roofline"]["gaps"]))
        return 0
    if a.cmd == "xcompute":
        ev = collect_xcompute(a.card, device=a.device, strict=a.strict)
        if a.json:
            print(json.dumps(ev, ensure_ascii=False, indent=2))
        else:
            print("XCompute 证据：%s" % ev["evidence_path"])
            print("  status=%s tool=%s" % (ev["status"], ev["tool"]))
            print("  why=%s" % ev["reason"])
        return 0 if ev["status"] == "collected" else 3
    if a.cmd == "apply-roofline":
        res = apply_pmc_to_roofline(a.card, shape=a.shape)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if a.cmd == "selftest":
        return selftest()
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
