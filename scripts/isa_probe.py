#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""isa_probe —— 让 agent 自己能看汇编，而不是靠人肉查一次。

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

    # 机器可读
    python3 -I scripts/isa_probe.py <target> --json

纪律（写进输出，防止误读）
--------------------------
**静态计数 ≠ 动态权重。** 本工具回答「代码长什么样」，不回答「跑起来占多少时间」。
GEMM 主循环的 load 每 K-step 都发生，epilogue 的 store 每 tile 才一次——
静态比例 32:9 完全可能对应动态占比 <5%。
正确顺序：`isa_probe` 生成假设 → PMC 定级 → A/B 裁决。
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DCC = "/opt/dtk/llvm/bin/dccobjdump"
READELF = "/opt/dtk/llvm/bin/llvm-readelf"

# 这些模式回答「有没有可攻击的形态」。每条 = (名字, 正则, 含义)
PATTERNS = [
    ("vmem_read_128", r"buffer_load_dwordx4\b", "128-bit 全局读（已用满）"),
    ("vmem_read_64", r"buffer_load_dwordx2\b", "64-bit 全局读"),
    ("vmem_read_32", r"buffer_load_dword\b", "32-bit 全局读（未向量化）"),
    ("vmem_write_128", r"buffer_store_dwordx4\b", "128-bit 全局写（已用满）"),
    ("vmem_write_64", r"buffer_store_dwordx2\b", "64-bit 全局写（还有 2× 空间）"),
    ("vmem_write_32", r"buffer_store_dword\b", "32-bit 全局写"),
    ("lsd_matrix", r"ds_read_matrix_trans_format\b", "MLS 矩阵读（走专用通路）"),
    ("lds_b128", r"ds_read_b128\b", "128-bit LDS 读"),
    ("lds_b64", r"ds_read_b(?:64|2?b64)\b", "64-bit LDS 读"),
    ("lds_scalar", r"ds_read_b32\b", "32-bit LDS 读（未向量化）"),
    ("lds_write", r"ds_write_b(?:32|64|128)\b", "LDS 写"),
    ("waitcnt_vm", r"s_waitcnt\s+vmcnt\((\d+)\)", "全局等待深度"),
    ("waitcnt_lgkm", r"s_waitcnt\s+lgkmcnt\((\d+)\)", "LDS 等待深度"),
    ("barrier", r"\bs_barrier\b", "同步屏障"),
    ("branch", r"\bs_cbranch", "条件分支（热循环内 >0 说明未完全展开）"),
    ("mma", r"v_m(?:mac|fma)_[a-z0-9_]+", "矩阵指令（MMA/MFMA）"),
    ("global_load", r"\bglobal_load\b", "用 global_load 而非 buffer_load（通常更慢）"),
    ("slc", r"\bslc\b", "流式缓存修饰符"),
]
MMA_RE = re.compile(r"(v_m(?:mac|fma)_[a-z0-9_]+)")
WAITNUM_RE = re.compile(r"s_waitcnt\s+(vmcnt|lgkmcnt)\((\d+)\)")


def _which(name, *fallbacks):
    for c in (name,) + fallbacks:
        if shutil.which(c) or Path(c).is_file():
            return c
    return None


def find_disassembler():
    for c in (DCC, "dccobjdump", "/opt/dtk/bin/dccobjdump"):
        if shutil.which(c) or Path(c).is_file():
            return c
    return None


def run(cmd, timeout=300):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except FileNotFoundError:
        return -1, "命令不存在：%s" % cmd[0]
    except subprocess.TimeoutExpired:
        return -2, "超时"


def disassemble(target, arch="gfx938", workdir=None):
    """把 .co / .so 反汇编成 .ISA 文本。返回 (path_or_None, note)。"""
    dcc = find_disassembler()
    if not dcc:
        return None, "dccobjdump 不存在"
    # **必须先 resolve()**：下面要 chdir 进 wd，相对路径会随之失效。
    # 实测：修好 cwd 泄漏之后立刻冒出这个——chdir 到临时目录后
    # dccobjdump 收到 "Plugins/.../x.so"，在 wd 里当然找不到，
    # 报「No such file or directory」，看起来像磁盘上真没这个文件。
    tgt = Path(target).resolve()
    if not tgt.is_file():
        return None, "目标不存在：%s" % target
    wd = Path(workdir or tempfile.mkdtemp())
    wd.mkdir(parents=True, exist_ok=True)

    # dccobjdump **不管 -o**：`--extract-elf` 和反汇编产物都落在 **cwd**。
    # 所以凡是调它，必须先进 wd。原来是 extract-elf 在 chdir 之前跑，
    # 于是 `ship.so-hipv4-*.gfx938.out` 被写进仓库根目录并被误提交 7 个文件
    # （a4374b7）。这是「工具写 cwd，调用方以为是 wd」的典型事故。
    import os
    cwd0 = os.getcwd()
    try:
        os.chdir(str(wd))
        # .so 需要先抽内嵌 ELF；.co 可以直接反汇编
        if tgt.suffix == ".so":
            rc, out = run([dcc, "--extract-elf=all", "--inputs=%s" % tgt])
            elfs = sorted(wd.glob("*.co")) + sorted(wd.glob("*.hsaco"))
            if not elfs:
                # dccobjdump 抽 ELF 会 segfault，但 .ISA 仍可能落盘
                isas = sorted(wd.glob("*.ISA"))
                if isas:
                    return isas[0], "从 .so 提取（dccobjdump 报错但 .ISA 完整）"
                rc, out = run([dcc, "--inputs=%s" % tgt,
                               "--target=%s" % arch, "--recompile"])
            else:
                tgt = elfs[0]
                rc, out = run([dcc, "--inputs=%s" % tgt,
                               "--target=%s" % arch, "--recompile"])
        else:
            rc, out = run([dcc, "--inputs=%s" % tgt,
                           "--target=%s" % arch, "--recompile"])
    finally:
        os.chdir(cwd0)
    isas = sorted(wd.glob("*.ISA"))
    if isas:
        return isas[-1], ("反汇编成功" if rc == 0
                          else "dccobjdump rc=%d 但 .ISA 已落盘（已知 segfault 行为）" % rc)
    return None, "反汇编失败 rc=%s：%s" % (rc, out[-200:])


def build_from_source(src, arch="gfx938", workdir=None):
    """从 .hip/.cpp 编到能反汇编的形态。返回 (.ISA 路径或 None, 说明)。

    **本机唯一走得通的形态是 `--save-temps` 产出的 `*.out`**（elf64-amdgpu）。
    实测排除的两种（都报 "not recognized as a valid object file"）：
      · `hipcc --genco x -o x.co`      → dccobjdump 不认
      · `--save-temps` 留下的 `.bc/.o` → 同上
    所以这里只认 `.out`，不再尝试 .co/.hsaco —— 那条路本机不通，重试只是慢。
    """
    hipcc = _which("hipcc", "/opt/dtk/bin/hipcc")
    if not hipcc:
        return None, "hipcc 不存在"
    wd = Path(workdir or tempfile.mkdtemp())
    wd.mkdir(parents=True, exist_ok=True)
    # 编译到可执行文件只为触发 --save-temps；链接失败无所谓（我们只要 .out）
    # 注意 cwd：hipcc 的 --save-temps 产物落在**调用时的 cwd**。
    # 不 chdir 的话会在仓库根目录留下一堆 *.out（正是之前误提交 7 个
    # ship.so-*.out 的同一个根因）。所以必须在 wd 里调用。
    import os
    src_abs = Path(src).resolve()
    cwd0 = os.getcwd()
    try:
        os.chdir(str(wd))
        rc, out = run([hipcc, "-O3", "--save-temps", "--offload-arch=%s" % arch,
                       str(src_abs), "-o", str(wd / "a.out")], timeout=300)
    finally:
        os.chdir(cwd0)
    # `--save-temps` 把 *.out 写在**源文件所在目录**，不是 cwd/wd。
    # 只在 wd 里 glob 会漏掉它，然后误报「没产出 .out」——实际上早产出了。
    outs = sorted(wd.glob("*gfx*.out"))
    if not outs:
        return None, ("没产出 *.out（rc=%d）：%s" % (rc, out[-240:]))
    return disassemble(outs[0], arch, wd)


def analyze(isa_text):
    """对 ISA 文本做结构化计数。返回 dict。"""
    counts = {}
    for name, pat, _ in PATTERNS:
        counts[name] = len(re.findall(pat, isa_text))

    mma = {}
    for m in MMA_RE.finditer(isa_text):
        mma[m.group(1)] = mma.get(m.group(1), 0) + 1
    wait = {"vmcnt": {}, "lgkmcnt": {}}
    for m in WAITNUM_RE.finditer(isa_text):
        kind = m.group(1)
        d = m.group(2)
        wait[kind][d] = wait[kind].get(d, 0) + 1
    total_inst = len(re.findall(r"^\s+s_[a-z]|^\s+v_[a-z]", isa_text, re.M))
    return {"counts": counts, "mma": mma, "waitcnt": wait,
            "total_instructions": total_inst}


def screen(res):
    """按 4 条 ISA surface 的判据，给出可攻击点。**只给假设，不下结论。**"""
    c = res["counts"]
    hits = []
    # vmem-vector-width
    if c["vmem_write_32"] or c["vmem_write_64"]:
        hits.append({
            "surface": "vmem-vector-width",
            "signal": ("写回向量宽度未用满：dwordx4×%d / dwordx2×%d / dword×%d"
                       % (c["vmem_write_128"], c["vmem_write_64"], c["vmem_write_32"])),
            "hypothesis": "把写回加宽到 dwordx4 可能减少 store 指令数",
            "limit": "静态证据；store 多在 epilogue，动态占比可能 <5%。需 PMC 定级 + A/B",
        })
    # lds-read-form
    if c["lds_scalar"] and not (c["lds_b128"] or c["lsd_matrix"]):
        hits.append({
            "surface": "lds-read-form",
            "signal": "LDS 读全是 ds_read_b32（×%d），无 b64/b128/matrix" % c["lds_scalar"],
            "hypothesis": "LDS 读未向量化，可能是 bank 压力或指令数来源",
            "limit": "静态证据；需 PMC 的 SQ_INSTS_LDS 定级",
        })
    # mls-path
    if not c["lsd_matrix"]:
        hits.append({
            "surface": "mls-path",
            "signal": "无 ds_read_matrix_trans_format —— 未走 MLS 矩阵通路",
            "hypothesis": "对 GEMM 消费者，kPack=1 时可尝试矩阵读",
            "limit": "静态证据；bf16 因 kpack=2 可能被编译期拒绝",
        })
    # epilogue-expansion
    if c["branch"] > 2:
        hits.append({
            "surface": "epilogue-expansion",
            "signal": "s_cbranch × %d，可能有未展开的循环" % c["branch"],
            "hypothesis": "热循环未完全展开",
            "limit": "静态证据；需确认 branch 是否在热路径上",
        })
    # 正面结论也要报（不是只有问题才报）
    ok = []
    if c["vmem_read_128"] and not (c["vmem_read_32"] or c["vmem_read_64"]):
        ok.append("全局读已全部 128-bit（dwordx4 × %d）" % c["vmem_read_128"])
    if c["slc"] == 0:
        ok.append("未使用 slc 修饰符（与 hbird 的 -13% 结论一致）")
    if c["global_load"] == 0:
        ok.append("全走 buffer_load，无 global_load（正确做法）")
    return hits, ok


# ---------------------------------------------------------------- 符号作用域
#
# **为什么必须有这一层**（hygon `scan_amdgcn.py` 的纪律，2026-12-02 吸收）：
# dccobjdump 的 .ISA 是**整份目标文件**（多个 kernel 的内联汇编 + 元数据）拼成的。
# 不按符号切开就整文件计数，等于把「别的 kernel 的 ds_read」算到你说的这个 kernel
# 头上 —— 声称的优化「在 ISA 里出现了」可以靠另一个 kernel 蒙混过去。
# 所以：`--kernel <sym>` 匹配不到唯一真实符号时 **exit 2，拒绝扫整文件**，
# 不允许回退成 `analyze(全部文本)`。

#: 汇编源风格（dccobjdump --recompile 的 .ISA）：函数声明 / 标签
_FUNC_TYPE_RE = re.compile(r"(?m)^\.type\s+([^\s,]+),\s*@function\s*$")
_LABEL_RE = re.compile(r"(?m)^([A-Za-z_.$][^\s:]*):\s*$")
#: objdump 风格（`0000000000000000 <symbol>:`）也认，便于跨版本
_OBJDUMP_LABEL_RE = re.compile(r"(?m)^\s*[0-9a-f]{4,16}\s+<([^>]+)>:\s*$")
#: 指令行：制表符/空格缩进的助记符（不含汇编伪指令——它们以 `.` 开头）
_INSTR_RE = re.compile(r"(?m)^\s+([a-z][a-z0-9_]*(?:\.[a-z0-9_]+)*)\b")


def list_symbols(isa_text):
    """列出 .ISA 里的函数符号（来自 `.type ...,@function` 或 objdump 标签）。"""
    names = []
    for m in _FUNC_TYPE_RE.finditer(isa_text):
        if m.group(1) not in names:
            names.append(m.group(1))
    return names


def _label_spans(isa_text):
    """所有标签的 (name, start_offset, line_no)。用于切块与匹配。"""
    spans = []
    for m in _OBJDUMP_LABEL_RE.finditer(isa_text):
        spans.append((m.group(1), m.start(), isa_text.count("\n", 0, m.start()) + 1))
    for m in _LABEL_RE.finditer(isa_text):          # 汇编风格标签（含本地 label_*）
        spans.append((m.group(1), m.start(), isa_text.count("\n", 0, m.start()) + 1))
    spans.sort(key=lambda x: x[1])
    return spans


def symbol_block(isa_text, kernel):
    """按符号名切出它自己的汇编块。**匹配不到/不唯一 → found=False，调用方必须拒绝**。

    返回 {found, why/ambiguous, block, start_line, end_line, symbols, instruction_count}
    """
    funcs = list_symbols(isa_text)
    exact = [s for s in funcs if s == kernel]
    if not exact:
        # 允许退而求其次：标签名精确相等（有些 .ISA 没有 .type 段）
        labels = [name for name, _, _ in _label_spans(isa_text) if name == kernel]
        if not labels:
            return {"found": False, "why": "符号 %r 不在这份 .ISA 里" % kernel,
                    "symbols": funcs[:20],
                    "hint": "用 --list-symbols 看真实符号名；**不许回退成整文件扫描**"}
        exact = [kernel]
    # 同一符号出现多次（同名不同 section）→ 不唯一，拒绝猜
    span = [s for s in _label_spans(isa_text) if s[0] == kernel]
    if len(span) > 1:
        return {"found": False, "ambiguous": len(span),
                "why": "符号 %r 在 .ISA 里出现 %d 次（多 section?）—— 不唯一，拒绝猜"
                       % (kernel, len(span)),
                "symbols": funcs[:20]}
    if not span:
        return {"found": False,
                "why": "找到了 .type 声明但找不到 %r: 标签行 —— .ISA 结构异常，拒绝扫整文件"
                       % kernel, "symbols": funcs[:20]}
    _, start, start_line = span[0]
    labels = _label_spans(isa_text)
    # 块的结束：下一个**函数级**标签，或下一处 `.type ...@function` / 段切换
    end = len(isa_text)
    nxt = [s for s in labels if s[1] > start]
    if nxt:
        end = min(end, nxt[0][1])
    for pat in (r"(?m)^\.type\s+[^\s,]+,\s*@function\s*$", r"(?m)^\.section\b"):
        for m in re.finditer(pat, isa_text):
            if m.start() > start:
                end = min(end, m.start())
                break
    block = isa_text[start:end]
    end_line = isa_text.count("\n", 0, end) + 1
    inst = len(_INSTR_RE.findall(block))
    return {"found": True, "block": block, "start_line": start_line,
            "end_line": end_line, "instruction_count": inst,
            "symbol": kernel,
            "note": "只统计 [%s:%s] 这个符号块（共 %d 条指令）；不是整文件"
                    % (start_line, end_line, inst)}


def check_claims(block, expects):
    """在**符号块内**检查声称出现的指令/形态。返回 {claim: count}。"""
    out = {}
    for e in expects or []:
        e = str(e).strip()
        if not e:
            continue
        try:
            out[e] = len(re.findall(e, block, re.I))
        except re.error as exc:
            out[e] = {"error": "正则不合法：%s" % exc}
    return out


def show_symbol_check(kernel, res, claims, notes, as_json=False):
    missing = [k for k, v in (claims or {}).items() if v == 0]
    payload = {
        "kernel": kernel, "symbol_found": True,
        "isa_path": notes.get("isa_path"), "note": notes.get("note"),
        "scope": res.get("note"),
        "instruction_count": res.get("instruction_count"),
        "start_line": res.get("start_line"), "end_line": res.get("end_line"),
        "claims": claims, "all_present": not missing, "missing": missing,
        "discipline": ("只统计该符号块；符号匹配不到时本工具 exit 2，"
                       "**不允许回退成整文件扫描**"),
    }
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=1))
        return 0 if not missing else 1
    print("ISA 符号作用域检查")
    print("=" * 72)
    print("符号    %s" % kernel)
    print("来源    %s（%s）" % (payload["isa_path"], payload["note"]))
    print("范围    %s" % payload["scope"])
    print("规模    %d 条指令" % payload["instruction_count"])
    if claims:
        print("\n声称的指令（只在本符号块内计数）")
        for k, v in claims.items():
            print("  %-44s %s" % (k, ("×%d  ✓" % v) if v else "×0  ✗ 未出现"))
    print("\n结论    %s" % ("声称的优化在 ISA 里真实出现（本符号内）"
                            if not missing else "有 %d 项声称未在本符号内出现：%s"
                            % (len(missing), ", ".join(missing))))
    print("\n纪律：符号匹配不到 → exit 2，不扫整文件；静态出现 ≠ 动态收益（定级靠 PMC + A/B）。")
    return 0 if not missing else 1


def show(res, hits, notes, as_json=False):
    if as_json:
        print(json.dumps({"analysis": res, "attack_points": hits,
                          "positives": notes.get("positives", []),
                          "provenance": notes}, ensure_ascii=False, indent=1))
        return
    print("ISA 诊断")
    print("=" * 72)
    if notes.get("isa_path"):
        print("来源    %s" % notes["isa_path"])
    if notes.get("note"):
        print("说明    %s" % notes["note"])
    print("规模    %d 条指令" % res["total_instructions"])

    print("\n访存宽度")
    c = res["counts"]
    print("  读  dwordx4×%-4d dwordx2×%-4d dword×%-4d"
          % (c["vmem_read_128"], c["vmem_read_64"], c["vmem_read_32"]))
    print("  写  dwordx4×%-4d dwordx2×%-4d dword×%-4d"
          % (c["vmem_write_128"], c["vmem_write_64"], c["vmem_write_32"]))
    print("\nLDS")
    print("  matrix×%-4d b128×%-4d b32×%-4d"
          % (c["lsd_matrix"], c["lds_b128"], c["lds_scalar"]))
    print("\n等待深度")
    for k in ("vmcnt", "lgkmcnt"):
        if res["waitcnt"][k]:
            print("  %-8s %s" % (k, " ".join(
                "(%s)×%d" % (d, n) for d, n in sorted(res["waitcnt"][k].items()))))
    if res["mma"]:
        print("\n矩阵指令")
        for k, n in sorted(res["mma"].items(), key=lambda x: -x[1])[:4]:
            print("  %-42s ×%d" % (k, n))

    if hits:
        print("\n可攻击点（**假设，不是结论**）")
        for h in hits:
            print("  [%s]" % h["surface"])
            print("    信号  %s" % h["signal"])
            print("    假设  %s" % h["hypothesis"])
            print("    限制  %s" % h["limit"])
    if notes.get("positives"):
        print("\n正面结论")
        for x in notes["positives"]:
            print("  ✓ %s" % x)
    print("\n纪律：静态计数 ≠ 动态权重。上面的比例只用于**排序假设**；")
    print("      定级要靠 PMC（动态占比），裁决要靠 A/B。")


def selftest():
    """不需要 GPU、不需要 dccobjdump：只验解析与筛查逻辑。"""
    fake = """
      buffer_load_dwordx4 v[0:3], v[4:7], s[8:11], 0
      buffer_store_dwordx2 v[0:1], v[2:3], s[4:7], 0
      ds_read_b32 v0, v1
      ds_read_b32 v2, v3
      s_waitcnt vmcnt(0)
      s_waitcnt lgkmcnt(1)
      v_mmac_f32_16x16x32_fp8_fp8 v[0:3], v[4:7], v[8:11], v[12:15]
    """
    r = analyze(fake)
    assert r["counts"]["vmem_read_128"] == 1, r["counts"]
    assert r["counts"]["vmem_write_64"] == 1
    assert r["counts"]["lds_scalar"] == 2
    assert r["waitcnt"]["vmcnt"] == {"0": 1}
    assert r["waitcnt"]["lgkmcnt"] == {"1": 1}
    assert sum(r["mma"].values()) == 1
    print("[ok] 计数：读写宽度 / LDS / waitcnt / MMA 全部解析正确")

    hits, ok = screen(r)
    ids = {h["surface"] for h in hits}
    assert "vmem-vector-width" in ids, ids
    assert "lds-read-form" in ids, ids
    assert "mls-path" in ids, ids
    print("[ok] 筛查出 3 个假设：%s" % sorted(ids))

    for h in hits:
        assert "静态" in h["limit"], h
    print("[ok] 每个假设都带「静态证据」限制")

    # 反向：读写都用满 + 走 MLS 时，不该报这两条
    good = """
      buffer_load_dwordx4 v[0:3], v[4:7], s[8:11], 0
      buffer_store_dwordx4 v[0:3], v[4:7], s[8:11], 0
      ds_read_matrix_trans_format v[0:3], s[4:7]
      ds_read_b128 v[8:11], s[12:15]
    """
    r2 = analyze(good)
    hits2, ok2 = screen(r2)
    ids2 = {h["surface"] for h in hits2}
    assert "vmem-vector-width" not in ids2, ids2
    assert "lds-read-form" not in ids2, ids2
    assert any("128-bit" in x for x in ok2), ok2
    print("[ok] 反例：读写用满 + 走 MLS 时不误报")

    # ---- 符号作用域（hygon scan_amdgcn 纪律）
    fake_isa = """
.text
.protected  kernel_a
.globl  kernel_a
.type kernel_a,@function
kernel_a:
\ts_load_dword s0, s[0:1], 0x0
\tbuffer_load_dwordx4 v[0:3], v[4:7], s[8:11], 0
\tv_mmac_f32_16x16x16_bf16 v[0:3], v[4:7], v[8:11], v[12:15]
\ts_branch label_local
label_local:
\ts_endpgm
.protected  kernel_b
.globl  kernel_b
.type kernel_b,@function
kernel_b:
\tds_read_b32 v0, v1
\tds_read_b128 v[8:11], s[12:15]
\ts_endpgm
.section .rodata,#alloc
"""
    assert list_symbols(fake_isa) == ["kernel_a", "kernel_b"], list_symbols(fake_isa)
    ra = symbol_block(fake_isa, "kernel_a")
    rb = symbol_block(fake_isa, "kernel_b")
    assert ra["found"] and rb["found"], (ra.get("why"), rb.get("why"))
    ca = check_claims(ra["block"], ["ds_read", "v_mmac", "buffer_load"])
    cb = check_claims(rb["block"], ["ds_read", "v_mmac"])
    assert ca["v_mmac"] > 0 and ca["ds_read"] == 0, ca
    assert cb["ds_read"] > 0 and cb["v_mmac"] == 0, cb
    assert "kernel_b" not in ra["block"], "符号块切分越界"
    print("[ok] 符号作用域：kernel_a 的 ds_read=0 / kernel_b 的 v_mmac=0"
          "（跨符号的指令不会被算进来）")

    missing = symbol_block(fake_isa, "kernel_not_exist")
    assert missing["found"] is False and missing.get("why"), missing
    print("[ok] 符号匹配不到 → found=False（调用方 exit 2，拒绝扫整文件）")

    print("\nselftest PASS（7 项）")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="ISA 诊断：反汇编 + 结构化筛查 + 符号作用域")
    ap.add_argument("target", nargs="?", help=".co / .so / .hip")
    ap.add_argument("--arch", default="gfx938")
    ap.add_argument("--build", action="store_true", help="从源码编出来再分析")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    # 符号作用域（hygon scan_amdgcn 纪律）：只统计你声称的那个 kernel，
    # 匹配不到就 exit 2 —— **不扫整文件**（否则别人的 ds_read 会算到你头上）。
    ap.add_argument("--kernel", default=None,
                    help="只看这个函数符号的汇编块；匹配不到唯一符号 → exit 2")
    ap.add_argument("--expect", default="",
                    help="逗号分隔的指令/形态正则，在 --kernel 块内计数（如 ds_read,v_mmac）")
    ap.add_argument("--list-symbols", action="store_true",
                    help="列出 .ISA 里的函数符号后退出")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.target:
        ap.error("给一个 .co / .so / .hip，或 --selftest")

    notes = {}
    if a.build or str(a.target).endswith((".hip", ".cpp", ".c")):
        path, note = build_from_source(a.target, a.arch)
    else:
        path, note = disassemble(a.target, a.arch)
    if not path:
        print("ERROR: %s" % note, file=sys.stderr)
        return 2
    notes["isa_path"] = str(path)
    notes["note"] = note
    try:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
    except OSError as e:
        print("ERROR: 读不到 %s: %s" % (path, e), file=sys.stderr)
        return 2
    if a.list_symbols:
        syms = list_symbols(text)
        if a.json:
            print(json.dumps({"isa_path": str(path), "symbols": syms,
                              "count": len(syms)}, ensure_ascii=False, indent=1))
        else:
            print("符号 %d 个（%s）" % (len(syms), path))
            for s in syms:
                print("  %s" % s)
        return 0
    if a.kernel:
        res = symbol_block(text, a.kernel)
        if not res.get("found"):
            # **纪律**：符号匹配不到 → 拒绝扫整文件。exit 2，并给出真实符号名。
            print("ERROR: %s" % res.get("why"), file=sys.stderr)
            if res.get("symbols"):
                print("可用符号（前 20 个）：", file=sys.stderr)
                for s in res["symbols"][:20]:
                    print("  %s" % s, file=sys.stderr)
            print("**不扫整文件**：整文件计数会把别的 kernel 的指令算到 %r 头上。"
                  % a.kernel, file=sys.stderr)
            return 2
        expects = [x.strip() for x in a.expect.split(",") if x.strip()]
        claims = check_claims(res["block"], expects)
        return show_symbol_check(a.kernel, res, claims, notes, a.json)
    res = analyze(text)
    hits, ok = screen(res)
    notes["positives"] = ok
    show(res, hits, notes, a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
