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

    # 方法 → ISA 签名表（method_id 来自 references/isa_signatures/dcu_isa_signatures.json）
    # 必须配 --kernel 绑定符号块；结果 {matched, missing, verdict} 落盘到 --out
    python3 -I scripts/isa_probe.py k.so --kernel my_kernel \
        --method memory.lds_tiling --out runs/isa/isa_check.json

    # 测量物身份绑定：源码 sha / 产物 sha 与构建收据不符 → exit 2 +
    # measured_binary_missing_or_changed（旁边同名 .so 不算证据）
    python3 -I scripts/isa_probe.py k.so --src k.hip \
        --verify-identity --expect-src-sha <sha> --expect-artifact-sha <sha>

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
"""
import argparse
import hashlib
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

#: 「方法 → ISA 签名」判据表（MIT；来源/commit 见文件内 _provenance）
DEFAULT_SIGNATURES = (REPO / "Plugins" / "ops" / "references" / "isa_signatures"
                      / "dcu_isa_signatures.json")

#: 身份绑定失败时的唯一理由码（对齐 hygon sass_check.py:291-301）
IDENTITY_FAIL = "measured_binary_missing_or_changed"

#: 反汇编里的**指令行**。签名匹配只喂真指令：
#: 元数据（`.amdhsa_*`）、标签、注释、资源用量都不算 ISA 证据 ——
#: 否则「源代码里的 builtin 名字」会假冒「机器码里有这条指令」。
_INSTR_ROW_RE = re.compile(r"(?m)^\s+[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)*\b")

#: AMDHSA kernel descriptor（在 .ISA 尾部）—— 这里能读到**资源用量**：
#: `.amdhsa_group_segment_fixed_size` = 每 CTA 的 LDS 字节数，
#: `.amdhsa_next_free_vgpr/sgpr` = 寄存器用量，`.amdhsa_private_segment_fixed_size` = scratch。
#: 指令匹配回答「走没走 LDS」，资源用量回答「LDS 代价多大 / 驻留几个 CTA」——两件事都要看。
_AMDHSA_KERNEL_RE = re.compile(r"(?m)^\s*\.amdhsa_kernel\s+([A-Za-z_.$][^\s]*)\s*$")
_AMDHSA_FIELD_RE = re.compile(r"(?m)^\s*\.amdhsa_([a-z0-9_]+)\s+(-?\d+)\s*$")
_RESOURCE_FIELDS = {
    "group_segment_fixed_size": "lds_bytes",
    "private_segment_fixed_size": "private_bytes",
    "kernarg_size": "kernarg_bytes",
    "next_free_vgpr": "vgpr",
    "next_free_sgpr": "sgpr",
    "wavefront_size32": "wavefront_size32",
}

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
    """把 .co / .so / .out 反汇编成 .ISA 文本。返回 (path_or_None, note)。

    **实测（2026-12-02, dcc 25.10.0 / DTK, gfx938）**：
      · `.co` / `.hsaco` / 抽出来的 `*.out`（elf64-amdgpu）→ `--recompile` 直接落 `.ISA`
      · hipcc `-shared` 出来的 `.so` 是 **fat binary**：`--recompile` 只落 `.s`
        （汇编文本），必须 `--extract-elf=all` 抽出 `*.out` 再由它反汇编。
      旧版只 glob `*.co`/`*.hsaco`，漏掉 `*.out` —— 于是对 hipcc 的 .so
      报「反汇编失败」，而实际上 dccobjdump 是成功的。这条是**假阴性**，
      最容易被误读成「本机反汇编不可用」（正是本工具要消灭的那类误判）。
    """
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

    def _recompile(elf, timeout=300):
        return run([dcc, "--inputs=%s" % elf, "--target=%s" % arch,
                    "--recompile"], timeout=timeout)

    def _fresh_isa():
        isas = sorted(wd.glob("*.ISA"))
        return isas[-1] if isas else None

    try:
        os.chdir(str(wd))
        rc, out = _recompile(tgt)
        isa = _fresh_isa()
        if isa:
            return isa, ("反汇编成功" if rc == 0
                         else "dccobjdump rc=%d 但 .ISA 已落盘（已知 segfault 行为）" % rc)

        # fat binary（hipcc .so / .hsaco）：抽内嵌 ELF 再反汇编。
        # 抽取对某些 ELF 会 segfault，但产物可能已落盘 —— 所以不看 rc，只看产物。
        if tgt.suffix in (".so", ".hsaco", ".out", ".fatbin"):
            run([dcc, "--extract-elf=all", "--inputs=%s" % tgt])
            cands = []
            for pat in ("*.out", "*.co", "*.hsaco"):
                cands.extend(sorted(wd.glob(pat)))
            for cand in cands:
                if cand.resolve() == tgt:
                    continue
                rc, out = _recompile(cand)
                isa = _fresh_isa()
                if isa:
                    return isa, "从 %s 提取内嵌 ELF（%s）后反汇编" % (tgt.name, cand.name)

        # 兜底：直接 `--recompile` 可能落的是汇编文本 `*.s`（内容与 .ISA 等价，
        # 都有 `.type <sym>,@function` 标签与真指令），仍可用于符号作用域匹配。
        for pat in ("*.s", "*.asm"):
            asms = sorted(wd.glob(pat))
            if asms:
                return asms[-1], ("反汇编为汇编文本（dccobjdump rc=%d；该形态不产 .ISA）"
                                  % rc)
    finally:
        os.chdir(cwd0)
    # 「没有目标」≠「反汇编失败」：区分开，否则读日志的人会以为工具坏了。
    # 实测（2026-12-02）：host-only .so 会被 dccobjdump 报
    #   "There is no .hip_fatbin section in the file" —— 这是**文件本身没有
    #   device 代码**，不是反汇编出错（业主 M3 反例b：旧版假阴性）。
    _no_target = (
        "no .hip_fatbin section",
        "not recognized as a valid",
        "No valid targets",
        "no device code",
        "does not contain device code",
    )
    low = (out or "").lower()
    if any(k.lower() in low for k in _no_target):
        return None, ("未找到目标：该文件没有 device 代码（无 .hip_fatbin 段）"
                      "—— **这与工具失败无关**；宿主侧 .so / 纯 host 目标属于此类。"
                      "dccobjdump rc=%s 输出：%s" % (rc, out[-160:]))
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
            return {"found": False, "reason": "符号 %r 不在这份 .ISA 里" % kernel,
                    "symbols": funcs[:20],
                    "hint": "用 --list-symbols 看真实符号名；**不许回退成整文件扫描**"}
        exact = [kernel]
    # 同一符号出现多次（同名不同 section）→ 不唯一，拒绝猜
    span = [s for s in _label_spans(isa_text) if s[0] == kernel]
    if len(span) > 1:
        return {"found": False, "ambiguous": len(span),
                "reason": "符号 %r 在 .ISA 里出现 %d 次（多 section?）—— 不唯一，拒绝猜"
                       % (kernel, len(span)),
                "symbols": funcs[:20]}
    if not span:
        return {"found": False,
                "reason": "找到了 .type 声明但找不到 %r: 标签行 —— .ISA 结构异常，拒绝扫整文件"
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


# ------------------------------------------------------- 方法 → ISA 签名（判据表）
#
# 为什么必须有这一层
# ------------------
# 旧版只有 14 条写死的「形态」（PATTERNS）。它能告诉你「有没有 ds_read」，
# 但不能回答「你声称的那个优化方法，应该出现的指令出现了没有」——
# 于是 agent 说「我加了 swizzle」「我走了 MMAC」，谁也没法机检。
#
# 这一层消费 `Plugins/ops/references/isa_signatures/dcu_isa_signatures.json`
# （MIT，来自 cuda-opt-skill `5e4d1a7` 的 DCU 移植表）：
#   `--method <id>` → 在该符号块内匹配 `require_any` 的 isa_patterns，
#   产出 {method_id, matched, missing, verdict}，verdict ∈
#   effective | implementation_failed | not_applicable。
#
# **effective 只证明「指令出现了」，不证明「变快了」**（判定靠 PMC + A/B）。
# `not_applicable` 是「静态 ISA 判不了」（pattern 为空），**永不等于 pass**。


def file_sha256(path):
    """文件内容 sha256；不存在/读不到返回 None（**不猜**）。"""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except (OSError, TypeError):
        return None


def instruction_rows(text):
    """只保留**指令行**（助记符行）。

    反汇编里还有 `.amdhsa_*` 元数据、标签、resource usage —— 它们不是指令。
    把整段文本喂给签名正则，等于让「元数据/源码注释里出现的名字」冒充「真指令」。
    """
    return [ln for ln in (text or "").splitlines() if _INSTR_ROW_RE.match(ln)]


def parse_kernel_resources(isa_text):
    """从 .ISA 的 AMDHSA kernel descriptor 读**每个 kernel 的资源用量**。

    为什么有用（2026-12-02, hbird 流水线手册）：
      · `lds_bytes`（group_segment_fixed_size）决定驻留 CTA 数 ——
        hbird 实测 2×32KB=64KB LDS → 2 CTA/CU；掉到 1 CTA/CU 贵 27.5%。
      · `vgpr/sgpr` 决定 occupancy 上限（`__launch_bounds__` 的另一半）。
    指令签名回答「有没有走 LDS」，这里回答「代价多大」——
    「声称降 LDS 但 lds_bytes 没降」就是 implementation_failed 的硬证据。
    """
    out = {}
    cur = None
    for line in (isa_text or "").splitlines():
        m = _AMDHSA_KERNEL_RE.match(line)
        if m:
            cur = m.group(1)
            out.setdefault(cur, {})
            continue
        if cur is None:
            continue
        if re.match(r"^\s*\.end_amdhsa_kernel\b", line):
            cur = None
            continue
        fm = _AMDHSA_FIELD_RE.match(line)
        if fm:
            key = _RESOURCE_FIELDS.get(fm.group(1))
            if key:
                out[cur][key] = int(fm.group(2))
    return out


def load_signatures(path=None):
    """读判据表。返回 (doc, path)。结构不对直接抛，不静默降级。"""
    p = Path(path) if path else DEFAULT_SIGNATURES
    if not p.is_file():
        raise FileNotFoundError("签名表不存在：%s" % p)
    doc = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("methods"), dict) \
            or not doc["methods"]:
        raise ValueError("签名表结构不对（缺非空 methods 字典）：%s" % p)
    return doc, p


def list_method_ids(doc):
    return sorted((doc.get("methods") or {}).keys())


def _feature_probe_check(rows_text, features, feature_probes):
    """按 `feature_probes` 检查 required_features 是否有对应指令。

    没有指令探针的特性（wave64/ck_tile/sqtt）**显式记 not_probeable**，
    不糊弄成 True/False —— 静态 .ISA 判不了就是判不了。
    """
    checked, missing, not_probeable = {}, [], []
    for feat in features or []:
        probes = (feature_probes or {}).get(feat)
        if not probes:
            checked[feat] = {"probe": None, "found": None}
            not_probeable.append(feat)
            continue
        hit = [p for p in probes if re.search(p, rows_text, re.I | re.M)]
        checked[feat] = {"probe": list(probes), "found": bool(hit),
                         "matched_probe": hit}
        if not hit:
            missing.append(feat)
    return checked, missing, not_probeable


def check_method(block_text, method_id, doc):
    """在**符号块内**检查一个方法的 require_any 签名。返回逐方法结果 dict。

    这个 dict 就是「落盘物」的核心：
      {method_id, matched, missing, verdict, ...}
    """
    meta = (doc.get("methods") or {})[method_id]
    rows = "\n".join(instruction_rows(block_text))
    patterns = list(meta.get("isa_patterns") or [])
    require_any = bool(meta.get("require_any", True))
    found = [p for p in patterns if re.search(p, rows, re.I | re.M)]
    missing = [p for p in patterns if p not in found]
    na = list(meta.get("not_applicable") or [])
    na_ids = [x.get("id") if isinstance(x, dict) else str(x) for x in na]
    feats_checked, feats_missing, feats_not_probeable = _feature_probe_check(
        rows, meta.get("required_features"), doc.get("feature_probes") or {})

    if not patterns:
        # 空 pattern ≠ pass：静态反汇编对这类方法无能无力（例：launch 配置、wave64）。
        verdict = "not_applicable"
        reason = ("isa_patterns 为空：该方法没有可静态匹配的指令签名，"
                  "ISA 反汇编无法判定（需 PMC/资源用量/时序证据）。")
    elif (bool(found) if require_any else not missing):
        verdict = "effective"
        reason = ("require_any=true：至少一条指令签名在**本符号块**内出现"
                  if require_any else "require_any=false：全部指令签名都出现")
    else:
        verdict = "implementation_failed"
        reason = ("方法有 %d 条可匹配签名，但**本符号块内 0 命中**："
                  "声称的优化没有以对应指令出现在这份产物里" % len(patterns))
        if feats_missing:
            reason += "；且 required_features 里 %s 的指令也没有出现" % \
                      ", ".join(feats_missing)

    return {
        "method_id": method_id,
        "description": meta.get("description") or meta.get("name") or method_id,
        "axis": meta.get("axis"),
        "require_any": require_any,
        "patterns_checked": patterns,
        "patterns_found": found,
        "patterns_missing": missing,
        # 落盘契约用这两个名字（与 sass_check 的 patterns_* 同时给，方便两边消费）
        "matched": found,
        "missing": missing,
        "is_applicable": verdict != "not_applicable",
        "not_applicable": na,
        "not_applicable_ids": na_ids,
        "required_features": list(meta.get("required_features") or []),
        "features_checked": feats_checked,
        "features_missing": feats_missing,
        "features_not_probeable": feats_not_probeable,
        "verdict": verdict,
        "verdict_reason": reason,
        "trigger_metric": meta.get("trigger_metric"),
        "evidence_scope": meta.get("evidence_scope"),
        "note": meta.get("note"),
    }


def check_methods(block_text, method_ids, doc):
    return [check_method(block_text, mid, doc) for mid in method_ids]


def summarize_method_verdicts(checks):
    """整体 verdict：任一 implementation_failed → implementation_failed；
    全部 not_applicable → not_applicable；否则 effective。"""
    verdicts = [c.get("verdict") for c in checks]
    if "implementation_failed" in verdicts:
        return "implementation_failed"
    if verdicts and all(v == "not_applicable" for v in verdicts):
        return "not_applicable"
    return "effective"


def method_payload(target, kernel, block_res, checks, notes, sig_doc, sig_path,
                   identity=None, source=None, resources=None):
    """组装落盘 JSON（schema=2）。"""
    tgt = Path(target)
    resources = resources or {}
    return {
        "schema": 2,
        "target": str(tgt),
        "kernel": kernel,
        "symbol_found": True,
        "scope": block_res.get("note"),
        "instruction_count": block_res.get("instruction_count"),
        "start_line": block_res.get("start_line"),
        "end_line": block_res.get("end_line"),
        "isa": {
            "path": notes.get("isa_path"),
            "note": notes.get("note"),
            "sha256": file_sha256(notes.get("isa_path")),
            "instruction_rows": len(instruction_rows(
                Path(notes["isa_path"]).read_text(encoding="utf-8", errors="ignore")
            )) if notes.get("isa_path") else None,
        },
        # 资源用量（来自 AMDHSA kernel descriptor）：与指令签名互补的「代价」证据
        "resources": resources,
        "kernel_resources": resources.get(kernel),
        "artifact": {
            "file": str(tgt) if tgt.is_file() else None,
            "sha256": file_sha256(tgt) if tgt.is_file() else None,
        },
        "source": source or {"file": None, "sha256": None},
        "signatures": {
            "path": str(sig_path),
            "version": sig_doc.get("$version"),
            "source": (sig_doc.get("_provenance") or {}).get("source"),
            "commit": (sig_doc.get("_provenance") or {}).get("commit"),
        },
        "methods": checks,
        "verdict": summarize_method_verdicts(checks),
        "identity": identity,
        "discipline": [
            "只在 --kernel 指定的符号块内匹配；符号匹配不到 → exit 2，不扫整文件。",
            "verdict=effective 只证明对应指令出现在本符号块内，不证明性能收益（定级靠 PMC + A/B）。",
            "verdict=not_applicable 是『静态 ISA 判不了』，永不等于 pass。",
            "被测物必须绑定身份：源码 sha / 产物 sha 与构建收据不符 → "
            "measured_binary_missing_or_changed（exit 2）。",
        ],
    }


def show_methods(payload):
    """人读输出。**把纪律写进输出**，防止把 effective 读成「变快了」。"""
    print("ISA 方法签名检查（--kernel 符号作用域）")
    print("=" * 72)
    print("符号    %s" % payload["kernel"])
    print("来源    %s（%s）" % (payload["isa"].get("path"), payload["isa"].get("note")))
    print("范围    %s" % payload["scope"])
    print("规模    %d 条指令" % payload["instruction_count"])
    print("被测物  %s  sha256=%s" % (payload["artifact"].get("file"),
                                    (payload["artifact"].get("sha256") or "-")[:16]))
    print("签名表  %s（%s）" % (payload["signatures"].get("path"),
                              payload["signatures"].get("version")))
    res = payload.get("kernel_resources") or {}
    if res:
        print("资源    %s" % "  ".join("%s=%s" % (k, v) for k, v in res.items()))
    print()
    for c in payload["methods"]:
        print("[%s] %s" % (c["verdict"], c["method_id"]))
        print("    %s" % c["description"])
        print("    require_any=%s  签名 %d 条 → matched %d / missing %d"
              % (c["require_any"], len(c["patterns_checked"]),
                 len(c["matched"]), len(c["missing"])))
        if c["matched"]:
            print("    命中  %s" % ", ".join(c["matched"]))
        if c["missing"]:
            print("    未中  %s" % ", ".join(c["missing"]))
        if c.get("features_checked"):
            parts = ["%s=%s" % (k, "✓" if v.get("found") else
                                ("?" if v.get("found") is None else "✗"))
                     for k, v in c["features_checked"].items()]
            print("    特性  %s" % "  ".join(parts))
        if c.get("not_applicable_ids"):
            print("    不适用场景  %s" % ", ".join(c["not_applicable_ids"]))
        print("    理由  %s" % c["verdict_reason"])
        print()
    print("总判定  %s" % payload["verdict"])
    if payload.get("identity"):
        ident = payload["identity"]
        print("身份    source=%s  artifact=%s  isa=%s"
              % ((ident.get("source_sha256") or "-")[:16],
                 (ident.get("artifact_sha256") or "-")[:16],
                 (ident.get("isa_source_sha256") or "-")[:16]))
    print("\n纪律：effective 只证明指令出现在本符号块内，**不证明变快了**；")
    print("      方法是否有效 → PMC 定级 + A/B 裁决。not_applicable 永不等于 pass。")


# --------------------------------------------------------- 测量物身份绑定
#
# 对齐 hygon sass_check.py:291-301 / experiment-artifacts.md:11-24：
# 一次测量（bench 收据）绑定 {源码 sha, 产物 sha}；ISA 分析只接受**那次构建的产物**。
# 「目录里旁边有个同名 .so」不是证据 —— 它可能是旧构建/别人的构建/改过源码没重编。
#
# 我们的失败理由码统一为 IDENTITY_FAIL = measured_binary_missing_or_changed。


class IdentityError(Exception):
    """身份不符/缺失。调用方必须 exit 2，**不许降级成「扫整文件」或放行**。"""


def _load_receipt(receipt_path):
    p = Path(receipt_path)
    if not p.is_file():
        raise IdentityError("%s: 构建收据不存在：%s" % (IDENTITY_FAIL, p))
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise IdentityError("%s: 构建收据读不动：%s（%s）"
                            % (IDENTITY_FAIL, p, exc))
    if not isinstance(data, dict):
        raise IdentityError("%s: 构建收据不是 JSON 对象：%s" % (IDENTITY_FAIL, p))
    return data


_SOURCE_SUFFIXES = (".hip", ".cpp", ".cc", ".cxx", ".c", ".py", ".cu")
_ARTIFACT_SUFFIXES = (".so", ".hsaco", ".co", ".out", ".fatbin", ".o")


def verify_identity(target, *, src=None, expect_src_sha=None,
                    expect_artifact_sha=None, receipt=None):
    """核对「源码 sha / 产物 sha 是不是收据里那份」。不符 → 抛 IdentityError。

    返回 identity 记录（含 source/artifact/isa 三个来源与 sha）。
    **fail-closed**：没有任何期望 sha 就拒绝「验」——否则等于没验。
    """
    rec = _load_receipt(receipt) if receipt else {}
    tgt = Path(target) if target else None
    src_path = Path(src) if src else None
    artifact_path = None

    if tgt is not None:
        if tgt.suffix in _ARTIFACT_SUFFIXES:
            artifact_path = tgt
        elif tgt.suffix in _SOURCE_SUFFIXES:
            src_path = src_path or tgt
    if src_path is None and rec.get("source"):
        src_path = Path(rec["source"])
    if artifact_path is None and rec.get("artifact"):
        artifact_path = Path(rec["artifact"])

    exp_src = expect_src_sha or rec.get("source_sha256")
    exp_art = expect_artifact_sha or rec.get("artifact_sha256")
    if not exp_src and not exp_art:
        raise IdentityError(
            "用法错误：--verify-identity 需要 --expect-src-sha / "
            "--expect-artifact-sha 或 --receipt，否则等于没验（fail-closed）")

    actual_src = file_sha256(src_path) if src_path else None
    actual_art = file_sha256(artifact_path) if artifact_path else None
    problems = []

    if exp_src:
        if actual_src is None:
            problems.append("源码缺失/读不到：%s（改过源码没重编时也可能落这里）"
                            % src_path)
        elif actual_src != str(exp_src):
            problems.append(
                "源码 sha 不符：期望 %s… 实际 %s…（源码改了但没重编？）"
                % (str(exp_src)[:12], actual_src[:12]))
    if exp_art:
        if actual_art is None:
            problems.append("被测产物缺失/读不到：%s（旁边同名 .so 不算证据）"
                            % artifact_path)
        elif actual_art != str(exp_art):
            problems.append(
                "产物 sha 不符：期望 %s… 实际 %s…（被测物不是收据里那个构建产物；"
                "旁边同名 .so 不算证据）"
                % (str(exp_art)[:12], actual_art[:12]))
    # 收据点名了产物：被测物必须就是它，不能拿同目录另一个同名文件顶替
    if rec.get("artifact") and artifact_path is not None:
        try:
            same = Path(rec["artifact"]).resolve() == Path(artifact_path).resolve()
        except OSError:
            same = False
        if not same:
            problems.append("被测产物不是收据里的产物：收据 %s vs 被测 %s"
                            "（旁边同名 .so 不算证据）"
                            % (rec.get("artifact"), artifact_path))

    if problems:
        raise IdentityError("%s: %s" % (IDENTITY_FAIL, "；".join(problems)))

    return {
        "ok": True,
        "reason": None,
        "source_file": str(src_path) if src_path else None,
        "source_sha256": actual_src,
        "expected_source_sha256": str(exp_src) if exp_src else None,
        "artifact_file": str(artifact_path) if artifact_path else None,
        "artifact_sha256": actual_art,
        "expected_artifact_sha256": str(exp_art) if exp_art else None,
        "receipt": str(receipt) if receipt else None,
        "isa_source_path": None,
        "isa_source_sha256": None,
        "isa_source_note": None,
        "discipline": ("源码/产物 sha 必须与构建收据一致；错一个字节 → exit 2 + "
                       "%s。旁边同名 .so 不是证据。" % IDENTITY_FAIL),
    }


def attach_isa_source(identity, isa_path, isa_note):
    """把「反汇编来源」补进 identity 记录（identity 先判、后反汇编，免得关键错误被掩盖）。"""
    if identity is None:
        return None
    identity["isa_source_path"] = str(isa_path) if isa_path else None
    identity["isa_source_sha256"] = file_sha256(isa_path) if isa_path else None
    identity["isa_source_note"] = isa_note
    return identity


def source_info(target, src):
    """方法检查里附带的源码信息（有就记 sha，没有就 None，**不猜**）。"""
    p = Path(src) if src else None
    if p is None and target and Path(target).suffix in _SOURCE_SUFFIXES:
        p = Path(target)
    if p is None:
        return {"file": None, "sha256": None}
    return {"file": str(p.resolve()) if p.exists() else str(p),
            "sha256": file_sha256(p)}


def write_json(path, payload):
    """落盘 JSON（建父目录）。返回路径。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    return out


def show_symbol_check(kernel, res, claims, notes, as_json=False, out=None,
                      tag=None):
    """符号作用域检查。`out` 给了就**落盘**（下游 isa_state 靠这个文件判完成）。

    2026-12-03 实测缺陷：`--kernel X --expect Y --out Z` 这条路径从来没写过
    Z —— 全文件只有 `--method` 分支与身份校验分支调 `write_json`。
    后果是 cmd 看起来完整（rc=0、JSON 打到 stdout），但产物不落盘，
    上游 `nextstep.isa_state()` 永远判 done=False → ISA 任务死循环。
    **`--out` 是契约，不是装饰**：给了没写 = 静默丢数据。
    """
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
    if tag:
        # `tag` + `counts` 是下游 escalation.load_isa_evidence 的认领键：
        # 没有 tag 的落盘物会被归到 ""，E5 就永远看不到这份证据。
        payload["tag"] = str(tag)
        payload["counts"] = dict(claims or {})
        payload["expect"] = ",".join(str(k) for k in (claims or {})) or None
    if out:
        # 落盘放在打印之前：`--out` + `--json` 同时给时两个出口都要有。
        # 文件里**不**写 `out` 自己（避免自引用；调用方本来就知道路径），
        # 但 stdout 的 payload 带上它，方便人核对"写到哪了"。
        write_json(out, payload)
        payload["out"] = str(out)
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
    assert ra["found"] and rb["found"], (ra.get("reason"), rb.get("reason"))
    ca = check_claims(ra["block"], ["ds_read", "v_mmac", "buffer_load"])
    cb = check_claims(rb["block"], ["ds_read", "v_mmac"])
    assert ca["v_mmac"] > 0 and ca["ds_read"] == 0, ca
    assert cb["ds_read"] > 0 and cb["v_mmac"] == 0, cb
    assert "kernel_b" not in ra["block"], "符号块切分越界"
    print("[ok] 符号作用域：kernel_a 的 ds_read=0 / kernel_b 的 v_mmac=0"
          "（跨符号的指令不会被算进来）")

    missing = symbol_block(fake_isa, "kernel_not_exist")
    assert missing["found"] is False and missing.get("reason"), missing
    print("[ok] 符号匹配不到 → found=False（调用方 exit 2，拒绝扫整文件）")

    # ---- 方法 → ISA 签名判据表（命中 / 未命中 / 空 pattern→not_applicable）
    # 只验**匹配逻辑**：用合成 ISA 文本，不假装验过真机器码（真机器码在 GPU 测试里）。
    sig_doc, sig_path = load_signatures()
    hit = check_method(ra["block"], "compute.mmac_tensor_core", sig_doc)
    assert hit["verdict"] == "effective" and hit["matched"], hit
    miss = check_method(rb["block"], "compute.mmac_tensor_core", sig_doc)
    assert miss["verdict"] == "implementation_failed" and miss["missing"], miss
    na = check_method(rb["block"], "compute.launch_config_wave64", sig_doc)
    assert na["verdict"] == "not_applicable", na
    assert na["is_applicable"] is False
    assert na["matched"] == [] and na["missing"] == [], na
    # not_applicable 永不等于 pass：全是空 pattern 时整体判定不能抬成 effective
    only_na = check_methods(rb["block"], ["compute.launch_config_wave64"], sig_doc)
    assert summarize_method_verdicts(only_na) == "not_applicable"
    # 符号作用域对签名同样生效：kernel_b 块里不能命中 kernel_a 的 v_mmac
    in_b = check_method(rb["block"], "compute.mmac_tensor_core", sig_doc)
    assert in_b["verdict"] == "implementation_failed", in_b
    print("[ok] 方法签名：命中→effective / 未命中→implementation_failed / "
          "空 pattern→not_applicable（≠ pass）")

    # ---- 资源用量（AMDHSA kernel descriptor：LDS 字节 / VGPR / SGPR）
    res_meta = parse_kernel_resources("""
.amdhsa_kernel kernel_a
	.amdhsa_group_segment_fixed_size 32768
	.amdhsa_next_free_vgpr 96
	.amdhsa_next_free_sgpr 32
.end_amdhsa_kernel
.amdhsa_kernel kernel_b
	.amdhsa_group_segment_fixed_size 0
	.amdhsa_next_free_vgpr 8
.end_amdhsa_kernel
""")
    assert res_meta["kernel_a"]["lds_bytes"] == 32768, res_meta
    assert res_meta["kernel_a"]["vgpr"] == 96
    assert res_meta["kernel_b"]["lds_bytes"] == 0
    print("[ok] 资源用量：从 .ISA 的 AMDHSA descriptor 读出每 kernel 的 "
          "LDS 字节 / VGPR / SGPR")

    # ---- 身份绑定（CPU-only：真文件 sha，不碰 GPU / dccobjdump）
    with tempfile.TemporaryDirectory() as td:
        art = Path(td) / "fake.so"
        src = Path(td) / "fake.hip"
        art.write_bytes(b"\x7fELF-fake-build")
        src.write_text("__global__ void k(){}\n", encoding="utf-8")
        src_sha = file_sha256(src)
        art_sha = file_sha256(art)
        ident = verify_identity(str(art), src=str(src),
                                expect_src_sha=src_sha,
                                expect_artifact_sha=art_sha)
        assert ident["ok"] and ident["artifact_sha256"] == art_sha, ident
        # 改源码不重编 → 必须报 measured_binary_missing_or_changed
        src.write_text("__global__ void k(){ /* changed */ }\n", encoding="utf-8")
        try:
            verify_identity(str(art), src=str(src), expect_src_sha=src_sha,
                            expect_artifact_sha=art_sha)
        except IdentityError as exc:
            assert IDENTITY_FAIL in str(exc), exc
        else:
            raise AssertionError("源码改了没重编，身份校验却放行了")
        # 没有期望 sha → fail-closed，拒绝「假验」
        try:
            verify_identity(str(art), src=str(src))
        except IdentityError as exc:
            assert "fail-closed" in str(exc) or "等于没验" in str(exc), exc
        else:
            raise AssertionError("没有任何期望 sha 也放行了 —— 等于没验")
    print("[ok] 身份绑定：源码/产物 sha 不符 → %s；无期望 sha → fail-closed"
          % IDENTITY_FAIL)

    print("\nselftest PASS（12 项）")
    return 0


def _split_methods(values):
    ids = []
    for chunk in values or []:
        for x in str(chunk).split(","):
            x = x.strip()
            if x:
                ids.append(x)
    return ids


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="ISA 诊断：反汇编 + 结构化筛查 + 符号作用域 + 方法签名 + 身份绑定")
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
    # 证据归属（2026-12-04）：`runs/isa/` 的消费方（escalation.load_isa_evidence）
    # 按 `tag` 把证据认领到候选/变体；没有这一字段，落盘物只落到空 key，
    # E5「SASS 未验证」会**永远**成立 —— 证据写了却没人能认领。
    ap.add_argument("--tag", default=None,
                    help="把这份证据归属到候选 id / 变体名（写进落盘 JSON 的 tag）")
    # 方法 → ISA 签名表
    ap.add_argument("--method", action="append", default=None, metavar="ID[,ID...]",
                    help="方法 id（可逗号分隔/多次给；all=全部）；必须配 --kernel。"
                         "结果含 {matched, missing, verdict}")
    ap.add_argument("--signatures", default=None,
                    help="签名表路径（默认 Plugins/ops/references/isa_signatures/"
                         "dcu_isa_signatures.json）")
    ap.add_argument("--out", default=None,
                    help="把结果 JSON 落盘到该路径（自动建父目录）")
    # 测量物身份绑定
    ap.add_argument("--src", default=None, help="被测源码路径（身份绑定用）")
    ap.add_argument("--receipt", default=None,
                    help="构建收据 JSON：{source, source_sha256, artifact, artifact_sha256}")
    ap.add_argument("--verify-identity", action="store_true",
                    help="校验源码 sha / 产物 sha 是否与收据一致；不符 exit 2 + "
                         "measured_binary_missing_or_changed")
    ap.add_argument("--expect-src-sha", default=None)
    ap.add_argument("--expect-artifact-sha", default=None)
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()

    # ---------------- 断链修复（旧版这里静默忽略 claims，传了也等于没传）
    if a.expect and not a.kernel:
        ap.error("--expect 必须配 --kernel <sym>：旧版会静默整文件分析、claims 被忽略。"
                 "先用 --list-symbols 找真实符号名。")
    if a.method and not a.kernel:
        ap.error("--method 必须配 --kernel <sym>：签名只在你声称的符号块内匹配，"
                 "不许整文件扫描（否则别的 kernel 的指令会算到你头上）。")
    if a.verify_identity and not a.target:
        ap.error("--verify-identity 需要 target（被测产物 .so/.co 或源码）")
    if not a.target:
        ap.error("给一个 .co / .so / .hip，或 --selftest")

    # ---------------- 签名表（只有 --method 才需要；未知 id 一律 exit 2）
    sig_doc = sig_path = None
    method_ids = []
    if a.method:
        try:
            sig_doc, sig_path = load_signatures(a.signatures)
        except (OSError, ValueError) as exc:
            print("ERROR: %s" % exc, file=sys.stderr)
            return 2
        method_ids = _split_methods(a.method)
        valid = list_method_ids(sig_doc)
        if "all" in method_ids:
            method_ids = valid
        unknown = [x for x in method_ids if x not in valid]
        if unknown:
            print("ERROR: 未知 method id：%s" % ", ".join(unknown), file=sys.stderr)
            print("有效 method id（%d 个）：" % len(valid), file=sys.stderr)
            for x in valid:
                print("  %s" % x, file=sys.stderr)
            return 2
        if not method_ids:
            print("ERROR: --method 为空", file=sys.stderr)
            return 2

    # ---------------- 身份先判：否则「改源码不重编」可能被反汇编失败/成功掩盖
    identity = None
    if a.verify_identity:
        try:
            identity = verify_identity(
                a.target, src=a.src, expect_src_sha=a.expect_src_sha,
                expect_artifact_sha=a.expect_artifact_sha, receipt=a.receipt)
        except IdentityError as exc:
            print("ERROR: %s" % exc, file=sys.stderr)
            return 2

    # ---------------- 反汇编
    notes = {}
    is_source_target = str(a.target).endswith((".hip", ".cpp", ".c"))
    if a.build or is_source_target:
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
    attach_isa_source(identity, path, note)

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

    # ---------------- 纯身份校验模式
    if identity is not None and not (a.method or a.kernel):
        payload = {
            "schema": 2,
            "target": str(a.target),
            "verdict": "identity_ok",
            "identity": identity,
            "isa": {"path": str(path), "note": note,
                    "sha256": file_sha256(path)},
            "discipline": ["源码/产物 sha 与构建收据一致才允许把这次 ISA 分析"
                           "当作「量过的那份产物」的证据；旁边同名 .so 不算证据。"],
        }
        if a.out:
            write_json(a.out, payload)
        if a.json:
            print(json.dumps(payload, ensure_ascii=False, indent=1))
        else:
            print("测量物身份绑定")
            print("=" * 72)
            print("源码    %s  sha256=%s" % (identity["source_file"],
                                            identity["source_sha256"]))
            print("产物    %s  sha256=%s" % (identity["artifact_file"],
                                            identity["artifact_sha256"]))
            print("反汇编  %s  sha256=%s（%s）" % (identity["isa_source_path"],
                                                 identity["isa_source_sha256"],
                                                 identity["isa_source_note"]))
            print("\n结论    源码/产物 sha 与构建收据一致（identity_ok）")
            print("纪律    " + identity["discipline"])
        return 0

    # ---------------- 符号作用域
    if a.kernel:
        res = symbol_block(text, a.kernel)
        if not res.get("found"):
            # **纪律**：符号匹配不到 → 拒绝扫整文件。exit 2，并给出真实符号名。
            print("ERROR: %s" % res.get("reason"), file=sys.stderr)
            if res.get("symbols"):
                print("可用符号（前 20 个）：", file=sys.stderr)
                for s in res["symbols"][:20]:
                    print("  %s" % s, file=sys.stderr)
            print("**不扫整文件**：整文件计数会把别的 kernel 的指令算到 %r 头上。"
                  % a.kernel, file=sys.stderr)
            return 2
        if a.method:
            checks = check_methods(res["block"], method_ids, sig_doc)
            payload = method_payload(
                a.target, a.kernel, res, checks, notes, sig_doc, sig_path,
                identity=identity, source=source_info(a.target, a.src),
                resources=parse_kernel_resources(text))
            if a.expect:
                payload["claims"] = check_claims(
                    res["block"], [x.strip() for x in a.expect.split(",") if x.strip()])
            if a.out:
                write_json(a.out, payload)
            if a.json:
                print(json.dumps(payload, ensure_ascii=False, indent=1))
            else:
                show_methods(payload)
            return 0 if payload["verdict"] != "implementation_failed" else 1
        expects = [x.strip() for x in a.expect.split(",") if x.strip()]
        claims = check_claims(res["block"], expects)
        rc = show_symbol_check(a.kernel, res, claims, notes, a.json, a.out,
                               tag=a.tag)
        return rc

    # ---------------- 无符号作用域的普通诊断（旧行为，保留）
    res = analyze(text)
    hits, ok = screen(res)
    notes["positives"] = ok
    show(res, hits, notes, a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
