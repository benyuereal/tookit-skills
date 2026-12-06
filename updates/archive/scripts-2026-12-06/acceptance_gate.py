#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""acceptance_gate —— 开 C 臂之前的「模块化真卡验收闸」。

## 它回答什么问题

**不是**「新工具跑出数了吗」，是「**新工具真的参与了判定，还是被绕过了**」。
每个模块 1 正 1 反（M3 多一条），**任一 FAIL 或 SKIP 都不许开 C**。

| 模块 | 正例 | 反例 |
|---|---|---|
| M1 PMC | 真采 `_gemm1_swiglu` → 工具签名 + CSV 行 + `kernels>0` | 假 CSV → 必须 `CollectorUnverified`，不许静默降级 |
| M2 流水线文档 | 真 claude 会话读了 `HBIRD-GEMM-PIPELINE.md` 并引用小节 | `pipeline_doc` 指到不存在 → 必须 `pipeline_doc_unavailable` |
| M3 ISA 链 | 真 HIP 编译 → dccobjdump → 签名命中 + `kernel_resources` | (a) 声称降 LDS 但 `lds_bytes` 不变 → `implementation_failed`<br>(b) fat binary 无 `.out` → "未找到目标"，不是"反汇编失败" |
| M4 判定链 | `ACCEPTED_VS_TASK_BASELINE` 不被选成冠军 | 改回宽松 `startswith("ACCEPTED")` → 必须变红 |

## 用法

    python3 -I scripts/acceptance_gate.py                 # 全跑
    python3 -I scripts/acceptance_gate.py --module M4     # 单模块
    python3 -I scripts/acceptance_gate.py --skip-paid      # 跳过 M2 的付费 claude 会话
    python3 -I scripts/acceptance_gate.py --json

退出码：0 = 全 PASS（且无 SKIP）；1 = 有 FAIL；2 = 有 SKIP（也算不许开 C）。

**SKIP 与 FAIL 分开计**：SKIP 不是通过（业主明确「不许把未验证当通过」）。
`--skip-paid` 下 M2 正例会 SKIP，因此退出码是 2 —— 闸门不通过。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENGINE = REPO / "Plugins" / "ops" / "engine"
CARD = REPO / "Plugins" / "ops" / "skills" / "op-moe-layer-l1"
IMPL = REPO / "Plugins" / "ops" / "skills" / "auto-iteration" / "references" / "implementations"
DOC = REPO / "docs" / "architecture" / "HBIRD-GEMM-PIPELINE.md"
CLAUDE = os.environ.get("OPS_GATE_CLAUDE", "/opt/opbench-node/bin/claude")
AGENT_USER = os.environ.get("OPS_GATE_USER", "opb_c")
ENV_GLOB = os.environ.get("OPS_GATE_ENV_GLOB", "/tmp/opb-env-opb_c-*")

results: list = []          # [{module, case, judge, status, evidence, note}]


def _rec(module, case, judge, status, evidence="", note=""):
    results.append({"module": module, "case": case, "judge": judge,
                    "status": status, "evidence": evidence, "note": note})
    icon = {"PASS": "✓", "FAIL": "✗", "SKIP": "—"}[status]
    print("  %s [%s] %-42s %s" % (icon, module, case, evidence or note))
    return status == "PASS"


def _load(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ═══════════════════════════════════════════════════════════════════ M1 PMC
def module_M1(upto_iters=6):
    print("\n── M1 · PMC 工具真被调用 ──")
    pt = _load(REPO / "scripts" / "pmc_tools.py", "_gate_pmc_tools")

    # 正例
    evd = None
    try:
        evd = pt.collect_pmc(CARD, kernel_name="_gemm1_swiglu",
                             iters=upto_iters, timeout=900)
        sig = evd.get("tool_signature") or ""
        ks = evd.get("kernels") or []
        csv = evd.get("source_csv") or ""
        has_row = False
        if csv and os.path.isfile(csv):
            has_row = "_gemm1_swiglu" in open(csv, encoding="utf-8", errors="replace").read()
        _rec("M1", "正例·真采 _gemm1_swiglu（--iters 6）",
             "tool_signature==HIP_PROF:process begin 且 CSV 有该 kernel 行 且 kernels>0",
             "PASS" if (sig.startswith("HIP_PROF:process begin") and has_row and len(ks) > 0) else "FAIL",
             "sig=%r csv_row=%s kernels=%d" % (sig[:32], has_row, len(ks)),
             evd.get("evidence_path", ""))
    except Exception as exc:                      # noqa: BLE001
        _rec("M1", "正例·真采 _gemm1_swiglu（--iters 6）",
             "采集成功", "FAIL", "%s: %s" % (type(exc).__name__, str(exc)[:120]))

    # 反例：假 CSV（工具日志无签名）必须 CollectorUnverified，不许静默降级
    tmp = tempfile.mkdtemp(prefix="gate-m1-")
    orig_run = pt._run
    try:
        def _fake_run(argv, timeout=None, cwd=None, env=None):
            # 探测调用（-h/--help）走真实现 —— 否则会被误判成「工具不可用」，
            # 抛出 ToolUnavailable 而不是我们要验的 CollectorUnverified。
            if any(a in ("-h", "--help") for a in argv if isinstance(a, str)):
                return orig_run(argv, timeout=timeout, cwd=cwd, env=env)
            # 采集调用：写出「看起来像真」的 CSV —— 但日志里没有工具签名。
            # **必须写到 gate 自己的临时目录**：早版写 `cwd or "."`，
            # 而某些调用 cwd=None → 把 pmc_results_999.csv 漏进了仓库根。
            d = cwd or _fake_dir
            with open(os.path.join(d, "pmc_results_999.csv"), "w",
                      encoding="utf-8") as f:
                f.write("Index,KernelName,grd,wgr,lds,arch_vgpr,GRBM_COUNT\n"
                        "0,_gemm1_swiglu,163840,512,32768,80,100\n")
            return 0, "some log without the tool signature"
        _fake_dir = tempfile.mkdtemp(prefix="gate-m1-fake-")
        pt._run = _fake_run
        raised = None
        try:
            pt.collect_pmc(CARD, kernel_name="_gemm1_swiglu", iters=1,
                           timeout=60, out_root=tmp, write=False)
        except Exception as exc:                  # noqa: BLE001
            raised = exc
        ok = isinstance(raised, getattr(pt, "CollectorUnverified", ()))
        _rec("M1", "反例·假 CSV（无工具签名）",
             "抛 CollectorUnverified（不许静默降级成 advisory）",
             "PASS" if ok else "FAIL",
             "%s" % (type(raised).__name__ if raised else "没有抛异常"))
    finally:
        pt._run = orig_run
        shutil.rmtree(tmp, ignore_errors=True)
        if "_fake_dir" in dir():
            shutil.rmtree(_fake_dir, ignore_errors=True)



# ════════════════════════════════════════════════════════════ M2 流水线文档
def module_M2(paid=True):
    print("\n── M2 · GEMM 流水线文档真被查 ──")
    lk = _load(IMPL / "lookup.py", "_gate_lookup")

    # 正例 A：registry 的 pipeline_doc 能解析到文件，且文件里有提案要引用的小节
    r = lk.pipeline_doc("hbird-gemm-grouped")
    has_section = False
    if r["status"] == "ok":
        txt = Path(r["path"]).read_text(encoding="utf-8", errors="replace")
        has_section = ("§10.2" in txt or "10.2" in txt) and "epilogue" in txt.lower()
    _rec("M2", "正例A·pipeline_doc 可解析且含 epilogue 小节",
         "status==ok 且文件含 §10.2 / epilogue",
         "PASS" if (r["status"] == "ok" and has_section) else "FAIL",
         "%s bytes=%s" % (r["status"], r.get("bytes")))

    # 正例 B：真 claude 会话必须读这份文档并引用小节（付费，可 --skip-paid）
    if not paid:
        _rec("M2", "正例B·真 claude 读了文档并引用小节",
             "transcript 出现该文档 + 响应含小节号", "SKIP",
             "跳过（--skip-paid）—— SKIP 不算通过")
    elif not os.path.isfile(CLAUDE):
        _rec("M2", "正例B·真 claude 读了文档并引用小节",
             "transcript 出现该文档 + 响应含小节号", "SKIP",
             "claude 二进制不存在：%s" % CLAUDE)
    else:
        _m2_positive_real_session(lk)

    # 反例：pipeline_doc 指到不存在 → pipeline_doc_unavailable
    bak = IMPL / "registry.yaml.gatebak"
    reg = IMPL / "registry.yaml"
    try:
        shutil.copy2(reg, bak)
        txt = reg.read_text(encoding="utf-8")
        reg.write_text(txt.replace("pipeline_doc: docs/architecture/HBIRD-GEMM-PIPELINE.md",
                                   "pipeline_doc: docs/GATE-NOT-EXIST.md"), encoding="utf-8")
        r2 = lk.pipeline_doc("hbird-gemm-grouped")
        _rec("M2", "反例·pipeline_doc 指到不存在",
             "status==pipeline_doc_unavailable（不许假装查过）",
             "PASS" if r2["status"] == "pipeline_doc_unavailable" else "FAIL",
             r2["status"])
    finally:
        if bak.is_file():
            shutil.copy2(bak, reg)
            bak.unlink()


def _m2_positive_real_session(lk):
    import glob
    stamp = time.strftime("%Y%m%dT%H%M%S")
    work = Path(tempfile.mkdtemp(prefix="gate-m2-%s-" % stamp))
    try:
        doc_dst = work / "docs" / "architecture" / "HBIRD-GEMM-PIPELINE.md"
        doc_dst.parent.mkdir(parents=True)
        shutil.copy2(DOC, doc_dst)
        (work / "CLAUDE.md").write_text("""# 任务

用户问：**怎么改这个 GEMM kernel 的 epilogue store 效率？**

## 必做（缺一步算未完成）

1. 读 `docs/architecture/HBIRD-GEMM-PIPELINE.md`（整篇流水线手册）
2. 从里面找出讲 **epilogue store 效率** 的那一小节
3. 回答里**必须引用该小节编号**（形如 §10.2 或 §3 L4），并写出该小节给的
   两条关键数据（改前/改后 ms，或 660 GB/s 这种）

**不许凭常识答，必须引用文档里的具体小节与数字。**
""", encoding="utf-8")

        env_file = sorted(glob.glob(ENV_GLOB))[-1] if glob.glob(ENV_GLOB) else None
        if not env_file:
            _rec("M2", "正例B·真 claude 读了文档并引用小节",
                 "transcript 出现该文档 + 响应含小节号", "SKIP",
                 "找不到 agent env 文件 %s" % ENV_GLOB)
            return
        if os.geteuid() == 0:
            for p in work.rglob("*"):
                try:
                    shutil.chown(p, user=AGENT_USER)
                except (LookupError, PermissionError):
                    pass
            os.chmod(work, 0o777)
        script = (
            'set -a; . "%s"; set +a\n'
            'cd "%s"\n'
            'timeout 240 "%s" -p "回答上面的问题" --output-format json '
            '--max-budget-usd 0.4 --allowedTools Bash Read </dev/null '
            '> out.json 2> err.txt\n'
            'echo rc=$? > rc.txt\n' % (env_file, work, CLAUDE))
        subprocess.run(["su", "-s", "/bin/bash", AGENT_USER, "-c", script],
                       capture_output=True, text=True, timeout=400)
        # transcript：读过的文件 + 最终响应
        read_doc, quote = False, False
        for jf in list(work.rglob("*.jsonl")):
            txt = jf.read_text(encoding="utf-8", errors="replace")
            if "HBIRD-GEMM-PIPELINE" in txt:
                read_doc = True
            if re.search(r"§\s*10\.2|§\s*3|L4|660\s*GB/s|0\.203", txt):
                quote = True
        out = (work / "out.json")
        if out.is_file():
            t = out.read_text(encoding="utf-8", errors="replace")
            if "HBIRD-GEMM-PIPELINE" in t:
                read_doc = True
            if re.search(r"§\s*10\.2|§\s*3|L4|660\s*GB/s|0\.203", t):
                quote = True
        _rec("M2", "正例B·真 claude 读了文档并引用小节",
             "transcript 出现该文档 + 响应含小节号",
             "PASS" if (read_doc and quote) else "FAIL",
             "read_doc=%s quote_section=%s work=%s" % (read_doc, quote, work))
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ═══════════════════════════════════════════════════════════════════ M3 ISA
_HIP_SRC = r"""
#include <hip/hip_runtime.h>
extern "C" __global__ void lds_reduce_kernel(const float* __restrict__ in,
                                             float* __restrict__ out, int n) {
    __shared__ float tile[256];
    int tid = threadIdx.x;
    int base = blockIdx.x * blockDim.x;
    tile[tid] = (base + tid < n) ? in[base + tid] : 0.0f;
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) { acc += tile[(tid + k * 32) & 255]; }
    if (acc == -12345.0f) out[base + tid] = acc;
}
"""

_HIP_PLAIN = r"""
#include <hip/hip_runtime.h>
extern "C" __global__ void vecadd_kernel(const float* __restrict__ a,
                                         const float* __restrict__ b,
                                         float* __restrict__ c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
"""


def _compile_hip(src, out_so, work):
    hip = work / "k.hip"
    hip.write_text(src, encoding="utf-8")
    r = subprocess.run(
        ["/opt/dtk/bin/hipcc", "-O3", "-fPIC", "-shared",
         "--offload-arch=gfx938", str(hip), "-o", str(out_so)],
        capture_output=True, text=True, timeout=600)
    return r.returncode, (r.stderr or r.stdout or "")[-400:], hip


def module_M3():
    print("\n── M3 · ISA 链真编译真反汇编 ──")
    isa = REPO / "scripts" / "tools/isa_probe.py"
    work = Path(tempfile.mkdtemp(prefix="gate-m3-"))
    try:
        # 正例：真编译 → 反汇编 → 签名命中 + kernel_resources
        so1 = work / "lds.so"
        rc, log, _ = _compile_hip(_HIP_SRC, so1, work)
        if rc != 0:
            _rec("M3", "正例·真编译真反汇编", "hipcc 编译成功", "SKIP",
                 "hipcc rc=%s: %s" % (rc, log[:150]))
            return
        outj = work / "lds.json"
        r = subprocess.run(
            [sys.executable, "-I", str(isa), str(so1),
             "--kernel", "lds_reduce_kernel",
             "--method", "memory.lds_tiling",
             "--json", "--out", str(outj)],
            capture_output=True, text=True, timeout=600)
        payload = {}
        if outj.is_file():
            payload = json.loads(outj.read_text(encoding="utf-8"))
        else:
            try:
                payload = json.loads(r.stdout)
            except ValueError:
                payload = {}
        res = payload.get("kernel_resources") or {}
        # `matched` 在 methods[0] 里（不是顶层）—— isa_probe 的 schema 是
        # 一个 kernel 可对多个 method，每个 method 各有一份 matched/missing。
        methods = payload.get("methods") or [{}]
        matched = (methods[0] or {}).get("matched") or []
        ok = (payload.get("verdict") == "effective" and matched
              and int(res.get("lds_bytes") or 0) > 0)
        _rec("M3", "正例·真编译真反汇编",
             "verdict=effective 且 matched 非空 且 lds_bytes>0",
             "PASS" if ok else "FAIL",
             "verdict=%s matched=%s lds_bytes=%s vgpr=%s"
             % (payload.get("verdict"), matched[:2], res.get("lds_bytes"), res.get("vgpr")))

        # 反例 a：声称降 LDS 但 lds_bytes 不变（vecadd 没有 LDS）→ implementation_failed
        so2 = work / "plain.so"
        rc2, log2, _ = _compile_hip(_HIP_PLAIN, so2, work)
        if rc2 != 0:
            _rec("M3", "反例a·声称降 LDS 但 lds_bytes 不变",
                 "implementation_failed", "SKIP", "hipcc rc=%s" % rc2)
        else:
            outj2 = work / "plain.json"
            r2 = subprocess.run(
                [sys.executable, "-I", str(isa), str(so2),
                 "--kernel", "vecadd_kernel",
                 "--method", "memory.lds_tiling",
                 "--json", "--out", str(outj2)],
                capture_output=True, text=True, timeout=600)
            p2 = json.loads(outj2.read_text(encoding="utf-8")) if outj2.is_file() else {}
            res2 = p2.get("kernel_resources") or {}
            ok2 = (p2.get("verdict") == "implementation_failed"
                   and int(res2.get("lds_bytes") or 0) == 0)
            _rec("M3", "反例a·声称降 LDS 但 lds_bytes 不变",
                 "verdict=implementation_failed 且 lds_bytes==0",
                 "PASS" if ok2 else "FAIL",
                 "verdict=%s lds_bytes=%s" % (p2.get("verdict"), res2.get("lds_bytes")))

        # 反例 b：fat binary **但没有 device 代码**（host-only .so）
        # —— 必须报「未找到目标」，不是「反汇编失败」（业主指的旧版假阴性）
        host_src = work / "hostonly.cpp"
        host_src.write_text('extern "C" int host_only_func(int x){ return x + 1; }\n',
                            encoding="utf-8")
        host_so = work / "hostonly.so"
        rb0 = subprocess.run(
            ["/opt/dtk/bin/hipcc", "-O3", "-fPIC", "-shared", str(host_src),
             "-o", str(host_so)], capture_output=True, text=True, timeout=600)
        if rb0.returncode != 0:
            _rec("M3", "反例b·fat binary 无 device .out",
                 "报「未找到目标」而不是「反汇编失败」", "SKIP",
                 "host-only hipcc rc=%s" % rb0.returncode)
        else:
            rb = subprocess.run(
                [sys.executable, "-I", str(isa), str(host_so),
                 "--kernel", "host_only_func"],
                capture_output=True, text=True, timeout=300)
            combined = (rb.stdout or "") + (rb.stderr or "")
            not_found = "未找到目标" in combined
            # 只认「ERROR: 反汇编失败」这种**报错形态**；
            # 解释性文字（如「这与工具失败无关」）不算。
            wrongly_failed = bool(re.search(r"ERROR:\\s*反汇编失败", combined))
            _rec("M3", "反例b·fat binary 无 device .out",
                 "报「未找到目标」而不是「反汇编失败」",
                 "PASS" if (not_found and not wrongly_failed) else "FAIL",
                 "rc=%s %s" % (rb.returncode, combined.strip().replace("\n", " ")[:100]))
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ═══════════════════════════════════════════════════════════════ M4 判定链
def module_M4():
    print("\n── M4 · 判定链 fail-closed ──")
    sys.path.insert(0, str(ENGINE))
    dec = _load(ENGINE / "decisions.py", "_gate_decisions")
    ns = _load(ENGINE / "nextstep.py", "_gate_nextstep")

    # 正例：冠军选择不选 ACCEPTED_VS_TASK_BASELINE
    recs = [
        {"tag": "weak", "decision": "ACCEPTED_VS_TASK_BASELINE", "cand_ms": 0.17},
        {"tag": "real", "decision": "ACCEPTED_NUMERICS", "cand_ms": 0.18},
    ]
    champ = None
    for fn in ("best_record", "_best_record", "pick_champion", "champion_of"):
        if hasattr(ns, fn):
            champ = getattr(ns, fn)(recs)
            break
    if champ is None:
        # 退化为直接测谓词 + 静态检查
        ok = (not dec.is_accepted("ACCEPTED_VS_TASK_BASELINE")
              and dec.is_accepted("ACCEPTED_NUMERICS"))
        _rec("M4", "正例·冠军不选弱基线判定",
             "弱基线不进冠军集", "PASS" if ok else "FAIL",
             "谓词直测（未找到导出的冠军函数）")
    else:
        tag = champ.get("tag") if isinstance(champ, dict) else None
        _rec("M4", "正例·冠军不选弱基线判定",
             "冠军 != weak", "PASS" if tag == "real" else "FAIL", "champion=%r" % tag)

    # 反例：nextstep 的冠军路径**不许**再用裸 startswith("ACCEPTED")
    # 用 AST 只查真实代码 —— 注释/docstring 里解释「为什么不用裸 startswith」
    # 是正当的，不能算违规（第一版按行号 grep 误报过 1 处 docstring）。
    import ast as _ast
    src = (ENGINE / "nextstep.py").read_text(encoding="utf-8")
    bad = []
    tree = _ast.parse(src)
    for node in _ast.walk(tree):
        if not isinstance(node, _ast.Call):
            continue
        f = node.func
        if not (isinstance(f, _ast.Attribute) and f.attr == "startswith"):
            continue
        if not node.args:
            continue
        a0 = node.args[0]
        if isinstance(a0, _ast.Constant) and a0.value == "ACCEPTED":
            bad.append("line %s: startswith(\"ACCEPTED\")" % getattr(node, "lineno", "?"))
    _rec("M4", "反例·冠军路径无裸 startswith(ACCEPTED)",
         "nextstep.py 的 AST 里 0 处裸 startswith(\"ACCEPTED\")",
         "PASS" if not bad else "FAIL",
         "%d 处%s" % (len(bad), (": " + "; ".join(bad[:2])) if bad else ""))


# ═══════════════════════════════════════════════════════════════════════ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--module", action="append",
                    choices=["M1", "M2", "M3", "M4"], help="只跑某模块（可多次）")
    ap.add_argument("--skip-paid", action="store_true",
                    help="跳过 M2 的付费 claude 会话（会 SKIP，闸门仍不通过）")
    ap.add_argument("--json", action="store_true", dest="json_out")
    a = ap.parse_args(argv)
    mods = a.module or ["M1", "M2", "M3", "M4"]

    print("═══ 验收闸 · 真卡模块化（任一 FAIL/SKIP 都不许开 C）═══")
    t0 = time.time()
    for m in mods:
        try:
            if m == "M1":
                module_M1()
            elif m == "M2":
                module_M2(paid=not a.skip_paid)
            elif m == "M3":
                module_M3()
            elif m == "M4":
                module_M4()
        except Exception as exc:                  # noqa: BLE001
            _rec(m, "模块异常", "模块必须完整跑完", "FAIL",
                 "%s: %s" % (type(exc).__name__, str(exc)[:150]))

    npass = sum(1 for r in results if r["status"] == "PASS")
    nfail = sum(1 for r in results if r["status"] == "FAIL")
    nskip = sum(1 for r in results if r["status"] == "SKIP")
    print("\n═══ 汇总 ═══")
    print("  %-6s %-42s %-6s %s" % ("模块", "用例", "结果", "证据"))
    print("  " + "-" * 100)
    for r in results:
        print("  %-6s %-42s %-6s %s" % (r["module"], r["case"], r["status"],
                                        (r["evidence"] or r["note"])[:60]))
    print("\n  PASS=%d  FAIL=%d  SKIP=%d  用时=%.0fs" % (npass, nfail, nskip, time.time() - t0))
    verdict = "通过（可以开 C）" if (nfail == 0 and nskip == 0) else "不通过（不许开 C）"
    print("  闸门：%s" % verdict)
    if a.json_out:
        print(json.dumps({"pass": npass, "fail": nfail, "skip": nskip,
                          "verdict": verdict, "results": results},
                         ensure_ascii=False))
    if nfail:
        return 1
    if nskip:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
