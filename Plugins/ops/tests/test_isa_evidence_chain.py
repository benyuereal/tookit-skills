#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ISA 证据链：真 HIP 编译 → 真 dccobjdump 反汇编 → 方法签名匹配 → 测量物身份绑定。

业主的原话：「不知道『我认为的优化』进没进指令，isa 这些我们需要看到这个
**确实走 ISA 了**」。

所以本文件的 1–4 条**不许 mock**：
    · 真的写一个 .hip 到 /tmp 临时目录
    · 真的用 hipcc 编成 .so（rc=0、ELF magic、非空）
    · 真的用 dccobjdump 反汇编（拿到 `.type <sym>,@function` + 真指令行）
    · 真的拿签名表去匹配（命中的 pattern 必须能在真指令行里重新找到）
另编译一个**不含**目标指令的 kernel，断言 verdict=implementation_failed
（否则「匹配器永远返回 matched」这类假绿就无法被发现）。

5–6 是断链修复：
    · `--expect` 不带 `--kernel` → exit 2（旧版**静默**整文件分析，claims 被忽略）
    · `--kernel` 只分析该符号块（同一份 .so 里另一个 kernel 的 ds_read 不许算进来）

7–8 是测量物身份绑定（对齐 hygon `sass_check.py:291-301`）：
    · 改源码不重编 → `--verify-identity` 必须报 measured_binary_missing_or_changed + exit 2
    · 源码/产物一致 → 通过，且 identity 记录能接进 `engine/caliber.py` 的五元组

变异验证（人工跑，见交付）：
    把 `isa_probe.check_method` 的匹配改成「永远 matched」→ 第 4 条必须红 → 还原 → 绿。
"""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "Plugins/ops/engine"))

from tools import isa_probe  # noqa: E402
import caliber as CAL  # noqa: E402

ARCH = "gfx938"
HIPCC = shutil.which("hipcc") or "/opt/dtk/bin/hipcc"
DCC = isa_probe.find_disassembler()
PROBE = REPO / "scripts" / "tools/isa_probe.py"
SIGNATURES = REPO / "Plugins/ops/references/isa_signatures/dcu_isa_signatures.json"

# ---------------------------------------------------------------- 真源码（常量即证据）
VECADD_HIP = r"""#include <hip/hip_runtime.h>

// 纯全局访存 + VALU：不含 LDS / 矩阵指令。
// 用它做「签名不命中」的反例：声称 memory.lds_tiling 却没编译出 ds_read/ds_write。
extern "C" __global__ void vecadd_kernel(const float* a, const float* b,
                                         float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}
"""

LDS_HIP = r"""#include <hip/hip_runtime.h>

// 走 LDS 的 tiled 归约：每个 CTA 先把数据搬进 __shared__，再从 LDS 读回。
// 期望反汇编里真出现 ds_write_b32 / s_barrier / ds_read_b32。
extern "C" __global__ void lds_reduce_kernel(const float* __restrict__ in,
                                             float* __restrict__ out,
                                             int n) {
    __shared__ float tile[256];
    int tid = threadIdx.x;
    int base = blockIdx.x * blockDim.x;
    tile[tid] = (base + tid < n) ? in[base + tid] : 0.0f;
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        acc += tile[(tid + k * 32) & 255];
    }
    if (acc == -12345.0f) out[base + tid] = acc;  // 防 DCE 的条件写
}
"""

#: 同一份 .so 里放两个 kernel：作用域测试的素材（同一产物、只有 --kernel 变）
TWO_KERNELS_HIP = VECADD_HIP + "\n" + LDS_HIP


# ---------------------------------------------------------------- 环境门（声明式 skip）
def _gpu_available():
    """无卡时声明式 skip 的依据（不是 pytest.skip 硬跳）。"""
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:                                       # noqa: BLE001
        return False


_HAS_TOOLS = Path(HIPCC).is_file() and DCC is not None
requires_gpu = pytest.mark.skipif(
    not _gpu_available(),
    reason="本机无 GPU（torch.cuda.is_available()=False），真编译/反汇编判据未生效")
requires_tools = pytest.mark.skipif(
    not _HAS_TOOLS,
    reason="本机无 hipcc/dccobjdump（%s / %s），判据未生效" % (HIPCC, DCC))
gpu = pytest.mark.gpu


# ---------------------------------------------------------------- 小工具
@contextmanager
def _tmpdir():
    """临时 .hip/.so 放 /tmp 下，**finally 清理**。"""
    d = Path(tempfile.mkdtemp(prefix="isa_chain_"))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _compile(hip_src, out_so):
    """真调 hipcc 编译成共享库。返回 CompletedProcess（带 command 供证据引用）。"""
    cmd = [HIPCC, "-O3", "-fPIC", "-shared", "--offload-arch=%s" % ARCH,
           str(hip_src), "-o", str(out_so)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300)


def _assert_compiled(proc, so):
    assert proc.returncode == 0, "hipcc 编译失败：\n%s" % (proc.stderr[-1200:])
    assert so.is_file(), "hipcc 没产出 .so"
    assert so.stat().st_size > 0, ".so 是空的"
    assert so.read_bytes()[:4] == b"\x7fELF", ".so 不是 ELF（产物质疑）"


def _probe(args):
    """真跑 CLI（subprocess），返回 CompletedProcess。"""
    cmd = [sys.executable, "-I", str(PROBE)] + [str(a) for a in args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300)


def _disassemble(so, workdir):
    isa_path, note = isa_probe.disassemble(str(so), arch=ARCH, workdir=str(workdir))
    assert isa_path and Path(isa_path).is_file(), "反汇编失败：%s" % note
    return Path(isa_path), note


def _kernel_rows(isa_text, kernel):
    block = isa_probe.symbol_block(isa_text, kernel)
    assert block.get("found"), block.get("reason")
    return block, isa_probe.instruction_rows(block["block"])


# ---------------------------------------------------------------- 1. 真写 + 真编译
@gpu
@requires_gpu
def test_write_hip_and_compile():
    """真的写 .hip、真的用 hipcc 编成 .so —— 断言产物存在且非空。

    防：用 mock / 用仓库里现成 .so 冒充「编译产物」。
    """
    with _tmpdir() as td:
        src = td / "vecadd.hip"
        src.write_text(VECADD_HIP, encoding="utf-8")
        assert src.read_text(encoding="utf-8") == VECADD_HIP, "源码没真落盘"
        assert "__global__ void vecadd_kernel" in src.read_text(encoding="utf-8")

        so = td / "vecadd.so"
        proc = _compile(src, so)
        _assert_compiled(proc, so)
        assert "vecadd_kernel" in (proc.stdout + proc.stderr) or proc.returncode == 0
        print("hipcc 命令：%s -O3 -fPIC -shared --offload-arch=%s %s -o %s"
              % (HIPCC, ARCH, src, so))
        print("产物：%s  %d bytes  sha256=%s"
              % (so.name, so.stat().st_size, _sha(so)[:16]))


# ---------------------------------------------------------------- 2. 真反汇编
@gpu
@requires_gpu
def test_disassemble_real_so():
    """对真 .so 跑 dccobjdump，断言拿到**真反汇编文本**（不是空/不是元数据）。"""
    with _tmpdir() as td:
        src = td / "vecadd.hip"
        src.write_text(VECADD_HIP, encoding="utf-8")
        so = td / "vecadd.so"
        _assert_compiled(_compile(src, so), so)

        isa_path, note = _disassemble(so, td / "wd")
        text = isa_path.read_text(encoding="utf-8", errors="ignore")
        rows = isa_probe.instruction_rows(text)

        # 真指令行：至少几条，且含本 kernel 的符号与具体指令
        assert len(rows) >= 5, "反汇编里没有指令行：%r" % text[:300]
        assert "vecadd_kernel" in text, "反汇编里没有 kernel 符号"
        assert ".type vecadd_kernel,@function" in text, "不是可切符号的汇编形态"
        assert any("global_load" in r for r in rows), rows[:8]
        assert any("global_store" in r for r in rows), rows[:8]
        assert any("v_add_f32" in r for r in rows), rows[:8]
        assert any(r.strip().startswith("s_endpgm") for r in rows), rows[-8:]
        # 真的一行行看得到指令（贴给验收看）
        print("dccobjdump 产物：%s（%s） 真指令行=%d" % (isa_path, note, len(rows)))
        for row in rows:
            if any(k in row for k in ("global_load", "v_add_f32", "global_store",
                                      "s_endpgm")):
                print("  " + row.strip())


# ---------------------------------------------------------------- 3. 真指令 → 签名命中
@gpu
@requires_gpu
def test_signature_match_on_real_instructions():
    """含 ds_read/ds_write 的真 kernel → memory.lds_tiling 的 require_any 真的命中。

    不只信 verdict：把 matched 的 pattern 拿回**真指令行**里重新搜一遍。
    """
    with _tmpdir() as td:
        src = td / "lds.hip"
        src.write_text(LDS_HIP, encoding="utf-8")
        so = td / "lds.so"
        _assert_compiled(_compile(src, so), so)
        isa_path, _ = _disassemble(so, td / "wd")
        text = isa_path.read_text(encoding="utf-8", errors="ignore")

        # 前置：反汇编里**真的有** LDS 指令（否则后面命中也只是签名表自说自话）
        block, rows = _kernel_rows(text, "lds_reduce_kernel")
        assert any("ds_write" in r for r in rows), rows[:10]
        assert any("ds_read" in r for r in rows), rows[:10]
        assert any("s_barrier" in r for r in rows), rows[:10]

        out = td / "isa_check.json"
        proc = _probe([so, "--kernel", "lds_reduce_kernel",
                       "--method", "memory.lds_tiling", "--json", "--out", out])
        assert proc.returncode == 0, (proc.stdout + proc.stderr)[-1500:]
        payload = json.loads(out.read_text(encoding="utf-8"))
        check = payload["methods"][0]

        assert check["method_id"] == "memory.lds_tiling"
        assert check["verdict"] == "effective", check
        assert check["matched"], "require_any 命中列表为空：%s" % check
        # 落盘契约三件套
        assert set(("matched", "missing", "verdict")) <= set(check), check
        # matched 的每条 pattern 都能在**该符号块的真指令行**里重新找到
        joined = "\n".join(rows)
        for pat in check["matched"]:
            assert isa_probe.re.search(pat, joined, isa_probe.re.I), \
                "matched 里的 %r 在真指令行里搜不到 —— 匹配器在说谎" % pat
        # 资源证据（AMDHSA descriptor）：真用了 LDS → group_segment_fixed_size > 0
        kres = payload["kernel_resources"]
        assert kres and kres["lds_bytes"] > 0, "LDS kernel 的 lds_bytes 应为正：%s" % kres
        assert kres["vgpr"] > 0, kres
        print("verdict=%s matched=%s 资源=%s"
              % (check["verdict"], check["matched"], kres))
        for row in rows:
            if "ds_" in row or "s_barrier" in row:
                print("  " + row.strip())


# ---------------------------------------------------------------- 4. 真不命中 → implementation_failed
@requires_tools
def test_signature_miss_is_reported():
    """编译一个**不含**目标指令的 kernel → verdict=implementation_failed、missing 非空。

    防：匹配逻辑退化成「永远 matched」（变异验证就靠这条必须红）。
    """
    with _tmpdir() as td:
        src = td / "vecadd.hip"
        src.write_text(VECADD_HIP, encoding="utf-8")
        so = td / "vecadd.so"
        _assert_compiled(_compile(src, so), so)

        out = td / "isa_miss.json"
        proc = _probe([so, "--kernel", "vecadd_kernel",
                       "--method", "memory.lds_tiling", "--json", "--out", out])
        assert proc.returncode == 1, (
            "签名不命中时 exit 应为 1（implementation_failed）；"
            "rc=%s out=%s err=%s"
            % (proc.returncode, proc.stdout[-500:], proc.stderr[-500:]))
        payload = json.loads(out.read_text(encoding="utf-8"))
        check = payload["methods"][0]
        assert payload["verdict"] == "implementation_failed", payload["verdict"]
        assert check["verdict"] == "implementation_failed", check["verdict"]
        assert check["matched"] == [], "vecadd 不该命中 LDS 签名：%s" % check["matched"]
        assert check["missing"], "implementation_failed 但 missing 为空：%s" % check
        # 资源也必须是 0 LDS：命令与元数据两条证据一致，才不是「指令看漏了」
        kres = payload["kernel_resources"]
        assert kres and kres["lds_bytes"] == 0, \
            "vecadd 是纯全局访存，不应有 LDS 用量：%s" % kres
        # 反例的反例：同一产物、空 pattern 的方法 → not_applicable（≠ pass）
        out2 = td / "isa_na.json"
        proc2 = _probe([so, "--kernel", "vecadd_kernel",
                        "--method", "compute.launch_config_wave64",
                        "--json", "--out", out2])
        assert proc2.returncode == 0, proc2.stderr[-800:]
        c2 = json.loads(out2.read_text(encoding="utf-8"))["methods"][0]
        assert c2["verdict"] == "not_applicable", c2
        assert c2["is_applicable"] is False, "not_applicable 被当成了 pass：%s" % c2
        print("implementation_failed: missing=%s（vecadd 里没有 LDS 指令）"
              % check["missing"])
        print("not_applicable: %s（空 pattern 不是 pass）"
              % c2["not_applicable_ids"])


# ---------------------------------------------------------------- 5. 断链：--expect 无 --kernel
def test_expect_without_kernel_exits_2():
    """`--expect` 不带 `--kernel` → exit 2。旧版是**静默**整文件分析、claims 被忽略。

    同理 `--method` 也必须绑符号块 —— 否则别的 kernel 的指令会算到你头上。
    """
    with _tmpdir() as td:
        target = td / "dummy.co"
        target.write_bytes(b"\x7fELF not a real object")   # 不会读到：先被参数校验拦下

        proc = _probe([target, "--expect", "ds_read,v_mmac"])
        assert proc.returncode == 2, (
            "--expect 不带 --kernel 必须 exit 2（不许静默忽略）：rc=%s out=%r err=%r"
            % (proc.returncode, proc.stdout[-400:], proc.stderr[-600:]))
        err = proc.stdout + proc.stderr
        assert "--kernel" in err and "--expect" in err, err

        proc2 = _probe([target, "--method", "memory.lds_tiling"])
        assert proc2.returncode == 2, (
            "--method 不带 --kernel 必须 exit 2（方法匹配也必须有符号作用域）："
            "rc=%s err=%r" % (proc2.returncode, proc2.stderr[-600:]))
        err2 = proc2.stdout + proc2.stderr
        assert "--kernel" in err2 and "--method" in err2, err2
        print("--expect 无 --kernel → exit 2：%s" % err.strip().splitlines()[-1][:160])
        print("--method 无 --kernel → exit 2：%s" % err2.strip().splitlines()[-1][:160])


# ---------------------------------------------------------------- 6. 符号作用域
@requires_tools
def test_kernel_scoping():
    """同一份 .so 里的两个 kernel：--kernel 只统计该符号块。

    素材真的在同一产物里（一个 kernel 走 LDS、一个不走），只改 --kernel：
      · lds_reduce_kernel → effective
      · vecadd_kernel     → implementation_failed（不许把邻居的 ds_read 算过来）
    """
    with _tmpdir() as td:
        src = td / "two_kernels.hip"
        src.write_text(TWO_KERNELS_HIP, encoding="utf-8")
        so = td / "two_kernels.so"
        _assert_compiled(_compile(src, so), so)

        isa_path, _ = _disassemble(so, td / "wd")
        text = isa_path.read_text(encoding="utf-8", errors="ignore")
        # 前置：整份产物里确实有 ds_read（素材成立），但只在 lds 那个符号里
        _, lds_rows = _kernel_rows(text, "lds_reduce_kernel")
        _, vec_rows = _kernel_rows(text, "vecadd_kernel")
        assert any("ds_read" in r for r in lds_rows), lds_rows[:8]
        assert not any("ds_read" in r for r in vec_rows), (
            "vecadd 块里出现 ds_read —— 素材/切块有问题：%s" % vec_rows[:8])
        assert "lds_reduce_kernel" not in "\n".join(vec_rows), "符号块切分越界"

        out_a = td / "scope_lds.json"
        proc_a = _probe([so, "--kernel", "lds_reduce_kernel",
                         "--method", "memory.lds_tiling", "--json", "--out", out_a])
        assert proc_a.returncode == 0, proc_a.stderr[-800:]
        ca = json.loads(out_a.read_text(encoding="utf-8"))["methods"][0]
        assert ca["verdict"] == "effective", ca

        out_b = td / "scope_vec.json"
        proc_b = _probe([so, "--kernel", "vecadd_kernel",
                         "--method", "memory.lds_tiling", "--json", "--out", out_b])
        assert proc_b.returncode == 1, proc_b.stderr[-800:]
        cb = json.loads(out_b.read_text(encoding="utf-8"))["methods"][0]
        assert cb["verdict"] == "implementation_failed", cb
        assert cb["missing"], cb
        # 两个 kernel 在同一 .so 里：全局（整文件）能看到 ds_read，符号块里看不到
        assert "ds_read" in text, "整份产物里应能看到 ds_read（否则作用域测试无意义）"
        ra = json.loads(out_a.read_text(encoding="utf-8"))
        rb = json.loads(out_b.read_text(encoding="utf-8"))
        assert ra["kernel_resources"]["lds_bytes"] > 0, ra["kernel_resources"]
        assert rb["kernel_resources"]["lds_bytes"] == 0, rb["kernel_resources"]
        print("同一 .so：lds_reduce_kernel→%s（LDS %s B）/ vecadd_kernel→%s（LDS %s B）"
              % (ca["verdict"], ra["kernel_resources"]["lds_bytes"],
                 cb["verdict"], rb["kernel_resources"]["lds_bytes"]))


# ---------------------------------------------------------------- 7. 身份不符 → 拒收
@requires_tools
def test_identity_mismatch_rejected():
    """改源码不重编 → --verify-identity 报 measured_binary_missing_or_changed + exit 2。

    这就是 hygon 的纪律：「旁边同名 .so 不是被采集代码的证据」。
    """
    with _tmpdir() as td:
        src = td / "ident.hip"
        src.write_text(VECADD_HIP, encoding="utf-8")
        so = td / "ident.so"
        _assert_compiled(_compile(src, so), so)
        src_sha, art_sha = _sha(src), _sha(so)

        # (a) 源码改了、没重编 → 源码 sha 不符
        src.write_text(VECADD_HIP + "\n// 改了源码但没重编\n", encoding="utf-8")
        assert _sha(src) != src_sha
        proc = _probe([so, "--src", src, "--verify-identity",
                       "--expect-src-sha", src_sha,
                       "--expect-artifact-sha", art_sha, "--json"])
        assert proc.returncode == 2, (
            "源码改了没重编必须 exit 2：rc=%s out=%r err=%r"
            % (proc.returncode, proc.stdout[-400:], proc.stderr[-800:]))
        shown = proc.stdout + proc.stderr
        assert CAL.ARTIFACT_FAIL in shown, "缺理由码：%r" % shown[-800:]
        assert isa_probe.IDENTITY_FAIL in shown

        # (b) 源码还原、产物被换掉（多一个字节）→ 产物 sha 不符
        src.write_text(VECADD_HIP, encoding="utf-8")
        so.write_bytes(so.read_bytes() + b"\x00")
        assert _sha(so) != art_sha
        proc2 = _probe([so, "--src", src, "--verify-identity",
                        "--expect-src-sha", src_sha,
                        "--expect-artifact-sha", art_sha])
        assert proc2.returncode == 2, (
            "产物变了必须 exit 2：rc=%s err=%r"
            % (proc2.returncode, proc2.stderr[-800:]))
        assert CAL.ARTIFACT_FAIL in (proc2.stdout + proc2.stderr)
        print("(a) 源码改未重编 → exit 2 + %s" % CAL.ARTIFACT_FAIL)
        print("(b) 产物换掉 → exit 2 + %s" % CAL.ARTIFACT_FAIL)


# ---------------------------------------------------------------- 8. 身份一致 + 接五元组
@requires_tools
def test_identity_match_passes():
    """源码与产物一致 → --verify-identity 通过，identity 记录能接进五元组。"""
    with _tmpdir() as td:
        src = td / "ident.hip"
        src.write_text(VECADD_HIP, encoding="utf-8")
        so = td / "ident.so"
        _assert_compiled(_compile(src, so), so)
        src_sha, art_sha = _sha(src), _sha(so)

        # 构建收据（bench 侧写的那种）：源码/产物 sha 都要能对上
        receipt = td / "build_receipt.json"
        receipt.write_text(json.dumps({
            "source": str(src), "source_sha256": src_sha,
            "artifact": str(so), "artifact_sha256": art_sha,
        }), encoding="utf-8")

        out = td / "identity.json"
        proc = _probe([so, "--src", src, "--verify-identity",
                       "--expect-src-sha", src_sha,
                       "--expect-artifact-sha", art_sha,
                       "--json", "--out", out])
        assert proc.returncode == 0, (proc.stdout + proc.stderr)[-1500:]
        payload = json.loads(out.read_text(encoding="utf-8"))
        ident = payload["identity"]
        assert payload["verdict"] == "identity_ok"
        assert ident["ok"] is True and ident["reason"] is None
        assert ident["source_sha256"] == src_sha
        assert ident["artifact_sha256"] == art_sha == _sha(so)
        # 身份链还记录了「反汇编来源」（第三条来源，不只是两个 sha）
        assert ident["isa_source_path"] and Path(ident["isa_source_path"]).is_file()
        assert ident["isa_source_sha256"] == _sha(ident["isa_source_path"])

        # 只给 --receipt（不给 expect-*）也必须能验
        out2 = td / "identity2.json"
        proc2 = _probe([so, "--src", src, "--verify-identity",
                        "--receipt", receipt, "--json", "--out", out2])
        assert proc2.returncode == 0, (proc2.stdout + proc2.stderr)[-1500:]
        assert json.loads(out2.read_text())["identity"]["artifact_sha256"] == art_sha

        # 接到 engine/caliber.py 五元组：code.artifact_sha256 + 可选身份门
        stamp = CAL.make_stamp(
            mode="event_batched", iters=50, warmup=10,
            impl_path=str(src), artifact_path=str(so),
            isa_evidence={"identity": ident, "verdict": payload["verdict"]},
            variant="identity-test", hcu_samples=[0, 0])
        assert stamp["code"]["artifact_sha256"] == art_sha
        assert stamp["code"]["impl_sha256"] == src_sha
        # require_artifact=True 时产物身份是硬要求（缺失即判缺）
        probs = CAL.stamp_problems(stamp, require_artifact=True)
        assert not any("artifact_sha256" in p for p in probs), probs
        bare = CAL.make_stamp(mode="event_batched", iters=50,
                              impl_sha256=src_sha, variant="identity-test")
        assert any("code.artifact_sha256" in p
                   for p in CAL.stamp_problems(bare, require_artifact=True)), \
            "require_artifact=True 时缺产物 sha 必须判缺（fail-closed）"
        # 身份门：一致 → ok；不符 → False + measured_binary_missing_or_changed
        ok, probs2, rec = CAL.verify_artifact_identity(
            source_path=str(src), expect_source_sha=src_sha,
            artifact_path=str(so), expect_artifact_sha=art_sha)
        assert ok and not probs2, probs2
        bad_ok, bad_probs, _ = CAL.verify_artifact_identity(
            artifact_path=str(so), expect_artifact_sha="0" * 64)
        assert not bad_ok and CAL.ARTIFACT_FAIL in bad_probs[0]
        print("identity_ok：source=%s… artifact=%s… isa=%s"
              % (src_sha[:12], art_sha[:12], ident["isa_source_sha256"][:12]))
