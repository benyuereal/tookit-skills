#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""kernel_scaffold —— 从访问模式模板生成**可编译的** kernel 骨架。

为什么需要它
------------
在此之前，我们的 agent 只有「诊断」能力：`isa_probe` 能看出厂商 kernel 用了什么，
`lang_select` 能说该用哪个语言。**但它写不出新 kernel** —— 全仓 4 个 `.hip`
都是历史上手工写的，没有任何生成工具。

所以「写出比 lightop 更好的实现」这件事从来发生过。
本文件补的就是这一环：**给定访问模式 + 语言，生成一个能编译、能跑、能测的骨架**。

生成什么（不是万能代码，是**可改的起点**）
----------------------------------------
    骨架保证：能编译 / 能过正确性 / 有一个笨但正确的实现
    骨架不保证：快。**快是 agent 要在这上面改出来的事。**

这不是「自动优化器」。它把「从零写一个 HIP kernel」的固定成本降下来，
让 agent 的注意力放在**设备细节**上（LDS 布局、向量宽度、归约方式）。

支持的模板（与 op-roofline/templates.py 对齐）
----------------------------------------------
    reduce-lastdim       rmsnorm / layernorm 类
    elementwise-binary   silu×mul / add 类
    matmul               GEMM 类（只给 naive + 提示，不试图替代 hipBLASLt）

参数化（--params）
------------------
reduce-lastdim 的 HIP 骨架接受 3 个 tile 参数，缺省即默认值：

    BLOCK_ROWS  1   1~8    每 CTA 处理几行（真改 grid 与 LDS）
    WARPS       4   1~16   warp 数；threads = WARPS*64
    THREADS     256 64~1024 线程数；**必须等于 WARPS*64**

宏会真的进编译：`BLOCK_ROWS` 改 grid 与每行 LDS 槽位，`WARPS` 改 warp 归约表，
`THREADS` 经 `__launch_bounds__(THREADS)` 进 kernel metadata（这是编译产物里
可回读的硬证据；只改 host 侧 `const int threads` 不会改 metadata）。

用法
----
    python3 -I scripts/kernel_scaffold.py --template reduce-lastdim --lang hip --out /tmp/k.hip
    python3 -I scripts/kernel_scaffold.py --template reduce-lastdim --lang triton --out /tmp/k.py
    python3 -I scripts/kernel_scaffold.py --template reduce-lastdim --lang hip --out /tmp/k.hip --build
    python3 -I scripts/kernel_scaffold.py --template reduce-lastdim --lang hip \
        --params BLOCK_ROWS=1,WARPS=4,THREADS=256 --out /tmp/k.hip --build --json
    python3 -I scripts/kernel_scaffold.py --list
    python3 -I scripts/kernel_scaffold.py --selftest
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

# 生成物源码放 scripts/templates/（带后缀按原名读）。
# `-I` 不把脚本目录放进 sys.path（测试还按路径 importlib 加载），这里补一次。
_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.append(str(_SCRIPTS))

from template_render import render  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
INSPECT_SO = REPO / "Plugins/ops/skills/op-hip-compile/inspect_so.py"

# ---------------------------------------------------------------- 参数规范

# 每个模板支持的 tile 参数、默认值、范围。范围不是装饰：越界必须在生成前报错。
PARAM_SPECS = {
    "reduce-lastdim": {
        "BLOCK_ROWS": {"default": 1, "min": 1, "max": 8,
                       "help": "每 CTA 处理几行（改 grid 与每行 LDS 槽位）"},
        "WARPS": {"default": 4, "min": 1, "max": 16,
                  "help": "warp 数；threads = WARPS*64"},
        "THREADS": {"default": 256, "min": 64, "max": 1024,
                    "help": "每 CTA 线程数；必须等于 WARPS*64"},
    },
    # 融合残差的库形态：VEC 决定每线程处理几个 16B 向量。
    # **它必须是编译期常量**，所以每个 VEC 值都要单独编译一份 .so。
    "fused-add-reduce": {
        "WARPS": {"default": 4, "min": 1, "max": 16,
                  "help": "warp 数；threads = WARPS*64"},
        "THREADS": {"default": 256, "min": 64, "max": 1024,
                    "help": "每 CTA 线程数；必须等于 WARPS*64"},
        "VEC": {"default": 2, "min": 1, "max": 8,
                "help": "每线程 16B 向量数；H 必须等于 THREADS*8*VEC"},
        "WRITE_RO": {"default": 1, "min": 0, "max": 1,
                     "help": "是否写 residual_out；1=写(两份输出) 0=不写(只有 y)"},
    },
}

# ---------------------------------------------------------------- 源码模板
#
# 模板源码逐字放在 scripts/templates/，`{{key}}` 由 render() 填参数。
# 模板名带后缀 → 按原名读，不拼 .md。

# ---------------------------------------------------------------- 融合残差（库形态）

# 与 HIP_REDUCE 的关键差别（这不是换个写法，是**优化本身**）：
#   HIP_REDUCE ：整行读进动态 LDS → 归约 → 从 LDS 读回写
#                实测 prefill-8k 只有 **212 GB/s**（lightop 1327）
#   HIP_FUSED  ：(x+r) 留在寄存器（VEC*8 个 float/线程），LDS 只放 WARPS*4 字节
#                实测 **1454 GB/s**，比 lightop 快 8.7%
# 机理：H=4096 时整行 16KB 的 LDS 往返，把 2读2写 打成了 4 次往返。
#
# **寄存器数组的索引必须是编译期常量**。VEC 若作为运行期变量传入，
# xv[]/rv[]/xf[] 会整块溢出到私有内存（实测 private 0 → 528 B，0.165 → 0.538 ms，
# 慢 3.3 倍）。所以 VEC/THREADS/WARPS 全部走 -D 宏，且每次改值重新编译。

# ---------------------------------------------------------------- Triton 模板

TEMPLATES = {
    "reduce-lastdim": {"hip": "hip_reduce.hip", "triton": "triton_reduce.py",
                       "note": "行内归约（rmsnorm / layernorm 形态）；"
                               "带 main() 的可执行骨架，只适合手改"},
    "fused-add-reduce": {"hip": "hip_fused.hip",
                         "note": "融合残差 + 行内归约的**库形态**（extern \"C\"，"
                                 "无 main）；生成即可被 ctypes 加载当变体"},
}

LANGS = ("hip", "triton")


def template_source(name):
    """模板文件名 → 源码文本。**对外契约**：`variant_forge.load_template` 用它。

    `TEMPLATES` 从 2026-11-28 起存文件名（源码搬到了 `scripts/templates/`），
    而 variant_forge 之前直接把 `TEMPLATES[...]["triton"]` 当源码解析 ——
    搬家的同时必须把这个读取点一起改，否则锚点全部消失（实测 25 个用例 error）。
    """
    return (TEMPLATE_DIR / name).read_text(encoding="utf-8")


class ParamError(ValueError):
    """参数解析/校验失败。带上可读的中文原因，供 CLI 与测试断言。"""


# ---------------------------------------------------------------- 参数解析

def supported_params(template):
    """返回该模板支持的参数名集合（有序）。不认识的模板返回空集。"""
    return tuple(PARAM_SPECS.get(str(template), {}).keys())


def defaults(template):
    spec = PARAM_SPECS.get(str(template), {})
    return {k: v["default"] for k, v in spec.items()}


def parse_params(template, text):
    """把 `A=1,B=2` 解析成完整参数 dict（缺省用默认值）。

    反向要求（都抛 ParamError，不静默吞）：
      - 未知参数名 → 报错并列出支持集合
      - 非整数 / 越界 → 报错
      - THREADS != WARPS*64 → 报错
    空串 / None 表示「全默认」，返回默认值，不报错。
    """
    spec = PARAM_SPECS.get(str(template))
    if spec is None:
        raise ParamError("模板 %r 不支持 --params（可选 %s）"
                         % (template, sorted(PARAM_SPECS)))
    vals = defaults(template)
    text = (text or "").strip()
    if not text:
        return vals
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ParamError("参数片段 %r 不是 KEY=VALUE 形式" % item)
        name, raw = item.split("=", 1)
        name, raw = name.strip(), raw.strip()
        if name not in spec:
            raise ParamError("模板 %s 不认识参数 %r；支持 %s"
                             % (template, name, ", ".join(sorted(spec))))
        try:
            v = int(raw)
        except ValueError:
            raise ParamError("%s 必须是整数，收到 %r" % (name, raw))
        s = spec[name]
        if v < s["min"] or v > s["max"]:
            raise ParamError("%s=%d 越界：允许 %d~%d（%s）"
                             % (name, v, s["min"], s["max"], s["help"]))
        vals[name] = v
    if "WARPS" in spec and "THREADS" in spec:
        want = vals["WARPS"] * 64
        if vals["THREADS"] != want:
            raise ParamError("THREADS=%d 必须等于 WARPS*64=%d（WARPS=%d）"
                             % (vals["THREADS"], want, vals["WARPS"]))
    return vals


# ---------------------------------------------------------------- 生成


def generate(template, lang, params=None):
    """生成骨架源码。

    params: dict 或 `A=1,B=2` 字符串。None = 全默认（与 v6 之前的行为一致）。
    返回 (src, err)；err 为 None 表示成功。
    """
    t = TEMPLATES.get(str(template))
    if not t:
        return None, "未知模板 %r（可选 %s）" % (template, sorted(TEMPLATES))
    if lang not in LANGS:
        return None, "未知语言 %r（可选 %s）" % (lang, list(LANGS))
    tpl_name = t.get(lang)
    if not tpl_name:
        return None, "模板 %s 没有 %s 版本" % (template, lang)
    if params is not None and template not in PARAM_SPECS:
        return None, "模板 %r 不支持 --params" % template
    try:
        vals = resolve_params(template, params)
    except ParamError as e:
        return None, str(e)
    return render(tpl_name, **vals), None


def resolve_params(template, params):
    """dict / 字符串 / None → 完整参数 dict。dict 里缺的键补默认值。"""
    if params is None:
        vals = defaults(template)
    elif isinstance(params, str):
        vals = parse_params(template, params)
    elif isinstance(params, dict):
        vals = defaults(template)
        for k, v in params.items():
            if k not in vals:
                raise ParamError("模板 %s 不认识参数 %r；支持 %s"
                                 % (template, k, ", ".join(sorted(vals))))
            vals[k] = v
        vals = parse_params(
            template, ",".join("%s=%s" % (k, v) for k, v in vals.items()))
    else:
        raise ParamError("params 必须是 dict / str / None，收到 %r"
                         % (params,))
    return vals


# ---------------------------------------------------------------- 编译

def build(path, arch="gfx938"):
    """编译并返回 (ok, 输出, 产物路径)。这是「编译→诊断闭环」的第一步。"""
    hipcc = "hipcc"
    out = Path(path).with_suffix("")
    p = subprocess.run([hipcc, "-O3", "--offload-arch=%s" % arch, str(path),
                        "-o", str(out)], capture_output=True, text=True, timeout=300)
    return p.returncode == 0, ((p.stdout or "") + (p.stderr or ""))[:1500], out


def inspect_binary(binary, threads=None, lds=None):
    """用 inspect_so.py 读编译产物的资源画像；失败返回 (None, 原因)。

    口径（重要）：
      - `threads` 来自 kernel metadata 的 max_flat_workgroup_size，
        由 `__launch_bounds__(THREADS)` 决定 —— 改 host 侧变量不会改它。
      - `lds` 默认取 metadata 里的 group_segment_fixed_size（**静态** LDS）。
        动态 `extern __shared__` 不进 metadata，要用 lds= 显式传。
    """
    if not INSPECT_SO.is_file():
        return None, "找不到 %s" % INSPECT_SO
    cmd = [sys.executable, "-I", str(INSPECT_SO), str(binary), "--json"]
    if threads is not None:
        cmd += ["--threads", str(threads)]
    if lds is not None:
        cmd += ["--lds", str(lds)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        return None, (p.stderr or p.stdout or "")[:800]
    try:
        data = json.loads(p.stdout)
    except ValueError:
        return None, "inspect_so 输出不是 JSON：%s" % p.stdout[:400]
    kernels = data.get("kernels") or []
    if not kernels:
        return None, "产物里没有 kernel metadata"
    k = kernels[0]
    return {"compiled": True,
            "vgpr": k.get("vgpr", 0),
            "lds": k.get("lds_used", k.get("lds_fixed", 0)),
            "threads": k.get("threads", 0),
            "sgpr": k.get("sgpr", 0),
            "kernel": k.get("name", "")}, None


def build_and_inspect(path, arch="gfx938"):
    """编译 + 回读资源。返回结果 dict（含 compiled / vgpr / lds / threads 或 error）。"""
    ok, msg, exe = build(path, arch=arch)
    if not ok:
        return {"compiled": False, "error": msg.strip()[:800]}
    prof, err = inspect_binary(exe)
    if err:
        return {"compiled": True, "error": err}
    return prof


# ---------------------------------------------------------------- 自检

def selftest():
    # 1) 两个模板都能生成
    for tpl in ("reduce-lastdim",):
        for lang in LANGS:
            src, err = generate(tpl, lang)
            assert src and not err, err
    print("[ok] reduce-lastdim 的 hip / triton 版本都能生成")

    # 2) 默认参数生成的 HIP 版必须能编译
    src, _ = generate("reduce-lastdim", "hip")
    d = Path(tempfile.mkdtemp())
    f = d / "k.hip"
    f.write_text(src, encoding="utf-8")
    ok, out, exe = build(f)
    assert ok, "HIP 骨架编译失败：\n%s" % out
    print("[ok] HIP 骨架编译通过（这是「可用的起点」的最低标准）")

    # 3) 编译后能跑出数
    p = subprocess.run([str(exe), "1024", "512"], capture_output=True,
                       text=True, timeout=120)
    assert p.returncode == 0, p.stderr[:400]
    assert "median_ms=" in p.stdout, p.stdout
    print("[ok] 编译产物能跑出计时：%s" % p.stdout.strip())

    # 4) 骨架里必须写明"这是起点，已知可改的地方"
    assert "已知可改" in src or "起点" in src
    print("[ok] 骨架自带「哪里可以改」的清单（不是黑箱）")

    # 5) 未知模板报错
    _, err = generate("nope", "hip")
    assert err
    print("[ok] 未知模板报错：%s" % err[:30])

    # 6) 参数真的进了编译产物：4 组参数 → threads 各等于 WARPS*64
    combos = [(1, 4, 256), (4, 4, 256), (1, 8, 512), (2, 2, 128)]
    profs = []
    for br, w, t in combos:
        s, e = generate("reduce-lastdim", "hip",
                        {"BLOCK_ROWS": br, "WARPS": w, "THREADS": t})
        assert s and not e, e
        ff = d / ("p_%d_%d_%d.hip" % (br, w, t))
        ff.write_text(s, encoding="utf-8")
        prof = build_and_inspect(ff)
        assert prof.get("compiled"), prof
        assert prof["threads"] == w * 64, (
            "参数没进编译产物：期望 threads=%d，读到 %s（%r）"
            % (w * 64, prof.get("threads"), (br, w, t)))
        profs.append((br, w, t, prof))
    vgprs = {p["vgpr"] for _, _, _, p in profs}
    ldss = {p["lds"] for _, _, _, p in profs}
    assert len(vgprs) > 1 or len(ldss) > 1, (
        "4 组参数编译后资源完全相同（vgpr=%s lds=%s），参数没生效"
        % (vgprs, ldss))
    for br, w, t, p in profs:
        print("[ok] BR=%d W=%d T=%d → vgpr=%d lds=%d threads=%d"
              % (br, w, t, p["vgpr"], p["lds"], p["threads"]))

    # 7) 反向：THREADS != WARPS*64 必须报错
    _, e = generate("reduce-lastdim", "hip", "WARPS=4,THREADS=128")
    assert e and "THREADS" in e, e
    print("[ok] THREADS != WARPS*64 报错：%s" % e[:50])

    print("\nselftest PASS（7 项，含真编译 + 真跑 + 参数进产物验证）")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="生成可编译的 kernel 骨架")
    ap.add_argument("--template", default="reduce-lastdim")
    ap.add_argument("--lang", default="hip", choices=LANGS)
    ap.add_argument("--params",
                    help="tile 参数，逗号分隔，如 BLOCK_ROWS=1,WARPS=4,THREADS=256"
                         "（缺省项用默认值）")
    ap.add_argument("--out")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--json", action="store_true",
                    help="与 --build 合用：输出编译+资源 JSON")
    ap.add_argument("--arch", default="gfx938")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.list:
        for k, v in TEMPLATES.items():
            print("%-18s %-10s %s" % (k, "/".join(LANGS), v["note"]))
        return 0
    src, err = generate(a.template, a.lang, a.params)
    if err:
        print("ERROR: %s" % err, file=sys.stderr)
        return 2
    out = Path(a.out or ("/tmp/k.%s" % ("hip" if a.lang == "hip" else "py")))
    out.write_text(src, encoding="utf-8")
    if not a.json:
        print("已生成 %s（%d 行）" % (out, len(src.splitlines())))
    if a.build:
        prof = build_and_inspect(out, arch=a.arch)
        if a.json:
            print(json.dumps(prof, ensure_ascii=False))
        else:
            if prof.get("compiled"):
                print("编译 成功 → %s" % out.with_suffix(""))
                if "error" in prof:
                    print("资源回读失败：%s" % prof["error"])
            else:
                print("编译 失败")
                print(prof.get("error", ""))
        if not prof.get("compiled"):
            return 1
        if "error" in prof and a.json:
            # 编译成功但资源读不到，仍算失败（验收要求可回读）
            return 1
    elif a.json:
        # 没编译时也输出一个明确结构，避免下游把空输出当成功
        print(json.dumps({"compiled": False,
                          "error": "--json 需要配合 --build"}, ensure_ascii=False))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
