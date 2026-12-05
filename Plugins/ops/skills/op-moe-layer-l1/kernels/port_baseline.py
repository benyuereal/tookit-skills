#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""port_baseline —— 生成「从当前 baseline 移植到 HIP」的机械清单（不写 kernel 代码）。

业主 2026-12-05：
  「不要从头开始写，手写保证当前性能，以当前性能为基础」；
  「以基线版本为参照：基线是 CUDA 就移植 CUDA，是 Triton 就把 Triton 翻成 HIP」。

本脚本只读卡内文件，产出 `kernels/PORTING-SPEC.md` + `.json`：
  · 当前 baseline 是谁、什么后端（triton / cuda / hip / vendor）
  · baseline 的实现链与每段 CFG（tile/warps/stages）、kernel 函数清单
  · **性能分析数据**：roofline/PMC/kernel_trace/derive 推导——当前 TF、上限、
    驻留、VGPR、每段耗时，说明「从当前性能出发要往哪超越」
  · 引导：**参考 baseline 的结构与配置**（Triton→HIP 或 CUDA→HIP），
    先达到当前性能作为底线，然后**超越**（目标 133.7 TF 方向）
  · 明确禁止：无依据地从零写、朴素 per-token GEMM
"""
import ast
import json
import re
import sys
from pathlib import Path


def _read(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _backend_of(texts) -> str:
    t = "\n".join(texts).lower()
    if "#include <hip" in t or "hip_runtime" in t:
        return "hip"
    if "import triton" in t or "@triton.jit" in t:
        return "triton"
    if "cuda" in t:
        return "cuda"
    if "lightop" in t or "aiter" in t:
        return "vendor"
    return "unknown"


def _cfgs_from_impl(text: str) -> dict:
    """从 impl.py 解析 CFG = dict(gate=dict(...), g1=..., g2=..., comb=...)。"""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "CFG"
                   for t in node.targets):
            continue
        val = node.value
        if not (isinstance(val, ast.Call) and isinstance(val.func, ast.Name)
                and getattr(val.func, "id", "") == "dict"):
            continue
        out = {}
        for kw in val.keywords:
            if not kw.arg:
                continue
            try:
                d = {}
                for k2, v2 in zip(kw.value.keywords,
                                  kw.value.keywords):
                    pass
                for k2 in kw.value.keywords:
                    if k2.arg:
                        try:
                            d[k2.arg] = ast.literal_eval(k2.value)
                        except (ValueError, TypeError):
                            pass
                out[kw.arg] = d
            except AttributeError:
                continue
        return out
    return {}


def _kernels(text: str):
    return re.findall(r"@triton\.jit\s*\n\s*def\s+(\w+)", text)


def _perf_context(card: Path) -> dict:
    """性能分析数据：roofline/PMC/derive 推导（指导「往哪超越」）。"""
    roof = {}
    try:
        roof = json.loads((card / "roofline.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    ctx = {}
    ceil = roof.get("ceiling") or {}
    pmc = roof.get("pmc_crosscheck") or {}
    be = roof.get("binding_evidence") or {}
    ctx.update({
        "achieved_tf": roof.get("achieved_tf"),
        "achievable_tf": roof.get("achievable_tf"),
        "ceiling": {k: ceil.get(k) for k in
                    ("max_tf_at_current_grid", "grid_bound_tf",
                     "occupancy_bound_tf", "upgrade_path")},
        "binding": roof.get("binding"),
        "measured_us": be.get("measured_us"),
        "pmc": {k: pmc.get(k) for k in
                ("arch_vgpr_pmc", "residency_by_vgpr", "residency_by_lds",
                 "likely_limiter")},
    })
    # derive_hip_plan 的公式推导（VGPR 预算 / tile 候选 / 占用率上限）
    try:
        sys.path.insert(0, str(card / "kernels"))
        import derive_hip_plan as _d  # noqa: E402
        plan = _d.derive(card)
        ctx["derive"] = {"residency_targets": plan.get("residency_targets"),
                         "tile_candidates": plan.get("tile_candidates", [])[:6],
                         "expected": plan.get("expected")}
    except Exception:                                    # noqa: BLE001
        ctx["derive"] = None
    # 每段耗时（kernel_trace 落盘的话优先用；否则取 task.md 的已知值）
    seg = {}
    try:
        t = (card / "runs" / "kernel_trace").glob("*.json")
        for f in list(t)[:1]:
            doc = json.loads(f.read_text(encoding="utf-8"))
            seg = doc.get("kernels") or doc.get("segments") or {}
    except (OSError, ValueError, AttributeError):
        seg = {}
    ctx["segments"] = seg
    return ctx


def build(card: Path) -> dict:
    base_doc = {}
    try:
        base_doc = json.loads((card / "baselines/base.json").read_text())
    except (OSError, ValueError):
        pass
    base_tag = str(base_doc.get("base") or "")
    files = []
    texts = []
    if base_tag:
        p = card / "baselines" / ("%s.py" % base_tag)
        if p.is_file():
            files.append(str(p.relative_to(card)))
            texts.append(_read(p))
    for extra in ("baselines/impl.py", "baselines/kernels.py"):
        p = card / extra
        if p.is_file():
            files.append(extra)
            texts.append(_read(p))
    backend = _backend_of(texts)
    cfgs = _cfgs_from_impl(_read(card / "baselines/impl.py"))
    kernels = _kernels(_read(card / "baselines/kernels.py"))
    return {
        "card": card.name,
        "baseline": {"tag": base_tag, "backend": backend,
                     "ms": base_doc.get("ms"), "shape": base_doc.get("shape"),
                     "files": files},
        "cfgs": cfgs,
        "triton_kernels": kernels,
        "perf": _perf_context(card),
        "steps": [
            "1) 定位 baseline 实现链（上面 files）：%s" % "、".join(files or ["?"]),
            "2) **参考 baseline**（不要求逐行 1:1）：cuda → hipify 后按下面性能数据改造；"
            "triton → 读懂每个 kernel 的 grid/block/tile/数值约定，再用 HIP 结构实现"
            "（可借鉴 hbird-gemm 的 MMA/LDS 模板）",
            "3) 先对齐正确性（contract 容差）；性能底线 = 当前 baseline（不能更慢）",
            "4) **目标是超越**：用下面的性能分析数据（TF/上限/驻留/VGPR/每段耗时）"
            "决定往哪打；冲 grid_bound（133.7 TF）方向，而不是只到 1.0x",
            "5) 每步用 ISA（isa_probe）与 PMC（pmc_counters）验证，不猜；"
            "tile/LDS/mfma 参数用 kernels/derive_hip_plan.py 推",
        ],
        "forbidden": [
            "无依据地从零写（不参考 baseline 的算法/结构/CFG）",
            "每 token 一个 block 的朴素 GEMM（attempt-38：19.55ms = 124x base）",
            "跳过正确性对齐直接调 tile（数值契约先过）",
            "把「达到 baseline」当终点（目标是超越，底线只是过滤器）",
        ],
    }


PROVEN_SECTION = """
## 已验证的渐进 HIP 打法（impl-q → impl-hip，2026-12-04 实测）

**不要一上来重写 GEMM。** 卡里有真实成功路径（当前冠军链已包含）：

| 步骤 | 改了什么 | 实测 |
|---|---|---|
| impl-q | 去掉每次调用的输出 `.clone()`（8MB@2048 / 16MB@4096 纯拷贝）+ gate BM=16 | 0.17632 / 0.29120 vs impl-a **−4.75% / −5.01%** |
| impl-hip | **只把 combine 段换成手写 HIP**（`moe_combine_k`：TOPK 路 fp32 累加→bf16、block0 顺带清 counts；用 torch `load_inline` 编译，ROCm 下走 hipcc，`-O3`），gate/gemm1/gemm2 保持 Triton | 0.16272 / 0.26816 → 比 impl-q **再 −7.7%**；比 impl-a **−11.9%/−12%** |
| impl-fastmath | ISA 发现 SwiGLU 除法≈10% 指令 → `fdiv fast`/v_rcp | 再 −1.8%/−2.7% |
| impl-kpack | Triton 后端 `kpack=2` | 再 −3.2%/−3.6%（pub-2048） |

**结论**：小段（combine/gate/epilogue）换成 HIP 的收益来自 Triton 固定开销与
冗余搬运，不是矩阵乘重写；这一步**风险低、已验证**。
当前冠军链：impl-kpack → impl-fastmath → impl-hip（HIP combine）→ impl-q → impl.py。

**下一步建议**（按此顺序，不要从零写 GEMM）：
1. 把 `_gate_route` 换成 HIP（小 kernel，同 combine 套路）；
2. 再考虑 gemm1/gemm2 的 epilogue 融合（SwiGLU/路由权重）落 HIP；
3. 最后才碰 GEMM 主体（tiling/LDS/mfma）。
"""


def render_md(spec: dict) -> str:
    L = ["# PORTING-SPEC —— 从当前 baseline 机械移植到 HIP（自动生成）", ""]
    b = spec["baseline"]
    L += ["## 当前 baseline", "",
          "- tag：`%s` · 后端：**%s** · 耗时：%s ms（shape=%s）"
          % (b.get("tag"), b.get("backend"), b.get("ms"), b.get("shape")),
          "- 实现链：" + "、".join("`%s`" % f for f in b.get("files") or []), ""]
    if spec.get("cfgs"):
        L += ["## baseline 的每段 CFG（移植时保持一致）", "",
              "| 段 | 配置 |", "|---|---|"]
        for k, v in spec["cfgs"].items():
            L.append("| %s | `%s` |" % (k, json.dumps(v, ensure_ascii=False)))
        L.append("")
    if spec.get("triton_kernels"):
        L += ["## baseline 的 kernel 清单（逐个翻译）", ""]
        L += ["- `%s`" % k for k in spec["triton_kernels"]]
        L.append("")
    perf = spec.get("perf") or {}
    if perf:
        L += ["## 性能分析数据（决定往哪超越）", ""]
        L.append("- 当前 achieved_tf：**%s**；achievable_tf：%s；binding：%s"
                 % (perf.get("achieved_tf"), perf.get("achievable_tf"),
                    perf.get("binding")))
        c = perf.get("ceiling") or {}
        L.append("- 上限：当前 grid/occupancy = %s / %s TF；升级路径：%s"
                 % (c.get("grid_bound_tf"), c.get("occupancy_bound_tf")
                    or c.get("max_tf_at_current_grid"), c.get("upgrade_path")))
        L.append("- 实测：%s µs；PMC：arch_vgpr=%s、residency_by_vgpr=%s、limiter=%s"
                 % (perf.get("measured_us"), (perf.get("pmc") or {}).get("arch_vgpr_pmc"),
                    (perf.get("pmc") or {}).get("residency_by_vgpr"),
                    (perf.get("pmc") or {}).get("likely_limiter")))
        d = perf.get("derive") or {}
        if d.get("residency_targets"):
            L.append("- 公式推导（derive_hip_plan）：" + "；".join(
                "%d CTA/CU ⇒ VGPR≤%s" % (t["cta_per_cu"], t["vgpr_per_thread_max"])
                for t in d["residency_targets"]))
        if d.get("tile_candidates"):
            L.append("- 可行 tile 候选：" + "、".join(
                "BM%s/BN%s/w%s" % (t["BM"], t["BN"], t["warps"])
                for t in d["tile_candidates"][:6]))
        if d.get("expected"):
            L.append("- 占用率理论加速：%s" %
                     json.dumps(d["expected"], ensure_ascii=False))
        L.append("")
    L += [PROVEN_SECTION] if False else []
    L += ["## 参考 baseline 并**超越**（不是照抄，也不是从零写）", ""]
    L += ["%s" % s for s in spec["steps"]]
    L += ["", "## 禁止", ""]
    L += ["- %s" % s for s in spec["forbidden"]]
    L.append("")
    L.append(PROVEN_SECTION)
    return "\n".join(L)


def main(argv=None):
    card = Path(argv[1] if argv and len(argv) > 1 else ".").resolve()
    spec = build(card)
    out_md = card / "kernels" / "PORTING-SPEC.md"
    out_json = card / "kernels" / "porting_spec.json"
    out_md.write_text(render_md(spec) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(spec, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
    print("生成：%s / %s" % (out_md, out_json))
    return 0


if __name__ == "__main__":
    sys.exit(main())
