#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""brief auto 区刷新 + faststart「本轮第一件事」行动块。

—— persist 分包（P3.4，行为零变化；门面 `engine/persist.py`）。
本文件由 `Plugins/ops/engine/persist.py` 机械搬出：函数体逐字节不变，
只新增 import；跨模块依赖用包内相对导入（加载方式见门面 `_load_package`）。
"""
from __future__ import annotations

from pathlib import Path

from .io import KNOWLEDGE_REL, _read_bytes, _write_bytes

# ── 常量（原 persist.py 行 1592-1593，逐字节搬移）
_FASTSTART_BEGIN = "<!-- auto:begin faststart -->"
_FASTSTART_END = "<!-- auto:end faststart -->"


def _load_brief_script(repo: Path):
    """按路径加载 `scripts/brief.py`（不 import 包：scripts/ 不是包）。

    加载失败返回 None —— 老仓库/裁剪副本里可能没有这个脚本，那不是错误。
    """
    p = Path(repo) / "scripts" / "brief.py"
    if not p.is_file():
        return None
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_op_brief", str(p))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:                            # noqa: BLE001
        return None


#: FIX15（2026-12-06）：brief 首屏行数上限。
#:
#: attempt-67 实测：首个 `loop.py run` 在 **423.7s**（39 次调用）才发生，对比
#: attempt-65 的 68.7s。归因（transcript 逐条计时）：
#:   · 猜 e2e 契约（读 `scripts/opcheck.py` 源码 + 反复试命令）16 次 / **257.3s（60.7%）**
#:   · `loop.py next` 2 次 / 78.8s（18.6%，其中一次 40.8s）
#:   · 读 engine 源码 6 次 / 27.5s（6.5%）· Edit `_common.py`/`contract.yaml` 4 次 / 15.1s
#: 结论：**不是 agent 懒，是首屏没给 e2e 契约与适配器契约**。本块把它钉在最顶部，
#: 并把首屏压到 ≤60 行（超过 60 行就没人读 —— 与 `brief.md` 的 80 行上限同源）。
_FASTSTART_MAX_LINES = 60

#: opcheck 适配器（`<卡>/_common.py`）的必需符号（`scripts/opcheck.py::REQUIRED`）。
#: 只在**缺失时**才给一步到位模板 —— 契约本身就是判据，不需要 agent 读源码反推。
_ADAPTER_SIGS = (
    "build_inputs(params, seed=, device=) -> (inp..., meta)",
    "reference(*inp, params, chunk=) -> out",
    "runner_kwargs(params) -> dict",
    "get_runner(name, ...) -> fn",
    "run_isolated(fn, *inp) -> (out, [被改写的输入名])",
)


def _card_yaml(card, name, default):
    """读卡里的 YAML（失败给 default）。**只读，不猜**。"""
    try:
        import yaml
        p = Path(card) / name
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
        return default if d is None else d
    except Exception:                                    # noqa: BLE001
        return default


def _e2e_contract_lines(card_dir) -> list:
    """e2e 门契约：**命令模板 + 输出要求 + 失败看哪个 rule_id**。

    attempt-67 的 60.7% 首跑时间都花在这件事上：agent 不知道 e2e 门的契约，
    于是读 `scripts/opcheck.py` 源码 19 次、试跑 8 次、还去改 `_common.py` 补
    `run_isolated`。契约其实只有三行，全部可从卡内 YAML 机械推出（不读源码）。
    """
    card = Path(str(card_dir))
    contract = _card_yaml(card, "contract.yaml", {})
    contract = contract if isinstance(contract, dict) else {}
    shapes = _card_yaml(card, "shapes.yaml", {})
    shape_ids = [str(k) for k in shapes] if isinstance(shapes, dict) else []
    if not shape_ids:
        shape_ids = [str(k) for k in (contract.get("shapes") or {})] or ["pub-2048"]
    gates = contract.get("gates") or []
    template = ""
    if isinstance(gates, list) and gates and isinstance(gates[0], dict):
        template = str(gates[0].get("template") or "")
    template = template or "correctness"
    cmd = " && ".join(
        'python3 -I scripts/opcheck.py %s --contract "$OPS_CARD/contract.yaml" '
        '--variants "$OPS_VARIANT" --shape %s' % (template, s)
        for s in shape_ids[:2])
    tol = ((contract.get("tolerance") or {}).get("vs_fp32_ref") or {})
    tol = tol if isinstance(tol, dict) else {}
    declared = str(contract.get("e2e") or "").strip()
    lines = ["## e2e 门契约（照抄即可；**不要读 `scripts/opcheck.py` 源码**）", ""]
    if declared:
        lines.append("- 已声明 `contract.yaml::e2e` → 直接跑：`%s`" % declared[:200])
    else:
        lines += ["- 本卡**还没声明** e2e 门 → 在 `contract.yaml` 末尾加一行"
                  "（与 `gates` 同一份契约），然后重跑 `loop.py next`：",
                  "",
                  "```yaml",
                  "e2e: " + cmd,
                  "```"]
    lines += [
        "- 输出要求：**rc=0 才算过**；数值判据取 `tolerance.vs_fp32_ref`"
        "（max_abs=%s / cosine=%s）；超时（124）按失败算"
        % (tol.get("max_abs", "-"), tol.get("cosine", "-")),
        "- 失败时看 `loop.py status --json | jq .blocked[]` 的 `rule_id`"
        "（e2e/promote 相关：`gate.e2e` / `gate.promote`），按 `how_to_satisfy` 做；"
        "**不要读 opcheck / engine 源码反推契约**",
    ]
    # 适配器契约：只在该卡真的缺符号时才印（缺了 e2e 一定跑不起来）。
    common = card / "_common.py"
    try:
        src = common.read_text(encoding="utf-8", errors="replace")
    except OSError:
        src = ""
    missing = [s.split("(")[0] for s in _ADAPTER_SIGS
               if s.split("(")[0] not in src]
    if missing:
        lines += [
            "",
            "- `_common.py` 缺 opcheck 适配器符号：%s —— **一步到位补丁**（复制即用）："
            % ", ".join("`%s`" % m for m in missing),
            "```python",
            "def run_isolated(fn, *inp):",
            "    clones = [t.clone() if torch.is_tensor(t) else t for t in inp]",
            "    out = fn(*clones)",
            "    mutated = [n for n, a, b in zip(INPUT_NAMES, inp, clones)",
            "               if torch.is_tensor(a) and not torch.equal(a, b)]",
            "    return out, mutated",
            "# INPUT_NAMES = 卡里 build_inputs 返回的张量名元组（与 zip 同序）",
            "```",
            "  另外两条签名约束（不改就报 adapter 契约不满足）："
            "`reference(*inp, params, chunk=)` 必须收 `chunk`；"
            "`build_inputs` 末尾多返回一个 `dict(p)` 当 meta。",
        ]
    return lines


def _trim_to_budget(lines, budget, keep_tail=()):
    """把块压到 `budget` 行：**先删可选段，再截断尾部**，但保留 `keep_tail`。

    为什么要有硬截断：首屏的价值在「agent 真的读完」。attempt-67 的 brief 顶部
    有 ~55 行，agent 仍读完（说明它能读 60 行）；再长就没人读，也就失去意义。
    """
    if len(lines) <= budget:
        return list(lines)
    keep = list(keep_tail)
    body = lines[:budget - len(keep) - 1]
    return body + ["- …（首屏超 %d 行已截断：完整内容见 `loop.py status --json`）"
                   % budget] + keep


def _render_faststart(ctx: dict) -> str:
    """从 `nextstep.plan_next` 生成「本轮第一件事」块（失败返回空串，不阻塞）。

    慢的根因（attempt-37 实测）：brief 是**状态快照**，agent 还得自己
    「读 brief → 跑 next → 读文档」才能知道第一步；前 5 分钟 60 次工具调用、
    0 条记录。把 next 的结论直接钉在 brief 最顶部，agent 抄命令即可。
    """
    import contextlib
    import importlib.util as _ilu
    import io as _io

    eng = Path(__file__).resolve().parents[1]
    try:
        spec = _ilu.spec_from_file_location("_faststart_ns", str(eng / "nextstep.py"))
        ns = _ilu.module_from_spec(spec)
        spec.loader.exec_module(ns)
        with contextlib.redirect_stdout(_io.StringIO()):
            plan = ns.plan_next(ctx["card_dir"]) or {}
    except Exception as e:                               # noqa: BLE001
        return "<!-- faststart 生成失败：%s -->\n" % type(e).__name__
    det = plan.get("detail") or {}
    lines = ["## ⚡ 本轮第一件事（自动生成：照做，不要先通读其它文档）", ""]
    # ★ FIX15：e2e 门契约**必须在第一屏**（attempt-67 首跑 60.7% 的时间在猜它）。
    _e2e = _e2e_contract_lines(ctx["card_dir"])
    lines += _e2e + [""]
    lines.append("- 任务类型：`%s`%s" % (
        plan.get("task_type") or "?",
        (" · tag=`%s`" % det.get("tag")) if det.get("tag") else ""))
    why = str(plan.get("why") or "").strip()
    if why:
        lines.append("- 为什么：%s" % why[:400])
    cmd = str(plan.get("cmd") or "").strip()
    if cmd:
        lines += ["", "```bash", cmd, "```"]
    # ★ P4-C（2026-12-06）：**被阻时判据从哪来**。
    # attempt-64 实测：brief 只给「下一步 + 为什么」，没给「规则在哪」——agent 为了
    # 解释「为什么被拒」去 grep engine/loop.py / escalation.py 共 10 次（48% 调用在
    # 读代码），最后还拿读到的例外条款去绕门。这里把 blocked 和硬规则钉在简报顶部。
    _blocked = plan.get("blocked") or []
    if _blocked:
        lines += ["", "**阻塞（报告 rule_id，不要读 engine/ 源码推规则、不要绕门）**："]
        for _it in _blocked[:3]:
            lines.append("- `[%s]` %s" % (_it.get("rule_id"),
                                          str(_it.get("how_to_satisfy") or "")[:160]))
            if _it.get("current"):
                lines.append("  当前：%s" % str(_it["current"])[:140])
            if _it.get("retry_hint"):
                lines.append("  重试：%s" % str(_it["retry_hint"])[:140])
    lines += ["", "**硬规则·被阻时**：判据在 `loop.py next --json` / `status --json` 的 "
              "`blocked[]`（rule_id + threshold + current + how_to_satisfy + retry_hint），"
              "**不要读 engine/ 源码推断规则**（escalation / perf_targets / opt_matrix / "
              "loop_run_* 都不许拿来反推门禁）；被拒按 `[rule_id]` 满足并在报告里写 rule_id，"
              "改 purpose、加 `OPS_GATE_*=off`、复制/手写产物都算绕门。"]
    fl = det.get("fast_lane") or {}
    if fl:
        lines += ["", "**快速公路**（变体/候选已预置，只需实现 kernel 体）："]
        if fl.get("kernel_file"):
            lines.append("- 实现文件：`%s`" % fl["kernel_file"])
        if fl.get("build"):
            lines.append("- 编译：`%s`" % fl["build"])
        if fl.get("run"):
            lines.append("- 跑：`%s`" % fl["run"])
        if fl.get("note"):
            lines.append("- 说明：%s" % fl["note"])
    steps = plan.get("manual_steps") or []
    if steps:
        lines += ["", "**步骤**："]
        lines += ["%d. %s" % (i + 1, str(x)) for i, x in enumerate(steps[:8])]
    # 硬约束与禁止事项
    try:
        _esc = _ilu.spec_from_file_location("_faststart_esc",
                                            str(eng / "escalation.py"))
        esc = _ilu.module_from_spec(_esc)
        _esc.loader.exec_module(esc)
        rep = esc.escalation_report(ctx["card_dir"]) or {}
        lang = str(rep.get("required_language") or "")
        lvl = str(rep.get("required_level") or "")
        if lang or lvl:
            lines += ["", "**硬约束**：%s%s" % (
                ("最低可做层 `%s`；" % lvl) if lvl else "",
                ("要求语言 `%s`" % lang) if lang else "")]
    except Exception:                                    # noqa: BLE001
        pass
    # 已证伪方向（别重试）：把 candidates.refuted 的最近几条印在顶部
    try:
        _ref = []
        _cdoc = None
        try:
            import yaml as _yaml
            _cdoc = _yaml.safe_load(
                (Path(ctx["card_dir"]) / "candidates.yaml").read_text(
                    encoding="utf-8"))
        except Exception:                                # noqa: BLE001
            _cdoc = None
        for x in ((_cdoc or {}).get("refuted") or [])[-6:]:
            if isinstance(x, dict):
                _t = str(x.get("tag") or x.get("id") or "")[:40]
                _w = str(x.get("why") or x.get("reason") or "")[:60]
                if _t:
                    _ref.append("%s（%s）" % (_t, _w) if _w else _t)
        if _ref:
            lines += ["", "**已证伪·别重试**：" + "；".join(_ref)]
    except Exception:                                    # noqa: BLE001
        pass
    # 优化策略（按 baseline 分情况：CUDA/hipBLAS/native 不强制换语言）
    try:
        import importlib.util as _ilu_s
        _sp = _ilu_s.spec_from_file_location(
            "_faststart_strategy", str(eng / "strategy.py"))
        _st = _ilu_s.module_from_spec(_sp)
        _sp.loader.exec_module(_st)
        _d = _st.detect(ctx["card_dir"])
        lines += ["", "**优化策略**：%s（baseline 后端=%s，%s）—— %s"
                  % (_d.get("strategy"), _d.get("backend"),
                     "util=%s" % ((_d.get("performance") or {}).get("util")),
                     _d.get("why") or "")]
    except Exception:                                    # noqa: BLE001
        pass
    lines += ["", "**卡目录**：`skill/Plugins/ops/skills/op-moe-layer-l1`"
              "（任务名 `moe-layer-l1-opt` **不是**卡名；不要自建 card / 不要用任务名当卡）"]
    lines += ["", "**实现边界**：只允许**分段替换**冠军链（combine HIP 已有 → gemm1/gemm2）；"
              "**禁止整层重写成 dense-8×/rocBLAS 版**（8 倍算力，attempt-46 实测 7.1× 慢），"
              "也禁止用默认库 GEMM 顶替现有 Triton 段。"]
    if str(det.get("tag") or "") == "impl-hip-gemm1":
        lines += ["", "**gemm1 实现要点**（照做，不要整层重写）：",
                  "- 只改 `kernels/moe_ops.cpp` 的 gemm1 段：BM128/BN128/**BK32 双缓冲**"
                  "（LDS 32KB 保持 2 CTA/CU）、`mfma_16x16x16`、K-major 读 LDS、"
                  "SwiGLU epilogue 用 fast sigmoid",
                  "- `_common.py` 注册 `VARIANTS[\"impl-hip-gemm1\"]`（ctypes 读 "
                  "`kernels/libmoe_ops.so` 的 `moe_forward`）",
                  "- **async copy 是硬要求**：global→LDS 用 `buffer_load … lds` / "
                  "`global_load_lds` 直写 LDS 做双缓冲；**不要 VGPR 暂存**"
                  "（attempt-52 实测 66 VGPR→1 CTA/CU、gemm1 160µs vs Triton 99µs）",
                  "- 验收：先看 `residency=2 CTA/CU`（≤64 VGPR/32KB LDS）→ gemm1 "
                  "**≤0.75x**（≈72µs）或整层 **<0.15696 ms** → PMC "
                  "`SQ_WAIT_INST_LDS/SQ_INSTS_LDS` ≤1.5",
                  "- 参考 `kernels/GEMM1-HIP-PLAN.md` + `kernels/COMPILE-FAQ.md`"]
    lines += ["", "**速查卡**：`kernels/QUICKSTART.md`（三步命令+契约+禁止项，"
              "先看这页，再决定要不要读别的）"]
    lines += ["", "**不许**：① 重跑已测过的基线（账本里有）；② 用 lightop 换库/基线复测"
              "代替 HIP；③ 通读 docs/judgment / 引擎源码（本简报已汇总）；"
              "④ 自己写 /tmp 脚本代替引擎工具；⑤ 用 `2>/dev/null` 吞错误。"]
    # ★ FIX15：首屏硬上限 60 行（超了就没人读）。截断提示保留在最后一条，
    # 指向 `status --json`/`next --json` —— 详情不丢，只是不在首屏。
    lines = _trim_to_budget(lines, _FASTSTART_MAX_LINES)
    return "\n".join(lines).rstrip() + "\n"


def _inject_faststart(text: str, block: str) -> str:
    """把 faststart 块插到简报最顶部（标题之后）；已有则替换。"""
    if not block:
        return text
    wrapped = _FASTSTART_BEGIN + "\n" + block + _FASTSTART_END + "\n"
    i, j = text.find(_FASTSTART_BEGIN), text.find(_FASTSTART_END)
    if i != -1 and j != -1 and j > i:
        return text[:i] + wrapped + text[j + len(_FASTSTART_END):].lstrip("\n")
    # 插到第一个标题行之后
    lines = text.splitlines(keepends=True)
    for k, ln in enumerate(lines):
        if ln.startswith("# "):
            return "".join(lines[:k + 1]) + "\n" + wrapped + "".join(lines[k + 1:])
    return wrapped + text


def _apply_faststart(ctx: dict, target: Path) -> bool:
    """把「本轮第一件事」块写进简报（**独立于 update_card**：brief 的 80 行
    上限会拒绝重渲染，但顶部行动块必须能更新）。返回是否真的改了文件。"""
    try:
        cur = _read_bytes(target, "简报").decode("utf-8", "replace")
        fs = _render_faststart(ctx)
        new = _inject_faststart(cur, fs).encode("utf-8")
        if new != cur.encode("utf-8"):
            _write_bytes(target, new)
            return True
    except Exception as e:                               # noqa: BLE001
        ctx["warnings"].append("brief faststart 注入失败：%s" % e)
    return False


def _step_brief(ctx: dict) -> dict:
    """brief：用**卡里已有的数据**重新派生 `knowledge/brief.md` 的 auto 区。

    幂等：同状态渲染结果逐字节相同 → 不写盘、报 `no-op`。
    不新建：卡里没有 brief.md → `absent`（**不是错误**，只是这张卡还没立简报）。
    人工区保护由 `brief.update_card` 内部保证（渲染前后 sha256 比对）。
    """
    card_dir = ctx["card_dir"]
    target = card_dir / KNOWLEDGE_REL / "brief.md"
    if not target.is_file():
        ctx["skipped"].append({
            "what": "brief",
            "reason": "卡里没有 knowledge/brief.md（简报是人立的资产，不自动新建）"})
        return {"status": "absent", "wrote": False, "lines": None}

    mod = _load_brief_script(ctx["repo_root"])
    if mod is None:
        # 脚本缺失不是「简报过期」，但也不能假装成功
        ctx["warnings"].append(
            "scripts/brief.py 不存在或加载失败，本轮跳过简报刷新：%s" % target)
        return {"status": "unavailable", "wrote": False, "lines": None}

    before = _read_bytes(target, "仓库 brief")
    try:
        res = mod.update_card(card_dir, repo_root=ctx["repo_root"])
    except Exception as e:                        # noqa: BLE001
        ctx["warnings"].append("简报刷新抛异常（不影响本轮写回）：%s: %s"
                               % (type(e).__name__, e))
        _fs_wrote = _apply_faststart(ctx, target)
        return {"status": "error", "wrote": bool(_fs_wrote), "reason": str(e),
                "lines": None, "faststart": bool(_fs_wrote)}

    if not res.get("ok"):
        why = "; ".join(str(x.get("reason")) for x in (res.get("errors") or [])) \
            or "unknown"
        ctx["warnings"].append("简报刷新未完成（不影响本轮写回）：%s" % why)
        _fs_wrote = _apply_faststart(ctx, target)        # 行动块仍要更新
        return {"status": res.get("status") or "error", "wrote": bool(_fs_wrote),
                "reason": why, "lines": res.get("lines"),
                "faststart": bool(_fs_wrote)}

    after = _read_bytes(target, "仓库 brief")
    _apply_faststart(ctx, target)                        # 行动块（幂等）
    after = _read_bytes(target, "仓库 brief")
    wrote = after != before
    if not wrote:
        ctx["skipped"].append({"what": "brief",
                               "reason": "auto 区已是最新（逐字节相同）"})
    return {"status": "written" if wrote else "no-op", "wrote": wrote,
            "lines": res.get("lines")}
