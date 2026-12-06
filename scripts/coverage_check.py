#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""覆盖率守门 —— 读 `coverage json`，按阈值表检查关键模块，红则 rc≠0（T2，2026-12-06）。

## 为什么要有这个门

测试分层（默认 unit / 完整套件）与测试去重，动机都是**降低跑测试的墙钟时间**；
代价必须盯住：关键模块的覆盖不能因为「把重测试移出默认道」或「合并重复用例」
而悄悄流失。这个脚本把「流失」变成可判定的数字：

- **完整套件**（`--full`，不加 marker 过滤）对关键模块的行覆盖，
  与 main 基线相比**每模块下降 > 2pt 即红**；
- 默认 unit 套件的覆盖单独记录（可低于完整套件，只做观测，不参与验收）；
- 模块从 coverage json 里消失（没被 import / 路径改了 / 测试删没了）也**算红**
  ——「测不到」不等于「没回归」。

阈值表（`KEY_MODULES`）就是**完整套件在 main 上的实测基线 - 2.0pt**，
生成方式见 `--emit-thresholds`；2pt 的余量用来吸收测试顺序/flaky 造成的正常抖动。

## 口径（重要）

1. 测的是 **in-process 行覆盖**（`coverage run -m pytest`），
   子进程里的代码（E2E 调 `loop.py` 子进程、maker 编译等）**不计入**；
   因此覆盖数字是「进程内可测部分」的下界，不是全链路覆盖。
2. 只统计 `Plugins/ops/engine`、`Plugins/ops/pipeline`、`Plugins/ops/hooks/ops_gate.py`
   这些关键路径（跑 coverage 时用 `--source=` 限定，减少开销）。
3. **默认套件不作为验收**：T2 只要求完整套件不降；默认 unit 覆盖单独记录
   （见 `docs/operations/COVERAGE.md` 的数字表）。

## 用法

    # 1) 容器内跑完整套件 + coverage（在仓库根）
    python3 -m coverage run --source=Plugins/ops/engine,Plugins/ops/pipeline,Plugins/ops/hooks \\
        -m pytest -q Plugins/ops/tests Plugins/ops/hooks tests --ignore=tests/e2e -p no:cacheprovider
    python3 -m coverage json -o /tmp/cov-full.json --pretty-print

    # 2) 守门：只看阈值表（绝对下限，= 基线 - 2pt）
    python3 -I scripts/coverage_check.py --coverage-json /tmp/cov-full.json

    # 3) 守门：与基线 json 对比（分层/去重后验收；双保险）
    python3 -I scripts/coverage_check.py --coverage-json /tmp/cov-after.json \\
        --baseline /tmp/cov-full-main.json --max-drop 2

    # 4) main 基线变化后重新生成阈值表（把输出贴回 KEY_MODULES）
    python3 -I scripts/coverage_check.py --emit-thresholds /tmp/cov-full-main.json

    # 5) 机器可读 + markdown（贴文档/CI 用）
    python3 -I scripts/coverage_check.py --coverage-json /tmp/cov.json \\
        --json /tmp/coverage-gate.json --markdown /tmp/coverage-gate.md

退出码：0=全绿；1=有红（低于阈值/下降超限/模块缺失）；2=输入错误（json 缺失/损坏等）。

## 谁消费它

- 人工/CI 在**合并测试分层（T0）与去重（T1）分支前**跑一次完整套件覆盖，再跑本脚本；
- 不接进默认 unit 套件（unit 套件本身跑不了完整覆盖），只在完整套件流程里用。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]

# 允许的最大下降（pt）。验收线：完整套件对关键模块不得比 main 基线低 >2pt。
MAX_DROP_PT = 2.0

# ---------------------------------------------------------------------------
# 阈值表：关键模块 -> 最低行覆盖率（%）。
# 生成方式：main 全量套件 coverage json + `--emit-thresholds`；
# 值 = floor10(基线% - MAX_DROP_PT)。低于阈值 = 比基线下降 >2pt → 红。
# 更新时机：main 的关键模块发生**有意**增删/重构后（重跑完整套件重新生成）。
# 注意：不要为了让红变绿而手调阈值 —— 先查是不是真丢了覆盖。
# ---------------------------------------------------------------------------
KEY_MODULES: dict[str, float] = {
    # ENGINE_BEGIN（任务书点名：engine 7 文件）
    "Plugins/ops/engine/loop.py": 87.3,  # 基线 89.34%（stmts=272）
    "Plugins/ops/engine/nextstep.py": 86.3,  # 基线 88.39%（stmts=336）
    "Plugins/ops/engine/persist.py": 85.5,  # 基线 87.50%（stmts=24）
    "Plugins/ops/engine/escalation.py": 86.9,  # 基线 88.94%（stmts=1103）
    "Plugins/ops/engine/perf_targets.py": 81.4,  # 基线 83.46%（stmts=810）
    "Plugins/ops/engine/perf_evidence.py": 80.4,  # 基线 82.47%（stmts=348）
    "Plugins/ops/engine/deliverable.py": 51.7,  # 基线 53.73%（stmts=750）
    # ENGINE_END
    # PIPELINE_BEGIN（任务书点名：pipeline/*）
    "Plugins/ops/pipeline/blackboard.py": 85.2,  # 基线 87.24%（stmts=1027）
    "Plugins/ops/pipeline/command.py": 90.1,  # 基线 92.19%（stmts=64）
    "Plugins/ops/pipeline/compose.py": 85.2,  # 基线 87.28%（stmts=228）
    "Plugins/ops/pipeline/contracts.py": 85.8,  # 基线 87.85%（stmts=601）
    "Plugins/ops/pipeline/decision.py": 89.5,  # 基线 91.60%（stmts=357）
    "Plugins/ops/pipeline/executor.py": 84.2,  # 基线 86.29%（stmts=496）
    "Plugins/ops/pipeline/__init__.py": 98.0,  # 基线 100.00%（stmts=4）
    "Plugins/ops/pipeline/producers.py": 87.7,  # 基线 89.72%（stmts=107）
    "Plugins/ops/pipeline/render.py": 91.5,  # 基线 93.57%（stmts=280）
    "Plugins/ops/pipeline/rules.py": 84.6,  # 基线 86.67%（stmts=30）
    "Plugins/ops/pipeline/scheduler.py": 84.2,  # 基线 86.23%（stmts=247）
    "Plugins/ops/pipeline/shadow.py": 64.9,  # 基线 66.95%（stmts=1044）
    "Plugins/ops/pipeline/stage_registry.py": 81.7,  # 基线 83.79%（stmts=290）
    "Plugins/ops/pipeline/stop_policy.py": 88.8,  # 基线 90.83%（stmts=338）
    "Plugins/ops/pipeline/task_registry.py": 83.4,  # 基线 85.42%（stmts=487）
    # PIPELINE_END
    # HOOKS_BEGIN（任务书点名：hooks/ops_gate.py）
    "Plugins/ops/hooks/ops_gate.py": 46.2,  # 基线 48.25%（stmts=1318）
    # HOOKS_END
}

# 附加观测（不参与守门）：P3 拆分后 persist 的实现体在子包里，
# 任务书只要求守 `persist.py` 门面；子包数字列出来便于人看趋势。
EXTRA_PATTERNS = (
    "Plugins/ops/engine/persist/*.py",
)

_STATUS_OK = "OK"
_STATUS_RED = "RED"
_STATUS_MISSING = "MISSING"
_STATUS_INFO = "info"


def _die(msg: str) -> None:
    """输入/数据错误的统一出口：打印 stderr 并以 rc=2 退出。"""
    print("[coverage_check] " + msg, file=sys.stderr)
    raise SystemExit(2)


def _floor10(x: float) -> float:
    """向下取到 0.1（阈值取整只会更宽松 ≤0.1pt，不改变 >2pt 的语义）。"""
    return math.floor(x * 10.0) / 10.0


def _norm_key(key: str, root: Path) -> str:
    """把 coverage json 里的路径规范成仓库相对路径（UNIX 分隔符）。"""
    k = str(key).replace("\\", "/")
    while k.startswith("./"):
        k = k[2:]
    p = Path(k)
    if p.is_absolute():
        try:
            k = str(p.resolve().relative_to(root.resolve())).replace("\\", "/")
        except (ValueError, OSError):
            pass
    return k


def _entry_stats(entry: dict) -> tuple[int, int]:
    """返回 (statements, covered_lines)；summary 缺失时从行表兜底。"""
    summary = entry.get("summary")
    if isinstance(summary, dict):
        stmts = int(summary.get("num_statements") or 0)
        covered = int(summary.get("covered_lines") or 0)
        if stmts:
            return stmts, covered
    executed = entry.get("executed_lines") or []
    missing = entry.get("missing_lines") or []
    return len(executed) + len(missing), len(executed)


def _pct(stmts: int, covered: int) -> float:
    if stmts <= 0:
        return 100.0
    return 100.0 * covered / stmts


def load_coverage(path: Path, root: Path) -> dict[str, dict]:
    """读 coverage json -> {仓库相对路径: entry}。多重路径键合并取覆盖高者。"""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        _die("读不到 coverage json：%s（%s）" % (path, e))
    except ValueError as e:
        _die("coverage json 不是合法 JSON：%s（%s）" % (path, e))
    files = doc.get("files")
    if not isinstance(files, dict) or not files:
        _die("coverage json 里没有 files 数据：%s" % path)
    out: dict[str, dict] = {}
    for raw, entry in files.items():
        if not isinstance(entry, dict):
            continue
        key = _norm_key(raw, root)
        prev = out.get(key)
        if prev is None:
            out[key] = entry
            continue
        # 同一文件被两个键指向（绝对/相对）：合并行集合，取并集。
        p_stmts, p_cov = _entry_stats(prev)
        c_stmts, c_cov = _entry_stats(entry)
        if c_stmts > p_stmts or (c_stmts == p_stmts and c_cov > p_cov):
            out[key] = entry
    return out


def _find(measured: dict[str, dict], module: str) -> dict | None:
    entry = measured.get(module)
    if entry is not None:
        return entry
    # 兜底：root 没对上时（json 里是别的绝对前缀），按后缀匹配。
    suffix = "/" + module
    for k, v in measured.items():
        if k.endswith(suffix):
            return v
    return None


def _match_pattern(measured: dict[str, dict], pattern: str) -> list[str]:
    if "*" in pattern:
        pre, _, post = pattern.partition("*")
        return sorted(k for k in measured if k.startswith(pre) and k.endswith(post))
    return [pattern] if pattern in measured else []


def load_thresholds(path: Path) -> dict[str, float]:
    """--thresholds 覆盖表（测试/临时实验用）；schema = {模块相对路径: 最低覆盖率%}。"""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        _die("读不到 thresholds json：%s（%s）" % (path, e))
    raw = doc.get("modules") if isinstance(doc, dict) and "modules" in doc else doc
    if not isinstance(raw, dict):
        _die("thresholds json 必须是 {路径: 百分比}")
    out: dict[str, float] = {}
    for k, v in raw.items():
        try:
            out[str(k)] = float(v)
        except (TypeError, ValueError):
            _die("thresholds 里 %r 不是数字：%r" % (k, v))
    return out


def evaluate(
    measured: dict[str, dict],
    thresholds: dict[str, float],
    baseline: dict[str, dict] | None = None,
    max_drop: float = MAX_DROP_PT,
    allow_missing: bool = False,
) -> list[dict]:
    """逐关键模块判定。返回行列表（顺序 = thresholds 顺序）。"""
    rows: list[dict] = []
    for module, threshold in thresholds.items():
        entry = _find(measured, module)
        base_entry = _find(baseline, module) if baseline is not None else None
        row: dict = {
            "module": module,
            "threshold": round(float(threshold), 2),
            "baseline_pct": None,
            "delta_pt": None,
            "pct": None,
            "statements": 0,
            "covered": 0,
            "status": _STATUS_OK,
            "reason": "",
        }
        reasons: list[str] = []
        if entry is None:
            row["status"] = _STATUS_MISSING
            reasons.append("coverage json 里没有该模块（没被 import / 路径变了 / 被测没了）")
        else:
            stmts, covered = _entry_stats(entry)
            pct = _pct(stmts, covered)
            row.update(statements=stmts, covered=covered, pct=round(pct, 2))
            if pct < float(threshold):
                row["status"] = _STATUS_RED
                reasons.append(
                    "覆盖 %.2f%% < 阈值 %.2f%%（低于 main 基线 - %.1fpt）"
                    % (pct, float(threshold), max_drop)
                )
        if baseline is not None:
            if base_entry is None:
                row["status"] = _STATUS_MISSING
                reasons.append("基线 json 里没有该模块，无法验证是否下降")
            else:
                b_stmts, b_cov = _entry_stats(base_entry)
                b_pct = _pct(b_stmts, b_cov)
                row["baseline_pct"] = round(b_pct, 2)
                if row["pct"] is not None:
                    delta = row["pct"] - b_pct
                    row["delta_pt"] = round(delta, 2)
                    if delta < -float(max_drop):
                        row["status"] = _STATUS_RED
                        reasons.append(
                            "比基线下降 %.2fpt（> %.1fpt）：%.2f%% -> %.2f%%"
                            % (-delta, float(max_drop), b_pct, row["pct"])
                        )
        if row["status"] == _STATUS_MISSING and allow_missing:
            row["status"] = _STATUS_INFO
            reasons.append("（--allow-missing：按有意删除/改名放行）")
        row["reason"] = "；".join(reasons)
        rows.append(row)
    return rows


def info_rows(measured: dict[str, dict], patterns: tuple[str, ...]) -> list[dict]:
    rows = []
    for pattern in patterns:
        for module in _match_pattern(measured, pattern):
            stmts, covered = _entry_stats(measured[module])
            rows.append(
                {
                    "module": module,
                    "statements": stmts,
                    "pct": round(_pct(stmts, covered), 2),
                }
            )
    return rows


def render_table(rows: list[dict], baseline_used: bool) -> str:
    """markdown 表：有基线时多两列（基线% / Δpt）。"""
    if baseline_used:
        lines = [
            "| 模块 | stmts | 覆盖% | 基线% | Δpt | 阈值% | 状态 |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    else:
        lines = [
            "| 模块 | stmts | 覆盖% | 阈值% | 状态 |",
            "|---|---:|---:|---:|---|",
        ]
    for r in rows:
        status = r["status"] + ("（%s）" % r["reason"] if r["reason"] else "")
        stmts = r["statements"] if r["statements"] else "-"
        pct = "-" if r["pct"] is None else "%.2f" % r["pct"]
        if baseline_used:
            base = "-" if r["baseline_pct"] is None else "%.2f" % r["baseline_pct"]
            delta = "-" if r["delta_pt"] is None else "%+.2f" % r["delta_pt"]
            lines.append(
                "| %s | %s | %s | %s | %s | %.1f | %s |"
                % (r["module"], stmts, pct, base, delta, r["threshold"], status)
            )
        else:
            lines.append(
                "| %s | %s | %s | %.1f | %s |"
                % (r["module"], stmts, pct, r["threshold"], status)
            )
    return "\n".join(lines)


def render_human(rows: list[dict], extras: list[dict], baseline_used: bool, max_drop: float = MAX_DROP_PT) -> str:
    red = [r for r in rows if r["status"] in (_STATUS_RED, _STATUS_MISSING)]
    ok = len(rows) - len(red)
    out: list[str] = []
    out.append("覆盖率守门（关键模块行覆盖，阈值 = main 完整套件基线 - %.1fpt）" % max_drop)
    out.append("=" * 78)
    out.append(render_table(rows, baseline_used))
    if extras:
        out.append("")
        out.append("附加观测（不守门）：")
        for e in extras:
            out.append("  %s  stmts=%d  覆盖 %.2f%%" % (e["module"], e["statements"], e["pct"]))
    out.append("")
    if red:
        out.append("RED：%d 个模块不合格 ——" % len(red))
        for r in red:
            out.append("  ✗ %s：%s" % (r["module"], r["reason"]))
        out.append("（测试分层/去重不得让关键模块覆盖流失；先查哪条测试丢了覆盖，不要调阈值）")
    else:
        out.append("全绿：%d 个关键模块都没低于阈值%s。"
                   % (ok, "、也没比基线下降超限" if baseline_used else ""))
    return "\n".join(out)


def _emit_thresholds(measured: dict[str, dict], modules: list[str]) -> str:
    lines = []
    for m in modules:
        if "*" in m:
            lines.append("    # %s（glob，按需展开）" % m)
            continue
        entry = _find(measured, m)
        if entry is None:
            lines.append("    # %s: 未测到 —— 先确认该模块是否还该被守" % m)
            continue
        stmts, covered = _entry_stats(entry)
        pct = _pct(stmts, covered)
        lines.append('    "%s": %.1f,  # 基线 %.2f%%' % (m, _floor10(pct - MAX_DROP_PT), pct))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="覆盖率守门：读 coverage json，按阈值表检查关键模块，红则 rc≠0",
    )
    ap.add_argument("--coverage-json", help="本次 coverage json（coverage json -o 的产物）")
    ap.add_argument("--baseline", help="基线 coverage json（main 完整套件；可选，用于算 Δ）")
    ap.add_argument("--thresholds", help="覆盖阈值表 json {路径: 最低%%}（默认用内置 KEY_MODULES）")
    ap.add_argument("--max-drop", type=float, default=MAX_DROP_PT,
                    help="相对基线允许的最大下降 pt（默认 %.1f）" % MAX_DROP_PT)
    ap.add_argument("--allow-missing", action="store_true",
                    help="模块缺失不判红（仅用于已评审的有意删除/改名）")
    ap.add_argument("--root", help="仓库根（路径归一化用；默认脚本上级目录）")
    ap.add_argument("--json", dest="json_out", help="机器可读结果输出路径")
    ap.add_argument("--markdown", dest="md_out", help="markdown 表输出路径")
    ap.add_argument("--emit-thresholds", metavar="COV_JSON",
                    help="从 coverage json 生成阈值表行（贴回 KEY_MODULES，不守门）")
    ap.add_argument("--key-modules", action="store_true",
                    help="打印内置关键模块清单（调试用）")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve() if args.root else _REPO
    modules = list(KEY_MODULES)

    if args.key_modules:
        for m in modules:
            print(m)
        return 0

    if args.emit_thresholds:
        measured = load_coverage(Path(args.emit_thresholds), root)
        print("KEY_MODULES 生成（= 基线 - %.1fpt）：" % MAX_DROP_PT)
        print(_emit_thresholds(measured, modules))
        return 0

    if not args.coverage_json:
        ap.error("需要 --coverage-json（或 --emit-thresholds / --key-modules）")

    measured = load_coverage(Path(args.coverage_json), root)
    baseline = load_coverage(Path(args.baseline), root) if args.baseline else None
    thresholds = load_thresholds(Path(args.thresholds)) if args.thresholds else dict(KEY_MODULES)
    if not thresholds:
        print("[coverage_check] 阈值表为空：先按 docs/operations/COVERAGE.md 生成 KEY_MODULES",
              file=sys.stderr)
        return 2

    rows = evaluate(
        measured,
        thresholds,
        baseline=baseline,
        max_drop=args.max_drop,
        allow_missing=args.allow_missing,
    )
    extras = info_rows(measured, EXTRA_PATTERNS)
    red = [r for r in rows if r["status"] in (_STATUS_RED, _STATUS_MISSING)]

    print(render_human(rows, extras, baseline is not None, args.max_drop))

    if args.md_out:
        p = Path(args.md_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_table(rows, baseline is not None) + "\n", encoding="utf-8")
    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ok": not red,
            "max_drop_pt": args.max_drop,
            "baseline_used": args.baseline is not None,
            "rows": rows,
            "extras": extras,
            "red": [r["module"] for r in red],
        }
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return 0 if not red else 1


if __name__ == "__main__":
    raise SystemExit(main())
