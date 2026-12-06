#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""paired —— 4 轮 AB/BA 配对测量（借 hygon `paired_measurement.py:83-98`）。

## 为什么需要它（我们只有单次 3×MAD）

`loop.py::_significant` 回答的是「**这一次**差得显著吗」，它不回答
「重复四轮、每轮交换顺序，还显著吗」。实测里这两件事经常分开：
编译/热漂/顺序效应会让单次判据给出符号相反的结果，而「挑一次好数」正是
opt 复盘里点名的错误（多轮干净窗口取中位，不是挑最好）。

所以**改进主张**要过配对门：
  · 4 轮 AB/BA 交替：奇数轮 control→candidate，偶数轮 candidate→control
  · **四轮全部**过噪声门才算 `improved`（不是多数票）
  · 每 case 独立 `max_regression_pct`（默认 5%）：任一轮退化超标 → 不算 improved
  · 窗口脏（HCU ≥ 20%）拒跑 —— 脏窗口的数不能进结论

## 边界（刻意不做的）

· **不写 `runs/loop/`**：配对是验证，不是候选实验。它不产生 ACCEPTED/claimable
  记录，写成 run 记录会让「本批有几个候选」被重复计数。
· **不改 `scripts/tools/ablate.py` 的判据**，也不复制 3×MAD 公式：配对门只判断
  「四轮比值是否全部 > 1/(1-noise)」，以及每轮退化是否超限；显著性判据仍归
  `loop._significant`（ablate 用它）。这里比的是**同一对实现跨轮比值**，
  不是两个 tag 的中位数相减。
· 结果落 `<卡>/runs/paired/<日期>.jsonl`（append-only；`**/runs/` 已被 gitignore）。

用法：
    loop.py -C <卡> paired --control <tag> --candidate <tag>
    loop.py -C <卡> paired --control base-cfg --candidate bk32 --rounds 4 --json
退出码：0 improved / 1 未改进（inconclusive 或 harmful）/ 2 用法或环境错误。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_ENGINE_DIR = Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))     # `-I` 时脚本目录不在 sys.path

from _loader import REPO_ROOT, sibling

DEFAULT_ROUNDS = 4
DEFAULT_NOISE_PCT = 2.0
DEFAULT_MAX_REGRESSION_PCT = 5.0
MAX_HCU_PCT = 20.0            # 与 scripts/bench_abba.sh / DISPATCH-19 §2 同门槛

CLAIMABLE_MODES = ("event_isolated", "event_batched")


# ---------------------------------------------------------------- 卡片访问

def _json_ok(a) -> bool:
    return sibling("selfdev").json_flag(a)


def _card_mod():
    return sibling("card")


def _nextstep():
    return sibling("nextstep")


def _caliber():
    try:
        return sibling("caliber")
    except Exception:                              # noqa: BLE001
        return None


def _load_json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _variants(card) -> set:
    """这张卡现在能跑的变体名（唯一实现：nextstep.implementable_variants）。"""
    try:
        return set(_nextstep().implementable_variants(Path(card)))
    except Exception:                              # noqa: BLE001
        return set()


def resolve_variant(card, tag) -> tuple:
    """tag（候选 id 或变体名）→ (variant, 来源说明)。找不到返回 (None, why)。"""
    variants = _variants(card)
    try:
        cands = _card_mod().load_candidates(card)
    except Exception:                              # noqa: BLE001
        cands = {}
    for c in cands.get("candidates") or []:
        if isinstance(c, dict) and str(c.get("id")) == str(tag):
            v = c.get("variant")
            if v:
                return str(v), "候选 %s 的 variant=%s" % (tag, v)
            return None, "候选 %s 没声明 variant" % tag
    if str(tag) in variants:
        return str(tag), "已经是实现变体名"
    return None, ("%r 既不是候选 id（没有声明 variant），也不在实现变体里"
                  "（可选：%s）" % (tag, ", ".join(sorted(variants)[:8]) or "无"))


# ---------------------------------------------------------------- bench 命令

def _bench_cmd(card, base_v, cand_v, rounds, shape=None, measure_mode=None):
    """按卡的 bench_args 拼一条 ab.py 命令。

    `--base` / `--rounds` / `--variants` 由配对自己给；卡里同名参数摘掉，
    避免同一个参数出现两次（loop.py run 踩过：卡里 --rounds 3 静默覆盖 CLI 的 8）。
    """
    defaults = { }
    try:
        defaults = (_card_mod().load_candidates(card).get("defaults") or {})
    except Exception:                              # noqa: BLE001
        defaults = {}
    bench = Path(card) / str(defaults.get("bench", "bench/ab.py"))
    if not bench.is_file():
        return None, "卡没有 A/B 适配器：%s" % bench
    args = [str(x) for x in (defaults.get("bench_args") or [])]
    # 摘掉会被配对覆盖的键（key + value）
    drop_keys = {"--base", "--variants", "--rounds"}
    kept, i = [], 0
    while i < len(args):
        if args[i] in drop_keys:
            i += 2
            continue
        kept.append(args[i])
        i += 1
    cmd = [sys.executable, str(bench), "--json", "{json}", "--rounds", str(rounds),
           *kept, "--base", str(base_v), "--variants", str(cand_v)]
    if shape and "--shape" not in kept and "--shapes" not in kept:
        cmd += ["--shape", str(shape)]
    if measure_mode and "--measure-mode" not in kept:
        cmd += ["--measure-mode", str(measure_mode)]
    return cmd, None


# ---------------------------------------------------------------- 环境指纹

def _env_sample(gpu):
    """窗口指纹：HCU 占用率 + sclk。读不到就写 None（**不编数**）。"""
    cal = _caliber()
    if cal is None:
        return {"hcu": None, "sclk_mhz": None, "source": "caliber 不可用"}
    hcu = sclk = None
    try:
        hcu = cal.hcu_sample(gpu)
    except Exception:                              # noqa: BLE001
        hcu = None
    try:
        sclk = cal.sclk_mhz(gpu)
    except Exception:                              # noqa: BLE001
        sclk = None
    return {"hcu": hcu, "sclk_mhz": sclk,
            "source": "caliber.hcu_sample/sclk_mhz" if hcu is not None or sclk
                      else "读不到（不猜）"}


def _busy(env) -> tuple:
    """(contended, why)。HCU 读不到时**不当作干净**，只标 unknown。"""
    hcu = env.get("hcu")
    if hcu is None:
        return None, "HCU 读不到 —— 窗口洁净度未知（不猜干净）"
    try:
        v = float(str(hcu).strip().rstrip("%"))
    except ValueError:
        return None, "HCU 读不到数值：%r" % (hcu,)
    if v >= MAX_HCU_PCT:
        return True, "HCU=%.1f%% ≥ %.0f%% —— 窗口被占，配对测量不可用" % (v, MAX_HCU_PCT)
    return False, ""


# ---------------------------------------------------------------- 单轮测量

def _one_round(card, control_v, cand_v, round_no, args):
    """跑一轮。奇数轮 control→candidate（base=control），偶数轮反过来。

    返回 {"round", "order", "cases":[{shape, control_ms, cand_ms, ratio}], ...}
    或 {"round", "error"}。
    """
    order = "AB" if round_no % 2 == 1 else "BA"      # AB=control 先测
    base_v, other_v = ((control_v, cand_v) if order == "AB"
                       else (cand_v, control_v))
    cmd, why = _bench_cmd(card, base_v, other_v, args["rounds"],
                          shape=args.get("shape"),
                          measure_mode=args.get("measure_mode"))
    if cmd is None:
        return {"round": round_no, "order": order, "error": why}
    fd, tmp = tempfile.mkstemp(suffix=".json", prefix="paired-r%d-" % round_no)
    os.close(fd)
    try:
        cmd = [tmp if x == "{json}" else x for x in cmd]
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=args["timeout"])
        if cp.returncode != 0:
            tail = ((cp.stdout or "") + (cp.stderr or "")).strip().splitlines()[-3:]
            return {"round": round_no, "order": order, "command": " ".join(cmd),
                    "error": "ab.py rc=%d：%s" % (cp.returncode, " / ".join(tail))}
        ab = _load_json(tmp)
        if not isinstance(ab, dict) or not ab.get("runs"):
            return {"round": round_no, "order": order, "command": " ".join(cmd),
                    "error": "ab.py 没产出 runs"}
    except subprocess.TimeoutExpired:
        return {"round": round_no, "order": order, "error": "ab.py 超时（%ss）"
                % args["timeout"]}
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    cases = []
    for row in ab.get("runs") or []:
        vs = row.get("variants") or []
        if not vs or vs[0].get("ms") is None or row.get("base_ms") is None:
            continue
        first, second = row["base_ms"], vs[0]["ms"]
        if order == "AB":
            control_ms, cand_ms = first, second
        else:
            control_ms, cand_ms = second, first
        cases.append({
            "shape": (_shape_name(row.get("shape"))
                      or _shape_name(ab.get("shape"))),
            "control_ms": control_ms, "candidate_ms": cand_ms,
            "ratio": (control_ms / cand_ms) if cand_ms else None,
            "first_ms": first, "second_ms": second,
        })
    return {"round": round_no, "order": order, "cases": cases,
            "measure_mode": ab.get("measure_mode"),
            "command": " ".join(cmd), "iters": (ab.get("caliber") or {}).get("iters")}


# ---------------------------------------------------------------- 判定

def _shape_name(x):
    """从 `shape` 字段取一个可读名字。**两种形态都合法**：
    · dict —— 本仓大部分卡（`{"shape": "...", "_name": "pub-2048", "params": {...}}`）；
    · str  —— ab.py 只回形状名的卡（实测 op-moe-layer-l1 的 `runs[].shape` 是 dict，
      但 `ab["shape"]` 是字符串 → 原实现 `.get` 直接 AttributeError，paired 整条命令崩）。
    2026-12-05 修：不许它把 ABBA 复测门变成不可用。
    """
    if isinstance(x, dict):
        return x.get("shape") or x.get("_name") or x.get("name")
    if isinstance(x, str):
        return x or None
    return None


def assess(rounds_data, noise_pct, max_regression_pct) -> dict:
    """四轮 AB/BA → verdict。**四轮全过才 improved**；每 case 独立退化门。"""
    noise = float(noise_pct) / 100.0
    if not 0 <= noise < 1:
        return {"status": "error", "reason": "noise_pct 必须在 [0,100)"}
    limit = float(max_regression_pct) / 100.0
    by_round, differences, controls, cands = {}, [], [], []
    guards_ok = True
    guard_fail = []
    for rd in rounds_data:
        if rd.get("error"):
            return {"status": "error", "reason": "第 %s 轮失败：%s"
                    % (rd.get("round"), rd["error"]), "rounds": rounds_data}
        for c in rd.get("cases") or []:
            ratio = c["ratio"]
            if ratio is None:
                guards_ok = False
                guard_fail.append("%s 比值缺失" % rd.get("order"))
                continue
            # 每 case 独立退化门：candidate 比 control 慢超 limit 就不算 improved
            case_ok = (c["candidate_ms"] <= c["control_ms"] * (1.0 + limit))
            guards_ok = guards_ok and case_ok
            if not case_ok:
                guard_fail.append("%s %s 退化 %.2f%% > %.1f%%"
                                  % (rd.get("order"), c.get("shape"),
                                     (ratio - 1.0) * 100.0 if ratio < 1 else 0.0,
                                     max_regression_pct))
            by_round.setdefault(rd["round"], []).append(ratio)
            differences.append(c["control_ms"] - c["candidate_ms"])
            controls.append(c["control_ms"])
            cands.append(c["candidate_ms"])
    if not by_round:
        return {"status": "error", "reason": "四轮都没有可用的 case（ab.py 没出数）",
                "rounds": rounds_data}
    round_speedups = []
    for r in sorted(by_round):
        ratios = by_round[r]
        round_speedups.append(sum(ratios) / len(ratios))   # 每轮 case 等权（单形状）
    gate = 1.0 / (1.0 - noise)
    passed = [s > gate for s in round_speedups]
    improved = bool(guards_ok) and all(passed)
    harmful = all(s < 1.0 - noise for s in round_speedups)
    if improved:
        status, verdict = "improved", "beneficial"
    elif harmful:
        status, verdict = "harmful", "harmful"
    else:
        status, verdict = "inconclusive", "inconclusive"
    median = sorted
    return {
        "status": status, "verdict": verdict, "improved": improved,
        "rounds_required": DEFAULT_ROUNDS, "rounds_run": len(round_speedups),
        "round_speedups": round_speedups,
        "round_pass": passed, "noise_gate_speedup": gate,
        "noise_pct": float(noise_pct),
        "max_regression_pct": float(max_regression_pct),
        "case_regression_guards_passed": bool(guards_ok),
        "guard_failures": guard_fail,
        "control_ms_median": median(controls)[len(controls) // 2] if controls else None,
        "candidate_ms_median": median(cands)[len(cands) // 2] if cands else None,
        "difference_ms_median": median(differences)[len(differences) // 2]
                                 if differences else None,
        "scope": "四轮 AB/BA 交替；四轮全过噪声门才算 improved，不是多数票",
    }


# ---------------------------------------------------------------- 落盘

def _paired_dir(card) -> Path:
    d = Path(card) / "runs" / "paired"
    d.mkdir(parents=True, exist_ok=True)
    return d


def append_paired(card, rec) -> Path:
    p = _paired_dir(card) / (time.strftime("%Y%m%d") + ".jsonl")
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return p


# ---------------------------------------------------------------- 命令实现

def _warn(msg):
    print("⚠ " + msg, file=sys.stderr)


def cmd_paired(a) -> int:
    card = Path(a.card)
    control_tag = str(getattr(a, "control", "") or "")
    candidate_tag = str(getattr(a, "candidate", "") or "")
    rounds = int(getattr(a, "rounds", DEFAULT_ROUNDS) or DEFAULT_ROUNDS)
    noise = float(getattr(a, "noise_pct", DEFAULT_NOISE_PCT) or DEFAULT_NOISE_PCT)
    limit = float(getattr(a, "max_regression_pct", DEFAULT_MAX_REGRESSION_PCT)
                  or DEFAULT_MAX_REGRESSION_PCT)
    _sd = sibling("selfdev")
    json_out = _sd.json_flag(a)

    def _fail(why, rc=2):
        print("拒绝配对测量：%s" % why)
        if _json_ok(a):
            sibling("selfdev").emit_contract({"ok": False, "action": "paired",
                                              "reason": why})
        return rc

    if not control_tag or not candidate_tag:
        return _fail("--control 与 --candidate 必填")
    if control_tag == candidate_tag:
        return _fail("--control 与 --candidate 是同一个 tag —— 配对没有对象")
    if rounds != DEFAULT_ROUNDS:
        # 允许 >4（更严）；<4 拒绝：hygon 的配对门就是四轮，少于四轮不是配对测量。
        if rounds < DEFAULT_ROUNDS:
            return _fail("配对测量至少 %d 轮（当前 --rounds %d）。少于四轮不构成配对门："
                         "AB/BA 交替的意义就在于覆盖顺序效应" % (DEFAULT_ROUNDS, rounds))
    control_v, why_c = resolve_variant(card, control_tag)
    if control_v is None:
        return _fail("control：%s" % why_c)
    candidate_v, why_d = resolve_variant(card, candidate_tag)
    if candidate_v is None:
        return _fail("candidate：%s" % why_d)
    if control_v == candidate_v:
        return _fail("control 与 candidate 解析到同一个变体 %r —— 配对没有对象"
                     % control_v)

    gpu = str(os.environ.get("OPS_GPU") or
              (_card_mod().load_candidates(card).get("defaults") or {}).get("gpu") or "0")
    env_before = _env_sample(gpu)
    contended, cwhy = _busy(env_before)
    if contended and not getattr(a, "allow_busy", False):
        # FIX10：与 run 的快速拒测同语义 —— 给稳定 rule_id + 可执行 retry_hint +
        # retry_after_s，并写窗口标记让 next/status/任务卡也能看到「等 GPU 窗口」。
        _gw = sibling("gpu_window")
        if _gw is not None:
            try:
                _gw.write_mark(card, kind="paired_busy",
                               samples=[env_before.get("hcu")], device=gpu,
                               reason=cwhy)
                _hint = _gw.retry_text(threshold=_gw.CONTENTION_PCT)
                _ra = _gw.retry_after_s()
            except Exception:                        # noqa: BLE001
                _hint, _ra = "", 60
        else:
            _hint, _ra = "", 60
        return _fail("[gpu.busy] %s；retry_hint=%s；retry_after_s=%d"
                     "（确实要跑加 --allow-busy，并在记录里标 contended）"
                     % (cwhy, _hint, _ra))
    if contended is None:
        _warn(cwhy)
    if env_before.get("hcu") is not None:
        print("窗口指纹：HCU=%s sclk=%s MHz（GPU %s）"
              % (env_before.get("hcu"), env_before.get("sclk_mhz"), gpu))

    args = {"rounds": int((_card_mod().load_candidates(card).get("defaults") or {})
                          .get("rounds") or 3),
            "shape": getattr(a, "shape", None),
            "measure_mode": getattr(a, "measure_mode", None),
            "timeout": int(getattr(a, "timeout", 600) or 600)}
    print("配对测量：%s(control=%s) vs %s(candidate=%s)，%d 轮 AB/BA，"
          "噪声门 %.1f%%，每 case 退化上限 %.1f%%"
          % (control_tag, control_v, candidate_tag, candidate_v, rounds, noise, limit))
    rounds_data = []
    for r in range(1, rounds + 1):
        rd = _one_round(card, control_v, candidate_v, r, args)
        rounds_data.append(rd)
        if rd.get("error"):
            print("  r%d %s ✗ %s" % (r, rd["order"], rd["error"]))
            continue
        tag = "  r%d %s" % (r, rd["order"])
        for c in rd["cases"]:
            print("%s  control=%.5f  candidate=%.5f  ratio=%.4f  %s"
                  % (tag, c["control_ms"], c["candidate_ms"], c["ratio"],
                     c.get("shape") or ""))
    env_after = _env_sample(gpu)
    verdict = assess(rounds_data, noise, limit)
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card.name,
        "control": control_tag, "control_variant": control_v,
        "candidate": candidate_tag, "candidate_variant": candidate_v,
        "rounds": rounds_data, "assessment": verdict,
        "measure_mode": next((x.get("measure_mode") for x in rounds_data
                              if x.get("measure_mode")), None),
        "env": {"gpu": gpu, "before": env_before, "after": env_after},
        "contended": contended,
        "apps": "rivet",
        "git_head": _git_head(),
    }
    rec.pop("apps", None)
    path = append_paired(card, rec)
    if json_out:
        _sd.emit_contract({"ok": bool(verdict.get("improved")), "action": "paired",
                           "control": control_tag, "candidate": candidate_tag,
                           "status": verdict.get("status"),
                           "improved": verdict.get("improved"),
                           "round_speedups": verdict.get("round_speedups"),
                           "noise_gate_speedup": verdict.get("noise_gate_speedup"),
                           "path": str(path)})
        return 0 if verdict.get("improved") else 1
    print()
    print("四轮比值：%s（噪声门 >%.4f）"
          % (" ".join("%.4f" % s for s in verdict.get("round_speedups") or []),
             verdict.get("noise_gate_speedup") or 0))
    print("判定：%s —— %s" % (verdict.get("status"), verdict.get("scope", "")))
    if verdict.get("status") == "improved":
        print("✓ 四轮全过：%s 比 %s 显著更快（可作 claim 的配对证据）"
              % (candidate_tag, control_tag))
    elif verdict.get("status") == "harmful":
        print("✗ 四轮全部更慢：%s 在配对门下属退化" % candidate_tag)
    else:
        print("· 未过配对门（四轮不齐或落噪声内）—— 不许写成 improved")
    if verdict.get("guard_failures"):
        print("  退化门失败：%s" % "；".join(verdict["guard_failures"]))
    print("记录：%s" % path)
    return 0 if verdict.get("improved") else 1


def _git_head():
    try:
        cp = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True, timeout=10)
        return (cp.stdout or "").strip() or None
    except Exception:                              # noqa: BLE001
        return None


__all__ = ["cmd_paired", "assess", "resolve_variant", "append_paired",
           "DEFAULT_ROUNDS", "DEFAULT_NOISE_PCT", "DEFAULT_MAX_REGRESSION_PCT"]
