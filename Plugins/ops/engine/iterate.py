#!/usr/bin/env python3
"""工作流反转的 driver：agent 只写实现，测量/判定/记账由引擎做。

对应 `updates/handoff/HANDOFF-2026-11-28-workflow-inversion-roadmap.md` 的
P3.2（driver）与 P3.3（反馈通道）：

    python3 -I Plugins/ops/engine/iterate.py -C <卡目录> iterate --max-rounds N \
        --agent-cmd "<shell 命令>" [--tag <候选id>] [--dry-run] [--artifacts <根>]

每轮：
  1. 渲染 prompt（第一次是初始 prompt；之后带上一轮 IterationRecord 的**结构化**反馈）；
  2. 把 prompt 从 stdin 喂给 `--agent-cmd`，stdout 只当「改了什么」留痕 ——
     **本文件不从 agent 的输出里解析任何数字**（测量权在引擎）；
  3. 引擎测量：`loop.py run <tag> --bench-std <run根>/results/bench_std.json`；
  4. 引擎审计：`loop.py claim --tag ...`，解析 PASS/FAIL；
  5. 判定 KEEP / REVERT / NEUTRAL：
       - 精度失败（claim FAIL，且失败项是 accuracy/精度类）→ REVERT；
         证据缺失（evidence）→ NEUTRAL（卡的证据链缺陷，不是 agent 的错）
       - claim PASS 且 delta < -1.5% → KEEP
       - 其余 → NEUTRAL（包括「性能回退但结构变了」：不据此 REVERT）
  6. 追加一条 IterationRecord 到 `<run根>/runs/loop/iterate-<ts>.jsonl`。

失败不静默：agent 非零退出 / 超时（默认 1800s）→ 记 REVERT 并继续；
连续 3 次失败（agent、引擎 run、claim 找不到记录都算）→ 停。

`--dry-run` 不调 agent、不跑 run、不写任何文件，只打印将要渲染的 prompt 与前 N 轮计划。

设计约束（刻意不做的事）：
  - 不修改卡片、candidates.yaml、账本；唯一写的是本 driver 自己的 IterationRecord。
  - IterationRecord 刻意**不用**顶层 `tag` / `skv` 字段：`loop.py` 的 `read_records`
    会 glob 同目录的 `*.jsonl`，用 `tag` 会让 `claim --tag <候选id>` 误审到这条
    迭代记录。改用 `candidate` / `variant`，与实验记录的命名空间隔开。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import time
from pathlib import Path

#: 本 driver 只读引擎模块；不要让 import 顺手改写 `__pycache__`（.pyc 不在交付里）。
sys.dont_write_bytecode = True

ENGINE_DIR = Path(__file__).resolve().parent
LOOP = ENGINE_DIR / "loop.py"

#: KEEP 的门槛（相对 base 的降幅）。噪声底按路线图 P5 取 1.5%。
KEEP_DELTA = -0.015
DEFAULT_TIMEOUT = 1800
MAX_CONSECUTIVE_FAILURES = 3

#: D1（PLAN-THIN-AND-DEEP §3）：默认 8 轮 = 「连续 8 轮无人工介入」的目标值。
#: `--max-rounds 0` = 跑到自然停（plateau / NO_WORK / impl_fails），
#: 用一个硬上限防死循环（真停了的状态不会跑到这里，这里只兜底）。
DEFAULT_MAX_ROUNDS = 8
MAX_ROUNDS_HARD_CAP = 100
PLATEAU_ROUNDS = 3


def rounds_budget(n: int) -> int:
    """`--max-rounds N`（N<=0 表示自然停）→ 本轮最多跑几轮。"""
    return n if n > 0 else MAX_ROUNDS_HARD_CAP


def is_plateau(verdicts) -> bool:
    """连续 PLATEAU_ROUNDS 轮没有 KEEP ⇒ 平台期（NO_WORK 也计入非 KEEP）。"""
    tail = list(verdicts)[-PLATEAU_ROUNDS:]
    return len(tail) >= PLATEAU_ROUNDS and all(v != "KEEP" for v in tail)
#: 只认**精度**类失败。`evidence` 曾经混进来 —— 把「卡没有 vendor 基线」
#: 误判成「实现精度坏了」，好结果被回滚（DISPATCH-9 §2）。
ACCURACY_MARKERS = ("accuracy", "精度", "maxdiff", "ulp")

#: 结构化反馈块里**只放**这些字段（路线图 3.3）。顺序即渲染顺序。
FEEDBACK_FIELDS = (
    "round", "verdict", "cand_ms", "base_ms", "vs_ref", "utilization",
    "gate", "acc", "claim", "refuted_directions",
)


# ------------------------------------------------------------------ 引擎模块加载

def _engine(name):
    """按路径加载 engine/ 下的兄弟模块（`-I` 下脚本目录不在 sys.path）。

    与 loop.py / floor.py 的 `_engine` 同一套键，先挂 sys.modules 再 exec，
    避免模块级缓存分裂成两份。
    """
    key = "_ops_engine_" + name
    if key in sys.modules:
        return sys.modules[key]
    import importlib.util
    spec = importlib.util.spec_from_file_location(key, str(ENGINE_DIR / (name + ".py")))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ 卡片 / 记录

def load_candidates(card):
    """复用 card.load_candidates（含 overlay 合并与归一化）。"""
    return _engine("card").load_candidates(card)


def _candidate_list(cands):
    return [c for c in (cands.get("candidates") or []) if isinstance(c, dict)]


def next_pending(cands, card, used=()):
    """下一条**可派**候选：pending + 有 variant + 变体未实现 + 本轮未派过。

    iterate.py 之前把 `--tag`（或第一条 pending）固定给所有轮次，于是同一条候选
    做完之后 r2/r3 没新事可做（实测 2026-11-30：r2 空转 1800s 超时）。
    未显式给 `--tag` 时按这个函数逐轮轮换。
    """
    used = {str(x) for x in (used or ())}
    impl = None
    for c in _candidate_list(cands):
        if str(c.get("status") or "pending") != "pending":
            continue
        if str(c.get("id") or "") in used:
            continue
        v = str(c.get("variant") or "")
        if not v:
            continue
        if impl is None:
            try:
                from backends import implemented_variants
                impl = implemented_variants(card)
            except Exception:                            # noqa: BLE001
                impl = set()
        if v not in impl:
            return c
    return None


def pick_candidate(cands, tag):
    """按 --tag 选候选；没给就取第一条 pending（再退化到第一条）。"""
    cs = _candidate_list(cands)
    if tag:
        for c in cs:
            if c.get("id") == tag:
                return c
        return None
    for c in cs:
        if str(c.get("status") or "pending") == "pending":
            return c
    return cs[0] if cs else None


def refuted_directions(cands, loop_records):
    """已证伪/已封的方向 + 记录里 falsified=true 的方向，去重保序。"""
    out = []
    for d in (cands.get("directions") or []):
        if not isinstance(d, dict) or not d.get("id"):
            continue
        try:
            n = int(d.get("refutes") or 0)
        except (TypeError, ValueError):
            n = 0
        if str(d.get("status") or "") in ("refuted", "exhausted") or n > 0:
            out.append(str(d["id"]))
    for r in loop_records:
        if r.get("falsified") and r.get("direction"):
            out.append(str(r["direction"]))
    seen, uniq = set(), []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq


def engine_records_dir(card):
    """loop.py 的权威账本目录。

    本仓库的这一版 loop.py 已把运行时数据搬到
    `.artifacts/<arm>/<op>_<run>/runs/loop/`（`loop.artifact_dir`），
    不再是 `<card>/runs/loop`。分辨率依赖 `$OPS_ARM` / `$OPS_RUN_ID` / cwd，
    所以**必须复用引擎自己的函数**，不能在这里复刻一套 —— 复刻就会在
    不同 cwd 下和 run/claim 看到两个账本。
    """
    try:
        return Path(_engine("loop").artifact_dir(Path(card))) / "runs" / "loop"
    except Exception:                                  # noqa: BLE001
        return Path(card) / "runs" / "loop"             # 只装 loop.py 的旧布局兜底


def _record_keys(card):
    """当前账本记录的 (路径, 内容) 集合 —— 用于求"这一轮新增了哪些记录"。

    不能用 `after[before:]` 位置切片：账本按文件名排序，引擎把新记录追加到
    **已有的** `<date>.jsonl` 中段，而 iterate 自己的 `iterate-*.jsonl` 排在后面
    —— 切片会漏掉引擎新记录（实测 2026-11-30：轮 3 的 -85% 记录被整条丢弃，
    驱动报"引擎 run 没产出本候选的记录"）。
    """
    import json as _json
    out = set()
    for path, rec in read_loop_records(card):
        try:
            out.add((str(path), _json.dumps(rec, sort_keys=True, ensure_ascii=False)))
        except (TypeError, ValueError):
            continue
    return out


def _new_records(before_keys, card):
    """(before 之后新增的 [(path, record)])。"""
    return [(path, rec) for path, rec in read_loop_records(card)
            if (str(path), __import__("json").dumps(rec, sort_keys=True, ensure_ascii=False))
            not in before_keys]


def _launch_agent(cmd, prompt, timeout, cwd):
    """跑 agent，并在超时时**杀掉整个进程组**。

    `subprocess.run(timeout=)` 只杀直接子进程（`su`），孙进程 `claude` 会变成
    孤儿继续改工作区 —— 实测 2026-11-30 轮 2：超时后 claude 又跑了 27 分钟、
    改了 `_common.py`，把轮 3 的数字污染成"轮 2 的余功"。
    """
    import os as _os
    import signal as _sig
    import subprocess as _sp
    p = _sp.Popen(cmd, shell=True, stdin=_sp.PIPE, stdout=_sp.PIPE,
                  stderr=_sp.PIPE, text=True, cwd=str(cwd), start_new_session=True)
    try:
        out, err = p.communicate(prompt, timeout=timeout)
        return p.returncode, out, err, False
    except _sp.TimeoutExpired:
        try:
            _os.killpg(_os.getpgid(p.pid), _sig.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                p.kill()
            except OSError:
                pass
        try:
            out, err = p.communicate(timeout=30)
        except _sp.TimeoutExpired:
            out, err = "", ""
        return None, out, err, True


def read_loop_records(card):
    """读引擎账本目录下的 `*.jsonl`（loop.py 的实验记录）。

    返回 [(path, record)]。坏行跳过（与 loop.py::read_records 同口径）。
    """
    d = engine_records_dir(card)
    out = []
    if not d.is_dir():
        return out
    # **也要读 noise/**：噪声轮是「测了但判不了」，不是「没测」。漏掉它们会让
    # iterate 把真测量报成 REVERT/SKIPPED（2026-12-01 冒烟实测，MAD 8~12%）。
    files = sorted(list(d.glob("*.jsonl")) + list((d / "noise").glob("*.jsonl")))
    for f in files:
        try:
            lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                out.append((f, json.loads(line)))
            except json.JSONDecodeError:
                pass
    return out


def read_prev_iteration(record_dir):
    """上一个 IterationRecord：本目录 `iterate-*.jsonl` 的最后一条。

    只认本 driver 写的记录（`record_kind == "iteration"`），避免和实验记录混淆。
    """
    last = None
    d = Path(record_dir)
    if not d.is_dir():
        return None
    for f in sorted(d.glob("iterate-*.jsonl")):
        try:
            lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("record_kind") == "iteration":
                last = r
    return last


def _append_record(record_dir, filename, rec, card_dir=None):
    d = Path(record_dir)
    d.mkdir(parents=True, exist_ok=True)
    f = d / filename
    with f.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    # DISPATCH-13 §1：**所有**分支（超时 / rc≠0 / 无实现 / 正常）都要写台账，
    # 所以放在这个公共出口里，而不是只在正常分支加一句。
    if card_dir is not None:
        try:
            from ledger import append_round
            append_round(card_dir, rec)
        except Exception as e:                            # noqa: BLE001
            print("[ledger] 写入失败（不影响本轮）：%s: %s"
                  % (type(e).__name__, e), file=sys.stderr)
    return f


def feedback_from(prev):
    """从上一轮 IterationRecord 抽出 3.3 要求的字段。"""
    if not prev:
        return None
    fb = {k: prev.get(k) for k in FEEDBACK_FIELDS}
    fb["acc"] = prev.get("acc") or {}
    fb["refuted_directions"] = prev.get("refuted_directions") or []
    return fb


def _placeholder_feedback(round_no):
    """dry-run 里第 2..N 轮的反馈占位：**明确标成未测量**，不伪造数字。"""
    return {
        "_dry_run_placeholder": True,
        "note": "runtime 时这里会是第 %d 轮的引擎实测记录" % (round_no - 1),
        "round": round_no - 1, "verdict": "PENDING", "cand_ms": None,
        "base_ms": None, "vs_ref": None, "utilization": None, "gate": None,
        "acc": {}, "claim": None, "refuted_directions": [],
    }


def render_prompt(card, cand, run_root, round_no, fb, refuted, what_changed=None):
    """渲染本轮 prompt。**文本在 instrument/prompts/student.md**，这里只填上下文。"""
    from instrument import render
    from prompt import _candidate_block
    tag = (cand or {}).get("id")
    task_lines = [
        "- 卡目录：`%s`" % Path(card),
        "- 工作目录（run 根）：`%s`" % Path(run_root),
        "- 形状档位：见 `%s/shapes.yaml`" % Path(card),
    ]
    if (cand or {}).get("means"):
        task_lines.append("- 候选说明：%s" % str(cand["means"]).strip())
    if fb is None:
        fb_block = "## 上一轮（结构化记录）\n\n（无：这是第 1 轮。）\n"
    else:
        fb_block = ("## 上一轮（结构化记录）\n```json\n%s\n```\n"
                    % json.dumps(fb, ensure_ascii=False, indent=2))
        if what_changed:
            fb_block += ("\n上一轮你报告的改动（未解析、仅作参考）：\n\n> "
                         + "\n> ".join(str(what_changed).splitlines()) + "\n")
    ref_block = ("## 已证伪方向（refuted_directions，不要重复试）\n"
                 + ("\n".join("- `%s`" % x for x in refuted) if refuted else "（无）") + "\n")
    # 每轮只装一件事（D2）：任务块由 task_split 生成；算不出来就留空，不拖垮整轮。
    try:
        from task_split import next_task
        task_block = next_task(Path(card), round_no, [], candidate=cand).get("prompt_block", "")
    except Exception:                                    # noqa: BLE001
        task_block = ""
    return render(
        "student",
        card_suffix=("：" + Path(card).name) if card else "",
        task_lines="\n".join(task_lines),
        task_block=task_block,
        candidate_block=_candidate_block(cand),
        feedback_block=fb_block,
        refuted_block=ref_block,
        round_block=("## 本轮\n实现候选 `%s` 的一个改动，然后退出。"
                     "标准输出写「改了什么」。" % tag) + "\n",
    )
def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ 引擎调用

def _tail(text, n=20):
    lines = (text or "").splitlines()
    return "\n".join(lines[-n:])


def run_experiment(card, tag, bench_std):
    """`loop.py run <tag> --bench-std <path>`。返回 (rc, stdout+stderr)。"""
    cmd = [sys.executable, "-I", str(LOOP), "-C", str(card), "run", tag,
           "--bench-std", str(bench_std)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True)
        return p.returncode, (p.stdout or "") + (p.stderr or ""), cmd
    except OSError as e:
        return 127, "%s: %s" % (type(e).__name__, e), cmd


def read_claim(card, tag, variant):
    """读 `loop.py claim --json`（**不解析中文文案**，AUDIT-STRUCTURE S1）。

    tag 是候选 id，记录里是变体名；先按 id 问，`found=false` 再按变体名问。
    返回 (status, failing_keys, no_record, output)。
    """
    attempts = [tag]
    if variant and variant != tag:
        attempts.append(variant)
    out_all = []
    for i, t in enumerate(attempts):
        cmd = [sys.executable, "-I", str(LOOP), "-C", str(card), "claim",
               "--tag", str(t), "--json"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True)
        except OSError as e:
            return "UNKNOWN", [], True, "%s: %s" % (type(e).__name__, e)
        raw = (p.stdout or "") + (p.stderr or "")
        out_all.append(raw)
        d = {}
        for ln in (p.stdout or "").splitlines():
            ln = ln.strip()
            if ln.startswith("{"):
                try:
                    d = json.loads(ln)
                except ValueError:
                    d = {}
        if not d:
            return "UNKNOWN", [], True, "\n".join(out_all)
        if not d.get("found"):
            if i + 1 < len(attempts):
                continue
            return "FAIL", [], True, "\n".join(out_all)
        return (str(d.get("verdict") or "FAIL"),
                list(d.get("reasons") or []), False, "\n".join(out_all))
    return "UNKNOWN", [], True, "\n".join(out_all)


def floor_metrics(card, cand_ms):
    """达成率 / gate。用 engine/floor.py 的同一套判据，取不到就留 None。"""
    try:
        fl = _engine("floor")
        f = fl.resolve(Path(card))
        t_floor = getattr(f, "t_floor_us", None)
        if not t_floor or not cand_ms or cand_ms <= 0:
            return None, None
        t_act = float(cand_ms) * 1000.0
        remaining = t_act / float(t_floor) - 1.0
        return round(float(t_floor) / t_act, 4), fl.gate_of(remaining)[0]
    except Exception:                                  # noqa: BLE001
        return None, None


def _primary_acc(rec):
    acc = rec.get("acc") or {}
    node = {}
    if isinstance(acc, dict):
        if isinstance(acc.get("1"), dict):
            node = acc["1"]
        else:
            for v in acc.values():
                if isinstance(v, dict):
                    node = v
                    break
    return {
        "max_ulp": node.get("max_ulp"),
        "cosine": node.get("cosine"),
        "evidence_kind": rec.get("evidence_kind"),
    }


def _short_check(s):
    """claim 输出里检查项名与说明之间是大段空格；摘要只留检查项名。"""
    import re
    return re.split(r"\s{2,}", str(s).strip(), maxsplit=1)[0]


def _is_accuracy_failure(fails):
    for f in fails or []:
        low = str(f).lower()
        if any(m.lower() in low for m in ACCURACY_MARKERS):
            return True
    return False


def _report_ok(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size >= 200
    except OSError:
        return False


def _render_report_skeleton(card, out_path: Path, rec: dict):
    """用引擎已有的 write_report 兜底生成 report.md 骨架（DISPATCH-9 §3.2）。

    返回 (渲染成功?, 错误文本)。失败不算致命 —— 只记错误，
    「缺 report ⇒ KEEP 降 NEUTRAL」的判定照旧。
    """
    try:
        import importlib.util
        key = "_d9_loop"
        m = sys.modules.get(key)
        if m is None:
            spec = importlib.util.spec_from_file_location(key, str(LOOP))
            m = importlib.util.module_from_spec(spec)
            sys.modules[key] = m
            spec.loader.exec_module(m)
        src = dict(rec)
        src.setdefault("tag", rec.get("candidate") or rec.get("variant"))
        # loop 的 acc 形如 {qscale: {max_ulp, cosine, ...}}；迭代记录里的 acc
        # 是扁平摘要，过滤掉非行数据，避免 write_report 取 row.get 崩掉。
        src["acc"] = {k: v for k, v in (src.get("acc") or {}).items()
                      if isinstance(v, dict)}
        cmd = rec.get("command") or ""
        m.write_report(out_path, Path(card), src,
                       cmdline=cmd or "python3 -I Plugins/ops/engine/iterate.py "
                                      "-C %s iterate" % Path(card))
        return _report_ok(out_path), ""
    except Exception as e:                                   # noqa: BLE001
        return False, ("%s: %s" % (type(e).__name__, e))[:120]


def _completeness(run_root, rec, verdict, card=None, render_rec=None) -> dict:
    """DISPATCH-9 §3 的 report.md 硬门。**会更新 rec**，返回 completeness。

    - `run_root/report.md` 存在且 >= 200 字节才算合格交付；
    - KEEP 但没有合格 report → 降 NEUTRAL + `;NO_REPORT`（交付不完整不是
      REVERT：实现没坏，数字也保住了，只是不算完成）；
    - 不合格时由引擎兜底渲染骨架；渲染失败只记 `report_render_error`，
      上面的降级仍然成立。
    """
    report_path = Path(run_root) / "report.md"
    ok = _report_ok(report_path)
    comp = {"report": bool(ok), "deliverable": bool(rec.get("cand_ms"))}
    if verdict == "KEEP" and not ok:
        rec["verdict"] = "NEUTRAL"
        rec["claim"] = (rec.get("claim") or "") + ";NO_REPORT"
        rec["note"] = ("性能达标但缺 report.md —— 按题面要求不算完成"
                       "（不判 REVERT，只降为 NEUTRAL）")
    if not ok:
        rendered, err = _render_report_skeleton(
            card, report_path, render_rec if render_rec is not None else rec)
        if rendered:
            comp["report_rendered"] = True
        if err:
            comp["report_render_error"] = err
    rec["completeness"] = comp
    return comp


def decide_verdict(delta_frac, claim_status, claim_fails):
    """路线图 3.2 第 4 步。**只按这三条，不加别的规则。**"""
    if claim_status == "FAIL" and _is_accuracy_failure(claim_fails):
        return "REVERT"
    if claim_status == "PASS" and delta_frac is not None and delta_frac < KEEP_DELTA:
        return "KEEP"
    return "NEUTRAL"


# ------------------------------------------------------------------ 一轮

def _record_ref(path, rec):
    return {
        "file": str(path),
        "tag": rec.get("tag"),
        "ts": rec.get("ts"),
        "decision": rec.get("decision"),
        "reason": rec.get("reason"),
        "measure_mode": rec.get("measure_mode"),
        "impl": rec.get("impl"),
    }


def do_round(a, card, cand, run_root, record_dir, filename, round_no, prev):
    """跑一轮。返回 (rec, ok)，ok=False 计入连续失败。"""
    tag = (cand or {}).get("id")
    variant = (cand or {}).get("variant")
    loop_records = [r for _, r in read_loop_records(card)]
    refuted = refuted_directions(load_candidates(card), loop_records)
    fb = feedback_from(prev)
    prompt = render_prompt(card, cand, run_root, round_no, fb, refuted,
                           what_changed=(prev or {}).get("what_changed"))
    psha = sha256_text(prompt)

    base = {
        "record_kind": "iteration",
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "card": Path(card).name,
        "round": round_no,
        "max_rounds": a.max_rounds,
        "candidate": tag,
        "variant": variant,
        "prompt_sha256": psha,
        "refuted_directions": refuted,
    }

    # ---- 1) agent ----
    rc, a_out, a_err, timed_out = _launch_agent(a.agent_cmd, prompt, a.timeout, run_root)
    what_changed = a_out or ""
    # **超时不等于没成果**：opbench 那边同样的教训（timeout_with_deliverable）。
    # 实测 2026-11-30 d9b r1：agent 40 分钟超时，但 `kernels/vec4.hip` +
    # `vec4.so` + `_common.py` 都已落盘 —— 旧实现直接记 SKIPPED 并 return，
    # 压根没跑引擎。现在继续走到测量：有可跑实现就照常判定，只是 agent 标记 timed_out。
    if timed_out:
        print("[round %d] agent 超时 %ss，但继续测量已落盘的实现"
              % (round_no, a.timeout), flush=True)
    if rc != 0 and not timed_out:
        rec = dict(base, verdict="REVERT", cand_ms=None, base_ms=None,
                   vs_ref=None, utilization=None, gate=None, acc={},
                   claim="SKIPPED", what_changed=what_changed,
                   agent={"cmd": a.agent_cmd, "rc": rc, "timed_out": False,
                          "stderr_tail": _tail(a_err)})
        rec["record"] = None
        rec["error"] = "agent exited rc=%d" % rc
        _append_record(record_dir, filename, rec, card_dir=card)
        print("[round %d] REVERT  cand=- base=- claim=SKIPPED  (agent rc=%d)"
              % (round_no, rc), flush=True)
        if a_err:
            print("  stderr: " + _tail(a_err, 5).replace("\n", "\n          "),
                  flush=True)
        return rec, False

    # ---- 2) 引擎测量 ----
    before_keys = _record_keys(card)
    # 交付物按 opbench 契约放**调用者 cwd**（C 臂里就是 attempt 目录），
    # 不写卡目录 —— P2 要求卡目录不再出现运行时数据。
    bench_std = Path.cwd() / "results" / "bench_std.json"
    rc, run_out, run_cmd = run_experiment(card, tag, bench_std)
    new = _new_records(before_keys, card)
    match_set = {x for x in (tag, variant) if x}
    mine = [rec for _, rec in new if rec.get("tag") in match_set]
    rec_engine = mine[-1] if mine else None

    if rc != 0 or rec_engine is None:
        why = ("引擎 run rc=%d" % rc) if rc != 0 else "引擎 run 没产出本候选的记录"
        rec = dict(base, verdict="REVERT", cand_ms=None, base_ms=None,
                   vs_ref=None, utilization=None, gate=None, acc={},
                   claim="SKIPPED", what_changed=what_changed,
                   agent={"cmd": a.agent_cmd, "rc": rc, "timed_out": bool(timed_out),
                          "timeout_s": a.timeout, "stderr_tail": _tail(a_err)},
                   record=None,
                   command=" ".join(shlex.quote(x) for x in run_cmd),
                   bench_std=str(bench_std),
                   error=why, engine_tail=_tail(run_out))
        _append_record(record_dir, filename, rec, card_dir=card)
        print("[round %d] REVERT  cand=- base=- claim=SKIPPED  (%s)" % (round_no, why),
              flush=True)
        return rec, False

    cand_ms = rec_engine.get("cand_ms")
    base_ms = rec_engine.get("base_ms")
    delta_frac = None
    if isinstance(cand_ms, (int, float)) and isinstance(base_ms, (int, float)) and base_ms:
        delta_frac = (cand_ms - base_ms) / base_ms
    vs_ref = (base_ms / cand_ms) if (isinstance(cand_ms, (int, float)) and cand_ms
                                     and isinstance(base_ms, (int, float))) else None
    util, gate = floor_metrics(card, cand_ms)

    # ---- 3) 引擎审计 ----
    claim_status, claim_fails, no_record, claim_out = read_claim(card, tag, variant)
    if no_record:
        rec = dict(base, verdict="REVERT", cand_ms=cand_ms, base_ms=base_ms,
                   vs_ref=round(vs_ref, 4) if vs_ref else None,
                   delta_pct=(round(delta_frac * 100.0, 2) if delta_frac is not None else None),
                   utilization=util, gate=gate, acc=_primary_acc(rec_engine),
                   claim="FAIL", claim_reasons=[], claim_note="claim 找不到记录",
                   what_changed=what_changed,
                   agent={"cmd": a.agent_cmd, "rc": rc, "timed_out": False,
                          "stderr_tail": ""},
                   record=_record_ref(path_of(new, rec_engine), rec_engine),
                   command=" ".join(shlex.quote(x) for x in run_cmd),
                   bench_std=str(bench_std), impl=rec_engine.get("impl"),
                   error="claim: 没有记录")
        _append_record(record_dir, filename, rec, card_dir=card)
        print("[round %d] REVERT  cand=%s base=%s claim=FAIL(no record)"
              % (round_no, _f(cand_ms), _f(base_ms)), flush=True)
        return rec, False

    verdict = decide_verdict(delta_frac, claim_status, claim_fails)

    rec = dict(base, verdict=verdict, cand_ms=cand_ms, base_ms=base_ms,
               vs_ref=round(vs_ref, 4) if vs_ref else None,
               delta_pct=(round(delta_frac * 100.0, 2) if delta_frac is not None else None),
               utilization=util, gate=gate, acc=_primary_acc(rec_engine),
               claim=claim_status, claim_reasons=claim_fails,
               what_changed=what_changed,
               agent={"cmd": a.agent_cmd, "rc": rc, "timed_out": bool(timed_out),
                      "timeout_s": a.timeout, "stderr_tail": _tail(a_err)},
               record=_record_ref(path_of(new, rec_engine), rec_engine),
               command=" ".join(shlex.quote(x) for x in run_cmd),
               bench_std=str(bench_std), impl=rec_engine.get("impl"),
               engine_decision=rec_engine.get("decision"),
               # 冒烟暴露：iterate 记录原本不带 evidence_kind，下游只能回查
               # run 记录。这里原样透传引擎的判定依据。
               evidence_kind=rec_engine.get("evidence_kind"))

    # ---- 4) 交付完整性（DISPATCH-9 §3）：report.md 与数字并列硬交付 ----
    # 题面要求「报告」，只有数字没有 report.md 不算完成。引擎先用实测数据
    # 渲染骨架兜底；仍不合格就只把 KEEP 降 NEUTRAL（不 REVERT —— 实现没坏）。
    _completeness(run_root, rec, verdict, card=card,
                  render_rec=dict(rec,
                                  measure_mode=rec_engine.get("measure_mode"),
                                  significant=rec_engine.get("significant"),
                                  acc=rec_engine.get("acc") or rec.get("acc") or {},
                                  acc_ok=rec_engine.get("acc_ok"),
                                  tolerance=rec_engine.get("tolerance")))
    verdict = rec["verdict"]
    _append_record(record_dir, filename, rec, card_dir=card)
    suffix = ""
    if claim_status == "FAIL" and claim_fails:
        suffix = "(%s)" % ",".join(_short_check(f) for f in claim_fails)
    print("[round %d] %-7s cand=%s base=%s claim=%s%s"
          % (round_no, verdict, _f(cand_ms), _f(base_ms), claim_status, suffix),
          flush=True)
    return rec, True


def path_of(new_pairs, rec):
    for p, r in new_pairs:
        if r is rec:
            return p
    return None


def _f(v):
    return "%.4fms" % v if isinstance(v, (int, float)) else "-"


# ------------------------------------------------------------------ dry-run

def dry_run(a, card, cand, run_root, record_dir):
    prev = read_prev_iteration(record_dir)
    loop_records = [r for _, r in read_loop_records(card)]
    refuted = refuted_directions(load_candidates(card), loop_records)
    tag = (cand or {}).get("id")
    variant = (cand or {}).get("variant")
    # 交付物按 opbench 契约放**调用者 cwd**（C 臂里就是 attempt 目录），
    # 不写卡目录 —— P2 要求卡目录不再出现运行时数据。
    bench_std = Path.cwd() / "results" / "bench_std.json"

    print("== iterate 计划（dry-run，不调 agent、不跑 run、不写文件）==")
    print("card      : %s" % Path(card))
    print("candidate : %s (variant=%s, direction=%s)"
          % (tag, variant, (cand or {}).get("direction")))
    print("run root  : %s" % Path(run_root))
    print("records   : %s" % (Path(record_dir) / "iterate-<ts>.jsonl"))
    print("bench_std : %s" % bench_std)
    print("agent cmd : %s   (cwd=%s, stdin=prompt, timeout=%ss)"
          % (a.agent_cmd, Path(run_root), a.timeout))
    if a.max_rounds <= 0:
        print("max rounds: 自然停（plateau/NO_WORK/impl_fails），硬上限 %d；"
              "下面只展示前 %d 轮" % (MAX_ROUNDS_HARD_CAP, DEFAULT_MAX_ROUNDS))
    else:
        print("max rounds: %d" % a.max_rounds)
    print("prev iter : %s" % ("round %s / %s" % (prev.get("round"), prev.get("verdict"))
                              if prev else "none"))
    print("refuted   : %s" % (", ".join(refuted) if refuted else "(none)"))
    print()
    shown = a.max_rounds if a.max_rounds > 0 else DEFAULT_MAX_ROUNDS
    for r in range(1, shown + 1):
        fb = feedback_from(prev) if r == 1 else _placeholder_feedback(r)
        prompt = render_prompt(card, cand, run_root, r, fb, refuted,
                               what_changed=(prev or {}).get("what_changed"))
        print("--- round %d plan ---" % r)
        print("1. render prompt (sha256=%s)" % sha256_text(prompt)[:16])
        print("2. pipe prompt -> agent (stdout = what_changed, 不解析数字)")
        print("3. %s -I %s -C %s run %s --bench-std %s"
              % (sys.executable, LOOP, Path(card), tag, bench_std))
        print("4. %s -I %s -C %s claim --tag %s%s"
              % (sys.executable, LOOP, Path(card), tag,
                 (" (fallback --tag %s)" % variant) if variant and variant != tag else ""))
        print("5. verdict: REVERT if claim FAIL(accuracy/evidence_kind); "
              "KEEP if claim PASS and delta < %.1f%%; else NEUTRAL" % (KEEP_DELTA * 100))
        print("6. append IterationRecord -> %s" % (Path(record_dir) /
                                                   "iterate-<ts>.jsonl"))
        print()
        print("--- round %d prompt ---" % r)
        if r > 1:
            print("(dry-run 未执行 round %d，反馈块为占位；runtime 时是真实的"
                  " IterationRecord)" % (r - 1))
        print(prompt)
        print()
    return 0


# ------------------------------------------------------------------ CLI

def cmd_iterate(a):
    card = Path(a.card).resolve()
    if not card.is_dir():
        print("错误：卡目录不存在：%s" % card, file=sys.stderr)
        return 2
    cands = load_candidates(card)
    cand = pick_candidate(cands, a.tag)
    if cand is None:
        print("错误：%s 里没有候选%s"
              % (card / "candidates.yaml", (" %r" % a.tag) if a.tag else ""),
              file=sys.stderr)
        return 2
    if not cand.get("variant"):
        print("错误：候选 %r 没有声明 variant（loop.py run 会拒绝，"
              "先在 candidates.yaml 补 `variant:`）" % cand.get("id"), file=sys.stderr)
        return 2

    run_root = Path(a.artifacts).resolve() if a.artifacts else card
    # P2 之后账本在 .artifacts/<arm>/<op>_<id>/runs/loop/，必须与 run/claim 同源；
    # 直接写 <card>/runs/loop 会让 iterate 的记录和引擎的记录分裂成两处，
    # 而且卡目录会被写脏（P2 的 C2 就是查这个）。
    record_dir = engine_records_dir(card)

    if a.dry_run:
        return dry_run(a, card, cand, run_root, record_dir)

    # 非 dry-run：run 根必须存在（agent 要在里面工作）
    run_root.mkdir(parents=True, exist_ok=True)
    record_dir.mkdir(parents=True, exist_ok=True)
    filename = "iterate-%s.jsonl" % time.strftime("%Y%m%dT%H%M%S")

    print("iterate：card=%s candidate=%s variant=%s rounds=%s"
          % (card.name, cand.get("id"), cand.get("variant"),
             "natural (硬上限 %d)" % MAX_ROUNDS_HARD_CAP if a.max_rounds <= 0
             else a.max_rounds), flush=True)
    print("agent=%s cwd=%s timeout=%ss records=%s"
          % (a.agent_cmd, run_root, a.timeout, record_dir / filename), flush=True)

    consecutive_failures = 0
    verdicts = []
    natural = a.max_rounds <= 0
    budget = rounds_budget(a.max_rounds)
    prev = read_prev_iteration(record_dir)
    used = set()
    for r in range(1, budget + 1):
        if not a.tag:
            nxt = next_pending(cands, card, used)
            if nxt is None:
                print("[round %d] NO_WORK 队列里没有未实现且未派过的 pending 候选，停止"
                      % r, flush=True)
                break
            cand = nxt
        used.add(str(cand.get("id") or ""))
        rec, ok = do_round(a, card, cand, run_root, record_dir, filename, r, prev)
        prev = rec
        verdicts.append(rec.get("verdict"))
        if ok:
            consecutive_failures = 0
        else:
            consecutive_failures += 1
            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                print("连续 %d 次失败，停止（fail-closed）。记录：%s"
                      % (consecutive_failures, record_dir / filename), flush=True)
                return 1
        # `--max-rounds 0`：跑到自然停。NO_WORK 不是 KEEP，落在 plateau 里；
        # impl_fails 由上面的连续失败计数覆盖。
        if natural and (is_plateau(verdicts) or rec.get("verdict") == "NO_WORK"):
            print("自然停（%s），共 %d 轮。记录：%s"
                  % (rec.get("verdict") if rec.get("verdict") == "NO_WORK"
                     else "plateau", len(verdicts), record_dir / filename), flush=True)
            return 0
    print("完成 %d 轮。记录：%s" % (len(verdicts), record_dir / filename), flush=True)
    return 0


def build_parser():
    ap = argparse.ArgumentParser(
        prog="iterate.py",
        description="工作流反转 driver：agent 写实现，引擎测量/判定/记账（P3.2/P3.3）。")
    ap.add_argument("-C", "--card", required=True,
                    help="算子卡目录（含 candidates.yaml）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    it = sub.add_parser(
        "iterate", help="多轮：agent 改实现 -> 引擎 run -> claim -> 判定 -> 写记录")
    it.add_argument("--max-rounds", type=int, default=8, metavar="N",
                    help="最多跑 N 轮；默认 8（目标值）；0 = 跑到平台期为止")
    it.add_argument("--agent-cmd", required=True, metavar="CMD",
                    help="agent 子进程命令（prompt 从 stdin 喂入，stdout 只留痕）")
    it.add_argument("--tag", default=None,
                    help="候选 id（默认取第一条 pending 候选）")
    it.add_argument("--dry-run", action="store_true",
                    help="不调 agent、不跑 run、不写文件，只打印 prompt 与前 N 轮计划")
    it.add_argument("--artifacts", default=None, metavar="ROOT",
                    help="run 根（默认卡目录）；记录写 <ROOT>/runs/loop/，"
                         "bench_std 写 <ROOT>/results/bench_std.json")
    it.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, metavar="S",
                    help="单轮 agent 超时秒数（默认 %d）" % DEFAULT_TIMEOUT)
    return ap


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.cmd == "iterate":
        return cmd_iterate(a)
    ap.error("未知子命令 %r" % a.cmd)
    return 2


if __name__ == "__main__":
    sys.exit(main())
