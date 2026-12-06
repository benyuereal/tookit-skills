#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""迭代 driver：控制流 + CLI。

分层（一个模块一件事）：
    contract.py   IterationRecord / Backend / 判定与噪声策略
    prompt.py     给 agent 的结构化 prompt
    backends.py   FakeBackend / 真 backend（git + agent + loop.py）
    driver.py     iterate() 控制流 + CLI（本文件）

真正的测量与判定在 loop.py；本文件只决定「什么时候调谁、下一轮喂什么」。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# 直接执行本文件时，同目录的 contract/prompt/backends 需要可 import
sys.path.insert(0, str(Path(__file__).resolve().parent))

from contract import (  # noqa: E402
    Backend, IterationRecord, MAX_NOOP, MAX_PLATEAU, NOISE_FLOOR,
    TAMPER_PATHS, agent_changes, correctness_of_decision, decide_verdict,
    noise_floor_from,
)
from prompt import render_student_prompt  # noqa: E402
from backends import EngineEvaluator, FakeBackend, RealBackend  # noqa: E402  (re-export)

__all__ = [
    "Backend", "IterationRecord", "EngineEvaluator", "FakeBackend", "RealBackend",
    "agent_changes", "correctness_of_decision", "decide_verdict", "noise_floor_from",
    "render_student_prompt", "iterate", "real_rounds", "repo_records_dir", "main",
    "NOISE_FLOOR", "MAX_NOOP", "MAX_PLATEAU",
]


def repo_records_dir(ws) -> Path:
    """记录默认落到**仓库级** .artifacts/driver/records/（R4）。"""
    env = os.environ.get("OPS_RECORDS_DIR")
    if env:
        return Path(env)
    p = Path(ws).resolve()
    for q in [p, *p.parents]:
        if (q / "Plugins/ops/engine/loop.py").is_file() and ".artifacts" not in q.parts:
            return q / ".artifacts" / "driver" / "records"
    return Path(__file__).resolve().parents[3] / ".artifacts" / "driver" / "records"


#: 轮次判定 → 计分器认识的决策词（scorecard.py:DECISION_WORDS）。
#: NO_WORK / INVALID_NOOP 记 stalled：它们不动账，但"这一轮发生过"要留痕；
#: **绝不能记 adopt**（那会把"没干活"算成采纳）。
_DECISION = {"KEEP": "adopt", "REVERT": "refute", "NEUTRAL": "stalled",
             "NO_WORK": "stalled", "INVALID_NOOP": "stalled",
             "TAMPERED": "refute", "REFUTED": "refute"}


def ledger_target(backend, card: str = ""):
    """这一轮的 ledger.md 写哪张卡：只认真实 backend 的卡目录。

    FakeBackend（--demo）**不写** —— 它跑的是假测量，写进真卡等于把假轮次
    算进 D4（scorecard 只数 `<卡>/ledger.md` 的标题与决策词），那是造假。
    """
    c = getattr(backend, "card", None)
    if c is None:
        return None
    p = Path(str(c))
    return p if p.is_dir() else None


def append_ledger(card_dir, rec) -> None:
    """兼容旧名：实现已搬到 `engine/ledger.py::append_round`（DISPATCH-10）。"""
    from ledger import append_round
    append_round(card_dir, rec)


def real_rounds(demo) -> int:
    """`--real` 分支的轮数：没显式给 `--demo` 就用目标值 8（D1）。

    `--demo` 在 fake 分支是「跑几轮假测量」，默认 0 表示「不跑、打印 help」；
    把这个默认改成 8 会让无参数调用不再打印 help。所以默认值保持 None，
    只在 real 分支解释「没给」为 8。
    """
    return 8 if demo is None else demo


def _task_block(backend, card: str, round_cand: dict | None, round_no: int,
                records: list) -> str:
    """D2：本轮只装一件事。拆分失败**绝不拖垮整轮**（返回空串）。"""
    if not round_cand:
        return ""
    try:
        import task_split
        card_dir = getattr(backend, "card", None) or card
        return task_split.next_task(card_dir, round_no, records,
                                    candidate=round_cand).get("prompt_block") or ""
    except Exception as e:                                  # noqa: BLE001
        print("[task_split] 拆分失败，本轮不带单一任务块：%s: %s"
              % (type(e).__name__, e), file=sys.stderr)
        return ""


def iterate(backend: Backend, rounds: int, card: str = "",
            noise_floor: float = NOISE_FLOOR, max_plateau: int = MAX_PLATEAU,
            max_impl_fails: int | None = None,
            candidate: dict | None = None,
            on_round=None) -> list[IterationRecord]:
    """跑 N 轮。**纯控制流**：所有副作用都经 backend。"""
    if max_impl_fails is None:
        try:
            from loop import MAX_IMPL_FAILS as max_impl_fails
        except Exception:                                    # noqa: BLE001
            max_impl_fails = 3
    records: list[IterationRecord] = []
    ratios: list[float] = []
    head = backend.commit("baseline")
    plateau = 0
    impl_fails = 0
    noops = 0
    green = False
    # 本次运行里已经派过的候选 id：同一个候选不许连派（HEALTHCHECK P1-4）。
    seen: set[str] = set()

    for i in range(1, rounds + 1):
        # P0-2：队列里没有"未实现的 pending 候选"时，**不要叫 agent**（它会空转 20 分钟）。
        # NO_WORK 不计入 noop/impl_fails，直接以 queue_empty 收口。
        round_cand = candidate
        if hasattr(backend, "next_candidate"):
            round_cand = backend.next_candidate(exclude=seen)
            if round_cand is None:
                why = ("无可派候选：队列里没有未实现的 pending 候选；"
                       "已建议 explore 出题后再派")
                if hasattr(backend, "queue_summary"):
                    qs = backend.queue_summary(exclude=seen) or {}
                    if qs:
                        why += ("（队列 %(total)d 条：已实现 %(implemented)d / "
                                "缺 variant %(no_variant)d / blocked %(blocked)d / "
                                "本次已派 %(dispatched)d / 可派 %(pending_runnable)d）"
                                % dict({"dispatched": 0}, **qs))
                rec = IterationRecord(
                    iter=i, round_id="r%d" % i, change=why,
                    verdict="NO_WORK", stop_reason="queue_empty",
                )
                records.append(rec)
                if on_round is not None:
                    on_round(rec)
                append_ledger(ledger_target(backend, card), rec)
                break
        cand_id = str((round_cand or {}).get("id") or "")
        if cand_id:
            seen.add(cand_id)
        prompt = render_student_prompt(
            records, card, round_cand,
            task_block=_task_block(backend, card, round_cand, i, records))
        change = backend.launch_agent(prompt, role="student")
        commit = backend.commit(change or ("round %d" % i))
        files = list(getattr(backend, "changed_files", []) or [])
        # P1-4：agent 能改掉"用来测它的尺子"（工作区里的 engine/loop.py）。
        # 命中即回滚 + TAMPERED + 停，不测量被改过的引擎。
        tampered = [f for f in files if str(f).startswith(TAMPER_PATHS)]
        if tampered:
            backend.reset_to(head)
            rec = IterationRecord(
                iter=i, round_id="r%d" % i, candidate=cand_id,
                change=change or "",
                changed_files=list(files), workspace_commit=commit,
                verdict="TAMPERED", claim="",
                stop_reason="tampered",
                agent_meta=dict(getattr(backend, "last_agent_meta", {}) or {}),
            )
            records.append(rec)
            if on_round is not None:
                on_round(rec)
            break
        noop = not agent_changes(files)
        if noop:
            diag = []
            if hasattr(backend, "scratch_files"):
                sf = backend.scratch_files()
                if sf:
                    diag.append("scratch=%s" % ",".join(sf[:5]))
            if diag:
                change = (change + " | " + " ".join(diag))[:600]
        if hasattr(backend, "no_promote"):
            backend.no_promote = bool(noop)
        ev = backend.eval(str((round_cand or {}).get("id") or ("r%d" % i)))

        correctness = ev.get("correctness")
        if correctness is True:
            green = True
        base_ms, cand_ms = ev.get("base_ms"), ev.get("cand_ms")
        delta = (cand_ms / base_ms - 1.0) if (base_ms and cand_ms) else None

        # R1：噪声底 = 同一次 job 重复测量的 spread（loop.py --repeat），下限 1.5%
        _rep = ev.get("noise")
        noise = max(noise_floor, float(_rep)) if _rep else noise_floor
        verdict = decide_verdict(correctness, delta, noise, pre_green=not green,
                                 claim=str(ev.get("claim") or ""), changed_files=files)
        if verdict == "INVALID_NOOP":
            backend.reset_to(head)
            noops += 1
        elif correctness is False:
            backend.reset_to(head)
            impl_fails += 1
        else:
            head = commit
            impl_fails = 0

        plateau = plateau + 1 if verdict != "KEEP" else 0
        rec = IterationRecord(
            iter=i, round_id="r%d" % i, candidate=cand_id,
            change=change or "",
            changed_files=list(files),
            workspace_commit=commit, correctness=correctness, verdict=verdict,
            base_ms=base_ms, cand_ms=cand_ms,
            vs_base=(1.0 + delta) if delta is not None else None,
            utilization=ev.get("utilization"), floor_us=ev.get("floor_us"),
            acc=dict(ev.get("acc") or {}), claim=str(ev.get("claim") or ""),
            refuted_directions=list(ev.get("refuted_directions") or []),
            noise_floor=noise,
            agent_meta=dict(getattr(backend, "last_agent_meta", {}) or {}),
        )
        # DISPATCH-9 §2.2：`FAIL:evidence` 时记录"证据种类"（卡的证据链缺陷），
        # 供后续补 vendor 基线；acc 里已有同名键则不覆盖。
        _evidence_kind = str(ev.get("evidence_kind") or "")
        if _evidence_kind and "evidence_kind" not in rec.acc:
            rec.acc["evidence_kind"] = _evidence_kind
        # 停止原因必须在**落盘之前**算好：早先的顺序是 append/on_round 之后才写
        # stop_reason，于是磁盘上的最后一条永远 stop_reason=None（实测
        # .artifacts/driver/records 的 223634 这次三轮全是 None）。
        stop = None
        if noops >= MAX_NOOP:
            stop = ("agent_timeout"
                    if str(change).startswith("[agent-timeout") else "noop")
        elif impl_fails >= max_impl_fails:
            stop = "impl_fails"
        elif plateau >= max_plateau:
            stop = "plateau"
        elif i == rounds:
            stop = "rounds_done"
        rec.stop_reason = stop

        records.append(rec)
        if on_round is not None:
            # 每轮立即落盘：崩溃/超时最多丢当前这一轮，不会丢整次运行
            on_round(rec)
        # D4 的账：real backend 才写（FakeBackend 的假轮次不许进真卡）
        append_ledger(ledger_target(backend, card), rec)
        if delta is not None:
            ratios.append(1.0 + delta)
        if stop:
            break
    return records


#: workspace 拷贝时**必须**排除的顶层条目。
#:
#: `.git`       —— 工作区会 `git init` 自己的仓库，带过去会变成"另一个仓库的分支"
#: `.artifacts` —— 引擎运行态。**这是递归嵌套的根源**：工作区里再跑一次
#:                 driver 就会在里面生成新的 `.artifacts`，再被下一次拷贝继承
#:                 → 指数增长（实测 105 个 workspace 副本、最深 26 层、单目录 1.4GB）
#: `runs`       —— 账本数据，不该进工作区快照
#: `__pycache__` / `.pytest_cache` —— 无意义且让拷贝变慢
WS_COPY_IGNORE = (".git", ".artifacts", "runs", "__pycache__", ".pytest_cache")


def ws_copy_ignore():
    """`shutil.copytree(ignore=...)` 用的忽略器。**单点定义**，别处不许再写一份。"""
    import shutil as _sh
    return _sh.ignore_patterns(*WS_COPY_IGNORE)


def is_workspace_copy(src) -> bool:
    """这个目录是不是**别人的工作区副本**（而不是真仓库）？

    判据：**没有 `.git` 却有 `.artifacts`**。
      · 真仓库根：有 `.git`（clone 出来的）
      · 工作区副本：`copytree` 时排除了 `.git`，但跑过 driver 后会有 `.artifacts`

    为什么要判：拿工作区副本当 `--init-workspace` 的源 = 在工作区里再造工作区，
    而副本里可能已经带着 `.artifacts` → **层层套娃**（实测最深 26 层）。
    """
    from pathlib import Path as _P
    src = _P(src)
    return (not (src / ".git").exists()) and (src / ".artifacts").exists()


def assert_clean_workspace(dst) -> list:
    """拷完后的硬断言：工作区里不许有运行态/仓库目录/嵌套工作区。

    返回问题清单（空 = 干净）。调用方在非空时要**删掉 dst 并报错** ——
    宁可这一轮 driver 失败，也不能让 `.artifacts` 在工作区里生根：
    生根后每轮拷贝都会放大，直到磁盘满，而且没人会发现（实测就是这么涨到 5G 的）。
    """
    from pathlib import Path as _P
    dst = _P(dst)
    bad = []
    for name in (".artifacts", ".git", "runs"):
        if (dst / name).exists():
            bad.append("工作区里出现了 %r（拷贝忽略规则失效或被继承）" % name)
    try:
        for ws in dst.rglob("workspace"):
            if ws.is_dir() and (ws / ".artifacts").exists():
                bad.append("嵌套工作区：%s（内含 .artifacts，会继续放大）"
                           % ws.relative_to(dst))
                break
    except OSError:
        pass
    return bad


def _selfcheck() -> int:
    problems = []
    fields = set(IterationRecord.__dataclass_fields__)
    need = {"iter", "round_id", "change", "changed_files", "workspace_commit",
            "correctness", "verdict", "base_ms", "cand_ms", "vs_base",
            "utilization", "floor_us", "acc", "claim", "refuted_directions",
            "noise_floor"}
    missing = need - fields
    if missing:
        problems.append("IterationRecord 缺字段: %s" % sorted(missing))
    for m in ("launch_agent", "commit", "reset_to", "eval"):
        if not hasattr(Backend, m):
            problems.append("Backend 缺方法 %s" % m)
    if problems:
        print("✗ selfcheck: %s" % "; ".join(problems))
        return 1
    print("✓ selfcheck: IterationRecord(%d 字段) + Backend(4 方法) 自洽" % len(fields))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="driver", description="P3 driver（控制流 + backend）")
    p.add_argument("--selfcheck", action="store_true")
    p.add_argument("--demo", type=int, default=None,
                   help="轮数。fake 模式：跑 N 轮假测量（缺省 0 = 打印 help）；"
                        "--real：不写则用 8 轮")
    p.add_argument("--fake-flat", action="store_true")
    p.add_argument("--fake-fail-every", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--render-demo", action="store_true")
    p.add_argument("--init-workspace", default=None)
    p.add_argument("--real", action="store_true")
    p.add_argument("--workspace", default=None)
    p.add_argument("--card-rel", default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--agent-cmd", default=None)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--system-prompt-file", default=None,
                   help="全局角色契约（默认 instrument/prompts/system_student.md）")
    p.add_argument("--agent-timeout", type=int, default=1200,
                   help="单轮 agent 的 wall-clock 上限（秒）；默认 20 分钟")
    a = p.parse_args(argv)

    if a.selfcheck:
        return _selfcheck()
    if a.render_demo:
        print(render_student_prompt([], "demo"))
        return 0
    if a.init_workspace:
        import shutil
        dst = Path(a.init_workspace).resolve()
        if dst.exists():
            print("✗ 目标已存在：%s" % dst)
            return 2
        src = Path(__file__).resolve().parents[3]
        # 拒绝把「别人的工作区副本」当源：真仓库根一定有 .git。
        # 没有 .git 却有 .artifacts ⇒ 这是工作区快照，再拷就是套娃。
        if is_workspace_copy(src):
            print("✗ 源目录 %s 看起来是**工作区副本**（无 .git 但含 .artifacts）"
                  "—— 拒绝在副本上再造工作区（会指数放大）。"
                  "请用真正的仓库根运行。" % src, file=sys.stderr)
            return 2
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, ignore=ws_copy_ignore())
        bad = assert_clean_workspace(dst)
        if bad:
            shutil.rmtree(dst, ignore_errors=True)
            print("✗ 工作区不干净，已删除 %s：\n  %s"
                  % (dst, "\n  ".join(bad)), file=sys.stderr)
            return 2
        print("✓ 工作区：%s" % dst)
        return 0
    if a.real:
        if not (a.workspace and a.card_rel and a.tag and a.agent_cmd):
            print("✗ --real 需要 --workspace --card-rel --tag --agent-cmd", file=sys.stderr)
            return 2
        be = RealBackend(Path(a.workspace), a.card_rel, a.tag, a.agent_cmd,
                         gpu=a.gpu, timeout_s=a.agent_timeout, run_id="p32",
                         system_prompt_file=a.system_prompt_file)
        # 预检：--tag 必须能在 candidates.yaml 里找到候选，否则整轮 agent 会
        # 收到一个"没有目标"的任务（实测：它会花满 20 分钟读仓库，0 次 Write）。
        cand = None
        try:
            import yaml
            cd = yaml.safe_load((be.card / "candidates.yaml").read_text(
                encoding="utf-8")) or {}
            cands = [x for x in (cd.get("candidates") or []) if isinstance(x, dict)]
            cand = next((x for x in cands if str(x.get("id")) == str(a.tag)), None)
            if cand is None:
                print("✗ --tag %r 不在 %s/candidates.yaml 里（现有：%s）。"
                      "先补候选，别让 agent 空跑。"
                      % (a.tag, be.card, ", ".join(str(x.get("id")) for x in cands)),
                      file=sys.stderr)
                return 2
            if not cand.get("variant"):
                print("✗ 候选 %r 没有声明 variant —— loop.py run 会拒绝" % a.tag,
                      file=sys.stderr)
                return 2
            if str(cand.get("status") or "") in ("done", "implemented"):
                print("✗ 候选 %r 已实现（status=%s）—— 派给 agent 只会空转"
                      % (a.tag, cand.get("status")), file=sys.stderr)
                return 2
        except FileNotFoundError:
            print("✗ 缺少 %s/candidates.yaml" % be.card, file=sys.stderr)
            return 2
        be.init_workspace()
        # 先把落盘路径定下来：每轮结束立刻追加（不再攒到最后）
        out = Path(a.out) if a.out else (
            repo_records_dir(be.ws) / ("iterate-%s.jsonl" % time.strftime("%Y%m%d_%H%M%S")))
        out.parent.mkdir(parents=True, exist_ok=True)

        def _append(rec):
            with out.open("a", encoding="utf-8") as f:
                f.write(rec.to_json() + "\n")

        recs = iterate(be, real_rounds(a.demo), card=a.card_rel, candidate=cand,
                       on_round=_append)
        for r in recs:
            print("r%-2d %-12s cand=%s base=%s claim=%s%s"
                  % (r.iter, r.verdict, r.cand_ms, r.base_ms, r.claim,
                     ("  stop=" + r.stop_reason) if r.stop_reason else ""))
        print("→ %s（%d 条，逐轮追加）" % (out, len(recs)))
        return 0
    if a.demo:
        be = FakeBackend(flat=a.fake_flat, fail_every=a.fake_fail_every)
        recs = iterate(be, a.demo, card="demo")
        for r in recs:
            print("r%-2d %-7s cand=%.3f base=%.3f claim=%s%s"
                  % (r.iter, r.verdict, r.cand_ms or 0, r.base_ms or 0, r.claim,
                     ("  stop=" + r.stop_reason) if r.stop_reason else ""))
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text("\n".join(r.to_json() for r in recs) + "\n",
                                   encoding="utf-8")
            print("→ %s（%d 条）" % (a.out, len(recs)))
        return 0
    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
