#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三类 backend：fake（单测）、真工作区（git + agent + 引擎测量）。

**一个类只干一件事**（micro-vllm 风格）：
    WorkspaceGit    只负责工作区的 git 语义（commit / reset / changed_files）
    ClaudeAgent     只负责调 agent 子进程，并把 `claude -p --output-format json`
                    的 stdout 解析成 result + 诊断字段
    EngineEvaluator 只负责调 loop.py（run/claim）并读回本次 run 的记录
    RealBackend     门面：把上面三个组合起来，实现 contract.Backend

FakeBackend 留在本文件最前面：它与真 backend 共用同一组契约，便于对照。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from contract import (Backend, ENGINE_PATHS, NOISE_FLOOR,  # noqa: F401
                      correctness_of_decision)


def _load_candidates(card: Path) -> dict:
    """读候选队列：**唯一入口是 `engine/card.py`**（归一化 + overlay 合并只在那里）。

    此前这里直接 `yaml.safe_load`，于是**裸 list 布局的卡**（op-gemm-bf16 /
    op-mqa-logits / op-fusion-rmsnorm-rope / op-fusion-add-rmsnorm-quant）在
    `next_candidate()` 里抛 `'list' object has no attribute 'get'` —— 同一个坑
    在 `scripts/tools/check_expect.py` 已经踩过一次（见 engine/card.py 的头注释）。
    """
    try:
        from card import load_candidates            # engine/card.py
        return load_candidates(card)
    except ImportError:                              # 只装了部分引擎模块时
        import yaml
        d = yaml.safe_load((Path(card) / "candidates.yaml").read_text(
            encoding="utf-8")) or {}
        return {"candidates": d} if isinstance(d, list) else d


class FakeBackend:
    """确定性 fake：不跑 GPU、不调 agent、不做 git。"""

    def __init__(self, flat: bool = False, evidence: str = "vendor_library",
                 fail_every: int = 0, times=None, green_from: int = 1,
                 noop: bool = False, noise: float | None = None,
                 tamper: bool = False, work: bool = True,
                 queue: int | None = None):
        self.flat = flat
        self.evidence = evidence
        self.fail_every = fail_every
        self.green_from = green_from
        self.noop = noop
        self.noise = noise
        self.tamper = tamper
        self.work = work
        self.queue = queue          # None = 无限候选；N = 队列里只有 N 条
        self.issued: list[str] = []
        if tamper:
            self._changed = ["Plugins/ops/engine/loop.py"]
        else:
            self._changed = [] if noop else ["Plugins/ops/skills/fake/_common.py"]
        self.n = 0
        self.commits: list[str] = ["c0"]
        self.reset_calls: list[str] = []
        self.agent_calls: list[str] = []
        self.times = list(times or [])
        self.last_agent_meta: dict = {}

    def launch_agent(self, prompt: str, role: str = "student") -> str:
        self.agent_calls.append(prompt)
        return "candidate change #%d" % (len(self.agent_calls))

    def commit(self, message: str) -> str:
        sha = "c%d" % len(self.commits)
        self.commits.append(sha)
        return sha

    @property
    def changed_files(self) -> list[str]:
        return list(self._changed)

    def next_candidate(self, exclude=()):
        """P0-2：fake 里模拟"队列还有/没有未实现候选"。

        每个候选 id 只发一次（`fake-1`、`fake-2`…），与真 backend 一样把
        派过的 id 记在 `exclude` 里；`queue=N` 时第 N+1 轮返回 None → NO_WORK。
        """
        if not self.work:
            return None
        if self.queue is not None and len(self.issued) >= self.queue:
            return None
        cid = "fake-%d" % (len(self.issued) + 1)
        if cid in exclude:
            return None
        self.issued.append(cid)
        return {"id": cid, "variant": "fake-v-%d" % len(self.issued)}

    def reset_to(self, commit: str) -> None:
        self.reset_calls.append(commit)

    def eval(self, tag: str) -> dict:
        self.n += 1
        i = self.n
        base = 0.200
        if self.times:
            cand = self.times[min(i - 1, len(self.times) - 1)]
        elif self.flat:
            cand = base * 0.995
        else:
            cand = base * (0.80 ** i)
        if i < self.green_from:
            correctness = None
        else:
            correctness = not (self.fail_every and i % self.fail_every == 0)
        claim = "PASS" if self.evidence in ("vendor_library", "independent_reference") \
            else "FAIL:evidence_unverified"
        return {
            "cand_ms": cand, "base_ms": base, "correctness": correctness,
            "acc": {"max_ulp": 0.5, "cosine": 0.999998,
                    "evidence_kind": self.evidence},
            "claim": claim, "utilization": 0.82, "floor_us": 116.4,
            "refuted_directions": ["fusion-boundary"] if i >= 2 else [],
            "noise": self.noise,
        }


class WorkspaceGit:
    """工作区的 git 语义。只做 commit/reset/diff，不关心 agent 与测量。"""

    def __init__(self, ws: Path):
        self.ws = Path(ws).resolve()
        self._changed: list[str] = []

    def _git(self, *args, check=True):
        # safe.directory：工作区可能被 chown 给 agent 用户，root 跑 git 会因
        # "dubious ownership" 拒绝（实测 2026-11-28）。
        return subprocess.run(["git", "-c", "safe.directory=*",
                               "-C", str(self.ws), *args],
                              capture_output=True, text=True, check=check)

    def init(self):
        if not (self.ws / ".git").is_dir():
            self._git("init", "-q")
            self._git("config", "user.email", "driver@local")
            self._git("config", "user.name", "driver")
        self.commit("initial")

    def commit(self, message: str) -> str:
        self._git("add", "-A")
        self._git("-c", "user.email=driver@local", "-c", "user.name=driver",
                  "commit", "-q", "--allow-empty", "-m", message or "round")
        out = self._git("rev-parse", "HEAD").stdout.strip()
        try:
            self._changed = [x for x in self._git(
                "show", "--name-only", "--pretty=format:", "HEAD").stdout.splitlines()
                if x and not any(x.startswith(q) for q in ENGINE_PATHS)]
        except Exception:                                    # noqa: BLE001
            self._changed = []
        return out

    def reset_to(self, commit: str) -> None:
        self._git("reset", "--hard", commit)

    @property
    def changed_files(self) -> list[str]:
        return list(self._changed)


class ClaudeAgent:
    """调 agent 子进程。stdout 若是 claude 的 JSON，取 result 并留诊断字段。"""

    def __init__(self, cmd: str, cwd: Path, env: dict, timeout_s: int = 1200):
        self.cmd = cmd
        self.cwd = Path(cwd)
        self.env = env
        self.timeout_s = timeout_s
        self.last_agent_meta: dict = {}

    def run(self, prompt: str) -> str:
        try:
            r = subprocess.run(self.cmd, shell=True, cwd=str(self.cwd),
                               input=prompt, text=True, timeout=self.timeout_s,
                               env=self.env, capture_output=True)
        except subprocess.TimeoutExpired as e:
            part = ""
            try:
                part = (e.stdout or b"").decode("utf-8", "replace")[-400:]
            except Exception:                                # noqa: BLE001
                part = ""
            return "[agent-timeout after %ss] partial=%s" % (self.timeout_s, part)
        if r.returncode != 0:
            return "[agent-rc=%d] %s" % (r.returncode, (r.stderr or "")[-300:])
        out = (r.stdout or "").strip()
        self.last_agent_meta = {}
        try:
            obj = json.loads(out)
            if isinstance(obj, dict):
                self.last_agent_meta = {k: obj.get(k) for k in
                                        ("duration_api_ms", "num_turns",
                                         "total_cost_usd", "is_error", "session_id")
                                        if obj.get(k) is not None}
                res = obj.get("result")
                if isinstance(res, str) and res.strip():
                    return res.strip()[:4000]
        except (ValueError, TypeError):
            pass
        return out[:2000]


class EngineEvaluator:
    """调 loop.py run/claim，读回本次 run 的记录。"""

    def __init__(self, ws: Path, card: Path, tag: str, run_id: str,
                 env: dict, no_promote: bool = False):
        self.ws = Path(ws).resolve()
        self.card = Path(card)
        self.tag = tag
        self.run_id = run_id
        self.env = env
        self.no_promote = no_promote

    def _loop(self, *args):
        env = dict(self.env)
        if self.no_promote:
            env["OPS_NO_PROMOTE"] = "1"
        return subprocess.run(
            [sys.executable, "-I", str(self.ws / "Plugins/ops/engine/loop.py"),
             "-C", str(self.card), *args],
            capture_output=True, text=True, env=env, timeout=3600)

    def _artifact_root(self) -> Path:
        return (self.ws / ".artifacts" / "driver"
                / ("%s_%s" % (self.card.name, self.run_id)))

    def ensure_judge(self) -> None:
        jd = self._artifact_root() / "judge"
        if (jd / "tolerance.json").is_file():
            return
        subprocess.run(
            [sys.executable, "-I", str(self.ws / "Plugins/ops/engine/judge.py"),
             "generate", "--card", str(self.card), "--out", str(jd)],
            cwd=str(self.ws), env=self.env, capture_output=True)

    def _read_repeat_record(self) -> dict:
        """旧版 loop.py 的回落：glob 本次 artifact 目录的账本。"""
        run_dir = self._artifact_root() / "runs" / "loop"
        recs = []
        for f in sorted(run_dir.glob("*.jsonl")):
            try:
                for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if line.startswith("{"):
                        recs.append(json.loads(line))
            except (OSError, ValueError):
                continue
        return recs[-1] if recs else {}

    def _claim_for(self, variant_hint: str, tag: str | None = None) -> str:
        """只读 `claim --json`；**不再解析中文文案**（AUDIT-STRUCTURE S1）。"""
        def _run(t):
            c = self._loop("claim", "--tag", str(t), "--json")
            try:
                lines = [ln for ln in c.stdout.splitlines() if ln.strip().startswith("{")]
                return json.loads(lines[-1]) if lines else {}
            except (ValueError, IndexError):
                return {}

        d = _run(tag or self.tag)
        if not d.get("found") and variant_hint:
            d = _run(variant_hint)
        if d.get("verdict") == "PASS":
            return "PASS"
        reasons = list(d.get("reasons") or [])
        if "evidence" in reasons:
            return "FAIL:evidence"
        if "caliber" in reasons:
            return "FAIL:caliber"
        return "FAIL:claim"

    @staticmethod
    def _parse_run_json(text: str) -> dict:
        """只读 `run --json` 的末行（S2：不解析中文、不 glob 账本）。"""
        for line in reversed((text or "").splitlines()):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict) and "records" in d:
                return d
        return {}

    def evaluate(self, tag: str | None = None) -> dict:
        tag = str(tag or self.tag)
        self.ensure_judge()
        bench = self.ws / "results" / "bench_std.json"
        rep = os.environ.get("OPS_REPEAT", "3")
        r = self._loop("run", tag, "--deliver", str(bench), "--repeat", str(rep),
                       "--json")
        if r.returncode == 2:
            return {"correctness": False, "claim": "FAIL:run_rejected",
                    "cand_ms": None, "base_ms": None,
                    "refuted_directions": []}
        doc = self._parse_run_json(r.stdout)
        if not doc and r.returncode != 0 and "--json" in (r.stderr or ""):
            # 旧版 loop.py 不认识 --json：去掉它重试一次（兼容装好的引擎树）
            r = self._loop("run", tag, "--deliver", str(bench), "--repeat", str(rep))
            doc = self._parse_run_json(r.stdout)
        recs = (doc.get("records") or {}) if doc else {}
        self._rec = recs.get(tag) or (next(iter(recs.values())) if recs else {}) \
            or self._read_repeat_record()
        variant = ""
        try:
            cd = _load_candidates(self.card)
            for x in cd.get("candidates") or []:
                if str(x.get("id")) == str(tag) and x.get("variant"):
                    variant = str(x["variant"])
                    break
        except Exception:                                    # noqa: BLE001
            pass
        claim = self._claim_for(variant, tag)
        rec = self._rec
        # 证据种类：`FAIL:evidence` 的"为什么失败"要能从记录里看到
        # （DISPATCH-9 §2.2）。loop.py 写在顶层，fake/acc_probe 也可能放进 acc。
        acc = rec.get("acc")
        evidence_kind = ""
        if isinstance(acc, dict):
            evidence_kind = str(acc.get("evidence_kind") or "")
        if not evidence_kind:
            evidence_kind = str(rec.get("evidence_kind") or "")
        return {
            "cand_ms": rec.get("cand_ms"), "base_ms": rec.get("base_ms"),
            "correctness": correctness_of_decision(rec.get("decision")),
            "acc": rec.get("acc") or {}, "claim": claim,
            "evidence_kind": evidence_kind,
            "utilization": None, "floor_us": None, "refuted_directions": [],
            "decision": rec.get("decision"), "noise": rec.get("repeat_spread"),
        }


class RealBackend:
    """门面：组合 git / agent / evaluator，实现 contract.Backend。"""

    def __init__(self, workspace: Path, card_rel: str, tag: str, agent_cmd: str,
                 gpu: int = 0, timeout_s: int = 1200, run_id: str = "p32",
                 system_prompt_file: str | None = None):
        self.ws = Path(workspace).resolve()
        self.card = self.ws / card_rel
        self.run_id = run_id
        (self.ws / ".scratch").mkdir(exist_ok=True)
        # 全局「实现者契约」：由库存 wrapper 通过 --append-system-prompt 注入
        _sys = (system_prompt_file
                or os.environ.get("OPS_SYSTEM_PROMPT_FILE")
                or str(Path(__file__).resolve().parents[1]
                       / "instrument" / "prompts" / "system_student.md"))
        self.env = dict(os.environ,
                        OPS_GPU=str(gpu), HIP_VISIBLE_DEVICES=str(gpu),
                        CUDA_VISIBLE_DEVICES=str(gpu), OPS_ARM="driver",
                        OPS_RUN_ID=run_id, OPS_WS=str(self.ws),
                        OPS_ENV_FILE=os.environ.get("OPS_ENV_FILE",
                                                    "/workspace/tsoc.env"),
                        OPS_SYSTEM_PROMPT_FILE=_sys,
                        OPS_ARTIFACTS=str(self.ws / ".artifacts"))
        self.git = WorkspaceGit(self.ws)
        self.agent = ClaudeAgent(agent_cmd, self.ws, self.env, timeout_s)
        self.evaluator = EngineEvaluator(self.ws, self.card, tag, run_id, self.env)
        self.no_promote = False

    # -- 门面转发
    def init_workspace(self):
        self.git.init()

    def commit(self, message: str) -> str:
        return self.git.commit(message)

    def reset_to(self, commit: str) -> None:
        self.git.reset_to(commit)

    def launch_agent(self, prompt: str, role: str = "student") -> str:
        return self.agent.run(prompt)

    def eval(self, tag: str) -> dict:
        self.evaluator.no_promote = self.no_promote
        return self.evaluator.evaluate(tag)

    def _implemented_variants(self) -> set:
        return implemented_variants(self.card)

    def next_candidate(self, exclude=()):
        """下一个**未实现**的 pending 候选；没有就返回 None（→ NO_WORK）。

        这样队列耗尽时不再把 agent 叫起来空转 20 分钟（lead 2026-11-28）。

        `exclude`：本次运行里**已经派过**的候选 id。引擎不往 candidates.yaml
        写 `status: done`（那是人维护的活文档，重写会丢注释；引擎的写范围只到
        runs/），所以"派过就别再派"的状态由 driver 在本次运行内持有 ——
        同一个候选连派 3 轮，每轮白等 20 分钟（HEALTHCHECK P1-4 实测）。
        """
        try:
            cd = _load_candidates(self.card)
        except Exception:                                    # noqa: BLE001
            return None
        impl = self._implemented_variants()
        # 已废弃的卡不再派候选（2026-11-30：错题治理 —— 卡的 math 与题面不是
        # 同一个算子时，在它上面跑出来的数字没有意义）。
        try:
            import yaml as _y
            _contract = _y.safe_load((self.card / "contract.yaml").read_text(
                encoding="utf-8")) or {}
        except Exception:                                    # noqa: BLE001
            _contract = {}
        if _contract.get("deprecated") is True or \
                str(_contract.get("deprecated") or "").lower() == "true":
            print("[queue] 卡 %s 已废弃（replaced_by=%s）—— 不派候选"
                  % (self.card.name, _contract.get("replaced_by") or "?"),
                  flush=True)
            return None
        skip = {str(x) for x in (exclude or ())}
        for c in cd.get("candidates") or []:
            if not isinstance(c, dict):
                continue
            if str(c.get("status") or "") in ("done", "implemented"):
                continue
            if str(c.get("id") or "") in skip:
                continue
            v = str(c.get("variant") or "")
            if v and v not in impl:
                return c
        return None

    def queue_summary(self, exclude=()) -> dict:
        """队列为什么没得派 —— 给 NO_WORK 的留痕用（不是判定）。

        `exclude` 必须与 `next_candidate` 用同一份：否则"本次已派过"的候选会被
        算成"可派"，NO_WORK 记录里就会出现自相矛盾的「可派 1」
        （实测 2026-11-29 r2：明明 NO_WORK，诊断写可派 1）。
        """
        try:
            cd = _load_candidates(self.card)
        except Exception:                                    # noqa: BLE001
            return {}
        impl = self._implemented_variants()
        out = {"total": 0, "implemented": 0, "no_variant": 0,
               "blocked": 0, "pending_runnable": 0}
        for c in cd.get("candidates") or []:
            if not isinstance(c, dict):
                continue
            out["total"] += 1
            st = str(c.get("status") or "")
            v = str(c.get("variant") or "")
            if st in ("done", "implemented"):
                out["implemented"] += 1
            elif st in ("blocked", "refuted"):
                out["blocked"] += 1
            elif str(c.get("id") or "") in {str(x) for x in (exclude or ())}:
                out["dispatched"] = out.get("dispatched", 0) + 1
            elif not v:
                out["no_variant"] += 1
            elif v in impl:
                out["implemented"] += 1
            else:
                out["pending_runnable"] += 1
        return out

    @property
    def changed_files(self) -> list[str]:
        return self.git.changed_files

    @property
    def last_agent_meta(self) -> dict:
        return self.agent.last_agent_meta

    def scratch_files(self) -> list[str]:
        d = self.ws / ".scratch"
        if not d.is_dir():
            return []
        return sorted(str(p.relative_to(self.ws)) for p in d.rglob("*") if p.is_file())[:10]


def implemented_variants(card) -> set:
    """`_common.py` 里已实现（VARIANTS / HIP_VARIANTS 且 .so 存在）或 forged 的变体名。

    S4：用 `ast` 读字面量，不用正则 —— 单行字典 / 尾逗号 / 注释都读得出。
    模块级函数：iterate.py 按"已实现"轮换候选时也要用，不该 new 一个 backend。
    """
    import ast
    got = set()
    common = card / "_common.py"
    if common.is_file():
        try:
            tree = ast.parse(common.read_text(encoding="utf-8", errors="replace"))
        except (SyntaxError, ValueError):
            tree = None
        if tree is not None:
            for node in tree.body:
                if not isinstance(node, ast.Assign):
                    continue
                names = {getattr(t, "id", None) for t in node.targets}
                val = node.value
                try:
                    if "VARIANTS" in names and isinstance(val, (ast.Tuple, ast.List)):
                        got |= {str(ast.literal_eval(e)) for e in val.elts}
                    elif "HIP_VARIANTS" in names and isinstance(val, ast.Dict):
                        # **注册 ≠ 实现**：HIP 变体表是 name → (so, entry)，
                        # .so 不在 kernels/ 里就还没编出来，不能算已实现
                        # （否则预登记的新候选会被 next_candidate 全部跳过）。
                        for k, v in zip(val.keys, val.values):
                            name = str(ast.literal_eval(k))
                            so = None
                            if isinstance(v, (ast.Tuple, ast.List)) and v.elts:
                                try:
                                    so = str(ast.literal_eval(v.elts[0]))
                                except (ValueError, SyntaxError):
                                    so = None
                            if so is None or (card / "kernels" / so).is_file():
                                got.add(name)
                except (ValueError, SyntaxError):
                    continue
    forged = card / "runs" / "forged"
    if forged.is_dir():
        got |= {p.stem for p in forged.glob("*.py")}
    return got
    card = Path(card)
