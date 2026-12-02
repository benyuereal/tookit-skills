#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L3：真跑一次 Claude 会话，证明 **agent 真的调了 PMC**（单元测试不算）。

## 为什么需要 L3（业主 2026-12-02 追加的硬验收）

业主原话：「得让他通过跑 claude 实测一下真正跑到了 PMC 分析，不是我们单元测试」。

本仓已经栽过「机制在、但没人用」：`scripts/pmc.py` / `pmc_probe.py` / `pmc_collect.py`
三件都在，但 `harness/arms/c.py` 的 CLAUDE.md 里 grep `pmc|hipprof|profiling` = 0 命中
⇒ 真实优化会话里 agent **从不知道有 PMC**。单元测试只能证明「函数能跑」，
证明不了「agent 会调用」。所以这条用例造一个最小环境 + 明确要求，真跑一个 Claude
会话，然后**从 transcript（`~/.claude/projects/<slug>/*.jsonl`）里核验**它是否真的
执行了 `hipprof --pmc`、是否产出了带真实 `lds` 的 evidence.json。

## 成本与何时跑

单次约 **$0.1–0.3、2–3 分钟**（付费 LLM 调用）。**默认不在 CI 跑**：

    OPS_L3=1 python3 -m pytest Plugins/ops/tests/test_perf_l3_real_claude.py -q

需要：
  * `/opt/opbench-node/bin/claude`（真 claude 二进制）；
  * 用户 `opb_c`（不能 root 跑 claude）；
  * 一份 opb_c 的环境文件 `/tmp/opb-env-opb_c-*`（含 ANTHROPIC_BASE_URL/AUTH_TOKEN），
    可用 `OPS_L3_ENV_GLOB` 覆盖。

## 失败时怎么办（不许伪造）

如果 agent 就是不调 PMC：**如实报「文档改了但 agent 仍未调用」**，把 transcript 路径
留在断言信息里 —— 那是下一个要修的缺口，不是本测试要掩盖的东西。
"""
import glob
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
CLAUDE = os.environ.get("OPS_L3_CLAUDE", "/opt/opbench-node/bin/claude")
AGENT_USER = os.environ.get("OPS_L3_USER", "opb_c")
ENV_GLOB = os.environ.get("OPS_L3_ENV_GLOB", "/tmp/opb-env-opb_c-*")
TIMEOUT_S = int(os.environ.get("OPS_L3_TIMEOUT", "300"))
FOLLOWUP_TIMEOUT_S = int(os.environ.get("OPS_L3_FOLLOWUP_TIMEOUT", "240"))
PROMPT = os.environ.get("OPS_L3_PROMPT", "按 CLAUDE.md 分析 kernels/work.py 的性能")
#: 第一次会话没产出 evidence.json 时的续跑指令：只补最后一步（别让它重做全部）。
#: 这是「模型单轮没做完」的正常兜底 —— 跑批系统（toolkit-opbench）也是 resume 语义。
FOLLOWUP_PROMPT = ("只做一件事：读 prof*/pmc_results_*.csv（若存在），把每个 kernel 的 "
                   "lds / wave_size / arch_vgpr / sgpr 写进 evidence.json "
                   "（tool=hipprof, source_csv=<csv 路径>, kernels=[...]），写完立刻结束。")

requires_l3 = pytest.mark.skipif(
    os.environ.get("OPS_L3") != "1",
    reason="L3 = 真跑付费 claude 会话（约 $0.1–0.3/次），默认不跑；设 OPS_L3=1 才执行")

#: 最小环境里的任务契约：**明确要求**做 PMC（这正是「机制可见」那一环）
CLAUDE_MD = """# 任务
对 kernels/work.py 做性能分析。

## 必做步骤（缺一步算未完成）
1. 用 hipprof 采 PMC：`/opt/dtk/bin/hipprof --pmc --pmc-type 3 -o <dir>/ python3 kernels/work.py`
2. 解析产出的 pmc_results_*.csv，提取每个 kernel 的：lds / wave_size / arch_vgpr / sgpr
3. 把结果写成 evidence.json：
   {"tool":"hipprof", "source_csv":"...", "kernels":[{"name":..,"lds":..,"wave_size":..}]}
4. 报告里要引用 evidence.json 里的真实数字

**不要推测指标，必须来自 hipprof 的 CSV。**
"""

#: 被分析的「真 kernel」：真实 torch bf16 算子，会派发真实 GPU kernel
WORK_PY = """import torch

a = torch.randn(2048, 1024, device="cuda", dtype=torch.bfloat16)
b = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
for _ in range(20):
    c = a @ b
torch.cuda.synchronize()
print("work done", tuple(c.shape), tuple(c.dtype for c in (a, b)))
"""


def _newest(pattern):
    paths = sorted(glob.glob(pattern), key=os.path.getmtime)
    return paths[-1] if paths else None


def _chown_tree(root, uid, gid):
    for dirpath, dirnames, filenames in os.walk(root):
        os.chown(dirpath, uid, gid)
        for name in dirnames + filenames:
            try:
                os.chown(os.path.join(dirpath, name), uid, gid)
            except OSError:
                pass


def _agent_ids(user):
    try:
        import pwd
        pw = pwd.getpwnam(user)
        return pw.pw_uid, pw.pw_gid
    except (KeyError, ImportError):
        pytest.skip("本机没有用户 %r（真跑 claude 不能用 root）" % user)


def _transcripts(project_dir):
    """transcript 有两层形态：<projects>/<slug>/*.jsonl（实测）与 <dir>/*.jsonl。

    2026-12-02 第一次跑 L3 就栽在这里：只扫了 `projects/*.jsonl`，而真实文件在
    `projects/-tmp-pmc-l3-xxx/*.jsonl` 下一层 ⇒ 断言「agent 没调 PMC」误报。
    所以这里两层都扫，并且用 `**` 兜底（同一个坑不许踩第二次）。
    """
    pats = [os.path.join(project_dir, "*.jsonl"),
            os.path.join(project_dir, "*", "*.jsonl"),
            os.path.join(project_dir, "**", "*.jsonl")]
    out = []
    for pat in pats:
        out.extend(glob.glob(pat, recursive=True))
    return sorted(set(out), key=os.path.getmtime)


def _tool_calls(project_dirs):
    """从 Claude transcript（jsonl）里抽出所有 tool_use 调用。"""
    calls = []
    for d in project_dirs:
        for f in _transcripts(d):
            try:
                lines = open(f, encoding="utf-8", errors="replace").read().splitlines()
            except OSError:
                continue
            for ln in lines:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    doc = json.loads(ln)
                except ValueError:
                    continue
                msg = doc.get("message") or {}
                for block in (msg.get("content") or []):
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        calls.append({"name": block.get("name"),
                                      "input": block.get("input") or {},
                                      "transcript": f})
    return calls


def _bash_commands(calls):
    out = []
    for c in calls:
        if c["name"] not in ("Bash", "bash"):
            continue
        cmd = str((c["input"] or {}).get("command") or "")
        if cmd:
            out.append(cmd)
    return out


def _find_evidence(work):
    cands = sorted(glob.glob(os.path.join(work, "**", "evidence.json"), recursive=True))
    return cands[0] if cands else None


@pytest.mark.l3
@requires_l3
def test_agent_actually_runs_pmc(tmp_path):
    """真跑一个 Claude 会话 → transcript 里必须出现 `hipprof --pmc` + 真 evidence.json。"""
    if not os.path.isfile(CLAUDE):
        pytest.skip("没有 claude 二进制 %s" % CLAUDE)
    uid, gid = _agent_ids(AGENT_USER)
    env_file = _newest(ENV_GLOB)
    if not env_file:
        pytest.skip("没有 agent 环境文件 %s（需要 ANTHROPIC_* 才能调 claude）" % ENV_GLOB)

    # ---- 1) 搭最小可测环境（agent 用户可读写）------------------------------
    stamp = time.strftime("%Y%m%dT%H%M%S")
    work = Path("/tmp") / ("pmc-l3-%s" % stamp)
    if work.exists():
        shutil.rmtree(work)
    (work / "kernels").mkdir(parents=True)
    (work / ".claude").mkdir()
    (work / "home").mkdir()
    (work / "kernels" / "work.py").write_text(WORK_PY, encoding="utf-8")
    (work / "CLAUDE.md").write_text(CLAUDE_MD, encoding="utf-8")
    (work / ".claude" / "settings.local.json").write_text("{}\n", encoding="utf-8")
    _chown_tree(str(work), uid, gid)
    os.chmod(str(work), 0o777)

    # ---- 2) 真跑 claude（不是 root；--allowedTools 白名单，不用 skip-permissions）
    # 模型单轮不一定一次把活干完（实测 300s 会「采了 PMC 但 evidence 还没写」就被杀），
    # 所以给一次**针对性续跑**：只补最后一步，别重做全部。
    attempts = []
    ev_path = None
    budget = [TIMEOUT_S, FOLLOWUP_TIMEOUT_S]
    for idx, prompt in enumerate((PROMPT, FOLLOWUP_PROMPT)):
        attempt_timeout = budget[idx]
        script = (
            'set -a; . "%(env_file)s"; set +a\n'
            'export ANTHROPIC_BASE_URL="${ANTHROPIC_BASE_URL%%/}"\n'
            'export HOME="%(home)s"\n'
            'export CLAUDE_CODE_ENABLE_TELEMETRY=0 DISABLE_TELEMETRY=1 '
            'DISABLE_ERROR_REPORTING=1 DISABLE_AUTOUPDATER=1 '
            'DISABLE_NON_ESSENTIAL_MODEL_CALLS=1 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1\n'
            'cd "%(work)s"\n'
            'timeout %(timeout)d "%(claude)s" -p "%(prompt)s" --output-format json '
            '--max-budget-usd 0.5 '
            '--allowedTools Bash Read Write </dev/null '
            '>claude_out.%(i)d.json 2>claude_err.%(i)d.txt\n'
            'echo "claude_rc=$?" > claude_rc.%(i)d.txt\n'
        ) % {"env_file": env_file, "home": work / "home", "work": work,
             "timeout": attempt_timeout, "claude": CLAUDE, "prompt": prompt, "i": idx}
        t0 = time.time()
        subprocess.run(["su", "-s", "/bin/bash", AGENT_USER, "-c", script],
                       capture_output=True, text=True, timeout=attempt_timeout + 120)
        wall_s = round(time.time() - t0, 1)
        rc_file = work / ("claude_rc.%d.txt" % idx)
        attempts.append({"prompt": prompt, "wall_s": wall_s,
                         "rc": rc_file.read_text(encoding="utf-8").strip()
                         if rc_file.exists() else None})
        ev_path = _find_evidence(work)
        if ev_path:
            break

    # ---- 3) 从 transcript 核验「确实调了 PMC」-----------------------------
    home = work / "home"
    project_dirs = [os.path.join(home, ".claude", "projects")]
    project_dirs += glob.glob(os.path.join(str(work), ".claude", "projects"))
    calls = _tool_calls(project_dirs)
    cmds = _bash_commands(calls)
    # 兼容 transcript 落在 agent 用户真实 HOME 的情况（只扫最新的、cwd 匹配的目录）
    if not cmds:
        real_dirs = glob.glob("/home/%s/.claude/projects/*pmc-l3*" % AGENT_USER)
        calls = _tool_calls(real_dirs)
        cmds = _bash_commands(calls)
    pmc_hits = [c for c in cmds if "hipprof" in c and "--pmc" in c]
    transcript_files = sorted({c["transcript"] for c in calls})

    def _read(name, limit=None):
        p = work / name
        if not p.is_file():
            return "?"
        txt = p.read_text(encoding="utf-8", errors="replace")
        return txt[:limit] if limit else txt

    assert pmc_hits, (
        "agent 没有真的调 hipprof --pmc！\n"
        "attempts=%s\n"
        "所有 bash 调用=%r\n"
        "transcript=%r\n"
        "stdout(0)=%s\nstderr(0)=%s"
        % (attempts, cmds[:40], transcript_files,
           _read("claude_out.0.json", 2000), _read("claude_err.0.txt", 2000)))

    # ---- 4) 核验 evidence.json 里的真实数字（lds 来自 PMC CSV）------------
    ev_path = _find_evidence(work)
    assert ev_path, "agent 没产出 evidence.json（工作目录：%s）" % work
    ev = json.loads(Path(ev_path).read_text(encoding="utf-8"))
    assert ev.get("tool") == "hipprof", "evidence.tool 必须是真工具名 hipprof：%r" % ev.get("tool")
    assert ev.get("source_csv"), "evidence 必须记录 source_csv"
    kernels = ev.get("kernels") or []
    assert kernels, "evidence.kernels 为空 —— 没有从 PMC CSV 里取到任何 kernel"
    ldss = [k.get("lds") for k in kernels if isinstance(k, dict) and k.get("lds") is not None]
    assert ldss and any(int(x) > 0 for x in ldss), \
        "evidence 里没有真实的 lds 数字（PMC CSV 的 lds 列）：%r" % kernels[:3]
    assert any(k.get("wave_size") == 64 for k in kernels if isinstance(k, dict)), kernels[:3]
    # source_csv 必须真的存在且是 PMC CSV（有 GRBM_COUNT/KernelName 列）
    src = ev.get("source_csv")
    if not os.path.isabs(src):
        src = str(work / src)
    if os.path.isfile(src):
        head = open(src, encoding="utf-8", errors="replace").readline()
        assert "KernelName" in head and "lds" in head, "source_csv 不像 hipprof PMC CSV：%s" % head[:200]

    # ---- 5) 留档（runs/ 是 gitignored 的运行态证据目录）--------------------
    archive = REPO / "runs" / "l3" / ("pmc-claude-%s" % stamp)
    archive.mkdir(parents=True, exist_ok=True)
    (archive / "work").mkdir(exist_ok=True)
    for name in ("CLAUDE.md", "evidence.json"):
        p = work / name
        if p.is_file():
            shutil.copy2(p, archive / name)
    for idx in range(len(attempts)):
        for name in ("claude_out.%d.json" % idx, "claude_err.%d.txt" % idx,
                     "claude_rc.%d.txt" % idx):
            p = work / name
            if p.is_file():
                shutil.copy2(p, archive / name)
    (archive / "pmc_bash_calls.json").write_text(
        json.dumps(pmc_hits, ensure_ascii=False, indent=2), encoding="utf-8")
    (archive / "transcript_paths.json").write_text(
        json.dumps(transcript_files, ensure_ascii=False, indent=2), encoding="utf-8")
    (archive / "summary.json").write_text(json.dumps({
        "attempts": attempts, "pmc_calls": pmc_hits,
        "evidence_path": str(ev_path), "tool": ev.get("tool"),
        "source_csv": src, "kernels": kernels[:5],
        "transcript_files": transcript_files,
        "claude_bin": CLAUDE, "agent_user": AGENT_USER,
        "note": "L3 真跑证据；runs/ 不入库（.gitignore **/runs/）",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("L3 PASS：agent 真调了 PMC；证据归档 %s" % archive)
