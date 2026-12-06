from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
ENGINE = OPS / "engine"
SKILLS = OPS / "skills"
LOOP = ENGINE / "loop.py"
BRIEF = REPO / "scripts" / "brief.py"
PERSIST = ENGINE / "persist.py"
SNAPSHOTS = Path(__file__).resolve().parent / "fixtures" / "char_snapshots"

CARD_NAMES = ("op-moe-layer-l1", "op-flash-mla", "op-silu-mul")

FAKE_CARD_REL = Path("Plugins") / "ops" / "skills"

REQUIRED_CLI = (
    ("status_json", ("status", "--json")),
    ("next_json", ("next", "--json")),
    ("queue", ("queue",)),
    ("toolbox_all", ("toolbox", "--all")),
)

RENDER_CLI = (("status_plain", ("status",)),)

BRIEF_KEY_RE = re.compile(r"当前最强|可及率|已证伪|优化策略|该往哪走")

HISTORY_CASES = (
    ("status_json", ("status", "--json")),
    ("next_json", ("next", "--json")),
    ("report_json", ("report", "--json")),
    ("claim_json", ("claim", "--json")),
    ("claim_tag_json", ("claim", "--tag", "impl-hip", "--json")),
)

COPY_IGNORE = shutil.ignore_patterns(
    "runs", "__pycache__", "*.pyc", ".pytest_cache", ".DS_Store", "._*",
    ".git", ".ipynb_checkpoints",
)

REGEN = os.environ.get("OPS_CHAR_REGEN", "").strip().lower() in (
    "1", "true", "yes", "on", "regen")
ALLOW_CRASH = os.environ.get("OPS_CHAR_ALLOW_CRASH", "").strip().lower() in (
    "1", "true", "yes", "on")
CANONICAL_ENV = Path("/opt/dtk").is_dir()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.char,
    pytest.mark.slow,          # 单文件 >10s：快速道默认排除，全量默认跑
    pytest.mark.skipif(
        not CANONICAL_ENV,
        reason="特征快照只在 GPU 开发容器（/opt/dtk）内生成/校验；"
               "非规范环境的输出差异不代表引擎行为变化"),
]

def _child_env(tmp: Path) -> dict:
    env = {}
    for key, val in os.environ.items():
        if key.startswith(("OPS_", "OPBENCH_", "PYTEST")):
            continue
        env[key] = val
    env.pop("PYTHONPATH", None)
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "DCU_TOOLKIT_SHARED": str(REPO),
        "OPS_ARTIFACTS_LEGACY": "1",
        "TMPDIR": str(tmp),
    })
    return env

def _norm(text: str, tmp: Path) -> str:
    pairs = [
        (str(REPO), "<REPO>"),
        (str(Path(REPO).resolve()), "<REPO>"),
        (str(tmp), "<TMP>"),
        (str(Path(tmp).resolve()), "<TMP>"),
    ]
    for raw, tag in pairs:
        if raw:
            text = text.replace(raw, tag)
    return text

def _wrap(rc: int, command: str, body: str) -> str:
    if not body.endswith("\n"):
        body += "\n"
    return "# rc: %d\n# command: %s\n%s" % (int(rc), command, body)

def _rc_of(snapshot_text: str) -> int:
    m = re.match(r"# rc: (-?\d+)", snapshot_text)
    return int(m.group(1)) if m else 0

def _fake_repo(tmp: Path) -> Path:
    root = tmp / "repo"
    (root / FAKE_CARD_REL).mkdir(parents=True, exist_ok=True)
    return root

def _copy_card(tmp: Path, card_name: str) -> Path:
    src = SKILLS / card_name
    assert src.is_dir(), "真实卡不存在：%s" % src
    dst = _fake_repo(tmp) / FAKE_CARD_REL / card_name
    shutil.copytree(src, dst, symlinks=True, ignore=COPY_IGNORE)
    return dst
HISTORY_RECORDS = (
    {
        "ts": "2026-12-02T15:34:02", "card": "op-moe-layer-l1", "tag": "impl-hip",
        "skv": 0, "shape": {"_name": "pub-2048"},
        "base_ms": 0.15712, "base_mad": 0.0021, "cand_ms": 0.15420, "mad": 0.0019,
        "delta_pct": -1.86, "decision": "ACCEPTED",
        "reason": "显著变快 1.86%（|Δ|=0.00292 > 3×MAD=0.0063）",
        "measure_mode": "event_batched", "iters": 50, "significant": True,
        "impl": "baselines/impl-hip.py:moe_layer",
        "command": "python3 ab.py --shape pub-2048",
        "evidence_kind": "independent_reference", "acc_ok": True,
        "caliber": {"what": "kernel", "alloc": "graph", "state": "clean",
                    "shape": "pub-2048", "device": "gfx938"},
        "env": {"torch": "2.4.0", "hip": "6.2", "device": "gfx938"},
        "code": {"impl_sha256": "a" * 64},
        "level": "P2", "action": "ab_test", "backend": "triton",
    },
    {
        "ts": "2026-12-02T15:36:00", "card": "op-moe-layer-l1", "tag": "impl-kpack",
        "skv": 0, "shape": {"_name": "pub-4096"},
        "base_ms": 0.26072, "base_mad": 0.0031, "cand_ms": 0.26510, "mad": 0.0029,
        "delta_pct": 1.68, "decision": "REJECTED_NO_GAIN",
        "reason": "显著变慢 1.68%（|Δ|=0.00438 > 3×MAD=0.0087）",
        "measure_mode": "event_batched", "iters": 50, "significant": True,
        "impl": "baselines/impl-kpack.py:moe_layer",
        "command": "python3 ab.py --shape pub-4096",
        "evidence_kind": "independent_reference", "acc_ok": True,
        "caliber": {"what": "kernel", "alloc": "graph", "state": "clean",
                    "shape": "pub-4096", "device": "gfx938"},
        "env": {"torch": "2.4.0", "hip": "6.2", "device": "gfx938"},
        "code": {"impl_sha256": "b" * 64},
        "level": "P2", "action": "ab_test", "backend": "triton",
    },
)

def _copy_card_with_history(tmp: Path) -> Path:
    card = _copy_card(tmp, "op-moe-layer-l1")
    loop_dir = card / "runs" / "loop"
    loop_dir.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n"
                   for r in HISTORY_RECORDS)
    (loop_dir / "20261202.jsonl").write_text(body, encoding="utf-8")
    return card

def _run(argv: list, tmp: Path, card: Path) -> dict:
    env = _child_env(tmp)
    proc = subprocess.run(
        [sys.executable] + argv, cwd=str(tmp / "repo"), env=env,
        capture_output=True, text=True, timeout=900, errors="replace",
    )
    shown = ["loop.py" if Path(argv[0]) == LOOP else Path(argv[0]).name]
    for x in argv[1:]:
        shown.append("<CARD>" if x == str(card) else x)
    return {"rc": proc.returncode, "stdout": proc.stdout,
            "command": " ".join(shown), "argv": argv}

def _run_loop(tmp: Path, card: Path, args) -> dict:
    argv = [str(LOOP), "-C", str(card)] + list(args)
    res = _run(argv, tmp, card)
    res["command"] = res["command"].replace("<CARD>", str(card))
    return res

def _run_brief(tmp: Path, card: Path) -> dict:
    return _run([str(BRIEF), "--card", str(card), "--dry-run"], tmp, card)

def _case_cli(card_name: str, args) -> "callable":
    def build(tmp: Path) -> str:
        card = _copy_card(tmp, card_name)
        res = _run_loop(tmp, card, args)
        return _wrap(res["rc"], _norm(res["command"], tmp),
                     _norm(res["stdout"], tmp))
    return build

def _case_brief(card_name: str) -> "callable":
    def build(tmp: Path) -> str:
        card = _copy_card(tmp, card_name)
        res = _run_brief(tmp, card)
        lines = [ln for ln in res["stdout"].splitlines() if BRIEF_KEY_RE.search(ln)]
        body = "\n".join(lines)
        header = "# filtered: %s（brief 关键行，非全文）" % BRIEF_KEY_RE.pattern
        return header + "\n" + _wrap(res["rc"], _norm(res["command"], tmp),
                                     _norm(body, tmp))
    return build

def _case_history(args) -> "callable":
    def build(tmp: Path) -> str:
        card = _copy_card_with_history(tmp)
        res = _run_loop(tmp, card, args)
        return _wrap(res["rc"], _norm(res["command"], tmp),
                     _norm(res["stdout"], tmp))
    return build
_PERSIST_RECORDS = (
    {"ts": "2026-12-02T15:34:02", "card": "op-moe-layer-l1", "tag": "impl-hip",
     "skv": 0, "shape": {"_name": "pub-2048"},
     "base_ms": 0.15712, "base_mad": 0.0021, "cand_ms": 0.15420, "mad": 0.0019,
     "delta_pct": -1.86, "decision": "ACCEPTED", "reason": "显著变快 1.86%",
     "measure_mode": "event_batched", "iters": 50, "significant": True,
     "impl": "baselines/impl-hip.py:moe_layer",
     "command": "python3 ab.py --shape pub-2048",
     "evidence_kind": "independent_reference", "acc_ok": True,
     "caliber": {"what": "kernel", "alloc": "graph", "state": "clean",
                 "shape": "pub-2048", "device": "gfx938"},
     "env": {"torch": "2.4.0", "hip": "6.2", "device": "gfx938"},
     "code": {"impl_sha256": "a" * 64},
     "level": "P2", "action": "ab_test", "backend": "triton"},
    {"ts": "2026-12-02T15:36:00", "card": "op-moe-layer-l1", "tag": "impl-kpack",
     "skv": 0, "shape": {"_name": "pub-4096"},
     "base_ms": 0.26072, "base_mad": 0.0031, "cand_ms": 0.25710, "mad": 0.0029,
     "delta_pct": -1.39, "decision": "ACCEPTED", "reason": "显著变快 1.39%",
     "measure_mode": "event_batched", "iters": 50, "significant": True,
     "impl": "baselines/impl-kpack.py:moe_layer",
     "command": "python3 ab.py --shape pub-4096",
     "evidence_kind": "independent_reference", "acc_ok": True,
     "caliber": {"what": "kernel", "alloc": "graph", "state": "clean",
                 "shape": "pub-4096", "device": "gfx938"},
     "env": {"torch": "2.4.0", "hip": "6.2", "device": "gfx938"},
     "code": {"impl_sha256": "b" * 64},
     "level": "P2", "action": "ab_test", "backend": "triton"},
)

def _load_persist():
    key = "_ops_persist_char"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, str(PERSIST))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod

def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    elif isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

def _build_persist_fixture(tmp: Path, *, with_brief: bool = False) -> tuple:
    card_name = "op-moe-layer-l1"
    card = _copy_card(tmp, card_name)
    repo_root = tmp / "repo"
    attempt = tmp / "attempt-1"
    att_card = attempt / "skill" / FAKE_CARD_REL / card_name
    for rel in ("runs/loop", "runs/receipts", "knowledge", "baselines",
                "runs/advance", "kernels"):
        (att_card / rel).mkdir(parents=True, exist_ok=True)
    clog = (attempt / "skill" / ".artifacts" / "C"
            / (card_name + "_attempt-1") / "runs" / "loop")
    clog.mkdir(parents=True, exist_ok=True)
    import yaml
    doc = yaml.safe_load((card / "candidates.yaml").read_text(encoding="utf-8")) or {}
    if isinstance(doc, dict):
        doc.setdefault("candidates", []).append({
            "id": "char-impl-x", "priority": 30, "direction": "char-probe",
            "status": "pending", "hypothesis": "char 快照夹具（合成）"})
        doc.setdefault("directions", []).append({
            "id": "char-probe", "statement": "char 快照夹具方向"})
        doc.setdefault("refuted", []).append({
            "id": "char-impl-y", "kind": "impl", "direction": "char-probe",
            "reason": "char 快照夹具证伪"})
    else:
        doc = (doc or []) + [{
            "id": "char-impl-x", "priority": 30, "direction": "char-probe",
            "status": "pending", "hypothesis": "char 快照夹具（合成）"}]
    _write(att_card / "candidates.yaml",
           yaml.safe_dump(doc, allow_unicode=True, sort_keys=False))
    ledger = "".join(json.dumps(r, ensure_ascii=False) + "\n"
                     for r in _PERSIST_RECORDS)
    _write(clog / "20261202.jsonl", ledger)                 # .artifacts 主位置
    _write(att_card / "runs/loop/20261202.jsonl", ledger)   # 卡内镜像（去重用）
    rid = "20261202T153326-aaaaaa"
    _write(att_card / "runs/receipts" / (rid + ".json"), {
        "schema": 1, "receipt_id": rid, "issued_by": "loop.py::run",
        "card": card_name, "measure_mode": "event_batched", "shape": "pub-2048",
        "base_ms": 0.15712, "cand_ms": 0.1542, "iters": 50,
        "ts": "2026-12-02T15:33:26"})
    _write(att_card / "knowledge/best_known.json", {
        "schema": 1, "card": card_name, "updated": "2026-12-06T02:00:00",
        "best": {"pub-2048": {"ms": 0.1542, "variant": "impl-hip"}}})
    _write(clog / "base.json", {
        "base": "impl-hip", "ms": 0.1542, "source_tag": "impl-hip",
        "ts": "2026-12-02T16:00:00", "prev": "impl-kpack",
        "evidence_kind": "real_bench"})
    _write(att_card / "runs/advance/overlay.yaml",
           'updated_at: "2026-12-02T16:00:00"\n'
           'candidates:\n- id: auto-impl-hip\n  source: advance\n')
    _write(att_card / "kernels/CHAR-FAQ.md", "char 快照夹具沉淀（合成）\n")
    if with_brief:
        (repo_root / "scripts").mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(BRIEF), str(repo_root / "scripts" / "brief.py"))
    return repo_root, attempt, card_name
_ISO_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")

def _strip_volatile(obj, tmp: Path):
    if isinstance(obj, dict):
        out = {}
        for key, val in obj.items():
            if key in ("started_at", "finished_at"):
                out[key] = "<TS>"
            else:
                out[key] = _strip_volatile(val, tmp)
        return out
    if isinstance(obj, list):
        return [_strip_volatile(x, tmp) for x in obj]
    if isinstance(obj, str):
        val = _norm(obj, tmp)
        if _ISO_TS_RE.match(val):
            return "<TS>"
        return val
    return obj

def _case_persist(dry_run: bool) -> "callable":
    def build(tmp: Path) -> str:
        repo_root, attempt, card_name = _build_persist_fixture(
            tmp, with_brief=not dry_run)
        mod = _load_persist()
        report = mod.persist_attempt(attempt, card_name, dry_run=dry_run,
                                     repo_root=repo_root)
        report = _strip_volatile(report, tmp)
        body = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
        return "# persist_attempt(dry_run=%s) 报告（路径/时间戳已归一化）\n%s\n" % (
            dry_run, body)
    return build
CASES = {}
for _card in CARD_NAMES:
    for _label, _argv in REQUIRED_CLI:
        CASES["%s__%s" % (_card, _label)] = _case_cli(_card, _argv)
    for _label, _argv in RENDER_CLI:
        CASES["%s__%s" % (_card, _label)] = _case_cli(_card, _argv)
    CASES["%s__brief_key" % _card] = _case_brief(_card)
for _label, _argv in HISTORY_CASES:
    CASES["history_moe__%s" % _label] = _case_history(_argv)

@pytest.mark.parametrize("case", sorted(CASES))
def test_snapshot(case, tmp_path):
    got = CASES[case](tmp_path)
    path = SNAPSHOTS / ("%s.txt" % case)
    if REGEN:
        rc = _rc_of(got)
        if rc < 0 and not ALLOW_CRASH:
            pytest.fail(
                "快照生成时「%s」被信号杀死（rc=%d，stdout 为空/截断）："
                "这是环境或卡的问题，不是可冻结的对外行为。先修环境；确需冻结请"
                "设 OPS_CHAR_ALLOW_CRASH=1 并在 handoff 说明原因。" % (case, rc))
        SNAPSHOTS.mkdir(parents=True, exist_ok=True)
        path.write_text(got, encoding="utf-8", newline="\n")
        pytest.skip("已重新生成快照 %s" % path.name)
    if not path.is_file():
        pytest.skip(
            "缺快照 %s；在 GPU 容器内生成：OPS_CHAR_REGEN=1 python3 -m pytest "
            "%s -q" % (path.name, Path(__file__).name))
    want = path.read_text(encoding="utf-8")
    if got != want:
        diff = "\n".join(difflib.unified_diff(
            want.splitlines(), got.splitlines(), "快照", "现在",
            lineterm="", n=3))
        pytest.fail(
            "「%s」的可观察行为变了（P3 拆分期间 stdout/rc 是契约，不许悄悄改）：\n%s"
            % (case, diff))

def test_no_orphan_snapshots():
    have = {p.stem for p in SNAPSHOTS.glob("*.txt")} if SNAPSHOTS.is_dir() else set()
    if not have:
        pytest.skip("还没有生成任何快照（待 GPU 容器生成，见快照目录 README）")
    assert have == set(CASES), (
        "多出来的快照：%s；缺的快照：%s；生成：OPS_CHAR_REGEN=1 python3 -m pytest %s -q"
        % (sorted(have - set(CASES)), sorted(set(CASES) - have),
           Path(__file__).name))

def test_snapshots_have_no_machine_paths():
    if not SNAPSHOTS.is_dir():
        pytest.skip("还没生成快照")
    bad_patterns = [r"/Users/", r"/private/var/folders", r"/home/[A-Za-z0-9._-]+/",
                    r"/workspace/tookit-skills"]
    problems = []
    for path in sorted(SNAPSHOTS.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for pat in bad_patterns:
            if re.search(pat, text):
                problems.append("%s 含 %s" % (path.name, pat))
    assert problems == [], "快照里残留机器路径（归一化不全）：\n" + "\n".join(problems)

def test_required_subcommands_covered():
    missing = []
    for card in CARD_NAMES:
        for label, _argv in REQUIRED_CLI:
            key = "%s__%s" % (card, label)
            if key not in CASES:
                missing.append(key)
    assert missing == [], "task-47 要求冻结的子命令缺失：%s" % missing
