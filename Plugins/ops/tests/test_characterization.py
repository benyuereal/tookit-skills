#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""loop / nextstep / persist 拆分前的**特征测试网**（characterization tests）。

## 这个文件是干什么的

P3 要把三个巨型文件拆开：
  - `Plugins/ops/engine/loop.py`     7257 行（`cmd_run` 979 行 / CC284，`cmd_status` 329/107）
  - `Plugins/ops/engine/nextstep.py` 5225 行（`_plan_next_impl` **1956 行 / CC463**）
  - `Plugins/ops/engine/persist.py`  2888 行（`verify_readback` 207 行、`persist_attempt` 170 行）
（行数/CC 由 P0-E 审计口径复核，见 `docs/design/P3-SPLIT-PLAN.md`）

拆分是"纯搬运"，但**对外输出是给 agent 的契约**：`status` 少一行、
`next --json` 的 `cmd` 多一个空格、`persist` 少写一类产物 —— 单元测试可能照旧绿，
而真实臂的行为已经变了。所以这里用最笨也最可靠的守卫：

  1) 用**真实卡**（moe / flash-mla / silu-mul）造临时副本；
  2) 逐条跑 CLI，把 `(rc, stdout)` **逐字节**存成快照；
  3) 以后每次跑测试都比对；重构前后必须 100% 相同。

这不是"测实现细节"，是冻结**对外可观察行为**（stdout + 退出码）。
结构化 JSON 的字段顺序、文案里的全角标点、命令串里的路径形式，都算契约。

## 覆盖范围（25 个快照）

| 类别 | 命令 | 卡 |
|---|---|---|
| 必冻结 CLI | `loop.py status --json` / `next --json` / `queue` / `toolbox --all` | moe / flash-mla / silu-mul |
| 渲染路径（人读） | `loop.py status`（`--json` 下人类可读部分走 stderr，这里单独冻 stdout 渲染） | 同上 |
| 简报关键行 | `scripts/brief.py --card <卡> --dry-run` 里含「当前最强/可及率/已证伪/优化策略/该往哪走」的行 | 同上 |
| 带账本历史 | 带 2 条 ACCEPTED/REJECTED 记录的临时卡：`status --json` / `next --json` / `report --json` / `claim --json` / `claim --tag` | moe 副本 |
| persist 子步骤 | `persist_attempt(dry_run=True/False)` 的完整报告（写回 12 类产物 + 读回验证） | moe 副本 + attempt-1 fixture |

## 怎么生成 / 更新快照

快照必须在**规范环境**（GPU 开发容器，`/opt/dtk` 存在；卡依赖 torch/tilelang/lightop）
里生成，因为 `status`/`next` 的 preflight 会真的 import 卡 `_common.py` 并 smoke
`build_inputs()` —— 换一台没有 DTK/torch 的机器，输出本来就不一样，快照没有意义。

    OPS_CHAR_REGEN=1 python3 -m pytest Plugins/ops/tests/test_characterization.py -q

生成期有一道保险：若某条命令 **rc<0（被信号杀死）**，默认拒绝写入快照并报错 ——
崩溃是环境/卡的问题，不是可冻结的对外行为。确需记录时显式设 `OPS_CHAR_ALLOW_CRASH=1`。

重新生成后必须 `git diff Plugins/ops/tests/fixtures/char_snapshots/` 逐条 review，
**不允许顺手 regen 掩盖回归**。

不在规范环境（例如本地 macOS）时整个文件声明式 skip；快照文件缺失时逐条 skip
（用于"代码先入库、快照稍后由容器生成"的过渡期），所以离线状态下不会红。

## A/B 指南：怎么对比重构前/后的输出

### 方式 A：worktree（推荐，完全不碰当前工作树）

    # 1. 重构前 commit 建一个只读 worktree
    git worktree add /tmp/char-base <重构前的 commit>
    ( cd /tmp/char-base
      OPS_CHAR_REGEN=1 python3 -m pytest Plugins/ops/tests/test_characterization.py -q
      pytest Plugins/ops/tests/test_characterization.py -q )   # 自洽：regen 后必须自己跟自己一致

    # 2. 在重构分支上直接跑（不要 regen）
    python3 -m pytest Plugins/ops/tests/test_characterization.py -q

    # 3. 若红了想定位：两边的快照目录直接 diff（路径随分支不同）
    diff -ru \
      /tmp/char-base/Plugins/ops/tests/fixtures/char_snapshots \
      Plugins/ops/tests/fixtures/char_snapshots

### 方式 B：git stash（只有一个工作树时）

    # 把重构改动临时收起 → 在旧代码上生成快照到临时目录
    git stash push -u
    OPS_CHAR_REGEN=1 python3 -m pytest Plugins/ops/tests/test_characterization.py -q
    cp -r Plugins/ops/tests/fixtures/char_snapshots /tmp/char-snap-old
    git checkout -- Plugins/ops/tests/fixtures/char_snapshots   # 快照回到已提交版本
    git stash pop
    # 在新代码上跑对比；红了再看 diff
    python3 -m pytest Plugins/ops/tests/test_characterization.py -q

### 判定口径

- **红 = 行为变了**，先假定是 bug；unified diff 会指出哪条用例、哪一行。
- 确认是"故意改对外输出"的，才允许在**同一个重构 commit** 里 regen，并在 commit
  message 写明变了哪条、为什么；禁止单独一个"refresh snapshots"提交掩盖回归。
- P3-SPLIT-PLAN.md 的每一步都标注了"该步必须保持绿的 char 用例子集"。

## 归一化（只做已知前缀替换，不做模糊处理）

- 仓库根 → `<REPO>`（命令串里出现的绝对路径）
- 本次用例的临时根 → `<TMP>`（卡副本、fake repo、attempt fixture 都在这里）
- persist 报告里的 `started_at`/`finished_at` 与 ISO 时间戳 → `<TS>`（唯一允许不冻结的字段）
- 其它一律逐字节比：**不做空白折叠、不做行序排序**。
"""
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

# ══════════════════════════════════════════════════════════════ 路径与常量

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
ENGINE = OPS / "engine"
SKILLS = OPS / "skills"
LOOP = ENGINE / "loop.py"
BRIEF = REPO / "scripts" / "brief.py"
PERSIST = ENGINE / "persist.py"
SNAPSHOTS = Path(__file__).resolve().parent / "fixtures" / "char_snapshots"

#: 三条要求覆盖的卡（真实卡，不是测试卡）。
CARD_NAMES = ("op-moe-layer-l1", "op-flash-mla", "op-silu-mul")

#: 再造一个「仓库」出来：卡放在 <fake-repo>/Plugins/ops/skills/<卡>，
#: 引擎里凡是按"卡向上 N 层找 repo"的路径解析才能照常工作。
FAKE_CARD_REL = Path("Plugins") / "ops" / "skills"

#: 必冻结的 CLI（(快照后缀, argv)）。task-47 点名要冻结的 4 条。
REQUIRED_CLI = (
    ("status_json", ("status", "--json")),
    ("next_json", ("next", "--json")),
    ("queue", ("queue",)),
    ("toolbox_all", ("toolbox", "--all")),
)

#: 额外冻结的渲染路径：`status --json` 下人类可读输出走 stderr，
#: 而 `cmd_status` 的渲染逻辑（329 行）正是拆分风险区 —— 用不带 --json 的
#: `status` 把这段人读输出冻到 stdout。
RENDER_CLI = (("status_plain", ("status",)),)

#: brief 关键行的过滤正则（只冻结"结论行"，不冻结整份 100+ 行简报）。
BRIEF_KEY_RE = re.compile(r"当前最强|可及率|已证伪|优化策略|该往哪走")

#: 带账本历史的用例（在 moe 卡副本上 seed 2 条记录）。
HISTORY_CASES = (
    ("status_json", ("status", "--json")),
    ("next_json", ("next", "--json")),
    ("report_json", ("report", "--json")),
    ("claim_json", ("claim", "--json")),
    ("claim_tag_json", ("claim", "--tag", "impl-hip", "--json")),
)

#: 复制卡时丢掉的**运行态/缓存**目录：`runs/` 是 gitignore 的本机账本
#: （让快照随宿主环境漂移的东西），必须丢；`results/` 是入库的交付数据，要留。
COPY_IGNORE = shutil.ignore_patterns(
    "runs", "__pycache__", "*.pyc", ".pytest_cache", ".DS_Store", "._*",
    ".git", ".ipynb_checkpoints",
)

REGEN = os.environ.get("OPS_CHAR_REGEN", "").strip().lower() in (
    "1", "true", "yes", "on", "regen")

#: 生成快照时是否允许把"进程被信号杀死"（rc<0）的输出冻进基线。
#: 默认禁止：崩溃是环境/卡的问题，不是可冻结的对外行为；确需记录时显式置 1 并在
#: handoff 里写原因。
ALLOW_CRASH = os.environ.get("OPS_CHAR_ALLOW_CRASH", "").strip().lower() in (
    "1", "true", "yes", "on")

#: 规范环境 = GPU 开发容器（DTK 在 /opt/dtk）。卡把 DTK/torch/tilelang/lightop
#: 当成运行前提；在别的机器上输出不同是**环境**不同，不是行为变了。
CANONICAL_ENV = Path("/opt/dtk").is_dir()

pytestmark = [
    pytest.mark.slow,          # 单文件 >10s：快速道默认排除，全量默认跑
    pytest.mark.skipif(
        not CANONICAL_ENV,
        reason="特征快照只在 GPU 开发容器（/opt/dtk）内生成/校验；"
               "非规范环境的输出差异不代表引擎行为变化"),
]


# ══════════════════════════════════════════════════════════════ 环境与归一化


def _child_env(tmp: Path) -> dict:
    """给 CLI 子进程的最小可复现环境。

    必须钉死的三件事：
      1. `OPS_ARTIFACTS_LEGACY=1`：账本位置固定为「卡内 runs/loop」，否则
         `read_records` 会去读 `<REPO>/.artifacts/local/<卡>_local`（宿主运行态），
         同一份快照在不同机器/不同时刻会读到不同记录；
      2. `DCU_TOOLKIT_SHARED=<REPO>`：flash-mla 卡按相对层级找不到 `scripts/opbench.py`
         时会退回共享层定位，显式钉到本仓库，避免宿主环境变量影响；
      3. 丢掉调用者继承的 `OPS_*`/`OPBENCH_*`/`PYTEST*`：死线、预算、fail-closed
         之类的开关会改变输出，测试不能被外层 shell 污染。
    """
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
    """只替换两个已知前缀：仓库根、本用例临时根。其余逐字节保留。"""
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
    """快照文件 = 两行头（rc + 命令行）+ 原样输出。"""
    if not body.endswith("\n"):
        body += "\n"
    return "# rc: %d\n# command: %s\n%s" % (int(rc), command, body)


def _rc_of(snapshot_text: str) -> int:
    """从快照文件头解析 rc（仅生成期用：判断是否把崩溃冻进基线）。"""
    m = re.match(r"# rc: (-?\d+)", snapshot_text)
    return int(m.group(1)) if m else 0


# ══════════════════════════════════════════════════════════════ 临时仓库/卡


def _fake_repo(tmp: Path) -> Path:
    root = tmp / "repo"
    (root / FAKE_CARD_REL).mkdir(parents=True, exist_ok=True)
    return root


def _copy_card(tmp: Path, card_name: str) -> Path:
    """把真实卡复制成临时副本（不碰仓库里的真卡）。"""
    src = SKILLS / card_name
    assert src.is_dir(), "真实卡不存在：%s" % src
    dst = _fake_repo(tmp) / FAKE_CARD_REL / card_name
    shutil.copytree(src, dst, symlinks=True, ignore=COPY_IGNORE)
    return dst


#: 带账本历史的合成记录。
#: 只冻结「引擎怎么读/怎么用记录」，不冻结真实臂跑出来的数；字段取
#: `test_loop._record` / `test_persist._rec` 的既有夹具口径（不是新发明 schema）。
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


# ══════════════════════════════════════════════════════════════ 子进程封装


def _run(argv: list, tmp: Path, card: Path) -> dict:
    """跑一条 CLI 并返回 (rc, stdout, 归一化前的 argv 展示串)。"""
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
    # 展示串里 -C 的值换成 <TMP>... 便于阅读；实际比较只看归一化后的 stdout
    res["command"] = res["command"].replace("<CARD>", str(card))
    return res


def _run_brief(tmp: Path, card: Path) -> dict:
    return _run([str(BRIEF), "--card", str(card), "--dry-run"], tmp, card)


# ══════════════════════════════════════════════════════════════ 用例构造器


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
        # 只冻结结论行（顺序保持原样）；stderr 的 INFO/WARN 是诊断信息，不冻。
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


#: persist 用例的 fake attempt：`attempt-1/skill/` + `.artifacts/C/<卡>_attempt-1/`。
#: 布局照 `tests/test_persist.py` 的既有夹具（不是新 schema）：账本同时写
#: .artifacts 主位置与卡内镜像，验证 persist 的去重/写回/读回三段。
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
    """按路径加载 persist.py（同 test_persist.py 的装载方式，不 import 包）。"""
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
    """造一棵 fake 仓库 + 一个最小 attempt-1（只写 tmp 副本，不碰真卡）。

    :param with_brief: 是否复制 `scripts/brief.py` 进 fake 仓库。
        False → `_step_brief` 走 `unavailable` 分支，且 dry_run 真正零写盘；
        True  → `_step_brief` 走真渲染分支（real_run 用例用它覆盖渲染路径）。
    """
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

    # candidates.yaml：真实卡 + 一条新候选/方向/证伪（覆盖 candidates_merge 的追加分支）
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
    # sediment：attempt 里新增的机制沉淀文档（kernels/ 是 SEDIMENT_DIRS 之一）
    _write(att_card / "kernels/CHAR-FAQ.md", "char 快照夹具沉淀（合成）\n")
    if with_brief:
        # persist 的 brief 步骤需要 <repo>/scripts/brief.py 才能刷新简报。
        (repo_root / "scripts").mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(BRIEF), str(repo_root / "scripts" / "brief.py"))
    return repo_root, attempt, card_name


_ISO_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")


def _strip_volatile(obj, tmp: Path):
    """递归归一化 persist 报告：路径前缀 + 时间戳（其余字段全冻结）。"""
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


# ══════════════════════════════════════════════════════════════ 用例表

CASES = {}
for _card in CARD_NAMES:
    for _label, _argv in REQUIRED_CLI:
        CASES["%s__%s" % (_card, _label)] = _case_cli(_card, _argv)
    for _label, _argv in RENDER_CLI:
        CASES["%s__%s" % (_card, _label)] = _case_cli(_card, _argv)
    CASES["%s__brief_key" % _card] = _case_brief(_card)
for _label, _argv in HISTORY_CASES:
    CASES["history_moe__%s" % _label] = _case_history(_argv)
CASES["persist__dry_run"] = _case_persist(True)
CASES["persist__real_run"] = _case_persist(False)


# ══════════════════════════════════════════════════════════════ 测试


@pytest.mark.parametrize("case", sorted(CASES))
def test_snapshot(case, tmp_path):
    """输出必须与快照逐字节一致（缺失则 skip：快照由 GPU 容器生成）。"""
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
    """快照文件与用例必须一一对应（删用例不删快照 = 假绿）。"""
    have = {p.stem for p in SNAPSHOTS.glob("*.txt")} if SNAPSHOTS.is_dir() else set()
    if not have:
        pytest.skip("还没有生成任何快照（待 GPU 容器生成，见快照目录 README）")
    assert have == set(CASES), (
        "多出来的快照：%s；缺的快照：%s；生成：OPS_CHAR_REGEN=1 python3 -m pytest %s -q"
        % (sorted(have - set(CASES)), sorted(set(CASES) - have),
           Path(__file__).name))


def test_snapshots_have_no_machine_paths():
    """快照里不许残留机器相关绝对路径（换了工作目录/用户就比不过了）。"""
    if not SNAPSHOTS.is_dir():
        pytest.skip("还没生成快照")
    # 只查"本仓/本机"残留；卡证据里引用的外部路径（如 /workspace/tilelang-hygon）
    # 是卡数据的一部分，属于被冻结的输出，不算机器路径。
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
    """静态契约：3 张卡 × 4 条必冻结 CLI 都在用例表里（不需要快照）。"""
    missing = []
    for card in CARD_NAMES:
        for label, _argv in REQUIRED_CLI:
            key = "%s__%s" % (card, label)
            if key not in CASES:
                missing.append(key)
    assert missing == [], "task-47 要求冻结的子命令缺失：%s" % missing
    assert "persist__real_run" in CASES and "persist__dry_run" in CASES


def test_persist_dry_run_writes_nothing(tmp_path):
    """persist dry_run 必须只算不写：fake 仓库里的文件一个都不许变。"""
    repo_root, attempt, card_name = _build_persist_fixture(tmp_path)

    def digest(root: Path) -> dict:
        out = {}
        for p in sorted(root.rglob("*")):
            if p.is_file():
                out[str(p.relative_to(root))] = hashlib.sha256(
                    p.read_bytes()).hexdigest()
        return out

    before = digest(repo_root)
    mod = _load_persist()
    mod.persist_attempt(attempt, card_name, dry_run=True, repo_root=repo_root)
    after = digest(repo_root)
    changed = sorted(set(before) ^ set(after)) + \
        sorted(k for k in before if k in after and before[k] != after[k])
    assert changed == [], "dry_run 改动了 fake 仓库：%s" % changed[:8]
