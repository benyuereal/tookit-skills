#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FIX16：「强制 HIP」×「方向预算耗尽」死锁的四条通道回归。

## 死锁（attempt-68 实测，agent 报告原文）

| rule_id | 拦住了什么 |
|---|---|
| `gate.language` | 新候选 `impl-g2bk32`（gemm2 BK=32，Triton）—— 卡声明 `force_language=hip` |
| `gate.run_target` | `run impl-kpack`（冠军）—— 重测 champion 不产生新结论 |
| `gate.run_target` | `run impl-hip-native` —— 禁止整层重写，只许分段 |
| `gpu.busy` | 最终 calibration（唯一放行的 run）—— 8 卡被外部占满 |

HIP 侧 5 个方向全 exhausted、`precision-drop` 被 contract 排除、Triton 新候选被语言门拒、
冠军重测被 run_target 拒、calibration 撞 GPU 忙 ⇒ **agent 无路可走但仍遵守规范**。
流程规范是好的，缺的是**规则出口**。

## 本文件锁 4 组 × ≥2 用例

1. **language 三种 `how_to_satisfy` 分支**（`segment` / `diagnostic` / `swap_library`）——
   按卡状态自动选，且给的必须是**可执行命令**（不是「去声明 language」）；
2. **diagnostic 通道走通但不 claim**：准入两条（purpose+diagnostic_only）缺一即拒；
   跑通后判定 `CALIBRATION_ONLY`、不进 best/claim/bench_std；交付参数硬拒；
3. **方向重开需证据**：无证据/旧口径（kernel:慢）拒；pmc/isa 新机制证据放行；
   `refutes` 归零、`status=open`、旧 DIRECTION_REFUTED 记录保留；
4. **冠军重测标 CALIBRATION_ONLY**：`--force`/`--recalibrate` 允许、其余拒；
   `--e2e` 的 FIX7 转正路径不受影响（不与 FIX7 冲突）。

全部走**真实现**（`engine/deadlock.py` / `engine/loop.py` / `engine/escalation.py`），
不 mock 判据本身 —— mock 掉判据的测试只能证明「测试自己一致」。
"""
import importlib.util
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
SKILLS = REPO / "Plugins" / "ops" / "skills"
DEADLOCK = ENGINE / "deadlock.py"
LOOP = ENGINE / "loop.py"
ESCALATION = ENGINE / "escalation.py"

_LOADED = {}


def _load(key, path):
    if key in _LOADED:
        return _LOADED[key]
    spec = importlib.util.spec_from_file_location(key, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[key]
        raise
    _LOADED[key] = mod
    return mod


@pytest.fixture(scope="module")
def dl():
    """`engine/deadlock.py`（FIX16 三条出路的唯一实现）。"""
    if str(ENGINE) not in sys.path:
        sys.path.insert(0, str(ENGINE))
    mod = _load("_fix16_deadlock", DEADLOCK)
    sys.modules.setdefault("_ops_engine_deadlock", mod)
    return mod


@pytest.fixture(scope="module")
def loop():
    mod = _load("_fix16_loop", LOOP)
    mod.MEMORY_WRITE = False
    return mod


def _ns(**kw):
    """`cmd_run` 需要的命名空间（默认值 = 真实 CLI 的默认语义）。"""
    base = dict(card=None, tags=[], force=False, skv=None, s=None, topk=None,
                nvalid=None, heads=None, rounds=None, tol=None,
                primary_qscale=None, stress_mult=None, no_acc=True,
                bench_std=None, deliver=None, report=None, e2e=None,
                promote_to_card=None, base_impl=None, analysis=None, gpu=None,
                diagnostic=False, recalibrate=False, repeat=1)
    base.update(kw)
    return SimpleNamespace(**base)


# ======================================================================
# 卡夹具：三类卡状态，对应三条 language 分支
# ======================================================================
def _write_card(root, name, doc, *, ab_body=None, kernels=()):
    card = root / name
    card.mkdir(parents=True, exist_ok=True)
    (card / "candidates.yaml").write_text(
        yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (card / "bench").mkdir(exist_ok=True)
    (card / "bench" / "ab.py").write_text(
        ab_body if ab_body is not None else _AB_STUB, encoding="utf-8")
    for rel in kernels:
        p = card / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# fixture\n", encoding="utf-8")
    return card


#: 最小 ab.py：只回一个 JSON（让 `_record_variant` 走完，不真测）
_AB_STUB = (
    "import sys, json\n"
    "_p = sys.argv[sys.argv.index('--json') + 1]\n"
    "json.dump({'runs': [], 'shape': {'_name': 'pub-1'}}, open(_p, 'w'))\n")

_AB_ONE = (
    "import sys, json, os\n"
    "_p = sys.argv[sys.argv.index('--json') + 1]\n"
    "json.dump({'runs': []}, open(_p, 'w'))\n")


def _doc(directions, candidates, *, base="lightop", force=None, bottleneck=None):
    d = {"defaults": {"base": base, "bench": "bench/ab.py"},
         "directions": directions, "candidates": candidates}
    if force:
        d["defaults"]["force_language"] = force
    if bottleneck:
        d["bottleneck"] = bottleneck
    return d


def _cand(cid, *, direction="d1", language="", status="pending", level="P3",
          purpose=None, diagnostic_only=None, **over):
    c = {"id": cid, "variant": cid, "direction": direction,
         "status": status, "level": level, "class": "residency",
         "action_class": "raise-concurrency", "priority": 1,
         "purpose": purpose or "performance"}
    if language:
        c["language"] = language
    if diagnostic_only is not None:
        c["diagnostic_only"] = diagnostic_only
    c.update(over)
    return c


def _dir(did, *, status="open", refutes=0, cls="residency", level="P3"):
    return {"id": did, "statement": "fixture %s" % did, "class": cls,
            "level": level, "status": status, "refutes": refutes}


_BOTTLENECK = {"bound": "mixed", "derive_evidence": "fixture"}

_HIP_SCAFFOLD = ("kernels/moe_ops.cpp", "kernels/build.sh",
                 "kernels/GEMM1-HIP-PLAN.md")


# ======================================================================
# 通道 1：gate.language 拒绝时的**可执行三选一**
# ======================================================================
def test_language_exit_segment_when_untried_hip_segment_runnable(dl, tmp_path):
    """① 有未试且**跑得动**的 HIP 分段 → branch=segment + 点名 tag + 模板/命令。

    「跑得动」= 所属 direction 未封 —— 否则 `run` 还是会被方向预算门拒
    （attempt-66 的老毛病：引擎给一条自己会拒绝的命令）。
    """
    card = _write_card(
        tmp_path, "op-seg",
        _doc([_dir("native-kernel-segment", status="open", refutes=1)],
             [_cand("impl-hip-gemm2", direction="native-kernel-segment",
                    language="hip"),
              _cand("impl-hip-native", direction="native-kernel-segment",
                    language="hip")],
             force="hip", bottleneck=_BOTTLENECK),
        kernels=_HIP_SCAFFOLD)
    e = dl.language_exit(card)
    assert e["branch"] == dl.BRANCH_SEGMENT, e
    assert e["rule_id"] == "gate.language"
    tags = [s["tag"] for s in e["untried_segments"]]
    assert "impl-hip-gemm2" in tags, tags
    assert "impl-hip-native" not in tags, "整层重写不是分段（attempt-46 已证伪）"
    opt = e["options"]["segment"]
    assert opt["tag"] == "impl-hip-gemm2"
    assert opt["template"], "分段必须给模板（不是只说「写 HIP」）"
    joined = " ".join(opt["steps"])
    assert "run impl-hip-gemm2" in joined, joined
    assert "build.sh" in joined, joined
    # how_to_satisfy 必须能直接照做（含 tag + 命令），不许是「去声明 language」
    how = e["how_to_satisfy"]
    assert "impl-hip-gemm2" in how and "run impl-hip-gemm2" in how, how
    assert "不要整层重写" in how, how


def test_language_exit_diagnostic_when_all_hip_directions_exhausted(dl, tmp_path):
    """② HIP 方向**全部** exhausted → branch=diagnostic + 三段明细 + 诊断 CLI。

    这是 attempt-68 的实际卡态：未试分段存在，但它的方向已封 → 不能算分支①，
    必须给「先重开」或「诊断通道」这两条真能走的路。
    """
    card = _write_card(
        tmp_path, "op-dead",
        _doc([_dir("native-kernel-segment", status="exhausted", refutes=2),
              _dir("native-kernel", status="exhausted", refutes=2),
              _dir("swap-library", status="exhausted", refutes=2)],
             [_cand("impl-hip-gemm1", direction="native-kernel-segment",
                    language="hip"),
              _cand("impl-g2bk32", direction="native-kernel-segment",
                    language="triton")],
             force="hip", bottleneck=_BOTTLENECK),
        kernels=_HIP_SCAFFOLD)
    e = dl.language_exit(card)
    assert e["hip_exhausted"] is True, e["hip_directions"]
    assert e["branch"] == dl.BRANCH_DIAGNOSTIC, e
    assert e["rule_id"] == "gate.language.diagnostic_optin"
    # 未试分段存在但方向已封 → 进 blocked_segments（要先重开），不冒充分支①
    blocked = [s["tag"] for s in e["blocked_segments"]]
    assert "impl-hip-gemm1" in blocked, blocked
    assert not e["untried_segments"], "方向已封的分段不许当「可跑出路」"
    opt = e["options"]["diagnostic"]
    assert opt["cli"].split()[-1] == "--diagnostic", opt
    assert " run " in opt["cli"], opt
    assert opt["candidate_fields"]["purpose"] == "calibration"
    assert opt["candidate_fields"]["diagnostic_only"] is True
    # 三段明细都要给（这才是「三选一」而不是「再试一次」）
    opts = e["options"]
    assert set(("segment", "diagnostic", "reopen")) <= set(opts), opts.keys()
    assert opts["reopen"]["cli"]
    how = e["how_to_satisfy"]
    assert "三选一" in how and "diagnostic" in how, how
    assert "direction-reopen" in how, how


def test_language_exit_swap_library_when_no_hip_direction_left(dl, tmp_path):
    """③ HIP 侧没有可做实现（无 hip 候选 / 无未试分段）→ branch=swap_library。

    这条路给的是**重开条件**（新机制证据），不是「换个库随便试」。
    """
    card = _write_card(
        tmp_path, "op-swap",
        _doc([_dir("swap-library", status="exhausted", refutes=2),
              _dir("baseline")],
             # 队列里**没有可跑的 Triton 候选**（诊断对照也没有）⇒ 只剩换库重开
             [_cand("p0-swap-x", direction="swap-library", level="P0",
                    status="refuted"),
              _cand("impl-x", direction="baseline", language="triton",
                    status="adopted")],
             force="hip", bottleneck=_BOTTLENECK))
    e = dl.language_exit(card)
    assert e["branch"] == dl.BRANCH_SWAP, e
    assert e["rule_id"] == "gate.direction_reopen"
    # swap-library 无 hip 语言声明也计入 HIP 侧方向（P0 = 换 HIP 实现栈）
    assert e["hip_exhausted"] is True
    reopen = e["options"]["reopen"]
    assert "direction-reopen" in reopen["cli"], reopen
    assert "pmc" in reopen["requires"] and "isa" in reopen["requires"], reopen
    assert reopen["not_automatic"], "重开不许自动发生"
    how = e["how_to_satisfy"]
    assert "新机制" in how, how
    # 三条分支的返回码都在枚举里（下游按它分流）
    assert e["branch"] in dl.BRANCHES


def test_language_exit_is_wired_into_escalation_and_blocked(dl, tmp_path):
    """出口必须同时出现在 `run` 拒绝文案与 `next --json` 的 blocked[]（同源）。

    死锁的一半是「next 说 A、run 说 B」（attempt-66 三套判据互相矛盾）。
    这里锁：两处拿到的是**同一个分支**，不是两份文案。
    """
    card = _write_card(
        tmp_path, "op-wired",
        _doc([_dir("native-kernel", status="exhausted", refutes=2)],
             [_cand("impl-hip-native", direction="native-kernel",
                    language="hip"),
              _cand("impl-g2bk32", direction="native-kernel",
                    language="triton")],
             force="hip", bottleneck=_BOTTLENECK),
        kernels=_HIP_SCAFFOLD)
    esc = _load("_fix16_escalation", ESCALATION)
    _load("_ops_engine_deadlock", DEADLOCK)
    # 本机可能没装 hipcc（`probe_language("hip")` 为 False → required_language
    # 会回落到 triton，语言门不触发）。这里只固定**语言可用性探测**这一个
    # 环境输入，判据本身仍是真实现（不 mock gate_problems 的逻辑）。
    _orig_probe = esc.probe_language
    esc.probe_language = lambda lang: (True, "") if str(lang) in ("hip", "asm", "tilelang") else _orig_probe(lang)
    try:
        probs = esc.gate_problems(card, "impl-g2bk32")
    finally:
        esc.probe_language = _orig_probe
    assert probs, "强制 HIP 卡上 Triton 候选必须被语言门拒"
    text = "\n".join(probs)
    assert "【出路（按卡状态自动选，三选一）】" in text, text
    assert "gate.language.diagnostic_optin" in text, text
    # 结构化出口：run 与 next 共用同一份（cache 命中不重算）
    exit_run = esc.language_exit_for(card)
    assert exit_run.get("branch") == dl.BRANCH_DIAGNOSTIC, exit_run


# ======================================================================
# 通道 2：diagnostic 通道 —— 走通但不 claim
# ======================================================================
def test_diagnostic_requires_purpose_and_flag(dl, tmp_path):
    """准入两条缺一不可：`purpose: calibration` + `diagnostic_only: true`。

    缺一条就放行 = 又开了一个「随手挂 purpose 绕语言门」的后门（P4-B 的教训）。
    """
    ok = {"purpose": "calibration", "diagnostic_only": True}
    assert dl.diagnostic_problems(ok) == ""
    assert "purpose" in dl.diagnostic_problems(
        {"purpose": "performance", "diagnostic_only": True})
    assert "diagnostic_only" in dl.diagnostic_problems(
        {"purpose": "calibration"})
    assert "diagnostic_only" in dl.diagnostic_problems({"purpose": "calibration",
                                                       "diagnostic_only": False})
    assert dl.diagnostic_problems(None)
    # 交付类参数在诊断模式下硬拒（诊断件不产交付物）
    assert dl.diagnostic_arg_problems(["bench_std", "report"]) == ["bench_std", "report"]
    assert dl.diagnostic_arg_problems(["skv", "rounds"]) == []
    assert "CALIBRATION_ONLY" in dl.diagnostic_notice("t", ok)


def test_run_rejects_diagnostic_without_optin_fields(dl, loop, tmp_path, capsys):
    """`run --diagnostic` 对没写 opt-in 字段的候选**拒跑**（rc=2，带 rule_id）。"""
    card = _write_card(
        tmp_path, "op-diag-reject",
        _doc([_dir("d1")], [_cand("impl-g2bk32", direction="d1",
                                  language="triton")],
             force="hip", bottleneck=_BOTTLENECK))
    rc = loop.cmd_run(_ns(card=card, tags=["impl-g2bk32"], diagnostic=True))
    out = capsys.readouterr().out
    assert rc == 2, out
    assert "[gate.language.diagnostic_optin] 拒绝跑" in out, out
    assert "purpose: calibration" in out, out


def test_run_rejects_diagnostic_with_delivery_args(dl, loop, tmp_path, capsys):
    """诊断模式 + `--bench-std` → 拒跑（诊断数字不许进可 claim 交付物）。"""
    card = _write_card(
        tmp_path, "op-diag-deliv",
        _doc([_dir("d1")], [_cand("impl-g2bk32", direction="d1",
                                  language="triton",
                                  purpose="calibration",
                                  diagnostic_only=True)],
             force="hip", bottleneck=_BOTTLENECK))
    rc = loop.cmd_run(_ns(card=card, tags=["impl-g2bk32"], diagnostic=True,
                          bench_std="results/bench_std.json"))
    out = capsys.readouterr().out
    assert rc == 2, out
    assert "[gate.language.diagnostic_optin] 拒绝跑" in out, out
    assert "--bench-std" in out, out


def test_run_rejects_diagnostic_only_candidate_without_flag(dl, loop, tmp_path,
                                                          capsys):
    """反向护栏：写了 `diagnostic_only: true` 却忘了 `--diagnostic` → 拒跑。

    否则这条候选会被当**正常候选**进 claim/冠军链 —— 又是一次后门。
    """
    card = _write_card(
        tmp_path, "op-diag-backdoor",
        _doc([_dir("d1")], [_cand("impl-x", direction="d1", language="hip",
                                  purpose="calibration",
                                  diagnostic_only=True)],
             force="hip", bottleneck=_BOTTLENECK))
    rc = loop.cmd_run(_ns(card=card, tags=["impl-x"]))
    out = capsys.readouterr().out
    assert rc == 2, out
    assert "diagnostic_only: true" in out and "--diagnostic" in out, out


def test_diagnostic_record_never_claimable(dl):
    """诊断记录判定归一成 CALIBRATION_ONLY，且 claim_gate 判不可 claim。"""
    pp = _load("_fix16_purpose_policy", ENGINE / "purpose_policy.py")
    doc = {"candidates": [_cand("impl-g2bk32", purpose="calibration",
                                diagnostic_only=True)]}
    rec = {"ts": "2026-12-06T00:00:00", "card": "op-x", "tag": "impl-g2bk32",
           "candidate": "impl-g2bk32", "decision": "ACCEPTED_BITEXACT",
           "significant": True, "acc_ok": True,
           "caliber": {"what": "kernel", "alloc": "false", "state": "clean",
                       "shape": "pub-1", "device": "gfx938"},
           "evidence_kind": "vendor_library", "falsified": True}
    pp.annotate_record(rec, doc)
    assert rec["decision"] == pp.CALIBRATION_ONLY, rec
    assert rec.get("counts_as_optimization") is False, rec
    assert rec.get("falsified") is None, "诊断轮不消耗方向 refute"
    assert pp.claim_block_reason(rec), "诊断/校准记录必须不可 claim"
    # bench_std 对账：CALIBRATION_ONLY 的 purpose 豁免记录不进可 claim 列表
    deliv = _load("_fix16_deliv", ENGINE / "deliverable.py")
    ok, why = deliv.is_claimable_decision(rec["decision"])
    assert ok, "CALIBRATION_ONLY 本身是真实数值（单独看可保留）"
    # 但 purpose 豁免这一层要收口：claim_block_reason 非空即不可 claim
    assert pp.claim_block_reason(rec)


# ======================================================================
# 通道 3：方向重开需证据（不自动重开）
# ======================================================================
def test_reopen_requires_new_mechanism_evidence(dl):
    """无证据 / 旧口径 / 空内容 → 拒；pmc/isa 新机制 → 放行。"""
    assert dl.reopen_problems([]), "无证据必须拒"
    assert dl.reopen_problems(["kernel:慢了 3%"]), "「更慢」是旧口径，不是新机制"
    assert dl.reopen_problems(["pmc:"]), "空内容必须拒"
    assert dl.reopen_problems(["mpc:480"]), "拼错的口径必须拒"
    assert dl.reopen_problems(["pmc:arch_vgpr=64"]) == []
    assert dl.reopen_problems(["isa:runs/isa/x.ISA 有 v_mfma"]) == []
    assert dl.reopen_problems(["pmc:vgpr=64", "isa:v_mfma 出现"]) == []
    assert dl.reopen_problems(["cost_account:流量账重算 -18%"]) == []
    # 合法口径集合是单源（测试按它断言，防「悄悄扩口径」）
    assert set(dl.NEW_MECHANISM_TYPES) == {"pmc", "isa", "profile", "source",
                                           "cost_account"}


def test_direction_reopen_cli_rewrites_card_and_keeps_history(loop, tmp_path,
                                                             capsys):
    """`direction-reopen`：refutes 归零 + status=open + 旧证伪记录保留 + 落账。"""
    card = _write_card(
        tmp_path, "op-reopen",
        _doc([_dir("native-kernel", status="exhausted", refutes=2)],
             [_cand("impl-hip-native", direction="native-kernel",
                    language="hip"),
              _cand("impl-hip-gemm2", direction="native-kernel", language="hip")],
             force="hip", bottleneck=_BOTTLENECK),
        kernels=_HIP_SCAFFOLD)
    rc = loop.cmd_direction_reopen(_ns(
        card=card, direction="native-kernel", tag=None,
        reason="旧结论按 arch_vgpr=80 判死，新 PMC 实测 64",
        evidence=["pmc:arch_vgpr=64（residency_by_vgpr 从 1 变 3）",
                  "isa:runs/isa/moe.ISA 出现 v_mfma"]))
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "已重开" in out and "pmc:" in out, out
    doc = yaml.safe_load((card / "candidates.yaml").read_text(encoding="utf-8"))
    d = [x for x in doc["directions"] if x["id"] == "native-kernel"][0]
    assert d["refutes"] == 0, d
    assert d["status"] == "open", d
    assert "reopen_note" in d and "pmc:" in d["reopen_note"], d
    # 账本：一条 DIRECTION_REOPENED（旧 DIRECTION_REFUTED 不会被删 —— 这里验新增）
    recs = [json.loads(ln) for ln in
            (card / "runs" / "loop").glob("*.jsonl").__iter__().__next__()
            .read_text(encoding="utf-8").splitlines() if ln.strip()]
    reopened = [r for r in recs if r.get("decision") == "DIRECTION_REOPENED"]
    assert reopened, recs
    assert reopened[0]["previous_refutes"] == 2, reopened[0]
    assert reopened[0]["rule_id"] == "gate.direction_reopen", reopened[0]
    # 重开之后方向预算门放行（这才是重开的意义）
    assert loop.budget_problems(
        loop.load_candidates(card), tags={"impl-hip-gemm2"}) == []


def test_direction_reopen_cli_rejects_weak_evidence(loop, tmp_path, capsys):
    """`direction-reopen` 用旧口径「更慢」→ rc=2，卡不动（不自动重开）。"""
    card = _write_card(
        tmp_path, "op-reopen-weak",
        _doc([_dir("native-kernel", status="exhausted", refutes=2)],
             [_cand("impl-hip-native", direction="native-kernel",
                    language="hip")],
             force="hip", bottleneck=_BOTTLENECK),
        kernels=_HIP_SCAFFOLD)
    before = (card / "candidates.yaml").read_text(encoding="utf-8")
    rc = loop.cmd_direction_reopen(_ns(
        card=card, direction="native-kernel", tag=None,
        reason="再试一次", evidence=["kernel:上次慢 3%"]))
    out = capsys.readouterr().out
    assert rc == 2, out
    assert "[gate.direction_reopen] 拒绝重开" in out, out
    assert "再试一次" in out or "旧口径" in out, out
    assert (card / "candidates.yaml").read_text(encoding="utf-8") == before, \
        "拒绝时不许改卡（重开必须人工举证成功才生效）"


def test_direction_reopen_unknown_direction_is_rejected(loop, tmp_path, capsys):
    """未知方向 / 没给方向 → 拒（不猜、不自动建）。"""
    card = _write_card(
        tmp_path, "op-reopen-unknown",
        _doc([_dir("native-kernel", status="exhausted", refutes=2)], [],
             force="hip", bottleneck=_BOTTLENECK))
    rc = loop.cmd_direction_reopen(_ns(
        card=card, direction="ghost", tag=None, reason="x",
        evidence=["pmc:vgpr=64"]))
    assert rc == 2, capsys.readouterr().out
    rc2 = loop.cmd_direction_reopen(_ns(
        card=card, direction=None, tag=None, reason="x",
        evidence=["pmc:vgpr=64"]))
    assert rc2 == 2, capsys.readouterr().out


# ======================================================================
# 通道 4：冠军重测只 `--force`/`--recalibrate`，标 CALIBRATION_ONLY
# ======================================================================
def _champion_card(tmp_path, name="op-champ"):
    """带 `baselines/base.json`（冠军 = v-hip）的卡。"""
    card = _write_card(
        tmp_path, name,
        _doc([_dir("baseline")],
             [_cand("impl-hip", direction="baseline", language="hip")],
             force="hip", bottleneck=_BOTTLENECK),
        kernels=_HIP_SCAFFOLD)
    (card / "baselines").mkdir(exist_ok=True)
    (card / "baselines" / "base.json").write_text(
        json.dumps({"base": "impl-hip", "ms": 0.15, "source_tag": "impl-hip"}), encoding="utf-8")
    return card


def test_champion_remeasure_allows_force_and_recalibrate(loop, tmp_path):
    """`--force` / `--recalibrate` 放行；默认拒；`--e2e` 仍豁免（FIX7 不回归）。"""
    declared = {"impl-hip": {"id": "impl-hip", "purpose": "performance"}}
    kw = dict(tags=["impl-hip"], declared=declared, champion="impl-hip")
    # 默认：拒
    assert loop._champion_remeasure_problem(**kw), "默认必须拒冠军重测"
    # 两个开关都放行
    assert loop._champion_remeasure_problem(force=True, **kw) == ""
    assert loop._champion_remeasure_problem(recalibrate=True, **kw) == ""
    # FIX7：--e2e 转正优先级不受影响
    assert loop._champion_remeasure_problem(e2e="bash gate.sh", **kw) == ""
    # 非冠军不受这条门管
    assert loop._champion_remeasure_problem(
        tags=["other"], declared=declared, champion="impl-hip") == ""


def test_recalibrate_marks_calibration_only(loop, tmp_path):
    """`--recalibrate` 的判定必须归一成 CALIBRATION_ONLY（不声称收益）。"""
    card = _champion_card(tmp_path)
    cands = loop.load_candidates(card)
    declared = {c["id"]: c for c in cands["candidates"]}
    # 直接驱动 _decide_variant（真判定 + 归一，不 mock）
    a = _ns(card=card, tags=["impl-hip"], recalibrate=True)
    run = {"base_ms": 0.15, "base_mad": 0.002, "skv": 0,
           "shape": {"_name": "pub-1"},
           "variants": [{"tag": "impl-hip", "ms": 0.14, "mad": 0.002,
                         "delta_pct": -6.7, "maxdiff": 0.0, "rel": 0.0}]}
    v = run["variants"][0]
    ctx = {"ab": {"measure_mode": "event_isolated"}, "acc": {"impl-hip": {}},
           "tol": None, "primary": "1", "stress_mult": 1.5,
           "order": ["ERROR", "REJECTED_ACCURACY", "REJECTED_NO_GAIN",
                     "INCONCLUSIVE", "ACCEPTED_NO_NUMERICS",
                     "ACCEPTED_NUMERICS_PENDING_E2E", "ACCEPTED",
                     "ACCEPTED_BITEXACT"],
           "_base_res": {"base": "lightop", "provenance": "ledger"},
           "declared": declared, "card": card}
    state = {"worst": None, "_best_tag": None, "_best_ms": None}
    out = io.StringIO()
    with redirect_stdout(out):
        dec = loop._decide_variant(a, ctx, run, v, state)
    assert dec["decision"] == "CALIBRATION_ONLY", (dec["decision"], out.getvalue())
    assert "recalibrate" in dec["why"], dec["why"]
    # 不写 best（校准轮不是新收益）
    assert state["_best_tag"] is None, state
    assert state["worst"] is None, "CALIBRATION_ONLY 不参与 worst（不声称收益）"

    # 对照：不带 --recalibrate 时，同样的数字不该被归成 CALIBRATION_ONLY
    a2 = _ns(card=card, tags=["impl-hip"])
    with redirect_stdout(io.StringIO()):
        dec2 = loop._decide_variant(a2, dict(ctx), run, v,
                                    {"worst": None, "_best_tag": None,
                                     "_best_ms": None})
    assert dec2["decision"] != "CALIBRATION_ONLY", dec2


def test_recalibrate_flag_is_unique_and_wired_in_cli(loop):
    """CLI 契约：`--diagnostic` / `--recalibrate` 各只注册一次（防重复定义）。"""
    src = LOOP.read_text(encoding="utf-8")
    assert src.count('dest="diagnostic"') == 1, "run 的 --diagnostic 只许注册一次"
    assert src.count('dest="recalibrate"') == 1, "run 的 --recalibrate 只许注册一次"
    parser_src = src[src.index('sub.add_parser("run"'):]
    assert "--diagnostic" in parser_src
    assert "--recalibrate" in parser_src
    # 与 FIX7 不冲突：e2e 豁免仍在
    assert "e2e" in loop._champion_remeasure_problem.__code__.co_varnames
