#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""两条「机制在但没接通」的断链回归测试。

断链1（engine/selfdev.py）
     `candidate_state` 读 `ablation_evidence` / `paired_verified`，但全仓没有
     生产者 → 三状态永远停在 `unverified_methods`。
     修法：从 `<卡>/runs/ablate/*.jsonl`、`<卡>/runs/paired/*.jsonl` 派生证据，
     在 `candidate_state` 判定那一刻就地回填进记录（= 同一条判定链，不是
     "另一个没人调的函数"）。

断链2（scripts/advance.py）
     一次枚举 K 组变体、一次批跑，非冠军不留痕迹。
     修法：批跑后把「非冠军但 ACCEPTED」追加进 `<卡>/runs/frontier.jsonl`
     （append-only）；冠军判据复用 `selfdev.batch_standings`，不另起一套。

全部用例不碰 GPU：断链1 只造证据文件；断链2 用 FakeRunner 模拟 loop.py
落账（真 loop.py 的落账格式见 `_append_loop_record` 的字段）。
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ADVANCE = REPO / "scripts" / "advance.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


adv = _load("_advance_broken_chains", ADVANCE)
# 必须拿到**同一份** selfdev 模块实例：advance.write_frontier 内部用
# `_engine("selfdev")` 按 sys.modules key 取模块。若这里另加载一份，
# `_EVIDENCE_CARD` 上下文会分裂成两个，链路口径就假了。
sd = adv._engine("selfdev")


@pytest.fixture(autouse=True)
def _reset_evidence_ctx():
    """selfdev 的卡上下文是模块级状态（一条 loop.py run 进程内有效）。

    防回归：用例之间不清，上一个用例的卡目录会串到下一个（同名卡尤其致命）——
    而防串卡逻辑本身只按卡名校验，跨用例同名时会误判成同一张卡。
    """
    sd._EVIDENCE_CARD = None
    yield
    sd._EVIDENCE_CARD = None


# ---------------------------------------------------------------- 夹具

def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_card(tmp_path, name="op-chain", candidates=None):
    card = tmp_path / name
    card.mkdir(parents=True, exist_ok=True)
    _write(card / "candidates.yaml", json.dumps(
        candidates or {"directions": [], "candidates": [], "refuted": []}))
    return card


def _ablate_record(card, tag, *, contributed=True, status="ok"):
    """按 `engine/ablate.py::attribute_with_none` 的真实落盘形状造一条消融记录。"""
    delta = 0.05 if contributed else -0.02
    return {
        "ts": "2026-12-02T10:00:00", "card": card.name,
        "ok": True, "status": status, "reason": "",
        "champion": tag, "champion_ms": 1.0, "baseline": "base", "gain_ms": 0.1,
        "changes": [{
            "id": "tile-config", "tag": "%s-no-tile-config" % tag,
            "champion_ms": 1.0, "ablated_ms": 1.0 + delta,
            "attribution_ms": delta, "attribution_pct": delta * 100.0,
            "contributed": bool(contributed),
            "significant": True, "claimable": True, "share": 0.5,
            "state": "ok", "note": "",
        }],
        "measurable_n": 1, "missing_n": 0, "sum_share": 1.0,
        "script_status": "ok",
        "attribution_evidence": "scripts/tools/ablate.py（3×MAD，单一判据实现）",
    }


def write_ablate(card, tag, **kw):
    p = Path(card) / "runs" / "ablate" / "20260101.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(_ablate_record(card, tag, **kw), ensure_ascii=False) + "\n")
    return p


def _paired_record(card, tag, *, status="improved", rounds=4):
    """按 `engine/paired.py::cmd_paired` 的真实落盘形状造一条四轮配对记录。"""
    rows = [{
        "round": i, "order": "AB" if i % 2 else "BA",
        "cases": [{"shape": "s", "control_ms": 1.0, "candidate_ms": 0.95,
                   "ratio": 1.0526, "first_ms": 1.0, "second_ms": 0.95}],
    } for i in range(1, rounds + 1)]
    improved = status == "improved"
    return {
        "ts": "2026-12-02T10:10:00", "card": card.name,
        "control": "base", "control_variant": "impl-a",
        "candidate": tag, "candidate_variant": "impl-b",
        "rounds": rows,
        "assessment": {
            "status": status,
            "verdict": "beneficial" if improved else "harmful",
            "improved": improved,
            "rounds_required": 4, "rounds_run": rounds,
            "round_speedups": [1.05] * rounds,
            "round_pass": [improved] * rounds,
            "noise_gate_speedup": 1.02, "noise_pct": 2.0,
            "max_regression_pct": 1.5, "case_regression_guards_passed": True,
            "guard_failures": [], "scope": "四轮 AB/BA 交替",
        },
        "measure_mode": "event_isolated", "env": {}, "contended": False,
        "git_head": "deadbee",
    }


def write_paired(card, tag, **kw):
    p = Path(card) / "runs" / "paired" / "20260101.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(_paired_record(card, tag, **kw), ensure_ascii=False) + "\n")
    return p


def _rec(card, tag="impl-b", decision="ACCEPTED_BITEXACT", **extra):
    """一条 loop.py run 记录的最小真实形状（字段取值参考 runs/loop 的落账）。"""
    r = {"ts": "2026-12-02T10:05:00", "card": card.name, "tag": tag,
         "decision": decision, "base_ms": 1.0, "base_mad": 0.001,
         "cand_ms": 0.95, "mad": 0.001, "base_source": "retested"}
    r.update(extra)
    return r


# ---------------------------------------------------------------- 断链1：生产者

def test_ablation_evidence_produced(tmp_path):
    """造 ablate 产物 → selfdev 判定链能读到 `ablation_evidence`（断链1生产者①）。

    防回归：删掉 `candidate_state` 里的 `collect_evidence` 调用后，本用例必须红
    （字段根本不会出现）——这是「生产者接进判定链，不是孤立函数」的机检点。
    """
    card = make_card(tmp_path, "op-ablate")
    src = write_ablate(card, "impl-b")
    rec = _rec(card)
    sd.candidate_state(rec, card=card)      # 判定链入口：证据在这一步生产并回填
    ev = rec.get("ablation_evidence")
    assert isinstance(ev, dict), "selfdev 没有生产 ablation_evidence（断链1 复发）"
    assert ev["verdict"] == "effective", ev     # 消融去掉后变慢 = 该改动有正贡献
    assert ev["method_id"] == "tile-config"     # 归因到具体方法，不是一句「有效」
    assert ev["attribution_ms"] == pytest.approx(0.05)
    assert ev["champion_tag"] == "impl-b"
    # source 必须指回真实产物文件：证据可追溯、不许凭空造
    assert ev["source"] == str(src.relative_to(card)), ev["source"]
    assert (card / ev["source"]).is_file()


def test_paired_verified_produced(tmp_path):
    """造四轮配对记录 → selfdev 判定链能读到 `paired_verified`（断链1生产者②）。

    防回归：删掉生产者后字段消失；轮次/结论必须来自 paired.py 的 assessment，
    不许本模块自己重算四轮比值。
    """
    card = make_card(tmp_path, "op-paired")
    src = write_paired(card, "impl-b")
    rec = _rec(card)
    sd.candidate_state(rec, card=card)
    pv = rec.get("paired_verified")
    assert isinstance(pv, dict), "selfdev 没有生产 paired_verified（断链1 复发）"
    assert pv["rounds"] == 4 and pv["all_passed"] is True
    assert pv["status"] == "improved"
    assert pv["variants"] == ["impl-a", "impl-b"]
    assert pv["source"] == str(src.relative_to(card))
    assert (card / pv["source"]).is_file()


def test_state_becomes_effective_with_evidence(tmp_path):
    """有消融证据 + 四轮配对记录 → 状态不再是 `unverified_methods`。

    验收原句：「造一个有消融证据 + 有四轮配对记录的临时卡 → candidate_state()
    必须返回 effective 或 ineffective」。附带覆盖 ineffective（消融有归因但无正贡献）。
    """
    card = make_card(tmp_path, "op-effective")
    write_ablate(card, "impl-b", contributed=True)
    write_paired(card, "impl-b", status="improved")
    rec = _rec(card)
    state = sd.candidate_state(rec, card=card)
    assert state == "effective", state
    assert state != "unverified_methods"

    # 负向证据：消融可测但 contributed=False ⇒ ineffective（不是「没测」）
    bad = make_card(tmp_path, "op-ineffective")
    write_ablate(bad, "impl-b", contributed=False)
    rec2 = _rec(bad)
    assert sd.candidate_state(rec2, card=bad) == "ineffective"


def test_state_stays_unverified_without_evidence(tmp_path):
    """没有消融/配对证据 → 仍是 `unverified_methods`（负例，防「没测」被当成「有效」）。"""
    card = make_card(tmp_path, "op-noevidence")
    rec = _rec(card)
    state = sd.candidate_state(rec, card=card)
    assert state == "unverified_methods", state
    # 没证据时不许写空字段（字段出现 = 「见过证据」，会让下游误判）
    assert "ablation_evidence" not in rec
    assert "paired_verified" not in rec


def test_state_uses_precheck_card_context(tmp_path):
    """真链路（loop.py run → precheck_run(card) → candidate_state(rec)）不用显式传卡。

    loop.py 的 cmd_run 在进 bench 前一定先调 `selfdev.precheck_run(card, ...)`，
    candidate_state 的签名里只有 record。本用例证明上下文确实接通了；同时验证
    卡名不一致时不生产（防把别的卡的消融证据贴上来）。
    """
    card = make_card(tmp_path, "op-ctx")
    write_ablate(card, "impl-b")
    sd.precheck_run(card, {"candidates": [], "refuted": []}, [])
    rec = _rec(card)
    assert sd.candidate_state(rec) == "effective"       # 不传 card，靠同链路上下文
    # 防串卡：记录属于另一张卡时，宁可不生产证据也不许贴错
    other = make_card(tmp_path, "op-other")
    rec_other = _rec(other)
    assert sd.candidate_state(rec_other) == "unverified_methods"
    assert "ablation_evidence" not in rec_other


# ---------------------------------------------------------------- 断链2：frontier

@pytest.fixture
def surfaces_file(tmp_path, monkeypatch):
    """把 advance 的模块级 SURFACES_PATH 指到临时文件（与 test_advance 同法）。"""
    p = tmp_path / "surfaces.yaml"
    _write(p, "[]")
    monkeypatch.setattr(adv, "SURFACES_PATH", p)
    return p


def _append_loop_record(card, tag, decision, cand_ms):
    p = Path(card) / "runs" / "loop" / "20260101.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "ts": "2026-01-01T00:00:00", "card": Path(card).name, "tag": tag,
            "decision": decision, "base_ms": 1.0, "base_mad": 0.001,
            "cand_ms": cand_ms, "mad": 0.001,
        }, ensure_ascii=False) + "\n")


class FakeRunner:
    """替代真实执行器：批跑时按 tag 落一条 loop 记录（不碰 GPU、不碰 bench）。"""

    def __init__(self, ms_by_tag, decision="ACCEPTED_BITEXACT"):
        self.ms_by_tag = dict(ms_by_tag)
        self.decision = decision
        self.commands = []

    def precondition(self, cmd, cwd):
        adv._guard_no_bench(cmd)
        self.commands.append(cmd)
        return 0, ""

    def loop_run(self, card, tag):
        cmd = adv.loop_run_cmd(card, tag)
        adv._guard_no_bench(cmd)
        self.commands.append(" ".join(cmd))
        tags = [tag] if isinstance(tag, str) else list(tag)
        for t in tags:
            _append_loop_record(card, t, self.decision, self.ms_by_tag[t])
        return 0, ""


def _run_one_round(tmp_path, ms_by_tag):
    """真跑一轮编排（FakeRunner 只替换执行器，frontier 走真代码路径）。"""
    card = make_card(tmp_path, "op-frontier", candidates={
        "directions": [{"id": "d1", "status": "open"}],
        "candidates": [{"id": t, "direction": "d1", "status": "pending",
                        "priority": i + 1, "ev": 0.8 - i * 0.1}
                       for i, t in enumerate(sorted(ms_by_tag))],
        "refuted": [],
    })
    return card, adv.advance(card, 1, runner=FakeRunner(ms_by_tag),
                                 emit=lambda *a, **k: None)


def _read_frontier(card):
    p = adv.frontier_path(card)
    if not p.is_file():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_frontier_written_for_losers(tmp_path, surfaces_file):
    """批跑后 frontier.jsonl 被创建，条目数 = 非冠军 ACCEPTED 数（断链2 验收）。

    防回归：败者再次「不留痕迹」——批跑 K=3 全是 ACCEPTED，只留冠军就说明
    frontier 落盘没接进 advance。
    """
    card, rep = _run_one_round(tmp_path, {"c1": 0.95, "c2": 0.97, "c3": 1.00})
    fp = adv.frontier_path(card)
    assert fp.is_file(), "frontier.jsonl 没有被创建（断链2 复发）"
    rows = _read_frontier(card)
    assert len(rows) == 2, rows          # 3 个 ACCEPTED − 1 个冠军 = 2 条
    assert rep["frontier"]["written"] == 2
    assert rep["frontier"]["status"] == "champion"
    for e in rows:
        for key in ("ts", "tag", "ms", "ratio", "decision", "reason"):  # 任务要求的字段
            assert key in e, (key, e)
        assert e["decision"].startswith("ACCEPTED")
        assert e["tag"] in {"c2", "c3"}
        assert e["candidate"] == e["tag"]        # 无 variant 声明时 tag=候选 id
        assert e["ratio"] > 1.0                  # ratio>1 = 比冠军慢
        assert e["reason"]                          # 淘汰原因必须写出来
        assert e["champion_tag"] == "c1"
    # 重跑 append-only：再跑一轮不清空旧条目（追加而不是覆盖）
    n_before = len(rows)
    adv.advance(card, 1, runner=FakeRunner({"c1": 0.95, "c2": 0.97, "c3": 1.00}),
                    emit=lambda *a, **k: None)
    assert len(_read_frontier(card)) == n_before + 2, "frontier 不是 append-only"


def test_batch_standings_champion_plus_runner_up():
    """冠军 + 第二名同时存在时不得崩（`_sig` 解包回归的定点用例）。

    防回归：`selfdev._sig` 曾直接把 `loop._significant` 的
    `(significant, ratio, why)` **三元组** return 出去，而调用方按二元组解包
    → 只要一批里有 ≥2 条 ACCEPTED 就 ValueError。`batch_standings` 此前全仓
    0 调用方，所以 bug 潜伏；advance 把它接进 frontier 才逼出来（lead 要求
    单独立用例钉住，不能只靠 frontier 的间接覆盖）。
    """
    recs = [{"tag": "v1", "decision": "ACCEPTED_BITEXACT",
             "cand_ms": 0.90, "mad": 0.001},
            {"tag": "v2", "decision": "ACCEPTED_BITEXACT",
             "cand_ms": 0.95, "mad": 0.001}]
    st = sd.batch_standings(recs, ["v1", "v2"])   # 以前这里直接 ValueError
    assert st["status"] == "champion", st
    assert st["champion"]["tag"] == "v1"          # 冠军 = ACCEPTED 里 cand_ms 最小
    assert [f["tag"] for f in st["frontier"]] == ["v2"]


def test_frontier_excludes_champion(tmp_path, surfaces_file):
    """冠军不进 frontier（排除逻辑复用 selfdev.batch_standings 的冠军口径）。

    防回归：另起一套 min(ms) 或把冠军也写进 frontier —— 那会让「保留的备选」
    里混进已选中的实现，state/frontier 边界失效。
    """
    card, rep = _run_one_round(tmp_path, {"c1": 0.90, "c2": 0.95, "c3": 0.99})
    rows = _read_frontier(card)
    tags = {e["tag"] for e in rows}
    champ = rep["frontier"]["champion"]
    assert champ["tag"] == "c1"              # 冠军 = ACCEPTED 里 cand_ms 最小
    assert "c1" not in tags
    assert tags == {"c2", "c3"}
    assert all(e["tag"] != champ["tag"] for e in rows)
    # 与账本派生的冠军口径一致：没有第二套判据
    st = sd.batch_standings(adv.read_records(card), ["c1", "c2", "c3"])
    assert st["champion"]["tag"] == champ["tag"]
