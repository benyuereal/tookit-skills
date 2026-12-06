# -*- coding: utf-8 -*-
"""ABLATION-DIAG：消融归因链路的回归测试（暴露 / 路由 / 反馈 三环）。

对应 docs/design/ABLATION-DIAGNOSIS.md。三个根因各一组用例：

1. **路由不落地**（根因 c+e）：`next` 会派发 `task_type=ablate` 并给出
   `loop.py ... ablate --champion <tag>` 命令，但那个子命令曾经是 rc=2 的墓碑
   → `runs/ablate/` 永远为空，冠军链永久死循环。这里锁死「派发的命令真能跑通、
   真能落记录、且落完 next 会前进」。
2. **反馈断了**（根因 d）：`selfdev.derive_ablation_evidence` 只认
   `runs/ablate` 里带 `champion` + `measurable_n>0` 且 changes 带
   `attribution_ms`/`contributed` 的记录。这里锁死「写出去的记录消费方读得懂」。
3. **暴露错了**（根因 a+b）：MCP `ablate_help` 曾要求 `spec`（且文档把它说成
   改动名，实际是 YAML 路径）→ agent 拿不到结果。这里锁死「不给参数也真跑」。

所有用例都在 tmp_path 造卡，不碰真实卡数据、不跑 GPU。
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins/ops/engine"

pytestmark = pytest.mark.unit


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, str(REPO / rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ablate_mod():
    return _load("_test_ablation_mod", "Plugins/ops/engine/ablate.py")


@pytest.fixture(scope="module")
def ns():
    return _load("_test_ablation_ns", "Plugins/ops/engine/nextstep.py")


@pytest.fixture(scope="module")
def selfdev():
    return _load("_test_ablation_sd", "Plugins/ops/engine/selfdev.py")


def _rec(tag, ms, *, mad=0.001, base=1.0, decision="ACCEPTED", shape="s"):
    return {"ts": "2026-01-01T00:00:00", "tag": tag, "measure_mode": "event_isolated",
            "decision": decision, "cand_ms": ms, "base_ms": base,
            "mad": mad, "base_mad": 0.001, "shape": {"shape": shape}, "acc_ok": True}


def make_card(tmp_path, *, records, methods=("m_one", "m_two"),
              champ_variant="champ"):
    """造一张能走到冠军链 ⑥（ablate）的最小卡。"""
    card = tmp_path / "op-fake"
    card.mkdir(parents=True)
    (card / "_common.py").write_text(
        'VARIANTS = ("%s",)\n'
        'def get_runner(name, **kw):\n    return lambda *a, **k: None\n'
        % champ_variant, encoding="utf-8")
    (card / "bench").mkdir()
    (card / "bench" / "ab.py").write_text("# stub\n", encoding="utf-8")
    (card / "bench" / "acc_probe.py").write_text("# stub\n", encoding="utf-8")
    (card / "contract.yaml").write_text(
        "op: fake\nmath: fake\n"
        "shapes:\n  x: [M, H]\n"
        "dtypes:\n  x: bfloat16\n"
        'e2e: "true"\n'
        "tolerance:\n  vs_fp32_ref:\n    mode: tolerance\n"
        "gates:\n  - name: correctness\n    template: correctness\n    required: true\n",
        encoding="utf-8")
    (card / "roofline.json").write_text(json.dumps({
        "binding": "occupancy", "layer": "implementation",
        "achieved_tf": 89.7, "achievable_tf": 213.9,
        "compute_util": 0.419, "bandwidth_util": 0.191}), encoding="utf-8")
    (card / "candidates.yaml").write_text(
        "bottleneck:\n  bound: memory\n  derive_evidence: fixture\n"
        "methods:\n" + "".join(
            "  - id: %s\n    statement: fixture\n" % m for m in methods) +
        "directions:\n  - {id: occupancy, statement: fixture, status: open, refutes: 0}\n"
        "candidates: []\nrefuted: []\n", encoding="utf-8")
    d = card / "runs" / "loop"
    d.mkdir(parents=True)
    (d / "20260101.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return card


# ─────────────────────────────── 根因 c+e：路由派发的命令必须真能跑
def test_dispatched_ablate_command_is_not_a_tombstone(tmp_path, ns):
    """`next` 派发的 ablate 命令必须 rc==0 且落 runs/ablate 记录。

    回归：engine/ablate.py 曾被当 dead module 删除，只留 rc=2 的墓碑，而
    plan_ablate 照样派发 → 真臂每轮都拿到一条注定失败的命令。
    """
    card = make_card(tmp_path, records=[
        _rec("base", 1.0, decision="CALIBRATION_ONLY"),
        _rec("champ", 0.9),
    ])
    plan = ns.plan_next(card)
    assert plan.get("task_type") == "ablate", plan
    cmd = plan.get("cmd") or ""
    assert "loop.py" in cmd and " ablate " in cmd, (
        "ablate 没给出可执行命令：%r" % cmd)

    # 真跑派发出来的那条命令（和 agent 一样照抄）
    import subprocess
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=str(REPO))
    assert r.returncode == 0, (
        "派发的 ablate 命令 rc=%d —— 那是墓碑不是实现。stdout=%r stderr=%r"
        % (r.returncode, (r.stdout or "")[:400], (r.stderr or "")[:400]))
    files = sorted((card / "runs" / "ablate").glob("*.jsonl"))
    assert files, "ablate 跑通了却没落 runs/ablate 记录 —— 下游 ablate_state 永远看不到"


def test_ablate_records_make_next_advance(tmp_path, ns):
    """落过 ablate 记录后，next 必须前进（不能永远停在 ablate）。

    回归：墓碑 rc=2 → runs/ablate 永远空 → next 每轮都派 ablate → 死循环。
    """
    card = make_card(tmp_path, records=[
        _rec("base", 1.0, decision="CALIBRATION_ONLY"),
        _rec("champ", 0.9),
    ])
    plan = ns.plan_next(card)
    assert plan.get("task_type") == "ablate", plan
    import subprocess
    subprocess.run(plan["cmd"], shell=True, capture_output=True, text=True,
                   cwd=str(REPO), check=True)
    nxt = ns.plan_next(card)
    assert nxt.get("task_type") != "ablate", (
        "跑完 ablate 后 next 仍是 ablate —— 冠军链卡死：%r" % (nxt.get("why"),))


# ─────────────────────────────── 根因 d：记录要能被消费方读懂
def test_ablate_record_is_consumable_by_selfdev(tmp_path, ablate_mod, selfdev):
    """`runs/ablate` 记录必须能被 derive_ablation_evidence 派生出资质。

    回归：真实卡上的历史记录字段（`status`/`changes[].attribution_ms`）与
    消费方期望对不上 → derive 返回 None → 归因做了也没人用。
    """
    card = make_card(tmp_path, records=[
        _rec("base", 1.0, decision="CALIBRATION_ONLY"),
        _rec("champ", 0.90),
        _rec("champ-no-m_one", 0.95),   # 删掉 m_one 变慢 ⇒ m_one 有正贡献
        _rec("champ-no-m_two", 0.90),   # 删掉 m_two 没差 ⇒ 无贡献
    ])
    assert ablate_mod.preflight_ablate(card, "champ") == []

    rep = ablate_mod.attribute_with_none(card, "champ")
    assert rep["ok"], rep
    rec = dict(rep, ts="2026-01-01T00:00:00", card=card.name)
    path = ablate_mod.append_ablate(card, rec)
    assert path.is_file()

    ev = selfdev.derive_ablation_evidence(str(card), "champ")
    assert ev is not None, (
        "写出去的记录消费方读不到（derive_ablation_evidence 返回 None）—— 反馈断了")
    assert ev["method_id"] == "m_one", ev
    assert ev["verdict"] == "effective", ev
    assert ev["champion_tag"] == "champ", ev


def test_missing_ablation_pieces_are_none_not_zero(tmp_path, ablate_mod):
    """没有消融件时 attribution 必须是 None（unknown），**不许记 0**。"""
    card = make_card(tmp_path, records=[
        _rec("base", 1.0, decision="CALIBRATION_ONLY"),
        _rec("champ", 0.9),
    ])
    rep = ablate_mod.attribute_with_none(card, "champ")
    assert rep["ok"], rep
    assert rep["status"] == "all_missing", rep
    assert rep["measurable_n"] == 0 and rep["missing_n"] == 2, rep
    for c in rep["changes"]:
        # 契约（FRAMEWORK-ABSORB）：缺件的键**不出现**，不是 0 —— 这样消费方
        # 能区分「这个 schema 没这个字段」与「测了但算不出」。两者都 != 0。
        assert c.get("attribution_ms") is None, (
            "缺件项被记成 0 了（会把「没测」读成「没贡献」）：%r" % (c,))
        assert "attribution_ms" not in c or c["attribution_ms"] is None, c


# ─────────────────────────────── 根因 a+b：暴露层
def _mcp():
    return _load("_test_ablation_mcp", "scripts/mcp_toolbox_server.py")


def test_ablate_help_no_longer_requires_spec():
    """`ablate_help` 的签名必须允许「不给 spec 也真跑」。

    回归：旧实现 `if not spec: return 用法说明` —— agent 没有 spec 就永远
    拿不到结果，于是这个工具在真臂里等于不存在（attempt-66/68/69/70 零调用）。
    """
    import inspect
    sig = inspect.signature(_mcp().ablate_help)
    assert "changes" in sig.parameters, sig
    assert "spec" not in sig.parameters, (
        "ablate_help 还留着 spec 参数 —— agent 会以为必须提供 spec：%s" % sig)


def test_ablate_help_autodetects_champion(monkeypatch):
    """冠军必须从引擎产物认（`status --json` 的 best），不在这里猜。"""
    mcp = _mcp()
    fake = json.dumps({
        "best": {"2048": {"tag": "impl-kpack", "cand_ms": 0.15},
                 "4096": {"tag": "impl-fastmath", "cand_ms": 0.26}},
        "knowledge": {"pub-2048": {"ms": 0.157, "variant": "impl-kpack"}},
    })
    monkeypatch.setattr(mcp, "_loop", lambda *a, **k: fake)
    assert mcp._ablate_champion("/tmp/whatever") == "impl-kpack"


def test_ablate_help_falls_back_to_knowledge(monkeypatch):
    """`best` 为空时退到 knowledge 里有数值的 variant（卡作者核定的历史最好）。"""
    mcp = _mcp()
    fake = json.dumps({
        "best": {},
        "knowledge": {"s0": {"ms": None, "variant": None},
                      "s1": {"ms": 0.21912, "variant": "vec0"}},
    })
    monkeypatch.setattr(mcp, "_loop", lambda *a, **k: fake)
    assert mcp._ablate_champion("/tmp/whatever") == "vec0"


def test_ablate_help_gives_actionable_message_without_champion(tmp_path,
                                                              monkeypatch):
    """认不出冠军时给的是「先去测冠军」，不是「你缺 spec」。"""
    mcp = _mcp()
    monkeypatch.setattr(mcp, "_loop", lambda *a, **k: "")
    card = tmp_path / "op-empty"
    card.mkdir()
    out = mcp.ablate_help(str(card))
    assert "认不出冠军" in out, out[:300]
    assert "spec" not in out.split("\n")[0], (
        "又回到「缺 spec」的老错误上：%r" % out.split("\n")[0])
