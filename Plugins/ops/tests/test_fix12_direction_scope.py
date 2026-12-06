#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FIX12：方向级封禁误伤同方向新候选（impl-gate32）的回归测试。

## 背景（真臂 attempt-67 实测，2026-12-06）

agent 在 op-moe-layer-l1 上登记了新候选 `impl-gate32`（status=pending、
direction=grid-tail、change_scope 明确论证与 `p2-grid-tail` 证伪的
两个 grouped GEMM grid 不同），`loop.py run impl-gate32` 被拒：

    拒绝重跑 impl-gate32：实现已判死 ——            （reason 为空）

而 candidates.yaml 的 `refuted` 里根本没有它的实现级判死记录：唯一同 id 的
来源是 agent 自己把候选块 append 到了文件末尾，而 `refuted:` 正好是最后一个
顶层键 ⇒ 这块**候选形状、reason 为空**的内容被 YAML 解析成了 refuted 条目。

根因有两层，本文件逐条锁住：

1. **判死只看 id、不看 kind**：`direction-refuted` 写的条目 id 是「被证伪的
   那个候选 id」（op-moe-layer-l1 里是 `p2-grid-tail`），kind=direction。
   旧 `precheck` 只要 id 同名就当「实现已判死」——方向级结论被套到实现上。
2. **不校验机制**：reason/mechanism 为空 = 不是判据，却照样判死。

修后的语义（`engine/loop_run_gates.py::refuted_verdicts`）：

| 情形 | 期望 |
|---|---|
| kind=direction + 同方向新 tag + change_scope 不同 | 放行 + caveat（不判死） |
| kind=direction + change_scope 逐字相同 | 拒（同一个改动重跑）；`--force` 放行 |
| kind=impl + reason 非空 | 拒（实现级判死）；`--force` 放行 |
| reason/mechanism 为空 | 不判死 + 指出 YAML 落错段 |
| 方向预算超限（refutes=2 / exhausted） | 拒（由 budget_problems 单一实现） |

## 边界

- 只测**裁决函数**（纯函数）+ precheck 的接线，不起 bench / 不碰 GPU / 不写真实卡。
- 卡夹具建在 tmp_path，`MEMORY_WRITE=False`（与全仓测试同一纪律）。
"""
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# 走门面加载：方向预算常量真源在 loop.py，由它注入兄弟模块（loop.py 的
# `_m.MAX_DIRECTION_REFUTES = MAX_DIRECTION_REFUTES`）。直接加载 run_gates.py
# 会绕过注入 ⇒ ledger.direction_table 里 MAX_DIRECTION_REFUTES 未定义。
# 这与 test_gpu_window.py 的 `LOOP = _load(...loop.py)` 同一写法。
LOOP = _load("_fix12_loop", ENGINE / "loop.py")
LOOP.MEMORY_WRITE = False
RG = LOOP._MODS["run_gates"]
GATES = LOOP._MODS["gates"]
MAX_DIR = LOOP.MAX_DIRECTION_REFUTES
_REAL_ENGINE = RG._engine
from types import SimpleNamespace  # noqa: E402  (夹具里的最小桩)


def _entry(**kw):
    return dict(kw)


def _cand(cid, direction="grid-tail", scope="只把 gate_route 的 BM 16 改 32"):
    return {"id": cid, "status": "pending", "direction": direction,
            "change_scope": scope, "level": "P1"}


def _verdicts(refuted, declared, tags, **kw):
    kw.setdefault("dir_table", {})
    return RG.refuted_verdicts(refuted, declared, tags, **kw)


# ================================================== 1. 方向级 refuted 不判死
def test_direction_refuted_other_tag_same_direction_is_allowed_with_caveat():
    """方向级证伪（id=旧候选）+ 同方向新 tag、change_scope 不同 → 放行 + caveat。"""
    refuted = {"p2-grid-tail": _entry(id="p2-grid-tail", kind="direction",
                                      direction="grid-tail",
                                      reason="两个 grouped GEMM 的 grid 都是 64 的整数倍")}
    declared = {"impl-gate32": _cand("impl-gate32")}
    blocks, forced, caveats = _verdicts(refuted, declared, ["impl-gate32"])
    assert blocks == []
    assert forced == set()
    text = "\n".join(t for _tag, t in caveats)
    assert "方向级" in text
    assert "p2-grid-tail" in text
    assert "change_scope" in text
    assert "why different" in text or "差异" in text


def test_direction_refuted_found_by_direction_not_only_by_id():
    """id 不同也必须看到方向级历史证伪（旧实现完全不告诉 agent）。"""
    refuted = {"p2-grid-tail": _entry(id="p2-grid-tail", kind="direction",
                                      direction="grid-tail", reason="无尾波")}
    declared = {"brand-new": _cand("brand-new", direction="grid-tail")}
    blocks, _forced, caveats = _verdicts(refuted, declared, ["brand-new"])
    assert blocks == []
    assert any("方向级" in t for _tag, t in caveats)


def test_direction_refuted_same_tag_same_scope_is_refused():
    """change_scope 逐字相同 = 同一个改动再跑，不是新候选 → 拒。"""
    scope = "只把 gate_route 的 BM 16 改 32"
    refuted = {"impl-gate32": _entry(id="impl-gate32", kind="direction",
                                     direction="grid-tail",
                                     change_scope=scope, reason="方向级结论")}
    declared = {"impl-gate32": _cand("impl-gate32", scope=scope)}
    blocks, forced, _c = _verdicts(refuted, declared, ["impl-gate32"])
    assert blocks and "逐一相同" in blocks[0]
    assert forced == set()


def test_direction_refuted_same_scope_force_overrides():
    scope = "只把 gate_route 的 BM 16 改 32"
    refuted = {"impl-gate32": _entry(id="impl-gate32", kind="direction",
                                     direction="grid-tail",
                                     change_scope=scope, reason="方向级结论")}
    declared = {"impl-gate32": _cand("impl-gate32", scope=scope)}
    blocks, forced, caveats = _verdicts(refuted, declared, ["impl-gate32"], force=True)
    assert blocks == []
    assert forced == {"impl-gate32"}
    assert any("--force" in t for _tag, t in caveats)


def test_direction_refuted_scope_difference_is_detected():
    """change_scope 真的不同（不是字符串相等）才放行。"""
    refuted = {"p2-grid-tail": _entry(
        id="p2-grid-tail", kind="direction", direction="grid-tail",
        change_scope="两个 grouped GEMM 的 grid 取模", reason="无尾波")}
    declared = {"impl-gate32": _cand("impl-gate32",
                                     scope="只把 gate_route 的 BM 16 改 32")}
    blocks, _f, caveats = _verdicts(refuted, declared, ["impl-gate32"])
    assert blocks == []
    assert any("不同" in t for _tag, t in caveats)


# ================================================== 2. 实现级判死保持不变
def test_impl_refuted_same_tag_is_refused():
    refuted = {"impl-gate32": _entry(id="impl-gate32", kind="impl",
                                     direction="grid-tail",
                                     reason="连挂 3 次：编译失败/精度不过/无增益")}
    declared = {"impl-gate32": _cand("impl-gate32")}
    blocks, forced, _c = _verdicts(refuted, declared, ["impl-gate32"])
    assert blocks and "实现已判死" in blocks[0]
    assert "连挂 3 次" in blocks[0]
    assert forced == set()


def test_impl_refuted_force_overrides_and_records_forced():
    refuted = {"impl-gate32": _entry(id="impl-gate32", kind="impl",
                                     direction="grid-tail", reason="连挂 3 次")}
    declared = {"impl-gate32": _cand("impl-gate32")}
    blocks, forced, _c = _verdicts(refuted, declared, ["impl-gate32"], force=True)
    assert blocks == []
    assert forced == {"impl-gate32"}


def test_legacy_refuted_without_kind_still_kills_impl():
    """老卡 kind 缺省 ⇒ 按 impl 解释（保持旧行为，不误放）。"""
    refuted = {"impl-a": _entry(id="impl-a", direction="x", reason="慢 2.12x，spill 30")}
    declared = {"impl-a": _cand("impl-a", direction="x")}
    blocks, _f, _c = _verdicts(refuted, declared, ["impl-a"])
    assert blocks and "实现已判死" in blocks[0]


# ================================================== 3. reason 为空 = 不是判据
def test_empty_reason_entry_is_not_a_verdict_attempt67():
    """attempt-67 原样：候选块落进 refuted、reason 空、kind 缺省 → 不判死。"""
    refuted = {"impl-gate32": _entry(id="impl-gate32", variant="impl-gate32",
                                     status="pending", level="P3",
                                     change_scope="只把 gate_route 的 BM 16 改 32")}
    declared = {"impl-gate32": _cand("impl-gate32")}
    blocks, forced, caveats = _verdicts(refuted, declared, ["impl-gate32"])
    assert blocks == []
    assert forced == set()
    text = "\n".join(t for _tag, t in caveats)
    assert "reason" in text and "不是判据" in text
    # 指出 YAML 落错段 + 列出候选专属字段（可执行）
    assert "refuted" in text and "variant" in text and "change_scope" in text


def test_empty_reason_entry_lists_no_candidate_fields_when_none():
    refuted = {"x": _entry(id="x", kind="impl")}
    declared = {"x": _cand("x")}
    blocks, _f, caveats = _verdicts(refuted, declared, ["x"])
    assert blocks == []
    text = "\n".join(t for _tag, t in caveats)
    assert "没有 reason" in text
    assert "候选字段" not in text


def test_claim_refuted_keeps_old_behaviour():
    """kind=claim 不是候选实现 —— 不能因为「不是 impl」就放行。"""
    refuted = {"c1": _entry(id="c1", kind="claim", reason="这个主张被反例否掉")}
    declared = {"c1": _cand("c1")}
    blocks, _f, _c = _verdicts(refuted, declared, ["c1"])
    assert blocks and "主张已判死" in blocks[0]


# ================================================== 4. 方向预算仍是单源
def test_exhausted_direction_still_blocks_via_budget_gate():
    """方向预算超限不由 refuted_verdicts 判，而是 budget_problems（单一实现）。"""
    refuted = {"p2-grid-tail": _entry(id="p2-grid-tail", kind="direction",
                                      direction="grid-tail", reason="无尾波")}
    declared = {"impl-gate32": _cand("impl-gate32")}
    blocks, _f, caveats = _verdicts(refuted, declared, ["impl-gate32"],
                                    dir_table={"grid-tail": {"refutes": 2,
                                                             "status": "open",
                                                             "exhausted": True}})
    # 裁决层不独立判死，只提示「方向封了，由预算门拒」
    assert blocks == []
    text = "\n".join(t for _tag, t in caveats)
    assert "封方向" in text and "budget_problems" in text

    # 真正的拒在 budget_problems：refutes>=MAX_DIRECTION_REFUTES ⇒ 拒
    cands = {"candidates": [dict(_cand("impl-gate32"), fails=[], purpose="performance")],
             "directions": [{"id": "grid-tail", "status": "open", "refutes": MAX_DIR}]}
    probs = GATES.budget_problems(cands, tags={"impl-gate32"})
    assert probs and "grid-tail" in probs[0]


# ================================================== 5. 索引与边界
def test_direction_index_reads_kind_and_legacy_direction_id():
    refuted = {
        "p2-grid-tail": _entry(id="p2-grid-tail", kind="direction",
                               direction="grid-tail", reason="r1"),
        "occupancy": _entry(id="occupancy", reason="老数据：方向 id 当 tag 落账"),
        "impl-a": _entry(id="impl-a", kind="impl", direction="grid-tail", reason="r2"),
    }
    idx = RG.direction_refuted_index(refuted, direction_ids=["grid-tail", "occupancy"])
    assert [e["id"] for e in idx["grid-tail"]] == ["p2-grid-tail"]
    assert [e["id"] for e in idx["occupancy"]] == ["occupancy"]
    # impl 级条目不进方向索引
    assert all(e.get("kind") != "impl" for v in idx.values() for e in v)


def test_unknown_tag_is_ignored():
    """没登记的 tag 由「不在队列」门处理，这里不重复判据。"""
    blocks, forced, caveats = _verdicts({}, {}, ["ghost"])
    assert (blocks, forced, caveats) == ([], set(), [])


def test_candidate_only_keys_helper():
    assert RG.candidate_only_keys({"id": "x", "variant": "v", "status": "pending"}) == [
        "variant", "status"]
    assert RG.candidate_only_keys({"id": "x", "kind": "impl", "reason": "r"}) == []
    assert RG.candidate_only_keys(None) == []


# ================================================== 6. precheck 接线
# 前置门（瓶颈/层/语言）会先拦，单测里用恒真桩替换，只留 refuted 判死这一条
# 判据在测 —— otherwise 测到的是别的门。
_YAML_TEXT = """\
defaults:
  bench: bench/ab.py
bottleneck:
  bound: mixed
  derive_evidence: "fixture"
directions:
- id: grid-tail
  statement: grid 对齐
  class: residency
  level: P1
  status: open
  refutes: 1
candidates:
- id: impl-gate32
  variant: impl-gate32
  status: pending
  priority: 1
  level: P1
  language: hip
  direction: grid-tail
  class: residency
  action_class: raise-concurrency
  purpose: performance
  change_scope: 只把 gate_route 的 BM 16 改 32
  expect: -1~-2%
refuted:
- id: p2-grid-tail
  kind: direction
  direction: grid-tail
  reason: 两个 grouped GEMM 的 grid 全是 64 的整数倍，没有尾波
"""


def _args(card, tags, force=False):
    from types import SimpleNamespace
    return SimpleNamespace(card=Path(card), tags=list(tags), force=force,
                           analysis=None, bench_std=None, deliver=None,
                           report=None, e2e=None, promote_to_card=None,
                           base_impl=None, rounds=None, skv=None, s=None,
                           topk=None, nvalid=None, heads=None, gpu=None,
                           language=None, no_acc=False)


def _make_card(tmp_path, text=_YAML_TEXT):
    card = tmp_path / "card"
    card.mkdir()
    (card / "candidates.yaml").write_text(text, encoding="utf-8")
    (card / "bench").mkdir()
    (card / "bench" / "ab.py").write_text(
        "import sys, json\n"
        "json.dump({'runs': [], 'shape': {'name': 'pub-1'}}, "
        "open(sys.argv[sys.argv.index('--json') + 1], 'w'))\n",
        encoding="utf-8")
    return card


@pytest.fixture()
def patched_precheck(monkeypatch):
    """把 precheck 里「其它门」全部换成放行桩 —— 只留 refuted 裁决在测。"""
    monkeypatch.setattr(RG, "check_baseline_integrity", lambda _c: (True, ""))
    monkeypatch.setattr(RG, "_backfill_calibration_classes",
                        lambda *a, **k: [])
    monkeypatch.setattr(RG, "_task_target_card_warning", lambda _c: "")
    monkeypatch.setattr(RG, "_ctxmod", lambda: None)
    monkeypatch.setattr(RG, "bottleneck_problems", lambda *a, **k: [])
    monkeypatch.setattr(RG, "done_when_problems", lambda *a, **k: [])
    monkeypatch.setattr(RG, "budget_problems", lambda *a, **k: [])
    monkeypatch.setattr(RG, "load_allowed_actions", lambda _c: (None, None))
    monkeypatch.setattr(RG, "_ceiling_action_problems", lambda *a, **k: ([], []))
    monkeypatch.setattr(RG, "_POLICY", None)
    monkeypatch.setattr(RG, "check_baseline_integrity", lambda _c: (True, ""))
    # 层/语言晋升门（escalation.gate_problems）是另一条轴，这里也换成放行桩：
    # 否则测到的是 P 轴路由，不是 refuted 判死。
    monkeypatch.setattr(RG, "_engine",
                        lambda name: (SimpleNamespace(gate_problems=lambda *a, **k: [])
                                      if name == "escalation" else
                                      _REAL_ENGINE(name)))
    return monkeypatch


def test_precheck_passes_direction_refuted_new_candidate(tmp_path, patched_precheck, capsys):
    """接线：方向级 refuted + 同方向新 tag → precheck 返回 None（放行）且打 caveat。"""
    card = _make_card(tmp_path)
    ctx = {}
    assert RG.precheck(_args(card, ["impl-gate32"]), ctx) is None
    out = capsys.readouterr().out
    assert "方向级" in out
    assert "实现已判死" not in out
    # cortex：caveat 按 tag 落到 ctx（记录要用）
    assert ctx['refute_caveats']['impl-gate32']
    assert ctx['forced'] == set()


def test_precheck_blocks_impl_refuted(tmp_path, patched_precheck, capsys):
    """接线：实现级判死 → rc=2，且文案带原因。"""
    text = _YAML_TEXT.replace(
        """- id: p2-grid-tail
  kind: direction
  direction: grid-tail
  reason: 两个 grouped GEMM 的 grid 全是 64 的整数倍，没有尾波""",
        """- id: impl-gate32
  kind: impl
  direction: grid-tail
  reason: 连挂 3 次：编译失败/精度不过/无增益""")
    card = _make_card(tmp_path, text)
    rc = RG.precheck(_args(card, ["impl-gate32"]), {})
    assert rc == 2
    out = capsys.readouterr().out
    assert "实现已判死" in out and "连挂 3 次" in out


def test_precheck_blocks_reasonless_refuted_is_released(tmp_path, patched_precheck, capsys):
    """接线：reason 为空的 refuted 条目不再判死（attempt-67 原路径）。"""
    text = _YAML_TEXT + """\
- id: impl-gate32
  variant: impl-gate32
  status: pending
  level: P1
"""
    card = _make_card(tmp_path, text)
    assert RG.precheck(_args(card, ["impl-gate32"]), {}) is None
    out = capsys.readouterr().out
    assert "不是判据" in out
    assert "实现已判死" not in out


def test_precheck_force_overrides_impl_refuted(tmp_path, patched_precheck, capsys):
    """接线：--force 覆盖实现级判死 → 放行且 forced 留痕。"""
    text = _YAML_TEXT.replace(
        """- id: p2-grid-tail
  kind: direction
  direction: grid-tail
  reason: 两个 grouped GEMM 的 grid 全是 64 的整数倍，没有尾波""",
        """- id: impl-gate32
  kind: impl
  direction: grid-tail
  reason: 连挂 3 次""")
    card = _make_card(tmp_path, text)
    ctx = {}
    assert RG.precheck(_args(card, ["impl-gate32"], force=True), ctx) is None
    assert ctx['forced'] == {"impl-gate32"}
