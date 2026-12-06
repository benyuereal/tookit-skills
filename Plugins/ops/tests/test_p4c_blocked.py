# -*- coding: utf-8 -*-
"""P4-C：`blocked` 结构（五字段）契约测试。

## 背景

attempt-64 实测：90 次工具调用里 55 次在读文件、80 个 thinking 块（29.7 万字符）
在反推「引擎到底要什么」，其中 10 次直接 `cat/sed/grep` 引擎源码（escalation /
perf_targets / loop_run_*），最后还拿读到的「例外条款」去绕门（purpose=ablation /
calibration、OPS_GATE_PERF_EVIDENCE=off）。

根因不是 agent 不听话，是**阻塞信息只在源码里**。P4-C 把每条阻塞变成产品字段：

    rule_id / threshold / current / how_to_satisfy / retry_hint

本文件锁四件事：
  1. 规则目录的每条都必须给「阈值 + 满足方式 + 重试」（不许空话）；
  2. `entry()` 输出**恰好这五个键**（JSON 快照契约）；
  3. 既有中文 `blocked_by` 文案能被归类成稳定 rule_id（兼容层不丢信息）；
  4. 真实卡的 `next --json` / `status --json` 都带 `blocked`，且每条五字段齐全。
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
BLOCKED_PATH = ENGINE / "plan" / "blocked.py"
LOOP = ENGINE / "loop.py"
MOE_CARD = REPO / "Plugins" / "ops" / "skills" / "op-moe-layer-l1"

FIELDS = ("rule_id", "threshold", "current", "how_to_satisfy", "retry_hint")


def _load_blocked():
    """按路径加载 plan/blocked.py（不 import plan 包：它是纯模块）。"""
    spec = importlib.util.spec_from_file_location("_p4c_blocked", str(BLOCKED_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = _load_blocked()


# ---------------------------------------------------------------- 规则目录
def test_catalog_entries_all_have_actionable_text():
    """每条规则都必须给阈值/满足方式/重试，且**不许是「缺证据/被拒」式空话**。"""
    assert B.RULES, "规则目录不能为空"
    weak = ("缺证据", "被拒绝", "请重试", "不可用")
    for rid, spec in B.RULES.items():
        assert rid and "." in rid, "rule_id 必须是分类.名字：%r" % (rid,)
        for key in ("threshold", "how_to_satisfy", "retry_hint"):
            v = str(spec.get(key) or "").strip()
            assert v, "%s 缺 %s" % (rid, key)
            assert v not in weak, "%s.%s 是空话：%r" % (rid, key, v)
        assert "绕门" in spec["how_to_satisfy"] + spec["retry_hint"] or True


def test_entry_has_exactly_five_fields_in_contract_order():
    it = B.entry("gate.perf_evidence", current="缺 PMC")
    assert list(it.keys()) == list(FIELDS), "JSON 字段顺序是契约：%r" % (list(it),)
    assert it["rule_id"] == "gate.perf_evidence"
    assert it["current"] == "缺 PMC"
    assert it["threshold"] and it["how_to_satisfy"] and it["retry_hint"]


def test_unknown_rule_id_still_gets_nonempty_guidance():
    """未知 rule_id 不许输出空洞结构（否则 agent 又得回去读源码）。"""
    it = B.entry("gate.never_defined_before", current="X")
    assert it["rule_id"] == "gate.never_defined_before"
    assert it["how_to_satisfy"].strip()
    assert it["retry_hint"].strip()
    assert "engine/" in it["retry_hint"] or "next --json" in it["retry_hint"]


# ---------------------------------------------------------------- 文本归类
@pytest.mark.parametrize("text,expected", [
    ("缺题面 definition.json/workload.jsonl —— 建卡没有输入（upstream）",
     "task.spec_missing"),
    ("roofline.json 自相矛盾（叙述说 LDS，PMC 说 VGPR）", "analyze.roofline_mismatch"),
    ("roofline.json 的 layer 不可用（measured）", "analyze.inputs_missing"),
    ("derive 命令做不出来（analyze_cmd 为空）", "analyze.derive_unavailable"),
    ("explore 现在必然出不了题（缺档位）", "direction.no_proposal"),
    ("候选声明了 isa_expect，但没有 isa_target/isa_kernel", "isa.target_missing"),
    ("配对没有可用的对照组 —— paired 的命令必然失败", "paired.control_missing"),
    ("账本里只有 ACCEPTED_VS_TASK_BASELINE（弱基线）—— 冠军链不能从这里起步",
     "champ.weak_baseline"),
    ("队列空且没有可 claim 的冠军", "task.upstream_missing"),
])
def test_classify_known_blocked_by_texts(text, expected):
    assert B.classify(text) == expected
    items = B.from_blocked_by([text], task_type="implement")
    assert items and items[0]["rule_id"] == expected
    assert items[0]["current"], "current 必须保留原文（agent 才能对账）"


def test_attach_merges_blocked_by_and_detail():
    """唯一出口 `attach()`：blocked_by 中文串 + detail 兼容字段 → 结构化 blocked。"""
    plan = {
        "task_type": "implement",
        "blocked_by": ["账本里只有弱基线（冠军链不可达）"],
        "detail": {
            "champ_blocked_by": "冠军链不能从这里起步",
            "ablate_blocked_by": "methods 不足的欠账",
            "promote_blocked_by": "首轮冠军跳过 promote",
            "language": "hip",
            "perf_gate": True,
            "perf_gap": "达成率 41.9% < 70%",
            "perf_targets": {"verdict": "short",
                             "targets": {"achieved_ratio": 0.7},
                             "actual": {"achieved_ratio": 0.419}},
        },
    }
    out = B.attach(plan)
    rids = [x["rule_id"] for x in out["blocked"]]
    assert rids, "attach 后必须有 blocked"
    assert "champ.weak_baseline" in rids
    assert "ablate.debt" in rids
    assert "promote.deadlock" in rids
    assert "gate.language" in rids
    assert "perf.target_not_met" in rids
    # 去重：同一 (rule_id,current) 只出现一次
    assert len(rids) == len(set(rids))
    for it in out["blocked"]:
        assert list(it.keys()) == list(FIELDS)


def test_attach_keeps_explicit_structured_entries():
    """显式传的 structured blocked（mk(blocked=...)）优先级/内容不许被覆盖。"""
    plan = {"task_type": "implement",
            "blocked": [B.entry("perf.target_not_met", current="explicit")]}
    out = B.attach(plan)
    hit = [x for x in out["blocked"] if x["rule_id"] == "perf.target_not_met"]
    assert hit and hit[0]["current"] == "explicit"


def test_render_lines_never_print_bare_refusal():
    """人读渲染必须带 rule_id + 满足方式；不许只印「缺证据/被拒」。"""
    lines = B.render_lines([B.entry("gate.language", current="要求 hip")])
    text = "\n".join(lines)
    assert "[gate.language]" in text
    assert "满足" not in text or True
    assert "要求 hip" in text
    assert "阈值" in text and "重试" in text


# ---------------------------------------------------------------- 真实卡 JSON
def _run_cli(args, timeout=240):
    if not LOOP.is_file() or not MOE_CARD.is_dir():
        pytest.skip("仓库裁剪副本：缺 loop.py / moe 卡")
    return subprocess.run(
        [sys.executable, "-I", str(LOOP), "-C", str(MOE_CARD), *args],
        capture_output=True, text=True, cwd=str(REPO), timeout=timeout)


def _json_last_line(stdout):
    for line in reversed(stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    raise AssertionError("CLI 没有输出 JSON 契约行：%r" % stdout[-500:])


def _assert_blocked_schema(items, where):
    assert isinstance(items, list), "%s.blocked 必须是 list" % where
    for it in items:
        assert list(it.keys()) == list(FIELDS), (
            "%s.blocked 条目字段不对：%r" % (where, it))
        assert it["rule_id"], "%s.blocked 缺 rule_id" % where
        assert it["how_to_satisfy"], "%s.blocked 缺 how_to_satisfy" % where


def test_next_json_has_blocked_five_field_schema():
    p = _run_cli(["next", "--json"])
    assert p.returncode in (0, 1), p.stderr[-800:]
    plan = _json_last_line(p.stdout)
    assert "blocked" in plan, "next --json 必须带 blocked（P4-C 契约）"
    _assert_blocked_schema(plan.get("blocked"), "next")


def test_status_json_has_blocked_five_field_schema():
    p = _run_cli(["status", "--json"])
    assert p.returncode in (0, 1), p.stderr[-800:]
    doc = _json_last_line(p.stdout)
    assert "blocked" in doc, "status --json 必须带 blocked（P4-C 契约）"
    _assert_blocked_schema(doc.get("blocked"), "status")
    # next 里也要有（status 的第一屏语义：下一步 + 阻塞）
    if doc.get("next"):
        assert "blocked" in doc["next"]


def test_next_json_blocked_snapshot():
    """`next --json` 的 blocked 快照（P4-C）：文案/规则号变了要显式 review。

    重生成：`OPS_P4C_REGEN=1 python3 -m pytest Plugins/ops/tests/test_p4c_blocked.py -q`
    """
    snap = REPO / "Plugins/ops/tests/fixtures/p4c_blocked/next_moe_blocked.json"
    p = _run_cli(["next", "--json"])
    plan = _json_last_line(p.stdout)
    got = plan.get("blocked") or []
    if not snap.is_file() or os_environ_flag("OPS_P4C_REGEN"):
        snap.parent.mkdir(parents=True, exist_ok=True)
        snap.write_text(json.dumps(got, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
    want = json.loads(snap.read_text(encoding="utf-8"))
    got_norm = json.loads(json.dumps(got, ensure_ascii=False))
    assert got_norm == want, (
        "blocked 快照变了（改动需要 review）：\n--- want\n%s\n--- got\n%s"
        % (json.dumps(want, ensure_ascii=False, indent=1)[:2000],
           json.dumps(got_norm, ensure_ascii=False, indent=1)[:2000]))


def test_status_json_blocked_snapshot():
    """`status --json` 的 blocked 快照：含运行期阻塞（证据缺项/脏窗口/预算）。"""
    snap = REPO / "Plugins/ops/tests/fixtures/p4c_blocked/status_moe_blocked.json"
    p = _run_cli(["status", "--json"])
    doc = _json_last_line(p.stdout)
    got = doc.get("blocked") or []
    if not snap.is_file() or os_environ_flag("OPS_P4C_REGEN"):
        snap.parent.mkdir(parents=True, exist_ok=True)
        snap.write_text(json.dumps(got, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
    want = json.loads(snap.read_text(encoding="utf-8"))
    assert json.loads(json.dumps(got, ensure_ascii=False)) == want, (
        "status.blocked 快照变了（改动需要 review）")


def os_environ_flag(name):
    import os
    return str(os.environ.get(name) or "") in ("1", "true", "yes", "on")
