#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FIX17：PMC 证据门死锁 —— 注册 `pmc_collect` 真采集工具。

## 死锁当时长什么样（attempt-69）

`perf_evidence.COLLECT_HINT["pmc"]` 说「调用 MCP 工具 `pmc_counters`，会落盘
`runs/pmc/<ts>.json`」；但 `scripts/mcp_toolbox_server.py::pmc_counters` 永远只传
`--list`，**不 profile、不落盘**。真正能落 `runs/pmc/<ts>.json`（含
`profiled_source_sha256`）的是 `scripts/pmc_tools.py::collect`，而它
**根本没进 `tools/registry.py`** —— agent 不知道有这个工具。

于是 `gate.perf_evidence.pmc` 变成死锁：照提示做永远产不出证据，重试只会烧预算。

## 本文件锁五件事

1. registry 里有 `pmc_collect`，字段齐全、`path` 真实存在、`when` 是 agent 口吻；
2. `artifact_tool("pmc")` 解析到 `pmc_collect`（不是 `pmc_counters`）——
   「PMC 证据由谁产」这句话只许有一个答案；
3. MCP 服务端注册集合 == `registry.mcp_names()`，且 `pmc_collect` 真转调
   `pmc_tools.py collect`，回传的是**摘要**（不是整份 CSV）；
4. `COLLECT_HINT["pmc"]` / `plan.blocked.RULES` 都指向 `pmc_collect`，并明确区分
   「只列清单」的 `pmc_counters`；
5. pmc 门**三态**判定：collected（指纹匹配=过）/
   unavailable（独立 rule_id `gate.perf_evidence.pmc.unavailable` + 装 DTK 提示）/
   指纹不匹配（拒，必须重采）。

三态里 `unavailable` 单独列出来是关键：环境缺 DTK 时 if 文案仍是「去采一次」，
agent 会无限重试一件环境不许可的事 —— 那正是 attempt-69 的撞墙方式。
"""
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
ENGINE = OPS / "engine"
REGISTRY_PY = OPS / "tools" / "registry.py"
SERVER_PY = REPO / "scripts" / "mcp_toolbox_server.py"
PMC_TOOLS_PY = REPO / "scripts" / "pmc_tools.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


REG = _load("_fix17_registry", REGISTRY_PY)
EV = _load("_fix17_perf_evidence", ENGINE / "perf_evidence.py")
BLOCKED = _load("_fix17_blocked", ENGINE / "plan" / "blocked.py")


# ────────────────────────────────────────────────────────────── 1. registry


def test_registry_has_pmc_collect_spec():
    """`pmc_collect` 必须以任务口径登记（少一个字段 agent 就用不对）。"""
    spec = REG.by_id("pmc_collect")
    assert spec is not None, "registry 里没有 pmc_collect —— agent 无法知道有这个采集工具"
    assert spec.mcp_name == "pmc_collect", "MCP 名必须与 id 一致：%r" % (spec.mcp_name,)
    assert spec.collects == "pmc", spec.collects
    assert spec.freshness == "source_sha", spec.freshness
    assert spec.cost == "expensive", "真跑 profiler 必须标 expensive：%r" % (spec.cost,)
    assert spec.owner_gate == "perf_evidence", spec.owner_gate
    assert spec.stages == ("profile", "verify"), spec.stages
    # when 必须是 agent 第一人称场景（toolbox 的 when 列就是这样用的）
    assert spec.when and ("我" in spec.when), "when 要写成 agent 口吻：%r" % (spec.when,)
    assert "计数器清单" in spec.when and "真采" in spec.when, spec.when


def test_pmc_collect_path_and_cmd_are_runnable():
    """`path` 必须真实存在，`cmd` 必须是可执行的 collect（不是 --list 清单）。"""
    spec = REG.by_id("pmc_collect")
    assert spec.path == "scripts/pmc_tools.py", spec.path
    assert (REPO / spec.path).is_file(), "registry 指了一个不存在的脚本：%s" % spec.path
    cmd = spec.cmd
    assert "scripts/pmc_tools.py" in cmd and "collect" in cmd, cmd
    assert "--list" not in cmd, "pmc_collect 不许退化成计数器清单（旧死锁）：%s" % cmd
    assert "--card {card}" in cmd, "缺 --card 模板：%s" % cmd
    assert "--device {device}" in cmd, "缺 --device 模板：%s" % cmd
    assert "--iters 8" in cmd, cmd


def test_pmc_collect_is_the_pmc_artifact_producer():
    """PMC 证据的「生产者」只许解析到 pmc_collect；pmc_counters 只列清单。"""
    prod = REG.artifact_tool("pmc")
    assert prod is not None
    assert prod.id == "pmc_collect", (
        "PMC 证据生产者解析成了 %r —— attempt-69 的死锁就是这个（提示指向不落盘的工具）"
        % (prod.id,))
    assert REG.by_id("pmc_counters").collects_primary is False
    assert REG.by_id("pmc_collect").collects_primary is True
    # 两个工具都进证据门归属，但只有一个是 primary
    assert set(REG.evidence_tools()) == {
        "pmc_collect", "pmc_counters", "isa_probe", "kernel_trace"}, REG.evidence_tools()


def test_registry_validate_passes_with_21_specs():
    assert len(REG.SPECS) == 21, "ToolSpec 应为 21 条（原 20 + pmc_collect）：%d" % len(REG.SPECS)
    assert REG.validate() is True


def test_pmc_collect_in_toolbox_stages():
    """两个 stage 都要能看见它（有候选时采集、冠军归因时再采）。"""
    for stage in ("has_candidate", "has_champion"):
        ids = REG.toolbox_stage_ids(stage)
        assert "pmc_collect" in ids, "%s 没列 pmc_collect：%r" % (stage, ids)
        # 顺序：pmc_counters（先看列名）→ pmc_collect（再真采）
        assert ids.index("pmc_counters") < ids.index("pmc_collect"), ids


def test_device_placeholder_rendered_in_toolbox_command():
    """给 agent 的命令不能留 `{device}` 占位符（留了就是复制即失败）。"""
    TB = _load("_fix17_toolbox", ENGINE / "toolbox.py")
    tool = TB.by_id("pmc_collect")
    cmd = TB.render_command(tool, REPO / "Plugins/ops/skills/op-moe-layer-l1")
    assert "{device}" not in cmd, "命令里还留着未渲染的 {device}：%s" % cmd
    assert "--device 0" in cmd or "--device " in cmd, cmd


# ────────────────────────────────────────────────────────────── 2. MCP


def _server_registered_names():
    src = SERVER_PY.read_text(encoding="utf-8", errors="replace")
    return re.findall(r"@_tool\(\)\s*\n\s*def\s+([A-Za-z_][A-Za-z0-9_]*)", src)


def test_mcp_exposes_pmc_collect_and_matches_registry():
    """MCP 注册集合 == registry.mcp_names()（多一条少一条都算漂）。"""
    srv = _server_registered_names()
    assert "pmc_collect" in srv, "MCP 服务端没注册 pmc_collect：%s" % srv
    assert len(srv) == 21, "MCP 注册数应为 21（当前 %d）：%s" % (len(srv), srv)
    assert set(srv) == set(REG.mcp_names()), (
        "MCP 注册与 registry 不一致：只在服务端 %s / 只在 registry %s"
        % (sorted(set(srv) - set(REG.mcp_names())),
           sorted(set(REG.mcp_names()) - set(srv))))
    src = SERVER_PY.read_text(encoding="utf-8")
    assert "_assert_registry_consistent()" in src


def test_mcp_pmc_collect_calls_pmc_tools_collect():
    """`pmc_collect` 必须真转调 `pmc_tools.py collect`（不是回清单、不是回帮助）。"""
    src = SERVER_PY.read_text(encoding="utf-8", errors="replace")
    m = re.search(
        r"@_tool\(\)\s*\ndef pmc_collect\((.*?)\) -> str:\n(.*?)(?=\n@_tool\(\))",
        src, re.S)
    assert m, "服务端找不到 pmc_collect handler"
    sig, body = m.group(1), m.group(2)
    assert 'device: str = ""' in sig, "device 默认应为空串（不设 HIP_VISIBLE_DEVICES）：%r" % sig
    assert "iters: int = 8" in sig, "iters 默认应为 8：%r" % sig
    assert 'collect' in body and 'pmc_tools.py' in body, body
    assert "_pmc_evidence_summary" in body, "必须回传落盘路径 + evidence 摘要"
    assert "--list" not in body, "pmc_collect 不许只列清单"
    # 摘要里不许把整份 CSV 塞回去
    assert "csv_header" not in body and "csv_metric_row" not in body


def test_mcp_evidence_summary_is_compact(tmp_path):
    """摘要：给路径 + status + 指纹 + 关键指标，不给整份 CSV / 全量 counters。"""
    srv = _load("_fix17_mcp_server", SERVER_PY)
    rec = {
        "schema": 1, "kind": "pmc", "status": "collected", "tool": "hipprof",
        "kernel": "_gemm1_swiglu", "launches": 8,
        "profiled_source_sha256": "a" * 64,
        "geometry": {"lds": 32768, "arch_vgpr": 80, "grd": 4096},
        "metrics": {"GRBM_COUNT": 8, "SQ_INSTS_LDS": 10, "TCC_MISS": None,
                    "TA_TA_BUSY": 3},
        "counters": {("C%03d" % i): {"value": i} for i in range(206)},
        "csv_header": ["H%03d" % i for i in range(206)],
        "csv_metric_row": {"X": 1}, "csv_bytes": 123456, "csv_columns": 206,
        "evidence_path": "",
    }
    p = tmp_path / "20261206T120000.json"
    rec["evidence_path"] = str(p)
    p.write_text(json.dumps(rec), encoding="utf-8")
    out = srv._pmc_evidence_summary(p)
    assert str(p) in out, "摘要必须带落盘路径"
    assert "collected" in out and "a" * 64 in out, "摘要必须带 status 与源码指纹"
    assert "GRBM_COUNT" in out and "SQ_INSTS_LDS" in out, "摘要要给关键计数器"
    assert "csv_header" not in out and "csv_metric_row" not in out, (
        "摘要不许把整份 CSV 塞回去（会把上下文烧光）：%s" % out[:400])
    assert "C205" not in out, "摘要不许回全部 206 条 counters"
    assert len(out) < 3000, "摘要太长（%d B），agent 读不完" % len(out)


def test_mcp_evidence_summary_handles_missing_file(tmp_path):
    srv = _load("_fix17_mcp_server", SERVER_PY)
    out = srv._pmc_evidence_summary(tmp_path / "nope.json")
    assert "读取失败" in out or "不是 JSON" in out


# ────────────────────────────────────────────────────────────── 3. hints


def test_collect_hint_points_to_pmc_collect_and_separates_listing_tool():
    hint = EV.COLLECT_HINT["pmc"]
    assert "pmc_collect" in hint, "COLLECT_HINT 必须指向能落盘的真采集工具：%r" % hint
    assert "runs/pmc/<ts>.json" in hint, hint
    assert "profiled_source_sha256" in hint, hint
    assert "pmc_counters" in hint, "必须明确区分「只列清单」的 pmc_counters：%r" % hint
    assert "不落盘" in hint, "要写明 pmc_counters 不落盘：%r" % hint


def test_blocked_rule_catalog_points_to_pmc_collect():
    r = BLOCKED.RULES["gate.perf_evidence.pmc"]
    assert "pmc_collect" in r["how_to_satisfy"], r["how_to_satisfy"]
    assert "pmc_counters" in r["how_to_satisfy"], "要说明 pmc_counters 不是采集工具"
    assert "不落盘" in r["how_to_satisfy"], r["how_to_satisfy"]
    assert "pmc_collect" in r["threshold"] or "status=collected" in r["threshold"]


def test_blocked_rule_catalog_has_unavailable_rule():
    """`unavailable` 是独立 rule_id：满足方式必须是「装 DTK」，不是「再采一次」。"""
    r = BLOCKED.RULES["gate.perf_evidence.pmc.unavailable"]
    assert "DTK" in r["how_to_satisfy"], r["how_to_satisfy"]
    assert "不要反复重试" in r["how_to_satisfy"], r["how_to_satisfy"]
    assert "explicit_unavailable" in r["retry_hint"], r["retry_hint"]
    assert EV.rule_id_for("pmc.unavailable") == "gate.perf_evidence.pmc.unavailable"


# ────────────────────────────────────────────────────────────── 4. gate 三态


def _card(tmp_path, direction="occupancy"):
    """只要求 PMC 的 direction（occupancy）——三态断言不被 ISA 干扰。"""
    c = tmp_path / "card"
    for d in ("kernels", "runs/pmc"):
        (c / d).mkdir(parents=True, exist_ok=True)
    (c / "kernels/moe_ops.cpp").write_text("// v1\n", encoding="utf-8")
    (c / "candidates.yaml").write_text(
        "candidates:\n- id: cand-a\n  direction: %s\n" % direction, encoding="utf-8")
    old = time.time() - 3600
    for p in c.rglob("*"):
        if p.is_file():
            os.utime(p, (old, old))
    return c


def _pmc(c, *, status="collected", fp_mode="match", name="20261205T204521"):
    """造一份 PMC 记录。fp_mode: match / stale（源码已改）/ none（无指纹）。"""
    src = c / "kernels/moe_ops.cpp"
    d = {"schema": 1, "kind": "pmc", "status": status,
         "ts": name, "kernel": "_gemm1_swiglu",
         "metrics": {"SQ_INSTS_LDS": 10}, "geometry": {"lds": 32768}}
    if status == "explicit_unavailable":
        d.update({"reason": "本机没有可用的 PMC 采集工具（hipprof / rocprof 都探测不到）",
                  "next_step": "装 DTK（提供 hipprof）后重跑"})
    if fp_mode != "none":
        import hashlib
        sha = hashlib.sha256(src.read_bytes()).hexdigest()
        if fp_mode == "stale":
            sha = "0" * 64
        d["profiled_files"] = [{"rel": "kernels/moe_ops.cpp", "sha256": sha}]
        d["profiled_source_sha256"] = "a" * 64
    p = c / "runs/pmc" / ("%s.json" % name)
    p.write_text(json.dumps(d), encoding="utf-8")
    t = time.time() - 60
    os.utime(p, (t, t))
    return p


def test_pmc_state_collected_fresh_passes(tmp_path):
    c = _card(tmp_path)
    _pmc(c)
    st = EV.pmc_status(c)
    assert st["ok"] is True, st
    assert st["state"] == "collected", st
    assert st["rule_id"] == "gate.perf_evidence.pmc", st
    # 端到端：occupancy 只要求 pmc ⇒ 门放行
    probs = EV.check(c, "occupancy")
    assert probs == [], probs


def test_pmc_state_missing_is_ordinary_gate(tmp_path):
    """从没采过 ⇒ 普通 pmc rule_id（提示才是「去采一次」）。"""
    c = _card(tmp_path)
    st = EV.pmc_status(c)
    assert st["ok"] is False and st["state"] == "missing", st
    assert st["rule_id"] == "gate.perf_evidence.pmc", st
    probs = EV.check(c, "occupancy")
    assert [p["rule_id"] for p in probs] == ["gate.perf_evidence.pmc"], probs
    hint = probs[0]["hint"]
    assert "pmc_collect" in hint and "pmc_counters" in hint, hint


def test_pmc_state_unavailable_gets_its_own_rule_id(tmp_path):
    """环境缺工具 ⇒ 独立 rule_id + 装 DTK 提示（不许说「去采一次」）。"""
    c = _card(tmp_path)
    _pmc(c, status="explicit_unavailable", fp_mode="none")
    st = EV.pmc_status(c)
    assert st["ok"] is False, st
    assert st["state"] == "unavailable", st
    assert st["rule_id"] == "gate.perf_evidence.pmc.unavailable", st
    assert "DTK" in st["why"] or "PMC 采集工具" in st["why"], st

    probs = EV.check(c, "occupancy")
    assert len(probs) == 1, probs
    p = probs[0]
    assert p["rule_id"] == "gate.perf_evidence.pmc.unavailable", p
    assert p["state"] == "unavailable", p
    assert "DTK" in p["hint"], p["hint"]
    assert "不要反复重试" in p["hint"], p["hint"]
    # 与「没采过」的满足方式必须不同（否则就是 attempt-69 的死锁文案）
    assert p["hint"] != EV.COLLECT_HINT["pmc"]
    msg = EV.block_message("cand-a", "occupancy", probs)
    assert "gate.perf_evidence.pmc.unavailable" in msg, msg
    assert "DTK" in msg, msg


def test_pmc_state_stale_fingerprint_is_rejected(tmp_path):
    """采集过但源码已改 ⇒ 拒（指纹不匹配），并且提示要重采。"""
    c = _card(tmp_path)
    _pmc(c, fp_mode="stale")
    st = EV.pmc_status(c)
    assert st["ok"] is False, st
    assert st["state"] == "stale", st
    assert st["rule_id"] == "gate.perf_evidence.pmc", st
    assert "指纹" in st["why"] or "已改" in st["why"], st
    probs = EV.check(c, "occupancy")
    assert [p["rule_id"] for p in probs] == ["gate.perf_evidence.pmc"], probs
    assert "指纹" in probs[0]["why"] or "已改" in probs[0]["why"], probs[0]
    assert "pmc_collect" in probs[0]["hint"], probs[0]["hint"]


def test_pmc_state_failed_collection_is_not_called_unavailable(tmp_path):
    """采过但失败（collect_failed）≠ 环境不可用；文案要指向「采集失败原因」。"""
    c = _card(tmp_path)
    _pmc(c, status="collect_failed", fp_mode="none")
    st = EV.pmc_status(c)
    assert st["ok"] is False and st["state"] == "collect_failed", st
    assert st["rule_id"] == "gate.perf_evidence.pmc", st


def test_pmc_state_legacy_record_without_status_still_counts(tmp_path):
    """FIX17 之前的老记录没有 status 字段 ⇒ 视为 collected（不许一夜判无效）。"""
    c = _card(tmp_path)
    p = _pmc(c)
    d = json.loads(p.read_text(encoding="utf-8"))
    d.pop("status", None)
    p.write_text(json.dumps(d), encoding="utf-8")
    t = time.time() - 60
    os.utime(p, (t, t))
    st = EV.pmc_status(c)
    assert st["ok"] is True and st["state"] == "collected", st


def test_pmc_state_collected_wins_over_older_unavailable(tmp_path):
    """先不可用、后来装好采到了 ⇒ 以能过门的 collected 为准（不是只看最新一条）。"""
    c = _card(tmp_path)
    _pmc(c, status="explicit_unavailable", fp_mode="none", name="20261201T000000")
    _pmc(c, status="collected", name="20261205T204521")
    st = EV.pmc_status(c)
    assert st["ok"] is True and st["state"] == "collected", st
    assert st["n_records"] == 2, st


def test_pmc_state_unavailable_does_not_mask_a_fresh_collected(tmp_path):
    """反过来也一样：先采到、后来又落了一份 unavailable ⇒ 新鲜证据仍然有效。"""
    c = _card(tmp_path)
    _pmc(c, status="collected", name="20261205T204521")
    _pmc(c, status="explicit_unavailable", fp_mode="none", name="20261206T000000")
    st = EV.pmc_status(c)
    assert st["ok"] is True, st


# ────────────────────────────────────────────────────────────── 5. CLI 契约


@pytest.mark.integration
def test_toolbox_cli_lists_pmc_collect_with_runnable_cmd(tmp_path):
    """真跑 `loop.py toolbox --all`：pmc_collect 必须出现且命令无占位符。"""
    import subprocess
    card = _card(tmp_path)
    (card / "contract.yaml").write_text("card: x\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-I", str(ENGINE / "loop.py"), "-C", str(card),
         "toolbox", "--all"],
        capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, (proc.returncode, proc.stdout[-800:], proc.stderr[-800:])
    out = proc.stdout
    assert "pmc_collect" in out, out[-2000:]
    assert "scripts/pmc_tools.py" in out, "命令里要给出真脚本路径"
    assert "{device}" not in out, "命令里不许留 {device} 占位符"
    assert "pmc_tools.py collect" in out, out[-2000:]
