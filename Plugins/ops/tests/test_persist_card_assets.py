#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""persist 卡资产写回回归测试（FIX6，2026-12-06）。

断点（attempt-66）：agent 在 attempt 副本里给 `contract.yaml` 加了 `e2e:` 门、
新增了 `e2e_adapter.py`，persist 却报 `ok=true` + `written` 全 0 —— 这两类卡资产
不在任何 write step 的白名单里，attempt 结束即丢失，`run --e2e` 下一轮无法转正。

本文件锁三件事：
1. 新增/改动的 `contract.yaml` 与 `*_adapter.py` 必须写回仓库卡，内容逐字节一致；
2. attempt 前后 `contract.yaml` 的 `e2e` 字段与 `e2e_adapter.py` 必须存在且一致
   （含幂等：重复 persist 不再改盘）；
3. 安全边界不放松：仓库更新时拒绝覆盖、非白名单文件不回写、坏文件显式失败且
   不留半套写回、`written` 六类协议字段不变。

全部在 `tmp_path` 造真目录树跑真文件，不碰真卡。
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
CARD = "zz-assets-card"
CARD_REL = Path("Plugins") / "ops" / "skills" / CARD


# ════════════════════════════════════════════════════ 装载被测模块


@pytest.fixture(scope="module")
def P():
    spec = importlib.util.spec_from_file_location(
        "_persist_assets_mod", str(REPO / "Plugins/ops/engine/persist.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ════════════════════════════════════════════════════ 夹具


CONTRACT_V1 = """# 卡契约（夹具）
op: zz-assets-card
version: 1
gates:
  - name: correctness
    template: correctness
"""

CONTRACT_V2 = CONTRACT_V1 + (
    "e2e: 'python3 -I scripts/opcheck.py correctness --contract "
    "\"$OPS_CARD/contract.yaml\" --adapter e2e_adapter --shape pub-2048'\n")

ADAPTER_V1 = '''#!/usr/bin/env python3
"""opcheck shim（夹具 V1）。"""


def build_inputs(params, seed=0, device=None):
    return [], {"params": dict(params)}


def reference(*inp, params=None, chunk=None):
    return None


def runner_kwargs(params):
    return {}


def get_runner(name, tilelang_root=None, **kwargs):
    raise RuntimeError("fixture")


def run_isolated(fn, *inp):
    return fn(*inp), []
'''

ADAPTER_V2 = ADAPTER_V1.replace("V1", "V2")


def _write(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(data, encoding="utf-8")
    return path


def _age(path: Path, secs: float) -> None:
    t = time.time() + secs
    os.utime(path, (t, t))


def _mk(tmp_path: Path):
    """造「假仓库卡 + attempt 内卡副本」两棵真目录树，返回四元组。"""
    repo = tmp_path / "repo"
    attempt = tmp_path / "attempt-1"
    repo_card = repo / CARD_REL
    att_card = attempt / "skill" / CARD_REL
    for rel in ("runs/loop", "runs/receipts", "knowledge", "baselines"):
        (repo_card / rel).mkdir(parents=True, exist_ok=True)
        (att_card / rel).mkdir(parents=True, exist_ok=True)
    return repo, attempt, repo_card, att_card


def _stage_identical(repo_card: Path, att_card: Path) -> None:
    """模拟 staging：attempt 副本 = 仓库卡原地复制（内容 + mtime 都一致）。"""
    for name in ("contract.yaml", "e2e_adapter.py"):
        src = repo_card / name
        if src.is_file():
            dst = att_card / name
            dst.write_bytes(src.read_bytes())
            os.utime(dst, (src.stat().st_atime, src.stat().st_mtime))


def _ctx(att_card: Path, repo_card: Path, dry: bool = False) -> dict:
    return {"attempt_card": att_card, "card_dir": repo_card,
            "dry_run": dry, "skipped": []}


# ════════════════════════════════════════════════════ 核心：资产必须写回


def test_new_e2e_adapter_written_back(P, tmp_path):
    """attempt 新增 e2e_adapter.py（仓库没有）→ 写回且内容逐字节一致。"""
    _repo, _attempt, repo_card, att_card = _mk(tmp_path)
    _write(repo_card / "contract.yaml", CONTRACT_V1)
    _write(att_card / "e2e_adapter.py", ADAPTER_V2)
    _age(att_card / "e2e_adapter.py", +10)

    r = P._step_card_assets(_ctx(att_card, repo_card))
    assert r["status"] == "written", r
    assert "e2e_adapter.py" in r["wrote"], r
    assert (repo_card / "e2e_adapter.py").read_bytes() == ADAPTER_V2.encode("utf-8")


def test_contract_e2e_field_written_back(P, tmp_path):
    """agent 给 contract.yaml 加 e2e 门（仓库是旧版）→ 写回且 e2e 字段在。"""
    _repo, _attempt, repo_card, att_card = _mk(tmp_path)
    _write(repo_card / "contract.yaml", CONTRACT_V1)
    _write(att_card / "contract.yaml", CONTRACT_V2)
    _age(att_card / "contract.yaml", +10)

    r = P._step_card_assets(_ctx(att_card, repo_card))
    assert r["status"] == "written", r
    assert "contract.yaml" in r["wrote"], r
    got = (repo_card / "contract.yaml").read_text(encoding="utf-8")
    assert got == CONTRACT_V2
    assert "e2e:" in got


def test_attempt_before_after_e2e_assets_identical(P, tmp_path):
    """回归主线：attempt 前后 e2e 字段与 e2e_adapter 必须存在且内容一致。

    覆盖三个时点：
      ① attempt 前（仓库已有上轮写回的 e2e + adapter）
      ② agent 本轮在副本里继续改（内容更新、mtime 更新）
      ③ persist 后：仓库版本 == attempt 版本；再 persist 一次幂等不变
    """
    _repo, attempt, repo_card, att_card = _mk(tmp_path)
    # ① 上一轮已写回的状态（本次 attempt 的起点）
    _write(repo_card / "contract.yaml", CONTRACT_V2)
    _write(repo_card / "e2e_adapter.py", ADAPTER_V1)
    _age(repo_card / "contract.yaml", -1000)
    _age(repo_card / "e2e_adapter.py", -1000)
    _stage_identical(repo_card, att_card)
    pre_contract = (repo_card / "contract.yaml").read_bytes()
    pre_adapter = (repo_card / "e2e_adapter.py").read_bytes()

    # staging 副本内容一致 → no-op，仓库不许被动
    r0 = P._step_card_assets(_ctx(att_card, repo_card))
    assert r0["wrote"] == [] and r0["status"] == "no-op", r0
    assert (repo_card / "contract.yaml").read_bytes() == pre_contract
    assert (repo_card / "e2e_adapter.py").read_bytes() == pre_adapter

    # ② 本轮 agent 继续改：contract 再改、adapter 升级
    time.sleep(0.01)
    _write(att_card / "contract.yaml", CONTRACT_V2.replace(
        "version: 1", "version: 1\nnote: attempt-66 回归夹具"))
    _write(att_card / "e2e_adapter.py", ADAPTER_V2)
    _age(att_card / "contract.yaml", +10)
    _age(att_card / "e2e_adapter.py", +10)

    r1 = P._step_card_assets(_ctx(att_card, repo_card))
    assert set(r1["wrote"]) == {"contract.yaml", "e2e_adapter.py"}, r1
    post_contract = (repo_card / "contract.yaml").read_bytes()
    post_adapter = (repo_card / "e2e_adapter.py").read_bytes()
    # ③ attempt 前后必须存在且一致
    assert post_contract == (att_card / "contract.yaml").read_bytes()
    assert post_adapter == (att_card / "e2e_adapter.py").read_bytes()
    assert "e2e:" in post_contract.decode("utf-8")
    assert (repo_card / "e2e_adapter.py").is_file()

    # 幂等：同一 attempt 再 persist 不再改盘
    r2 = P._step_card_assets(_ctx(att_card, repo_card))
    assert r2["wrote"] == [] and r2["status"] == "no-op", r2
    assert (repo_card / "contract.yaml").read_bytes() == post_contract
    assert (repo_card / "e2e_adapter.py").read_bytes() == post_adapter


# ════════════════════════════════════════════════════ 安全边界（不放松）


def test_repo_newer_is_not_overwritten(P, tmp_path):
    """仓库那份更新（mtime 更晚）→ 跳过并记 skipped，不许拿旧内容盖新内容。"""
    _repo, _attempt, repo_card, att_card = _mk(tmp_path)
    _write(att_card / "contract.yaml", CONTRACT_V1)
    _age(att_card / "contract.yaml", -1000)
    _write(repo_card / "contract.yaml", CONTRACT_V2)
    _age(repo_card / "contract.yaml", +1000)

    ctx = _ctx(att_card, repo_card)
    r = P._step_card_assets(ctx)
    assert r["wrote"] == [], r
    assert any("拒绝覆盖" in s["reason"] for s in r["skipped"]), r["skipped"]
    assert (repo_card / "contract.yaml").read_text(encoding="utf-8") == CONTRACT_V2
    assert any(s["what"] == "card_assets" for s in ctx["skipped"])


def test_non_whitelisted_files_not_written_back(P, tmp_path):
    """临时脚本 / 探针 / 其它 yaml 一律不回写（只有卡契约与 adapter 是资产）。"""
    _repo, _attempt, repo_card, att_card = _mk(tmp_path)
    _write(repo_card / "contract.yaml", CONTRACT_V1)
    for rel in ("scratch_probe.py", "run_bench.sh", "notes.yaml",
                "bench/probe.py", "kernels/tmp.hip"):
        _write(att_card / rel, "临时内容 %s\n" % rel)
    _write(att_card / "e2e_adapter.py", ADAPTER_V1)

    r = P._step_card_assets(_ctx(att_card, repo_card))
    assert r["wrote"] == ["e2e_adapter.py"], r
    for rel in ("scratch_probe.py", "run_bench.sh", "notes.yaml",
                "bench/probe.py", "kernels/tmp.hip"):
        assert not (repo_card / rel).exists(), rel


def test_invalid_contract_not_written(P, tmp_path):
    """坏 contract（YAML 不合法 / 缺 op）→ 显式 PersistError，仓库不动。"""
    _repo, _attempt, repo_card, att_card = _mk(tmp_path)
    _write(repo_card / "contract.yaml", CONTRACT_V1)
    _write(att_card / "contract.yaml", "op: [未闭合\n")
    _age(att_card / "contract.yaml", +10)

    with pytest.raises(P.PersistError) as ei:
        P._step_card_assets(_ctx(att_card, repo_card))
    assert "YAML" in str(ei.value) or "contract.yaml" in str(ei.value)
    assert (repo_card / "contract.yaml").read_text(encoding="utf-8") == CONTRACT_V1

    _write(att_card / "contract.yaml", "version: 1\n")     # 合法 YAML 但缺 op
    with pytest.raises(P.PersistError):
        P._step_card_assets(_ctx(att_card, repo_card))
    assert (repo_card / "contract.yaml").read_text(encoding="utf-8") == CONTRACT_V1


def test_invalid_adapter_syntax_not_written(P, tmp_path):
    """adapter 语法错 → 显式 PersistError，不写坏 import 不了的文件。"""
    _repo, _attempt, repo_card, att_card = _mk(tmp_path)
    _write(att_card / "e2e_adapter.py", "def broken(:\n    pass\n")

    with pytest.raises(P.PersistError) as ei:
        P._step_card_assets(_ctx(att_card, repo_card))
    assert "语法" in str(ei.value)
    assert not (repo_card / "e2e_adapter.py").exists()


def test_partial_validation_writes_nothing(P, tmp_path):
    """两阶段：一个资产坏、一个资产好 → 好的一点也不写（不留半套）。"""
    _repo, _attempt, repo_card, att_card = _mk(tmp_path)
    _write(repo_card / "contract.yaml", CONTRACT_V1)
    _write(att_card / "contract.yaml", "op: [未闭合\n")
    _write(att_card / "e2e_adapter.py", ADAPTER_V1)
    _age(att_card / "contract.yaml", +10)
    _age(att_card / "e2e_adapter.py", +10)

    with pytest.raises(P.PersistError):
        P._step_card_assets(_ctx(att_card, repo_card))
    assert not (repo_card / "e2e_adapter.py").exists()
    assert (repo_card / "contract.yaml").read_text(encoding="utf-8") == CONTRACT_V1


def test_dry_run_writes_nothing(P, tmp_path):
    """dry_run：只报 would-write，两棵树都不落盘。"""
    _repo, _attempt, repo_card, att_card = _mk(tmp_path)
    _write(repo_card / "contract.yaml", CONTRACT_V1)
    _write(att_card / "contract.yaml", CONTRACT_V2)
    _write(att_card / "e2e_adapter.py", ADAPTER_V1)
    _age(att_card / "contract.yaml", +10)

    r = P._step_card_assets(_ctx(att_card, repo_card, dry=True))
    assert r["status"] == "would-write", r
    assert set(r["wrote"]) == {"contract.yaml", "e2e_adapter.py"}, r
    assert (repo_card / "contract.yaml").read_text(encoding="utf-8") == CONTRACT_V1
    assert not (repo_card / "e2e_adapter.py").exists()


# ════════════════════════════════════════════════════ 编排接入（persist_attempt）


def test_persist_attempt_writes_card_assets(P, tmp_path):
    """端到端：persist_attempt 编排里包含 card_assets step，且 written 六类协议不变。"""
    _repo, attempt, repo_card, att_card = _mk(tmp_path)
    _write(repo_card / "contract.yaml", CONTRACT_V1)
    _write(att_card / "contract.yaml", CONTRACT_V2)
    _write(att_card / "e2e_adapter.py", ADAPTER_V1)
    _age(att_card / "contract.yaml", +10)
    _age(att_card / "e2e_adapter.py", +10)
    # 一条账本，让写回走真实数据分支（与真臂收尾一致）
    rec = {"ts": "2026-12-06T12:30:00", "card": CARD, "tag": "impl-kpack",
           "shape": {"_name": "pub-2048"}, "cand_ms": 0.17,
           "decision": "ACCEPTED", "code": {"impl_sha256": "d" * 64}}
    ledger = json.dumps(rec) + "\n"
    _write(att_card / "runs/loop/20261206.jsonl", ledger)

    report = P.persist_attempt(attempt, CARD, repo_root=repo_card.parents[3])
    assert report["ok"] is True, report["errors"]
    assets = report["detail"]["card_assets"]
    assert set(assets["wrote"]) == {"contract.yaml", "e2e_adapter.py"}, assets
    # 写回协议不变：written 仍是原来的六类键，不新增/不改名
    assert set(report["written"]) == {
        "ledger", "receipts", "knowledge", "base", "history", "overlay"}
    # attempt 前后：e2e 字段与 adapter 存在且一致
    post_contract = (repo_card / "contract.yaml").read_text(encoding="utf-8")
    assert "e2e:" in post_contract
    assert post_contract == CONTRACT_V2
    assert (repo_card / "e2e_adapter.py").read_bytes() == ADAPTER_V1.encode("utf-8")
    # 幂等
    report2 = P.persist_attempt(attempt, CARD, repo_root=repo_card.parents[3])
    assert report2["ok"] is True, report2["errors"]
    assert report2["detail"]["card_assets"]["wrote"] == []
