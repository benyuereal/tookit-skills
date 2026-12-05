#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""persist 定位冠军源码时，要把「交付 shim」解到真实实现体。

## 为什么（真臂 attempt-24 恢复事故，2026-12-05 10:20）

arm 里的 `scripts/moe_layer_impl.py` 是**交付入口 shim**（拼 skill/Plugins/...
路径再 exec 真正的 baselines/<tag>.py）。persist 把它当实现写回仓库 →
仓库里加载必失败（FileNotFoundError: <card>/skill/Plugins/...），
且 shim sha ≠ 真实现体 sha（证据链对不上）。

| # | 判据 |
|---|---|
| ① | 源码含 exec_module + "skill" 路径拼接 → 解到 attempt 卡 baselines/<tag>.py |
| ② | 普通实现源码（非 shim）→ 原样返回 |
| ③ | 写回仓库的是真实实现体字节（不是 shim） |
"""
import importlib.util
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PERSIST = REPO / "Plugins/ops/engine/persist.py"
CARD = "zz-shim-card"

SHIM = '''"""交付入口：加载冠军变体。"""
import importlib.util as _ilu
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_B = os.path.join(_ROOT, "skill", "Plugins", "ops", "skills", "%s", "baselines")
if _B not in sys.path:
    sys.path.insert(0, _B)
_spec = _ilu.spec_from_file_location("_m", os.path.join(_B, "impl-x.py"))
_m = _ilu.module_from_spec(_spec)
sys.modules["_m"] = _m
_spec.loader.exec_module(_m)

def moe_layer(*a, **k):
    return _m.moe_layer(*a, **k)
''' % CARD

BODY = '"""impl-x: 真实实现体。"""\n\n\ndef moe_layer(*a, **k):\n    return "body"\n'


def _load():
    spec = importlib.util.spec_from_file_location("_persist_shim_test", str(PERSIST))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


P = _load()


def _mk(tmp_path):
    attempt = tmp_path / "attempt-1"
    repo = tmp_path / "repo"
    ac = attempt / "skill" / "Plugins" / "ops" / "skills" / CARD
    rc = repo / "Plugins" / "ops" / "skills" / CARD
    for c in (ac, rc):
        for rel in ("runs/loop", "baselines", "variants", "knowledge"):
            (c / rel).mkdir(parents=True, exist_ok=True)
        # attempt 卡的 loader 声明 shim 路径（_common-loader 是最高优先级，
        # 复现真臂 attempt-24 的定位路径）
        (c / "_common.py").write_text(
            '"""假 _common。"""\n'
            'from pathlib import Path as _P\n'
            '_root = _P(__file__).resolve().parent\n\n\n'
            'def _load_impl_x():\n'
            '    return _root / "scripts" / "moe_layer_impl.py"\n',
            encoding="utf-8")
        (c / "candidates.yaml").write_text(
            "directions:\n  - id: baseline\n    class: tier\n    level: P0\n"
            "    status: open\n\ncandidates: []\n", encoding="utf-8")
    (attempt / "scripts").mkdir(parents=True, exist_ok=True)
    (attempt / "scripts" / "moe_layer_impl.py").write_text(SHIM, encoding="utf-8")
    (ac / "baselines" / "impl-x.py").write_text(BODY, encoding="utf-8")
    ld = attempt / "skill" / ".artifacts" / "C" / ("%s_attempt-1" % CARD) / "runs" / "loop"
    ld.mkdir(parents=True)
    ctx = {"attempt": attempt, "skill": attempt / "skill", "card_name": CARD,
           "attempt_card": ac, "card_dir": rc, "dry_run": False,
           "repo_root": repo, "persist_ts": "2026-12-05T10:25:00",
           "skipped": [], "warnings": [], "errors": [],
           "artifact_dirs": [ld.parent.parent]}
    return ctx, rc, ac


def test_resolves_shim_to_body(tmp_path):
    ctx, rc, ac = _mk(tmp_path)
    found = P._find_champion_source(ctx, "impl-x")
    assert found is not None
    assert found["path"] == (ac / "baselines" / "impl-x.py"), found
    assert "shim-target" in found["how"], found["how"]


def test_champion_pipeline_copies_body_not_shim(tmp_path):
    ctx, rc, ac = _mk(tmp_path)
    res = P._champion_pipeline(ctx, "impl-x", {"base": "impl-x", "ms": 0.15,
                                               "ts": "2026-12-05T10:25:00"},
                               candidate_purpose="performance")
    assert res.get("status") in ("written", "no-op"), res
    got = (rc / "baselines" / "impl-x.py").read_text(encoding="utf-8")
    assert got == BODY, got[:200]
    assert "交付入口" not in got


if __name__ == "__main__":
    unittest.main()
