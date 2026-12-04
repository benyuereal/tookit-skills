# -*- coding: utf-8 -*-
"""「缺数据即阻断」的回归用例（2026-12-04 业主指令）。

业主：「不要强依赖卡里面的测试的性能数据。没有性能数据我们可以测试一下，
千万不要让我们流程走不动。比如说 pmc、isa 等数据，可以被测量出来的，
都不要被强依赖，没有就测量。」

本文件钉住四条**「本来能测却没测」**的修复：

  ① `card.read_yaml`：YAML 语法错误**不该**让整条链崩
     —— 契约写的是「解析失败返回 default」，但 `yaml.YAMLError` 不是
     `ValueError` 的子类，所以原来直接穿透（op-mqa-logits 实测崩 explore/next）。
  ② `nextstep._first_shape`：不能挑 CI 自检档 `tiny`（注释写着「不用于性能结论」）
     —— 拿它推 roofline 会用错的分母（w8a8 tiny I=1024 vs 真档 14336）。
  ③ `nextstep.analyze_cmd`：缺 `roofline_inputs.json` 不再给**空命令**
     —— 结构性字段卡里本来就写着，改推「先推导/写 inputs，再跑 derive」。
  ④ `propose.propose`：floor.py 的 `gate=structural` 不再出 0 条
     —— floor.py 自己的建议就是「做结构变换」，surfaces 白名单里也有这些方向。
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins/ops/engine"
ROOFLINE_INPUTS = REPO / "scripts" / "roofline_inputs.py"


def _load(name, path):
    key = "_test_missing_%s" % name
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def card():
    return _load("card", ENGINE / "card.py")


@pytest.fixture(scope="module")
def nextstep():
    return _load("nextstep", ENGINE / "nextstep.py")


@pytest.fixture(scope="module")
def propose():
    return _load("propose", ENGINE / "propose.py")


# ① read_yaml 容错 ────────────────────────────────────────────────────

_BAD_YAML = """\
a: 1
layout_constraints:
  - **H=32, D=128 是固定配置**，不是可调参数
  - 第二行
"""


def test_read_yaml_tolerates_syntax_error(card, tmp_path):
    """坏 YAML 不许抛 —— 契约是「解析失败返回 default」。"""
    p = tmp_path / "bad.yaml"
    p.write_text(_BAD_YAML, encoding="utf-8")
    d = card.read_yaml(p, {})
    # 能救回 a:1（opverify 按行解析），救不回 / 救不全也都必须是 dict，不抛异常
    assert isinstance(d, dict)
    assert d.get("a") in (1, "1") or d == {}


def test_read_yaml_tolerates_bad_contract(card, tmp_path):
    """一份坏 contract.yaml 不许让 read_yaml 抛 ScannerError。"""
    p = tmp_path / "contract.yaml"
    p.write_text(_BAD_YAML, encoding="utf-8")
    # 目标：不抛；返回 dict（可能是容错救回的内容或空）
    assert isinstance(card.read_yaml(p, {}), dict)


def test_mqa_logits_contract_loads(card):
    """op-mqa-logits 的 contract.yaml 有一行 `- **…**` 散文；它必须能读出来。

    回归：这条让 explore/next 两条主流程都 ScannerError 崩掉。
    """
    p = REPO / "Plugins/ops/skills/op-mqa-logits/contract.yaml"
    if not p.is_file():
        pytest.skip("没有 op-mqa-logits 卡")
    d = card.load_contract(p.parent) or {}
    assert d.get("op") == "mqa-logits", d.get("op")


# ② _first_shape 不挑 CI 自检档 ───────────────────────────────────────

def test_first_shape_skips_tiny(nextstep, tmp_path):
    card_dir = tmp_path / "op-x"
    card_dir.mkdir()
    (card_dir / "shapes.yaml").write_text(
        "tiny:\n  params:\n    M: 2\ndecode-m1:\n  params:\n    M: 1\n",
        encoding="utf-8")
    assert nextstep._first_shape(card_dir) == "decode-m1"


def test_first_shape_real_card(nextstep):
    c = REPO / "Plugins/ops/skills/op-moe-w8a8"
    if not (c / "shapes.yaml").is_file():
        pytest.skip("没有 op-moe-w8a8 卡")
    assert nextstep._first_shape(c) == "decode-m1"


# ③ analyze_cmd 不再给空命令 ──────────────────────────────────────────

def test_analyze_cmd_derives_inputs_instead_of_empty(nextstep):
    """缺 roofline_inputs.json 的卡 → 命令必须包含「推导 inputs」这一步。"""
    c = REPO / "Plugins/ops/skills/op-moe-w8a8"
    if not (c / "shapes.yaml").is_file() or (c / "roofline_inputs.json").is_file():
        pytest.skip("跳过：卡不存在 / 已有 roofline_inputs.json")
    cmd = nextstep.analyze_cmd(c)
    assert cmd, "缺 roofline_inputs.json 时不许再返回空命令"
    assert "roofline_inputs.py" in cmd and "--write" in cmd
    assert "derive.py" in cmd


# ④ propose: gate=structural 要出题 ──────────────────────────────────

class _Sig(dict):
    """最小信号 dict（propose 用 sig.get 读，dict 就够）。"""


def test_propose_structural_produces_candidates(propose):
    sig = _Sig({
        "card": "op-x", "shape": "s0",
        "floor_src": "floor.py", "roof": None,
        "gate": "structural", "remaining": 0.20,
        "efficiency": 0.80, "bound": "memory",
        "achieved_us": 100.0, "ceiling_us": 80.0,
        "floor_advice": "做结构变换（fusion / split / layout）",
        "surfaces": ["fusion-boundary", "layout-pack", "split-k", "slc-policy"],
        "budget": {},
    })
    props, skipped = propose.propose(sig)
    assert props, skipped
    assert all(p["status"] == "proposed" for p in props)
    dirs = {p["direction"] for p in props}
    assert dirs & {"fusion-boundary", "layout-pack", "split-k"}, dirs


def test_propose_at_floor_still_stops(propose):
    """at_floor 仍然要停 —— 修 structural 不能顺手把 at_floor 也放开。"""
    sig = _Sig({
        "card": "op-x", "shape": "s0", "floor_src": "floor.py", "roof": None,
        "gate": "at_floor", "remaining": 0.01, "efficiency": 0.99,
        "bound": "memory", "surfaces": ["occupancy", "fusion-boundary"],
        "budget": {},
    })
    props, skipped = propose.propose(sig)
    assert props == []
    assert any("at_floor" in s for s in skipped), skipped


# roofline_inputs.py 生成器 ───────────────────────────────────────────

def _gen():
    return _load("roofline_inputs", ROOFLINE_INPUTS)


def test_roofline_inputs_picks_real_shape(tmp_path):
    """生成器只能挑非 CI 档位（tiny 是自检档，分母会错）。"""
    card_dir = tmp_path / "op-moe-x"
    card_dir.mkdir()
    (card_dir / "shapes.yaml").write_text(
        "tiny:\n  params:\n    M: 2\n    H: 512\n    I: 1024\n    E: 8\n    K: 2\n"
        "decode-m32:\n  params:\n    M: 32\n    H: 4096\n    I: 14336\n    E: 128\n"
        "    K: 8\n", encoding="utf-8")
    doc, notes = _gen().build(card_dir)
    assert doc is not None
    assert doc["kwargs"]["I"] == 14336, doc["kwargs"]
    assert "tiny" not in (doc.get("shapes") or {})


def test_roofline_inputs_null_for_measured_fields(tmp_path):
    """实测类字段必须写 null（未知，不是 0）——derive 要求的口径。"""
    card_dir = tmp_path / "op-moe-x"
    card_dir.mkdir()
    (card_dir / "shapes.yaml").write_text(
        "decode-m1:\n  params:\n    M: 1\n    H: 4096\n    I: 14336\n    E: 128\n"
        "    K: 8\n", encoding="utf-8")
    (card_dir / "baselines").mkdir()
    (card_dir / "baselines" / "impl.py").write_text(
        "CFG = dict(g1=dict(BM=128, BN=128, BK=64, num_warps=8, num_stages=2))\n",
        encoding="utf-8")
    doc, _ = _gen().build(card_dir)
    kw = doc["kwargs"]
    # null ≠ 0：缺失写成 None，模型据此判 unknown / withheld，而不是「测得 0」
    assert kw["measured_us"] is None
    assert kw["achievable_tf"] is None
