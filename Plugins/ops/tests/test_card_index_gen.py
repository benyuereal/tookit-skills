#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`scripts/gen_card_index.py` 的测试：卡内 INDEX.md 从卡数据机械派生。

守三件事：
  ① 数据取自 shapes.yaml / candidates.yaml / roofline.json，**不执行卡代码**；
  ② 每份 ≤20 行（通读 SKILL.md 的替代品，不能自己长成一篇文档）；
  ③ `--check` 在同步时 rc=0，字段一改就 rc≠0 —— 否则「索引过期」会静默。

（注意：`test_card_index.py` 管的是 references/cards.md 的知识卡六段格式，
与这里的卡根目录 INDEX.md 不是同一件东西。）
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "gen_card_index.py"


def _load():
    spec = importlib.util.spec_from_file_location("_gen_card_index_t", str(SCRIPT))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


G = _load()


def _card(tmp_path, name="op-tmp-demo", candidates=None, floor=123.4):
    """最小卡：三个入口文件 + shapes + candidates（+ 可选 roofline）。"""
    card = tmp_path / name
    (card / "bench").mkdir(parents=True)
    (card / "SKILL.md").write_text("# tmp\n", encoding="utf-8")
    (card / "_common.py").write_text("VARIANTS = ()\n", encoding="utf-8")
    (card / "bench" / "ab.py").write_text("# ab\n", encoding="utf-8")
    (card / "shapes.yaml").write_text(
        "tiny:\n  params:\n    M: 8\n    H: 512\n\n"
        "decode-m1:\n  params:\n    M: 1\n    H: 4096\n",
        encoding="utf-8")
    if candidates is not None:
        (card / "candidates.yaml").write_text(candidates, encoding="utf-8")
    if floor is not None:
        (card / "roofline.json").write_text(
            json.dumps({"t_floor_us": floor}), encoding="utf-8")
    return card


def _run(*args):
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), *map(str, args)],
        capture_output=True, text=True, cwd=str(REPO))


def test_generates_index_from_card_files(tmp_path):
    """正向：卡名、形状名、口径、地板全部来自卡里的文件。"""
    card = _card(tmp_path, candidates=(
        "defaults:\n  measure_mode: end_to_end\n"
        "  bench_args:\n  - --shape\n  - tiny\n"))
    r = G.generate_index(card, write=True)
    assert r["changed"] is True
    text = (card / "INDEX.md").read_text(encoding="utf-8")
    assert text.startswith("# op-tmp-demo · 索引（agent 只读这一页）")
    assert "- `_common.py` — 变体注册 + get_runner" in text
    assert "- `bench/ab.py` — 测量适配器" in text
    assert "形状档位（tiny / decode-m1）" in text
    assert "- 口径：`end_to_end`" in text
    assert "- 地板：123.4 µs（来源 floor.py）" in text
    assert "`claim` 五项全过" in text


def test_index_is_at_most_20_lines(tmp_path):
    """≤20 行是硬上限：它是「不用通读 SKILL.md」的替代品。"""
    card = _card(tmp_path, candidates="defaults:\n  rounds: 3\n")
    text = G.build_index(card)
    assert len(text.splitlines()) <= G.MAX_LINES
    # 仓里现有的卡也必须全部满足（防止模板被改胖后只在小样本上过）
    for d in G.card_dirs():
        assert len(G.build_index(d).splitlines()) <= 20, d.name


def test_check_rc_zero_when_in_sync(tmp_path):
    """--check 在同步状态必须 rc=0，且不要求卡在 skills/ 下。"""
    card = _card(tmp_path, candidates=(
        "defaults:\n  measure_mode: event_isolated\n"))
    G.generate_index(card, write=True)
    r = _run("--check", "--card", card)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "全部同步" in r.stdout


def test_check_rc_two_after_field_changes(tmp_path):
    """**反向**：形状档位一改，旧 INDEX.md 就是过期品 —— 必须 rc=2 并给 diff。"""
    card = _card(tmp_path, candidates="defaults:\n  measure_mode: event_isolated\n")
    G.generate_index(card, write=True)
    with (card / "shapes.yaml").open("a", encoding="utf-8") as f:
        f.write("\nprefill-8k:\n  params:\n    M: 8192\n    H: 4096\n")
    r = _run("--check", "--card", card)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "已过期" in r.stdout
    assert "prefill-8k" in r.stdout
    # --write 后回到 rc=0
    assert _run("--write", "--card", card).returncode == 0
    assert _run("--check", "--card", card).returncode == 0


def test_check_flags_over_20_lines(tmp_path):
    """超限本身也算不同步（不能只比内容）。"""
    card = _card(tmp_path, candidates="defaults:\n  rounds: 3\n")
    (card / "INDEX.md").write_text("\n".join("x%d" % i for i in range(21)) + "\n",
                                   encoding="utf-8")
    r = _run("--check", "--card", card)
    assert r.returncode == 2
    assert "上限 20" in r.stdout


def test_bare_list_candidates_and_missing_roofline(tmp_path):
    """兼容裸 list 的 candidates.yaml；无 roofline 时写「未标定」。"""
    card = _card(tmp_path, candidates="- id: ref-heavy\n  status: done\n",
                 floor=None)
    text = G.build_index(card)
    assert "- 口径：`event_isolated`" in text       # 取不到 → 唯一可 claim 的口径
    assert "- 地板：未标定" in text


def test_write_is_idempotent(tmp_path):
    """第二次 --write 不重写（changed=False），避免无意义的 mtime/diff 噪音。"""
    card = _card(tmp_path, candidates="defaults:\n  rounds: 3\n")
    assert G.generate_index(card, write=True)["changed"] is True
    assert G.generate_index(card, write=True)["changed"] is False


def test_bootstrap_hook_writes_index(tmp_path):
    """op_bootstrap 建卡时顺手生成 INDEX.md（新卡不许再靠人补）。"""
    spec = importlib.util.spec_from_file_location(
        "_bootstrap_index_t", str(REPO / "scripts" / "op_bootstrap.py"))
    b = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = b
    spec.loader.exec_module(b)
    card = _card(tmp_path, candidates="defaults:\n  rounds: 3\n")
    first = b.write_card_index(card)
    assert first.get("path") == card / "INDEX.md"
    assert (card / "INDEX.md").is_file()
    assert first["changed"] is True
    assert b.write_card_index(card)["changed"] is False      # 幂等
