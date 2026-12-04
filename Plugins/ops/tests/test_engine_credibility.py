# -*- coding: utf-8 -*-
"""引擎可信性测试：base 必须由引擎定 + 交付物 impl 字段 fail-closed。

两个漏洞都是 2026-12-02 自主优化真跑暴露的
（`updates/handoff/ASSESSMENT-AUTONOMOUS-OPT-2026-12-02.md` §三、§四缺 1/缺 2）：

  ① **假胜利**：`impl-b` 对题面基线 lightop（0.589759 ms）判 `ACCEPTED` −68.12%，
     同一实现对比**当前最强** `impl-a`（0.1824 ms）其实慢 **+2.40%**。
     根因：`loop.py run` 的 base 由 agent 通过 cards 的 `defaults.base` 选，
     挑一个好欺负的基线就能造出「快了 68%」。
  ② **交付物作废**：`write_bench_std` 的 `impl` 字段无校验，塞一段人话也照写 →
     harness 按 `path:entry` 解析 → `impl 文件不存在` → `accuracy.ok=false`，
     整轮交付物被判无效。

验收口径（task-21）：base 默认取 `<卡>/knowledge/best_known.json` 的当前最强；
显式覆盖必须留 `base_provenance`；base≠最强时 `ACCEPTED_*` 降级成
`ACCEPTED_VS_TASK_BASELINE`；`impl` 必须是真实存在的 `path.py:entry`，否则
**不写交付物**。

每个断言旁写「防什么回归」。全部用例**无 GPU**（不起 subprocess、不 import torch）。
"""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
LOOP_PY = ENGINE / "loop.py"

# engine/ 的兄弟模块靠 sys.path 互相 import（-I 模式下脚本目录不在 sys.path）。
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(REPO / "Plugins" / "ops"))
sys.path.insert(0, str(REPO / "scripts"))


def _load(name, path):
    """按路径加载模块（与本仓其他测试同一套写法，--import-mode=importlib 兼容）。"""
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


loop = _load("_cred_loop", LOOP_PY)
# 防回归：测试必须关掉 memory 索引写入，否则临时卡记录会灌进真实
# memory/ledger.jsonl（test_loop.py 实测一次灌了 147 条假记录）。
loop.MEMORY_WRITE = False


# =====================================================================
# 夹具：能定 base / 写交付物的最小卡（不需要 GPU）
# =====================================================================

def _write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _card(tmp_path, *, name="op-cred-fixture", base="lightop-1000-128",
          shapes=("pub-2048",), bench_args=None, common=True):
    """造最小卡：`candidates.yaml`（defaults.base + bench_args）+ 可选 `_common.py`。

    `--shapes` 走卡自己声明的 bench_args —— 引擎只从那里读本轮要测的档位，
    不猜（漏了它 base 就没法按 shape 精确匹配）。
    """
    card = tmp_path / name
    card.mkdir(parents=True, exist_ok=True)
    if bench_args is None:
        bench_args = ["--base", base, "--shapes", ",".join(shapes)]
    lines = ["defaults:", "  base: %s" % base, "  bench_args:"]
    lines += ["  - %s" % json.dumps(str(x)) for x in bench_args]
    lines += [
        "directions:",
        "  - id: baseline",
        "    statement: 夹具方向",
        "    status: open",
        "    refutes: 0",
        "candidates:",
        "  - id: c-impl",
        "    direction: baseline",
        "    status: pending",
        "    priority: 1",
        "    variant: v-impl",
        "refuted: []",
    ]
    _write(card / "candidates.yaml", "\n".join(lines) + "\n")
    if common:
        _write(card / "_common.py",
               'VARIANTS = ("impl-a", "v-impl")\n\n\n'
               "def get_runner(name, **kw):\n"
               "    return lambda *a, **k: None\n")
    return card


def _write_knowledge(card, best):
    """写 `knowledge/best_known.json`（schema=1，与 nextstep.read_knowledge 同契约）。"""
    doc = {
        "schema": 1, "card": card.name,
        "updated": "2026-12-02T09:57:43", "source": "card-authored",
        "note": "知识不是证据（夹具）",
        "best": best,
        "refuted_directions": [],
    }
    return _write(card / "knowledge" / "best_known.json",
                  json.dumps(doc, ensure_ascii=False, indent=2))


def _best(ms=0.1824, variant="impl-a", impl_sha256=None):
    e = {"ms": ms, "variant": variant, "iters": 50,
         "sclk_mhz": 1200, "contention": "clean"}
    if impl_sha256:
        e["impl_sha256"] = impl_sha256
    return e


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _defaults(card):
    return dict(loop.load_candidates(card)["defaults"])


def _ab(ms=0.9, base_ms=1.0, tag="v-impl", shape="pub-2048", iters=50):
    """一份能写出交付物的 ab 结果（50 iters 过下限门）。"""
    return {
        "shape": {"shape": shape, "params": {"M": 2048}},
        "measure_mode": "event_isolated",
        "caliber": {"iters": iters},
        "runs": [{
            "shape": shape, "params": {"M": 2048},
            "base_ms": base_ms, "base_mad": 1e-3,
            "variants": [{"tag": tag, "ms": ms, "mad": 1e-3}],
        }],
    }


# =====================================================================
# 漏洞 1：base 默认取 knowledge 当前最强 / 覆盖留痕 / 降级
# =====================================================================

def test_base_defaults_to_best_known(tmp_path):
    """卡有 `knowledge/best_known.json` 且不指定 base → 用的就是它的当前最强。

    防什么回归（2026-12-02 假胜利的根因）：base 仍是 agent 可改的
    `candidates.yaml defaults.base`（lightop 0.589 ms）—— 一个比当前最强
    impl-a（0.1824 ms）慢 2.4% 的实现会被判 ACCEPTED。
    """
    card = _card(tmp_path)
    _write_knowledge(card, {"pub-2048": _best(0.1824, "impl-a")})
    d = _defaults(card)
    assert loop._baseline_name(d) == "lightop-1000-128", "夹具前提：题面基线不是最强"

    res = loop._resolve_run_base(card, d)
    # 防回归：base 仍是卡里声明的弱基线（agent 可选 → 假胜利）。
    assert res["base"] == "impl-a", "默认 base 没取 knowledge 的当前最强：%r" % res
    assert res["provenance"] == loop.BASE_PROVENANCE_BEST
    assert res["known"]["pub-2048"]["ms"] == 0.1824

    # 只「解析出」不算数：base 必须真的注入 ab.py 的实际调用参数，否则跑的
    # 还是题目基线、而记录写着「对最强」—— 比不修更糟。
    ok, why = loop._apply_base_to_defaults(d, res)
    assert ok, why
    ba = list(d["bench_args"])
    assert ba[ba.index("--base") + 1] == "impl-a", \
        "base 没注入 bench_args（ab.py 仍会跑题目基线）：%r" % ba
    assert d["base"] == "impl-a", "defaults.base 没同步成最强：%r" % d.get("base")


def test_base_override_marks_provenance(tmp_path):
    """显式 `--base-impl` → 记录里必须有 `base_provenance=agent-override`。

    防什么回归：覆盖是允许的（agent 可能想复测题面基线），但**必须留痕** ——
    否则事后读账本无法区分「引擎选的最强」和「agent 自己挑的基线」。
    """
    card = _card(tmp_path)
    _write_knowledge(card, {"pub-2048": _best(0.1824, "impl-a")})
    d = _defaults(card)
    res = loop._resolve_run_base(card, d, explicit="lightop-1000-128")
    loop._apply_base_to_defaults(d, res)

    assert res["base"] == "lightop-1000-128"
    assert res["provenance"] == loop.BASE_PROVENANCE_OVERRIDE
    meta = loop._base_record_fields(res, "pub-2048")
    assert meta["base_provenance"] == "agent-override", \
        "显式覆盖没写 provenance（账本分不清最强/自选）：%r" % meta
    assert meta["base_is_best"] is False, "弱基线被标成了当前最强：%r" % meta
    assert meta["base_known_best"]["variant"] == "impl-a"


def test_decision_downgraded_when_base_not_best(tmp_path):
    """base≠当前最强 → `ACCEPTED_*` 必须降级成 `ACCEPTED_VS_TASK_BASELINE`。

    防什么回归：打赢题目基线就叫 ACCEPTED（假胜利）。降级名必须表达
    「只是相对题目基线赢了」，报告/账本才不会把它读成打赢最强。
    """
    card = _card(tmp_path)
    _write_knowledge(card, {"pub-2048": _best(0.1824, "impl-a")})
    d = _defaults(card)
    res = loop._resolve_run_base(card, d, explicit="lightop-1000-128")
    loop._apply_base_to_defaults(d, res)
    meta = loop._base_record_fields(res, "pub-2048")
    assert meta["base_is_best"] is False

    got = loop._downgrade_decision("ACCEPTED_BITEXACT", meta["base_is_best"])
    assert "VS_TASK_BASELINE" in got, "打赢弱基线的 ACCEPTED 没降级：%r" % got
    assert got == "ACCEPTED_VS_TASK_BASELINE"
    # 负例：降级只针对「赢」。REJECTED / INCONCLUSIVE 的语义不能被改坏。
    assert loop._downgrade_decision("REJECTED_NO_GAIN", False) == "REJECTED_NO_GAIN"
    assert loop._downgrade_decision("INCONCLUSIVE", False) == "INCONCLUSIVE"


def test_decision_normal_when_base_is_best(tmp_path):
    """base=当前最强 → 判定保持正常（不能把正常胜利也降级）。

    防回归：修假胜利时把「真的打赢了最强」也降级 —— 那样引擎永远无法承认进步。
    """
    card = _card(tmp_path)
    _write_knowledge(card, {"pub-2048": _best(0.1824, "impl-a")})
    d = _defaults(card)
    res = loop._resolve_run_base(card, d)
    loop._apply_base_to_defaults(d, res)
    meta = loop._base_record_fields(res, "pub-2048")
    assert meta["base_is_best"] is True, "base=impl-a（knowledge 最强）却没判成最强"

    assert loop._downgrade_decision("ACCEPTED_BITEXACT",
                                    meta["base_is_best"]) == "ACCEPTED_BITEXACT"
    assert loop._downgrade_decision("ACCEPTED_NUMERICS_PENDING_E2E",
                                    meta["base_is_best"]) != "ACCEPTED_VS_TASK_BASELINE"


def test_base_shape_exact_match(tmp_path):
    """knowledge 必须按 shape **精确匹配**：不许拿别的 shape 的最强顶替。

    防什么回归（hygon workload_suite：Shapes are never silently resized）：
    卡里只有 pub-2048 的最强 impl-a，却跑 pub-4096 —— 复用 2048 的 base
    等于拿另一个形状的历史当分母，结论不可比。必须报「该 shape 无已知最强」。
    """
    card = _card(tmp_path, shapes=("pub-4096",))
    _write_knowledge(card, {"pub-2048": _best(0.1824, "impl-a")})
    with pytest.raises(loop.BaseContractError) as ei:
        loop._resolve_run_base(card, _defaults(card))
    msg = str(ei.value)
    assert "pub-4096" in msg, "报错没说清是哪个 shape 对不上：%r" % msg
    assert "没有已知最强" in msg, "报错没有指出「该 shape 无已知最强」：%r" % msg

    # 多档时允许部分档有知识（真卡 pub-2048 有、pub-4096 未测）：用有知识的那档
    # 定 base，但未测档必须**显式**标出来，不许静默复用。
    card2 = _card(tmp_path / "multi", name="op-cred-multi",
                  shapes=("pub-2048", "pub-4096"))
    _write_knowledge(card2, {"pub-2048": _best(0.1824, "impl-a"),
                             "pub-4096": {"ms": None, "variant": None,
                                          "note": "未测"}})
    res = loop._resolve_run_base(card2, _defaults(card2))
    assert res["base"] == "impl-a"
    assert res["unknown_shapes"] == ["pub-4096"]
    assert "没有已知最强" in res["reason"], \
        "未测档没被显式说明（静默复用最强）：%r" % res["reason"]


def test_base_source_hash_recorded(tmp_path):
    """knowledge 记了 `impl_sha256` → base 源码身份要留痕；源码变了要提示重测。

    防什么回归（hygon：setup 时冻结 reference/baseline/benchmark）：
    knowledge 的最好成绩是「哪一版源码」测出来的必须能追溯；实现文件被改过
    还拿旧最好值当比较对象，就是把过期快照当基准。
    """
    card = _card(tmp_path)
    good_sha = _sha(card / "_common.py")
    _write_knowledge(card, {"pub-2048": _best(0.1824, "impl-a", impl_sha256=good_sha)})

    res = loop._resolve_run_base(card, _defaults(card))
    assert res["base_source_sha256"] == good_sha
    assert res["base_source_frozen"] is True, \
        "源码与 knowledge 记录的 impl_sha256 一致却没标冻结：%r" % res

    # 改实现文件（不重测）→ 必须留痕 + 给出 action（remeasure baseline）
    _write(card / "_common.py",
           (card / "_common.py").read_text(encoding="utf-8")
           + "\n\ndef extra_variant(*a, **k):\n    return None\n")
    res2 = loop._resolve_run_base(card, _defaults(card))
    assert res2["base_source_frozen"] is False, \
        "实现文件变了 base 还标「冻结」：%r" % res2
    assert "remeasure baseline" in res2["base_source_why"], \
        "源码变了没给行动指引（应是 remeasure baseline）：%r" % res2


# =====================================================================
# 漏洞 2：write_bench_std 的 impl 字段 fail-closed
# =====================================================================

def _impl_card(tmp_path, *, entry_body="def run(*args, **kwargs):\n    return None\n"):
    """带真实实现文件的最小卡：`scripts/x.py` + `_common.py`。"""
    card = _card(tmp_path)
    _write(card / "scripts" / "x.py", entry_body)
    return card


def test_impl_valid_path_entry_passes(tmp_path):
    """`scripts/x.py` + 真函数名 → 通过，且 `impl_verified` 记录 path/entry/sha256。

    防什么回归：合法交付物被误拦（fail-closed 不能变成 fail-always），以及
    交付物缺「这份 impl 到底是哪一版文件」的追溯信息。
    """
    card = _impl_card(tmp_path)
    out = tmp_path / "results" / "bench_std.json"
    p = loop.write_bench_std(out, card, _ab(), {"v-impl"},
                             impl_str="scripts/x.py:run")
    assert p is not None, "合法 path:entry 被拒写（fail-closed 误伤）"
    doc = json.loads(Path(p).read_text(encoding="utf-8"))

    iv = doc.get("impl_verified") or {}
    assert iv.get("entry") == "run", "impl_verified.entry 不对：%r" % iv
    assert iv.get("sha256") == _sha(card / "scripts" / "x.py"), \
        "impl_verified.sha256 不是被交付文件的哈希：%r" % iv

    # 模拟 opbench harness 的解析路径（split("—") → rsplit(":") → import 入口）：
    # 这条链能走通才说明交付物真的可复测。
    impl = str(doc["impl"]).split("—")[0].strip()
    rel, entry = impl.rsplit(":", 1)
    ipath = rel if os.path.isabs(rel) else os.path.join(str(Path.cwd()), rel)
    assert Path(ipath).is_file(), "交付物 impl 路径从 cwd 解析不到：%r" % impl
    spec = importlib.util.spec_from_file_location("_cred_valid_impl", ipath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(getattr(mod, entry, None)), "impl 入口不可调用：%r" % entry


def test_impl_description_rejected(tmp_path):
    """传"变体 impl-b（描述）"这种人话 → 报错（不是写进去）。

    防什么回归：这正是 2026-12-02 真跑交付物里的 `impl` —— harness 解析
    `path:entry` 得到「impl 文件不存在」，整轮交付物作废。
    """
    card = _impl_card(tmp_path)
    out = tmp_path / "results" / "bench_std.json"
    with pytest.raises(loop.ImplContractError) as ei:
        loop.write_bench_std(out, card, _ab(), {"v-impl"},
                             impl_str="变体 impl-b（描述）")
    assert "impl" in str(ei.value)
    assert not out.exists(), "校验失败却写出了交付物（fail-open）"


def test_impl_missing_file_rejected(tmp_path):
    """路径不存在 → 报错（fail-closed），不写交付物。

    防什么回归：agent 写一个自己以为存在的路径（相对目录写错/文件没交），
    交付物照写 → harness 判「impl 文件不存在」。
    """
    card = _impl_card(tmp_path)
    out = tmp_path / "results" / "bench_std.json"
    with pytest.raises(loop.ImplContractError) as ei:
        loop.write_bench_std(out, card, _ab(), {"v-impl"},
                             impl_str="scripts/nope.py:run")
    assert "不存在" in str(ei.value), "报错没指出文件不存在：%r" % str(ei.value)
    assert not out.exists()


def test_impl_missing_entry_rejected(tmp_path):
    """文件在但函数不存在 → 报错（ast 找不到该顶层函数）。

    防什么回归（2026-12-02 D 臂实测同类）：交付物的入口是文件里不存在的名字，
    复测方 import 时必炸 —— 这正是「交付的 impl 不可复测」。
    """
    card = _impl_card(tmp_path)
    out = tmp_path / "results" / "bench_std.json"
    with pytest.raises(loop.ImplContractError) as ei:
        loop.write_bench_std(out, card, _ab(), {"v-impl"},
                             impl_str="scripts/x.py:ghost_entry")
    assert "入口" in str(ei.value), "报错没指出入口不存在：%r" % str(ei.value)
    assert not out.exists()


def test_deliverable_not_written_on_invalid_impl(tmp_path):
    """校验失败时 `bench_std.json` **不被写出 / 不被覆盖**。

    防什么回归：先写再校验（或校验失败后仍 write_text）—— 磁盘上留下一份
    坏交付物，下游 harness 读到的就是它；旧的合格交付物也不该被坏数据冲掉。
    """
    card = _impl_card(tmp_path)
    out = tmp_path / "results" / "bench_std.json"
    _write(out, json.dumps({"impl": "scripts/x.py:run", "keep": True}))
    before = out.read_text(encoding="utf-8")

    with pytest.raises(loop.ImplContractError):
        loop.write_bench_std(out, card, _ab(), {"v-impl"},
                             impl_str="变体 impl-b（描述）")
    assert out.read_text(encoding="utf-8") == before, \
        "校验失败仍覆盖了已有交付物（坏数据冲掉好数据）"

    never = tmp_path / "results" / "never_written.json"
    with pytest.raises(loop.ImplContractError):
        loop.write_bench_std(never, card, _ab(), {"v-impl"},
                             impl_str="scripts/nope.py:run")
    assert not never.exists(), "校验失败仍创建了交付物文件"


def test_default_impl_is_valid_path_entry(tmp_path):
    """不传 `--impl-str` 时引擎的默认 impl 也必须可解析（不能自己编假路径）。

    防什么回归：原默认值 `%s/bench/ab.py:_measure`（前缀是卡名）从任何地方
    都解析不到 —— 真跑交付物被判「impl 文件不存在」的正是它。默认回落必须是
    卡内真实存在的入口（`_common.py:get_runner`）。
    """
    card = _card(tmp_path)          # 只有 _common.py，没有 scripts/x.py
    out = tmp_path / "results" / "bench_std.json"
    p = loop.write_bench_std(out, card, _ab(), {"v-impl"})
    assert p is not None, "无 --impl-str 时默认 impl 写不出来"
    doc = json.loads(Path(p).read_text(encoding="utf-8"))
    iv = doc.get("impl_verified") or {}
    assert iv.get("entry") == "get_runner", \
        "默认 impl 没落到卡内真实入口：%r" % doc.get("impl")
    assert "_common.py:get_runner" in str(doc.get("impl"))
    assert iv.get("sha256") == _sha(card / "_common.py")
