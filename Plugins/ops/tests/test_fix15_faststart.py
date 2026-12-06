# -*- coding: utf-8 -*-
"""FIX15：首跑时间 424s→≤180s 的**首屏契约护栏**（REPLAY-FIX15 版）。

## 为什么（attempt-67 实测，逐条计时）

首个 `loop.py run` 在 **423.7s** 才发生（39 次工具调用），attempt-65 只要 68.7s。
把 transcript 按「工具类型 + 相邻调用的时间差」归因：

| 块 | 调用数 | 耗时 | 占比 |
|---|---|---|---|
| 猜 e2e 契约（读 `scripts/opcheck.py` 源码 + 反复试跑） | 16 | 257.3s | **60.7%** |
| `loop.py next`（其中一次 40.8s） | 2 | 78.8s | 18.6% |
| 读 `engine/` 源码 | 6 | 27.5s | 6.5% |
| Edit `_common.py` / `contract.yaml` | 4 | 15.1s | 3.6% |
| 读 impl/kernels/ab | 3 | 15.0s | 3.5% |

根因不是 agent 懒：**e2e 门契约（命令模板 / 输出要求 / 失败看哪个 rule_id）根本
不在首屏**，于是它去读 `opcheck.py` 源码 19 次、还去补 `run_isolated` 适配器。
修法是把契约钉进 brief 顶部（`persist/brief.py::_render_faststart`），并把
`brief` 首屏 / `next` / `status` 的人读输出压到可测的行数上限。

## REPLAY-FIX15（2026-12-06）

原 FIX15 分支（`wip/fix15-faststart @109c9b3`）改的是 `engine/loop_views.py`；
新 main（`1af2b9a`）已把该文件并入 `engine/loop.py`。本文件是原
`test_fix15_faststart.py` 的**加载点迁移版**：`loop_views` fixture 改为加载
`engine/loop.py`，断言与契约一字不改（首屏限额、status 段整块删、--json 不变）。

本文件锁四件事（都只用**真实现**，不 mock 契约本身）：

1. brief faststart 块：含 e2e 契约三条 + 「不要读 opcheck 源码」硬约束 + ≤60 行；
2. `_e2e_contract_lines`：能声明/未声明两种卡都给出可直接复制的命令，
   数值判据取自 `contract.yaml` 的 tolerance（不靠读源码反推）；
3. 适配器缺符号时给 `run_isolated` 一步到位模板；齐了就不出现模板；
4. `next` / `status` 人读首屏行数上限常量存在且被真实渲染路径遵守。
"""
import importlib.util
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
SKILLS = REPO / "Plugins" / "ops" / "skills"

MOE_CARD = SKILLS / "op-moe-layer-l1"


# ---------------------------------------------------------------- 加载真实现
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def persist():
    """`engine/persist.py` 门面（faststart 生成器在分包 `persist/brief.py`）。"""
    if str(ENGINE) not in sys.path:
        sys.path.insert(0, str(ENGINE))
    return _load("_fix15_persist", ENGINE / "persist.py")


@pytest.fixture(scope="module")
def brief_mod(persist):
    mod = getattr(persist, "brief", None)
    assert mod is not None, "persist 门面没有 brief 分包"
    assert hasattr(mod, "_render_faststart")
    return mod


@pytest.fixture(scope="module")
def loop_engine():
    """REPLAY-FIX15：`loop_views.py` 已并入 `engine/loop.py` —— 加载点改这里。

    只把模块名换成 `_fix15_loop`（原为 `_fix15_loop_views`），断言目标函数
    （`cmd_next` / `cmd_status` / `_status_trim` / 两个上限常量）走同一实现。
    """
    if str(ENGINE) not in sys.path:
        sys.path.insert(0, str(ENGINE))
    return _load("_fix15_loop", ENGINE / "loop.py")


def _write_card(tmp_path, *, contract_extra="", common_src=None,
                shapes=None):
    """造一张最小卡（只写本组断言用得到的文件）。"""
    card = tmp_path / "op-fix15-demo"
    card.mkdir(parents=True)
    contract = [
        "op: fix15-demo",
        "version: 1",
        "tolerance:",
        "  vs_fp32_ref:",
        "    mode: tolerance",
        "    rtol: 0.02",
        "    max_abs: 0.05",
        "    cosine: 0.999",
        "gates:",
        "  - name: correctness",
        "    template: correctness",
    ]
    if contract_extra:
        contract.append(contract_extra)
    (card / "contract.yaml").write_text("\n".join(contract) + "\n",
                                        encoding="utf-8")
    (card / "shapes.yaml").write_text(
        "pub-2048:\n  params: {M: 2048}\npub-4096:\n  params: {M: 4096}\n",
        encoding="utf-8")
    if common_src is not None:
        (card / "_common.py").write_text(common_src, encoding="utf-8")
    if shapes:
        (card / "shapes.yaml").write_text(shapes, encoding="utf-8")
    return card


# ---------------------------------------------------------------- 1) 行数上限
def test_faststart_line_budget_constant(brief_mod):
    """brief 首屏硬上限必须存在且 ≤60（超 60 行的首屏没人读）。"""
    n = getattr(brief_mod, "_FASTSTART_MAX_LINES")
    assert isinstance(n, int) and n <= 60


def test_faststart_block_never_exceeds_budget(brief_mod, tmp_path):
    """**变异验证**：塞进远超预算的内容后，渲染结果仍 ≤ 上限。"""
    budget = brief_mod._FASTSTART_MAX_LINES
    huge = ["line-%d" % i for i in range(budget * 3)]
    out = brief_mod._trim_to_budget(huge, budget)
    assert len(out) <= budget, len(out)
    # 截断不能静默：要留一行指明去哪看
    assert any("已截断" in ln or "--json" in ln for ln in out), out[-3:]


def test_trim_keeps_short_block_untouched(brief_mod):
    """预算内的块**逐字节不变**（不许「优化」掉已有内容）。"""
    lines = ["## 标题", "", "- a", "- b"]
    assert brief_mod._trim_to_budget(lines, 60) == lines


def test_next_status_screen_caps_exist_and_are_sane(loop_engine):
    """`next` / `status` 首屏上限是**可测常量**，且比现状（47/86 行）小。"""
    nn = getattr(loop_engine, "_NEXT_SCREEN_MAX_LINES")
    sn = getattr(loop_engine, "_STATUS_SCREEN_MAX_LINES")
    assert isinstance(nn, int) and nn <= 35, nn
    assert isinstance(sn, int) and sn <= 60, sn


# ---------------------------------------------------------------- 2) e2e 契约
def test_e2e_contract_block_has_all_three_parts(brief_mod, tmp_path):
    """e2e 契约必须三件事齐全：命令模板 / 输出要求 / 失败看 rule_id。"""
    card = _write_card(tmp_path, common_src="")
    lines = brief_mod._e2e_contract_lines(card)
    text = "\n".join(lines)
    assert "e2e" in text.lower()
    assert "opcheck.py correctness" in text, "命令模板缺（模板来自 contract.gates）"
    assert "rc=0" in text, "缺输出要求（rc=0 才算过）"
    assert "rule_id" in text, "缺「失败看 blocked[] 的 rule_id」"
    assert "不要读" in text and "opcheck" in text, (
        "缺硬约束：e2e 契约看 brief，不要读 scripts/opcheck.py 源码")


def test_e2e_contract_uses_declared_command_when_present(brief_mod, tmp_path):
    """卡已声明 `e2e:` → 直接用声明命令，不再叫 agent 去加一行。"""
    card = _write_card(
        tmp_path,
        contract_extra="e2e: python3 -I scripts/opcheck.py correctness "
                       "--contract \"$OPS_CARD/contract.yaml\"",
        common_src="")
    text = "\n".join(brief_mod._e2e_contract_lines(card))
    assert "已声明" in text
    assert "还没声明" not in text


def test_e2e_contract_shape_list_comes_from_card(brief_mod, tmp_path):
    """命令里的档位必须来自 card 的 shapes.yaml（不许硬编码 pub-2048）。"""
    card = _write_card(tmp_path,
                       shapes="my-shape-a:\n  params: {M: 8}\n",
                       common_src="")
    text = "\n".join(brief_mod._e2e_contract_lines(card))
    assert "my-shape-a" in text
    assert "pub-2048" not in text


def test_e2e_contract_tolerance_comes_from_contract(brief_mod, tmp_path):
    """数值判据（max_abs / cosine）必须取自 contract.yaml，不许写死。"""
    card = _write_card(tmp_path, common_src="")
    text = "\n".join(brief_mod._e2e_contract_lines(card))
    assert "0.05" in text and "0.999" in text


def test_e2e_contract_on_real_moe_card(brief_mod):
    """真卡（op-moe-layer-l1）上也能渲染出契约（不依赖测试夹具）。"""
    text = "\n".join(brief_mod._e2e_contract_lines(MOE_CARD))
    assert "opcheck.py correctness" in text
    assert "pub-2048" in text and "pub-4096" in text


# ---------------------------------------------------------------- 3) 适配器模板
def test_adapter_template_only_when_symbols_missing(brief_mod, tmp_path):
    """缺 `run_isolated` → 给一步到位模板；齐了 → 不出现模板。"""
    missing = _write_card(tmp_path, common_src="VARIANTS = ()\n")
    text = "\n".join(brief_mod._e2e_contract_lines(missing))
    assert "run_isolated" in text
    assert "一步到位补丁" in text

    ok = tmp_path / "ok-card"
    ok.mkdir()
    src = (
        "def build_inputs(params, seed=0, device=None): pass\n"
        "def reference(*inp, params=None, chunk=None): pass\n"
        "def runner_kwargs(params): pass\n"
        "def get_runner(name, **kw): pass\n"
        "def run_isolated(fn, *inp): pass\n"
    )
    (ok / "contract.yaml").write_text("op: x\ngates: []\n", encoding="utf-8")
    (ok / "_common.py").write_text(src, encoding="utf-8")
    text_ok = "\n".join(brief_mod._e2e_contract_lines(ok))
    assert "一步到位补丁" not in text_ok


# ---------------------------------------------------------------- 4) 端到端渲染
@pytest.mark.skipif(not MOE_CARD.is_dir(), reason="缺 moe 真卡")
def test_faststart_block_on_real_card_under_budget(brief_mod):
    """真卡渲染：e2e 契约在块内、块 ≤ 上限、且首屏第一段就是它。"""
    block = brief_mod._render_faststart(
        {"card_dir": str(MOE_CARD), "repo_root": str(REPO), "warnings": []})
    lines = block.splitlines()
    assert len(lines) <= brief_mod._FASTSTART_MAX_LINES, len(lines)
    assert "e2e 门契约" in block
    assert "不要读 `scripts/opcheck.py` 源码" in block
    # 契约必须在「任务类型」之前（先给契约，再给判定）
    assert block.index("e2e 门契约") < block.index("任务类型")


def test_inject_faststart_puts_block_at_top(tmp_path, brief_mod):
    """注入位置：紧跟一级标题、在人工区之前（人工区 sha256 不受影响）。"""
    text = ("# 卡简报\n\n## 人工区\n\n- 别动我\n\n<!-- auto:begin faststart -->\n"
            "旧块\n<!-- auto:end faststart -->\n")
    out = brief_mod._inject_faststart(text, "## 新块\n\n- x\n")
    assert out.startswith("# 卡简报\n")
    assert "## 新块" in out and "旧块" not in out
    assert "- 别动我" in out
    # 幂等：同输入两次结果相同
    assert brief_mod._inject_faststart(out, "## 新块\n\n- x\n") == out


# ------------------------------------------------------- 5) 首屏上限真被遵守
def test_status_trim_never_exceeds_budget(loop_engine):
    """`_status_trim`：任意长输入都收敛到 ≤ 预算（段整块删，不留孤立段头）。"""
    lines = ["卡片      x", "下一步    y"]
    for i in range(40):
        lines += ["caveat 重复 %d" % i]
    lines += ["候选      待做 1"]
    out = loop_engine._status_trim(lines, 10)
    assert len(out) <= 10, len(out)
    assert "卡片      x" in out, "核心段被误删：%r" % out
    assert "下一步    y" in out


def test_status_trim_drops_low_density_sections_first(loop_engine):
    """先删明细段（caveat/可用工具），核心段（下一步/命令）必须留着。"""
    lines = ["卡片      c", "下一步    n", "命令      cmd"]
    for i in range(30):
        lines += ["可用工具（状态）", "  · tool-%d  desc  cmd" % i]
    lines += ["caveat  别做 %d" % i for i in range(20)]
    out = loop_engine._status_trim(lines, 20)
    assert len(out) <= 20
    for must in ("卡片", "下一步", "命令"):
        assert any(ln.startswith(must) for ln in out), (must, out)


def test_status_trim_noop_when_within_budget(loop_engine):
    lines = ["a", "b", "c"]
    assert loop_engine._status_trim(lines, 10) == lines


def test_status_json_path_bypasses_trim(loop_engine, monkeypatch, capsys,
                                        tmp_path):
    """`--json` 必须**绕过** trim（JSON 契约不许被截断）。"""
    seen = {}

    def _fake_impl(a):
        seen["json_out"] = a.json_out
        print('{"ok": true, "sentinel": "%s"}' % ("长" * 200))
        return 0

    monkeypatch.setattr(loop_engine, "_cmd_status_impl", _fake_impl)
    rc = loop_engine.cmd_status(
        __import__("types").SimpleNamespace(card=tmp_path, json_out=True))
    out = capsys.readouterr().out
    assert rc == 0
    assert seen.get("json_out") is True
    assert '"sentinel"' in out and out.count("长") == 200


def test_cmd_next_human_output_respects_cap(loop_engine, monkeypatch, capsys,
                                            tmp_path):
    """走**真实** `cmd_next` 人读路径：输出行数 ≤ 上限，且明细指向 --json。"""
    plan = {
        "card": "x", "action": "implement", "task_type": "implement",
        "reason": "必须换 HIP（硬标准）", "why": "必须换 HIP（硬标准）",
        "cmd": "python3 -I loop.py -C card run impl-hip",
        "blocked_by": [], "detail": {"tag": "impl-hip"},
        "blocked": [{"rule_id": "gate.language",
                     "threshold": "要求语言 hip",
                     "current": "队列里没有 language:hip",
                     "how_to_satisfy": "补实现并声明 language: hip",
                     "retry_hint": "重跑 next"}],
    }

    class _FakeNS:
        def plan_next(self, _card):
            return dict(plan)

        def render(self, p):
            # 模拟「很长的正文」：证明上限由 cmd_next 兜底，不靠 render 自律
            return "下一步：实现变体\n\n为什么：" + ("长" * 400) + "\n" * 30

    monkeypatch.setattr(loop_engine, "_nextstep", lambda: _FakeNS())
    monkeypatch.setattr(loop_engine, "_gpu_blockers", lambda *a: [])
    monkeypatch.setattr(loop_engine, "_budget_line", lambda: "")
    rc = loop_engine.cmd_next(
        __import__("types").SimpleNamespace(card=tmp_path, json_out=False))
    out = capsys.readouterr().out
    assert len(out.splitlines()) <= loop_engine._NEXT_SCREEN_MAX_LINES, out
    assert rc in (0, 1)
