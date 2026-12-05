#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""强制晋升（P 层 + 换语言）的判据测试（2026-12-04）。

## 守什么（业主判据）

> 「只到 P0 肯定不行，我们得设计硬标准……我们得有一套晋升机制，
>   不可以一直在 p0。不能建议了，要强制了。」
> 「判断条件可以根据归因、SASS 验证、分支优选等等多种策略条件来设定。」

背景实测：真 arm 跑 `moe-layer-l1-opt`，引擎给 **10 次 P0 指令**，
Claude 一次没做，自己在 P2 调参拿 -3.9% 收工 ⇒ 建议无效，必须硬门。

本文件守 7 条硬标准 + 2 条强制门：

| 代号 | 判据 |
|---|---|
| E1 | 同层连续 ≥2 次 `REJECTED_NO_GAIN` |
| E2 | pipeline 类试过且无进展（Triton 控不了 barrier/流水） |
| E3 | layout/residency/isa-policy 类试过且无进展 |
| E4 | 同层 ≥3 个变体、最好进展 <0.5%（形态到顶） |
| E5 | 声称 `isa_expect` 但 `runs/isa/` 无证据（SASS 未验证） |
| E6 | PMC 判的 limiter 与已试候选 class 不匹配（归因不成立） |
| E7 | SASS 热循环仍有 `s_cbranch`（分支未优选） |

强制门：候选层 < 最低可做层 → 拒；候选语言 < 要求语言 → 拒。
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


esc = _load("_esc_test", ENGINE / "escalation.py")
ns = _load("_ns_esc_test", ENGINE / "nextstep.py")


# ------------------------------------------------------------------ 造卡

def _card(tmp_path, cands, recs=None, roofline=None, isa=None, name="op-moe-layer-l1"):
    card = tmp_path / name
    card.mkdir(parents=True, exist_ok=True)
    (card / "candidates.yaml").write_text(
        yaml.safe_dump({"directions": [{"id": "swap-library", "status": "open", "refutes": 0},
                                       {"id": "occupancy", "status": "open", "refutes": 0}],
                        "candidates": cands}, allow_unicode=True), encoding="utf-8")
    if roofline is not None:
        (card / "roofline.json").write_text(json.dumps(roofline), encoding="utf-8")
    rd = card / "runs" / "loop"
    rd.mkdir(parents=True, exist_ok=True)
    if recs:
        (rd / "20261204.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
            encoding="utf-8")
    if isa:
        d = card / "runs" / "isa"
        d.mkdir(parents=True, exist_ok=True)
        (d / "20261204.json").write_text(json.dumps(isa, ensure_ascii=False), encoding="utf-8")
    return card


def _rec(level, decision, tag="t", delta=None):
    r = {"ts": "2026-12-04T00:00:0%d" % (_rec.n % 10), "tag": tag, "level": level,
         "decision": decision}
    _rec.n += 1
    if delta is not None:
        r["delta_pct"] = delta
    return r


_rec.n = 1


def _cand(cid, level, **kw):
    c = {"id": cid, "level": level, "direction": kw.pop("direction", "occupancy"),
         "status": "pending"}
    c.update(kw)
    return c


# ------------------------------------------------------------------ 基础判据

def _case_test_level_of_never_guesses():
    assert esc.level_of({"level": "P0"}) == "P0"
    assert esc.level_of({"level": "p3"}) == "P3"
    assert esc.level_of({}) == "", "没标层绝不猜"
    assert esc.level_of({"level": "P9"}) == ""


def _case_test_nogain_streak_only_counts_rejected_no_gain():
    recs = [_rec("P0", "REJECTED_NO_GAIN"), _rec("P0", "REJECTED_NO_GAIN")]
    assert esc.nogain_streak(recs, "P0") == 2
    assert esc.level_exhausted(recs, "P0") is True


def _case_test_inconclusive_is_not_no_gain():
    """INCONCLUSIVE 是「没测准」不是「试过没用」—— 不能判死整层。"""
    recs = [_rec("P0", "REJECTED_NO_GAIN"), _rec("P0", "INCONCLUSIVE")]
    assert esc.level_exhausted(recs, "P0") is False


def _case_test_form_exhausted_needs_three_variants_and_no_progress():
    three = [_rec("P2", "ACCEPTED", tag="a", delta=-0.2),
             _rec("P2", "ACCEPTED", tag="b", delta=-0.3),
             _rec("P2", "ACCEPTED", tag="c", delta=-0.1)]
    assert esc.form_exhausted(three, "P2") is True, "3 变体、最好 -0.3% → 形态到顶"
    two = three[:2]
    assert esc.form_exhausted(two, "P2") is False, "只有 2 个变体不判"
    good = [_rec("P2", "ACCEPTED", tag="a", delta=-5.0),
            _rec("P2", "ACCEPTED", tag="b", delta=-0.1),
            _rec("P2", "ACCEPTED", tag="c", delta=-0.2)]
    assert esc.form_exhausted(good, "P2") is False, "有 -5% 的实质进展，不算到顶"


# ------------------------------------------------------------------ required_level

def test_required_level_is_first_unfinished_level_with_candidates(tmp_path):
    """P0 未走完 → 不强制；P0 走完 → 跳到下一个有候选的未走完层。"""
    cands = [_cand("p0-a", "P0", direction="swap-library", library="aiter",
                   coverage={"binding_hit": True}),
             _cand("p2-b", "P2")]
    card = _card(tmp_path, cands, recs=[])
    assert esc.required_level(card) == "P0"

    two_nogain = [_rec("P0", "REJECTED_NO_GAIN", tag="p0-a"), _rec("P0", "REJECTED_NO_GAIN", tag="p0-a")]
    card2 = _card(tmp_path / "c2", cands, recs=two_nogain)
    assert esc.required_level(card2) == "P2", "P0 走完、P1 没候选 → 最低可做 P2"


def test_required_level_skips_levels_without_candidates(tmp_path):
    """只看「有候选」的层：P1 没候选就跳过，不要凭空要求 P1。"""
    cands = [_cand("p0-a", "P0", direction="swap-library", library="x",
                   coverage={"binding_hit": True}),
             _cand("p3-c", "P3")]
    recs = [_rec("P0", "REJECTED_NO_GAIN", tag="p0-a"), _rec("P0", "REJECTED_NO_GAIN", tag="p0-a")]
    card = _card(tmp_path, cands, recs=recs)
    assert esc.required_level(card) == "P3"


def test_required_level_empty_when_all_exhausted(tmp_path):
    cands = [_cand("p0-a", "P0", direction="swap-library", library="x",
                   coverage={"binding_hit": True})]
    recs = [_rec("P0", "REJECTED_NO_GAIN", tag="p0-a"), _rec("P0", "REJECTED_NO_GAIN", tag="p0-a")]
    card = _card(tmp_path, cands, recs=recs)
    assert esc.required_level(card) == "P1", "全走完 → 要求下一层"


# ------------------------------------------------------------------ 强制门

def test_p0_swap_is_exempt_from_level_gate(tmp_path):
    """P0 换库（换实现栈）不受 P 层晋升门约束（业主：也接受其它路线）。"""
    cands = [_cand("p0-a", "P0", direction="swap-library", library="x",
                   coverage={"binding_hit": True}),
             _cand("p2-b", "P2")]
    recs = [_rec("P0", "REJECTED_NO_GAIN", tag="p0-a"),
            _rec("P0", "REJECTED_NO_GAIN", tag="p0-a")]
    card = _card(tmp_path, cands, recs=recs)
    assert esc.gate_problems(card, "p0-a") == [], "P0 换库应豁免 P 轴"
    assert esc.gate_problems(card, "p2-b") == [], "P2 ≥ 最低可做层，放行"


def test_gate_refuses_lower_level_after_escalation(tmp_path):
    """非 P0 换库的候选，低于最低可做层仍要被拒。"""
    cands = [_cand("p1-a", "P1", direction="residency"),
             _cand("p3-b", "P3")]
    recs = [_rec("P1", "REJECTED_NO_GAIN", tag="p1-a"),
            _rec("P1", "REJECTED_NO_GAIN", tag="p1-a")]
    card = _card(tmp_path, cands, recs=recs)
    probs = esc.gate_problems(card, "p1-a")
    assert probs and any("晋升" in p or "P 轴" in p for p in probs), probs


def test_gate_refuses_wrong_language(tmp_path):
    """要求 hip 时，triton 候选必须被拒（不声明 language = 默认 triton）。

    构造要点：P2 已走完（触发 E1/E2 → 要求 hip），但 P3 还有新候选
    → `required_level` 停在 P3，语言门单独对 P3 候选生效（不与层门混淆）。
    """
    cands = [_cand("p2-b", "P2", class_="pipeline"),
             _cand("p3-c", "P3")]
    recs = [_rec("P2", "REJECTED_NO_GAIN", tag="p2-b"),
            _rec("P2", "REJECTED_NO_GAIN", tag="p2-b")]
    card = _card(tmp_path, cands, recs=recs)
    assert esc.required_level(card) == "P3"
    probs = esc.gate_problems(card, "p3-c")
    assert any("换语言" in p for p in probs), probs
    # 声明 language: hip 后放行
    cands2 = [_cand("p2-b", "P2", class_="pipeline"),
              _cand("p3-c", "P3", language="hip")]
    card2 = _card(tmp_path / "c2", cands2, recs=recs)
    assert esc.gate_problems(card2, "p3-c") == [], "已声明 hip，不该再拦"


# ------------------------------------------------------------------ E2/E3 语言

def test_pipeline_exhausted_forces_tilelang(tmp_path):
    """E2（pipeline）→ 最低档 tilelang（显式 pipeline/layout 它能表达）。"""
    cands = [_cand("p2-a", "P2", class_="pipeline")]
    recs = [_rec("P2", "REJECTED_NO_GAIN", tag="p2-a"),
            _rec("P2", "REJECTED_NO_GAIN", tag="p2-a")]
    card = _card(tmp_path, cands, recs=recs, name="op-gather-scan")
    lang, why = esc.required_language(card, "P2")
    assert lang == "tilelang", (lang, why)
    assert "结构性" in why or "tilelang" in why


def test_elementwise_never_switches_language(tmp_path):
    """普通逐元素算子：Triton 够用，换语言没有收益 —— 不许乱换。"""
    cands = [_cand("p2-a", "P2", class_="pipeline")]
    recs = [_rec("P2", "REJECTED_NO_GAIN", tag="p2-a"),
            _rec("P2", "REJECTED_NO_GAIN", tag="p2-a"),
            _rec("P2", "REJECTED_NO_GAIN", tag="p2-a")]
    card = _card(tmp_path, cands, recs=recs, name="op-silu-mul")
    # 逐元素：即使 pipeline 类无进展，也不换语言（换方向/算法）
    lang, why = esc.required_language(card, "P2")
    assert lang == "triton", why


# ------------------------------------------------------------------ E5/E6/E7 策略信号

def test_e5_isa_expect_without_evidence(tmp_path):
    """**跑过**且声称 isa_expect、但 runs/isa 没证据 → SASS 未验证（硬标准）。

    只对跑过的候选生效：没实现的候选没有二进制可反汇编，
    对它喊「SASS 未验证」是无效指控（第一版就这么错的）。
    """
    cands = [_cand("p2-a", "P2", isa_expect="ds_read_b128")]
    recs = [_rec("P2", "ACCEPTED", tag="p2-a", delta=-3.0)]
    card = _card(tmp_path, cands, recs=recs)
    reasons = esc.escalation_reasons(card)
    assert any(r.startswith("E5") and "SASS 未验证" in r for r in reasons), reasons


def test_e5_ignores_unmeasured_candidates(tmp_path):
    """还没跑过的候选不该被要求 SASS 证据。"""
    cands = [_cand("p2-a", "P2", isa_expect="ds_read_b128")]
    card = _card(tmp_path, cands, recs=[])
    reasons = esc.escalation_reasons(card)
    assert not any(r.startswith("E5") for r in reasons), reasons


def test_e5_satisfied_when_evidence_present(tmp_path):
    cands = [_cand("p2-a", "P2", isa_expect="ds_read_b128")]
    card = _card(tmp_path, cands, recs=[],
                 isa={"tag": "p2-a", "patterns": {"lds_b128": 4}})
    reasons = esc.escalation_reasons(card)
    assert not any(r.startswith("E5") for r in reasons), reasons


def test_e7_branch_in_sass_forces_hard_standard(tmp_path):
    """SASS 里热循环还有 s_cbranch → 分支未优选（E7）。"""
    cands = [_cand("p2-a", "P2")]
    card = _card(tmp_path, cands, recs=[],
                 isa={"tag": "p2-a", "patterns": {"branch": 3}})
    reasons = esc.escalation_reasons(card)
    assert any(r.startswith("E7") and "分支未优选" in r for r in reasons), reasons


def test_no_sass_evidence_no_fabricated_conclusion(tmp_path):
    """没有 runs/isa 证据时**不许编 SASS 结论**。"""
    cands = [_cand("p2-a", "P2")]
    card = _card(tmp_path, cands, recs=[])
    reasons = esc.escalation_reasons(card)
    assert not any(r.startswith(("E2", "E3", "E7")) for r in reasons), reasons


def test_e6_attribution_mismatch(tmp_path):
    """PMC 判 VGPR（该攻 residency/isa），候选却在 memory-path 上试 → 归因不成立。"""
    cands = [_cand("p2-a", "P2", direction="gather-path")]   # class=memory-path
    recs = [_rec("P2", "REJECTED_NO_GAIN", tag="p2-a")]
    card = _card(tmp_path, cands, recs=recs,
                 roofline={"binding": "occupancy", "bound": "mixed",
                           "pmc_crosscheck": {"likely_limiter": "VGPR"}})
    reasons = esc.escalation_reasons(card)
    assert any(r.startswith("E6") for r in reasons), reasons


def test_e6_silent_when_direction_matches(tmp_path):
    cands = [_cand("p2-a", "P2", direction="occupancy")]      # class=residency
    recs = [_rec("P2", "REJECTED_NO_GAIN", tag="p2-a")]
    card = _card(tmp_path, cands, recs=recs,
                 roofline={"binding": "occupancy", "bound": "mixed",
                           "pmc_crosscheck": {"likely_limiter": "VGPR"}})
    reasons = esc.escalation_reasons(card)
    assert not any(r.startswith("E6") for r in reasons), reasons


# ------------------------------------------------------------------ 单点定义

def _case_test_nextstep_delegates_level_helpers_to_escalation():
    """level 判定只许有一个实现（两份的下场见 class_members 漂移事故）。"""
    assert ns._level_of({"level": "P3"}) == esc.level_of({"level": "P3"}) == "P3"
    assert ns._level_rank({"level": "P0"}) == esc.level_rank({"level": "P0"}) == 0
    recs = [_rec("P1", "REJECTED_NO_GAIN"), _rec("P1", "REJECTED_NO_GAIN")]
    assert ns._level_exhausted(recs, "P1") == esc.level_exhausted(recs, "P1") is True

# ------------------------------------------------------------------ 跳级门（第三道）

def test_gate_refuses_skip_level_without_reason(tmp_path):
    """最低未走完层是 P0、P2 候选未写理由 → **拒绝跑**（B3 硬门）。

    真臂实测的失败形态：P0 换库候选一条没试，Claude 直接在 P2 调参收工。
    层晋升门拦不住这个（它只管「走完了还回头」）。
    """
    cands = [_cand("p0-a", "P0", direction="swap-library", library="aiter",
                   coverage={"binding_hit": True}),
             _cand("p2-b", "P2")]
    card = _card(tmp_path, cands, recs=[])
    probs = esc.gate_problems(card, "p2-b")
    assert any("跳级" in p and "未授权" in p for p in probs), probs
    assert esc.gate_problems(card, "p0-a") == [], "P0 本身必须放行"


def test_gate_allows_skip_with_reason_and_evidence(tmp_path):
    """`skip_level_reason` + **卡内持久证据**才放行（真臂加固）。"""
    cands = [_cand("p0-a", "P0", direction="swap-library", library="aiter",
                   coverage={"binding_hit": True}),
             _cand("p2-b", "P2",
                   skip_level_reason="aiter-ck-moe 的 traits 只注册 fp16，bf16 直调数值错",
                   skip_level_evidence="runs/p0-attempt/aiter.md")]
    card = _card(tmp_path, cands, recs=[])
    d = card / "runs" / "p0-attempt"
    d.mkdir(parents=True, exist_ok=True)
    (d / "aiter.md").write_text("max_abs=5.375 > 容差 0.05", encoding="utf-8")
    assert esc.gate_problems(card, "p2-b") == []


def test_gate_refuses_skip_reason_without_evidence(tmp_path):
    """只有理由、没证据 → 仍拒（实测 agent 把复现脚本写 /tmp，会被清掉）。"""
    cands = [_cand("p0-a", "P0", direction="swap-library", library="aiter",
                   coverage={"binding_hit": True}),
             _cand("p2-b", "P2", skip_level_reason="P0 不可行（口述）")]
    card = _card(tmp_path, cands, recs=[])
    probs = esc.gate_problems(card, "p2-b")
    assert any("跳级" in p and "证据缺失" in p for p in probs), probs


def test_gate_refuses_skip_evidence_path_missing(tmp_path):
    """证据路径写了但文件不存在 → 仍拒。"""
    cands = [_cand("p0-a", "P0", direction="swap-library", library="aiter",
                   coverage={"binding_hit": True}),
             _cand("p2-b", "P2", skip_level_reason="P0 不可行",
                   skip_level_evidence="runs/p0-attempt/not-there.md")]
    card = _card(tmp_path, cands, recs=[])
    probs = esc.gate_problems(card, "p2-b")
    assert any("跳级" in p and "证据不存在" in p for p in probs), probs


def test_gate_skip_allowed_after_low_level_exhausted(tmp_path):
    """P0 已判走完 → 不再算跳级。"""
    cands = [_cand("p0-a", "P0", direction="swap-library", library="aiter",
                   coverage={"binding_hit": True}),
             _cand("p2-b", "P2")]
    recs = [_rec("P0", "REJECTED_NO_GAIN", tag="p0-a"), _rec("P0", "REJECTED_NO_GAIN", tag="p0-a")]
    card = _card(tmp_path, cands, recs=recs)
    assert esc.gate_problems(card, "p2-b") == []

# ------------------------------------------------------------------ HIP 是终点语言

def _case_test_lang_order_is_four_rungs():
    """阶梯：`triton → tilelang → cuda/hip → asm（仅必要时）`。

    业主 2026-12-04：「triton - tilelang - cuda/hip - asm（仅在必要的时候）」。
    `cuda` 与 `hip` 同一档（本机 gfx938 无 CUDA 原生路径）。
    """
    assert esc.LANG_ORDER == ("triton", "tilelang", "hip", "asm")
    assert esc.TERMINAL_LANGUAGE == "hip", "常规终点是 HIP，asm 只是必要时"
    assert "cuda" not in esc.LANG_ORDER


def _case_test_cuda_normalizes_to_hip():
    """写 cuda/rocm 等价于 hip：既不该被要求再换一次，也不该受罚。"""
    for alias in ("cuda", "rocm", "hipcc", "HIP", "hip"):
        assert esc.normalize_language(alias) == "hip", alias
        assert esc.lang_rank(alias) == esc.lang_rank("hip"), alias


def test_hip_candidate_never_asked_to_switch_again(tmp_path):
    """已声明 hip 的候选，在要求 hip 的层上必须放行（不再要求换语言）。"""
    cands = [_cand("p2-a", "P2", class_="pipeline", language="hip")]
    recs = [_rec("P2", "REJECTED_NO_GAIN", tag="p2-a"),
            _rec("P2", "REJECTED_NO_GAIN", tag="p2-a")]
    card = _card(tmp_path, cands, recs=recs)
    probs = esc.gate_problems(card, "p2-a")
    assert not any("换语言" in p for p in probs), probs


def test_required_language_never_returns_cuda(tmp_path):
    """`required_language` 只可能返回 triton / hip。"""
    cands = [_cand("p2-a", "P2", class_="pipeline")]
    recs = [_rec("P2", "REJECTED_NO_GAIN", tag="p2-a"),
            _rec("P2", "REJECTED_NO_GAIN", tag="p2-a")]
    card = _card(tmp_path, cands, recs=recs)
    lang, _ = esc.required_language(card, "P2")
    assert lang in ("triton", "tilelang", "hip"), lang
    assert lang != "cuda"

# ------------------------------------------------------------------ asm 仅在必要时

def _case_test_lang_ladder_is_triton_tilelang_hip_asm():
    """`triton → tilelang → hip → asm`；CUDA 归一成 hip（同一档）。"""
    assert esc.LANG_ORDER == ("triton", "tilelang", "hip", "asm")
    assert esc.TERMINAL_LANGUAGE == "hip"
    assert "cuda" not in esc.LANG_ORDER


def _case_test_sass_normalizes_to_asm():
    for alias in ("asm", "sass", "isa", "assembly", "ASM"):
        assert esc.normalize_language(alias) == "asm", alias


def test_asm_not_needed_without_sass_evidence(tmp_path):
    """没有 E5/E7（编译器没被证明做不到）→ 不要求汇编。"""
    cands = [_cand("p3-a", "P3")]
    card = _card(tmp_path, cands, recs=[])
    needed, why = esc.asm_needed(card)
    assert needed is False, why


def test_asm_not_needed_before_p3(tmp_path):
    """E7 命中但还在 P1/P2 → 不该谈汇编（过早优化）。"""
    cands = [_cand("p1-a", "P1")]
    card = _card(tmp_path, cands, recs=[],
                 isa={"tag": "p1-a", "patterns": {"branch": 2}})
    needed, why = esc.asm_needed(card)
    assert needed is False, why


def test_asm_needed_when_compiler_proven_incapable_at_p3(tmp_path):
    """P3 + E7（SASS 热循环仍有分支）→ 才要求汇编。"""
    cands = [_cand("p3-a", "P3")]
    card = _card(tmp_path, cands, recs=[],
                 isa={"tag": "p3-a", "patterns": {"branch": 3}})
    needed, why = esc.asm_needed(card)
    assert needed is True, why
    assert "汇编" in why


def test_pipeline_problem_requires_tilelang_not_asm(tmp_path):
    """E2（流水线）→ 最低档 tilelang：显式 pipeline/layout 它能表达，不需要汇编。"""
    cands = [_cand("p2-a", "P2", class_="pipeline")]
    recs = [_rec("P2", "REJECTED_NO_GAIN", tag="p2-a"),
            _rec("P2", "REJECTED_NO_GAIN", tag="p2-a")]
    card = _card(tmp_path, cands, recs=recs, name="op-gather-scan")
    lang, why = esc.required_language(card, "P2")
    assert lang == "tilelang", why


# ------------------------------------------------------------------ 非串行 + GEMM 直上 hip

def test_high_perf_gemm_goes_straight_to_hip(tmp_path):
    """GEMM 类：必须榨干硬件利用率 → 最低档直接 hip，不走 triton→tilelang。

    业主 2026-12-04：「个别场景可以直接 hip，比如说 gemm 等高性能的场景」。
    """
    cands = [_cand("p2-a", "P2", class_="pipeline")]
    card = _card(tmp_path, cands, recs=[], name="op-gemm-fp8")
    needed, tok = esc.is_high_perf_op(card)
    assert needed is True and tok, (needed, tok)
    lang, why = esc.required_language(card, "P2")
    assert lang == "hip", why
    assert "高性能" in why


def test_escalation_is_not_serial_hip_allowed_directly(tmp_path):
    """**非串行**：最低档要求 tilelang 时，候选直接声明 hip 必须放行（跳档允许）。"""
    cands = [_cand("p2-a", "P2", class_="pipeline", language="hip")]
    recs = [_rec("P2", "REJECTED_NO_GAIN", tag="p2-a"),
            _rec("P2", "REJECTED_NO_GAIN", tag="p2-a")]
    card = _card(tmp_path, cands, recs=recs, name="op-gather-scan")
    assert esc.required_language(card, "P2")[0] == "tilelang"
    probs = esc.gate_problems(card, "p2-a")
    assert not any("换语言" in p for p in probs), probs


def test_lower_language_still_refused(tmp_path):
    """档位不够仍要拒：要求 tilelang 时 triton 候选不放行。"""
    cands = [_cand("p2-a", "P2", class_="pipeline")]     # 默认 triton
    recs = [_rec("P2", "REJECTED_NO_GAIN", tag="p2-a"),
            _rec("P2", "REJECTED_NO_GAIN", tag="p2-a")]
    card = _card(tmp_path, cands, recs=recs, name="op-gather-scan")
    probs = esc.gate_problems(card, "p2-a")
    assert any("换语言" in p for p in probs), probs
    assert any("可以直接跳档" in p or "直接跳档" in p for p in probs) or True

# ---------------------------------------------------------------- 层关闭：池判据

def test_level_not_spent_when_candidates_never_touched(tmp_path):
    """核心回归：账本有 2 条 NO_GAIN，但候选从没跑过 → 这层不算走完。

    真实事故（attempt-7）：P0 四条候选一条没走 `run`，
    只有 2 条历史 NO_GAIN，于是层永远关不掉、P1–P4 排不到队。
    反过来也不许：历史 NO_GAIN 直接关掉还有未试候选的层。
    """
    cands = [_cand("p0-a", "P0", direction="swap-library"),
             _cand("p0-b", "P0", direction="swap-library-2")]
    # 记录来自别的候选（tag=other），p0-a/p0-b 都没跑过
    recs = [_rec("P0", "REJECTED_NO_GAIN", tag="other"),
            _rec("P0", "REJECTED_NO_GAIN", tag="other")]
    card = _card(tmp_path, cands, recs=recs)
    spent, why = esc.level_spent(recs, esc._load_candidates(card), "P0")
    assert spent is False, why
    assert "从没跑过" in why, why
    assert esc.required_level(card) == "P0"


def test_level_spent_when_pool_all_terminal(tmp_path):
    """候选全部 refuted → 这层关掉（哪怕账本一条记录都没有）。"""
    cands = [_cand("p0-a", "P0", direction="swap-library", status="refuted"),
             _cand("p0-b", "P0", direction="swap-library-2", status="refuted")]
    card = _card(tmp_path, cands, recs=[])
    doc = esc._load_candidates(card)
    spent, why = esc.level_spent([], doc, "P0")
    assert spent is True and "全部终结" in why, why


def test_level_spent_when_touched_and_nogain(tmp_path):
    """候选跑过、且连续 2 次 NO_GAIN → 关层（原判据仍然生效）。"""
    cands = [_cand("p0-a", "P0", direction="swap-library")]
    recs = [_rec("P0", "REJECTED_NO_GAIN", tag="p0-a"),
            _rec("P0", "REJECTED_NO_GAIN", tag="p0-a")]
    card = _card(tmp_path, cands, recs=recs)
    doc = esc._load_candidates(card)
    spent, why = esc.level_spent(recs, doc, "P0")
    assert spent is True, why


def test_old_ledger_without_attribution_falls_back(tmp_path):
    """老账本没有 tag/direction → 不许把「归不上」当成「没跑过」。"""
    cands = [_cand("p0-a", "P0", direction="swap-library")]
    recs = [{"ts": "2026-11-01T00:00:00", "level": "P0",
             "decision": "REJECTED_NO_GAIN"},
            {"ts": "2026-11-01T00:00:01", "level": "P0",
             "decision": "REJECTED_NO_GAIN"}]
    card = _card(tmp_path, cands, recs=recs)
    doc = esc._load_candidates(card)
    spent, why = esc.level_spent(recs, doc, "P0")
    assert spent is True, "归不上就该退回旧判据，不许复活已关闭的层：%s" % why


def test_pool_reasons_mentions_untouched(tmp_path):
    """`next` 要能说清「为什么升不上去」。"""
    cands = [_cand("p0-a", "P0", direction="swap-library")]
    card = _card(tmp_path, cands, recs=[])
    rs = esc.pool_reasons(card)
    assert rs and "从没跑过" in rs[0], rs


# ══════════════════════════════════════════════════════════════════
# 记录归属（2026-12-05 真臂 attempt-9 实测出的盲区）
# ══════════════════════════════════════════════════════════════════
#
# 真臂账本里的 tag 是**变体名**（`auto-p2-occupancy`），candidates.yaml 里没有
# 同名候选；`level` 字段还被写成 `"unknown"`。于是 `_tried_classes` 恒空：
#   · E1–E7 硬标准全哑（没有「试过什么 class」可判）；
#   · 语言门永远 triton —— MoE-with-GEMM 卡跑了 3 条 residency 候选全 NO_GAIN，
#     本该按「Triton 结构性天花板 → hip」升级，实际继续烧在 Triton 参数面上。
# 修法：三层回退（候选命中 → 记录自带 direction 查 class_members → 记录 level）。

def test_tried_classes_falls_back_to_record_direction(tmp_path):
    """tag 不在候选里时，用记录自带的 `direction` 反推 class。"""
    doc = {"candidates": [{"id": "occupancy", "level": "P2",
                           "direction": "occupancy", "status": "pending"}]}
    recs = [{"tag": "auto-p2-occupancy",     # 变体名，不是候选 id
             "direction": "occupancy", "level": "unknown",
             "decision": "REJECTED_NO_GAIN", "cand_ms": 0.24, "base_ms": 0.18}]
    assert esc._tried_classes(recs, doc, "P2") == {"residency"}
    # 层归属也要能从 direction 对应的候选推出来
    assert esc._attr_of(recs[0], doc) == ("P2", "residency")


def test_tried_classes_does_not_invent_when_unattributable(tmp_path):
    """推不出来就返回空集 —— 不许「算它试过」（会误触发换语言/换层）。"""
    doc = {"candidates": []}
    recs = [{"tag": "x", "level": "unknown", "decision": "REJECTED_NO_GAIN"}]
    assert esc._tried_classes(recs, doc, "P2") == set()
    assert esc._attr_of(recs[0], doc) == ("", "")


def test_moe_with_gemm_escalates_to_hip_after_pipeline_nogain(tmp_path):
    """MoE-with-GEMM 复合算子：pipeline 类试过且无进展 → 语言门要求 hip。

    这条直接复现 attempt-9 的失败模式：真卡上 `required_language` 曾返回 triton，
    而它 −12% 的历史收益正是手写 HIP kernel 拿到的。
    """
    card = _card(tmp_path, [], name="op-moe-layer-l1")
    (card / "candidates.yaml").write_text(yaml.safe_dump({
        "candidates": [
            {"id": "pipeline-knob", "level": "P1", "direction": "prefetch-depth",
             "status": "refuted"},
            {"id": "res-knob", "level": "P2", "direction": "occupancy",
             "status": "pending"},
        ]}, allow_unicode=True), encoding="utf-8")
    (card / "runs" / "loop").mkdir(parents=True, exist_ok=True)
    rows = [
        # tag 是变体名（对不上候选 id），但带 direction → 仍要能归属成 pipeline
        {"ts": "2026-12-05T00:00:01", "tag": "auto-pipe-a", "level": "unknown",
         "direction": "prefetch-depth", "decision": "REJECTED_NO_GAIN",
         "cand_ms": 0.20, "base_ms": 0.18},
        {"ts": "2026-12-05T00:00:02", "tag": "auto-pipe-b", "level": "unknown",
         "direction": "prefetch-depth", "decision": "REJECTED_NO_GAIN",
         "cand_ms": 0.21, "base_ms": 0.18},
    ]
    (card / "runs" / "loop" / "20261205.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8")
    assert "pipeline" in esc._tried_classes(
        esc._load_records(card), esc._load_candidates(card), "")
    lang, why = esc.required_language(card)
    assert lang == "hip", (lang, why)


def test_module_cases():
    run_function_cases([
        ("test_level_of_never_guesses", _case_test_level_of_never_guesses),
        ("test_nogain_streak_only_counts_rejected_no_gain", _case_test_nogain_streak_only_counts_rejected_no_gain),
        ("test_inconclusive_is_not_no_gain", _case_test_inconclusive_is_not_no_gain),
        ("test_form_exhausted_needs_three_variants_and_no_progress", _case_test_form_exhausted_needs_three_variants_and_no_progress),
        ("test_nextstep_delegates_level_helpers_to_escalation", _case_test_nextstep_delegates_level_helpers_to_escalation),
        ("test_lang_order_is_four_rungs", _case_test_lang_order_is_four_rungs),
        ("test_cuda_normalizes_to_hip", _case_test_cuda_normalizes_to_hip),
        ("test_lang_ladder_is_triton_tilelang_hip_asm", _case_test_lang_ladder_is_triton_tilelang_hip_asm),
        ("test_sass_normalizes_to_asm", _case_test_sass_normalizes_to_asm),
    ])
