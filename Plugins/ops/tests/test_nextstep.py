# -*- coding: utf-8 -*-
"""`engine/nextstep.py` 的判定顺序用例。

## 为什么值得单测

这是**唯一的策略实现**：agent（Claude Code）每次只问一句 `loop.py next`，
然后照做。策略判错一次，agent 就会往错的方向走一整轮 —— 而且它不会质疑，
因为 next 的输出就是"权威指令"。

实测踩过的两个错判（2026-11-28）：
  1. `op-fused-add-rmsnorm` 有可跑候选（reg-resident，比 lightop 快 43%），
     但因为还没有账本，被判成「先测基线」并建议去 `op_bootstrap` ——
     把能跑的竞争候选降级成"先建卡"。
  2. `op-gemm-bf16` 队列空，被判成「先测基线 + 看 queue」，
     正确答案是「出题」（explore）。

两个错的共同点：**在"没有账本"这一层设了一个兜底分支，挡住了后面更具体的路径。**

## 2026-12-02 扩 12 类 task_type 后：本文件的 8 个失败与断言变化

修之前 `pytest test_nextstep.py` 是 **8 failed / 1 passed**，根因不是策略判错，
是**环境耦合**：旧 `plan_next()` 的「硬交付物」检查读的是
`Path.cwd()/results/bench_std.json`（`_bs = Path.cwd() / "results" / ...`），
而 pytest 在仓库根跑，仓库根的 `results/` 里恰好有**别的卡**
（op-moe-gating-curated）的交付物 → 所有临时卡都被判成 `action=report`，
后面的 run/implement/explore 分支全部走不到。

修法（`nextstep.py`）：交付物按**卡归属**校验（读 `bench_std.json` 的
`detail.card`/`task` 字段），且 cwd 是仓库根时不参与交付物查找。

**断言同步变化**（旧断言为什么过期）：
  · `action` **保持老名字**（`ab_test→run`、`direction→explore`、
    `deliver→report`），所以 `action == "run"/"explore"` 这些老断言仍然成立；
  · 新增 `task_type` 断言：它是 12 类的规范名（本文件在 run/implement/explore
    三处补了 `task_type`，防止"action 别名还在、但判定器悄悄退回 7 类"）；
  · 「队列空 → 出题」的语义从 `action=explore` 变成
    `task_type=direction`（`action` 仍映射为 explore），因为 12 类表里
    出题/定方向就是 `direction`；
  · 旧的 `report`（有 bench_std 缺 report.md）不再单独占一个前置分支，
    并入 12 类里的 `deliver`（有冠军缺交付物），见 test_nextstep_12.py。
"""
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
NS = REPO / "Plugins/ops/engine/nextstep.py"


def _load():
    spec = importlib.util.spec_from_file_location("_ns_test", str(NS))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_ns_test"] = mod
    spec.loader.exec_module(mod)
    return mod


ns = _load()


# ---------------------------------------------------------------- 构造假卡

def _write(p: Path, text: str = "{}"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def make_card(tmp_path, *, variants=("ref-heavy",), candidates=(),
              records=(), hip=()):
    """造一张最小的卡：只放 nextstep 需要读的三样东西。"""
    card = tmp_path / "op-fake"
    card.mkdir()
    src = "VARIANTS = (%s)\n" % ", ".join('"%s"' % v for v in variants)
    if hip:
        # 每个 HIP 变体配一个**真实存在的** .so：`implementable_variants` 判
        # 「能跑」要求 `<卡>/kernels/<so>` 在（2026-12-04 修：只登记不算实现，
        # 原来夹具只写 `_common.py` 不造 .so，模拟的是一个跑不起来的状态）。
        entries = ['"%s": ("%s.so", "f")' % (v, v) for v in hip]
        src += "HIP_VARIANTS = {%s}\n" % ", ".join(entries)
        (card / "kernels").mkdir(exist_ok=True)
        for v in hip:
            _write(card / "kernels" / ("%s.so" % v), "")
    src += "\ndef get_runner(name, **kw):\n    return lambda *a, **k: None\n"
    _write(card / "_common.py", src)
    # preflight 会检查 bench/ab.py 是否存在（3234226 之后）；夹具必须带上它，
    # 否则所有用例都会被判成 action=fix（这是测试夹具过期，不是策略错）。
    _write(card / "bench" / "ab.py", "# stub\n")
    _write(card / "bench" / "acc_probe.py", "# stub\n")

    lines = []
    for c in candidates:
        # 夹具补 direction：preflight 的方向预算门要求候选声明方向
        # （否则 2 次封方向上限对它不生效）。用 surfaces.yaml 里存在的
        # occupancy（class=residency，memory 允许）。
        if isinstance(c, dict):
            c = dict(c); c.setdefault("direction", "occupancy")
        elif isinstance(c, str) and "direction" not in c and c.rstrip().endswith("}"):
            c = c.rstrip()[:-1] + ", direction: occupancy}"
        lines.append("%s" % c)
    _write(card / "candidates.yaml",
           "bottleneck:\n  bound: memory\n  derive_evidence: fixture\n"
           "directions:\n  - {id: occupancy, statement: fixture, status: open, refutes: 0}\n"
           "candidates:\n" + ("".join("  - %s\n" % c for c in lines) or "  []\n")
           + "refuted: []\n")

    if records:
        d = card / "runs" / "loop"
        d.mkdir(parents=True)
        import json
        (d / "20260101.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8")
    return card


def rec(measure_mode="event_isolated", decision="CALIBRATION_ONLY"):
    return {"ts": "2026-01-01T00:00:00", "tag": "ref-heavy",
            "measure_mode": measure_mode, "decision": decision,
            "cand_ms": 1.0, "base_ms": 1.0}


def cand(cid, variant=None, status="pending", priority=1, **kw):
    """一条**合规**的候选（带 `run` 的四项纪律字段）。

    2026-12-04：`next` 与 `run` 现在共用同一套纪律门。夹具不带这四项时，
    `next` 对每条夹具都判 `fix`，测不到本文件真正要测的分支。
    要测「缺字段」请显式覆盖（如 `cost_account=None`）。
    """
    d = {"id": cid, "status": status, "priority": priority,
         "cost_account": {"saves": "夹具：省一次访存", "adds": "夹具：无",
                          "fits": "夹具：放得下", "verdict": "net_positive",
                          "basis": "夹具构造，非实测"},
         "change_scope": "夹具：只改 %s 一处" % (variant or cid),
         "expected_evidence": "runs/loop 里该 tag 的 cand_ms 低于 base",
         "precise_target_evidence": "runs/loop/*.jsonl tag=%s 的 cand_ms 字段" % cid}
    if variant:
        d["variant"] = variant
    d.update(kw)
    return d


# ---------------------------------------------------------------- 用例

def test_runnable_candidate_wins_even_without_records(tmp_path):
    """**回归**：有可跑变体时直接跑，不许先劝它去补 baseline。"""
    card = make_card(tmp_path, candidates=[cand("c1", "ref-heavy")])
    plan = ns.plan_next(card)
    assert plan["action"] == "run", plan          # 老字段向后兼容
    assert plan["task_type"] == "ab_test", plan   # 12 类规范名
    assert plan["detail"]["tag"] == "c1"
    assert "run c1" in plan["cmd"]


def test_hip_variant_counts_as_runnable(tmp_path):
    """手写 HIP 变体不在 VARIANTS 里，但它是能跑的（踩过）。"""
    card = make_card(tmp_path, variants=("ref-heavy",),
                     hip=("fa-rms-mr2",),
                     candidates=[cand("c1", "fa-rms-mr2")])
    plan = ns.plan_next(card)
    assert plan["action"] == "run", plan
    assert plan["task_type"] == "ab_test", plan
    assert plan["detail"]["variant"] == "fa-rms-mr2"


def test_pending_without_variant_becomes_implement(tmp_path):
    """变体没实现 → implement；**cmd 必须为空**（写代码没有 shell 命令）。

    历史 bug：这里原来 `cmd = "编辑 <卡>/_common.py：把 X 加进 VARIANTS"`，
    而模板把它渲染成「照做（复制粘贴即可）」—— agent 粘进 shell 直接报错。
    实现变体是模型写代码，不是命令；契约要求空 cmd + manual_steps 说明动手项。
    （`test_plan_cmd_contract.py` 有全量契约判据，这里只锁这一个分支。）
    """
    card = make_card(tmp_path, candidates=[cand("c1", None)])
    plan = ns.plan_next(card)
    assert plan["action"] == "implement", plan
    assert plan["task_type"] == "implement", plan
    assert plan["detail"]["tag"] == "c1"
    assert not (plan.get("cmd") or "").strip(), \
        "implement 编出了 shell 命令（写代码没有命令）：%r" % plan.get("cmd")
    steps = plan["detail"].get("manual_steps") or []
    assert any("VARIANTS" in s or "_common.py" in s for s in steps), \
        "implement 没告诉 agent 该动哪个文件：%r" % (steps,)


def test_empty_queue_becomes_explore(tmp_path):
    """**回归**：队列空要说"出题"，不是"看 queue"。"""
    card = make_card(tmp_path)
    plan = ns.plan_next(card)
    assert plan["action"] == "explore", plan      # 老名字
    assert plan["task_type"] == "direction", plan # 12 类规范名
    # 2026-12-03：这个夹具（空队列 + 无冠军 + 无 roofline 地板）会让
    # `explore.py --apply` rc=1「没有候选可写」——命令必败。
    # 修复后该分支是 fail-closed：cmd 为空 + blocked_by/need 写明缺什么。
    # 两种形态都合法（有地板给命令，没地板给 need），断言放宽为二选一。
    if plan["cmd"]:
        assert "tools/explore.py" in plan["cmd"], plan
    else:
        assert plan["blocked_by"] or (plan.get("detail") or {}).get("need"), plan


def test_proposed_only_becomes_implement(tmp_path):
    card = make_card(tmp_path, candidates=[cand("p1", None, status="proposed")])
    plan = ns.plan_next(card)
    assert plan["action"] == "implement", plan
    assert plan["task_type"] == "implement", plan


def test_priority_decides_which_to_run(tmp_path):
    card = make_card(tmp_path, candidates=[
        cand("c2", "ref-heavy", priority=2),
        cand("c1", "ref-heavy", priority=1),
    ])
    plan = ns.plan_next(card)
    assert plan["detail"]["tag"] == "c1"
    assert plan["detail"]["also"] == ["c2"]


def test_back_to_back_record_is_not_claimable(tmp_path):
    """不可 claim 的口径不能当基线 —— 否则"已经有数了"是假的。"""
    card = make_card(tmp_path, candidates=[cand("c1", None)],
                     records=[rec("back_to_back")])
    plan = ns.plan_next(card)
    assert plan["n_claimable"] == 0
    assert plan["action"] == "implement", plan


def test_claimable_record_is_counted(tmp_path):
    card = make_card(tmp_path, candidates=[],
                     records=[rec("event_isolated", "ACCEPTED_BITEXACT")])
    plan = ns.plan_next(card)
    assert plan["n_claimable"] == 1
    # 只有 ACCEPTED 记录、没有候选：12 类判定会继续往下走（ablate/claim），
    # 不再是旧的 explore；这里只锁「知识/证据计数」这一层。
    assert plan["task_type"] in ("ablate", "claim"), plan


def test_render_puts_action_on_first_line(tmp_path):
    """agent 常常只读一行就行动 —— 第一行必须是下一步本身。"""
    card = make_card(tmp_path, candidates=[cand("c1", "ref-heavy")])
    txt = ns.render(ns.plan_next(card))
    first = txt.splitlines()[0]
    assert "下一步" in first
    assert "跑实验" in first


# ════════════════════════════════════════════════════════════════════
# 渲染空关键字段自检（2026-12-04 业主案例 1）
# ════════════════════════════════════════════════════════════════════
#
# 业主现场：
#     下一步：补分析（analyze）
#     为什么：                      ← 空！exit 0 无 stderr
# 根因是代码填 reason、模板写 {{why}} —— 键名对不上，`_fill` 把它渲染成空串。
# 「空值 = 引擎 bug」必须在**渲染时**报出来，而不是留给 agent 自己发现。


def _render_args(**kw):
    base = {"action": "analyze", "task_type": "analyze",
            "reason": "补分析", "cmd": "", "detail": {}}
    base.update(kw)
    return base


def test_render_warns_on_empty_critical_field(capsys):
    """reason 为空 → stderr 必须有名字（不静默）。"""
    txt = ns.render(_render_args(reason=""))
    err = capsys.readouterr().err
    assert "空的关键字段" in err, "关键字段为空时没有报到 stderr：%r" % err
    assert "reason" in err, err
    # 文本也必须**显式**标出，而不是留一行空白
    assert "为什么：\n" not in txt, "空 reason 渲染成了空白行：%r" % txt[:200]
    assert "引擎 bug" in txt, "渲染结果没有标出这是引擎 bug：%r" % txt[:200]


def test_render_warns_on_missing_action_and_label(capsys):
    """label/action 也属于关键字段（判定器漏字段 = 引擎 bug）。"""
    txt = ns.render({"reason": "x", "cmd": "", "detail": {}})
    err = capsys.readouterr().err
    assert "action" in err and "label" in err, err
    assert "为什么：x" in txt or "x" in txt, txt[:200]


def test_render_does_not_warn_when_critical_fields_present(capsys):
    """正常 plan 不许刷 stderr —— 误报会淹掉真问题。"""
    ns.render(_render_args())
    assert capsys.readouterr().err == ""


def test_render_allows_empty_optional_sections(capsys):
    """need/manual_steps/problems 本来就允许为空：不报，也不渲染整段。

    这一条防的是「一刀切」：把可选段落也加进自检会把正常流程刷成红。
    """
    txt = ns.render(_render_args())
    assert capsys.readouterr().err == ""
    for head in ("需要你提供", "需要你动手", "预检不通过", "跑完之后你会得到"):
        assert head not in txt, "空的可选段落渲染出了标题：%s\n%r" % (head, txt)


def test_render_self_check_is_noop_on_real_plans(tmp_path):
    """12 类真判定产物都带 reason/label/action —— 自检不许误伤任何一类。"""
    card = make_card(tmp_path, candidates=[cand("c1", "ref-heavy")])
    plan = ns.plan_next(card)
    ns.render(plan)             # 不抛、不退出即可（stderr 由 capsys 另测）


def test_render_detects_template_key_mismatch(monkeypatch, capsys):
    """案例 1 的真根因：代码填 `reason`、模板写 `{{why}}` → 空且不报。

    这里把主片段临时改成 `{{why}}`（模拟那份坏模板），断言：
      · stderr 点名 `{{why}}` 在 ctx 里没有键；
      · 渲染结果就是现场那条「为什么：」空行（证明复现成立）。
    修的是**检测**，不是模板本身 —— 模板是共享文件，键名对不上时必须喊。
    """
    _orig = ns._fragments

    def _broken():
        f = _orig()
        f["main"] = f["main"].replace("{{reason}}", "{{why}}")
        return f
    monkeypatch.setattr(ns, "_fragments", _broken)
    txt = ns.render(_render_args())
    err = capsys.readouterr().err
    assert "{{why}}" in err, "模板键在 ctx 里没有键却没报：%r" % err
    assert "为什么：\n" in txt, "没有复现出业主现场的空行：%r" % txt[:120]


def test_render_no_orphan_warning_on_shipped_template(capsys):
    """现行模板必须与 ctx 完全对齐 —— 一个 orphan 都不许有。"""
    import re
    frags = ns._fragments()
    ctx_keys = set()
    # 用一次真渲染的真实 ctx 键：直接从 render 的源码约定取，怕与实现漂移，
    # 就断言「render 正常 plan 时 stderr 为空」+「main 片段里每个键都被填过」。
    ns.render(_render_args())
    assert capsys.readouterr().err == ""
    # 主片段里出现的每个占位符，都必须能在一次正常渲染结果里找到非空值
    # （label/action/reason/cmd 是确定的，其余段落在空输入下消失属正常）。
    for k in ("label", "action", "reason"):
        assert "{{%s}}" % k in frags["main"], "主片段不再引用 %s（模板被改了？）" % k
