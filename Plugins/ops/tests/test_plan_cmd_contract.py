# -*- coding: utf-8 -*-
"""`nextstep.plan_next` 的 `cmd` 契约：**可复制粘贴执行的命令**。

## 为什么要单独锁这一条

`instrument/prompts/next_step.md` 渲染 `cmd` 时写的是「照做（复制粘贴即可）」。
所以 `cmd` 的契约不是"说明文字"，而是**一条能直接粘进 shell 的命令**。

历史上这个契约被违反过 10 次，全是同一个错误换个壳：

| # | 缺陷 | 表现 | 修 |
|---|---|---|---|
| 1 | **循环建议** | `implement` 分支 `cmd = loop.py status` → 跑完还是同一句 | 6894acf |
| 2 | **纯注释** | A4 路线分流门 `cmd = "# 路线评估…"` → 粘进去啥也没干 | 已修 |
| 3 | **散文** | `card` 分支 `cmd = "先放题面：…再跑 op_bootstrap"`，且绕过 playbook | 已修 |
| 4 | **散文** | `fix` 预检不过：`cmd = "看下面的 problems 逐条修"` | 已修 |
| 5-6 | **散文** | `implement` 两处：`cmd = "编辑 <卡>/_common.py：…"` | 已修 |
| 7 | **散文** | `analyze` 缺 shapes：`cmd = "给 <卡>/shapes.yaml 补形状档位…"` | 已修 |
| 8 | **占位符** | `isa` 无 target：`cmd` 里是 `<kernel>.so` / `<symbol>` | 已修 |
| 9-10 | **占位符** | `paired` 无 base（冠军/无冠军两个分支）：`cmd` 里是 `<基线>` | 已修 |

## 空 cmd 的两条出口（**这是本次修法的核心，不是绕过**）

有些动作**本质没有 shell 命令**。硬塞一句散文进 `cmd`，agent 粘进 shell 就报错，
比不给命令更糟。所以契约允许 `cmd == ""`，但**必须**用两个结构化字段之一
说明缺什么、缺在谁身上（二选一不可是空）：

| 字段 | 谁来补 | 典型场景 |
|---|---|---|
| `detail.need` | **我拿不到**（外部输入：题面/数据/字段值）| 缺 definition.json、缺 shapes.yaml、缺 isa_target、缺 defaults.base |
| `detail.manual_steps` | **要你动手**（写代码/改 YAML/改配置）| 实现变体、补 build_inputs()/reference()、改 candidates.yaml 的字段 |

区分这两者的理由：`need` 的语义是"找别人要"，`manual_steps` 是"自己干"。
混在一起时 agent 会以为两类都能"跑条命令解决"，找不到命令就自己发明一个 ——
那正是 `cmd` 契约被破坏的路径。

## 这组用例怎么防「同一个错换个壳」

契约拆成六条互不重叠的机器判据：

  · 非 stop 的 cmd 不许是 **status/next/resume/toolbox**（跑完还是同一句 = 循环）
  · cmd 不许以 `#` 开头（纯注释 = 粘进去什么也没发生）
  · cmd 不许含 `<卡>` `<tag>` `<skill>` `...` 这类占位符（要人再填空 = 不是命令）
  · 非空 cmd 必须以 `python3` / `sh` / `bash` 开头（散文 = 不是命令）
  · cmd 为空时，`detail.need` **或** `detail.manual_steps` 必须非空
  · cmd 为空时，渲染出来的文本里**不许出现**「照做（复制粘贴即可）」这段
    （否则等于告诉 agent"照做"一个空命令）

外加三条结构性判据：

  · `card` 类有题面时，cmd 必须走 playbook 的 `op_bootstrap --from-task`
  · **静态**：源码里每个 `return mk(...)` 的第 3 个实参只能是白名单构造器
    （`_command`/`_loop_cmd`/`analyze_cmd`/`python3 ` 字面量/动态变量/**空串**），
    不许再写散文常量
  · **静态**：`_need()` / `_manual()` 之外的散文不许出现在 `mk()` 的 cmd 实参里
    （空串除外 —— 空是"没有命令"的显式表达，散文是"假装有命令"）

## 关于 `KNOWN_*` 白名单（现在是**空的**）

写这组用例时（2026-12-03）还有 7 处未修，登记在 `KNOWN_*` 里。那 7 处已全部
修完并删掉条目 —— 现在两个白名单都是空的，**违规集合必须为空**。

`test_known_gaps_are_still_real` 仍在：它反向断言「白名单里每一条现在确实还在
违规」。白名单一旦非空，修好忘了删就会红 —— 白名单不会变成免死金牌。
"""
import ast
import importlib.util
import json
import shlex
import sys
import tempfile
from pathlib import Path

import pytest

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
NS_PATH = REPO / "Plugins/ops/engine/nextstep.py"
INSTRUMENT_PATH = REPO / "Plugins/ops/instrument/__init__.py"


def _load():
    spec = importlib.util.spec_from_file_location("_ns_cmd_contract", str(NS_PATH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_ns_cmd_contract"] = mod
    spec.loader.exec_module(mod)
    return mod


ns = _load()


# ════════════════════════════════════════════════════════ 契约（唯一判据）

#: 可执行前缀。`python3 -I` 是本仓所有脚本的统一入口（`-I` 隔离开 dsh 环境）。
EXEC_PREFIXES = ("python3", "python3 -I", "sh", "bash")

#: 循环建议：`stop` 以外这些命令等于「没有下一步」。
CIRCULAR = ("status", "next", "resume", "toolbox")

#: 占位符：要求人再填空就不是"可复制粘贴执行"。
PLACEHOLDERS = ("<卡>", "<tag>", "<skill>", "<基线>", "<kernel>", "<symbol>",
                "...")

#: 判据里对 `...` 的豁免：有些**合法**参数真的含三个点（如 `runs/....jsonl`
#: 是文档里的 glob 说明，不是命令）。这里只判「裸 `...` 作为独立 token」，
#: 见 `_placeholders_in`。
_BARE_ELLIPSIS = "..."


def _cmd_tokens(cmd: str) -> list:
    """按 shell 词法粗切（只为找 status/next 这种动词，不做完整解析）。"""
    return [t for t in cmd.replace('"', " ").replace("'", " ").split() if t]


def _placeholders_in(cmd: str) -> list:
    """cmd 里出现的占位符（`...` 只认独立 token，避免误伤 `*.jsonl` 之类）。"""
    got = [p for p in PLACEHOLDERS if p != _BARE_ELLIPSIS and p in cmd]
    if any(t.strip("\"'") == _BARE_ELLIPSIS for t in _cmd_tokens(cmd)):
        got.append(_BARE_ELLIPSIS)
    return got


def _is_executable(cmd: str) -> bool:
    c = (cmd or "").strip()
    if not c:
        return False
    first = c.split()[0]
    return any(c == p or c.startswith(p + " ") for p in EXEC_PREFIXES)


def _circular_hit(task_type: str, cmd: str) -> str:
    """非 stop 的 cmd 是不是「跑完还在原地」的建议。返回命中的动词或 ""。"""
    if task_type == "stop":
        return ""                     # stop 的唯一合法 cmd 就是看状态
    for tok in _cmd_tokens(cmd):
        base = Path(tok).name
        if base in ("loop.py", "nextstep.py"):
            continue                  # 脚本名本身不是动词
        stem = Path(base).stem
        if stem in CIRCULAR:
            return stem
    return ""


def _violations(task_type: str, cmd: str, need, manual=None) -> list:
    """一条 plan 违反的全部契约（空 = 合规）。测试与白名单共用这一份判据。

    `manual` 是 `detail.manual_steps`（要你动手，没有 shell 命令）。它与
    `need`（我拿不到的外部输入）是空 cmd 的两条**并列**出口：至少给一个，
    否则 agent 拿到的是一个「空的下一步」。
    """
    out = []
    c = cmd or ""
    if not c.strip():
        if not need and not manual:
            out.append("empty_without_need_or_manual")
        return out
    if c.lstrip().startswith("#"):
        out.append("comment_only")
    if not _is_executable(c):
        out.append("not_executable")
    hit = _circular_hit(task_type, c)
    if hit:
        out.append("circular:" + hit)
    if _placeholders_in(c):
        out.append("placeholder")
    return out


# ════════════════════════════════════════════════════════ 已知未修缺陷（待办，不是许可）

#: key = "<task_type>/<场景>"；value = 为什么现在还不合规。
#: **修好之后必须删掉对应条目** —— `test_known_gaps_are_still_real` 会盯着。
#: 空 dict = **当前没有任何已知未修缺陷**。这是目标状态，别往里加东西；
#: 真要加，必须在 value 里写清「为什么这个分支本质上只能违反契约」。
KNOWN_GAPS = {}

#: 静态判据的白名单：源码里这些 mk() 的 cmd 实参现在仍然不是白名单构造器。
#:
#: **键 = "<task_type>|<cmd 表达式的前 72 字符>"**，不用行号：`nextstep.py` 正在被
#: 别的 agent 改，行号每天漂（实测 1755→1772 行 / 一轮之内）。内容签名只在
#: 那句话本身被改写时才变 —— 而那时**正是**我们希望这条测试红的时刻。
#: 空 dict = 源码里每个 `mk()` 的 cmd 实参都是白名单构造器（含空串）。
#: 目标状态就是空；加条目前先想清楚「为什么这里必须写散文而不给空 cmd」。
KNOWN_STATIC_GAPS = {}

#: 静态判据认可的 cmd 构造器（`_instrument_command` 走 playbook，优先）。
CMD_BUILDERS = ("_command", "_loop_cmd", "_instrument_command", "analyze_cmd",
                "deliver_cmd")


# ════════════════════════════════════════════════════════ 夹具：把 12 类分支都走到

def _w(p: Path, text: str):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


ROOFLINE_OK = {"layer": "implementation", "binding": "occupancy", "bound": "mixed",
               "launch_ctas": 320, "resident_ctas_per_cu": 1, "cu_count": 64}

_COMMON = 'VARIANTS = ("v1", "v2")\n\n\ndef get_runner(name, **kw):\n' \
          '    return lambda *a, **k: None\n'


def make_card(root, *, with_roofline=True, with_shapes=True, variants=("v1", "v2")):
    """造一张最小可跑卡（三件骨架 + 可选分析层产物）。"""
    card = Path(root) / "op-fake"
    card.mkdir(parents=True, exist_ok=True)
    _w(card / "_common.py", _COMMON.replace('"v1", "v2"',
                                            ", ".join('"%s"' % v for v in variants)))
    _w(card / "bench" / "ab.py", "# stub\n")
    _w(card / "shapes.yaml", "s0:\n  params:\n    M: 128\n") if with_shapes else None
    if with_roofline:
        _w(card / "roofline.json", json.dumps(ROOFLINE_OK))
    return card


def set_candidates(card, cands, *, directions=True, defaults=None,
                   with_bottleneck=True, methods=None):
    body = (["bottleneck:\n  bound: memory\n  derive_evidence: fixture\n"]
            if with_bottleneck else [])
    if methods:
        # 2026-12-03 死锁1 修复后，`ablate` 分支要求 candidates.yaml 有
        # ≥2 条 methods（否则只记 blocked、继续往下走）。要走到 ablate
        # 就必须真的给这两条 —— 造「上游就绪」的夹具不能省。
        body.append("methods:\n" + "".join(
            "  - {id: %s, desc: fixture}\n" % m for m in methods))
    if directions:
        body.append("directions:\n"
                    "  - {id: occupancy, statement: fixture, status: open, refutes: 0}\n")
    if defaults:
        body.append("defaults:\n" + "".join(
            "  %s: %s\n" % (k, json.dumps(v, ensure_ascii=False))
            for k, v in defaults.items()))
    body.append("candidates:\n")
    body += ["  - %s\n" % json.dumps(c, ensure_ascii=False) for c in cands]
    body.append("refuted: []\n")
    _w(card / "candidates.yaml", "".join(body))


def cand(cid, variant=None, status="pending", **kw):
    """一条**合规**的候选（带 `run` 的四项纪律字段）。

    2026-12-04：`next` 与 `run` 现在共用同一套纪律门。夹具不带这四项时，
    `plan_next` 对每条夹具都判 `fix`，本文件测的「12 类场景各自该判什么」
    就全部退化成 fix。补齐是**如实模拟真实卡**
    （`op_bootstrap.build_candidates_yaml` 已同步产出）。
    要测「缺字段 → fix」请显式传 `cost_account=None` 覆盖。
    """
    d = {"id": cid, "status": status, "priority": 1, "direction": "occupancy",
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


GOOD_REC = {
    "ts": "2026-01-01T00:00:00", "tag": "v1", "measure_mode": "event_isolated",
    "decision": "ACCEPTED_BITEXACT", "cand_ms": 0.8, "base_ms": 1.0,
    "significant": True, "acc_ok": True,
    "evidence_kind": "independent_reference",
    "caliber": {"sclk_mhz": 1200, "mode": "event_isolated", "iters": 50,
                "contention": "clean"},
}


def add_record(card, **kw):
    r = dict(GOOD_REC)
    r.update(kw)
    _w(card / "runs" / "loop" / "20260101.jsonl",
       json.dumps(r, ensure_ascii=False) + "\n")


def add_ablate(card, champion="v1"):
    _w(card / "runs" / "ablate" / "20260101.jsonl",
       json.dumps({"champion": champion}) + "\n")


def _finish_chain(card, *, knowledge=False):
    """把冠军链推到「交付都齐」：ablate + claim PASS + 已晋升 + 交付物。"""
    add_ablate(card)
    add_record(card, claim="PASS")
    _w(card / "baseline_history.yaml", "[]\n")
    _w(card / "runs" / "loop" / "base.json", json.dumps({"base": "v1"}))
    _w(card / "results" / "bench_std.json",
       json.dumps({"detail": {"card": "op-fake"}}))
    _w(card / "report.md", "# report\n")
    if knowledge:
        _w(card / "knowledge" / "best_known.json",
           json.dumps({"schema": 1, "best": {"pub-2048": {"ms": 0.8,
                                                         "variant": "v1"}}}))


#: 场景表：key = "<task_type>/<场景>"（白名单清空后它只用来定位失败）；
#: value = 造卡函数。
#: **每一条都必须真的走到对应 task_type** —— `test_scenarios_reach_expected_type`
#: 反向盯着，防止夹具失效后测试变成"什么都没验"。
SCENARIOS = {}


def scenario(key, expect):
    def deco(fn):
        SCENARIOS[key] = (fn, expect)
        return fn
    return deco


@scenario("card/无题面", "card")
def _s_card_no_task(card):
    (card / "candidates.yaml").unlink(missing_ok=True)
    (card / "_common.py").unlink(missing_ok=True)
    (card / "bench" / "ab.py").unlink(missing_ok=True)


@scenario("card/有题面", "card")
def _s_card_task(card):
    _s_card_no_task(card)
    _w(card / "definition.json", "{}")
    _w(card / "workload.jsonl", "")


@scenario("analyze/缺roofline", "analyze")
def _s_analyze_missing(card):
    (card / "roofline.json").unlink(missing_ok=True)
    set_candidates(card, [])


@scenario("analyze/缺shapes", "analyze")
def _s_analyze_no_shapes(card):
    (card / "roofline.json").unlink(missing_ok=True)
    (card / "shapes.yaml").unlink(missing_ok=True)
    _w(card / "definition.json", "{}")
    set_candidates(card, [])


@scenario("direction/空队列", "direction")
def _s_direction(card):
    set_candidates(card, [])


@scenario("implement/待做无变体", "implement")
def _s_implement_todo(card):
    set_candidates(card, [cand("c1", "nope")])


@scenario("implement/占位符未实现", "implement")
def _s_implement_placeholder(card):
    set_candidates(card, [cand("c1", "v1")])
    _w(card / "_common.py",
       'VARIANTS = ("v1",)\n\n\ndef build_inputs(p, **k):\n'
       '    raise NotImplementedError\n\n\n'
       'def get_runner(n, **k):\n    return lambda *a, **kw: None\n')


@scenario("implement/冠军不可运行", "implement")
def _s_implement_champion_not_runnable(card):
    """冠军 tag 不在可跑变体里（B5）→ 推 implement，但这里**有真命令**：
    跑一个能运行的变体去重建状态（不是写代码）。它必须保持可执行。

    `baselines/<tag>.py` 必须在：2026-12-03 二修把 B5 拆成两种 ——
    源码**在**但没注册 → 推 implement（一条命令能修）；源码**不在** →
    只记 blocked 继续往下（否则整条链死）。这条场景验的是前一种。
    """
    set_candidates(card, [])
    add_record(card, tag="impl-b", cand_ms=0.8, base_ms=1.0)
    _w(card / "baselines" / "impl-b.py", "# champion source (fixture)\n")


@scenario("ab_test/可跑", "ab_test")
def _s_ab_test(card):
    set_candidates(card, [cand("c1", "v1")])


@scenario("ablate/缺归因", "ablate")
def _s_ablate(card):
    # methods ≥2 是 ablate 分支的入口条件（死锁1 修复后：不够就只记 blocked、
    # 继续往下走）。这条场景要的是「上游就绪、只缺归因」，所以必须给齐。
    set_candidates(card, [cand("c1", "v1")], methods=["m1", "m2"])
    add_record(card)


@scenario("isa/声明ISA", "isa")
def _s_isa(card):
    set_candidates(card, [cand("v1", "v1", isa_expect=["v_mfma"],
                               isa_target="k.so", isa_kernel="sym")])
    add_ablate(card)
    add_record(card, isa_expect=["v_mfma"])


@scenario("isa/无target占位符", "isa")
def _s_isa_placeholder(card):
    set_candidates(card, [cand("c1", "v1", isa_expect=["v_mfma"])])
    add_ablate(card)
    add_record(card, isa_expect=["v_mfma"])


@scenario("paired/有base", "paired")
def _s_paired_ok(card):
    set_candidates(card, [cand("c1", "v1")], defaults={"base": "v1"})
    add_ablate(card)
    add_record(card, significant=False)


@scenario("paired/无base占位符", "paired")
def _s_paired_placeholder(card):
    set_candidates(card, [cand("c1", "v1")])
    add_ablate(card)
    add_record(card, significant=False)


@scenario("claim/claim不过", "claim")
def _s_claim(card):
    set_candidates(card, [cand("c1", "v1")])
    add_ablate(card)
    add_record(card, claim=None, caliber={}, acc_ok=False,
               evidence_kind="self-consistent")


@scenario("promote/未晋升", "promote")
def _s_promote(card):
    set_candidates(card, [cand("c1", "v1")])
    add_ablate(card)
    add_record(card, claim="PASS")


@scenario("deliver/缺交付物", "deliver")
def _s_deliver(card):
    set_candidates(card, [cand("c1", "v1")])
    add_ablate(card)
    add_record(card, claim="PASS")
    _w(card / "baseline_history.yaml", "[]\n")
    _w(card / "runs" / "loop" / "base.json", json.dumps({"base": "v1"}))


@scenario("sediment/缺知识", "sediment")
def _s_sediment(card):
    set_candidates(card, [cand("c1", "v1")])
    _finish_chain(card)


@scenario("analyze/链已齐", "analyze")
def _s_all_done(card):
    set_candidates(card, [])
    _finish_chain(card, knowledge=True)


@scenario("stop/前提全不成立", "stop")
def _s_stop_premise(card):
    set_candidates(card, [dict(cand("c1", "nope"),
                               hypothesis="split-k streamk 分解 K 轴")])


@scenario("fix/预检不过", "fix")
def _s_fix(card):
    """fix 的**空 cmd** 形态：预检问题落在「改 candidates.yaml 的字段」上，
    没有任何 shell 命令能代改 → cmd 空 + manual_steps。"""
    set_candidates(card, [cand("c1", "v1", direction="nosuch")])


@scenario("fix/只缺分析层", "fix")
def _s_fix_analysis_only(card):
    """fix 的**有命令**形态：分析层产物全缺（无 roofline.json、无 shapes.yaml、
    candidates.yaml 也没有 bottleneck 块），预检只剩「缺 bottleneck 记录」一条
    —— 那一条的修复恰好就是「重跑 derive」，所以 cmd 是 analyze_cmd(card)。

    为什么三个都得缺：缺 roofline 会先进 analyze 分支；只有连 shapes.yaml 都
    没有（老卡/夹具形态）时才 `analyze_skipped` 继续往下走，落到 fix。
    这条场景钉住「别把 fix 一刀切改成空 cmd」：fix 是**两形态**分支。
    """
    (card / "roofline.json").unlink(missing_ok=True)
    (card / "shapes.yaml").unlink(missing_ok=True)
    set_candidates(card, [cand("c1", "v1")], with_bottleneck=False)


def _plan_for(key):
    fn, _expect = SCENARIOS[key]
    root = Path(tempfile.mkdtemp(prefix="cmd-contract-"))
    card = make_card(root)
    fn(card)
    return ns.plan_next(card)


def _plans():
    """跑所有场景，返回 {key: plan}（夹具异常也要变成失败，不静默跳过）。"""
    return {k: _plan_for(k) for k in SCENARIOS}


# ════════════════════════════════════════════════════════ 5 条契约测试


def _case_test_all_task_types_cmd_is_executable_or_empty_with_steps():
    """plan_next 返回的 cmd：要么以 python3/sh 开头，要么空 + need/manual_steps。

    防四类历史 bug：
      - 循环建议（cmd 是 status/next/resume/toolbox 且 task_type != stop）
      - 纯注释（cmd 以 # 开头）
      - 散文（cmd 非空但不以可执行前缀开头）
      - 占位符（cmd 里带 `<xxx>`，agent 还得先填空）

    实现：把每条 plan 的违规收集起来，断言**违规集合为空**（白名单已清空）。
    白名单改成空之后，这条断言等价于「每一类都合规」。
    """
    bad, seen_types = {}, set()
    for key, plan in _plans().items():
        tt = str(plan.get("task_type") or "")
        seen_types.add(tt)
        d = plan.get("detail") or {}
        v = _violations(tt, plan.get("cmd") or "", d.get("need"),
                        d.get("manual_steps"))
        if v:
            bad[key] = {"task_type": tt, "cmd": plan.get("cmd"), "violations": v}
    assert not bad, (
        "cmd 契约违规（白名单已清空，违规集合必须为空）：\n"
        + json.dumps(bad, ensure_ascii=False, indent=1))
    # 12 类里至少这 12 个规范名要真的被走到（否则这组用例在验别的分支）
    assert {"card", "analyze", "direction", "implement", "ab_test", "ablate",
            "isa", "paired", "claim", "promote", "deliver", "sediment"} <= seen_types, \
        "12 类 task_type 没有全部覆盖到：缺 %s" % sorted(
            {"card", "analyze", "direction", "implement", "ab_test", "ablate",
             "isa", "paired", "claim", "promote", "deliver",
             "sediment"} - seen_types)


def _case_test_no_circular_cmd():
    """非 stop 类的 cmd 不许是 status/next/resume/toolbox（跑完还是同一句）。"""
    bad = {}
    for key, plan in _plans().items():
        tt = str(plan.get("task_type") or "")
        hit = _circular_hit(tt, plan.get("cmd") or "")
        if hit:
            bad[key] = {"task_type": tt, "cmd": plan.get("cmd"), "hit": hit}
    assert not bad, ("非 stop 分支给出了「循环建议」cmd（执行完 next 还是同一句）：\n"
                     + json.dumps(bad, ensure_ascii=False, indent=1))
    # stop 是唯一允许用 `loop.py status` 的类 —— 显式锁住，别被"顺手统一"掉
    stop = [p for p in _plans().values() if p.get("task_type") == "stop"]
    assert stop, "夹具没有走到 stop，这条豁免没被验证"


def _case_test_no_comment_only_cmd():
    """cmd 不许以 `#` 开头（纯注释 = 复制粘贴什么也不干）。

    白名单是**显式**的：本仓当前没有任何一个 task_type 需要注释型 cmd，
    所以这里是空集。将来若真要有（例如"这一步只能人做"），必须在
    `COMMENT_CMD_ALLOWED` 里写明 task_type + 理由，而不是放松断言。
    """
    COMMENT_CMD_ALLOWED = frozenset()      # 显式白名单：现在是空的
    bad = {}
    for key, plan in _plans().items():
        tt = str(plan.get("task_type") or "")
        cmd = (plan.get("cmd") or "").lstrip()
        if cmd.startswith("#") and tt not in COMMENT_CMD_ALLOWED:
            bad[key] = {"task_type": tt, "cmd": plan.get("cmd")}
    assert not bad, ("cmd 是纯注释（复制粘贴执行 = 什么都没干）：\n"
                     + json.dumps(bad, ensure_ascii=False, indent=1))


def _case_test_no_placeholder_in_cmd():
    """cmd 不许含 `<卡>`/`<tag>`/`<skill>`/`<kernel>`/`<基线>`/`...` 这类占位符。

    占位符意味着 agent 还得先"填空"，那就不是可执行的下一步 —— 这类分支
    应当 `cmd = ""` + 结构化说明缺什么（`need` 或 `manual_steps`）。

    白名单现在是空的。历史上 isa（`<kernel>.so` / `<symbol>`）与 paired
    （`<基线>`）两处靠 `KNOWN_GAPS` 豁免，现在都已改成空 cmd + need；
    这条断言因此是**全量**的，不再有例外。
    """
    bad = {}
    for key, plan in _plans().items():
        hits = _placeholders_in(plan.get("cmd") or "")
        if hits:
            bad[key] = {"task_type": plan.get("task_type"),
                        "cmd": plan.get("cmd"), "hits": hits}
    assert not bad, ("cmd 里还有占位符（agent 要先填空才能跑）：\n"
                     + json.dumps(bad, ensure_ascii=False, indent=1))


def _case_test_cmd_prefix_is_executable():
    """非空 cmd 必须以 `python3` / `sh` / `bash` 开头。

    空 cmd 不在这条断言里（由 `test_empty_cmd_implies_need_or_manual` 管），
    但**非空且不是命令**一律不许 —— 这正是「散文」那类 bug 的特征。
    白名单现在是空的：散文没有任何豁免。
    """
    bad = {}
    for key, plan in _plans().items():
        cmd = plan.get("cmd") or ""
        if not cmd.strip():
            continue
        if not _is_executable(cmd):
            bad[key] = {"task_type": plan.get("task_type"), "cmd": cmd}
    assert not bad, ("非空 cmd 不以可执行前缀开头（散文 / 操作指引冒充命令）：\n"
                     + json.dumps(bad, ensure_ascii=False, indent=1))


def _case_test_empty_cmd_implies_need_or_manual():
    """cmd 为空时 `detail.need` **或** `detail.manual_steps` 必须非空。

    两条并列出口（见模块 docstring）：
      · `need`          我拿不到的（题面/数据/字段值）→ 找外部要
      · `manual_steps`  要你动手的（写代码/改 YAML）→ 自己干
    都没有 = agent 拿到一个「空的下一步」，它只能自己发明动作。
    """
    seen_empty = 0
    bad = {}
    for key, plan in _plans().items():
        cmd = plan.get("cmd") or ""
        if cmd.strip():
            continue
        seen_empty += 1
        d = plan.get("detail") or {}
        if not d.get("need") and not d.get("manual_steps"):
            bad[key] = {"task_type": plan.get("task_type")}
    assert not bad, ("cmd 是空的、need 和 manual_steps 也都是空的 —— "
                     "agent 会拿到空下一步：\n"
                     + json.dumps(bad, ensure_ascii=False, indent=1))
    assert seen_empty, "没有场景产出空 cmd，这条判据没被验证"
    # 两条出口都必须真的被走到（否则判据只验了一半）
    plans = _plans()
    assert any((p.get("detail") or {}).get("need") for p in plans.values()
               if not (p.get("cmd") or "").strip()), \
        "没有任何空 cmd 分支用 need —— 「拿不到」这条出口没被验证"
    assert any((p.get("detail") or {}).get("manual_steps") for p in plans.values()
               if not (p.get("cmd") or "").strip()), \
        "没有任何空 cmd 分支用 manual_steps —— 「要你动手」这条出口没被验证"


def _case_test_empty_cmd_plan_says_what_is_missing():
    """空 cmd 的分支必须**结构化**说明缺什么、缺在谁身上、落到哪。

    防的回归：把 `need` 写成一句空话（如 `["缺东西"]`）或漏掉落点 ——
    agent 拿着「需要你提供：缺东西」还是不知道下一步做什么。
    判据：need/manual_steps 非空，且**每一条**都提到落点或具体动作
    （文件路径 / 函数名 / `放到` / `写到`）；`need` 还要求 ≥2 条
    （外部输入通常不止一样：缺的字段 + 写哪里）。
    """
    bad = {}
    for key, plan in _plans().items():
        cmd = plan.get("cmd") or ""
        if cmd.strip():
            continue
        d = plan.get("detail") or {}
        need = [str(x) for x in (d.get("need") or [])]
        man = [str(x) for x in (d.get("manual_steps") or [])]
        items = need + man
        says_where = any(("放到" in x or "写到" in x
                          or "_common.py" in x or "candidates.yaml" in x
                          or "shapes.yaml" in x or "VARIANTS" in x
                          or "get_runner" in x)
                         for x in items)
        if not items or not says_where or (need and len(need) < 2):
            bad[key] = {"task_type": plan.get("task_type"), "need": need,
                        "manual_steps": man}
    assert not bad, ("空 cmd 的分支没说清「缺什么 / 落到哪」：\n"
                     + json.dumps(bad, ensure_ascii=False, indent=1))


# ════════════════════════════════════════════════════════ 结构性判据


def _case_test_card_branch_uses_playbook():
    """`card` 类有题面时，cmd 必须走 playbook 的 `op_bootstrap --from-task`。

    历史 bug：这里曾硬编码一条散文（"先放题面：… 再跑 op_bootstrap"），
    既不可执行、又绕开了 `commands.yaml`（改一处全对的那份模板）。
    """
    plans = _plans()
    cmd = plans["card/有题面"]["cmd"]
    assert "--from-task" in cmd, "建卡命令没带 --from-task：%r" % cmd
    assert "op_bootstrap" in cmd, "建卡命令没走 op_bootstrap：%r" % cmd
    assert _is_executable(cmd), "建卡命令不可执行：%r" % cmd
    # 走 playbook 的证据：commands.yaml 里确实有这条模板，且渲染结果一致
    pb = _load_instrument()
    tpl = pb.command("bootstrap_from_task",
                     bootstrap=REPO / "scripts" / "op_bootstrap.py",
                     tdir="X")
    assert "op_bootstrap" in tpl and "--from-task" in tpl, \
        "commands.yaml 缺 bootstrap_from_task 模板：%r" % tpl
    # 空 cmd 的 card 分支必须给 need（题面只能人给，不能编一条命令）
    empty = plans["card/无题面"]
    assert not (empty.get("cmd") or "").strip(), "题面缺失时不该编出命令"
    assert (empty.get("detail") or {}).get("need"), "题面缺失时必须给 need"


def _case_test_isa_cmd_binds_each_flag_to_the_right_value():
    """isa 命令的 `--expect` / `--out` 必须绑定**各自**的值。

    防的回归（2026-12-03 实测真出过）：格式串有 5 个 `%s`，实参顺序写错，
    生成 `--expect <卡>/runs/isa/isa_check.json --out v_mfma` ——
    命令**看起来**完整（L1 脚本存在、L2 `--help` rc=0 全过，因为 argparse
    只校验"有没有值"，不校验值是什么），真跑却把输出路径当指令名。
    这类错位只有语义判据抓得住，所以在这里按 flag 拆参数逐个核对。

    另外钉住 `--out` 必须是**固定**文件名：cmd 要可复制粘贴执行，同一个状态
    两次必须给同一条命令（时间戳会让它每次都变，也没法断言）。
    """
    plan = _plans()["isa/声明ISA"]
    cmd = plan["cmd"]
    assert _is_executable(cmd), cmd
    toks = shlex.split(cmd)
    # --flag value 两两成对
    pairs = {}
    i = 0
    while i < len(toks) - 1:
        if toks[i].startswith("--") and not toks[i + 1].startswith("--"):
            pairs[toks[i]] = toks[i + 1]
            i += 2
        else:
            i += 1
    assert pairs.get("--kernel") == "sym", (
        "--kernel 绑到了错的值：%r（整条：%r）" % (pairs.get("--kernel"), cmd))
    assert pairs.get("--expect") == "v_mfma", (
        "--expect 绑到了错的值：%r（整条：%r）" % (pairs.get("--expect"), cmd))
    out = pairs.get("--out") or ""
    assert out, "--out 缺失：%r" % cmd
    assert out.endswith("isa_check.json"), (
        "--out 必须是固定文件名（可复制粘贴 => 幂等），实际：%r" % out)
    assert "runs/isa" in out, "--out 没落到 runs/isa/：%r" % out
    # 目标产物必须真的在命令里（不是占位符）
    assert "tools/isa_probe.py" in toks[2] or "tools/isa_probe.py" in cmd, cmd


def _case_test_fix_branch_has_two_legitimate_shapes():
    """`fix` 是**两形态**分支，两种都合规，第三种（散文）不许回来。

    修法不是「把 fix 一刀切成空 cmd」：预检问题大部分要人改代码/改 YAML
    （没有命令），但有一类问题——缺分析层 bottleneck 记录——的修复就是
    「重跑 derive」，那是**真命令**。把这条也置空，等于让 agent 丢掉一条
    本来能自动执行的修复。

    三形态判据：
      · 有问题且**全是**分析层缺失 → cmd 必须是可执行命令（derive）
      · 否则                        → cmd 必须空 + manual_steps/need
      · 散文（非空且不是命令）       → 红（历史 bug：`看下面的 problems 逐条修`）
    """
    plans = _plans()
    assert "fix/预检不过" in plans and "fix/只缺分析层" in plans, \
        "fix 的两形态场景缺了：%s" % sorted(k for k in plans if k.startswith("fix/"))
    # 形态 A：空 cmd + manual_steps
    a = plans["fix/预检不过"]
    assert a["task_type"] == "fix", a
    assert not (a.get("cmd") or "").strip(), (
        "fix（要人改 candidates.yaml）编出了命令：%r" % a.get("cmd"))
    assert (a.get("detail") or {}).get("manual_steps"), (
        "fix 的空 cmd 形态没给 manual_steps")
    # 形态 B：真命令（重跑 derive 就是修复）
    b = plans["fix/只缺分析层"]
    assert b["task_type"] == "fix", b
    assert _is_executable(b.get("cmd") or ""), (
        "fix（只缺分析层）应该给可执行的 derive 命令：%r" % b.get("cmd"))
    assert "derive.py" in b["cmd"], (
        "fix 的分析层形态命令没指向 derive：%r" % b.get("cmd"))
    # 第三形态：散文 —— 两处都不许
    for key, p in (("fix/预检不过", a), ("fix/只缺分析层", b)):
        c = (p.get("cmd") or "").strip()
        assert not c or _is_executable(c), (
            "%s 的 cmd 是散文（既非空也不是命令）：%r" % (key, c))


def _case_test_cmd_and_step_fields_are_structurally_disjoint():
    """`need` 与 `manual_steps` 不许同时出现在同一个 plan 上。

    防的退化：两段都写一点（既"需要你提供"又"需要你动手"），
    agent 分不清是在等外部输入还是自己就能开工。真有混合情形也必须
    落到其中一条上 —— 判据是「缺的东西主要由谁补」。
    """
    bad = {}
    for key, plan in _plans().items():
        d = plan.get("detail") or {}
        if d.get("need") and d.get("manual_steps"):
            bad[key] = {"need": d["need"], "manual_steps": d["manual_steps"]}
    assert not bad, ("同一个 plan 同时给了 need 和 manual_steps（语义重复/冲突）：\n"
                     + json.dumps(bad, ensure_ascii=False, indent=1))


def _case_test_render_hides_copy_paste_block_when_cmd_empty():
    """cmd 为空时，渲染文本里**不许**出现「照做（复制粘贴即可）」。

    这是本次修法的关键一环：只把 cmd 置空、模板不动的话，渲染出来会变成
    「照做（复制粘贴即可）：」+ 一段空白 —— 等于告诉 agent"照做"一个空命令。
    正确的渲染是：整段消失，改由 need/manual_steps 说明缺什么。

    同时反向断言：非空 cmd 的分支**必须**保留那段（否则 agent 不知道要跑它）。
    """
    plans = _plans()
    bad_empty, bad_nonempty = {}, {}
    for key, plan in plans.items():
        txt = ns.render(plan)
        has_block = "照做（复制粘贴即可）" in txt
        if not (plan.get("cmd") or "").strip():
            if has_block:
                bad_empty[key] = {"task_type": plan.get("task_type"), "text": txt}
        else:
            if not has_block:
                bad_nonempty[key] = {"task_type": plan.get("task_type")}
    assert not bad_empty, ("cmd 是空的，但渲染出了「照做（复制粘贴即可）」：\n"
                          + json.dumps({k: v["task_type"] for k, v in bad_empty.items()},
                                       ensure_ascii=False, indent=1))
    assert not bad_nonempty, ("cmd 非空，但渲染里没有「照做」那段 —— "
                              "agent 不知道要执行它：\n"
                              + json.dumps(bad_nonempty, ensure_ascii=False, indent=1))
    # 两条出口的标题都必须真的渲染出来（否则字段写了但人看不见）
    need_txt = ns.render(plans["card/无题面"])
    assert "需要你提供" in need_txt, need_txt
    man_txt = ns.render(plans["implement/待做无变体"])
    assert "需要你动手" in man_txt, man_txt


def _case_test_implement_never_pretends_to_have_a_command():
    """`implement` 的「写代码」分支不许编命令；「重建状态」分支必须是真命令。

    implement 是唯一「必须模型动手」的 task_type，但它的**两个含义**要分开：

      · 写代码（实现变体 / 补 build_inputs+reference）→ 没有 shell 命令，
        契约要求 `cmd = ""` + `manual_steps`。历史 bug 是把
        「编辑 …_common.py：…」塞进 cmd，模板渲染成「照做（复制粘贴即可）」，
        agent 粘进 shell 直接报错；三处都犯过。
      · 重建状态（B5：冠军不可运行，先跑一个能跑的变体）→ **有**真命令
        （`loop.py run <能跑的变体>`），必须保持可执行，别被"统一置空"顺手改掉。
    """
    plans = _plans()
    impl = {k: p for k, p in plans.items() if p.get("task_type") == "implement"}
    assert len(impl) >= 3, "implement 的场景不足 3 个（夹具漏了？）：%s" % sorted(impl)
    write_code = {k: p for k, p in impl.items()
                  if k in ("implement/待做无变体", "implement/占位符未实现")}
    assert set(write_code) == {"implement/待做无变体", "implement/占位符未实现"}, \
        "写代码类 implement 场景缺失：%s" % sorted(impl)
    for key, plan in write_code.items():
        assert not (plan.get("cmd") or "").strip(), (
            "%s：写代码的分支编出了 shell 命令：%r" % (key, plan.get("cmd")))
        steps = (plan.get("detail") or {}).get("manual_steps")
        assert steps, "%s：没有 manual_steps —— agent 不知道要动手做什么" % key
    # B5 分支：冠军不可运行 → 跑一个能跑的变体（这是真命令，不许置空）
    b5 = plans["implement/冠军不可运行"]
    assert _is_executable(b5.get("cmd") or ""), (
        "B5（冠军不可运行）的 cmd 不是可执行命令：%r" % b5.get("cmd"))
    assert " run " in (" %s " % (b5.get("cmd") or "")), (
        "B5 的 cmd 没指向 run：%r" % b5.get("cmd"))


def _load_instrument():
    spec = importlib.util.spec_from_file_location(
        "_ns_instrument_contract", str(INSTRUMENT_PATH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_ns_instrument_contract"] = mod
    spec.loader.exec_module(mod)
    return mod


def _case_test_static_mk_cmd_construction_is_whitelisted():
    """静态：源码里每个 `return mk(...)` 的第 3 个实参（cmd）必须是白名单构造器。

    为什么还要静态判：运行时只能覆盖**造得出来**的分支。散文 cmd 可能藏在
    某个当前不可达的 else 里（历史上三次 bug 有两次就是那样），静态扫一遍
    才数得清「一共有几处 cmd 构造点、每处怎么来的」。
    """
    tree = ast.parse(NS_PATH.read_text(encoding="utf-8"))
    rows = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name) and node.func.id == "mk"):
            continue
        if len(node.args) < 3 or not isinstance(node.args[0], ast.Constant):
            continue
        tt = str(node.args[0].value)
        kind, why = _classify_cmd_expr(node.args[2])
        if kind != "ok":
            rows["%s|%s" % (tt, _cmd_signature(node.args[2]))] = why
    unexpected = {k: v for k, v in rows.items() if k not in KNOWN_STATIC_GAPS}
    assert not unexpected, (
        "源码里有 cmd 不是白名单构造器（可能是散文/注释/占位符）：\n"
        + json.dumps(unexpected, ensure_ascii=False, indent=1))
    assert len(KNOWN_STATIC_GAPS) == len(rows), (
        "KNOWN_STATIC_GAPS 与实际违规数不一致（多/少了条目）：\n"
        "实际 %s\n登记 %s" % (sorted(rows), sorted(KNOWN_STATIC_GAPS)))


def _cmd_signature(expr, limit: int = 72) -> str:
    """cmd 表达式的稳定内容签名（取最内层字面量，按 repr 去引号）。

    用途：给静态白名单做键。**不用行号** —— 源码在改，行号会漂。
    """
    def _first_str(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            return n.value
        for child in ast.iter_child_nodes(n):
            got = _first_str(child)
            if got is not None:
                return got
        return None

    txt = _first_str(expr)
    return (txt or type(expr).__name__)[:limit]


def _classify_cmd_expr(expr):
    """cmd 实参是否来自白名单构造器 → ("ok"|"gap", 说明)。"""
    if isinstance(expr, ast.Name):                       # 动态变量（card 分支）
        return "ok", ""
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
        if expr.func.id in CMD_BUILDERS:
            return "ok", ""
        return "gap", "未知构造器 %s()" % expr.func.id
    if isinstance(expr, ast.Subscript):                  # 如 _route["cmd"]
        return "ok", ""
    if isinstance(expr, ast.IfExp):                      # 分支表达式：两臂都要管
        kinds = [_classify_cmd_expr(expr.body), _classify_cmd_expr(expr.orelse)]
        for k, why in kinds:
            if k != "ok":
                return "gap", "IfExp 分支不合规：%s" % why
        return "ok", ""
    if isinstance(expr, ast.BinOp):                      # 拼接：左臂必须是命令前缀
        left = expr.left
        if isinstance(left, ast.Constant) and isinstance(left.value, str) \
                and _is_executable(left.value):
            return "ok", ""
        return "gap", "BinOp 左臂不是可执行前缀：%r" % (
            left.value if isinstance(left, ast.Constant) else type(left).__name__)
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        # 空串 = 「这一步没有可执行命令」的**显式**表达（合法形态，见模块
        # docstring 的两条出口）。判据要求它必须配 need/manual_steps ——
        # 那是运行时的 `test_empty_cmd_implies_need_or_manual` 管的，
        # 静态这一层只看「有没有把散文写进 cmd」。
        if not expr.value.strip():
            return "ok", ""
        if _is_executable(expr.value):
            return "ok", ""
        return "gap", "Constant 字面量不是命令：%r" % expr.value[:60]
    return "gap", "无法判定的表达式 %s" % type(expr).__name__


# ════════════════════════════════════════════════════════ 反向：白名单不许变成免死金牌


def _case_test_known_gaps_are_still_real():
    """`KNOWN_GAPS` 里的每一条现在**确实**还在违规；修好就该删条目。

    没有这条，白名单会腐化成「允许列表」—— 三年后没人知道哪些是真缺陷。

    现在白名单是**空的**（7 处同类缺陷已全部修完），所以本用例的断言主体
    是「空列表」；只要将来有人往里加条目，这条会立刻检查那条是否真的还在
    违规 —— 修好了忘了删就红。这就是它的作用，删掉它等于给白名单松绑。
    """
    plans = _plans()
    stale = []
    for key, why in KNOWN_GAPS.items():
        assert key in plans, "KNOWN_GAPS 里的 %r 已经没有对应场景（夹具被删？）" % key
        plan = plans[key]
        d = plan.get("detail") or {}
        v = _violations(str(plan.get("task_type") or ""),
                        plan.get("cmd") or "", d.get("need"),
                        d.get("manual_steps"))
        if not v:
            stale.append({"key": key, "was": why,
                          "cmd": plan.get("cmd")})
    assert not stale, (
        "这些已知缺陷已经修好了，请从 KNOWN_GAPS 删掉（否则白名单变成免死金牌）：\n"
        + json.dumps(stale, ensure_ascii=False, indent=1))


def _case_test_scenarios_reach_expected_type():
    """每个场景必须真的走到声明的 task_type —— 防夹具失效后"测试什么都没验"。"""
    plans = _plans()
    wrong = {}
    for key, (_fn, expect) in SCENARIOS.items():
        got = plans[key].get("task_type")
        if got != expect:
            wrong[key] = {"expect": expect, "got": got,
                          "reason": (plans[key].get("reason") or "")[:120]}
    assert not wrong, ("场景没走到预期分支（夹具失效或判定逻辑变了）：\n"
                       + json.dumps(wrong, ensure_ascii=False, indent=1))


def _case_test_stop_cmd_is_status_and_is_the_only_one():
    """stop 的 cmd 是 `loop.py status`（唯一合法），且别的类一处都不许有。"""
    plans = _plans()
    stop_cmds = [p.get("cmd") or "" for p in plans.values()
                 if p.get("task_type") == "stop"]
    assert stop_cmds, "夹具没有走到 stop"
    for c in stop_cmds:
        assert "status" in c, "stop 的 cmd 不是看状态：%r" % c
        assert _is_executable(c), "stop 的 cmd 不可执行：%r" % c
    others = {k: p.get("cmd") for k, p in plans.items()
              if p.get("task_type") != "stop"
              and _circular_hit(str(p.get("task_type") or ""), p.get("cmd") or "")}
    assert not others, "非 stop 分支出现了循环建议：\n" + json.dumps(
        others, ensure_ascii=False, indent=1)


@pytest.mark.slow
def test_module_cases():
    run_function_cases([
        ("test_all_task_types_cmd_is_executable_or_empty_with_steps", _case_test_all_task_types_cmd_is_executable_or_empty_with_steps),
        ("test_no_circular_cmd", _case_test_no_circular_cmd),
        ("test_no_comment_only_cmd", _case_test_no_comment_only_cmd),
        ("test_no_placeholder_in_cmd", _case_test_no_placeholder_in_cmd),
        ("test_cmd_prefix_is_executable", _case_test_cmd_prefix_is_executable),
        ("test_empty_cmd_implies_need_or_manual", _case_test_empty_cmd_implies_need_or_manual),
        ("test_empty_cmd_plan_says_what_is_missing", _case_test_empty_cmd_plan_says_what_is_missing),
        ("test_card_branch_uses_playbook", _case_test_card_branch_uses_playbook),
        ("test_isa_cmd_binds_each_flag_to_the_right_value", _case_test_isa_cmd_binds_each_flag_to_the_right_value),
        ("test_fix_branch_has_two_legitimate_shapes", _case_test_fix_branch_has_two_legitimate_shapes),
        ("test_cmd_and_step_fields_are_structurally_disjoint", _case_test_cmd_and_step_fields_are_structurally_disjoint),
        ("test_render_hides_copy_paste_block_when_cmd_empty", _case_test_render_hides_copy_paste_block_when_cmd_empty),
        ("test_implement_never_pretends_to_have_a_command", _case_test_implement_never_pretends_to_have_a_command),
        ("test_static_mk_cmd_construction_is_whitelisted", _case_test_static_mk_cmd_construction_is_whitelisted),
        ("test_known_gaps_are_still_real", _case_test_known_gaps_are_still_real),
        ("test_scenarios_reach_expected_type", _case_test_scenarios_reach_expected_type),
        ("test_stop_cmd_is_status_and_is_the_only_one", _case_test_stop_cmd_is_status_and_is_the_only_one),
    ])
