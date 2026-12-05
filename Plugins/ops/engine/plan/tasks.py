# -*- coding: utf-8 -*-
"""任务产物判定：card/题面定位、冠军/claim/promotion、ablate/isa/paired、性能目标。

P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。
"""
from __future__ import annotations

import re
from pathlib import Path

from plan.common import (CARD_FILES,
    _decisions,
    _exists,
    _jsonl_records,
    _load,
    _need,
    _num,
    _read_json,
    _rel)
from plan.roofline import (_show_num)
from plan.state import (knowledge_best,
    read_knowledge)



def card_problems(card) -> list:
    """card 任务的下游产物（卡骨架）缺哪些。"""
    return [f for f in CARD_FILES if not _exists(Path(card) / f)]


#: 题面文件名（`op_bootstrap --from-task` 只认这两个）。
_TASK_DEF_FILES = ("definition.json", "workload.jsonl")

#: 祖先扫描深度上限：`card.parents[: _TASKS_SCAN_MAX_UP + 1]`（5 个祖先）。
#: **硬上限，不做无限向上遍历**。臂里卡在 `<attempt>/skill/Plugins/ops/skills/<卡>/`，
#: 从 card.parent 数起 `skills(0)→ops(1)→Plugins(2)→skill(3)→<attempt>(4)`，
#: 第 4 层正好是臂根 —— 那里才有 `tasks/`。
_TASKS_SCAN_MAX_UP = 4

#: `tasks/` 下不当题面的目录（产物/噪声）。`.` 开头的由 `startswith(".")` 挡。
_TASKS_SKIP_DIRS = frozenset({"runs", "results", "scratch", "node_modules"})


def _task_def_files(d) -> list:
    """目录里有哪些题面文件（固定顺序 `definition.json`, `workload.jsonl`）。"""
    return [f for f in _TASK_DEF_FILES if _exists(Path(d) / f)]


def _norm_task_name(name) -> str:
    """名字归一：小写、`_`→`-`、去掉 `op-` 前缀（卡名常带、题名不带）。"""
    s = str(name or "").strip().lower().replace("_", "-")
    return s[3:] if s.startswith("op-") else s


def _name_hits_card(task_dir, card) -> bool:
    """题名与卡名是否**互含**（容忍 `op-` 前缀 / 档位后缀差异）。"""
    t, c = _norm_task_name(Path(task_dir).name), _norm_task_name(Path(card).name)
    return bool(t and c and (t in c or c in t))


def _task_dirs_under(root) -> list:
    """`<root>/tasks/*/` 里**能当题面输入**的子目录（跳过噪声，**不递归**）。

    ## 为什么门槛是 `definition.json` 而不是「两个文件有其一」

    `op_bootstrap.read_task()` 无条件读 `definition.json`（`workload.jsonl`
    里只有形状档位，算子定义/容差/family 全在 definition 里）。只认
    `workload.jsonl` 的目录会让调用方给出一条**必然崩掉**的
    `--from-task`（实测 `FileNotFoundError: definition.json`）——
    比"没有题面"更糟：它会消耗预算去跑一条注定失败的命令。

    真实 opbench 臂里 `tasks/<题名>/` 恰好**只有** `workload.jsonl` +
    `task.md`（`harness/launch.py` 的 `TASK_INPUT_FILES` 白名单故意不放
    definition.json，因为它算答案侧）。所以那种目录**不算**题面目录 ——
    宁可返回 `(None, [])` 让调用方说"需要题面"，也不给假命令。

    `workload.jsonl` 缺席**不**影响入选（题面可能只给了定义），此时返回
    `(dir, ["definition.json"])`，与卡根分支的既有语义一致。
    """
    try:
        subs = sorted((Path(root) / "tasks").iterdir())
    except OSError:                       # 没有 tasks/ 或没权限
        return []
    out = []
    for sub in subs:
        try:
            if not sub.is_dir():
                continue
        except OSError:                   # 坏链接
            continue
        if sub.name in _TASKS_SKIP_DIRS or sub.name.startswith("."):
            continue
        if _exists(sub / "definition.json"):
            out.append(sub)
    return out


def _pick_task_dir(dirs, card):
    """多个 `tasks/*/` 命中时的取舍（**先名字，后 mtime**）：

    1. 名字对得上卡的优先 —— 臂根 `tasks/` 里可能躺着历史/调试留下的别的题，
       mtime 谁新纯属运气，名字才是判据；
    2. 否则取题面文件 **mtime 最新的**（目录 mtime 不可靠，看文件）。
    """
    if not dirs:
        return None
    named = [d for d in dirs if _name_hits_card(d, card)]

    def _key(d):
        ts = []
        for f in _task_def_files(d):
            try:
                ts.append((Path(d) / f).stat().st_mtime)
            except OSError:
                pass
        return max(ts) if ts else 0.0
    return max(named or list(dirs), key=_key)


def task_definition_dir(card):
    """建卡任务的题面目录 → (目录, 题面文件清单)。

    扫描顺序（**找到就返回**）：

      1. 卡根        `<卡>/definition.json` —— `op_bootstrap --from-task` 就地建卡
      2. cwd 根      `<cwd>/definition.json` —— opbench 的题目工作目录
      3. `<cwd>/tasks/*/`                   —— **opbench 臂的布局**：题面在
                     `tasks/<题名>/`，卡在 `skill/.../skills/<卡>/`，cwd 是臂根
      4. `<卡祖先>/tasks/*/`                —— cwd 不是臂根时的兜底（深度见
                     `_TASKS_SCAN_MAX_UP`）

    多个 `tasks/*/` 命中：名字含任务 id 的优先，否则 mtime 最新（`_pick_task_dir`）。
    扫到的子目录必须带 `definition.json`（理由见 `_task_dirs_under`）。

    边界：**只找到一个文件也返回**（`definition.json` 有、`workload.jsonl` 缺 →
    `(目录, ["definition.json"])`），缺哪个由调用方判。都没有 → `(None, [])`。
    """
    card = Path(card)
    for d in (card, Path.cwd()):                             # ①② 老行为
        got = _task_def_files(d)
        if got:
            return d, got

    d = _pick_task_dir(_task_dirs_under(Path.cwd()), card)   # ③ 臂布局
    if d is not None:
        return d, _task_def_files(d)

    # ④ 卡祖先兜底。用 resolve() 后的路径，避免相对卡路径的 parents 到 "." 就停。
    for anc in card.resolve().parents[:_TASKS_SCAN_MAX_UP + 1]:
        if anc == anc.parent:                                # 到根了
            break
        d = _pick_task_dir(_task_dirs_under(anc), card)
        if d is not None:
            return d, _task_def_files(d)
    return None, []


def paired_control_problem(card, cands, tag, control) -> tuple:
    """paired 的 control 能不能当**对照组**？返回 (problem, need)。

    problem 为 "" 表示可以用。两类问题（都 fail-closed：不编命令）：
      · 没有 `defaults.base` —— `--control` 的值补不出来（既有行为，保留）；
      · control 与 candidate 解析到**同一个变体** —— 配对没有对象（死锁 A）。
        注意 tag 可能是候选 id（`c1`）而 control 是变体名（`v1`），反过来也可能；
        所以两边都先解析成**变体名**再比，不能只比字符串。
    """
    if not control:
        return ("candidates.yaml 没有 defaults.base —— paired 的 --control "
                "没法自己补出来",
                _need("对照组变体名（这次要跟哪个基线比）",
                      "写到：%s 的 defaults.base" % _rel(Path(card).name,
                                                       "candidates.yaml")))
    def _variant_of(x):
        """候选 id → variant；已经是变体名就原样返回。"""
        for c in ((cands or {}).get("candidates") or []):
            if isinstance(c, dict) and str(c.get("id")) == str(x):
                return str(c.get("variant") or "")
        return str(x)

    ctrl_v = _variant_of(control)
    cand_v = _variant_of(tag)
    if ctrl_v and cand_v and ctrl_v == cand_v:
        return ("control %r 与 candidate %r 解析到同一个变体 %r —— 配对没有对象"
                % (control, tag, ctrl_v),
                _need(
                    "**另一个**对照组变体（与候选 %r 不同的实现）" % cand_v,
                    "写进：%s 的 defaults.base（当前值 %r 与候选同源，不能用）"
                    % (_rel(Path(card).name, "candidates.yaml"), control),
                    "或者：把另一个基线实现登记成一个变体"
                    "（%s 的 VARIANTS）再把它写成 defaults.base" % "candidates.yaml",
                ))
    return "", []


# ---------------------------------------------------------------- 死锁 C 判据
#
# ★ 2026-12-03 死锁 C：「全新卡永远拿不到第一个冠军」。
#
# 现象：新卡 knowledge 为空、只有题面基线；v1 快 40% 却被 `_downgrade_decision`
# 降级成 `ACCEPTED_VS_TASK_BASELINE`（防假胜利，**设计正确**）→ `champion_of()`
# 返回 None → ablate/isa/promote/deliver/sediment 全部不可达。
#
# 根因不是降级判据错，是**缺一个「首轮冠军」的合法口径**：全新卡根本不存在
# 「当前最强」可比，要求它先赢一个不存在的东西 = 永远起不了步。
#
# 修法（C1 + C3 组合）：
#   · C1  `has_current_best()` False 时（= 卡里没有可当参照的当前最强），
#         `is_first_champion()` 通过**四道记录级判据**的记录可以当冠军；
#   · C3  即使 C1 不通过，`plan_next` 也必须给出**明确的 blocked_by**
#         说清「需要先确立当前最强」，而不是让后半段静默不可达。
#
# **语义边界（写死在这里，评审就盯这一段）**：
#   首轮冠军**只用于让 nextstep 的冠军链起步**。它不改变：
#     · `is_accepted()`            —— 弱基线判定仍然**不是**真接受；
#     · promote                    —— `can_promote()` 的 ④' 仍然拒绝弱基线记录；
#     · distill/knowledge          —— 采纳规则不经过这里；
#     · atlas / 方法状态 / standings；
#   而 `deliver`/`sediment` 的产物仍按原判据生成，只是**入口可达了**。

#: 首轮冠军必须完整的五元组键（与 `scripts/tools/distill_knowledge.py::FIVE_KEYS`
#: 同一口径）。缺一格就不能当冠军 —— 与「口径不全的数不进知识/交付物」同原则。
FIVE_KEYS = ("caliber_sha256", "impl_sha256", "sclk_mhz", "contention",
             "denominator_variant")


def five_tuple_missing(rec: dict) -> list:
    """记录的五元组缺哪些格。空 list = 完整。**不补不猜**。"""
    five = (rec or {}).get("five_tuple")
    if not isinstance(five, dict):
        return list(FIVE_KEYS)
    return [k for k in FIVE_KEYS if five.get(k) in (None, "")]


def current_best_card(card, know=None) -> dict | None:
    """knowledge 里的**当前最强**（跨档位取最小 ms）：`{variant, ms, shape}` 或 None。

    `has_current_best()` 只回答「有没有」；这个函数回答「是谁、多少」——
    因为 nextstep 的 why/blocked_by 要说清 agent 该跟谁比（不说具体值，
    agent 只能回去读 knowledge，等于把判断又推回给它）。
    """
    if know is None:
        know = read_knowledge(card)
    best = None
    for shape, e in knowledge_best(know).items():
        ms = (e or {}).get("ms")
        if not _num(ms):
            continue
        if best is None or float(ms) < best["ms"]:
            best = {"variant": str((e or {}).get("variant") or "?"),
                    "ms": float(ms), "shape": shape}
    return best


def has_current_best(card, know=None) -> bool:
    """这张卡**有没有**可当「当前最强」的参照？

    判据只有一条来源（宁缺毋滥）：`knowledge/best_known.json` 里有**带数值**的
    最好成绩。理由：
      · `defaults.base` 是题面基线，不是「当前最强」（它正是被降级的那个分母）；
      · `runs/loop/base.json` 是引擎晋升的基线 —— 但晋升只发生在冠军链里，
        全新卡不会有它；有它就说明曾经有过冠军，不由本函数负责；
      · knowledge 的 `ms: null` 是「未测」，**不是** 0（本仓一贯口径）。

    读不到/格式不认识 → False（fail-closed：不能当首轮冠军）。
    """
    return current_best_card(card, know) is not None


def is_first_champion(rec: dict) -> bool:
    """这条**弱基线**记录能否当「首轮冠军」（★ 死锁 C 的 C1）。

    四道记录级判据，缺一不可 —— 任一条不过就 False（fail-closed）：

      ① 判定名在白名单里（`decisions.is_first_champion_decision`）：
         目前只有 `ACCEPTED_VS_TASK_BASELINE`；将来新加的 `ACCEPTED_VS_*`
         默认不能（要显式加进 decisions 的白名单，一处评审）。
      ② 五元组完整：口径不全的数不能当冠军，正如不能进知识/交付物。
      ③ `significant is True`：噪声里的「快」不是冠军。
      ④ `acc_ok is True`：没有精度证据不能当冠军（**这就是防假胜利的那一条**）。

    `cand_ms < base_ms` 这一条**不在这里判**：降级判定 `ACCEPTED_VS_TASK_BASELINE`
    本身已经蕴含「显著快于题面基线」（它是 `decide()` 判出 ACCEPTED 后降级的）。
    在这里重算一遍 3×MAD 会变成第二份判据实现 —— 本仓已多次因两份判据漂移出事。
    """
    dec = _decisions()
    d = str((rec or {}).get("decision") or "")
    if d == "" or not dec.is_first_champion_decision(d):
        return False
    if five_tuple_missing(rec):
        return False          # ②
    if rec.get("significant") is not True:
        return False          # ③
    if rec.get("acc_ok") is not True:
        return False          # ④
    return True


def first_champion_of(recs) -> dict | None:
    """弱基线记录里能当**首轮冠军**的那一条（按 cand_ms 取最快）。

    与 `champion_of()` 严格分开：它**不**放宽 `champion_of` 的判据，
    只在「没有真正冠军」时给冠军链一个起步点（见模块级注释的语义边界）。
    """
    best = None
    for r in recs or []:
        if not isinstance(r, dict):
            continue
        if not is_first_champion(r):
            continue
        ms = r.get("cand_ms")
        if not _num(ms):
            continue
        if best is None or float(ms) < float(best.get("cand_ms")):
            best = r
    return best


def need_current_best(card) -> list:
    """C3：冠军链被弱基线记录堵住时的**结构化需求**（写 `detail.need`）。

    只写「缺什么 / 落到哪」，**不写瓶颈/该改哪里**（不泄题）。
    """
    name = Path(card).name
    return _need(
        "本卡「当前最强」的参照 —— 账本里只有 %s 记录（只赢题面基线，"
        "不是当前最强），没有它冠军链不能起步"
        % _decisions().WEAK_BASELINE_DECISION,
        "补法：给 %s 写 %s 里某个档位的 ms + variant（卡作者核定的历史最好），"
        "或在候选变体真的赢过 current best 后再跑一次"
        % (name, _rel(name, "knowledge", "best_known.json")),
        "判据：knowledge 里该档位的 ms 是数值（null = 未测，不算已知最强）")


def champion_of(recs) -> dict | None:
    """冠军 = 账本里**最快的一条 ACCEPTED 记录**。

    判据是记录字段（decision 前缀 + cand_ms），不是 agent 自称。
    `ACCEPTED_NUMERICS_PENDING_E2E` 也算已接受（数对了、端到端还没测），
    但 claim/promote 会按记录里的字段继续卡五元组，不会白放过。
    """
    best = None
    for r in recs or []:
        if not isinstance(r, dict):
            continue
        if not _decisions().is_accepted(r.get("decision")):
            continue
        ms = r.get("cand_ms")
        if isinstance(ms, bool) or not isinstance(ms, (int, float)):
            continue
        if best is None or float(ms) < float(best.get("cand_ms")):
            best = r
    return best


def _candidate_of(cands, tag):
    """按候选 id 找候选；找不到再按**变体名**找一次（不猜，只做反查）。

    为什么需要第二跳（2026-12-04 修）：账本记录的 `tag` 是**变体名**
    （`loop.py cmd_run` 把 `v["tag"]` 写进记录），而候选 id ≠ 变体名在真卡里
    是常态（15 张卡里 11 张有这种候选，例：`p1-layout-pack` → `impl-x`）。
    原来只按 id 比 → 冠军链拿到 `cand=None` → 候选上声明的 `isa_expect` /
    `isa_target` / `isa_kernel` **被静默丢弃**，`isa` 分支结构性不可达
    （复核：`_candidate_of` 的唯一调用点是冠军链 3152 行）。
    这与 `paired_control_problem::_variant_of` 已有的「id → variant」反查同一语义。
    """
    cs = [c for c in ((cands or {}).get("candidates") or []) if isinstance(c, dict)]
    for c in cs:
        if str(c.get("id")) == str(tag):
            return c
    for c in cs:
        if c.get("variant") and str(c.get("variant")) == str(tag):
            return c
    return None


def _methods_trace_hint(card, methods) -> str:
    """给 ablate 的 implement 提示：方法名在源码里找不到痕迹时提一句。

    **只是提示，不改变动作**。词形匹配不可靠 —— 实测 op-silu-mul 的
    `fusion.single_pass` 是真的（消融测出贡献 58.4%），但 `fusion`/`single`/
    `pass` 这几个词在源码里一个也搜不到。所以它只能提醒 agent
    「先核对 methods 是不是模板占位」，不能据此判死。
    """
    import re as _re
    card = Path(str(card))
    try:
        blob = "\n".join(
            p.read_text(encoding="utf-8", errors="replace")
            for pat in ("*.py", "kernels/*", "dev/*", "baselines/*")
            for p in card.glob(pat) if p.is_file()
        ).lower()
    except OSError:
        return ""
    if not blob:
        return ""
    miss = []
    for m in methods or []:
        mid = str((m or {}).get("id") or "").strip()
        if not mid:
            continue
        words = [w for w in _re.split(r"[._\-]+", mid.lower()) if len(w) >= 4]
        if words and not all(w in blob for w in words):
            miss.append(mid)
    if not miss:
        return ""
    return ("⚠ 注意：%s 在卡内源码里找不到词形痕迹 —— 若它们其实是模板占位"
            "（不是冠军的真实改动），就造不出「删掉它」的消融件；"
            "先核对 `methods:` 段再动手。"
            % "、".join("`%s`" % x for x in miss))


def ablate_state(card, tag) -> dict:
    """ablate 的下游：`<卡>/runs/ablate/*.jsonl` 里有没有**该冠军**的归因记录。"""
    recs = _jsonl_records(card, "ablate")
    hits = [r for r in recs
            if str(r.get("champion") or r.get("tag") or "") == str(tag)]
    # ★ 死锁6 修复（2026-12-03）：**「没有归因」≠「归因完成」**。
    # `loop.py ablate` 在 all_missing 时（attribution 全 None）照样写 champion 字段，
    # 于是这里判 done=True → 直接跳 promote，把"没做归因"当成"做完了"。
    # 现在要求：命中记录里必须有 measurable_n > 0（真的测到了至少一项消融）。
    measurable = []
    for r in hits:
        n = r.get("measurable_n")
        if n is None:
            # 老记录没有这个字段：用 attribution 非空兜底
            att = r.get("attribution") or {}
            n = sum(1 for v in att.values() if isinstance(v, (int, float))) if isinstance(att, dict) else 0
        try:
            if int(n) > 0:
                measurable.append(r)
        except (TypeError, ValueError):
            continue
    # ★ 2026-12-04 修：**删掉"有记录但没冠军字段 ⇒ done"的兜底**。
    #
    # 原实现：
    #     done = bool(measurable) or bool(recs and not any(r.get("champion") for r in recs))
    # 第二个条件的本意是「老记录格式没写 champion，也算跑过归因」。但实测它把
    #     {"measurable_n": 0}
    # 判成 done=True —— **明明一项都没测到**，却因为"没有 champion 字段"被当成完成。
    # 这正是 `docs/judgment/JUDGMENT-TABLE.md` 行 11 明令禁止的「把没做归因当做完了」。
    #
    # 为什么可以直接删（不是收紧）：`loop.py ablate` 写的记录**一律带 champion**
    # （全仓 `runs/ablate/` 0 个 jsonl，但代码路径上 `_ablate_record` 必写该字段）；
    # 真有"没 champion 的老记录"时，它也无法证明是**这个冠军**的归因 ——
    # 拿它给任意 tag 背书，等于用无关证据宣布完成。
    #
    # 现在只有一条路径能 done：命中记录里 measurable_n > 0（真的测到了）。
    done = bool(measurable)
    return {"done": done, "records": len(recs), "hits": len(hits),
            "measurable_n": len(measurable),
            "reason": ("已有 %d 条可测消融记录" % len(measurable)) if measurable else
                   ("runs/ablate 有 %d 条记录但**没有一项真正测到**（all_missing）"
                    % len(hits) if hits else
                    ("runs/ablate 有 %d 条记录，但没有冠军 %r 的" % (len(recs), tag)
                     if recs else "runs/ablate 为空"))}


def isa_state(card, cand, rec) -> dict:
    """isa 的判据：候选/记录**声明了** isa_expect 才要求 ISA 证据（不猜）。

    声明位置：run 记录的 `isa_expect` 字段 > candidates.yaml 候选的 `isa_expect`。
    下游产物：`<卡>/runs/isa/*.json`（isa_probe --json 的落盘产物）。

    **判据是「目录里有 ≥1 个 .json」而不是「目录存在」**（2026-12-03 二修）：
    目录存在可以被任何一方顺手 mkdir 出来（plan_next 自己就干过），一旦如此，
    「问一次下一步」就等于「ISA 证据凭空出现」—— 伪完成比死锁更糟。
    没有声明 → 不适用（不把"没声称 ISA 优化"的候选硬拉去反汇编）。
    """
    declared = rec.get("isa_expect") if isinstance(rec, dict) else None
    if not declared and isinstance(cand, dict):
        declared = cand.get("isa_expect")
    if not declared:
        return {"applicable": False, "done": True, "declared": None}
    _isa_dir = Path(card) / "runs" / "isa"
    done = _isa_dir.is_dir() and bool(list(_isa_dir.glob("*.json")))
    return {"applicable": True, "done": done, "declared": declared,
            "reason": "" if done else
                   "候选声明了 isa_expect=%r，但 runs/isa/ 没有证据" % (declared,)}


def paired_state(card, tag) -> dict:
    """paired 的下游：`<卡>/runs/paired/*.jsonl` 里有没有该候选的配对记录。"""
    recs = _jsonl_records(card, "paired")
    hits = [r for r in recs if str(r.get("candidate") or "") == str(tag)
            or str(r.get("candidate_variant") or "") == str(tag)]
    return {"done": bool(hits), "records": len(recs), "hits": len(hits)}


def claim_state(rec) -> tuple:
    """该记录 claim PASS 没有 → (bool, reasons)。

    判据来源：记录里有 `claim` 字段（审计产物）就以字段为准；没有就调
    `loop.claim_gate()`（**claim 的唯一实现**，不在这里重写一份五项判据）。
    """
    v = (rec or {}).get("claim")
    if isinstance(v, str):
        ok = v.strip().upper().startswith("PASS")
        return ok, ([] if ok else [v])
    if isinstance(v, dict):
        ok = str(v.get("verdict") or "").strip().upper() == "PASS"
        return ok, ([] if ok else [str(x) for x in (v.get("reasons") or [])])
    loop_mod = _load("loop")
    if loop_mod is None:
        return False, ["claim 判据（loop.claim_gate）加载失败"]
    try:
        ok, reasons = loop_mod.claim_gate(rec)
    except Exception as e:                                   # noqa: BLE001
        return False, ["claim 判据跑不起来：%s: %s" % (type(e).__name__, e)]
    return bool(ok), list(reasons)


def promotion_state(card, tag) -> dict:
    """promote 的下游：冠军是不是已经是当前基线。

    三个产物任一成立即算晋升完成（都是 `loop.py promote` 真会写的）：
      `<卡>/candidates.yaml` 的 `defaults.base`、`<卡>/baseline_history.yaml`
      最后一条的 `to.variant`、`<卡>/runs/loop/base.json`。
    """
    cur = ((_load("card").load_candidates(card) or {}).get("defaults") or {}).get("base") \
        if _load("card") is not None else None
    hist = []
    try:
        import yaml as _y
        p = Path(card) / "baseline_history.yaml"
        if p.is_file():
            d = _y.safe_load(p.read_text(encoding="utf-8")) or []
            hist = d if isinstance(d, list) else []
    except Exception:                                        # noqa: BLE001
        hist = []
    last_to = ((hist[-1] or {}).get("to") or {}).get("variant") if hist else None
    if cur and str(cur) == str(tag):
        return {"done": True, "how": "candidates.yaml defaults.base", "base": cur}
    if last_to and str(last_to) == str(tag):
        return {"done": True, "how": "baseline_history.yaml 最后一条", "base": cur}
    bj = _read_json(Path(card) / "runs" / "loop" / "base.json")
    if bj and str(bj.get("base") or bj.get("source_tag") or "") == str(tag):
        return {"done": True, "how": "runs/loop/base.json", "base": cur}
    return {"done": False, "how": "", "base": cur, "n_history": len(hist)}


# ══════════════════════════════════════════════════════════════════
# 性能目标门（★ 2026-12-05 业主口径：跑赢基线不是交付判据）
# ══════════════════════════════════════════════════════════════════
#
# 真实失败：`op-moe-layer-l1` 第 7 轮，2400s 预算只跑 1232s、76 轮对话 2 条实测，
# 以「交付完成」收工；而同一份 roofline 上 achieved_tf/achievable_tf = 41.9%，
# 目标 0.70。**收工判据只看「交付物在不在」，从没看过「性能够不够」**。
#
# 目标本身由 `engine/perf_targets.py` 从该卡的 roofline + contract + shapes 推
# （阈值复用 opt_matrix，不在这里写常数）。


def perf_targets_state(card):
    """该卡的性能目标评估（`perf_targets.evaluate`）；不可用返回 None。"""
    pt = _load("perf_targets")
    if pt is None:
        return None
    try:
        return pt.evaluate(card)
    except Exception:                                        # noqa: BLE001
        return None


def _perf_gate(card) -> tuple:
    """收工门：`(blocked, why, ev)`。blocked=True ⇒ **不许 stop**。

    四种结论（判据全在 `perf_targets`，这里只做分类）：
      · `short`   → blocked，why 写明**还差多少**（带宽/算力/达成率各差几个 pt）
      · `ceiling` → 允许 stop，why=「已到物理极限，停止」
      · `met`     → 允许 stop，why=「达标：…」
      · `unknown` → 允许 stop，why=「目标不可判定（缺 X）」——
        **不拿未知当未达标**（会把缺数据的卡永久锁死），也**不拿未知当达标**
        （文案写清缺哪个字段）。
    """
    pt = _load("perf_targets")
    if pt is None:
        return False, "性能目标模块不可用（engine/perf_targets.py）—— 按原判据收工", {}
    try:
        blocked, why, ev = pt.gate(card)
    except Exception as e:                                   # noqa: BLE001
        return False, "性能目标评估失败（%s: %s）—— 按原判据收工" % (
            type(e).__name__, str(e)[:80]), {}
    return bool(blocked), str(why), (ev if isinstance(ev, dict) else {})


def _r4(x):
    """比例 → 4 位小数（进 plan detail；None 原样，不把未知写成 0）。"""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return round(float(x), 4)


def _pdump(ev) -> dict:
    """性能目标的**紧凑快照**（进 `plan["detail"]` / `--json`，不塞整个 metrics）。"""
    if not ev:
        return {}
    return {"verdict": ev.get("verdict"), "m": ev.get("m"),
            "targets": {k: _r4(v) for k, v in (ev.get("targets") or {}).items()},
            "actual": {k: _r4(v) for k, v in (ev.get("actual") or {}).items()},
            "short": list(ev.get("short") or []),
            "unknown": list(ev.get("unknown") or [])}


def _perf_steps(card, ev) -> list:
    """「继续压」要动手做什么 —— 全部来自卡片自己的数据，不写通用鸡汤。"""
    steps = []
    up = str((ev or {}).get("upgrade_path") or "").strip()
    if up:
        steps.append("① 按 roofline 的升级路径改**结构**（不是再调参）：%s" % up[:400])
    if (ev or {}).get("ceiling_tf") is not None:
        steps.append("② 当前结构上限 %s TF（%s）—— 结构不动就上不去；"
                     "换结构后必须重测，2 CTA/CU 档没有实测，不许线性外推"
                     % (_show_num((ev or {}).get("ceiling_tf")),
                        (ev or {}).get("ceiling_kind") or "ceiling"))
    try:
        om = _load("opt_matrix")
        rec = om.recommend_stage(card) if om is not None else {}
        acts = [a for a in (rec.get("actions") or []) if a.get("id")][:2]
        if acts:
            steps.append("③ 传统矩阵当前该做 %s：%s" % (
                rec.get("stage") or "?",
                "；".join("%s（%s）" % (a["id"], str(a.get("name") or ""))
                          for a in acts)))
    except Exception:                                        # noqa: BLE001
        pass
    steps.append("④ 在 candidates.yaml 加一条候选（写 `level`/`direction`/`means`），"
                 "再跑 `loop.py run <tag>` 拿新的引擎实测；改口径不算")
    return steps


def _perf_need(ev) -> list:
    """目标不可判定的项 → 「需要你提供」的东西（补数据，不是补一句话）。"""
    out = []
    for x in ((ev or {}).get("unknown") or [])[:3]:
        out.append("补数据：%s（缺它这一项目标不可判定）" % x)
    return out
