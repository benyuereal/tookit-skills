#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""nextstep —— 「下一步做什么」的唯一策略实现。

## 为什么要有它（2026-11-28 的结论）

我们此前假设：把 loop.py 写进 CLAUDE.md 和 hook，agent 就会用它。
实测 C 臂（toolkit-skills）收到「本插件强制」+ 五条硬规则后，仍然把
「跑 loop.py」排在自己任务清单的第 4 位（前面是"自己建基准、自己出数"）。
连续三轮、三张卡，`runs/loop/*.jsonl` 都是 0 条。

原因不是它不会协调 —— 它自己建了 5 条任务清单并排序，协调能力强得很。
原因是**我们给的是动词（status/queue/run），不是决策边**：
从 `status` 的文字里推导"该跑哪个候选"要它自己合成策略，而合成我们的
策略比执行它自己的计划贵得多。理性选择就是绕开。

所以这一层要解决的是：**把"下一步"变成一个可以直接执行的结果**，
而不是一段需要解读的状态。Claude Code 仍然是协调者（它是运行时，
我们不可能替代它），但它每次只需要问一句：

    loop.py -C <卡> next

就能拿到 {action, why, cmd}，照做即可。策略留在引擎里，认知留给模型。

## 决策顺序（为什么是这个顺序）

1. **有实测却没有下一步** → 先看地板：贴地板就收工（继续抠是浪费预算）
2. **没有可 claim 的实测** → 先跑基线（calibration）。没有基线，
   后面任何"快了 x%"都没有分母 —— 这是六步循环的第 2 步，不能跳。
3. **有可跑候选** → 跑它（六道门会再筛一遍，这里只挑"有变体"的）
4. **有候选但变体没实现** → 实现它（这是唯一必须模型做的步骤）
5. **队列空** → 出题（explore.py 从通用信号生成「拟做」）

每一步都给出**可复制的命令**，不给"你应该考虑……"这种话。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # Plugins/ops
sys.path.insert(0, str(Path(__file__).resolve().parent))       # engine/
from instrument import command as _command  # noqa: E402
from _loader import load_module as _load_module  # noqa: E402

# 建议命令里的脚本一律用绝对路径：调用者的 cwd 可能是题目工作目录，
# 不是仓库根 —— 相对路径会给出**一条跑不起来的命令**（实测 2026-11-28）。
_LOOP_PY = Path(__file__).resolve().parent / "loop.py"
_REPO = Path(__file__).resolve().parents[3]

FLOOR_STOP = 0.10          # 剩余空间低于这个就别再抠（与 advance.AT_FLOOR 同源）
MAX_LISTED = 3

# 知识层：卡作者维护的「已知最好成绩」。**不是证据**，见 read_knowledge 的说明。
KNOWLEDGE_REL = Path("knowledge") / "best_known.json"


def _load(name):
    """加载 engine/ 下的兄弟模块（key `_ns_<name>`；失败不留缓存）。"""
    return _load_module("_ns_" + name, Path(__file__).resolve().parent / (name + ".py"))


def premise_hard_problems(card: Path, cand: dict) -> list:
    """候选的**硬前提**不成立的机器判据（第二个合法 stop 理由的唯一依据）。

    与 selfdev 共用同一份判据（单一实现），只看「已经能机器断定前提不成立」的两类：
      · cost_account 判 neutral / net_negative  —— 契约 §3.1：不消耗实验轮次
      · 撞已知硬结论（split-K / persistent / combine 融合 …），带边界条件的按
        roofline.json 的 cta_per_cu 判 guard
    **缺字段不算硬前提失败**：那是「还没填」，下一轮补上即可，不该判 stop。
    """
    sd = _load("selfdev")
    if sd is None or not isinstance(cand, dict):
        return []
    cid = cand.get("id")
    if not cid:
        return []
    pre = sd.precheck_run(card, {"candidates": [cand], "refuted": [],
                                 "directions": []}, [cid])
    out = list(sd.known_refuted_problems(cand, card))
    for r in pre.get("refutations") or []:
        out.append("cost_account 判 %s：%s" % (r.get("verdict"), r.get("why")))
    return out


def implementable_variants(card: Path) -> set:
    """这张卡现在**能跑**的变体名。

    三条来源都要认（踩过：只认 VARIANTS 会把 op-fused-add-rmsnorm 的
    `fa-rms-mr2` 当不存在，因为它在 HIP_VARIANTS 里）：
      * `_common.VARIANTS`            —— 常规变体
      * `_common.HIP_VARIANTS`        —— 手写 HIP，按 so 文件名登记
      * `runs/forged/*.py`            —— 现场生成的变体
    """
    common = card / "_common.py"
    got = set()
    if common.is_file():
        src = common.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^VARIANTS\s*=\s*\(([^)]*)\)", src, re.M)
        if m:
            got |= {x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()}
        # 不收尾匹配「\n}」：单行字典会漏（实测测试夹具就是单行）。
        # 字典值里不含 }，所以第一个 } 就是收尾。
        m2 = re.search(r"^HIP_VARIANTS\s*=\s*\{(.*?)\}", src, re.M | re.S)
        if m2:
            got |= set(re.findall(r'"([^"]+)"\s*:', m2.group(1)))
    forged = card / "runs" / "forged"
    if forged.is_dir():
        got |= {p.stem for p in forged.glob("*.py")}
    return got


def read_records(card: Path) -> list:
    out = []
    d = card / "runs" / "loop"
    if not d.is_dir():
        return out
    for f in sorted(d.glob("*.jsonl")):
        try:
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    out.append(json.loads(line))
        except (OSError, json.JSONDecodeError):
            continue
    return out


def claimable(rec: dict) -> bool:
    """这条记录算不算"可 claim 的实测"。

    只认 event_isolated 口径、且真的形成了决定。`back_to_back` 永远不可 claim
    （见 loop.py 的口径说明）；`INCONCLUSIVE` 是噪声，不构成基线。
    """
    if str(rec.get("measure_mode")) != "event_isolated":
        return False
    dec = str(rec.get("decision") or "")
    return dec.startswith("ACCEPTED") or dec == "CALIBRATION_ONLY"


def rec_shape_name(rec: dict) -> str:
    """这条记录属于哪个形状（知识层按 `pub-2048` 这种名字索引）。

    账本里的 `shape` 是 ab.py 报的 dict：`_name` 是规范名，`shape` 有时是
    同一个值、有时是 `default`。优先 `_name`。
    """
    s = rec.get("shape")
    if isinstance(s, dict):
        for k in ("_name", "shape"):
            if s.get(k):
                return str(s[k])
        return ""
    return str(s or "")


def read_knowledge(card) -> dict:
    """读卡作者维护的「已知最好成绩」：`<card>/knowledge/best_known.json`。

    ## 为什么知识要单独一层（2026-12-02 的实测根因）

    C 臂的工作目录里 `runs/` 被整目录排除 —— 这对**证据**是对的：loop-evidence
    门要求本轮记录必须由本臂产生，不能白拿卡的历史账本。但排除 `runs/` 的
    同时把「这张卡已经做到 0.1824 ms」这个**知识**也删了，于是 `status` 报
    「共记录 0 条」、`next` 让 agent 去跑更慢的 `baseline-ref` 建基线。

    所以把知识单独落成 `knowledge/best_known.json`，由卡作者维护、随卡拷贝。
    边界是硬的：
      * 只用于 `status` 显示、`next` 的 why 文案与候选排序；
      * **绝不进 `calib`** —— 可 claim 记录、D4 轮次统计、claim 门只认本轮
        `runs/loop/*.jsonl`；把历史最好当成"本轮的实测"就是把没干活算成干了；
      * 读不到或格式不认识就返回 `{}`，绝不抛：status 不能因为知识文件崩掉。
    """
    p = Path(card) / KNOWLEDGE_REL
    try:
        if not p.is_file():
            return {}
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(d, dict) or d.get("schema") != 1:
        return {}                       # 版本不认识就别猜，等生成器升级
    if not isinstance(d.get("best"), dict):
        d["best"] = {}
    return d


def knowledge_best(know: dict) -> dict:
    """`{形状名: 已知最好条目}`；条目必须是 dict。"""
    return {str(k): v for k, v in ((know or {}).get("best") or {}).items()
            if isinstance(v, dict)}


def knowledge_ms(know: dict, shape: str):
    """某形状的已知最好耗时；没测过（`ms: null`）返回 None —— 不猜。"""
    e = knowledge_best(know).get(str(shape or "")) or {}
    ms = e.get("ms")
    if isinstance(ms, bool) or not isinstance(ms, (int, float)):
        return None
    return float(ms)


def floor_state(card: Path):
    """剩余空间。取不到就返回 None —— 不猜。"""
    try:
        f = _load("floor")
        fl = f.resolve(card)
        if getattr(fl, "ok", False) and isinstance(getattr(fl, "remaining", None),
                                                   (int, float)):
            return float(fl.remaining), getattr(fl, "source", None)
    except Exception:                            # noqa: BLE001
        return None
    return None


def deliverable_args() -> str:
    """如果当前目录像"题目工作目录"（有 results/），返回 `--bench-std` 片段。

    这条是为了让 agent **一条命令同时拿到账本和交付物**，不必回头研究
    `loop.py` 源码才知道怎么交差（实测：它真的回头读了 120 行源码）。
    """
    try:
        # 题目工作目录的形状：有 results/（opbench 约定）。此时同时产出
        # 交付物与报告 —— 一条命令交差，引擎才不比"自己干活"贵。
        if (Path.cwd() / "results").is_dir():
            return " --bench-std results/bench_std.json --report report.md"
    except OSError:
        pass
    return ""


def _smallest_shape(card: Path) -> tuple[str, dict]:
    """取 shapes.yaml 里元素数最小的那档，smoke 用（不碰大形状）。"""
    import re as _re
    p = card / "shapes.yaml"
    if not p.is_file():
        return "", {}
    try:
        import sys as _sys
        _sys.path.insert(0, str(_REPO / "scripts"))
        from opverify import parse_yaml
        data = parse_yaml(p.read_text(encoding="utf-8")) or {}
    except Exception:                                        # noqa: BLE001
        return "", {}
    best, best_n = "", None
    for k, v in data.items():
        params = dict((v or {}).get("params") or {})
        n = 1
        for x in params.values():
            if isinstance(x, int) and x > 0:
                n *= x
        if best_n is None or n < best_n:
            best, best_n = k, n
    return best, dict((data.get(best) or {}).get("params") or {})


def smoke_adapter(card: Path, variant: str) -> tuple[list, list]:
    """**真的把 adapter 跑一次**（CPU、最小形状），返回 (checks, problems)。

    为什么必须真跑：`implementable_variants` 只看名字在不在 VARIANTS 里。
    新建卡（op_bootstrap）的 `build_inputs()` / `reference()` 是按设计留的
    NotImplementedError 占位符，于是 `next` 会给出"直接执行不会失败"的
    自信结论，而第一次 `run` 必然炸在 build_inputs（实测 2026-11-28）。
    模型据此会认为引擎坏了，转回手搓测量 —— 闭环就断在这里。
    """
    checks, problems = [], []
    common = card / "_common.py"
    if not common.is_file():
        return checks, ["缺 _common.py"]
    import importlib.util
    import sys as _sys
    tag = "_smoke_%s" % abs(hash(str(card)))
    spec = importlib.util.spec_from_file_location(tag, str(common))
    m = importlib.util.module_from_spec(spec)
    _sys.path.insert(0, str(card))
    try:
        spec.loader.exec_module(m)
    except Exception as e:                                   # noqa: BLE001
        return checks, ["_common.py 都 import 不了：%s: %s" % (type(e).__name__, e)]
    if not hasattr(m, "build_inputs"):
        # 老卡/测试夹具可能只有 VARIANTS + get_runner，没有 build_inputs。
        # 这时不做 smoke（没有可验证的输入构造），保持向后兼容。
        return checks, []
    _key, params = _smallest_shape(card)
    try:
        try:
            inp = m.build_inputs(params, seed=0, device="cpu")
        except TypeError:
            inp = m.build_inputs(params, seed=0)
        checks.append("build_inputs() 可执行（形状 %s，CPU）" % (_key or "?"))
    except NotImplementedError:
        return checks, ["`build_inputs()` 还是 bootstrap 的占位符 —— "
                        "这是 op-optimize 六步的第 2 步，必须先按真实分布实现"]
    except Exception as e:                                   # noqa: BLE001
        return checks, ["build_inputs() 跑不起来：%s: %s" % (type(e).__name__, e)]
    if not variant or variant == "ref-heavy":
        try:
            runner = m.get_runner(variant, **(m.runner_kwargs(params)
                                             if hasattr(m, "runner_kwargs") else {}))
            args = inp[:-1] if isinstance(inp[-1], dict) else inp
            runner(*args)
            checks.append("reference/get_runner(%r) 可执行" % variant)
        except NotImplementedError:
            problems.append("`reference()` 还是 bootstrap 的占位符 —— "
                            "先补真实数学（正确性的唯一锚），再跑实验")
        except Exception as e:                               # noqa: BLE001
            problems.append("reference/get_runner(%r) 跑不起来：%s: %s"
                            % (variant, type(e).__name__, e))
    else:
        checks.append("库变体 %r 未做 CPU smoke（需要 GPU/后端）" % variant)
    return checks, problems


def preflight(card: Path, cand: dict) -> dict:
    """这一条候选**能不能直接跑**。返回 {"ok": bool, "checks": [...], "problems": [...]}。

    复用 loop.py 自己的六道门函数 —— 不在这里另写一套判据（那正是本仓反复
    在消灭的"两份口径"）。跑在 1 秒内，不碰 GPU。
    """
    checks, problems = [], []
    v = cand.get("variant")
    vs = implementable_variants(card)
    if v and v in vs:
        checks.append("变体 %r 已实现（VARIANTS / HIP_VARIANTS / forged 三处之一）" % v)
    else:
        problems.append("变体 %r 不在可跑清单里（当前可跑：%s）"
                        % (v, ", ".join(sorted(vs)[:6]) or "无"))
    bench = card / (cand.get("_bench") or "bench/ab.py")
    if bench.is_file():
        checks.append("适配器 %s 存在" % bench.name)
    else:
        problems.append("缺适配器 %s" % bench)
    # 真的把 adapter 跑一次：名字在 VARIANTS 里 ≠ 能跑（占位符 reference
    # 会在这里被抓出来，而不是等第一次 run 炸掉）。
    try:
        _c, _p = smoke_adapter(card, str(v or ""))
        checks.extend(_c)
        problems.extend(_p)
    except Exception as e:                                   # noqa: BLE001
        problems.append("adapter smoke 自身失败：%s: %s" % (type(e).__name__, e))
    try:
        loop = _load("loop")
        cands = _load("card").load_candidates(card)
        for fn, label in (("bottleneck_problems", "瓶颈归因"),
                          ("done_when_problems", "done_when"),
                          ("budget_problems", "方向预算")):
            f = getattr(loop, fn, None)
            if f is None:
                continue
            try:
                kw = {"tags": {cand.get("id")}}
                if fn == "bottleneck_problems":
                    kw["card"] = card
                probs = f(cands, **kw)
            except TypeError:
                probs = f(cands)
            if probs:
                problems.extend("%s：%s" % (label, p) for p in probs[:2])
            else:
                checks.append("六道门·%s 通过" % label)
    except Exception as e:                       # noqa: BLE001
        problems.append("门禁自检跑不起来（%s: %s）—— 不能保证会跑通" % (type(e).__name__, e))
    return {"ok": not problems, "checks": checks, "problems": problems}


def plan_next(card_dir, limit: int = MAX_LISTED) -> dict:
    """算出下一步。返回 {action, why, cmd, detail}，action ∈

        report     已有交付物但缺 report.md（硬交付物）——**先补它，别开新一轮**
        run        跑一个已有变体的候选
        implement  实现一个还没有变体的候选（唯一必须模型做的步骤）
        explore    队列空了，从通用信号出题
        baseline   还没有可 claim 的实测，先跑基线
        stop       已贴地板或已收敛，别再做
    """
    card = Path(card_dir).resolve()
    cid = card.name
    cardio = _load("card")
    cands = cardio.load_candidates(card)
    recs = read_records(card)
    know = read_knowledge(card)          # 知识层：只做提示/排序，**不是证据**
    variants = implementable_variants(card)

    pending = [c for c in cands.get("candidates") or []
               if isinstance(c, dict) and str(c.get("status", "pending")) == "pending"]
    proposed = [c for c in cands.get("candidates") or []
                if isinstance(c, dict) and str(c.get("status")) == "proposed"]
    refuted = cands.get("refuted") or []
    # 证据只认本轮账本。**knowledge 绝不能进 calib** —— 它一旦进来，D4 轮次
    # 统计/claim 就会把「卡的历史」算成「本臂本轮的工作」。
    calib = [r for r in recs if claimable(r)]

    # ---- 知识层（卡作者维护的已知最好）----
    # 用途只有两个：`status` 显示、`next` 的 why 与候选排序。
    # 它与 ① 的 stop 判据**无关**（见下面的注释）。
    known = knowledge_best(know)
    best_round = None
    for r in calib:
        _ms = r.get("cand_ms")
        if isinstance(_ms, bool) or not isinstance(_ms, (int, float)):
            continue
        if best_round is None or _ms < best_round["cand_ms"]:
            best_round = r
    known_variants = {str(e.get("variant")) for e in known.values()
                      if e.get("variant")}

    def _kn_pair():
        """第一个有数值的已知形状：(形状名, ms, variant)；没有返回 None。"""
        for _s, _e in known.items():
            if knowledge_ms(know, _s) is not None:
                return _s, knowledge_ms(know, _s), (_e.get("variant") or "历史实现")
        return None

    def _kn_note():
        """「本轮 vs 卡内已知」的一句话。只进 why，不改变任何判定。"""
        if not known:
            return ""
        if best_round is not None:
            shape = rec_shape_name(best_round)
            kms = knowledge_ms(know, shape)
            cur = best_round.get("cand_ms")
            if kms is None or not isinstance(cur, (int, float)):
                return ""
            if float(cur) <= kms:
                return ""                  # 已追平/超过历史，不用提醒
            e = known.get(shape) or {}
            return ("本轮最好 %.4f ms 还不如卡内已知 %.4f ms（%s）—— "
                    "别把它当成起点" % (float(cur), kms,
                                     e.get("variant") or "历史实现"))
        pair = _kn_pair()
        if pair is None:
            return ""
        _s, _kms, _kvar = pair
        return ("本轮还没有可 claim 的实测，但卡内已知最好 %s = %.4f ms（%s），"
                "别从零建基线" % (_s, _kms, _kvar))

    _kn = _kn_note()

    base = {"card": cid, "n_records": len(recs), "n_claimable": len(calib),
            "n_pending": len(pending), "n_proposed": len(proposed),
            "n_refuted": len(refuted)}

    def mk(action, why, cmd, **kw):
        d = dict(base, action=action, why=why, cmd=cmd, detail=kw)
        return d

    # ⓪ 硬交付物缺失优先于一切：有 bench_std 但没 report.md → 先补报告。
    # 2026-12-02 实测：C 臂交付后说了三次"先写 report"(12:28:55/12:30:09/12:38:28)，
    # 一次没写，最后 2 分 8 秒在等模型响应被 SIGKILL。而 next 的 action 里
    # 根本没有 report —— 工具链从没催过它。
    _wdir = Path.cwd()
    _bs = _wdir / "results" / "bench_std.json"
    _rp = _wdir / "report.md"
    if _bs.is_file() and not _rp.is_file():
        _best = max((r for r in calib if r.get("cand_ms")),
                    key=lambda r: -r["cand_ms"], default=None)
        _tag = (_best or {}).get("tag") or "<tag>"
        return mk(
            "report",
            "已有交付物（results/bench_std.json）但**没有 report.md** —— "
            "报告和数字并列是硬交付物，缺它按未完成。先补，再谈优化。"
            + ((" " + _kn) if _kn else ""),
            "python3 -I <skill根>/Plugins/ops/engine/loop.py -C %s run %s "
            "--report report.md --deliver results/bench_std.json" % (card, _tag),
            required=["report.md"], missing=["report.md"])

    # ① 已有实测 → 看地板
    #
    # **stop 只由地板决定，与知识层无关**（2026-12-02 明确）：knowledge 记的是
    # 「卡的历史最好」，本轮没超过它只说明还没追平历史，不说明已经收敛。
    # 把「没超过 knowledge」写成 stop 判据，会把「该继续干」判成「收工」——
    # stop 是"贴地板"，不是"没提升"，这是两件事。所以这里保持原判据：
    # 只有 floor_state 的剩余空间 < FLOOR_STOP 才停，knowledge 不参与。
    if calib:
        fs = floor_state(card)
        if fs is not None:
            remaining, src = fs
            base["remaining"] = remaining
            base["floor_source"] = src
            if remaining < FLOOR_STOP:
                return mk("stop",
                          "剩余空间 %.3f < %.2f（地板来源 %s）：继续抠的收益低于测量噪声"
                          % (remaining, FLOOR_STOP, src),
                          _command("status", loop=_LOOP_PY, card=card))

    # ② 有可跑候选 → 直接跑。**跑出来的第一条记录本身就是基线**，
    #    不需要先"补一条 calibration 再跑"（那会把能跑的东西降级成准备工作）。
    # 已经跑过（账本里有同一 variant 的记录）的候选不再重复跑 ——
    # 否则校准候选永远 pending，`next` 会无限次让你 run 同一条（实测 2026-11-28）。
    done_variants = {str(r.get("tag")) for r in recs if r.get("tag")}
    premise_rejected = []                  # (cand, [硬前提问题])，第二个 stop 用
    runnable = []
    for c in pending:
        probs = premise_hard_problems(card, c)
        if probs:
            premise_rejected.append((c, probs))
            continue
        if c.get("variant") in variants and str(c.get("variant")) not in done_variants:
            runnable.append(c)
    if runnable:
        # 已知最好的变体优先：卡里有历史成绩时，先复现历史最好，再谈新候选。
        # 排序键第一项表达「这个变体在不在卡内已知最好里」，第二项仍是 priority。
        runnable.sort(key=lambda c: (0 if str(c.get("variant")) in known_variants
                                     else 1, c.get("priority", 99)))
        c = runnable[0]
        more = [x.get("id") for x in runnable[1:limit]]
        _why = ("有 %d 条候选的变体已实现且可跑；先跑优先级最高的那条"
                "（跑完引擎会自己判定并记账，不需要你再解释结果）" % len(runnable))
        if calib:
            if _kn:
                _why = _why + " " + _kn
        elif known and _kn_pair():
            _ks, _kms, _kvar = _kn_pair()
            _why = ("本轮还没有可 claim 的实测，但卡内已知最好 %s = %.4f ms（%s）"
                    "—— 别从零建基线：直接跑这条已实现的候选，先复现历史最好"
                    % (_ks, _kms, _kvar))
        else:
            _why = ("还没有任何可 claim 的实测，而这条候选的变体已经实现 —— "
                    "直接跑它，第一条记录就是基线")
        _rounds = int((cands.get("defaults") or {}).get("rounds") or 3)
        _pf = preflight(card, c)
        if not _pf["ok"]:
            # 预检不过就别让它去试 —— 直接把问题写出来，省一轮失败。
            # 占位符 reference/build_inputs 是**第 2 步没做**，不是"跑之前
            # 再检查一下"，必须单独说清楚，否则模型会以为引擎坏了。
            if any("占位符" in p for p in _pf["problems"]):
                return mk("implement",
                          "这张卡还没完成 op-optimize 的**第 2 步**："
                          "`build_inputs()` / `reference()` 还是 bootstrap 的占位符。"
                          "把它们补成真实实现，引擎才有可信的测量与判据。",
                          "编辑 %s/_common.py：实现 build_inputs() 与 reference()"
                          % card,
                          tag=c.get("id"), variant=c.get("variant"),
                          problems=_pf["problems"])
            return mk("fix",
                      "这条候选还不能跑，预检发现 %d 个问题（见下）。先照修，"
                      "修完再 next" % len(_pf["problems"]),
                      "看下面的 problems 逐条修",
                      tag=c.get("id"), variant=c.get("variant"),
                      problems=_pf["problems"])
        return mk("run", _why,
                  _command("run", loop=_LOOP_PY, card=card,
                           tag=c.get("id"), extra=deliverable_args()),
                  tag=c.get("id"), variant=c.get("variant"), also=more,
                  expect_seconds="约 %d-%d 秒（%d 轮 × event 计时；"
                                 "若这张卡的变体要现场编译 HIP，首次可能 2-5 分钟）"
                                 % (5 * _rounds, 30 * _rounds, _rounds),
                  produces=["`%s/runs/loop/<日期>.jsonl` 追加一条记录"
                            "（含判定：ACCEPTED_*/REJECTED_*/CALIBRATION_ONLY）" % card.name,
                            "`results/bench_std.json`（命令里带了 --bench-std 时）",
                            "`op-atlas/cards/<id>.yaml` 的 t_actual_us 被写回"],
                  self_checks=_pf["checks"],
                  on_failure=["rc=2：六道门拒绝了 —— 看输出最后三行，它会说"
                              "是哪道门（方向预算/瓶颈归因/done_when/天花板）",
                              "rc=1：A/B 失败 —— 通常是变体缺编译产物或库 import 失败，"
                              "看 `variant=... 跳过: ...` 那行",
                              "任何失败都**不要自己手搓测量**：跑完再 `next` 一次，"
                              "它会给出新的下一步"])

    # ③ 候选在、变体没实现 → 实现它（唯一必须模型做的步骤）
    todo = [c for c in pending if c.get("variant") not in variants
            and not premise_hard_problems(card, c)]
    for c in pending:
        if c.get("variant") not in variants and premise_hard_problems(card, c) \
                and all(x[0].get("id") != c.get("id") for x in premise_rejected):
            premise_rejected.append((c, premise_hard_problems(card, c)))
    if todo:
        todo.sort(key=lambda c: c.get("priority", 99))
        c = todo[0]
        want = c.get("variant") or ("auto-" + str(c.get("id")))
        return mk("implement",
                  "候选 %r 已登记但变体 %r 不可用 —— 这是唯一必须你来做的步骤："
                  "把它实现出来并登记进 _common.VARIANTS，之后 loop.py 接管度量与判定"
                  % (c.get("id"), want) + ((" " + _kn) if _kn else ""),
                  "编辑 %s/_common.py：把 %r 加进 VARIANTS 并给 get_runner 加分支"
                  % (card, want),
                  tag=c.get("id"), variant=want,
                  spec={"direction": c.get("direction"), "expect": c.get("expect"),
                        "hypothesis": c.get("hypothesis") or c.get("note")})

    # ④ 只有「拟做」 → 挑一条实现
    if proposed:
        ids = [c.get("id") for c in proposed[:limit]]
        return mk("implement",
                  "队列里只有 %d 条「拟做」（还没有变体）；挑一条实现出来" % len(proposed)
                  + ((" " + _kn) if _kn else ""),
                  "编辑 %s/_common.py：实现 %s 并把 status 改成 pending + 补 variant"
                  % (card, ", ".join(str(x) for x in ids)),
                  candidates=ids)

    # ④.5 **第二个合法 stop 理由**（V4.1 §3.12 / EXECUTION-PLAN §10）：
    # 「没有前提成立的候选，不为填满预算制造改动」。
    # 判据不是「队列空了」（那给出题），而是「还有待做/拟做，但它们的前提
    # 机器判定不成立」—— 这时硬凑方向只是把预算花在已知会输的地方。
    if premise_rejected and not runnable and not todo and not proposed:
        _lines = []
        for c, probs in premise_rejected[:MAX_LISTED]:
            _lines.append("%s：%s" % (c.get("id"), probs[0]))
        base["n_premise_rejected"] = len(premise_rejected)
        return mk("stop",
                  "没有前提成立的候选（%d 条全部硬前提不成立）—— "
                  "不为填满预算制造改动：%s"
                  % (len(premise_rejected), "；".join(_lines)),
                  _command("status", loop=_LOOP_PY, card=card),
                  premise_rejected=[{"id": c.get("id"), "problems": p}
                                    for c, p in premise_rejected[:MAX_LISTED]],
                  self_checks=["修完前提（cost_account / 换掉撞硬结论的改法）后再 next；"
                               "引擎不会为了跑满预算替你生成低价值方向"])

    # ⑤ 全空 → 出题
    return mk("explore",
              "队列空了（待做 0、拟做 0）。从通用信号（roofline/带宽/占用率/LDS）出题，"
              "生成的是「拟做」——还要你实现才能跑，这不是死胡同"
              + ((" " + _kn) if _kn else ""),
              _command("explore", repo=_REPO, card=card))


_TEMPLATE = (Path(__file__).resolve().parents[1]
             / "instrument" / "prompts" / "next_step.md")
_FRAGMENT_RE = re.compile(r"^<!-- (\w+) -->\n(.*?)(?=^<!-- \w+ -->|\Z)",
                          re.M | re.S)
_PLACEHOLDER_RE = re.compile(r"\{\{(\w+)\}\}")


def _fragments() -> dict:
    """`next_step.md` 的命名片段（`<!-- name -->` 分隔）。

    可选段落（self_checks/problems/...）在没有条目时必须**整段消失**，而
    `{{key}}` 替换只能把值换成空串、删不掉它周围的标题文字 —— 所以标题与
    条目前缀也留在模板里，按名字取片段后再填动态条目。占位符语义与
    `instrument.render` 相同（`{{key}}`，缺失渲染成空串）。
    """
    text = _TEMPLATE.read_text(encoding="utf-8")
    return {m.group(1): m.group(2).strip("\n")
            for m in _FRAGMENT_RE.finditer(text)}


def _fill(tpl: str, **ctx) -> str:
    return _PLACEHOLDER_RE.sub(lambda m: str(ctx.get(m.group(1), "")), tpl)


def _block(frags: dict, title: str, item_tpl: str, items) -> str:
    """一段「空行 + 标题 + 缩进条目」；items 为空就整段消失。

    先套模板前缀再筛空串（与旧实现一致：前缀非空，所以原始空条目仍会
    渲染成一行「  ✓ 」而不是被丢掉）。
    """
    items = [x for x in (_fill(frags[item_tpl], item=str(v))
                         for v in (items or [])) if x]
    if not items:
        return ""
    return "\n\n" + _fill(frags[title], items="\n".join(items))


def _status_line(plan: dict) -> str:
    tail = ("  remaining=%s" % plan["remaining"]) if "remaining" in plan else ""
    return ("当前状态：记录 %d 条（可 claim %d）/ 待做 %d / 拟做 %d / 已判死 %d%s"
            % (plan.get("n_records", 0), plan.get("n_claimable", 0),
               plan.get("n_pending", 0), plan.get("n_proposed", 0),
               plan.get("n_refuted", 0), tail))


def render(plan: dict) -> str:
    """人读渲染。**第一行必须是下一步**，因为 agent 常常只读一行就行动。

    文本全在 `instrument/prompts/next_step.md`（按 `<!-- name -->` 分片段）；
    这里只把动态条目拼成各段，空段传空串（模板里自然消失）。
    """
    act = plan.get("action")
    frags = _fragments()
    label = frags.get("label_" + str(act))
    label = _fill(label) if label is not None else str(act)
    d = plan.get("detail") or {}
    also = d.get("also")
    spec = {k: v for k, v in (d.get("spec") or {}).items() if v}
    spec_body = "\n".join(
        _fill(frags["spec_item"], key="%-12s" % (k,), value=str(v)[:160])
        for k, v in spec.items())
    ctx = dict(
        label=label,
        action=act,
        why=plan.get("why", ""),
        cmd=plan.get("cmd", ""),
        self_checks=_block(frags, "self_checks", "check_item",
                           d.get("self_checks")),
        problems=_block(frags, "problems", "problem_item", d.get("problems")),
        expect=("\n\n" + _fill(frags["expect"], value=d["expect_seconds"])
                if d.get("expect_seconds") else ""),
        produces=_block(frags, "produces", "bullet_item", d.get("produces")),
        on_failure=_block(frags, "on_failure", "bullet_item",
                          d.get("on_failure")),
        also=("\n\n" + _fill(frags["also"],
                             items=", ".join(str(x) for x in also))
              if also else ""),
        spec=("\n\n" + _fill(frags["spec"], items=spec_body) if spec else ""),
        status_line=_status_line(plan),
    )
    return _fill(frags["main"], **ctx)
