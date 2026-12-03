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
## 2026-12-02 扩成 12 类 task_type 判定器（ARCH-COORDINATOR §3）

上面那套 7 类 action 是 11-28 的结论，只覆盖了「跑哪条 / 实现哪条 / 出题」。
实测 C 臂真实会话只走到 12 个分支里的 5 个（implement/ab_test/claim/deliver/
direction）—— 因为 `plan_next()` 从不建议 card/analyze/ablate/isa/paired/promote/
sediment，agent 自然不会做。

现在照 `docs/ARCH-COORDINATOR.md` §3 的 12 类 task_type 重写判定顺序，
每个分支都返回 `task_type` + `upstream` + `downstream` + `blocked_by`
（老字段 `action`/`why`/`cmd` 保留，`action` = task_type 的兼容别名）。
判据一律是**产物存在性**（roofline 的 layer / candidates 状态 / runs/loop 的
记录与 decision / claim 字段 / bench_std.json / knowledge），不是猜：

    stop → card → analyze → direction → implement → ab_test
         → ablate/isa → paired → claim → promote → deliver → sediment → 回到①

两个硬闸门：
  · `analyze`：缺 roofline.json、或 layer=measured/unknown → 禁止往下走；
  · `ab_test`：变体没实现（upstream 缺失）→ 只能 implement，不许跳步跑实验。

"""
from __future__ import annotations

import json
import re
import shlex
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



def _decisions():
    """判定字符串的唯一解释处（`engine/decisions.py`）。

    为什么不直接 `startswith("ACCEPTED")`：`ACCEPTED_VS_TASK_BASELINE`
    （只赢了题目基线）也以 ACCEPTED 开头，但它**不是**真接受。
    混用它会让「假胜利」从冠军层漏回来（2026-12-02 实测）。
    """
    return _load("decisions")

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
    return _decisions().is_accepted_or_calibration(dec)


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


# ---------------------------------------------------------------- 12 类 task_type
#
# 2026-12-02：`plan_next()` 原本只判 7 类 action（report/run/implement/explore/\
# baseline/stop/fix），缺 card/analyze/direction/ablate/isa/paired/claim/promote/
# sediment 8 类 —— C 臂真实会话只走到 5/12 分支的根因就在这里：nextstep 不会
# 建议 analyze/ablate/claim，agent 自然不会做。
#
# 扩法照 docs/ARCH-COORDINATOR.md §3：**每个 task_type 声明三件事**
# （消费哪个产物 / 命令 / 产出哪个产物），判定规则只有两条：
#   ① 上游产物不存在 → 该 task 不可达（blocked_by 非空，不许跳步）
#   ② 下游产物已存在且有效 → 该 task 已完成（不重复做）
# 所有判据都从仓库事实算（文件/记录/字段），不靠 agent 猜。
#
# 判定顺序（ARCH §3，不可乱）：
#   stop 检查 → card 检查 → analyze 检查 → 按产物缺失顺序走
#   ③ direction ④ implement ⑤ ab_test ⑥ ablate/isa ⑦ paired ⑧ claim
#   ⑨ promote ⑩ deliver ⑪ sediment ⑫ 都齐了 → 回到 ①

#: 12 类 task_type 的规范名（顺序 = docs/ARCH-COORDINATOR.md §3 表顺序）。
TASK_TYPES = ("card", "analyze", "direction", "implement", "ab_test", "ablate",
              "isa", "paired", "claim", "promote", "deliver", "sediment")

#: 旧 `action` 字段的兼容别名。**老字段不能删**：`loop.py cmd_next` 的退出码、
#: `cmd_status` 的标签表、报告模板都按老名字写死。新判定器内部一律用 task_type，
#: 出口再映射回老名字（老名字没有的新类，action == task_type）。
ACTION_ALIAS = {"ab_test": "run", "direction": "explore", "deliver": "report"}

#: `render()` 的人读标签。`instrument/prompts/next_step.md` 是共享模板，只登记了
#: 7 个老 action 的 label_* 片段；新类缺片段时用这张表兜底（不改模板文件）。
_LABELS = {
    "card": "建卡", "analyze": "补分析", "direction": "定方向",
    "implement": "实现变体", "ab_test": "跑实验", "ablate": "消融归因",
    "isa": "ISA 证据", "paired": "配对复测", "claim": "审计五项",
    "promote": "晋升基线", "deliver": "交付报告", "sediment": "沉淀知识",
    "stop": "停止", "fix": "修预检问题",
}

#: 卡骨架（task_type=card 的下游产物）。缺任何一个就说明卡还没建好。
#: 只列**跑 nextstep 必需**的三件；variants/shapes/contract 由 op_bootstrap
#: 一起产出，但老卡/夹具可能没有，不拿来当"卡不存在"的判据（会误伤）。
CARD_FILES = ("candidates.yaml", "_common.py", "bench/ab.py")

#: 12 类里各命令用到的脚本（绝对路径：调用者 cwd 不一定是仓库根）。
_DERIVE_PY = _REPO / "Plugins" / "ops" / "skills" / "op-roofline" / "derive.py"
_ISA_PROBE = _REPO / "scripts" / "isa_probe.py"
_DISTILL = _REPO / "scripts" / "distill_knowledge.py"


def _q(x) -> str:
    """shell 转义（命令要能直接复制执行 -> 含空格的卡路径必须引起来）。"""
    return shlex.quote(str(x))


def _loop_cmd(card, *args) -> str:
    """生成一条 `python3 -I <loop.py> -C <卡> <args...>` 命令。"""
    return " ".join(["python3", "-I", _q(_LOOP_PY), "-C", _q(card)]
                    + [str(a) for a in args])


def _rel(cid, *parts) -> str:
    """卡相对产物名（`<卡>/roofline.json` 口径，给 upstream/downstream 用）。"""
    return "/".join((str(cid),) + tuple(str(p) for p in parts))


def _exists(p) -> bool:
    try:
        return Path(p).exists()
    except OSError:
        return False


def _read_json(p) -> dict:
    try:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _jsonl_records(card, sub) -> list:
    """读 `<卡>/runs/<sub>/*.jsonl`（ablate/paired/isa 这类旁路证据）。"""
    out = []
    d = Path(card) / "runs" / sub
    if not d.is_dir():
        return out
    for f in sorted(d.glob("*.jsonl")):
        try:
            lines = f.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def card_problems(card) -> list:
    """card 任务的下游产物（卡骨架）缺哪些。"""
    return [f for f in CARD_FILES if not _exists(Path(card) / f)]


def task_definition_dir(card):
    """建卡任务的题面目录 → (目录, 题面文件清单)。

    先看卡目录（`op_bootstrap --from-task` 可以就地建卡），再看 cwd（opbench 的
    题目工作目录）。都没有返回 (None, []) —— 这时 card 任务的上游缺失。
    """
    defs = ("definition.json", "workload.jsonl")
    for d in (Path(card), Path.cwd()):
        got = [f for f in defs if _exists(d / f)]
        if got:
            return d, got
    return None, []


#: A2 自洽门识别的资源名（叙述口径）。PMC 侧的 `likely_limiter` / 驻留数也
#: 归一到这几个短名，两边才能比。只认这 5 个：pmc_crosscheck 目前只对
#: LDS/VGPR 给驻留数，HBM/L2/occupancy 是叙述里常见的「背锅候选」——
#: agent 会照叙述走，所以它们也要能判矛盾。
_ROOFLINE_RESOURCES = ("lds", "vgpr", "hbm", "l2", "occupancy")

#: 资源名别名 → 短名（pmc_tools/derive/叙述各写各的：lds / lds_bytes / shared…）。
_RESOURCE_ALIAS = {
    "lds": "lds", "lds_bytes": "lds", "lds_bytes_pmc": "lds",
    "lds_bytes_model": "lds", "shared": "lds", "shared_memory": "lds",
    "smem": "lds", "vgpr": "vgpr", "vgprs": "vgpr", "arch_vgpr": "vgpr",
    "arch_vgpr_pmc": "vgpr", "register": "vgpr", "registers": "vgpr",
    "hbm": "hbm", "dram": "hbm", "l2": "l2", "l2_cache": "l2",
    "occupancy": "occupancy", "occupancy_limit": "occupancy",
}

#: blocked_by / selfcheck_why 文案里的写法。
_RESOURCE_LABEL = {"lds": "LDS", "vgpr": "VGPR", "hbm": "HBM",
                   "l2": "L2", "occupancy": "occupancy"}

#: 从叙述里抓资源名。**不要求尾边界**：真实文件里写的是 `LDS32KB`
#: （S 后面直接跟数字，`\bLDS\b` 抓不到），漏抓等于自洽门失效。
_RESOURCE_RE = re.compile(r"(?i)(?<![a-z0-9_])(lds|vgpr|hbm|l2|occupancy)")


def _pmc_num(x):
    """PMC 计数字段 → 数值；缺失/布尔/非数 → None（**不是 0**）。"""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return int(x) if float(x).is_integer() else x


def _show_num(x) -> str:
    """数值 → 文案写法；缺字段写 `?`（未知不是 0）。"""
    return "?" if x is None else str(x)


def _norm_resource(name) -> str:
    """资源名归一：`LDS` / `lds_bytes_pmc` / `shared` → `lds`。

    不认识的保留小写原文（调用方再判断认识不认识），空值 → ""。
    """
    s = str(name or "").strip().lower().replace("-", "_")
    if not s:
        return ""
    s = _RESOURCE_ALIAS.get(s, s)
    if s in _ROOFLINE_RESOURCES:
        return s
    for tok in _ROOFLINE_RESOURCES:               # 兜底：`vgpr_limit` 这类组合名
        if tok in s:
            return tok
    return s


def _narrated_resources(roof: dict) -> list:
    """叙述句里说的 limiter 资源（按出现顺序去重）。

    只扫 agent 真正会照做的那两句：`layer_why` 与 `ceiling.upgrade_path`。
    `binding` 是分类字段、不是「谁把驻留卡住」的叙述，不参与。
    一句资源名都没有 → []：老 roofline / 纯数值叙述都可能这样，**不能当矛盾**。
    """
    ceiling = roof.get("ceiling")
    texts = [roof.get("layer_why"),
             ceiling.get("upgrade_path") if isinstance(ceiling, dict) else None]
    out = []
    for t in texts:
        if not isinstance(t, str):
            continue
        for m in _RESOURCE_RE.finditer(t):
            r = _norm_resource(m.group(1))
            if r and r not in out:
                out.append(r)
    return out


def _pmc_real_limiter(pmc: dict, narrated: list) -> tuple:
    """PMC 判的真实 limiter → (短名|None, 依据|"", 驻留数 dict, 备注)。

    **`likely_limiter` 优先**：它是 pmc_tools 直出的判据；驻留数只是「按单个
    资源算的上限」，真去推一遍容易和 PMC 打架。只有它缺了才用
    `min(residency_by_lds, residency_by_vgpr)` 对应的资源；并列时取叙述里
    点到的那个（否则 lds）——并列的两个资源都是 limiter，不能因为排序把
    agent 的说法误判成矛盾。
    """
    resid = {"lds": _pmc_num(pmc.get("residency_by_lds")),
             "vgpr": _pmc_num(pmc.get("residency_by_vgpr"))}
    likely = _norm_resource(pmc.get("likely_limiter"))
    if likely:
        return likely, "likely_limiter", resid, ""
    known = [(k, v) for k, v in resid.items() if v is not None]
    if not known:
        return (None, "", resid,
                "pmc_crosscheck 既没 likely_limiter 也没 residency_by_lds/vgpr")
    low = min(v for _, v in known)
    tied = [k for k, v in known if v == low]
    pick = next((k for k in tied if k in narrated), tied[0])
    return pick, "residency_min", resid, ""


def roofline_selfcheck(card) -> dict:
    """A2 自洽门：同一份 roofline.json 里「叙述说的 limiter」vs「PMC 说的」。

    真案例（op-moe-layer-l1，2026-12-02）：叙述写「LDS 64KB 把驻留卡在 1」，
    同文件 `pmc_crosscheck` 却写 `lds_bytes_pmc=32768` / `residency_by_lds=2` /
    `residency_by_vgpr=1` / `likely_limiter="vgpr"`。agent 照叙述压 tile（降
    LDS）→ 实测慢 63.7% / 87.8%（0.3004 / 0.5687 ms）。所以这里做成**机器门**，
    矛盾就 blocked_by，而不是再补一句「请以后注意」。

    返回字段（**恒定存在**，供 status / plan_next 直接消费）：
      · real_limiter:  PMC 判的真实 limiter（lds/vgpr/hbm/l2/occupancy）；
                       pmc_crosscheck 缺失/没数 → None
      · selfcheck:     "ok"（自洽）/ "mismatch"（矛盾）/ "unknown"（没数据可比）
      · blocked_by:    矛盾时的中文阻断理由（str；自洽/未知 → ""）
      · selfcheck_why: 判据说明（status 展示 / 排障用）

    向后兼容：老 roofline 没有 pmc_crosscheck → 不阻塞、selfcheck="unknown"。
    """
    out = {"real_limiter": None, "selfcheck": "unknown", "blocked_by": "",
           "selfcheck_why": ("roofline.json 没有 pmc_crosscheck（老文件/未做 PMC "
                             "对账），无数据可比，不阻塞")}
    roof = _read_json(Path(card) / "roofline.json")
    pmc = roof.get("pmc_crosscheck")
    if not isinstance(pmc, dict) or not pmc:
        return out
    narrated = _narrated_resources(roof)
    limiter, basis, resid, note = _pmc_real_limiter(pmc, narrated)
    out["real_limiter"] = limiter
    if not limiter or limiter not in _ROOFLINE_RESOURCES:
        # PMC 给了判据但认不出来（例如 none/balanced）：不猜、不阻塞
        out["selfcheck_why"] = note or (
            "pmc_crosscheck 的 limiter=%r 不在已知识别表里，跳过对账" % limiter)
        return out
    label = _RESOURCE_LABEL.get(limiter, limiter.upper())
    if not narrated:
        out["selfcheck_why"] = (
            "叙述（layer_why/ceiling.upgrade_path）里没提到资源名，无法与 PMC "
            "对账（PMC: %s，依据 %s）" % (label, basis))
        return out
    said = "/".join(_RESOURCE_LABEL.get(r, r.upper()) for r in narrated)
    if limiter in narrated:
        out.update(selfcheck="ok",
                   selfcheck_why="叙述与 PMC 一致：limiter=%s（PMC 依据：%s）"
                                 % (label, basis))
        return out
    out.update(
        selfcheck="mismatch",
        blocked_by=("roofline 自相矛盾（叙述说 %s，PMC 说 %s；residency_by_lds=%s "
                    "residency_by_vgpr=%s），先修 derive/重跑分析"
                    % (said, label, _show_num(resid["lds"]),
                       _show_num(resid["vgpr"]))),
        selfcheck_why=("layer_why/ceiling.upgrade_path 指向 %s，但 pmc_crosscheck "
                       "的 likely_limiter/residency 判 %s" % (said, label)))
    return out


def roofline_state(card) -> dict:
    """analyze 的产物判据：roofline.json 存在 + layer 是**能往下走**的枚举。

    layer/launch 几何的判据**只有一份实现**（`engine/selfdev.py::diagnose`），
    这里只把它的返回值翻译成「分析做完没有」，不重写第二份判据。
    特别地：`layer=measured/unknown` 一律不许往下走（hygon：「null 是未知，
    不是 0」），返回 done=False + 补分析命令。

    A2 自洽门（2026-12-03）：同一份文件里 layer_why/upgrade_path 的叙述与
    pmc_crosscheck 的实测判据可能打架，agent 会照叙述走（实测慢 63.7%/87.8%）。
    这里把 `roofline_selfcheck` 的 selfcheck/real_limiter/blocked_by **并进
    所有返回路径**（done=False 也带，status 不用按分支拼字段），不改返回类型。
    """
    p = Path(card) / "roofline.json"
    sc = roofline_selfcheck(card)
    if not p.is_file():
        return dict({"done": False, "reason": "missing_file", "layer": None,
                     "why": "缺 %s（分析层没产出：binding/layer/天花板都没有）"
                            % "roofline.json"}, **sc)
    sd = _load("selfdev")
    if sd is None:
        return dict({"done": False, "reason": "selfdev_missing", "layer": None,
                     "why": "engine/selfdev.py 加载不了，无法判 layer"}, **sc)
    try:
        diag = sd.diagnose(card)
    except Exception as e:                                   # noqa: BLE001
        return dict({"done": False, "reason": "diagnose_error", "layer": None,
                     "why": "读 roofline.json 失败：%s: %s"
                            % (type(e).__name__, e)}, **sc)
    if not diag.get("ok"):
        return dict({"done": False,
                     "reason": diag.get("reason") or "layer_invalid",
                     "layer": diag.get("layer"), "diag": diag,
                     "why": diag.get("why") or "roofline.json 的 layer 不可用"},
                    **sc)
    return dict({"done": True, "reason": "ok", "layer": diag.get("layer"),
                 "diag": diag, "why": diag.get("why") or ""}, **sc)


def _first_shape(card) -> str:
    """shapes.yaml 的第一个档位名（derive 的 --shape 要它）。没有就返回 ""。"""
    try:
        shapes = _load("card").load_shapes(card) or {}
    except Exception:                                        # noqa: BLE001
        shapes = {}
    if isinstance(shapes, dict) and shapes:
        return str(next(iter(shapes)))
    return ""


def _derive_model(card) -> str:
    """卡该用哪个 derive 模型。

    ① contract.yaml 的 op 在 `engine/floor.py::DERIVE_MODEL` 里登记过 → 用它
       （同一份映射，不在这里另写第二张表）；
    ② 没登记（例如 moe 这类新 family）→ 走 derive 的「模型 + -C 卡 --shape」
       通用入口，模型名用 grouped-gemm（唯一支持 -C 读 roofline_inputs.json 的
       per-card 模型；gate_check 的提示词用的也是它）。选错模型会在 derive
       里报参数不匹配，不会静默出错数。
    """
    try:
        contract = _load("card").load_contract(card) or {}
        op = str(contract.get("op") or "")
        fd = _load("floor")
        model = (getattr(fd, "DERIVE_MODEL", {}) or {}).get(op)
        if model:
            return str(model)
    except Exception:                                        # noqa: BLE001
        pass
    return "grouped-gemm"


def analyze_cmd(card) -> str:
    """补分析命令：derive.py <模型> -C <卡> --shape <第一档形状>。"""
    model = _derive_model(card)
    shape = _first_shape(card)
    extra = " -C %s" % _q(card) + ((" --shape %s" % _q(shape)) if shape else "")
    return "python3 -I %s %s%s" % (_q(_DERIVE_PY), model, extra)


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
    for c in ((cands or {}).get("candidates") or []):
        if isinstance(c, dict) and str(c.get("id")) == str(tag):
            return c
    return None


def ablate_state(card, tag) -> dict:
    """ablate 的下游：`<卡>/runs/ablate/*.jsonl` 里有没有**该冠军**的归因记录。"""
    recs = _jsonl_records(card, "ablate")
    hits = [r for r in recs
            if str(r.get("champion") or r.get("tag") or "") == str(tag)]
    return {"done": bool(hits or (recs and not any(r.get("champion") for r in recs))),
            "records": len(recs), "hits": len(hits),
            "why": ("已有 %d 条消融记录" % len(hits)) if hits else
                   ("runs/ablate 有 %d 条记录，但没有冠军 %r 的" % (len(recs), tag)
                    if recs else "runs/ablate 为空")}


def isa_state(card, cand, rec) -> dict:
    """isa 的判据：候选/记录**声明了** isa_expect 才要求 ISA 证据（不猜）。

    声明位置：run 记录的 `isa_expect` 字段 > candidates.yaml 候选的 `isa_expect`。
    下游产物：`<卡>/runs/isa/` 目录存在（isa_probe --json 的落盘目录）。
    没有声明 → 不适用（不把"没声称 ISA 优化"的候选硬拉去反汇编）。
    """
    declared = rec.get("isa_expect") if isinstance(rec, dict) else None
    if not declared and isinstance(cand, dict):
        declared = cand.get("isa_expect")
    if not declared:
        return {"applicable": False, "done": True, "declared": None}
    done = _exists(Path(card) / "runs" / "isa")
    return {"applicable": True, "done": done, "declared": declared,
            "why": "" if done else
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


def _bench_std_belongs(p, card) -> bool:
    """`bench_std.json` 是不是**这张卡**的交付物（防读到别人的 results/）。

    2026-12-02 的 8 个 nextstep 测试全红就是这条：旧实现看 `Path.cwd()/results/
    bench_std.json` 的存在性，pytest 在仓库根跑 → 读到仓库根里另一张卡的交付物，
    于是所有卡都被判成 action=report（既有欠账的根因）。
    bench_std 由 loop.write_bench_std 生成，带 `detail.card` / `task` 字段。
    """
    doc = _read_json(p)
    if not doc:
        return False
    name = ((doc.get("detail") or {}).get("card")
            or doc.get("card") or doc.get("task"))
    if not name:
        return True                      # 老文件没有卡名：只能按位置认（卡内）
    return str(name) == Path(card).name


def deliverable_state(card) -> dict:
    """deliver 的下游：`results/bench_std.json` + `report.md`（按卡名校验过）。"""
    card = Path(card)
    cwd = Path.cwd()
    roots = [card]
    try:
        if cwd.resolve() != card.resolve() and cwd.resolve() != _REPO.resolve():
            roots.append(cwd)            # 题目工作目录（交付物落 cwd/results）
    except OSError:
        pass
    bs = None
    for r in roots:
        p = r / "results" / "bench_std.json"
        if p.is_file() and _bench_std_belongs(p, card):
            bs = p
            break
    rp = None
    for r in roots:
        p = r / "report.md"
        if p.is_file():
            rp = p
            break
    return {"bench_std": bs, "report": rp, "done": bool(bs is not None and rp is not None),
            "roots": [str(r) for r in roots]}


def deliver_target(card) -> Path:
    """交付物写哪：题目工作目录（有 results/ 或题面）优先，否则写回卡目录。

    **不写仓库根**：仓库根的 `results/` 是别的实验目录，写进去会污染并让下一轮
    误判成"已交付"（旧 report 门的实际 bug）。cwd 是仓库根时一律落到卡目录。
    """
    card = Path(card)
    cwd = Path.cwd()
    try:
        if cwd.resolve() != _REPO.resolve() and cwd.resolve() != card.resolve():
            if ((cwd / "results").is_dir()
                    or any(_exists(cwd / f) for f in ("definition.json", "task.md"))):
                return cwd
    except OSError:
        pass
    return card


def _known_best_variant(card) -> str | None:
    """`knowledge/best_known.json` 里记录的当前最强变体名（没有就 None）。"""
    try:
        d = json.loads((card / "knowledge" / "best_known.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    best = (d or {}).get("best") or {}
    for v in best.values():
        if isinstance(v, dict) and v.get("variant"):
            return str(v["variant"])
    return None


def _route_eval_hint(card, champ=None, cand=None) -> dict:
    """A4（2026-12-03）· **路线分流门** —— achieved/achievable 太低时必须先做路线评估。

    ## 为什么（真臂实测）

    `SKILL.md §5.1` 写着：「achieved/achievable < 0.90 且 gap > 1.2 → 先评估手写 HIP
    再 Triton」。但这只是**散文**，没有任何机器 gate。本卡实测 achieved 42%、
    gap 2.39（规则明确命中），agent 却全程在 Triton 里调 tile —— 而那正是
    `method_catalog §八` 记录的已知死路。

    ## 判据

    读 `roofline.json` 的 `achieved_tf` / `achievable_tf` / `gap`：
    `ratio = achieved/achievable`；`ratio < 0.90` 且 `gap > 1.2` → 需要路线评估。

    ## 产出

    `{"needed": bool, "ratio":..., "gap":..., "why":..., "cmd":...}`
    **不依赖** `implementations/registry.yaml`（该文件当前不存在），
    cmd 只给出「评估什么」的指引，结论由 agent 写进 candidates.yaml 的 `route_eval`。
    """
    try:
        d = json.loads((card / "roofline.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"needed": False}
    if not isinstance(d, dict):
        return {"needed": False}
    try:
        able = float(d.get("achievable_tf"))
        ach = float(d.get("achieved_tf"))
        ratio = ach / able if able > 0 else None
    except (TypeError, ValueError):
        return {"needed": False}
    try:
        gapf = float(d.get("gap")) if d.get("gap") is not None else None
    except (TypeError, ValueError):
        gapf = None
    if ratio is None or ratio >= 0.90 or gapf is None or gapf <= 1.2:
        return {"needed": False, "ratio": ratio, "gap": gapf}
    _lim = "-"
    if isinstance(d.get("pmc_crosscheck"), dict):
        _lim = str(d["pmc_crosscheck"].get("likely_limiter") or "-")
    return {
        "needed": True, "ratio": round(ratio, 4), "gap": gapf,
        "binding": d.get("binding"), "limiter": _lim,
        "why": ("achieved/achievable=%.2f（<0.90）且 gap=%.2f（>1.2）—— "
                "按路线分流规则，**先评估换库/换后端/手写 HIP**，再考虑 Triton 内调参"
                % (ratio, gapf)),
        "cmd": ("# 路线评估（不是继续调 Triton 参数）：\n"
                "# 1) roofline: binding=%s limiter=%s ratio=%.2f gap=%.2f\n"
                "# 2) 候选后端：lightop / aiter / hipBLASLt / tilelang / HIP 手写\n"
                "#    （本机可用性见 docs/OPTIMIZATION-SOP.md §2 第 ④ 步）\n"
                "# 3) 把结论写进 %s/candidates.yaml 的 route_eval 后重跑 next"
                % (d.get("binding"), _lim, ratio, gapf, card)),
    }


def plan_next(card_dir, limit: int = MAX_LISTED) -> dict:
    """算出下一步（12 类 task_type 判定器，ARCH-COORDINATOR §3）。

    返回顶层字段（**老字段 `action`/`why`/`cmd` 全部保留**）：
        task_type   12 类规范名：card / analyze / direction / implement / ab_test /
                    ablate / isa / paired / claim / promote / deliver / sediment
                    （另有 stop / fix 两个异常分支）
        action      老字段：task_type 的兼容别名（ab_test→run、direction→explore、
                    deliver→report；其余同名），老调用方不用改
        why         为什么是这一步（一句话，含判据）
        cmd         可直接复制执行的命令
        upstream    该任务**消费**的产物（`<卡>/xxx` 口径）
        downstream  该任务**产出**的产物
        blocked_by  非空 = 该任务不可达（上游缺失/无效）；此时 cmd 是补上游的操作
        detail      老字段：附加信息（tag / variant / problems / also / ...）
        n_records / n_claimable / n_pending / n_proposed / n_refuted  老计数

    判据全部是产物存在性（roofline 的 layer / candidates 的状态 / runs/loop 的
    记录与 decision / claim 字段 / bench_std.json / knowledge），见各分支注释。
    """
    card = Path(card_dir).resolve()
    cid = card.name
    cardio = _load("card")
    try:
        cands = (cardio.load_candidates(card) if cardio is not None else {}) or {}
    except Exception:                                        # noqa: BLE001
        cands = {}
    recs = read_records(card)
    know = read_knowledge(card)
    variants = implementable_variants(card)

    pending = [c for c in cands.get("candidates") or []
               if isinstance(c, dict) and str(c.get("status", "pending")) == "pending"]
    proposed = [c for c in cands.get("candidates") or []
                if isinstance(c, dict) and str(c.get("status")) == "proposed"]
    refuted = cands.get("refuted") or []
    # 证据只认本轮账本。**knowledge 绝不能进 calib**（它一旦进来，claim/D4
    # 就会把「卡的历史」算成「本臂本轮的工作」）。
    calib = [r for r in recs if claimable(r)]
    champ = champion_of(recs)

    base = {"card": cid, "n_records": len(recs), "n_claimable": len(calib),
            "n_pending": len(pending), "n_proposed": len(proposed),
            "n_refuted": len(refuted)}

    def mk(task_type, why, cmd, upstream=None, downstream=None,
           blocked_by=None, **kw):
        d = dict(base)
        d["action"] = ACTION_ALIAS.get(task_type, task_type)
        d["task_type"] = task_type
        d["why"] = why
        d["cmd"] = cmd
        d["upstream"] = list(upstream or [])
        d["downstream"] = list(downstream or [])
        d["blocked_by"] = list(blocked_by or [])
        d["detail"] = kw
        return d

    # ================================================================ ⓪ stop
    # **stop 只由地板决定，与知识层无关**（knowledge 是「卡的历史最好」，
    # 本轮没超过它只说明还没追平，不说明已经收敛）。语序照旧：省时间。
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
                          _command("status", loop=_LOOP_PY, card=card),
                          upstream=[], downstream=[],
                          remaining=remaining)

    # ================================================================ ① card
    missing = card_problems(card)
    if missing:
        tdir, defs = task_definition_dir(card)
        blocked = [] if defs else [
            "缺题面 definition.json/workload.jsonl —— 建卡没有输入（upstream）"]
        why = ("卡骨架还没建：缺 %s。先按题面 op_bootstrap 建卡（6 件套："
               "candidates / variants / shapes / contract / bench / _common）"
               % ", ".join(missing))
        if defs:
            cmd = "python3 -I %s --from-task %s" % (
                _q(_REPO / "scripts" / "op_bootstrap.py"),
                _q(tdir or card))
        else:
            cmd = ("先放题面：%s 下补 definition.json + workload.jsonl，"
                   "再跑 op_bootstrap --from-task" % (tdir or card))
        return mk("card", why, cmd,
                  upstream=[str((tdir or card) / f) for f in defs] or
                           [_rel(cid, "definition.json")],
                  downstream=[_rel(cid, f) for f in CARD_FILES],
                  blocked_by=blocked, missing=missing)

    # ================================================================ ② analyze
    rs = roofline_state(card)
    if not rs["done"]:
        shapes_ok = _exists(card / "shapes.yaml")
        tdir, defs = task_definition_dir(card)
        if not shapes_ok and not defs:
            # 没有 shapes.yaml、也没有题面的目录 = 老卡/测试夹具：分析层输入
            # 根本不存在，analyze 不可达；**不阻塞老链**（向后兼容），
            # 否则所有只放 candidates/_common/bench 的既有夹具都会被判成 analyze。
            base["analyze_skipped"] = "缺 shapes.yaml（老卡/夹具，不强制 analyze）"
        else:
            blocked = [] if shapes_ok else [
                "缺 %s —— derive 没有形状输入（analyze 的 upstream）"
                % _rel(cid, "shapes.yaml")]
            if shapes_ok and rs["reason"] != "missing_file":
                # roofline.json 存在但 layer=measured/unknown/非法：分析层产物
                # **不可消费**，下游全部不可达（ARCH §3 ②「拒绝往下走」）。
                blocked = ["roofline.json 的 layer 不可用（%s）—— 下游不可达，先补分析"
                           % rs["why"]]
            why = rs["why"]
            if shapes_ok and rs["reason"] == "missing_file":
                why = ("缺 %s（分析层没产出：binding/layer/ceiling 都没有）—— "
                       "先 derive 出分析层产物，再谈方向和实现"
                       % _rel(cid, "roofline.json"))
            elif shapes_ok:
                why = ("roofline.json 存在但不可用：%s —— 未知不许猜，"
                       "补完分析再往下走（禁止跳步）" % rs["why"])
            return mk("analyze", why, 
                      analyze_cmd(card) if shapes_ok else
                      "给 %s 补形状档位（derive 的输入），再跑 derive"
                      % _rel(cid, "shapes.yaml"),
                      upstream=[_rel(cid, "shapes.yaml")],
                      downstream=[_rel(cid, "roofline.json")],
                      blocked_by=blocked, layer=rs.get("layer"),
                      diagnose=rs.get("diag"))

    # ================================================================ ③ direction
    # 没有任何待做/拟做、也没有冠军 → 方向层缺：出题/定方向（旧 action=explore）。
    if not pending and not proposed and champ is None and not recs:
        return mk("direction",
                  "队列里没有候选（待做 0 / 拟做 0）—— 先按 roofline 的 bound/layer "
                  "定方向：explore 从通用信号出题，生成的是拟做，还要实现才能跑",
                  _command("explore", repo=_REPO, card=card),
                  upstream=[_rel(cid, "roofline.json")],
                  downstream=[_rel(cid, "candidates.yaml")])

    # ---- 候选的硬前提（第二个合法 stop 理由的唯一依据；与 selfdev 共用判据）
    premise_rejected = []                  # (cand, [硬前提问题])
    done_variants = {str(r.get("tag")) for r in recs if r.get("tag")}

    # ================================================================ ④ implement
    todo = []
    for c in pending + proposed:
        probs = premise_hard_problems(card, c)
        if probs:
            premise_rejected.append((c, probs))
            continue
        if c.get("variant") not in variants:
            todo.append(c)
    if todo:
        todo.sort(key=lambda c: c.get("priority", 99))
        c = todo[0]
        want = c.get("variant") or ("auto-" + str(c.get("id")))
        _kn = _knowledge_note(card, know, calib)
        return mk("implement",
                  "候选 %r 已登记但变体 %r 不可用 —— 这是唯一必须你来做的步骤："
                  "把它实现出来并登记进 _common.VARIANTS，之后 loop.py 接管度量与判定"
                  % (c.get("id"), want) + ((" " + _kn) if _kn else ""),
                  "编辑 %s/_common.py：把 %r 加进 VARIANTS 并给 get_runner 加分支"
                  % (card, want),
                  upstream=[_rel(cid, "candidates.yaml")],
                  downstream=[_rel(cid, "_common.py")],
                  tag=c.get("id"), variant=want,
                  spec={"direction": c.get("direction"), "expect": c.get("expect"),
                        "hypothesis": c.get("hypothesis") or c.get("note")})

    # ================================================================ ⑤ ab_test
    # 有 impl（变体已实现）但缺 run 记录 → 跑实验。跑出来的第一条记录本身就是
    # 基线，不需要先"补一条 calibration 再跑"（那会把能跑的东西降级成准备工作）。
    runnable = []
    for c in pending:
        probs = premise_hard_problems(card, c)
        if probs:
            if all(x[0].get("id") != c.get("id") for x in premise_rejected):
                premise_rejected.append((c, probs))
            continue
        if c.get("variant") in variants and str(c.get("variant")) not in done_variants:
            # 已经有可 claim 的实测时，**校准候选不必再跑**（分母已经有了；
            # 再跑一次 ref-heavy 只会浪费一轮）。没有记录时它才是第一步。
            if calib and str(c.get("purpose") or "") == "calibration":
                continue
            runnable.append(c)
    if runnable:
        known_variants = {str(e.get("variant")) for e in knowledge_best(know).values()
                          if isinstance(e, dict) and e.get("variant")}
        runnable.sort(key=lambda c: (0 if str(c.get("variant")) in known_variants
                                     else 1, c.get("priority", 99)))
        c = runnable[0]
        more = [x.get("id") for x in runnable[1:limit]]
        _kn = _knowledge_note(card, know, calib)
        _why = ("有 %d 条候选的变体已实现且可跑；先跑优先级最高的那条"
                "（跑完引擎会自己判定并记账，不需要你再解释结果）" % len(runnable))
        if _kn:
            _why = _why + " " + _kn
        _rounds = int((cands.get("defaults") or {}).get("rounds") or 3)
        _pf = preflight(card, c)
        if not _pf["ok"]:
            if any("占位符" in p for p in _pf["problems"]):
                return mk("implement",
                          "这张卡还没完成 op-optimize 的**第 2 步**："
                          "`build_inputs()` / `reference()` 还是 bootstrap 的占位符。"
                          "把它们补成真实实现，引擎才有可信的测量与判据。",
                          "编辑 %s/_common.py：实现 build_inputs() 与 reference()"
                          % card,
                          upstream=[_rel(cid, "candidates.yaml")],
                          downstream=[_rel(cid, "_common.py")],
                          tag=c.get("id"), variant=c.get("variant"),
                          problems=_pf["problems"])
            return mk("fix",
                      "这条候选还不能跑，预检发现 %d 个问题（见下）。先照修，"
                      "修完再 next" % len(_pf["problems"]),
                      "看下面的 problems 逐条修",
                      upstream=[_rel(cid, "candidates.yaml")],
                      downstream=[_rel(cid, "runs/loop/*.jsonl")],
                      tag=c.get("id"), variant=c.get("variant"),
                      problems=_pf["problems"])
        return mk("ab_test", _why,
                  _command("run", loop=_LOOP_PY, card=card,
                           tag=c.get("id"), extra=deliverable_args()),
                  upstream=[_rel(cid, "_common.py")],
                  downstream=[_rel(cid, "runs/loop/*.jsonl")],
                  tag=c.get("id"), variant=c.get("variant"), also=more,
                  expect_seconds="约 %d-%d 秒（%d 轮 × event 计时；"
                                 "若这张卡的变体要现场编译 HIP，首次可能 2-5 分钟）"
                                 % (5 * _rounds, 30 * _rounds, _rounds),
                  produces=["`%s/runs/loop/<日期>.jsonl` 追加一条记录"
                            "（含判定：ACCEPTED_*/REJECTED_*/CALIBRATION_ONLY）" % cid,
                            "`results/bench_std.json`（命令里带了 --bench-std 时）",
                            "`op-atlas/cards/<id>.yaml` 的 t_actual_us 被写回"],
                  self_checks=_pf["checks"],
                  on_failure=["rc=2：六道门拒绝了 —— 看输出最后三行，它会说"
                              "是哪道门（方向预算/瓶颈归因/done_when/天花板）",
                              "rc=1：A/B 失败 —— 通常是变体缺编译产物或库 import 失败，"
                              "看 `variant=... 跳过: ...` 那行",
                              "任何失败都**不要自己手搓测量**：跑完再 `next` 一次，"
                              "它会给出新的下一步"])

    # ================================================================ ⑥-⑫ 冠军链
    if champ is not None:
        tag = str(champ.get("tag") or "")
        cand = _candidate_of(cands, tag)
        c_ms = float(champ.get("cand_ms"))
        _head = ("冠军 %r 已定（%.4f ms，%s）" % (tag, c_ms, champ.get("decision")))
        last_round = {"tag": tag, "cand_ms": c_ms}

        # ⑥ ablate：有冠军但缺归因（runs/ablate 空/没有该冠军的记录）
        ab = ablate_state(card, tag)

        # B5（2026-12-03）：**冠军必须可运行**，否则 ablate 一定失败、且 agent 会从零重写。
        # 真臂实测：`base.json`/账本里冠军是 impl-b(0.1755)，但 impl-b 不在
        # `_common.VARIANTS`、源码没持久化 → `ablate --champion impl-b` 跑不了
        # → agent 只能从 impl-a 重写，pub-4096 差 0.9% 收场（impl-b 只差 0.17%）。
        # 判据：冠军 tag 必须在 `implementable_variants(card)` 里。
        # 处理：推 `implement`（先恢复冠军），并在 why 里写清两条恢复路径。
        if not ab["done"] and tag:
            _runnable_vs = implementable_variants(card)
            if _runnable_vs and tag not in _runnable_vs:
                _kl = _known_best_variant(card) or ""
                # **cmd 必须可执行**（2026-12-03 真臂实测：原来给 `loop.py status`
                # 是循环建议，agent 拿到等于没拿到下一步）。
                # 冠军不可运行时的正解：跑一个**能跑的**变体重建状态；
                # B4（persist）会在下次晋升时把冠军源码写回并注册，之后 next 会转回 ablate。
                _first = sorted(_runnable_vs)[0] if _runnable_vs else "<tag>"
                return mk(
                    "implement",
                    _head + "，但这个冠军**当前不可运行**：%r 不在本卡能跑的变体里"
                    "（现有：%s）。先恢复冠军源码再谈归因 —— 否则 ablate 必失败、"
                    "你只能从零重写（上一轮就是这样丢了 0.9%% 的差距）。"
                    "两条恢复路径：① 若 `.artifacts/` 或 `variants/%s.json` 还在，"
                    "重跑一次 persist 会写回源码并注册；② 否则把实现写入 "
                    "`baselines/%s.py` 并在 `_common.py::VARIANTS` 注册后重跑 next。"
                    % (tag, ", ".join(sorted(_runnable_vs)[:6]), tag, tag),
                    _loop_cmd(card, "run", _q(_first),
                              "--bench-std", "results/bench_std.json"),
                    upstream=[_rel(cid, "_common.py")],
                    downstream=[_rel(cid, "runs/loop/*.jsonl")],
                    tag=tag, champion_ms=c_ms, run_as=_first,
                    runnable_variants=sorted(_runnable_vs)[:12],
                    known_best_variant=_kl or None)

            # A4（2026-12-03）：**路线分流门** —— 本卡 achieved/achievable 很低时，
            # 必须先评估「换库/换后端/手写 HIP」，别直接进 ablate/tile 调参。
            # 真臂实测：achieved 42%、gap 2.39，SKILL §5.1 规则本应命中
            # 「先评估手写 HIP」，但没有任何机器 gate，agent 全程 Triton tile（P2 死路）。
            _route = _route_eval_hint(card, champ, cand)
            if _route.get("needed"):
                return mk(
                    "implement",
                    _head + "，但**先做路线评估**（不是继续调 Triton 参数）："
                    + _route["why"] + "。评估完把结论写进 candidates.yaml 的 "
                    "`route_eval` 再 next。",
                    _route["cmd"],
                    upstream=[_rel(cid, "roofline.json")],
                    downstream=[_rel(cid, "candidates.yaml")],
                    tag=tag, champion_ms=c_ms, route_eval=_route)

        if not ab["done"]:
            methods = [m for m in (cands.get("methods") or []) if isinstance(m, dict)]
            _why = _head + "，但还没有归因（%s）—— 消融回答「哪个改动真有效」" % ab["why"]
            if len(methods) < 2:
                _why += ("；注意 candidates.yaml 的 `methods:` 段只有 %d 条，"
                         "消融至少要能删两项，先补到 ≥2 条改动清单" % len(methods))
            return mk("ablate", _why,
                      _loop_cmd(card, "ablate", "--champion", _q(tag), "--json"),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "runs/ablate/*.jsonl")],
                      tag=tag, champion_ms=c_ms, methods=len(methods))

        # ⑥ isa：声称了 low-level 优化（isa_expect）但 runs/isa/ 没有证据
        isa = isa_state(card, cand, champ)
        if isa["applicable"] and not isa["done"]:
            return mk("isa", _head + "，" + isa["why"]
                      + " —— 反汇编确认改动的指令真的出现了（静态计数≠动态权重，"
                        "结论要贴 --kernel/--expect 的输出）",
                      "python3 -I %s %s --kernel %s --expect %s --json" % (
                          _q(_ISA_PROBE),
                          _q((cand or {}).get("isa_target")
                             or champ.get("isa_target") or "<kernel>.so"),
                          _q((cand or {}).get("isa_kernel")
                             or champ.get("isa_kernel") or "<symbol>"),
                          ",".join(str(x) for x in
                                   (isa["declared"] if isinstance(isa["declared"], (list, tuple))
                                    else [isa["declared"]]))),
                      upstream=[_rel(cid, "_common.py")],
                      downstream=[_rel(cid, "runs/isa/")],
                      tag=tag, declared=isa["declared"])

        # ⑦ paired：冠军差异在噪声内（记录 significant=false）→ 4 轮 AB/BA 复核
        if champ.get("significant") is False:
            ps = paired_state(card, tag)
            if not ps["done"]:
                control = str((cands.get("defaults") or {}).get("base") or "<基线>")
                return mk("paired",
                          _head + "，但这次差异在噪声内（significant=false）—— "
                          "单次测量不足以定冠军，先做 4 轮 AB/BA 配对确认，"
                          "四轮全过噪声门才算 improved",
                          _loop_cmd(card, "paired", "--control", _q(control),
                                    "--candidate", _q(tag), "--rounds", "4", "--json"),
                          upstream=[_rel(cid, "runs/loop/*.jsonl")],
                          downstream=[_rel(cid, "runs/paired/*.jsonl")],
                          tag=tag, control=control)

        # ⑧ claim：有记录但 claim 五项没全过 → 先审计（判据只有 loop.claim_gate 一份）
        ok, reasons = claim_state(champ)
        if not ok:
            return mk("claim",
                      _head + "，但 claim 没全过（%s）—— 先跑审计看缺哪项，"
                      "缺的项必须补记录/补证据，不许拿文字补" % (",".join(reasons) or "?"),
                      _loop_cmd(card, "claim", "--tag", _q(tag), "--json"),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "runs/loop/*.jsonl#claim")],
                      tag=tag, reasons=reasons)

        # ⑨ promote：claim 过了但冠军还不是基线 → 晋升（base.json + history）
        pr = promotion_state(card, tag)
        if not pr["done"]:
            base_ms = champ.get("base_ms")
            mad = float(champ.get("mad") or champ.get("base_mad") or 0.0)
            faster = (isinstance(base_ms, (int, float))
                      and not isinstance(base_ms, bool)
                      and c_ms < float(base_ms) - 3.0 * mad)
            if pr.get("base") is None or faster:
                return mk("promote",
                          _head + "，claim PASS，但还不是当前基线（%s）—— "
                          "晋升后下一轮才有新参照，防止拿旧分母算收益" % pr["how"],
                          _loop_cmd(card, "promote", "--tag", _q(tag), "--json"),
                          upstream=[_rel(cid, "runs/loop/*.jsonl")],
                          downstream=[_rel(cid, "baseline_history.yaml"),
                                      _rel(cid, "runs/loop/base.json")],
                          tag=tag, current_base=pr.get("base"))

        # ⑩ deliver：有冠军但缺交付物（bench_std.json + report.md 并列硬交付物）
        dv = deliverable_state(card)
        if not dv["done"]:
            tgt = deliver_target(card)
            miss = [x for x, v in (("results/bench_std.json", dv["bench_std"]),
                                   ("report.md", dv["report"])) if v is None]
            args = ["run", _q(tag), "--report", _q(tgt / "report.md")]
            if dv["bench_std"] is None:
                args += ["--deliver", _q(tgt / "results" / "bench_std.json")]
            return mk("deliver",
                      _head + "，但交付物缺 %s —— 报告和数字并列是硬交付物，"
                      "缺它按未完成。先补，别开新一轮" % "、".join(miss),
                      _loop_cmd(card, *args),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "results/bench_std.json"),
                                  _rel(cid, "report.md")],
                      tag=tag, missing=miss)

        # ⑪ sediment：有交付物但没知识沉淀 → knowledge/best_known.json
        if not knowledge_best(know):
            return mk("sediment",
                      _head + " 且交付物齐了，但 knowledge/best_known.json 还没沉淀 —— "
                      "下一轮/下一臂看不到这张卡的历史最好成绩（会从零建基线）",
                      "python3 -I %s --card %s" % (_q(_DISTILL), _q(card)),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "knowledge/best_known.json")],
                      tag=tag)

        # ⑫ 都齐了 → 回到 ①：重新分析看还有没有空间（不是"收工"）
        return mk("analyze",
                  _head + "，12 类产物链已齐 —— 回到 ① 重新分析（重算 roofline / "
                  "换方向），看看还有没有没打的空间；有就继续，没有才 stop",
                  analyze_cmd(card),
                  upstream=[_rel(cid, "shapes.yaml")],
                  downstream=[_rel(cid, "roofline.json")],
                  tag=tag, all_done=True)

    # ================================================================ 无冠军分支
    # 有记录但还没产生 ACCEPTED 冠军：先看噪声（⑧ 之前的 ⑦），再看 claim。
    if recs:
        best = None
        for r in recs:
            ms = r.get("cand_ms")
            if isinstance(ms, bool) or not isinstance(ms, (int, float)):
                continue
            if best is None or float(ms) < float(best.get("cand_ms")):
                best = r
        if best is not None:
            tag = str(best.get("tag") or "")
            noise = (best.get("significant") is False
                     or str(best.get("decision") or "") == "INCONCLUSIVE")
            if noise:
                ps = paired_state(card, tag)
                if not ps["done"]:
                    control = str((cands.get("defaults") or {}).get("base") or "<基线>")
                    return mk("paired",
                              "记录里最好的一条 %r（%.4f ms，%s）差异在噪声内 —— "
                              "先做 4 轮 AB/BA 配对确认（四轮全过噪声门才算 improved）"
                              % (tag, float(best.get("cand_ms")),
                                 best.get("decision")),
                              _loop_cmd(card, "paired", "--control", _q(control),
                                        "--candidate", _q(tag), "--rounds", "4",
                                        "--json"),
                              upstream=[_rel(cid, "runs/loop/*.jsonl")],
                              downstream=[_rel(cid, "runs/paired/*.jsonl")],
                              tag=tag, control=control)
            ok, reasons = claim_state(best)
            if claimable(best) and not ok:
                return mk("claim",
                          "有可 claim 的记录（%r，%.4f ms）但 claim 没全过（%s）—— "
                          "先跑审计看缺哪项，缺的项补记录/补证据"
                          % (tag, float(best.get("cand_ms")),
                             ",".join(reasons) or "?"),
                          _loop_cmd(card, "claim", "--tag", _q(tag), "--json"),
                          upstream=[_rel(cid, "runs/loop/*.jsonl")],
                          downstream=[_rel(cid, "runs/loop/*.jsonl#claim")],
                          tag=tag, reasons=reasons)
            # 记录存在但没有 ACCEPTED、claim 也过了（例如只有校准记录）：
            # 还没有可比较的冠军 → 继续跑候选（runnable 已在上面的分支处理），
            # 都没有就回到方向层重新出题。
            last_round = {"tag": tag, "cand_ms": best.get("cand_ms")}

    # ---- 第二个合法 stop 理由（V4.1 §3.12 / EXECUTION-PLAN §10）：
    # 「没有前提成立的候选，不为填满预算制造改动」。没有冠军可收尾时才停。
    if premise_rejected and not runnable and not todo and not proposed:
        _lines = ["%s：%s" % (c.get("id"), probs[0])
                  for c, probs in premise_rejected[:MAX_LISTED]]
        base["n_premise_rejected"] = len(premise_rejected)
        return mk("stop",
                  "没有前提成立的候选（%d 条全部硬前提不成立）—— "
                  "不为填满预算制造改动：%s"
                  % (len(premise_rejected), "；".join(_lines)),
                  _command("status", loop=_LOOP_PY, card=card),
                  upstream=[_rel(cid, "candidates.yaml")], downstream=[],
                  premise_rejected=[{"id": c.get("id"), "problems": p}
                                    for c, p in premise_rejected[:MAX_LISTED]],
                  self_checks=["修完前提（cost_account / 换掉撞硬结论的改法）后再 next；"
                               "引擎不会为了跑满预算替你生成低价值方向"])

    # ================================================================ ⑫ 回到方向
    # 队列空、没有冠军、也没有可 claim 的记录 → 回方向层重新出题。
    _kn = _knowledge_note(card, know, calib)
    return mk("direction",
              "队列空（待做 0 / 拟做 0）且没有可 claim 的冠军 —— 回到方向层重新出题："
              "看 roofline 还有没有没打的方向（生成的是拟做，还要你实现）"
              + ((" " + _kn) if _kn else ""),
              _command("explore", repo=_REPO, card=card),
              upstream=[_rel(cid, "roofline.json")],
              downstream=[_rel(cid, "candidates.yaml")])


def _knowledge_note(card, know, calib) -> str:
    """「本轮 vs 卡内已知」的一句话。只进 why，不改变任何判定（原逻辑搬过来）。

    知识层（`knowledge/best_known.json`）只用于提示/排序，**不是证据**。
    """
    known = knowledge_best(know)
    if not known:
        return ""
    best_round = None
    for r in calib:
        _ms = r.get("cand_ms")
        if isinstance(_ms, bool) or not isinstance(_ms, (int, float)):
            continue
        if best_round is None or _ms < best_round["cand_ms"]:
            best_round = r
    if best_round is not None:
        shape = rec_shape_name(best_round)
        kms = knowledge_ms(know, shape)
        cur = best_round.get("cand_ms")
        if kms is None or not isinstance(cur, (int, float)):
            return ""
        if float(cur) <= kms:
            return ""
        e = known.get(shape) or {}
        return ("本轮最好 %.4f ms 还不如卡内已知 %.4f ms（%s）—— 别把它当成起点"
                % (float(cur), kms, e.get("variant") or "历史实现"))
    for _s, _e in known.items():
        if knowledge_ms(know, _s) is not None:
            return ("本轮还没有可 claim 的实测，但卡内已知最好 %s = %.4f ms（%s），"
                    "别从零建基线" % (_s, knowledge_ms(know, _s),
                                     _e.get("variant") or "历史实现"))
    return ""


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
    # 12 类里新增的 task_type 在共享模板 next_step.md 里还没有 label_* 片段
    # （模板是共享文件，不在这里改）；用 nextstep._LABELS 兜底，缺了再退回原名。
    _tt = str(plan.get("task_type") or act)
    label = frags.get("label_" + str(act))
    if label is None:
        label = _LABELS.get(_tt) or _LABELS.get(str(act)) or str(act)
    label = _fill(label) if isinstance(label, str) else str(act)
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
