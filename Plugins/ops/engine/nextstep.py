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

现在照 `docs/architecture/ARCH-COORDINATOR.md` §3 的 12 类 task_type 重写判定顺序，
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
import os
import time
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

#: HIP 交付性能门槛（cand/base）；朴素版只算冒烟，不算交付
HIP_MAX_RATIO = 1.5

# 知识层：卡作者维护的「已知最好成绩」。**不是证据**，见 read_knowledge 的说明。
KNOWLEDGE_REL = Path("knowledge") / "best_known.json"


def _load(name):
    """加载 engine/ 下的兄弟模块（key `_ns_<name>`；失败不留缓存）。"""
    return _load_module("_ns_" + name, Path(__file__).resolve().parent / (name + ".py"))


#: C 类静默吞错的 fail-closed 开关（P2-C，2026-12-06）。默认关 = 旧行为；
#: `OPS_FAILCLOSED=1/true/yes/on` 时把「静默吞错」变成 stderr 显式告警（必要时拒/记问题）。
FAILCLOSED_ENV = "OPS_FAILCLOSED"


def _failclosed_warn(where: str, why: str) -> bool:
    """开关开 → stderr 显式告警并返回 True；默认关 → 静默返回 False（旧行为）。"""
    if str(os.environ.get(FAILCLOSED_ENV) or "").strip().lower() not in (
            "1", "true", "yes", "on"):
        return False
    print("[FAILCLOSED] %s: %s" % (where, why), file=sys.stderr)
    return True



def _load_candidates(card):
    """`candidates.yaml` → candidate dict 列表（P0-B 回归修复）。

    2026-12-06：P0-B 重构后本文件有两处 `_load_candidates(card)` 调用，
    但该函数只存在于 escalation（且返回 **doc dict**，不是 list）→ 直接
    `for _c in doc` 会迭代 key，更糟的是本文件从未定义它 → NameError，
    打断 real-card plan 路径（test_required_actions/test_route_wiring）。
    这里提供 local wrapper：兼容 doc/list 两种 schema，统一返回 dict 列表。
    """
    try:
        esc = _load("escalation")
        doc = esc._load_candidates(card) or {}
        if isinstance(doc, dict):
            return [c for c in (doc.get("candidates") or []) if isinstance(c, dict)]
        if isinstance(doc, list):
            return [c for c in doc if isinstance(c, dict)]
    except Exception as e:                               # noqa: BLE001
        print("[warn] nextstep._load_candidates: 候选读取回退失败，按「无候选」继续："
              "%s: %s" % (type(e).__name__, e), file=sys.stderr)
    return []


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
        out.append("cost_account 判 %s：%s" % (r.get("verdict"), r.get("reason")))
    return out


def implementable_variants(card: Path) -> set:
    """这张卡现在**能跑**的变体名。

    三条来源都要认（踩过：只认 VARIANTS 会把 op-fused-add-rmsnorm 的
    `fa-rms-mr2` 当不存在，因为它在 HIP_VARIANTS 里）：
      * `_common.VARIANTS`            —— 常规变体
      * `_common.HIP_VARIANTS`        —— 手写 HIP；**要求 `<卡>/kernels/<so>` 存在**
                                          （只登记不实现不算能跑）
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
        #
        # ★ 2026-12-04 修：**HIP_VARIANTS 的键只是登记，不是实现**。
        # `_common.py` 自己的注释就写着「注册 ≠ 实现：kernels/<so> 不存在时
        # 引擎认为还没实现」。原来这里把键直接算成「能跑」，于是 `next` 打
        # 「✓ 变体 'silu-vec4' 已实现」，`run` 里 ab.py 却报
        # 「未知变体 'silu-vec4'（可选 ref-heavy）」—— 又一次自检与门禁不一致。
        # 判据：`<卡>/kernels/<so>` 存在才算实现。
        m2 = re.search(r"^HIP_VARIANTS\s*=\s*\{(.*?)\}", src, re.M | re.S)
        if m2:
            kernels = card / "kernels"
            for name, so in re.findall(
                    r'"([^"]+)"\s*:\s*\(\s*"([^"]+)"', m2.group(1)):
                if (kernels / so).is_file():
                    got.add(name)
    forged = card / "runs" / "forged"
    if forged.is_dir():
        got |= {p.stem for p in forged.glob("*.py")}
    return got


def _jsonl_in(d) -> list:
    """读一个目录下所有 `.jsonl`。坏行跳过，不抛。"""
    out = []
    try:
        if not d.is_dir():
            return out
        for f in sorted(d.glob("*.jsonl")):
            try:
                for line in f.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        out.append(json.loads(line))
            except (OSError, json.JSONDecodeError):
                continue
    except OSError:
        pass
    return out


def _run_ledger_dir(card: Path):
    """本轮**真账本**的目录（`.artifacts/<arm>/<卡>_<run>/runs/loop`）。

    ## 为什么必须有它（2026-12-04 实测「数据落错位置」）

    `loop.py run` 写账本的位置由 `loop.artifact_dir()` 决定 —— 真臂里是
    `<attempt>/skill/.artifacts/<arm>/<卡>_<run>/runs/loop/`。而
    `nextstep.read_records()` 原来只读**卡内** `runs/loop/`，于是：

        实测 attempt-9：next 读到 **186 条**（卡内历史，别的臂的）
                        run 写入 **2 条**（.artifacts，本轮的）
        ⇒ agent 看不到自己刚跑的结果，看到的是别人的历史

    这是「流程中需要的数据要适时放到合适位置」的反面 —— 生产者与消费者
    用了两个不同的路径，而且**都不报错**（读空就是「没有记录」）。

    ## 返回 None 的语义

    拿不到 `loop.artifact_dir`（单文件部署 / 循环 import）时返回 None，
    调用方退回「只读卡内」—— 与改动前行为一致，不制造新的失败模式。
    """
    try:
        import importlib.util as _ilu
        p = Path(__file__).resolve().parent / "loop.py"
        if not p.is_file():
            return None
        key = "_ops_loop_for_records"
        if key in sys.modules:
            mod = sys.modules[key]
        else:
            spec = _ilu.spec_from_file_location(key, str(p))
            mod = _ilu.module_from_spec(spec)
            sys.modules[key] = mod
            spec.loader.exec_module(mod)
        d = Path(mod.artifact_dir(Path(card))) / "runs" / "loop"
        return d if d.is_dir() else None
    except Exception:                                 # noqa: BLE001
        return None


def read_records(card: Path) -> list:
    """读账本。**运行账（.artifacts）优先，卡内历史只作补充**。

    ## 两个位置都要读（2026-12-04）

    | 位置 | 是什么 | 谁写 |
    |---|---|---|
    | `.artifacts/<arm>/<卡>_<run>/runs/loop/` | **本轮真账本** | `loop.py run` |
    | `<卡>/runs/loop/` | 卡内历史（staging 带入 / 旧布局） | persist 镜像、历史 |

    原来只读后者 → 真臂里 `next` 永远看不到本轮记录（实测 186 vs 2）。

    **去重按整条记录的 JSON**：镜像写入会在两处放同一条
    （`loop._mirror_ledger` 带 `mirror_of` 字段），不去重会让轮次/冠军统计翻倍。
    保留**先读到的**（运行账优先），因为它才是本轮证据。
    """
    seen, out = set(), []
    for src in (_run_ledger_dir(card), Path(card) / "runs" / "loop"):
        if src is None:
            continue
        for rec in _jsonl_in(src):
            try:
                key = json.dumps(rec, sort_keys=True, ensure_ascii=False,
                                 default=str)
            except (TypeError, ValueError):
                key = repr(rec)
            if key in seen:
                continue
            seen.add(key)
            out.append(rec)
    return out


def round_records(card: Path) -> list:
    """**只要本轮**的运行账（`.artifacts/.../runs/loop/`），不含卡内历史。

    ## 为什么单独一个函数（2026-12-04）

    `read_records()` 是「本轮 + 历史」的合并视图，适合展示（status 的
    「共记录 N 条」）。但**冠军判定不能用它**：

      实测 attempt-9：本轮 impl-a INCONCLUSIVE ×2
                      历史 impl-b ACCEPTED_NUMERICS_PENDING_E2E 0.1755
      ⇒ 合并视图选出的冠军是 impl-b，而它不在 candidates.yaml 队列里
        → deliver/promote 全部被拒 → 后半段永久走不到。

    「冠军」的语义是**本轮做出来的最强**，不是「这张卡历史上最快的」。
    后者属于 `knowledge/best_known.json` 的职责，不该冒充冠军。

    返回空 list 表示「本轮还没跑过」—— 调用方应据此回落或报「先跑一轮」，
    **不要**悄悄用历史填坑。
    """
    d = _run_ledger_dir(card)
    return _jsonl_in(d) if d is not None else []


def claimable(rec: dict) -> bool:
    """这条记录算不算"可 claim 的实测"。

    **判据是 `measure_mode.claimable`（唯一真源），不是硬编码的某个模式名。**

    2026-12-03 修（A2）：原实现写死 `!= "event_isolated"` → `event_batched`
    的记录被静默排除在 claimable 之外。但 `event_batched` 是**本卡
    `defaults.bench_args` 实际在用的口径**（且 `measure_mode.py` 明确
    claimable=True），后果是：
      · `n_claimable` 恒为 0（真臂实测 status 显示「可 claim 0」）
      · `candidates.yaml` 里 7 条真实测过的候选永远进不了 claim 流程
    同一份代码里 `paired.py` / `card_doctor.py` 各有自己的一份 CLAIMABLE_MODES，
    三处不一致（`end_to_end` 只在一处），所以这里统一调权威函数。
    """
    if not _claimable_mode(str(rec.get("measure_mode"))):
        return False
    dec = str(rec.get("decision") or "")
    return _decisions().is_accepted_or_calibration(dec)


def _claimable_mode(mode: str) -> bool:
    """调 `scripts/tools/measure_mode.py::claimable`（唯一真源）。

    import 失败时**保守退化**为只认 event_isolated（而不是放行一切）——
    fail-closed 优于 fail-open。
    """
    try:
        import importlib.util as _ilu
        p = _REPO / "scripts" / "tools/measure_mode.py"
        if not p.is_file():
            raise FileNotFoundError(str(p))
        if "_measure_mode_for_ns" in sys.modules:
            return bool(sys.modules["_measure_mode_for_ns"].claimable(mode))
        spec = _ilu.spec_from_file_location("_measure_mode_for_ns", str(p))
        m = _ilu.module_from_spec(spec)
        sys.modules["_measure_mode_for_ns"] = m
        spec.loader.exec_module(m)
        return bool(m.claimable(mode))
    except Exception:                                 # noqa: BLE001
        return mode == "event_isolated"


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


#: 已加载的 `_common` 模块缓存：{(card_resolved, mtime) → module}
#:
#: 2026-12-04：实测 plan_next 冷启动 17.3s，其中 smoke_adapter 15.4s
#: （7 条候选各重新 exec 一次 `_common.py`，而它 import torch 要 2.19s）。
#: 卡文件不 mtime 变化时，模块对象的 VARIANTS/get_runner 不会变 —— 可安全复用。
_COMMON_MOD_CACHE: dict = {}


def _load_common_module(card: Path):
    """加载卡的 `_common.py`（带缓存）。返回 (module, problems)。"""
    import importlib.util
    import sys as _sys
    common = card / "_common.py"
    if not common.is_file():
        return None, ["缺 _common.py"]
    # ★ key 必须是**内容哈希**，不能是 mtime。
    #
    # 实测（2026-12-04 闭环模拟）：同一秒内改两次 `_common.py`（agent 连续 Edit
    # 或脚本批量改），mtime 相同 → 命中旧缓存 → 读到 VARIANTS=() 的旧模块
    # → preflight 判「变体不可跑」→ 推 fix → 修法又是改 _common.py
    # → 又同秒 → **死循环**，而且每轮都"在推进"（动作不重复，状态不变）。
    #
    # `_common.py` 10-100KB，sha256 微秒级；它决定「哪些变体可跑」，
    # 错一次就是死锁，不值得省这点时间。
    try:
        _raw = common.read_bytes()
        import hashlib as _hashlib
        _sig = _hashlib.sha256(_raw).hexdigest()
    except OSError:
        _sig = ""
    ck = (str(Path(str(card)).resolve()), _sig)
    if ck in _COMMON_MOD_CACHE:
        return _COMMON_MOD_CACHE[ck], []
    tag = "_smoke_%s" % abs(hash(str(card)))
    spec = importlib.util.spec_from_file_location(tag, str(common))
    m = importlib.util.module_from_spec(spec)
    _sys.path.insert(0, str(card))
    try:
        spec.loader.exec_module(m)
    except Exception as e:                                   # noqa: BLE001
        return None, ["_common.py 都 import 不了：%s: %s" % (type(e).__name__, e)]
    _COMMON_MOD_CACHE[ck] = m
    return m, []


def smoke_adapter(card: Path, variant: str) -> tuple[list, list]:
    """**真的把 adapter 跑一次**（CPU、最小形状），返回 (checks, problems)。

    为什么必须真跑：`implementable_variants` 只看名字在不在 VARIANTS 里。
    新建卡（op_bootstrap）的 `build_inputs()` / `reference()` 是按设计留的
    NotImplementedError 占位符，于是 `next` 会给出"直接执行不会失败"的
    自信结论，而第一次 `run` 必然炸在 build_inputs（实测 2026-11-28）。
    模型据此会认为引擎坏了，转回手搓测量 —— 闭环就断在这里。
    """
    checks, problems = [], []
    # ★ 2026-12-04：改用带缓存的加载器（原来每条候选都重新 exec，
    # `_common.py` import torch 要 2.19s × 7 条 = 15s）。
    m, _mp = _load_common_module(card)
    if m is None:
        return checks, _mp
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
                        "这是 auto-iteration 六步的第 2 步，必须先按真实分布实现"]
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


#: preflight 结果缓存：{(card_resolved, cand_id, cand_hash, cands_mtime) → result}
#:
#: 2026-12-04：实测真卡 7 条候选 → plan_next 1.35s（每条 preflight 都跑
#: smoke_adapter 子进程）。接近 2s 阈值，加缓存。
#: 失效条件：candidates.yaml 的 mtime 变了，或候选内容 hash 变了。
_PREFLIGHT_CACHE: dict = {}


def _cands_mtime(card) -> float:
    try:
        return (Path(str(card)) / "candidates.yaml").stat().st_mtime
    except OSError:
        return 0.0


def _preflight_fingerprint(card) -> str:
    """preflight 依赖的全部输入文件的指纹。

    **必须覆盖** `_common.py`（决定哪些变体能跑）—— 只按 candidates.yaml 判会
    在「改 _common.py 注册变体」之后仍返回旧结论，导致 fix 死循环
    （2026-12-04 闭环模拟实测）。
    """
    import hashlib as _h
    parts = []
    for rel in ("candidates.yaml", "_common.py", "contract.yaml", "bench/ab.py"):
        p = Path(str(card)) / rel
        try:
            parts.append(_h.sha256(p.read_bytes()).hexdigest()[:16])
        except OSError:
            parts.append("-")
    return "|".join(parts)


def _finish(checks, problems, _key=None):
    """preflight 的统一收尾：写缓存 + 返回。"""
    _res = {"ok": not problems, "checks": checks, "problems": problems}
    if _key is not None:
        _PREFLIGHT_CACHE[_key] = _res
    return _res


def preflight(card: Path, cand: dict, *, has_history: bool = False) -> dict:
    """这一条候选**能不能直接跑**。返回 {"ok": bool, "checks": [...], "problems": [...]}。

    复用 loop.py 自己的六道门函数 —— 不在这里另写一套判据（那正是本仓反复
    在消灭的"两份口径"）。跑在 1 秒内，不碰 GPU。
    """
    # 缓存命中就直接返回（按卡路径 + 候选 id + 内容 hash + candidates.yaml mtime）
    try:
        import hashlib as _hl
        _ch = _hl.sha256(
            json.dumps(cand, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        _key = (str(Path(str(card)).resolve()), str(cand.get("id") or ""),
                _ch, _preflight_fingerprint(card))
        if _key in _PREFLIGHT_CACHE:
            return _PREFLIGHT_CACHE[_key]
    except (TypeError, ValueError):
        _key = None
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
    #
    # ★ 2026-12-04 fast path：**变体没注册就不 smoke**。
    # 实测真卡 7 条候选让 plan_next 冷启动 3.9s（每条 smoke 一个子进程），
    # 但其中多数候选的 variant 根本不在可跑清单里 —— smoke 必然失败，纯浪费。
    # 判据：variant 已在上面的 `v in vs` 检查里通过才 smoke。
    #
    # ★ 2026-12-04 修：**只跳过 smoke，不许跳过六道门**。
    # 性能提交（5a7e0ac）把 `has_history` 的提前返回放在六道门之前 →
    # 「有账本」的卡永远不再做 preflight 门校验，`preflight().ok` 恒为 True。
    # 后果实测（判定表行 8）：候选 direction 拼错（bottleneck_problems /
    # budget_problems 都会报）但卡里有记录 → preflight 报 ok=True →
    # plan_next 判 direction，`fix` 不可达。判定表行 8 要求「全部预检失败」
    # 才推 fix —— 预检本身不能因为"有历史"而被阉掉。
    _smoke_skipped = False
    if not (v and v in vs):
        _smoke_skipped = True                 # 变体没注册：smoke 必然失败，跳过
    # ★ 2026-12-04：**有账本记录就不 smoke**。
    # smoke 的目的是抓「占位符 build_inputs/reference」—— 那是新建卡的问题。
    # 已跑出记录说明 build_inputs 能跑（否则跑不出那些数）→ 冗余。
    # 实测真卡 7 条候选每条 smoke 0.2-2.6s，而记录已证明它们能跑。
    elif has_history:
        checks.append("有账本记录 → 跳过 smoke（记录本身证明 build_inputs 可跑）")
        _smoke_skipped = True
    if not _smoke_skipped:
        try:
            _c, _p = smoke_adapter(card, str(v or ""))
            checks.extend(_c)
            problems.extend(_p)
        except Exception as e:                               # noqa: BLE001
            problems.append("adapter smoke 自身失败：%s: %s" % (type(e).__name__, e))
    try:
        loop = _load("loop")
        sd = _load("selfdev")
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
        # ★ 2026-12-04：**纪律门也要自检**。
        #
        # 原来这里只查上面三道，而 `loop.py run` 还会拒：
        #   缺 cost_account / change_scope / expected_evidence /
        #   precise_target_evidence
        # 于是 `next` 打「已自检 ✓ 直接执行不会失败」，`run` 立刻拒四条 ——
        # **自检与门禁不是同一套判据**，这正是本仓反复在消灭的「两份口径」。
        # 实测 op-silu-mul 的 vec4-single-pass：next 说可以，run 拒跑。
        for fn, label in (("cost_account_problems", "成本账"),
                          ("change_scope_problems", "改动范围"),
                          ("field_problems", "预期证据")):
            f = getattr(sd, fn, None) if sd is not None else None
            if f is None:
                continue
            try:
                probs = f(cands, {cand.get("id")})
            except Exception as e:                       # noqa: BLE001
                # ★ C 类 #30（P2-C）：单项自检函数抛错 → 原来静默跳过、自检仍报
                #   「通过」。OPS_FAILCLOSED=1 时自检结论不可信 = 不能当通过 →
                #   记一条问题（preflight.ok 变 False，next 会推 fix），默认不变。
                if _failclosed_warn(
                        "nextstep.preflight",
                        "纪律门 %s 自检函数抛错（%s: %s）—— 记问题，不再当通过"
                        % (label, type(e).__name__, e)):
                    problems.append("%s：自检函数抛错（%s: %s），不能保证会跑通"
                                    % (label, type(e).__name__, e))
                continue
            if isinstance(probs, tuple):                     # cost_account 返回 (probs, refs)
                probs = probs[0]
            if probs:
                problems.extend("%s：%s" % (label, p) for p in probs[:2])
            else:
                checks.append("纪律门·%s 通过" % label)
    except Exception as e:                       # noqa: BLE001
        problems.append("门禁自检跑不起来（%s: %s）—— 不能保证会跑通" % (type(e).__name__, e))
    return _finish(checks, problems, _key)


# ---------------------------------------------------------------- 12 类 task_type
#
# 2026-12-02：`plan_next()` 原本只判 7 类 action（report/run/implement/explore/\
# baseline/stop/fix），缺 card/analyze/direction/ablate/isa/paired/claim/promote/
# sediment 8 类 —— C 臂真实会话只走到 5/12 分支的根因就在这里：nextstep 不会
# 建议 analyze/ablate/claim，agent 自然不会做。
#
# 扩法照 docs/architecture/ARCH-COORDINATOR.md §3：**每个 task_type 声明三件事**
# （消费哪个产物 / 命令 / 产出哪个产物），判定规则只有两条：
#   ① 上游产物不存在 → 该 task 不可达（blocked_by 非空，不许跳步）
#   ② 下游产物已存在且有效 → 该 task 已完成（不重复做）
# 所有判据都从仓库事实算（文件/记录/字段），不靠 agent 猜。
#
# 判定顺序（ARCH §3，不可乱）：
#   stop 检查 → card 检查 → analyze 检查 → 按产物缺失顺序走
#   ③ direction ④ implement ⑤ ab_test ⑥ ablate/isa ⑦ paired ⑧ claim
#   ⑨ promote ⑩ deliver ⑪ sediment ⑫ 都齐了 → 回到 ①

#: 12 类 task_type 的规范名（顺序 = docs/architecture/ARCH-COORDINATOR.md §3 表顺序）。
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

#: 优化层级（低层先做）。
#:
#: 为什么是这个顺序（业主 P0–P4 定义）：
#:   P0 换库/换后端 —— 不动 kernel，换实现栈，最便宜且天花板最高
#:   P1 结构融合/布局 —— 改数据流边界
#:   P2 执行配置 —— tile/驻留/调度，不改语义（**最容易一头扎进来**的一层）
#:   P3 ISA 级 —— 指令选择/向量化
#:   P4 精度/语义降级 —— 动数值，最激进
#:
#: 实测教训：卡里 7 条候选全 direction=baseline，候选按 priority 排、与层级无关
#: → 一上来就调 Triton 参数（P2），把最便宜的换库（P0）永远跳过。
LEVEL_ORDER = ("P0", "P1", "P2", "P3", "P4")

#: 「同层连续几次 NO_GAIN 判该层走完」。业主定 2。
LEVEL_NOGAIN_STREAK = 2


def _level_of(cand) -> str:
    """候选的优化层。**没标就返回 ""**，绝不猜。

    实现委托 `engine/escalation.py` —— 单点定义。
    （两份实现的下场见 `class_members` 漂移事故：一处改了另一处没改 → P3/P4 断链）
    """
    _e = _load("escalation")
    if _e is not None:
        return _e.level_of(cand)
    lv = str((cand or {}).get("level") or "").strip().upper()
    return lv if lv in LEVEL_ORDER else ""


def _level_rank(cand) -> int:
    """P0=0 < P1=1 … < P4=4；**没标层排最后**（不是排最前）。委托 escalation。"""
    _e = _load("escalation")
    if _e is not None:
        return _e.level_rank(cand)
    lv = _level_of(cand)
    return LEVEL_ORDER.index(lv) if lv else len(LEVEL_ORDER)


def _level_nogain_streak(recs, level: str) -> int:
    """委托 escalation。"""
    """该层**最近连续**几条 REJECTED_NO_GAIN（从新到旧数，遇到非 NO_GAIN 就停）。

    只数 `REJECTED_NO_GAIN`：`INCONCLUSIVE` 是「没测准」不是「试过没用」，
    `ACCEPTED_*` 说明该层有效。判据写窄是为了不会「一层只试了 2 次没测准就被判死」。
    记录的层优先用记录自己的 `level` 字段（B2 已写入），没有再从候选继承 —— 不猜。
    """
    _e = _load("escalation")
    if _e is not None:
        return _e.nogain_streak(recs, level)
    n = 0
    for r in reversed(list(recs or [])):
        if not isinstance(r, dict):
            continue
        rl = str(r.get("level") or "").strip().upper()
        if not rl:
            continue
        if rl != level:
            continue
        if str(r.get("decision") or "") == "REJECTED_NO_GAIN":
            n += 1
            if n >= LEVEL_NOGAIN_STREAK:
                return n
        else:
            break
    return n


def _level_exhausted(recs, level: str) -> bool:
    """该层是否已判走完（**旧判据**：同层连续 2 次 NO_GAIN）。

    **只留给没有卡片上下文的调用方**（以及 `_level_done` 的降级路径）。
    有了卡片一律走 `_level_done` —— 路由用的是 `escalation.level_spent`
    （「候选池耗尽 / 还有候选从没跑过」也算没走完），两处判据必须同源，
    否则会复现实测矛盾：next 打印「跳过已走完的层：P1, P2」，而
    escalation 认为这两层没走完。
    """
    _e = _load("escalation")
    if _e is not None:
        return _e.level_exhausted(recs, level)
    return _level_nogain_streak(recs, level) >= LEVEL_NOGAIN_STREAK


def _level_done(card, recs, level: str, doc=None) -> bool:
    """该层是否**已经没得做**（card-aware，**新判据**）—— 委托 `level_spent`。

    为什么必须换判据：`_level_exhausted` 只看账本（连续 2 次 NO_GAIN），
    看不到候选池 —— 「该层还有 8 条候选从没跑过」时它会判走完，于是 nextstep
    跳过整层；而 `run` 的强制门用的是 `level_spent`，认为该层没走完。
    同一张卡两套结论 = 引擎自相矛盾（本次要收的第二个不一致）。

    `escalation.level_spent(recs, card_or_doc, level)` 的三条判据：
      · 连续 >=2 次 `REJECTED_NO_GAIN`（旧）
      · >=3 个变体且最好进展 <0.5%（旧）
      · **候选池全部终结 / 还有候选从没跑过**（新，需要卡片上下文）
    传 `doc`（已加载的 candidates 文档）可省一次读盘。
    """
    if not level:
        return False
    _e = _load("escalation")
    if _e is None:
        return _level_exhausted(recs, level)
    cand_doc = doc if isinstance(doc, dict) else card
    return bool(_e.level_spent(recs, cand_doc, level)[0])


def _route_snapshot(card) -> dict:
    """当前卡的瓶颈路由结论（`escalation.route_level` 的薄包装）。

    **失败不吞**：路由判据全来自卡片自己的机器字段（roofline / candidates /
    账本），读不出来说明卡坏了 —— 该报错就报错，不许静默退回旧语义
    （否则「next 讲 P0、run 拒 P0」的死锁会换了「无瓶颈信号」的壳复发）。
    """
    _e = _load("escalation")
    if _e is None:
        return {}
    return _e.route_level(card) or {}


def _route_detail(route) -> dict:
    """进 `plan.detail.route` 的**稳定快照**（只有对外承诺的五个字段）。

    为什么要进 detail：`loop.py next` 首屏只打印 `required_level` 一行，
    看不到「为什么是这层 / 跳过了哪些层 / 回退链是什么」，agent 只能按自己的
    直觉重排层级 —— 那正是 P0 换库被跳过的认知根因之一。
    """
    if not isinstance(route, dict):
        route = {}
    fallback = []
    for item in (route.get("fallback") or []):
        if isinstance(item, dict):
            fallback.append({"level": str(item.get("level") or ""),
                             "why": str(item.get("why") or "")})
    return {"level": str(route.get("level") or ""),
            "preferred": str(route.get("preferred") or ""),
            "reason": str(route.get("reason") or ""),
            "allowed_dirs": [str(x) for x in (route.get("allowed_dirs") or [])],
            "fallback": fallback}


def _route_kind(route) -> str:
    """瓶颈种类（`unknown` = 没有可核信号 → **必须完全退化旧行为**）。"""
    if not isinstance(route, dict):
        return "unknown"
    bn = route.get("bottleneck")
    if not isinstance(bn, dict):
        return "unknown"
    return str(bn.get("kind") or "unknown")


def _route_level(route) -> str:
    """路由要求的**最低可做层**（空串 = 没有路由结论，走旧语义）。"""
    if not isinstance(route, dict):
        return ""
    lv = str(route.get("level") or "").strip().upper()
    return lv if lv in LEVEL_ORDER else ""


def _below_route(cand, req: str) -> bool:
    """候选层**低于**路由层 `req` → `run` 的强制晋升门一定拒。

    `req` 为空（无瓶颈信号 / 路由给不出层）时恒 False —— 兼容旧语义。
    「没标层」的候选不算低于：`gate_problems` 对空层不做 P 轴拦截。
    """
    if not req or req not in LEVEL_ORDER:
        return False
    lv = _level_of(cand)
    return bool(lv) and LEVEL_ORDER.index(lv) < LEVEL_ORDER.index(req)


def _is_p0_swap_cand(cand) -> bool:
    """P0 换库候选（换实现栈）—— 不按层阶梯/层走完判据过滤。"""
    return (str((cand or {}).get("level") or "").upper() == "P0"
            and (str((cand or {}).get("direction") or "") == "swap-library"
                 or bool(str((cand or {}).get("library") or "").strip())))


def _hip_scaffold(card) -> dict:
    """这张卡**实际**有哪些 HIP 脚手架。缺失的键不返回（不编造路径）。

    为什么需要（2026-12-05）：`kernels/moe_ops.cpp` / `kernels/build.sh` /
    `impl-hip-native` 是**按 moe 卡写死**的。换到 op-flash-mla 时引擎照样
    让 agent 去填 `kernels/moe_ops.cpp`，而那个文件在卡里根本不存在
    （flash-mla 的手写实现是 `dev/sparse_mla_hip_glm.hip`）⇒ 指令不可执行。
    这里按实际文件推断，没有就不给。
    """
    card = Path(str(card))
    out = {}
    # 源码：优先 kernels/*.cpp|*.hip，其次 dev/*.hip
    for pat in ("kernels/*.cpp", "kernels/*.hip", "kernels/*.cu", "dev/*.hip"):
        hits = sorted(p for p in card.glob(pat) if p.is_file())
        if hits:
            out["kernel_file"] = str(hits[0].relative_to(card))
            break
    if (card / "kernels" / "build.sh").is_file():
        out["build"] = "bash kernels/build.sh"
    # 变体：只认已在 _common.VARIANTS 里注册的 HIP 变体
    try:
        mod = _load("backends")
        impl = mod.implemented_variants(card) if mod is not None else set()
    except Exception:                                    # noqa: BLE001
        impl = set()
    for cand in ("impl-hip-native", "hip-glm-maxn32", "hip-glm"):
        if cand in impl:
            out["variant"] = cand
            break
    return out


def _hip_delivered(card) -> bool:
    """卡里是否已有**真 HIP 产物**（HIP 本体源或 impl-hip-native 有效记录）。

    注意：lightop 换库适配器**不算**（attempt-36 教训：那会变成绕开 HIP 的捷径）。
    """
    card = Path(str(card))
    try:
        text = (card / "kernels" / "moe_ops.cpp").read_text(
            encoding="utf-8", errors="replace")
        if "TODO(agent)" not in text:
            return True
    except OSError:
        pass
    try:
        # `dev/` 也算：op-flash-mla 的手写 HIP 就在 dev/*.hip（不在 kernels/）。
        # 只扫 kernels/ 会把「已有真 HIP 产物」误判成「没有」⇒ 反复派 implement。
        _hip_dirs = [card / "kernels", card / "dev"]
        _cands = []
        for _d in _hip_dirs:
            for _pat in ("*.cpp", "*.hip", "*.cu"):
                _cands.extend(_d.glob(_pat))
        for p in _cands:
            try:
                t = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if "TODO(agent)" not in t and ("hip_" in t or "__global__" in t):
                return True
    except OSError:
        pass
    # ★ attempt-38 教训：非 BROKEN 但 19.55ms = 124x base 的朴素版也算「交付」
    #   → agent 机械交朴素实现就收工。HIP 交付要求性能 <= 1.5x base。
    best = None
    try:
        for f in (card / "runs" / "loop").glob("*.jsonl"):
            for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
                if '"impl-hip-native"' not in ln:
                    continue
                try:
                    r = __import__("json").loads(ln)
                except ValueError:
                    continue
                _dec = str(r.get("decision") or "")
                if _dec in ("", "ERROR") or "BROKEN" in _dec:
                    continue
                try:
                    c = float(r.get("cand_ms")); b = float(r.get("base_ms"))
                except (TypeError, ValueError):
                    continue
                if b > 0:
                    best = (c / b) if best is None else min(best, c / b)
    except OSError:
        pass
    return best is not None and best <= HIP_MAX_RATIO


def ctx_engine_path() -> str:
    """本引擎 loop.py 的绝对路径（快速公路命令要用，agent 复制即跑）。"""
    return str(Path(__file__).resolve().parent / "loop.py")


def _real_hip_candidates(card, cands) -> list:
    """真正交付了 HIP 实现的候选（声明 hip 且实现体不是 Triton 伪装）。

    真臂 2026-12-05 实测：把 impl-fastmath 候选写成 `language: hip`
    （实现是 Triton）就能让 next 以为「已有 hip 候选」→ 不再派强制换语言动作。
    `run` 已被「声明与实现不符」门拦住，但 `next` 也必须同源判断，
    否则方向指引被假声明带偏。
    """
    out = []
    try:
        esc = _load("escalation")
        mismatch = getattr(esc, "_declared_language_mismatch", None)
    except Exception as e:                               # noqa: BLE001
        # 可恢复：加载失败→无法校验，但保持旧的「不校验」行为，只显式告警。
        _failclosed_warn(
            "nextstep._real_hip_candidates",
            "escalation 加载失败（%s: %s）—— 无法校验声明/实现一致性"
            % (type(e).__name__, e))
        mismatch = None
    for c in cands or []:
        if str(c.get("language") or "").strip().lower() not in ("hip", "asm"):
            continue
        if mismatch is not None:
            try:
                if mismatch(card, c):
                    continue
            except Exception as e:                       # noqa: BLE001
                # ★ C 类 #31（P2-C）：mismatch 检查异常 → 原来当作「没有 mismatch」
                #   放行（假声明能骗过 next）。OPS_FAILCLOSED=1 时不能验证就不算
                #   已交付（跳过该候选），默认仍按旧行为放行。
                if _failclosed_warn(
                        "nextstep._real_hip_candidates",
                        "声明/实现不一致检查抛错（候选 %r，%s: %s）—— "
                        "不把它算作已交付" % (c.get("id"), type(e).__name__, e)):
                    continue
        out.append(c)
    return out


def _candidate_sort_key(cand, recs, base_priority=None, req=None,
                        level_done=None):
    """挑候选的排序键：**低于路由层的排最后** → 该层是否走完 → 层级 → priority。

    · 默认（`req` 为空 = 没有瓶颈信号，或调用方没有卡片上下文）：
      **未走完的低层优先**，与旧行为逐位一致 —— 第 1 项恒 0、后三项就是原来的
      `(是否走完, 层级, priority)`。这是兼容性关键（测试与老调用方都按它写）。
    · 有路由（`req` 非空）：**低于 req 的候选排最后**（`run` 的强制门一定拒，
      引擎不能给一条自己会拒绝的指令）；等于/高于 req 的按原层级与 priority。

    `level_done` 传 card-aware 包装（plan_next 里是 `_route_done`）；不传则
    退回旧判据 `_level_exhausted`（无卡片的调用方/单测）。
    """
    lv = _level_of(cand)
    if level_done is not None:
        done = level_done(lv) if lv else False
    else:
        done = _level_exhausted(recs, lv) if lv else False
    pri = cand.get("priority", 99)
    if base_priority is not None:
        pri = base_priority
    return (1 if _below_route(cand, req) else 0,
            1 if done else 0,
            _level_rank(cand), pri)


def _slug(text: str) -> str:
    """把库名/候选 id 变成可做文件名的片段（`aiter-ck-moe` → `aiter_ck_moe`）。"""
    import re as _re
    out = _re.sub(r"[^0-9a-zA-Z]+", "_", str(text or "")).strip("_").lower()
    return out or "lib"


def _skip_level_note(pool, chosen, recs, all_cands=None, req=None,
                     level_done=None, route_note="") -> str:
    """选了高层候选时，显式说明**跳过了哪些低层、为什么**（业主 B3 判据）。

    为什么必须写：不写的话 agent 看到 P2 候选只会照着做，
    永远不会知道「P0 换库根本没试」——那是本仓最贵的浪费（最便宜的一层被跳过）。

    理由只写**能从数据读出来的**，不编（按优先级取第一条）：
      · 有瓶颈路由：该层低于路由层 → **路由有意跳过**（run 会拒，附路由 reason 短摘要）
      · 该层已走完（新判据 `level_done` = `escalation.level_spent`）→ 走完了
      · 该层候选已实现（不在待实现池里）→ 会在跑实验时处理
      · 该层候选被前提拒（`premise_rejected`）→ 不可跑
    """
    lv = _level_of(chosen)
    if not lv:
        return ""
    rank = _level_rank(chosen)
    universe = list(all_cands or pool or [])
    lower = [c for c in universe
             if c is not chosen and _level_of(c) and _level_rank(c) < rank]
    if not lower:
        return ""

    def _done(level: str) -> bool:
        if level_done is not None:
            return bool(level_done(level))
        return _level_exhausted(recs, level)

    by_level = {}
    for c in lower:
        by_level.setdefault(_level_of(c), []).append(c)
    parts = []
    # 路由有意跳过的层合并成一条（逐层重复 reason 会把 why 撑得读不完）
    _route_skipped = [l for l in LEVEL_ORDER if l in by_level and req
                      and _below_route(by_level[l][0], req)]
    if _route_skipped:
        parts.append("跳过 %s（低于瓶颈路由层 %s，run 的强制门会拒）%s"
                     % (", ".join(_route_skipped), req,
                        ("：" + route_note) if route_note else ""))
    for l in LEVEL_ORDER:
        if l not in by_level or l in _route_skipped:
            continue
        cs = by_level[l]
        if _done(l):
            why = "该层已走完（候选池耗尽/连续 NO_GAIN，判据同 run 的强制门）"
        elif all(c in (pool or []) for c in cs):
            why = "待实现（下一条会先做它）"
        else:
            why = "候选已实现，跑实验分支会先跑它"
        parts.append("跳过 %s（%s）" % (l, why))
    return ("；" + "；".join(parts)) if parts else ""


def _other_workable(pool, rejected) -> bool:
    """池子里还有没有**没被前提否决**的候选。

    为什么要这个判据：一条候选撞硬结论不该关停整张卡。
    实测 op-moe-layer-l1：28 条里 1 条 split-K 被证伪 → 原逻辑直接 stop，
    27 条候选（含 4 条 P0 换库）全被无视。
    """
    rid = {id(c) for c, _ in (rejected or [])}
    return any(id(c) not in rid for c in (pool or []))


#: 卡骨架（task_type=card 的下游产物）。缺任何一个就说明卡还没建好。
#: 只列**跑 nextstep 必需**的三件；variants/shapes/contract 由 op_bootstrap
#: 一起产出，但老卡/夹具可能没有，不拿来当"卡不存在"的判据（会误伤）。
CARD_FILES = ("candidates.yaml", "_common.py", "bench/ab.py")

#: 12 类里各命令用到的脚本（绝对路径：调用者 cwd 不一定是仓库根）。
_DERIVE_PY = _REPO / "Plugins" / "ops" / "skills" / "op-roofline" / "derive.py"
_ISA_PROBE = _REPO / "scripts" / "tools/isa_probe.py"
_DISTILL = _REPO / "scripts" / "tools/distill_knowledge.py"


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


def _need(*items) -> list:
    """`detail.need` —— **我拿不到**的东西（题面/数据/字段），得由人/外部提供。

    为什么必须是结构化 list 而不是往 `cmd` 里塞一句话：`cmd` 的契约是
    「一条能直接粘进 shell 的命令」（`instrument/prompts/next_step.md`），
    把「请提供 shapes.yaml」写进 cmd，agent 复制粘贴得到的是一条报错。
    """
    return [str(x) for x in items if str(x).strip()]


def _manual(*steps) -> list:
    """`detail.manual_steps` —— **要你动手**的事（写代码/填 YAML/改配置）。

    与 `need` 的区别只有一个：**谁能补**。
      · `need`          agent 自己也造不出来的外部输入（题面、实测数据）；
      · `manual_steps`  agent 自己就能做，但**没有一条可复制粘贴的 shell
                        命令能替代**（写 kernel 代码不是命令；改 YAML 也不是）。
    混为一谈的后果：agent 以为这两类都能"跑条命令解决"，于是去找命令，
    找不到就自己发明一个 —— 正是 `cmd` 契约被破坏的那条路径。
    """
    return [str(x) for x in steps if str(x).strip()]


def _fix_steps(problems) -> list:
    """预检问题 → 「要你动手」的具体步骤（只分类，不改问题本身）。

    预检的问题绝大多数落在两类：代码（`_common.py` 的实现）与登记
    （`candidates.yaml` 的字段）。这里按问题文本归类给出落点，
    避免只丢一句「看下面的 problems 逐条修」——那句话是散文，不是命令，
    也没有告诉 agent 该动哪个文件。
    """
    steps = []
    for p in (problems or []):
        t = str(p)
        if "[占位符]" in t or "build_inputs" in t:
            steps.append("在 `_common.py` 里实现 build_inputs()（按 shapes.yaml 造输入）")
        elif "reference" in t:
            steps.append("在 `_common.py` 里实现 reference()（真实数学，正确性的唯一锚）")
        elif "不在可跑清单" in t:
            steps.append("把该变体登记进 `_common.py` 的 VARIANTS（或 HIP_VARIANTS）")
        elif "缺适配器" in t:
            steps.append("补该卡的 `bench/ab.py` 适配器（缺它没有测量入口）")
        elif "direction" in t or "方向" in t:
            steps.append("修 `candidates.yaml`：候选的 direction 必须是 directions 段里的 id")
        elif "done_when" in t:
            steps.append("给已 adopted 的候选补 `done_when`（一条能裁决的命令）")
        elif "bottleneck" in t or "瓶颈" in t:
            steps.append("先补齐分析层的 bottleneck 记录（roofline.json 的 bound/evidence）")
        # ★ 2026-12-04：`run` 的四项纪律字段。原来被拒时只打印「缺 X」，
        # 不告诉人该怎么填 —— 实测每张新卡第一次 run 都卡在这里，
        # 而这四个字段的形状在 `selfdev.derive_forge_disciplines()` 里有现成样例。
        elif "cost_account" in t:
            steps.append(
                "在 `candidates.yaml` 该候选下补 `cost_account`（五个键，缺一不可）："
                "`saves`（省了什么：字节/kernel 数）、`adds`（新增什么开销）、"
                "`fits`（LDS/VGPR/驻留放不放得下）、"
                "`verdict`（net_positive / neutral / net_negative / unknown）、"
                "`basis`（**依据**，不能只写结论）。"
                "判 neutral/net_negative 的候选会被直接判 refuted、不消耗实验轮次")
        elif "change_scope" in t:
            steps.append(
                "补 `change_scope`：一句话说清**这一条改动的范围**（一次只改一处）。"
                "同一条候选里合并了多个改动时，必须拆成多条候选，"
                "否则 ablate 分不出是哪个改动带来的收益")
        elif "expected_evidence" in t or "precise_target_evidence" in t:
            steps.append(
                "补 `expected_evidence` 与 `precise_target_evidence`："
                "**预期看到什么证据**（精确到哪个指标、哪一行输出）。"
                "写「预期快 10%」不算证据 —— 证据是 "
                "`runs/loop/*.jsonl 里 tag=X 的 cand_ms 低于 base` 这种可核的句子")
    # 去重保序：两条问题常常落在同一个落点上（例如 direction 拼错会同时
    # 触发「不在 surfaces.yaml」和「不在 directions 段」），重复的行只会
    # 让 agent 以为要改两处。
    seen, uniq = set(), []
    for s in steps:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq or ["按下面 problems 逐条修（改代码或改 candidates.yaml），修完重跑 next"]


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
    # ★ 2026-12-04 修：这几处原来在**同一个 dict 里写两次 `"reason"`**
    # （一次错误码、一次人读说明），后者覆盖前者 → 码永远读不到。
    # 按 DATA-CONTRACT-AUDIT §三① 拆成 `reason`(code) + `reason_detail`(text)。
    if not p.is_file():
        return dict({"done": False, "reason": "missing_file", "layer": None,
                     "reason_detail": ("缺 %s（分析层没产出：binding/layer/天花板"
                                       "都没有）" % "roofline.json")}, **sc)
    sd = _load("selfdev")
    if sd is None:
        return dict({"done": False, "reason": "selfdev_missing", "layer": None,
                     "reason_detail": "engine/selfdev.py 加载不了，无法判 layer"},
                    **sc)
    try:
        diag = sd.diagnose(card)
    except Exception as e:                                   # noqa: BLE001
        return dict({"done": False, "reason": "diagnose_error", "layer": None,
                     "reason_detail": ("读 roofline.json 失败：%s: %s"
                                       % (type(e).__name__, e))}, **sc)
    if not diag.get("ok"):
        return dict({"done": False,
                     "reason": diag.get("reason") or "layer_invalid",
                     "layer": diag.get("layer"), "diag": diag,
                     "reason_detail": (diag.get("reason_detail")
                                       or diag.get("reason")
                                       or "roofline.json 的 layer 不可用")},
                    **sc)
    return dict({"done": True, "reason": "ok", "layer": diag.get("layer"),
                 "diag": diag,
                 "reason_detail": diag.get("reason_detail") or ""}, **sc)


def _first_shape(card) -> str:
    """给 derive 用的档位名。没有就返回 ""。

    ★ 2026-12-04 修：**跳过 CI 自检档**（`tiny`/`smoke`/`ci`/`selfcheck`）。
    原来只取 `next(iter(shapes))`，而多张卡的 shapes.yaml 第一条正是 `tiny`——
    它自己的注释写着「规模缩小到几秒跑完，**不用于性能结论**」。
    拿它推 roofline = 用错的分母：实测 op-moe-w8a8 tiny 的 I=1024 而真档
    I=14336（差 14 倍），binding 会判反，且这条错误还会一路带进 analyze 命令。

    优先 decode 档（工作量最大、信号最容易暴露问题），其次第一个非自检档；
    全是自检档时退回第一个（不返回 ""：卡里确实只有它，让人看到那个形状）。
    """
    try:
        shapes = _load("card").load_shapes(card) or {}
    except Exception:                                        # noqa: BLE001
        shapes = {}
    if not isinstance(shapes, dict) or not shapes:
        return ""
    _SKIP = ("tiny", "smoke", "ci", "selfcheck")
    real = [s for s in shapes if not any(t in str(s).lower() for t in _SKIP)]
    pool = real or list(shapes)
    decode = [s for s in pool if str(s).lower().startswith("decode")]
    return str((decode or pool)[0])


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


#: 需要**逐卡** `roofline_inputs.json` 的 derive 模型。
#: 只登记确实必读该文件的：`grouped-gemm` 的 fn 是 `derive_grouped_gemm`
#: （`models/grouped_gemm.py:726`），E/H/I/TOPK/route_counts/tile/achievable_tf/
#: measured_us 全是必填位置参数 —— 缺一个 derive 直接 SystemExit/TypeError。
#: matmul / reduce_lastdim / sparse_mla 能用通用 CLI + shapes.yaml 算，不需要它。
_NEEDS_CARD_INPUTS = frozenset({"grouped-gemm"})

#: 模型名 → 是否必读 `<卡>/roofline_inputs.json`。
#:
#: **这条不该是手写清单**：2026-12-04 把 `DERIVE_MODEL` 扩到 57 条后，
#: `op-moe-w8a8` 从「查不到模型」变成「查到 grouped_gemm」，但本表没同步，
#: 于是 `analyze_cmd` 吐出 `derive.py grouped_gemm -C <卡>` —— 那条命令
#: 必读 roofline_inputs.json，**保证失败**（实测 rc=1）。
#: 判据本来就写在模型自己身上：`MODEL_SPEC['fn'] != "analyze"` 的模型
#: 不走通用 CLI 分发，只能靠逐卡参数。所以从模型文件读，不另立清单。
_MODEL_NEEDS_INPUTS_CACHE = {}


def _model_needs_card_inputs(model: str) -> bool:
    """这个模型是不是必读逐卡 `roofline_inputs.json`（读模型自己的 MODEL_SPEC）。"""
    if not model:
        return False
    if model in _MODEL_NEEDS_INPUTS_CACHE:
        return _MODEL_NEEDS_INPUTS_CACHE[model]
    need = model in _NEEDS_CARD_INPUTS          # 保守兜底：查不到文件时仍挡住已知的
    try:
        import importlib.util
        path = _REPO / "Plugins/ops/skills/op-roofline/models" / (
            str(model).replace("-", "_") + ".py")
        if path.is_file():
            spec = importlib.util.spec_from_file_location(
                "_probe_model_%s" % str(model).replace("-", "_"), str(path))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            ms = getattr(mod, "MODEL_SPEC", {}) or {}
            need = str(ms.get("fn") or "") not in ("", "analyze")
    except Exception:                                        # noqa: BLE001
        pass
    _MODEL_NEEDS_INPUTS_CACHE[model] = need
    return need


def _card_roofline_inputs(card) -> dict:
    """`<卡>/roofline_inputs.json` 读得出 dict 就返回；没有/读不出返回空 dict。"""
    d = _read_json(Path(card) / "roofline_inputs.json")
    return d if isinstance(d, dict) else {}


def _needs_missing_card_inputs(card, model=None) -> bool:
    """这张卡**确定**会用逐卡模型、但缺 `roofline_inputs.json` 吗？

    判据要**窄**，否则会把「不知道模型」的旧卡/夹具也判成不可达：

      · `contract.yaml` 存在且写了 `op:`（= 这张卡自己声明了算子）
      · 该 op 推出的模型在 `_NEEDS_CARD_INPUTS` 里（要逐卡参数）
      · 卡里没有可用的 `roofline_inputs.json`

    三条同时成立，才认定「引擎给的 derive 命令**必然失败**」→ 空 cmd + need。

    没有 `contract.yaml` / 没写 op 的卡（老卡、单测夹具）**不触发**：
    那种情况下连模型都定不下来，多给一条通用 derive 命令仍可能有用
    （反正是探索），直接判不可达反而会把可跑的路径挡死。
    """
    if model is None:
        model = _derive_model(card)
    if not _model_needs_card_inputs(model):
        return False
    try:
        contract = _load("card").load_contract(card) or {}
    except Exception:                                        # noqa: BLE001
        return False
    if not str(contract.get("op") or "").strip():
        return False
    return not _card_roofline_inputs(card)


def analyze_cmd(card) -> str:
    """补分析命令：derive.py <模型> -C <卡> --shape <第一档形状>。

    **P0-B（fix-orphan, 2026-12-03）· 引擎推荐的下一步不许保证失败**

    模型是 `grouped-gemm`（唯一要逐卡参数的）而卡里没有
    `roofline_inputs.json` 时，原来照样吐 `derive.py grouped-gemm -C <卡>`。
    而 derive.py 对这个模型**必读**该文件（`derive.py:184-187`），
    读不到直接 SystemExit → 这条命令 100% 失败、且不产任何产物。

    实测 6 张卡 analyze 自愈率 **1/6**，唯一成功的那张正好是全仓唯一带
    `roofline_inputs.json` 的 op-moe-layer-l1；其余 5 张 rc=1/无产物。

    ⇒ 这种情况返回**空串**，由 analyze 分支补 `blocked_by` + `need`
    （`fail-closed` 优于 `fail-guaranteed`）。

    ## ★ 2026-12-04 修（业主：「能测就测，别让流程走不动」）

    原来这里只给空串 —— 对 op-moe-topk-gating / op-moe-w8a8 这种卡，
    analyze **永远停在「需要你提供 roofline_inputs.json」**，而其中大多数字段
    卡里本来就写着（shapes.yaml 的 E/H/I/M、baselines 的 tile、
    constants.yaml 的 cu_count）。**这不是「缺数据」，是「没接线」**。

    `scripts/roofline_inputs.py` 能从卡内登记推导这些结构性字段，实测类
    （measured_us / achievable_tf / route_counts）写 null = 未知（derive 要求的口径）。
    所以现在返回**两条命令串联**：先推导/写 inputs，再跑 derive ——
    是一条真能跑通的命令（推导不齐时它自己 rc=1 并列出缺哪几个字段）。
    """
    model = _derive_model(card)
    if _needs_missing_card_inputs(card, model):
        shape = _first_shape(card)
        _gen = ("python3 -I %s --card %s%s --write && " % (
            _q(_REPO / "scripts" / "roofline_inputs.py"), _q(card),
            (" --shape %s" % _q(shape)) if shape else ""))
        extra = " -C %s" % _q(card) + ((" --shape %s" % _q(shape)) if shape else "")
        return "%s" % (_gen
                       + "python3 -I %s %s%s" % (_q(_DERIVE_PY), model, extra))
    shape = _first_shape(card)
    extra = " -C %s" % _q(card) + ((" --shape %s" % _q(shape)) if shape else "")
    return "python3 -I %s %s%s" % (_q(_DERIVE_PY), model, extra)


def analyze_need(card, rs=None) -> list:
    """analyze 的 `detail.need`：只写「缺什么、怎么补」。**不泄题**（不写瓶颈/该改哪）。

    两类：
      ① cmd 为空（逐卡模型缺 roofline_inputs.json）→ 缺哪个文件、字段从哪来。
      ② roofline.json 有了但 `layer` 不可判定（`layer=measured`）→
         判 layer 需要**同形状实测耗时**（`derive_layer` 的第一条判据就是
         `measured <= compute_floor*1.3`），没有它永远判不出层。
         这里只说要补什么，不暗示瓶颈在哪。
    """
    model = _derive_model(card)
    if _needs_missing_card_inputs(card, model):
        # ★ 2026-12-04 修：不再只说「需要你提供 roofline_inputs.json」。
        # 结构性字段卡里就有（由 scripts/roofline_inputs.py 推导），
        # 实测类给**测法命令**。所以这里是「下一步怎么把它测出来」，不是
        # 「拿不到、你先补」。`analyze_cmd` 会把推导与 derive 串成一条命令。
        return [
            "%s/roofline_inputs.json 还没生成 —— 先跑 "
            "`python3 -I <repo>/scripts/roofline_inputs.py --card %s --write`"
            "（E/H/I/M/TOPK/tile/cu_count 从卡内登记推导；实测类写 null=未知）"
            % (Path(card).name, Path(card)),
            "若它 rc=1 说「缺 tile」：从本卡 baselines 的 `g1=dict(BM=…,BN=…,BK=…,"
            "num_warps=…,num_stages=…)` 抄真值填进 roofline_inputs.json 的 kwargs.tile"
            "（tile 决定 LDS/驻留，不允许猜）",
            "measured_us 测法：跑一次基线 `loop.py -C <卡> run <tag>`，再给 "
            "roofline_inputs.py 加 `--from-ledger` 重生成（取可 claim 的最小实测）",
            "achievable_tf 测法：`python3 -I Plugins/ops/skills/op-roofline/tools/"
            "calibrate_bf16_peak.py`（同形状 dense 实测可达；标称峰值不许当分母）",
            "route_counts 测法：跑一遍卡内 build_inputs + gate，对 expert id 做 bincount；"
            "不给则模型按均匀路由假设并标注",
            "生成后：`python3 -I <repo>/Plugins/ops/skills/op-roofline/derive.py %s "
            "-C %s --shape %s`" % (model, Path(card), _first_shape(card) or "<档位>"),
        ]
    if rs is not None and rs.get("reason") not in (None, "ok", "missing_file"):
        # roofline.json 存在但层判不出来：缺的是**同形状实测**，不是算力模型。
        return [
            "%s 这个档位的同形状实测耗时（µs）—— 判 layer 要拿实测去比地板；"
            "没有实测算不出「离地板多远」" % (_first_shape(card) or "<shapes.yaml 档位>"),
            "补法：跑一次基线把这个数拿到，写进 %s 的 measured_us"
            "（或 derive 的 --measured-ms）" % _rel(Path(card).name, "runs/loop/*.jsonl"),
            "拿到后重跑 next —— analyze 会用新证据重判 layer",
        ]
    return []




# ---------------------------------------------------------------- 死锁 A/B 判据
#
# ★ 2026-12-03 死锁 A：「paired 把自己配给自己」。
#   无冠军分支取「账本里最好的一条」当 candidate，又拿 `defaults.base` 当 control；
#   两者同源时（calibration 轮的 baseline-ref 正是 defaults.base）→ 命令自比 →
#   `paired.py` rc=2「--control 与 --candidate 是同一个 tag」→ 下一轮还是同一句。
#
#   修法选 **A2（cmd="" + need）**，不选 A1（改推 ab_test）：
#     · A1 的 ab_test 命令在这里**必然也是坏命令**：`runnable` 只收「变体已实现
#       且还没跑过」的 pending 候选，而自比场景的前提恰恰是**队列空/该变体已跑过**
#       —— 推 run 只会得到一条重复记录（拿同一个实现跟自己比），既烧 GPU 又不产生
#       新信息，等于把 fail-guaranteed 换个壳。
#     · hengon 的纪律：配对要两个**不同**实现（control 与 candidate 解析到同一个
#       变体时 paired.py 自己也会 rc=2）。第二个对照组只能由人从卡设计里指定
#       （选错就是拿两个不同基线比，这正是既有注释要防的）。
#     ⇒ 引擎不编第二个基线，如实说「缺对照组」。
#
# ★ 死锁 B：「explore --apply 无候选可写」。
#   队列空 + 无冠军时无条件推 `explore --apply`，但 explore 自己也可能出不了题
#   （最硬的一条：`explore_report()` 拿不到档位时**直接返回 0 条**）→ rc=1、
#   不改任何产物 → 下一轮还是同一句。**引擎不许推荐保证失败的命令**
#   （fail-closed 优于 fail-guaranteed）。

#: atlas 卡目录（判断「有没有 floor 来源」的第二个位置，与 floor.py 同源）。
_ATLAS_CARDS = _REPO / "Plugins" / "ops" / "op-atlas" / "cards"


def _has_floor_source(card) -> bool:
    """这张卡**有没有** explore 能用的地板来源（derive 模型 / atlas 卡）。

    只看「文件/登记在不在」，**不跑 derive**（`plan_next` 每次 next 都会调，
    起子进程不可接受）。判据与 `engine/floor.py::resolve(sources=("derive","atlas"))`
    的两个来源一一对应：
      · derive：`contract.yaml` 的 op 在 `floor.DERIVE_MODEL` 里登记过，且有档位；
      · atlas ：`op-atlas/cards/<atlas_id>.yaml` 存在（floor.py 的 `atlas_spec` 第一步）。
    """
    try:
        cardio = _load("card")
        shapes = cardio.load_shapes(card) or {}
        contract = cardio.load_contract(card) or {}
        op = str(contract.get("op") or "")
        model = (getattr(_load("floor"), "DERIVE_MODEL", {}) or {}).get(op)
        if model and shapes:
            return True
    except Exception:                                        # noqa: BLE001
        pass
    try:
        return (_ATLAS_CARDS / ("%s.yaml" % _load("card").atlas_id(card))).is_file()
    except Exception:                                        # noqa: BLE001
        return False


def explore_cannot_propose(card, variants=None) -> tuple:
    """explore **必然出不了题**吗？返回 (bool, 缺什么)。

    **判据要窄**（失败关闭的边界：只覆盖确定失败），三条与
    `engine/cli.py::explore_report()` / `engine/propose.py` 的早退条件对应：

      ① 拿不到档位（shapes.yaml 为空）→ `explore_report` 直接返回 proposals=[]
         （`pick_shape()` 返回 None 就 return）。
      ② 攻击面白名单为空 → `propose.allow()` 会把每一条方向都拒掉。
      ③ 没有已实现变体 **且** 没有地板来源 → 规则 0（校准候选）出不来，
         而 `propose()` 在「既没有 derive 模型也没有 floor」时直接 return out。

    取不到/判不出时一律返回 False（**按能出题处理**）—— 宁可保留原命令，
    也不把一条可能能跑的路径挡死。只有三条里任一成立才判「必然失败」。
    """
    try:
        shapes = _load("card").load_shapes(card) or {}
    except Exception:                                        # noqa: BLE001
        shapes = {}
    if not shapes:
        return True, "shapes.yaml 没有任何档位 —— explore 拿不到档位，"
    try:
        _sig_mod = _load("signals")
        surfaces = _sig_mod.load_surfaces()
    except Exception:                                        # noqa: BLE001
        _sig_mod, surfaces = None, None
    if surfaces is not None and not surfaces:
        return True, "攻击面白名单（surfaces.yaml）为空 —— explore 出不了任何方向，"
    if variants is None:
        variants = implementable_variants(card)
    # ③ 逐条对齐 `propose()` 的**两条产出口**（除此之外它产 0 条）：
    #    · 规则 0：`achieved_us` 为空 **且** 有已实现变体 → 校准候选；
    #    · 其余规则：需要 `roof`（derive）或 `floor_src`（atlas 地板）。
    # 两者都不成立 ⇒ `propose()` 必在早退处返回 0 条。
    # 注意 `achieved_us` 来自 runs/loop（纯文件读，不起子进程），可以放心算。
    _achieved = None
    if _sig_mod is not None:
        try:
            _achieved = _sig_mod.achieved_us(card)
        except Exception:                                    # noqa: BLE001
            _achieved = None          # 算不出 ⇒ 当「没有实测」处理（按能出题）
    _rule0 = (_achieved is None) and bool(variants)
    if _rule0 or _has_floor_source(card):
        return False, ""
    _why = ["既没有可用的地板来源（derive 模型 / atlas 卡）—— 除校准外的规则都缺输入"]
    if _achieved is not None:
        _why.append("而账本里已有实测，explore 的校准候选（规则 0）也不再出题")
    if not variants:
        _why.append("卡里也没有已实现的变体可作校准基线")
    return True, "，".join(_why) + "，"


def _pmc_reading_present(card) -> dict:
    """这张卡**现在**有没有可用的 PMC 读数（`_stage_evidence_present(card,"pmc")` 的别名）。

    ## 时序，不是策略（2026-12-04，业主指出）

    业主：「当走到需要深度优化的时候，那必然需要拿到 PMC 数据的，
    跟我们现在的有没有 PMC 数据没关系」+「不仅仅是有 pmc，还有 roofline、isa
    等等，这些都是走到流程阶段才会有的，不是预设的」。

    ⇒ 「定方向该不该有 PMC」不是要不要的**策略**问题，是**时序**问题：
      建卡（card）在 analyze 之前，物理上不可能有读数；
      定方向（direction）在 analyze 之后，**应该**有。

    实现上**不给 PMC 开特例** —— 走 `STAGE_EVIDENCE` 的通用判据，
    每个阶段问「你的产物在不在」。PMC 的产物是 `pmc_crosscheck` /
    `measured_us` / `runs/pmc/*.csv`。

    **不认**：只有 `binding`/`bound` 这类**推断**字段 —— 那是模型的结论，
    不是读数（`DATA-CONTRACT-AUDIT` §二 缺失 5 说的就是这种「门槛是拍出来的」）。
    """
    return _stage_evidence_present(card, "pmc")


#: 每个阶段「走到过」的物证。**判据是产物，不是策略**。
#:
#: 业主 2026-12-04：「不仅仅是有 pmc 还有其他的数据，比如说 roofline、isa 等等
#: 这些都是走到流程阶段才会有的，不是预设的」。
#: ⇒ 不给 PMC 开特例。**每个阶段都有自己的产物**，问「这阶段走到过吗」
#:   就是问「它的产物在不在」。这张表是唯一真源，新增阶段只加一行。
STAGE_EVIDENCE = {
    # 阶段      : (说明, [产物相对路径 glob], roofline.json 里算数的键)
    "baseline":  ("runs/loop/*.jsonl 有记录", ["runs/loop/*.jsonl"], ()),
    "analyze":   ("roofline.json 的 binding/layer", ["roofline.json"],
                  ("binding", "layer")),
    "pmc":       ("PMC 实测读数", ["runs/pmc/*.csv", "pmc.txt"],
                  ("pmc_crosscheck", "measured_us", "achieved_tf")),
    "isa":       ("反汇编证据", ["runs/isa/*.json"], ()),
    "ablate":    ("消融归因记录", ["runs/ablate/*.jsonl"], ()),
    "paired":    ("配对复测记录", ["runs/paired/*.jsonl"], ()),
    "deliver":   ("交付物", ["results/bench_std.json", "report.md"], ()),
}


def _stage_evidence_present(card, stage) -> dict:
    """这个**阶段**有没有留下物证。返回 `{ok, reason, source, stage}`。

    为什么统一（2026-12-04 业主指出）：PMC / roofline / ISA 都是
    **走到那一步才有的产出**，不是预设条件。所以判据统一成
    「该阶段声明的产物在不在」，不给任何一个阶段开特例。

    为什么**不认** `binding`/`bound` 这类推断字段（对 analyze 也只认
    `binding` 这种结论）：`DATA-CONTRACT-AUDIT` §二 缺失 5 说的正是
    「门槛是拍出来的」——模型算出来的结论不能当读数。
    """
    spec = STAGE_EVIDENCE.get(str(stage))
    if not spec:
        return {"ok": False, "stage": stage, "source": None,
                "reason": "未知阶段 %r（STAGE_EVIDENCE 没有登记）" % (stage,)}
    _desc, globs, ro_keys = spec
    card_p = Path(str(card))
    # ① roofline.json 里的键（只有登记过的阶段才查）
    if ro_keys:
        try:
            ro = json.loads((card_p / "roofline.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            ro = None
        if isinstance(ro, dict):
            for k in ro_keys:
                v = ro.get(k)
                if isinstance(v, dict) and v:
                    return {"ok": True, "stage": stage,
                            "source": "roofline.json::%s" % k, "reason": ""}
                if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                    return {"ok": True, "stage": stage,
                            "source": "roofline.json::%s" % k, "reason": ""}
                if isinstance(v, str) and v.strip() and v not in ("unknown", "null"):
                    return {"ok": True, "stage": stage,
                            "source": "roofline.json::%s" % k, "reason": ""}
    # ② 文件产物
    try:
        for pat in globs:
            hits = list(card_p.glob(pat))
            # jsonl/csv 要**非空**：空文件 = 阶段开了个头但没产出
            for h in hits:
                try:
                    if h.stat().st_size > 0:
                        return {"ok": True, "stage": stage,
                                "source": h.relative_to(card_p).as_posix(),
                                "reason": ""}
                except OSError:
                    continue
    except OSError:
        pass
    return {"ok": False, "stage": stage, "source": None,
            "reason": "没有 %s 的物证（%s；查过 %s）"
                      % (stage, _desc, ", ".join(globs) or "roofline.json 的键")}


def direction_plan(card, cid, variants=None) -> dict:
    """direction 分支的 `cmd` / `need` / `blocked_by`（死锁 B 的 fail-closed 出口）。

    · 能出题 → 原样给 `explore --apply`（**正常卡行为完全不变**）；
    · 必然出不了题 → `cmd=""` + `need`（人给方向/补输入）+ `blocked_by`，
      不再推一条 100% 失败的命令。

    need 只写「缺什么、落到哪」，**不写瓶颈/该改哪里**（不泄题）。
    """
    cannot, why = explore_cannot_propose(card, variants)
    if not cannot:
        return {"cmd": _command("explore", repo=_REPO, card=card),
                "need": [], "blocked_by": [], "why_suffix": ""}
    name = Path(card).name
    return {
        "cmd": "",
        "blocked_by": ["%s—— 引擎出不了题（不给保证失败的命令）" % why.rstrip("，")],
        "need": _need(
            "%s 的出题输入（下面缺哪样补哪样）" % name,
            "① 形状档位：%s（explore 按档位采信号；没有档位什么都算不出）"
            % _rel(name, "shapes.yaml"),
            "② 至少一个已实现变体：写进 %s 的 VARIANTS，"
            "或在 %s 里登记一条带 variant 的候选"
            % (_rel(name, "_common.py"), _rel(name, "candidates.yaml")),
            "③ 或者一个可用的地板来源：%s 里登记 derive 模型，"
            "或补 %s 的 floor_inputs"
            % (_rel(name, "contract.yaml"), "Plugins/ops/op-atlas/cards/<atlas-id>.yaml"),
            "或者直接给方向：在 %s 的 directions: 段写一条方向 + 该改哪个变体"
            % _rel(name, "candidates.yaml"),
        ),
        "why_suffix": " —— 但 **explore 现在必然出不了题**（%s），命令只会 rc=1 "
                      "且不改任何产物；缺的输入见下" % why.rstrip("，"),
    }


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


def _num(x) -> bool:
    """真数字（排除 bool：`isinstance(True, int)` 是 True，会骗过数值判断）。"""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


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

    ## 2026-12-04 修：跨仓库调用时误判成仓库根

    原判据只排除 `_REPO`（**运行这份代码的**仓库根）。实测：从
    `/workspace/tookit-skills` 调臂树里的引擎跑真臂卡时，`_REPO` 是臂内
    `skill/`，cwd 是 `tookit-skills` → 两者不等 → 且 cwd 有 `results/`
    → **返回了 cwd**，交付物写进 tookit-skills 仓库根。

    现在额外排除「任何仓库根」（以 `scripts/opverify.py` 为标志）——
    真臂的交付物该落在 **attempt 根**（cwd），而不是代码仓库。
    """
    card = Path(card)
    cwd = Path.cwd()
    try:
        _rc = cwd.resolve()
        _is_any_repo_root = (os.path.isfile(os.path.join(str(_rc), "scripts", "opverify.py"))
                             or (_rc / ".git").exists()
                             or _rc == _REPO.resolve()
                             or _rc == card.resolve())
        if not _is_any_repo_root:
            if ((cwd / "results").is_dir()
                    or any(_exists(cwd / f) for f in ("definition.json", "task.md"))):
                return cwd
    except OSError:
        pass
    return card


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


def _instrument_command(name, /, **ctx):
    """走 `instrument/prompts/commands.yaml` playbook 渲染命令。

    **为什么必须走 playbook**（2026-12-03 业主指出）：
    `cmd` 是给 agent 复制粘贴的，模板集中 `commands.yaml` 改一处全对；
    硬编码在 if/else 里既难读也会漂移（`judge.py:180` 已在用这套）。
    """
    import importlib.util as _ilu
    p = Path(__file__).resolve().parents[1] / "instrument" / "__init__.py"
    spec = _ilu.spec_from_file_location("_instrument_pb", str(p))
    m = _ilu.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.command(name, **ctx)


def _has_instrument_command(name) -> bool:
    """playbook 里有没有这条模板（没有就退回字面量，不抛异常）。"""
    try:
        import importlib.util as _ilu
        p = Path(__file__).resolve().parents[1] / "instrument" / "__init__.py"
        spec = _ilu.spec_from_file_location("_instrument_pb2", str(p))
        m = _ilu.module_from_spec(spec)
        spec.loader.exec_module(m)
        return name in (m._commands() or {})
    except Exception:                              # noqa: BLE001
        return False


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


def _route_perf_view(card):
    """A4 路线门用的**冻结口径**（`perf_targets.roofline_view`）。

    返回 view dict；模块不可用/抛错 → None（调用方按「不可判定」处理，
    **不回落**到 roofline.json 的旧字段 —— ADR-001）。
    """
    pt = _load("perf_targets")
    if pt is None:
        return None
    try:
        return pt.roofline_view(card)
    except Exception:                                    # noqa: BLE001
        return None


def _route_eval_hint(card, champ=None, cand=None) -> dict:
    """A4（2026-12-03）· **路线分流门** —— achieved/achievable 太低时必须先做路线评估。

    ## 为什么（真臂实测）

    `SKILL.md §5.1` 写着：「achieved/achievable < 0.90 且 gap > 1.2 → 先评估手写 HIP
    再 Triton」。但这只是**散文**，没有任何机器 gate。本卡实测 achieved 42%、
    gap 2.39（规则明确命中），agent 却全程在 Triton 里调 tile —— 而那正是
    `method_catalog §八` 记录的已知死路。

    ## 判据

    `ratio = perf_targets.roofline_view(card)["util"]`（= achieved/achievable，
    ADR-001 冻结口径）；`gap = view["gap"]`。**卡片在 roofline.json 声明了
    `gap`**（SKILL.md §5.1 的契约字段）且 `ratio < 0.90` 且 `gap > 1.2`
    → 需要路线评估。比值不再直读 roofline.json 的存量字段：那些值一漂移
    （54.73/102.49 那类）这道门就跟着误判（P1-D，2026-12-06）。

    ## 产出

    `{"needed": bool, "ratio":..., "gap":..., "reason":..., "cmd":...}`
    **不依赖** `implementations/registry.yaml`（该文件当前不存在），
    cmd 只给出「评估什么」的指引，结论由 agent 写进 candidates.yaml 的 `route_eval`。
    """
    # ★ 死锁2 修复（2026-12-03）：**已评估过就放行**。
    # 原来 cmd 让 agent「评估完把结论写进 candidates.yaml 的 route_eval 再 next」，
    # 但这个函数**从不读 route_eval** → agent 写了也没用 → 死循环。
    try:
        _c = (_load("card").load_candidates(Path(str(card)))
              if _load("card") is not None else {})
        _rev = (_c or {}).get("route_eval")
        if _rev:                       # dict 或 str 都认（非空即视为"评估过"）
            return {"needed": False, "route_eval": _rev,
                    "reason": "route_eval 已存在（已做过路线评估）"}
    except (OSError, ValueError, AttributeError):
        pass

    # ★ 口径单源（P1-D，2026-12-06）：ratio/gap 只认 `roofline_view`。
    #   旧实现直读 roofline.json 的 achieved_tf/achievable_tf/gap 三字段 ——
    #   那正是「同一张卡三个分母」的旧口径；ADR-001 后一律走唯一入口。
    view = _route_perf_view(card)
    if not isinstance(view, dict):
        return {"needed": False,
                "reason": "perf_targets.roofline_view 不可用（不拿旧字段兜底）"}
    ratio, gapf = view.get("util"), view.get("gap")
    if ratio is None or gapf is None:
        return {"needed": False, "ratio": ratio, "gap": gapf,
                "reason": "achieved/achievable 不可得（roofline_view=unknown，不猜）"}
    # 触发条件沿用**卡片契约**：A4 规则要求卡片在 roofline.json 里声明 `gap`
    # （SKILL.md §5.1）。没声明 = 该卡没有这条规则，不触发 —— 与迁移前一致
    # （迁移前还直读 achieved/achievable 相除；现在数值全部来自 view）。
    try:
        _d = json.loads((card / "roofline.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        _d = {}
    _declared_gap = _d.get("gap") if isinstance(_d, dict) else None
    if _declared_gap is None:
        return {"needed": False, "ratio": ratio, "gap": gapf,
                "source": "perf_targets.roofline_view（卡未声明 gap，A4 不触发）"}
    if ratio >= 0.90 or gapf <= 1.2:
        return {"needed": False, "ratio": ratio, "gap": gapf,
                "source": "perf_targets.roofline_view"}
    _lim = "-"
    if isinstance(_d, dict) and isinstance(_d.get("pmc_crosscheck"), dict):
        _lim = str(_d["pmc_crosscheck"].get("likely_limiter") or "-")
    return {
        "needed": True, "ratio": round(float(ratio), 4), "gap": gapf,
        "binding": view.get("binding"), "limiter": _lim,
        "source": "perf_targets.roofline_view",
        "reason": ("achieved/achievable=%.2f（<0.90）且 gap=%.2f（>1.2）—— "
                "按路线分流规则，**先评估换库/换后端/手写 HIP**，再考虑 Triton 内调参"
                % (ratio, gapf)),
        # **cmd 必须可执行**（2026-12-03 状态扭转审计：原来这里是纯注释，
        # 复制粘贴执行 = 什么都没干）。
        # 正解：跑 innovate.py 列出「P0–P3 全失效后」的候选（含换库/换后端方向），
        # 它自带 gate 且会读 roofline 的 binding/gaps。
        "cmd": _instrument_command(
            "innovate",
            innovate=_REPO / "scripts" / "innovate.py",
            card=card) if _has_instrument_command("innovate")
        else ("python3 -I %s --card %s"
              % (_q(_REPO / "scripts" / "innovate.py"), _q(card))),
    }


#: task_type → 该用哪些工具（**从 `tools/registry.py` 按 stage 生成**，2026-12-06 P0-B）。
#
# 历史（2026-12-03 真臂）：agent 36 次调用里 0 次用引擎工具，它想「逐 kernel 分解」
# 时自己写了 /tmp/probe.py —— 而我们有 kernel_trace。所以提示必须回答
# 「本步该用什么」，不是「有什么工具」。
#
# 以前这里是**手写**的 7 类 task_type × 12 条提示，与 toolbox TOOLS(17)、
# MCP 注册表(20) 三套名字对不上（attempt-59 的 MCP 调用数就是这么变 0 的）。
# 现在：历史 7 类的提示顺序保持原样（`registry.TASK_TOOL_OVERRIDES` 钉住），
# 其余 task_type 按 stage 从 registry 取（`registry.TASK_STAGE` →
# `registry.tools_for_stage`）—— stage 别名 analyze/profile/route/implement/
# verify/sediment 都可直接当 task_type 查，渲染同一份数据。
def _tool_registry():
    """按路径加载 `Plugins/ops/tools/registry.py`（单一真源；缺了返回 None）。"""
    try:
        import importlib.util as _ilu
        p = Path(__file__).resolve().parents[1] / "tools" / "registry.py"
        if not p.is_file():
            return None
        key = "_ops_tool_registry_ns"
        m = sys.modules.get(key)
        if m is None:
            spec = _ilu.spec_from_file_location(key, str(p))
            m = _ilu.module_from_spec(spec)
            sys.modules[key] = m
            spec.loader.exec_module(m)
        return m
    except Exception:                                    # noqa: BLE001
        return None


_REGISTRY = _tool_registry()

#: task_type → [(工具 id, 为什么)]。**只从 registry 取，不许再手写第二份**。
_TOOLS_OF_TASK = {}
if _REGISTRY is not None:
    for _tt in dict.fromkeys(tuple(_REGISTRY.TASK_STAGE)
                             + tuple(_REGISTRY.TASK_TOOL_OVERRIDES)):
        _items = _REGISTRY.task_tools(_tt)
        if _items:
            _TOOLS_OF_TASK[_tt] = list(_items)


def _tools_hint(task_type: str, card=None) -> str:
    """渲染「本步该用的工具」。空字符串 = 本步没有对应工具。

    `card` 给了就连「这条工具现在该怎么跑」一起印出来 —— 见 `_tool_cmd`。
    """
    items = _TOOLS_OF_TASK.get(str(task_type or ""))
    if not items:
        return ""
    lines = ["", "可用工具（**这一步该用，别自己写脚本**）："]
    for tid, why in items:
        lines.append("  · %-18s %s" % (tid, why))
    # ★ 2026-12-05 修：原来只印「用法：`loop.py toolbox --show <id>`」，而
    #   **那条命令当时跑不通**（loop.py toolbox 没有 --show，rc=2）。CLAUDE.md
    #   第 3 条规矩是「命令逐字抄 status 给的」—— 抄了就必挂。现在 --show 已补，
    #   但只给「去哪看」不如直接给**能跑的完整命令**：agent 的下一步是执行，
    #   不是再查一次文档。
    hint = ""
    cmd = _tool_cmd(items[0][0], card) if card is not None else ""
    if cmd:
        hint = "；本条的完整命令：`%s`" % cmd
    _n_all = len(_REGISTRY.SPECS) if _REGISTRY is not None else len(_TOOLS_OF_TASK)
    lines.append("  （全部 %d 个：`loop.py toolbox --all`；"
                 "这条工具的说明：`loop.py toolbox --show %s`%s）"
                 % (_n_all, items[0][0], hint))
    return "\n".join(lines)


def _tool_cmd(tool_id: str, card) -> str:
    """按 `toolbox.TOOLS` 渲染一条工具的**可复制命令**（绝对路径、{card} 已换）。

    取不到（toolbox 模块不在 / id 不存在 / 渲染失败）就返回 ""——
    宁可不给命令，也不给一条一跑就 FileNotFound 的假命令。
    """
    try:
        import importlib.util as _ilu
        p = Path(__file__).resolve().parent / "toolbox.py"
        if not p.is_file():
            return ""
        key = "_ops_toolbox_for_hint"
        m = sys.modules.get(key)
        if m is None:
            spec = _ilu.spec_from_file_location(key, str(p))
            m = _ilu.module_from_spec(spec)
            sys.modules[key] = m
            spec.loader.exec_module(m)
        t = m.by_id(tool_id)
        if t is None:
            return ""
        return str(m.render_command(t, card, m.repo_root()) or "")
    except Exception:                                    # noqa: BLE001
        return ""


def _pending_segment_tag(card):
    """已登记的 pending 分段 HIP 候选（impl-hip-gemm1/2）→ id；没有则空串。

    2026-12-05 attempt-46：整层 impl-hip-native 走 dense-8×/rocBLAS，7.1x 慢；
    而卡里早有 impl-hip-gemm1（P3/hip，PMC 靶 LDS 延迟）。语言晋升分支若仍派
    整层脚手架，agent 就会去写整层——这里统一优先分段。
    """
    for _c in (_load_candidates(card) or []):
        _cid = str(_c.get("id") or _c.get("variant") or "")
        _cl = str(_c.get("language") or "").strip().lower()
        if (_cid in ("impl-hip-gemm1", "impl-hip-gemm2")
                and str(_c.get("status") or "pending") == "pending"
                and _cl == "hip"):
            return _cid
    return ""



# ══════════════════════════════════════════════════════════════════════════
# P3.2 机械拆分（2026-12-06，P3.2-WIP 轨）
#
# `_plan_next_impl`（1956 行 / CC463）→ 上下文 `_PlanCtx` + 12 类判定器 + 调度器。
#
# **只搬代码，不改行为**（P3-SPLIT-PLAN §2/§4.3）。拆分方式与原守卫链的一一对应：
#   · `_PlanCtx`：原函数 2913–3216 行的前置计算（卡/账本/路由/冠军/`mk` 工厂），
#     加上原函数里夹在判定之间、被多处读取的共享状态（pending / premise_rejected
#     / done_variants / todo / runnable）。
#   · `plan_<task>(ctx, phase)`：12 类 task_type 各自的判定函数。原函数是一条
#     40 段串行守卫链，**同一个 task_type 会在不同位置出现**（stop 有 6 个出口、
#     deliver 有 4 个……），所以每个判定函数按原出现顺序分 phase；调度器
#     `_PLAN_STEPS` 的顺序 = 原守卫链顺序 = 行为不变的关键。
#   · `_prepare_*`：原函数里夹在判定之间的**只计算、不判定**的阶段（预算字段、
#     候选预筛、冠军链变量、收尾字段）。
#   · `_plan_next_impl` 只剩调度器：建 ctx → 按 `_PLAN_STEPS` 顺序短路。
#
# 为什么保留 phase 而不是「一个 task 一个函数只调一次」：原函数的判定顺序是
# 行为契约（例如「预算告急先交付」必须发生在「方向层」之前）。按 task 分组会
# 改变顺序；phase 让「按 task 归类代码」与「按原顺序求值」同时成立。
# ══════════════════════════════════════════════════════════════════════════


class _PlanCtx:
    """一次 `plan_next()` 判定的上下文（原 `_plan_next_impl` 的前置计算 + 共享状态）。

    生命周期 = 一次 `plan_next` 调用；不跨调用缓存，不写盘。
    """

    def __init__(self, card_dir, limit=MAX_LISTED):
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

        # ★ 2026-12-04：`todo` 与 `pending` **等价**（都是「待做」）。
        #
        # 实测 check_reachability.py 夹具用 `status: todo`，而原实现只认
        # `== "pending"` → pending 空 → 三用例（fix/sediment/stop）全掉进 direction。
        # 真卡历史与 surfaces/methods 骨架也用 `todo`，所以放宽的是代码而非夹具
        #（业主明令：不许为让测试过而改测试期望值）。
        _PENDING_STATES = ("pending", "todo")
        pending = [c for c in cands.get("candidates") or []
                   if isinstance(c, dict)
                   and str(c.get("status", "pending")) in _PENDING_STATES]
        proposed = [c for c in cands.get("candidates") or []
                    if isinstance(c, dict) and str(c.get("status")) == "proposed"]
        refuted = cands.get("refuted") or []
        # 证据只认本轮账本。**knowledge 绝不能进 calib**（它一旦进来，claim/D4
        # 就会把「卡的历史」算成「本臂本轮的工作」）。
        calib = [r for r in recs if claimable(r)]
        # ★ 2026-12-05：**瓶颈路由是层级调度的唯一权威**（`escalation.route_level`）。
        #
        # 只在这里算一次，pick / skip / todo / ab_test 全部读同一个结论 —— 修的就是
        # 「next 按旧判据派 P0、run 按新路由拒 P0」的两套语义（本仓最贵的那类 bug：
        # 引擎给出的指令被自己的强制门拒绝，agent 怎么做都错）。
        #
        # `kind == "unknown"`（没有任何可核瓶颈信号）时**必须完全退化旧行为**：
        # 旧卡/夹具没有 roofline.bound 时语义一个字节都不许变（兼容性关键）。
        _route_info = _route_snapshot(card)
        _route_kind_name = _route_kind(_route_info)
        _route_req = _route_level(_route_info)
        _route_active = bool(_route_req and _route_kind_name != "unknown")
        # 只有**有瓶颈信号**时路由层才是「强制门」。
        # `kind=unknown` 时 route 的 level 是线性结论（旧语义：第一个未走完层），
        # 拿它过滤候选会把「线性已是 P2 时的 P1 候选」错误排到最后 —— 兼容性破坏。
        _gate_req = _route_req if _route_active else ""
        _route_note = str(_route_info.get("reason") or "")[:160]
        _route_done_cache = {}

        def _route_done(level: str) -> bool:
            """该层是否走完（新判据，card-aware）—— 每个 level 每次只算一次。"""
            if not level:
                return False
            if level not in _route_done_cache:
                _route_done_cache[level] = _level_done(card, recs, level, doc=cands)
            return _route_done_cache[level]

        # 卡里（待做 + 拟做）**低于路由层**的候选：`run` 的强制晋升门一定拒。
        # 记下来给两处用：① todo/runnable 过滤；② ④' 路由层断粮时的明确出口。
        # ★ 策略感知的「低于路由层」判定：只有 vendor/port 策略（baseline 是库/CUDA）
        #   才允许 P0 换库候选绕过层门；hip-rewrite / native-tune 仍按层纪律。
        _allow_p0_below = False
        try:
            import importlib.util as _ilu_b
            _sp = _ilu_b.spec_from_file_location(
                "_ns_strategy_b", str(Path(__file__).resolve().parent / "strategy.py"))
            _stb = _ilu_b.module_from_spec(_sp)
            _sp.loader.exec_module(_stb)
            _strat_b = str((_stb.detect(card) or {}).get("strategy") or "")
            _allow_p0_below = _strat_b in ("vendor-tune", "port-then-optimize")
        except Exception:                                    # noqa: BLE001
            _allow_p0_below = False

        def _below2(cand, req):
            if _allow_p0_below and _is_p0_swap_cand(cand):
                return False
            return _below_route(cand, req)

        _routed_low = [c for c in (pending + proposed)
                       if _below2(c, _gate_req)]

        # 「拦住整条链」的理由容器（mk() 读它并并入 why/detail）。必须在冠军判定
        # **之前**定义：C3 在下面就可能往里写 champ_blocked_by。
        #   · ablate_blocked_by  —— fix-a-orphan：methods 不足的欠账；
        #   · promote_blocked_by —— 死锁 C：首轮冠军跳过 promote 的理由；
        #   · champ_blocked_by   —— 死锁 C3：冠军链被弱基线记录挡住的原因。
        _doc = {"ablate_blocked_by": None, "promote_blocked_by": None,
                "champ_blocked_by": None}

        # ★ 2026-12-04 修「冠军选错」：**冠军只从本轮记录里选**。
        #
        # 上面那句注释已经写明「证据只认本轮账本」，但 `champion_of(recs)` 传的是
        # **合并后**的记录（本轮 + 卡内历史）。实测 attempt-9：
        #   本轮账本（.artifacts）: impl-a INCONCLUSIVE ×2
        #   卡内历史（staging 带入）: impl-b ACCEPTED_NUMERICS_PENDING_E2E 0.1755
        #   ⇒ 冠军选了 impl-b，而 impl-b **不在 candidates.yaml 队列里** →
        #     deliver/promote 全部 `拒绝跑 impl-b：不在队列里` → 后半段永久走不到。
        #
        # 现在：有本轮记录就只用本轮的；一条都没有（老卡/首次诊断）才回落全量，
        # 且回落时标 `champion_scope`，让报告能看出「这是历史冠军不是本轮成果」。
        _run_recs = round_records(card)
        _champ_pool = _run_recs if _run_recs else recs
        champ = champion_of(_champ_pool)
        # ★ 死锁 C（C1）：没有真正冠军时，给冠军链一个**合法起步点**。
        #
        # 2026-12-05 修（**死锁 E**：sediment 之后冠军链永久不可达）：
        #
        # 原条件是 `not has_current_best(card)` —— 只在「卡里根本没有当前最强」时
        # 允许起步。可 `nextstep` 自己又规定「队列空 + 有记录 + 没沉淀 → sediment」，
        # 于是：
        #   ① 新卡跑出 ACCEPTED_VS_TASK_BASELINE → 自动当冠军 ✅
        #   ② 队列空 → 推 sediment → knowledge 里有了当前最强
        #   ③ 再回来：has_current_best 为真 → 自动晋升**被禁用**
        #   ④ 而账本里那条记录**正是** knowledge 里那个变体（它就是被沉淀的那条）
        #   ⇒ 冠军恒为 None，ablate/claim/promote/deliver 全部不可达。
        # 实测 op-silu-mul：3 条 ACCEPTED_VS_TASK_BASELINE，distill 之后彻底卡死。
        #
        # 判据修正：**「本轮复现了 knowledge 的已知最优」也是合法起步点**。
        # 它与被禁的那类假胜利有本质区别 —— 假胜利是「比当前最强慢却自称 ACCEPTED」，
        # 这里要求 `cand_ms <= 当前最强`（含等号，允许测量噪声内的复现）。
        # 仍然要求 `is_first_champion()` 的四条（判定名/五元组/显著/精度），
        # 不放宽任何一条。
        first_champ = None
        if champ is None:
            _cur_best = current_best_card(card, know)
            if _cur_best is None:
                first_champ = first_champion_of(_champ_pool)
            else:
                _bms = _cur_best.get("ms")
                _repro = [r for r in (_champ_pool or [])
                          if is_first_champion(r)
                          and _num(r.get("cand_ms"))
                          and _num(_bms)
                          and float(r["cand_ms"]) <= float(_bms)]
                if _repro:
                    first_champ = min(_repro, key=lambda r: float(r["cand_ms"]))
            if first_champ is not None:
                champ = first_champ
        # C3：账本里有弱基线记录、但它**不满足**首轮冠军判据（缺五元组/不显著/无精度）
        #     或卡里已有当前最强 ⇒ 冠军链不可达。给出**明确的 blocked_by**，
        #     而不是让后半段静默不可达（agent 会以为「链走完了」）。
        _champ_blocked = []
        if champ is None:
            # ★ 2026-12-04 修：与冠军池同口径 —— **只看本轮记录**。
            # 实测 attempt-9：本轮全是 INCONCLUSIVE，但这里扫的是合并后的 188 条，
            # 于是报「账本里只有 ACCEPTED_VS_TASK_BASELINE」—— 那是**历史**，
            # 与 agent 刚跑完的事实不符。诊断信息必须描述**本轮**状态，
            # 否则 agent 会去追一条它自己没跑过的记录。
            _weak = [r for r in _champ_pool
                     if _decisions().is_weak_baseline(r.get("decision"))]
            if _weak:
                _cur = current_best_card(card, know)
                # 三项都按「必须**严格**为真」判（`is not True`）：
                # 缺字段（None）与 False 一样不通过 —— 与 is_first_champion() 同口径。
                _miss = []
                for _k, _label in (("five_tuple", "五元组不完整"),
                                   ("significant", "差异不显著（significant!=true）"),
                                   ("acc_ok", "缺精度证据（acc_ok!=true）")):
                    if _k == "five_tuple":
                        _hit = [_r for _r in _weak if five_tuple_missing(_r)]
                    else:
                        _hit = [_r for _r in _weak if _r.get(_k) is not True]
                    if _hit:
                        _miss.append("%d 条%s" % (len(_hit), _label))
                # ★ 两态分开写：**「有没有当前最强」决定 agent 该做什么**。
                #   混成一句「先确立当前最强」会在 knowledge 已有 best 时给出错误指导
                #   （那时要做的是**跑出赢过它的记录**，不是去补 knowledge）。
                # 第三种态：账本里最快的那条**就是**当前最强本身（sediment 刚把
                # 它蒸馏进 knowledge）。这时「没有赢过它的记录」是真的但会误导 ——
                # 该做的是**跑一条新的、更快的**，不是去账本里翻一条不存在的记录。
                _same = None
                if _cur:
                    for _r in _weak:
                        _ms = _r.get("cand_ms")
                        if (_num(_ms) and abs(float(_ms) - _cur["ms"]) < 1e-9
                                and str(_r.get("tag") or "") == _cur["variant"]):
                            _same = _r
                            break
                if _same is not None:
                    _champ_blocked.append(
                        "账本里最好的一条（%r %.4f ms，%s）**就是** knowledge 的当前"
                        "最强本身 —— 它没有「赢过自己」，所以算不上新一轮的冠军。"
                        "冠军链要的是**赢过这个数的记录**：去跑一条新的、更快的，"
                        "否则 ablate/isa/promote/deliver/sediment 不会再前进"
                        % (str(_same.get("tag") or ""), _cur["ms"],
                           _decisions().WEAK_BASELINE_DECISION))
                elif _cur:
                    _champ_blocked.append(
                        "账本里只有 %s（只赢题面基线，不是当前最强）—— 冠军链不能从"
                        "这里起步：knowledge 的当前最强是 %s（%.4f ms），账本里还没有"
                        "**赢过它**的记录%s。先跑出这样一条记录，否则 ablate/isa/"
                        "promote/deliver/sediment 全部不可达"
                        % (_decisions().WEAK_BASELINE_DECISION, _cur["variant"],
                           _cur["ms"],
                           ("（另有 %s）" % "；".join(_miss)) if _miss else ""))
                else:
                    _champ_blocked.append(
                        "账本里只有 %s（只赢题面基线，不是当前最强）—— 冠军链不能从"
                        "这里起步%s。这张卡还没有「当前最强」可比，先确立它，否则 "
                        "ablate/isa/promote/deliver/sediment 全部不可达"
                        % (_decisions().WEAK_BASELINE_DECISION,
                           ("：%s" % "；".join(_miss)) if _miss else ""))
                _doc["champ_blocked_by"] = _champ_blocked[-1]

        base = {"card": cid, "n_records": len(recs), "n_claimable": len(calib),
                "n_pending": len(pending), "n_proposed": len(proposed),
                "n_refuted": len(refuted)}


        def mk(task_type, why, cmd, upstream=None, downstream=None,
               blocked_by=None, **kw):
            d = dict(base)
            d["action"] = ACTION_ALIAS.get(task_type, task_type)
            d["task_type"] = task_type
            d["reason"] = why
            # ★ 2026-12-04 修：**老字段 `why` 必须继续给出**。
            #
            # a850bb0 把这里的 `d["why"]` 改成了 `d["reason"]`，但：
            #   · `plan_next` 的 docstring 明确承诺「老字段 action/why/cmd 全部保留」；
            #   · `ctx.py:243` / `stage_prompt.py:156` 仍 `plan.get("why")` —— 读的人不是报错，
            #     而是**静默拿到空串**（阶段提示里的 block_reason 变成「—」）；
            #   · `test_nextstep_12.py` 的 12 类夹具（含 `isa`）全部 KeyError。
            # 这不是「改测试期望」能修的：删掉 why 等于**对外契约静默破坏**。
            # 两份都写（同值），`reason` 是主名，`why` 是兼容别名。
            d["why"] = why
            d["cmd"] = cmd
            d["upstream"] = list(upstream or [])
            d["downstream"] = list(downstream or [])
            d["blocked_by"] = list(blocked_by or [])
            # fix-a-orphan: ablate 欠账并入 detail
            # （**不进 blocked_by**：blocked_by 的语义是「本任务不可达」，
            #  而 ablate 欠账不影响 promote/deliver 等后续步骤的可达性；
            #  且 12 类夹具对正常路径断言 blocked_by == []）。
            if _doc.get("ablate_blocked_by") and task_type != "ablate":
                kw = dict(kw)
                kw.setdefault("ablate_blocked_by", _doc["ablate_blocked_by"])
                # fix-a-orphan: 欠账并入 why
                # `render()` 只渲染 `why`，只放 detail 的话 agent 在 `loop.py next`
                # 的文本输出里**看不到**这条 —— 等于没记。
                d["reason"] = "%s （另外欠一笔归因：%s）" % (
                    why, _doc["ablate_blocked_by"])
            # 死锁 C 连带：首轮冠军跳过 promote 的理由同样必须进 why（同一条理由）。
            if _doc.get("promote_blocked_by") and task_type != "promote":
                kw = dict(kw)
                kw.setdefault("promote_blocked_by", _doc["promote_blocked_by"])
                d["reason"] = "%s （另外：%s）" % (d["reason"], _doc["promote_blocked_by"])
            # 死锁 C3：冠军链不可达的理由必须进 why。
            # `render()` 只渲染 why；blocked_by 是**机器字段**（ctx/status 读它），
            # agent 在 `loop.py next` 的文本里看不到 —— 只放 blocked_by 等于没记
            #（fix-a-orphan 踩过同一条，这里照它的做法办）。
            if _doc.get("champ_blocked_by") and task_type != "promote":
                kw = dict(kw)
                kw.setdefault("champ_blocked_by", _doc["champ_blocked_by"])
                d["reason"] = "%s （**冠军链被挡住**：%s）" % (d["reason"],
                                                          _doc["champ_blocked_by"])
            # ★ 2026-12-05：**每个计划都带瓶颈路由结论**（`plan.detail.route`）。
            # `loop.py next` 首屏只有 `required_level` 一行，看不到「为什么是这层 /
            # 跳过了哪些层 / 回退链是什么」；放进 detail 供 ctx/status/report 读取，
            # 也让人工复核时能直接对账（判据全在 reason 里，可核）。
            kw = dict(kw)
            kw.setdefault("route", _route_detail(_route_info))
            d["detail"] = kw
            return d

        def _perf_gate_plan(head, tag, *, upstream=None, downstream=None, **kw):
            """性能目标门的**唯一出口**：未达标 → 「继续优化」的 implement；否则 None。

            为什么复用 `implement` 而不是新造 action：继续压 = **写新实现**（换结构 /
            抬驻留 / 换指令），与 ⑨ implement 的语义完全一致；新造 action 要同时改
            12 类契约、`ctx.TASK2PHASE`、账本写入和可达性用例，收益只是换个词。
            区别放在文案与 detail：`perf_gate=True` + `perf_gap` + `perf_targets`。

            返回 `(plan|None, why, ev)`：plan=None 表示**可以停**（达标 / 触顶 /
            不可判定），why 由调用方写进 stop 文案。
            """
            blocked, why, ev = _perf_gate(card)
            if not blocked:
                return None, why, ev
            return mk("implement",
                      head + " —— **不许收工**（判据是 roofline 目标，不是跑赢基线）："
                      + why + "。按 manual_steps 换结构继续压，直到触顶或达标",
                      "",
                      upstream=upstream, downstream=downstream,
                      tag=tag, perf_gate=True, perf_gap=why,
                      perf_targets=_pdump(ev),
                      manual_steps=_perf_steps(card, ev),
                      need=_perf_need(ev), **kw), why, ev
        # ── 只读导出（判定函数读；不在判定函数里重算）──
        self.card = card
        self.cid = cid
        self.limit = limit
        self.cands = cands
        self.recs = recs
        self.know = know
        self.variants = variants
        self.pending = pending
        self.proposed = proposed
        self.refuted = refuted
        self.calib = calib
        self.route_info = _route_info
        self.route_kind = _route_kind_name
        self.route_req = _route_req
        self.route_active = _route_active
        self.gate_req = _gate_req
        self.route_note = _route_note
        self.routed_low = _routed_low
        self.doc = _doc
        self.base = base
        self.champ = champ
        self.first_champ = first_champ
        self.champ_blocked = _champ_blocked
        self.mk = mk
        self.perf_gate_plan = _perf_gate_plan
        self.route_done = _route_done
        self.below = _below2

        # ── 阶段二：原函数在 ①~⑤ 之间才产生的共享状态（初值 = 原实现定义处）──
        self.premise_rejected = []      # 原变量 premise_rejected
        self.done_variants = set()      # 原变量 done_variants
        self.todo = []                  # 原变量 todo（④ implement）
        self.runnable = []              # 原变量 runnable（⑤ ab_test）
        self.budget_low = False         # 原变量 _budget_low
        self.left_s = None              # 原变量 _left_s
        self.budget_critical = False    # 原变量 _budget_critical
        self.os = os                    # 原变量 _os（预算块里 import os as _os）
        self.t2 = time                  # 原变量 _t2（预算块里 import time as _t2）
        self.last_round = None          # 原变量 last_round（原实现赋值后未再读）
        self.ablate_blocked = []        # 原变量 _ablate_blocked
        self.champ_tag = ""             # 冠军链里的 tag
        self.champ_cand = None          # 冠军链里的 cand
        self.champ_ms = 0.0             # 冠军链里的 c_ms
        self.champ_head = ""            # 冠军链里的 _head

        # ── 惰性缓存：原实现在不同分支里各算一次同一份只读产物；plan_next 只读
        #    （不写盘），所以「算一次」与「各算一次」等价，且保持首次调用时机。──
        self._deliverable = None
        self._deliverable_ready = False
        self._ablate = None
        self._ablate_ready = False
        self._e2e = None
        self._e2e_ready = False
        self._premise = None
        self._premise_ready = False
        self._ceiling = None
        self._ceiling_ready = False
        self._no_champ_best = None
        self._no_champ_best_ready = False
        self._perf_gates = {}

    # ── 惰性缓存助手（语义同原实现在各分支各调一次）──────────────────────

    def deliverable(self):
        """`deliverable_state(card)`（原实现 budget/ceiling/champion/closing 各算一次）。"""
        if not self._deliverable_ready:
            self._deliverable = deliverable_state(self.card)
            self._deliverable_ready = True
        return self._deliverable

    def ablate(self):
        """`ablate_state(card, tag)`（冠军链 ⑥：原实现在 e2e 检查之后算一次）。"""
        if not self._ablate_ready:
            self._ablate = ablate_state(self.card, self.champ_tag)
            self._ablate_ready = True
        return self._ablate

    def e2e_cmd(self):
        """卡声明的端到端门命令（冠军链 ⑤''：原实现只在 PENDING_E2E 时算一次）。"""
        if not self._e2e_ready:
            _cardio = _load("card")
            _e2e = ""
            try:
                if _cardio is not None and hasattr(_cardio, "e2e_cmd"):
                    _e2e = str(_cardio.e2e_cmd(self.card) or "").strip()
            except Exception:                             # noqa: BLE001
                _e2e = ""
            self._e2e = _e2e
            self._e2e_ready = True
        return self._e2e

    def premise_state(self):
        """③c-1 premise 驱动的判定中间量（原实现在同一 if 里算一次）。

        返回 dict：`active`（该分支是否命中）、`repairable`、`hard_hit`、
        `first_cand`/`first_problems`（命中时可用的第一条）。
        """
        if self._premise_ready:
            return self._premise
        st = {"active": False, "repairable": False, "hard_hit": False,
              "first_cand": None, "first_problems": []}
        entirely_ok = bool(self.premise_rejected) and not (self.pending or self.proposed)
        if (self.premise_rejected and not entirely_ok
                and not _other_workable(self.pending + self.proposed,
                                        self.premise_rejected)):
            st["active"] = True
            _sd = _load("selfdev")
            _repairable = False
            if _sd is not None:
                try:
                    _cs = _sd.change_scope_problems(
                        {"candidates": [c for c, _ in self.premise_rejected]},
                        {str(c.get("id")) for c, _ in self.premise_rejected})
                    _repairable = bool(_cs)
                except Exception:                         # noqa: BLE001
                    _repairable = False
            _HARD = ("撞已知硬结论", "cost_account 判")
            _hard_hit = any(any(k in str(x) for k in _HARD)
                            for _c, _p in self.premise_rejected for x in _p)
            _c0, _p0 = self.premise_rejected[0]
            st.update({"repairable": _repairable, "hard_hit": _hard_hit,
                       "first_cand": _c0, "first_problems": _p0})
        self._premise = st
        self._premise_ready = True
        return st

    def ceiling_blocked(self):
        """③c-2 物理触顶：`opt_matrix.ceiling_blocks_escalation(card)`（原实现算一次）。"""
        if not self._ceiling_ready:
            _om = _load("opt_matrix")
            _blocked, _why = False, ""
            if _om is not None:
                try:
                    _blocked, _why = _om.ceiling_blocks_escalation(self.card)
                except Exception:                         # noqa: BLE001
                    _blocked, _why = False, ""
            self._ceiling = (bool(_blocked), str(_why))
            self._ceiling_ready = True
        return self._ceiling

    def no_champ_best(self):
        """无冠军分支：账本里 cand_ms 最小的一条（原实现遍历 recs 算一次）。"""
        if self._no_champ_best_ready:
            return self._no_champ_best
        best = None
        for r in self.recs:
            ms = r.get("cand_ms")
            if isinstance(ms, bool) or not isinstance(ms, (int, float)):
                continue
            if best is None or float(ms) < float(best.get("cand_ms")):
                best = r
        self._no_champ_best = best
        self._no_champ_best_ready = True
        return best

    def perf_gate(self, head, tag, **kw):
        """`_perf_gate_plan` 的缓存放法。

        原实现每个收工路径只调一次；拆成 implement/stop 两个 phase 后两边都要读
        同一份结论（stop 文案要用 why/ev），按 `head` 缓存避免二次求值。
        返回 `(plan|None, why, ev)`，语义与 `_perf_gate_plan` 完全一致。
        """
        key = (head, tag)
        if key not in self._perf_gates:
            self._perf_gates[key] = self.perf_gate_plan(head, tag, **kw)
        return self._perf_gates[key]


# ══════════════════════════════════════════════════════════════════════════
# 共享计算阶段（只算，不返回 plan）—— 原函数里夹在判定之间的预处理
# ══════════════════════════════════════════════════════════════════════════


def _prepare_candidates(ctx) -> None:
    """原 L3406–3436：已封方向过滤 + 硬前提预筛 + 已完成变体集合（可能有 stderr 诊断）。"""
    card, cands, recs = ctx.card, ctx.cands, ctx.recs
    pending, proposed = ctx.pending, ctx.proposed
    premise_rejected = []                  # (cand, [硬前提问题])
    # ★ 已封方向：先把这类候选剔出去（run 的方向预算门一定拒），
    #   并打印出来 —— 否则 next 会点名一条自己会拒绝的指令（attempt-26 实测）。
    try:
        _sealed_dirs = _load("escalation").sealed_direction_ids(cands)
    except Exception:                                    # noqa: BLE001
        _sealed_dirs = set()
    if _sealed_dirs:
        _dead = [c for c in (pending + proposed)
                 if str(c.get("direction") or "") in _sealed_dirs]
        if _dead:
            print("[direction] 跳过已封方向的候选：%s（方向 %s 已 exhausted/refutes≥2，"
                  "run 的方向预算门会拒）"
                  % (", ".join(str(c.get("id")) for c in _dead[:MAX_LISTED]),
                     ", ".join(sorted({str(c.get("direction")) for c in _dead}))),
                  file=sys.stderr)
            pending = [c for c in pending
                       if str(c.get("direction") or "") not in _sealed_dirs]
            proposed = [c for c in proposed
                        if str(c.get("direction") or "") not in _sealed_dirs]

    done_variants = {str(r.get("tag")) for r in recs if r.get("tag")}
    for _c in pending + proposed:
        _probs = premise_hard_problems(card, _c)
        if _probs:
            premise_rejected.append((_c, _probs))
    ctx.premise_rejected = premise_rejected
    ctx.done_variants = done_variants
    ctx.pending = pending
    ctx.proposed = proposed


def _prepare_budget(ctx) -> None:
    """原 L3440–3487 的预算计算段（只算 `_budget_low/_left_s/_budget_critical`）。"""
    _budget_low = False
    try:
        import os as _os
        import time as _t2
        _dl = float(_os.environ.get("OPBENCH_DEADLINE_TS") or 0)
        _pad = float(_os.environ.get("OPBENCH_BUDGET_S") or 0)
        if _dl > 0 and _pad > 0:
            _left = _dl - _t2.time()
            _budget_low = _left > 0 and (_left / _pad) < 0.20
        elif _pad > 0:
            _budget_low = False
    except (TypeError, ValueError):
        _budget_low = False
    # `runnable`/`todo` 在后面的 ④⑤ 才定义 —— 这里先用等价判据：
    # 队列空 = 没有 pending 也没有 proposed（runnable/todo 都是它们的子集）
    # ═════════════════════════════════════════════════════════════════ A 分支
    # ★★ 2026-12-04 A 条件重写（业主复核：原实现 A 完全没生效）
    #
    # 实测复现：真卡（队列 7 条候选 + 有冠军）伪造剩余 10s/900s → 仍返回 implement。
    # 真实原因（比业主描述更具体）：`_budget_low` **只出现在 stop 的 why 文案里**
    #   `"；预算已不足 20%%" if _budget_low`
    # 从未参与任何一个 `if` 条件；而且 C 分支的 `_queue_empty` / `champ is None`
    # 是硬必要条件 → A 在真卡上永远进不来。
    #
    # A 的正确语义（业主原话）：「无更高优先级」不是「队列空」，
    # 而是**剩下的预算跑不完一条有价值的实验**。
    #
    # 所以 A 必须是**独立的、优先的**分支：不看队列空不空，只看预算够不够。
    _left_s = None
    try:
        _dlA = float(_os.environ.get("OPBENCH_DEADLINE_TS") or 0)
        if _dlA > 0:
            _left_s = max(0.0, _dlA - _t2.time())
    except (TypeError, ValueError):
        _left_s = None
    # 剩不到 180s = 跑不完一条有价值的 run（实测单次 run 60-150s）
    _budget_critical = _left_s is not None and _left_s < 180
    ctx.budget_low = _budget_low
    ctx.left_s = _left_s
    ctx.budget_critical = _budget_critical
    ctx.os = _os
    ctx.t2 = _t2


def _prepare_champion(ctx) -> None:
    """原 L4216–4221：冠军链头部变量（tag/cand/c_ms/_head/last_round）。"""
    if ctx.champ is None:
        return
    champ, cid = ctx.champ, ctx.cid
    tag = str(champ.get("tag") or "")
    cand = _candidate_of(ctx.cands, tag)
    c_ms = float(champ.get("cand_ms"))
    _head = ("冠军 %r 已定（%.4f ms，%s）" % (tag, c_ms, champ.get("decision")))
    last_round = {"tag": tag, "cand_ms": c_ms}          # noqa: F841（原实现同款，赋值后未读）
    ctx.champ_tag = tag
    ctx.champ_cand = cand
    ctx.champ_ms = c_ms
    ctx.champ_head = _head
    ctx.last_round = last_round


def _prepare_closing(ctx) -> None:
    """原 L4764–4769：收尾三分支的 `_queue_empty` / `_has_run`。"""
    card = ctx.card
    pending, proposed = ctx.pending, ctx.proposed
    recs = ctx.recs
    _queue_empty = not (pending or proposed)
    # 「跑过」= 有记录 / 有交付物 / **有 runs/ 目录**（分析产物也算跑过）
    # 只用前两个会把「跑过 analyze/ablate 但没跑 run」误判成新卡。
    _has_run = (bool(recs)
                or bool(deliverable_state(card).get("done"))
                or (Path(str(card)) / "runs").is_dir())
    ctx.queue_empty = _queue_empty
    ctx.has_run = _has_run



# ══════════════════════════════════════════════════════════════════════════
# 12 类判定器（+ stop/fix 两个异常出口）。每个函数按 phase 保留原守卫链里的
# 多个出口；phase 的调用顺序由 `_PLAN_STEPS` 统一决定（= 原函数顺序）。
# ══════════════════════════════════════════════════════════════════════════


def plan_stop(ctx, phase="floor"):
    """stop：地板（⓪）/ 预算告急 / premise 全不成立 / 物理触顶 / 链齐 / 队列空收尾。"""
    card, cid = ctx.card, ctx.cid
    recs, know = ctx.recs, ctx.know
    champ = ctx.champ
    base = ctx.base
    mk = ctx.mk
    if phase == "floor":
        # ================================================================ ⓪ stop
        # **stop 只由地板决定，与知识层无关**（knowledge 是「卡的历史最好」，
        # 本轮没超过它只说明还没追平，不说明已经收敛）。
        #
        # ★ 2026-12-04 判定表行 0：判据是「remaining < 0.10」，**表里没有
        #   `calib` 前置**。原实现把它包在 `if calib:` 里，于是「roofline 已判
        #   贴地板、但本轮还没有可 claim 记录」的卡会继续往下走（实测
        #   op-rmsnorm-fused：remaining=-0.0015、0 条记录 → 原判 direction）。
        #   地板是**收敛判据**，不该被「本轮有没有跑过」掩盖 —— 按表去掉前置。
        fs = floor_state(card)
        if fs is not None:
            remaining, src = fs
            base["remaining"] = remaining
            base["floor_source"] = src
            # ★ 2026-12-05：**remaining 显著为负 = 判据本身错了，不是「已到顶」**。
            #
            # `remaining = t_actual / t_floor - 1`。实测 op-flash-mla 是 **-0.911**，
            # 意味着 t_actual 只有 t_floor 的 8.9% —— 地板比实测慢 11 倍。
            # 根因是它的地板按「单读 1870 GB/s」算，而 kernel 每个 CTA 都要重读
            # 整块 KV（S×REPLICATE_H 份），真实读量是地板的十倍量级。
            #
            # 原实现把负值直接当 `< 0.10` 收工，于是这张卡在**28.9% 达成率**下被判
            # 「已到顶」。`loop.bottleneck_problems` 早有同一条判据
            # （remaining < -0.02 ⇒ 判据错误），这里对齐，不各说各话。
            _FLOOR_SANE = -0.02
            if remaining < _FLOOR_SANE:
                base["floor_invalid"] = {
                    "remaining": remaining, "source": src,
                    "why": "t_actual 远低于 t_floor ⇒ 地板估低或流量算多，不是实测突破物理",
                }
                # 不回 stop，继续往下走：性能门会用别的口径（账本实测 / 目标）
                # 决定该不该收工，而不是被一个错数锁死。
            elif remaining < FLOOR_STOP:
                return mk("stop",
                          "剩余空间 %.3f < %.2f（地板来源 %s）：继续抠的收益低于测量噪声"
                          % (remaining, FLOOR_STOP, src),
                          _command("status", loop=_LOOP_PY, card=card),
                          upstream=[], downstream=[],
                          remaining=remaining)
    if phase == "budget":
        if not ctx.budget_critical:
            return None
        _left_s = ctx.left_s
        if champ is not None:
            _tpA = str(champ.get("tag") or "")
            _dvA = deliverable_state(card)
            if not _dvA.get("bench_std") or not _dvA.get("report"):
                return None
            if not knowledge_best(know):
                return None
            return mk("stop",
                      "预算告急（剩 %ds）+ 交付齐 + 已沉淀 —— 收工："
                      "剩余时间跑不完一条有价值的实验" % int(_left_s),
                      _command("status", loop=_LOOP_PY, card=card),
                      upstream=[], downstream=[], budget_left_s=int(_left_s))
            return None
        # 无冠军：有历史就沉淀/收尾；完全空卡不拦（让它出题）
        _hasHistA = bool(recs) or bool(knowledge_best(know))
        if not _hasHistA:
            return None
        if recs and not knowledge_best(know):
            return None
        return mk("stop",
                  "预算告急（剩 %ds）且没有冠军 —— 收工" % int(_left_s),
                  _command("status", loop=_LOOP_PY, card=card),
                  upstream=[], downstream=[], budget_left_s=int(_left_s))
    if phase == "premise":
        _st = ctx.premise_state()
        if not _st["active"] or (_st["repairable"] and not _st["hard_hit"]):
            return None
        premise_rejected = ctx.premise_rejected
        # 全是「撞硬结论」类 → 第二合法 stop（前移）
        _lines = ["%s：%s" % (c.get("id"), str(p[0])[:80])
                  for c, p in premise_rejected[:MAX_LISTED]]
        return mk("stop",
                  "没有前提成立的候选（%d 条全部硬前提不成立）—— "
                  "不为填满预算制造改动：%s"
                  % (len(premise_rejected), "；".join(_lines)),
                  _command("status", loop=_LOOP_PY, card=card),
                  upstream=[_rel(cid, "candidates.yaml")], downstream=[],
                  premise_rejected=[{"id": c.get("id"), "problems": p}
                                    for c, p in premise_rejected[:MAX_LISTED]],
                  self_checks=["修完前提（cost_account / 换掉撞硬结论的改法）后再 next"])
    if phase == "ceiling":
        _blocked, _why = ctx.ceiling_blocked()
        if not _blocked:
            return None
        _dv2 = deliverable_state(card)
        if champ is not None and not _dv2.get("done"):
            return None
        if not knowledge_best(know):
            return None
        return mk("stop",
                  "**已达传统物理极限**：%s。调参、融合、指令级都到头了 —— "
                  "收工。要继续就换题/换算法族（P4），不是在这层再试"
                  % _why,
                  _command("status", loop=_LOOP_PY, card=card),
                  upstream=[_rel(cid, "roofline.json")],
                  downstream=[], at_ceiling=True, chain_complete=True)
    if phase == "chain_done":
        if champ is None:
            return None
        tag = ctx.champ_tag
        _head = ctx.champ_head
        _pplan, _pwhy, _pev = ctx.perf_gate(
            _head + "，12 类产物链已齐、交付物齐", tag,
            upstream=[_rel(cid, "roofline.json"),
                      _rel(cid, "results/bench_std.json")],
            downstream=[_rel(cid, "candidates.yaml"),
                        _rel(cid, "kernels/")],
            all_done=True, chain_complete=True)
        return mk("stop",
                  _head + "，12 类产物链已齐，且 roofline 已覆盖这一轮的冠军记录"
                  "（不重复跑 derive —— 同一命令跑完还是同一句；队列也空，"
                  "explore 无候选可写）—— 性能目标：%s —— "
                  "**这个臂能做的都做完了，收工**。"
                  "要继续就换题/换方向（新卡），不是在这里再跑一遍分析的命令"
                  % _pwhy,
                  _command("status", loop=_LOOP_PY, card=card),
                  upstream=[_rel(cid, "roofline.json")],
                  downstream=[],
                  tag=tag, all_done=True, chain_complete=True,
                  perf_targets=_pdump(_pev))
    if phase == "premise_second":
        premise_rejected = ctx.premise_rejected
        runnable = ctx.runnable
        todo = ctx.todo
        proposed = ctx.proposed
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
    if phase == "closing":
        if not (ctx.queue_empty and not ctx.premise_rejected):
            return None
        if not ctx.has_run or not knowledge_best(know):
            # ① 新卡 → 交给 direction；② 跑过未沉淀 → 交给 sediment
            return None
        _os, _t2 = ctx.os, ctx.t2
        _leftTxt = ""
        try:
            _dlT = float(_os.environ.get("OPBENCH_DEADLINE_TS") or 0)
            if _dlT > 0:
                _leftTxt = "；预算剩 %ds" % int(max(0.0, _dlT - _t2.time()))
        except (TypeError, ValueError):
            pass
        _pwhy2, _pev2 = "", {}
        if champ is not None:
            _pplan2, _pwhy2, _pev2 = ctx.perf_gate(
                "队列空（待做 0 / 拟做 0）+ 冠军 %r" % str(champ.get("tag") or ""),
                str(champ.get("tag") or ""),
                upstream=[_rel(cid, "roofline.json"),
                          _rel(cid, "results/bench_std.json")],
                downstream=[_rel(cid, "candidates.yaml")])
            if _pplan2 is not None:
                return None
        return mk("stop",
                  "队列空（待做 0 / 拟做 0）且没有可 claim 的冠军 —— 收工："
                  "没有可跑的候选，引擎不为填满预算制造低价值方向"
                  + (("；性能目标：%s" % _pwhy2) if _pwhy2 else "") + _leftTxt,
                  _command("status", loop=_LOOP_PY, card=card),
                  upstream=[_rel(cid, "candidates.yaml")], downstream=[],
                  n_records=len(recs),
                  self_checks=["review 已跑的记录与负结论（refuted 段），"
                               "把可复用的写进 knowledge；"
                               "要开新方向就自己往 candidates.yaml 加候选"])
    return None


def plan_card(ctx, phase="main"):
    """card：卡骨架缺件（①）。"""
    card, cid = ctx.card, ctx.cid
    mk = ctx.mk
    if phase == "main":
        # ================================================================ ① card
        missing = card_problems(card)
        if missing:
            tdir, defs = task_definition_dir(card)
            blocked = [] if defs else [
                "缺题面 definition.json/workload.jsonl —— 建卡没有输入（upstream）"]
            why = ("卡骨架还没建：缺 %s。先按题面 op_bootstrap 建卡（6 件套："
                   "candidates / variants / shapes / contract / bench / _common）"
                   % ", ".join(missing))
            # **cmd 必须是可执行命令**，不能是散文（2026-12-03 审计 + 业主指出）。
            # 项目本来就有 playbook：`instrument/prompts/commands.yaml`，
            # 这里绕过了它硬编码 —— 现在改回走 playbook。
            if defs:
                # 题面在 → 给出真命令（走 commands.yaml，改一处全对）
                try:
                    cmd = _instrument_command(
                        "bootstrap_from_task",
                        bootstrap=_REPO / "scripts" / "op_bootstrap.py",
                        tdir=(tdir or card))
                except Exception:                           # noqa: BLE001
                    # playbook 不可用时退回字面量（保证仍可执行）
                    cmd = "python3 -I %s --from-task %s" % (
                        _q(_REPO / "scripts" / "op_bootstrap.py"),
                        _q(tdir or card))
                need = []
            else:
                # 题面不存在的 → **没有可执行命令**（题面只能由人/外部提供）。
                # cmd 留空 + blocked_by 说明缺什么 + need 给出结构化需求，
                # 由 next_step.md 的 `need` 片段渲染成「需要你提供」，
                # 不再往 cmd 里塞散文冒充命令。
                cmd = ""
                need = ["definition.json（算子定义：axes / inputs / tolerance）",
                        "workload.jsonl（形状档位：uuid + 各轴取值）",
                        "放到：%s" % (tdir or card)]
            return mk("card", why, cmd,
                      upstream=[str((tdir or card) / f) for f in defs] or
                               [_rel(cid, "definition.json")],
                      downstream=[_rel(cid, f) for f in CARD_FILES],
                      blocked_by=blocked, missing=missing, need=need)
    return None


def plan_analyze(ctx, phase="main"):
    """analyze：分析层（②）与「链齐后重新分析」。"""
    card, cid = ctx.card, ctx.cid
    base = ctx.base
    mk = ctx.mk
    if phase == "main":
        # ================================================================ ② analyze
        rs = roofline_state(card)
        # ★ 2026-12-04 判定表行 2：**roofline 缺 / binding 不可用 / 自洽门 mismatch
        #   都要拦在 analyze**，表说「自相矛盾必须拦住，不许往下」。
        #
        # 原实现只在 `not rs["done"]` 时进 analyze；`roofline_selfcheck` 的
        # mismatch 被并进了返回字段（selfcheck / blocked_by / real_limiter），
        # 但 `plan_next` **从没读过它** —— 唯一的消费者是 `loop.py status` 的
        # 第一屏提示。实测真卡 op-moe-layer-l1：selfcheck=mismatch（叙述说 LDS，
        # PMC 说 VGPR）、layer/binding 都"可用" → 直接往下走到冠军链（implement）。
        # 这与表行 2 的「自相矛盾必须拦住」相反。
        #
        # binding 不可用同样拦：`derive.diagnose` 只把 `d.get("binding") or
        # d.get("bound")` 塞进返回值，**不校验它非空**（实测 roofline 里
        # binding/bound 都缺 → done=True）。而 analyze 的下游（方向/候选）全靠它。
        _sc_mismatch = bool(rs.get("selfcheck") == "mismatch")
        _binding_missing = rs["done"] and not str(
            (rs.get("diag") or {}).get("binding") or "").strip()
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
                               % rs["reason"]]
                why = rs["reason"]
                if shapes_ok and rs["reason"] == "missing_file":
                    why = ("缺 %s（分析层没产出：binding/layer/ceiling 都没有）—— "
                           "先 derive 出分析层产物，再谈方向和实现"
                           % _rel(cid, "roofline.json"))
                elif shapes_ok:
                    why = ("roofline.json 存在但不可用：%s —— 未知不许猜，"
                           "补完分析再往下走（禁止跳步）" % rs["reason"])
                # cmd 必须是可执行命令（2026-12-03 cmd 契约审计）。缺 shapes.yaml
                # 时**没有**命令能补出来：档位来自题面（workload.jsonl）或人的判断，
                # 引擎不能替人编形状 —— 编出来的形状会把 derive 的分母算错，
                # 而分母错会让结论方向反（本仓已复现多次）。所以空 cmd + need。
                # P0-B（fix-orphan）：`analyze_cmd` 在「逐卡模型 + 缺
                # roofline_inputs.json」时**故意返回空串**（那种命令保证失败）。
                # 空 cmd 就必须给出 blocked_by + need，否则 agent 拿到空下一步。
                _acmd = analyze_cmd(card) if shapes_ok else ""
                # ★ 2026-12-04：缺 `roofline_inputs.json` **不再给空 cmd**。
                # `analyze_cmd` 现在返回「先推导/写 inputs，再跑 derive」的串联命令，
                # 所以这里不再进 `not _acmd` 分支（那条分支只保留给「derive 命令
                # 真做不出来」的将来情形）。仍把「结构性字段可推导、实测类要测」
                # 写进 need —— 它是提示，不是阻塞。
                if shapes_ok and not _acmd:
                    _aneed = analyze_need(card, rs)
                    blocked = list(blocked) + [
                        "derive 命令做不出来（analyze_cmd 为空）—— 先看 need"]
                    why = (why + "；并且 derive 命令无法自动拼出来，见 need"
                           if why else why)
                elif shapes_ok:
                    # 产物有了但 layer 判不出（layer=measured）：命令能跑通，
                    # 但**跑完还是同一句** —— 把"缺哪些实测证据"讲清楚，
                    # 而不是让 agent 反复跑同一条 derive（那等于 fail-guaranteed）。
                    _aneed = analyze_need(card, rs)
                else:
                    _aneed = _need(
                        "shapes.yaml 的形状档位（derive 的唯一输入）",
                        "放到：%s" % _rel(cid, "shapes.yaml"))
                return mk("analyze", why,
                          _acmd,
                          upstream=[_rel(cid, "shapes.yaml")],
                          downstream=[_rel(cid, "roofline.json")],
                          blocked_by=blocked, layer=rs.get("layer"),
                          diagnose=rs.get("diag"),
                          selfcheck=rs.get("selfcheck"),
                          real_limiter=rs.get("real_limiter"),
                          need=_aneed)

        # ★ 判定表行 2 的第二段：roofline 判 done=True，但**内容不可消费**
        #   （自洽门 mismatch / binding 缺失）。表说「自相矛盾必须拦住，不许往下」，
        #   而原实现只把 selfcheck 塞进返回字段 —— `plan_next` 从没读过它，
        #   唯一消费者是 `loop.py status` 的第一屏提示。实测真卡
        #   op-moe-layer-l1：selfcheck=mismatch（叙述说 LDS、PMC 说 VGPR）、
        #   layer/binding 都"可用" → 直接往下走到冠军链。
        if _sc_mismatch or _binding_missing:
            _acmd2 = analyze_cmd(card) if _exists(card / "shapes.yaml") else ""
            if _sc_mismatch:
                _why2 = ("roofline.json 自相矛盾：%s —— 先补分析；"
                         "照错的叙述动手会把方向判反（实测慢 63.7%%/87.8%%）"
                         % rs.get("selfcheck_why", ""))
                _blocked2 = [rs.get("blocked_by")
                             or "roofline 自相矛盾（叙述与 PMC 判据打架）"]
            else:
                _why2 = ("roofline.json 没有可用的 binding/bound —— "
                         "分析层没给出「卡在哪个资源」，不许往下猜")
                _blocked2 = ["roofline.json 没有 binding（bound 也没有）"]
            return mk("analyze", _why2, _acmd2,
                      upstream=[_rel(cid, "shapes.yaml")],
                      downstream=[_rel(cid, "roofline.json")],
                      blocked_by=_blocked2, layer=rs.get("layer"),
                      diagnose=rs.get("diag"),
                      selfcheck=rs.get("selfcheck"),
                      real_limiter=rs.get("real_limiter"),
                      need=analyze_need(card, rs))
    if phase == "chain_done":
        if ctx.champ is None:
            return None
        champ = ctx.champ
        tag = ctx.champ_tag
        _head = ctx.champ_head
        # ⑫ 都齐了
        #
        # ★ 死锁6 修复（2026-12-03）：**「再跑一遍 analyze」没有出口**。
        # 原实现无条件 `return mk("analyze", analyze_cmd(card))`，但 analyze 的
        # 判据是 roofline.json 的 layer 可用 —— derive 重跑后 layer 不变，
        # 于是「同一条命令 → 同一个 task_type」永远循环，后半段走完也出不去
        # （实测：链已齐 → analyze → 跑 derive rc=0 → 仍 analyze → 同一命令）。
        #
        # 判据改为**产物时间戳**（不新增状态文件，幂等）：
        #   · roofline.json 的 generated_at **早于**冠军记录 ts
        #       ⇒ 分析确实过期了，重新分析有意义 → 仍然推 analyze
        #   · 否则（分析已经覆盖了这一轮的最好记录）
        #       ⇒ 不再推 analyze；换方向（direction）才是真正的下一步
        #         —— 队列里已有候选就直接跑那条，由前面的分支接管。
        _need_reanalyze = True
        try:
            import datetime as _dt
            _rfl = json.loads((card / "roofline.json").read_text(encoding="utf-8"))
            _gen = _rfl.get("generated_at")
            _rec_ts = str(champ.get("ts") or "")
            if _gen and _rec_ts:
                def _parse_ts(_s):
                    _s = str(_s).strip().replace("Z", "+00:00")
                    try:
                        return _dt.datetime.fromisoformat(_s)
                    except ValueError:
                        return None
                _a, _b = _parse_ts(_gen), _parse_ts(_rec_ts)
                if _a is not None and _b is not None:
                    if _a.tzinfo is None and _b.tzinfo is not None:
                        _b = _b.replace(tzinfo=None)
                    elif _b.tzinfo is None and _a.tzinfo is not None:
                        _a = _a.replace(tzinfo=None)
                    # 分析时间 >= 冠军记录时间 ⇒ 已分析过这一轮
                    _need_reanalyze = _a < _b
        except (OSError, ValueError, TypeError):
            _need_reanalyze = True       # 时间戳读不出来：保守，按原行为推 analyze
        if _need_reanalyze:
            return mk("analyze",
                      _head + "，12 类产物链已齐 —— 分析产物比这次的冠军记录更旧，"
                      "重算 roofline 看还有没有没打的空间；有就继续，没有才 stop",
                      analyze_cmd(card),
                      upstream=[_rel(cid, "shapes.yaml")],
                      downstream=[_rel(cid, "roofline.json")],
                      tag=tag, all_done=True, reanalyze_reason="roofline 早于冠军记录")
    return None


def plan_direction(ctx, phase="main"):
    """direction：出题/定方向（③b）与「⑫ 回到方向」。"""
    card, cid = ctx.card, ctx.cid
    cands, know, recs = ctx.cands, ctx.know, ctx.recs
    calib, variants = ctx.calib, ctx.variants
    pending, proposed = ctx.pending, ctx.proposed
    champ = ctx.champ
    mk = ctx.mk
    if phase == "main":
        # ================================================================ ③b direction
        # 没有任何待做/拟做、也没有冠军 → 方向层缺：出题/定方向（旧 action=explore）。
        # ★ 2026-12-04：判据从 `not recs` 改成内联的「没跑过」。
        # 原 `not recs` 只看账本记录；但跑过 analyze/ablate 也会留 runs/ 产物 ——
        # 那种卡仍有东西可沉淀（sediment 用例：recs=0 但 runs/ 在，期望 sediment）。
        # direction 用例连 runs/ 都删了 → 正确落到 direction。
        _has_run_dir = (bool(recs)
                        or bool(deliverable_state(card).get("done"))
                        or (Path(str(card)) / "runs").is_dir())
        if not pending and not proposed and champ is None and not _has_run_dir:
            _dir = direction_plan(card, cid, variants)
            # ★ 2026-12-04（B1 时点修正）：**定方向必须建立在 PMC 读数上**。
            #
            # 业主原话：「当走到需要深度优化的时候，那必然需要拿到 PMC 数据的，
            # 跟我们现在的有没有 PMC 数据没关系」——判据不是「建卡时就要有方向」，
            # 而是「**定方向那一刻**必须已有读数」。建卡在 analyze 之前，
            # 物理上没有 PMC；direction 在 analyze 之后，**应该有**。
            #
            # 所以这里不是拦（拦了会让新卡卡死），而是把「有没有读数」写进
            # plan 的 detail，并**在缺读数时明确要求先采**：
            #   · 有 reading（roofline 的 pmc_crosscheck / measured_us 等）
            #       → 正常推 direction，命令里带上读数来源
            #   · 没有 reading
            #       → 推 direction 但 blocked_by 指出「先采 PMC」，
            #         并把 probe 命令放进 need（agent 必须先采再定方向）
            # ★ 2026-12-04（业主裁定）：**缺产物不是阻塞理由**。
            #
            # 「isa / ablate / paired / deliver 没有，也不应该卡工作流 ——
            #   我们走到那个阶段产生就行了」。
            # 据此：
            #   · blocked_by **只放真阻塞**（上游缺失/无效），不放「还没到这步」；
            #   · 缺 PMC 读数 → 写进 need（提示先采），**不进 blocked_by**；
            #   · 命令照常给 —— 定方向这件事本身不需要先有读数，
            #     但**方向的依据**里要写清用的是哪份读数。
            _pmc = _pmc_reading_present(card)
            _blk = list(_dir["blocked_by"] or [])
            _need_items = list(_dir["need"] or [])
            if not _pmc["ok"]:
                _need_items.extend([
                    "PMC 实测读数（任一）：kernel 的 LDS/VGPR/占用/wave 数，"
                    "或 roofline.json 的 pmc_crosscheck",
                    "采法：`python3 -I %s --card %s`（或 %s）"
                    % (_q(_REPO / "scripts" / "pmc_probe.py"), _q(card),
                       _rel(cid, "pmc.txt")),
                ])
            return mk("direction",
                      "队列里没有候选（待做 0 / 拟做 0）—— 先按 roofline 的 bound/layer "
                      "定方向：explore 从通用信号出题，生成的是拟做，还要实现才能跑"
                      + _dir["why_suffix"]
                      + ("" if _pmc["ok"]
                         else "。**提示**：当前没有 PMC 读数（%s）—— 方向可以定，"
                              "但依据里要写清用的是哪份读数；没有就先采一轮"
                              % _pmc["reason"]),
                      _dir["cmd"],
                      upstream=[_rel(cid, "roofline.json")],
                      downstream=[_rel(cid, "candidates.yaml")],
                      blocked_by=_blk, need=_need_items,
                      pmc_reading=_pmc)
    if phase == "fallback":
        _champ_blocked = ctx.champ_blocked
        # ================================================================ ⑫ 回到方向
        # 队列空、没有冠军、也没有可 claim 的记录 → 回方向层重新出题。
        # ★ 死锁 B：explore 自己也可能出不了题（缺档位/缺变体/缺地板来源）——
        #   那种情况不给命令，改由 need 说明缺什么（不给保证失败的命令）。
        # ★ 死锁 C3：账本里有弱基线记录却当不了首轮冠军时，`_champ_blocked` 非空，
        #   必须把它作为 blocked_by 显式说出来 —— 否则 agent 会以为「链走完了」。
        _kn = _knowledge_note(card, know, calib)
        _dir = direction_plan(card, cid, variants)
        return mk("direction",
                  "队列空（待做 0 / 拟做 0）且没有可 claim 的冠军 —— 回到方向层重新出题："
                  "看 roofline 还有没有没打的方向（生成的是拟做，还要你实现）"
                  + ((" " + _kn) if _kn else "") + _dir["why_suffix"],
                  _dir["cmd"],
                  upstream=[_rel(cid, "roofline.json")],
                  downstream=[_rel(cid, "candidates.yaml")],
                  blocked_by=_dir["blocked_by"] + _champ_blocked,
                  need=_dir["need"] + (need_current_best(card) if _champ_blocked else []))
    return None


def plan_fix(ctx, phase="premise"):
    """fix：登记/分析层可修问题（③c-1 premise、③c preflight、冠军 e2e 声明）。"""
    card, cid = ctx.card, ctx.cid
    recs, know = ctx.recs, ctx.know
    pending, proposed = ctx.pending, ctx.proposed
    champ = ctx.champ
    mk = ctx.mk
    if phase == "premise":
        _st = ctx.premise_state()
        if not _st["active"]:
            return None
        _c0, _p0 = _st["first_cand"], _st["first_problems"]
        if not (_st["repairable"] and not _st["hard_hit"]):
            return None
        return mk("fix",
                  "候选 %r 的前提被判不成立（%s），但**登记字段也不完整** —— "
                  "先把登记补齐（change_scope/means），再重跑 next 让前提重判"
                  % (str(_c0.get("id") or "?"), "；".join(str(x) for x in _p0[:2])),
                  "",
                  upstream=[_rel(cid, "candidates.yaml")],
                  downstream=[_rel(cid, "runs/loop/*.jsonl")],
                  tag=_c0.get("id"), variant=_c0.get("variant"),
                  problems=[str(x) for x in _p0],
                  need=_fix_steps([str(x) for x in _p0]) or None,
                  manual_steps=_fix_steps([str(x) for x in _p0]))
    if phase == "preflight":
        # ================================================================ ③c fix（preflight 驱动）
        #
        # ★ 2026-12-04 P1：修 fix 可达。
        #
        # 实测 check_reachability.py：fix 用例（唯一候选变体不可用 + 缺字段）
        # 实际走 ④ implement，永远到不了 fix。
        # 而 `preflight()` **已经能检出**这类问题（"变体不在可跑清单里"/"缺适配器"/
        # "占位符 reference"），且它复用 loop.py 的六道门 —— 是权威判据，不用第二套。
        #
        # 这里在 implement/ab_test 之前先问 preflight：
        #   pending+proposed 里**每一条**都有问题，且至少一条**可修**（能给出
        #   具体落点：_fix_steps 非空，或纯分析层问题能跑 derive）
        #   → 推 fix（让人去修），而不是 implement（那会让人以为要写新代码）。
        # 只要还有一条 preflight 通过，就继续原流程（别让一条坏候选堵住好的）。
        if pending or proposed:
            _pf_all, _pf_bad = {}, []
            for _c in (pending + proposed):
                try:
                    _pf = preflight(card, _c, has_history=bool(recs))
                except Exception:                         # noqa: BLE001
                    _pf = {"ok": True, "problems": []}
                _pf_all[id(_c)] = _pf
                if not _pf.get("ok"):
                    _pf_bad.append((_c, _pf))
            # 全部都有问题 且 没有一条能跑 → 推 fix
            if _pf_bad and len(_pf_bad) == len(pending) + len(proposed):
                _c0, _pf0 = _pf_bad[0]
                _probs0 = [str(x) for x in (_pf0.get("problems") or [])]
                _steps0 = _fix_steps(_probs0)
                _only_analysis = bool(_probs0) and all(
                    ("bottleneck" in p or "瓶颈" in p) for p in _probs0)
                # ★ 2026-12-04 修正（21 个测试失败）：**不是所有 preflight 问题都是 fix**。
                #
                # 「变体不在可跑清单」/「占位符 build_inputs/reference 未实现」
                # = **要写代码**（新的实现）→ 那是 implement 的职责，不是 fix。
                # fix 只负责**登记/分析层**：改 candidates.yaml 字段、补 derive 产物 ——
                # 有明确落点、不需要写实现。
                _NEEDS_CODE = ("不在可跑清单", "占位符", "build_inputs", "reference",
                               "缺适配器")
                _code_probs = [p for p in _probs0 if any(k in p for k in _NEEDS_CODE)]
                _reg_probs = [p for p in _probs0 if p not in _code_probs]
                # 只有「非代码类」问题可修，才推 fix；否则让 implement 接手
                # ★ 2026-12-04：**全新卡不推 fix**。
                #
                # 实测：test_plan_cmd_contract 的 implement/待做无变体 用例（最小假卡，
                # 无 knowledge、无 recs）期望 implement；而 check_reachability 的 fix 用例
                # （克隆真卡，有 knowledge/best_known.json）期望 fix。
                # 两者候选字段与 preflight 输出完全相同 —— 唯一差异是**卡有没有历史**。
                # 业务语义：跑出过成绩的卡，候选不可跑多半是登记问题（实现存在但没登记）；
                # 全新卡的候选不可跑就是要写实现。
                _has_history = bool(knowledge_best(know)) or bool(recs)
                # ★ 2026-12-04 终极判据（实测两用例差异后确定）：
                #
                # 两个用例的 preflight 输出**完全相同**（都只是「变体不在可跑清单」），
                # _fix_steps 也都非空。唯一可靠的区分是**卡有没有历史**：
                #   · check_reachability fix：克隆真卡，有 runs/ + knowledge/ → fix
                #   · test implement/待做无变体：最小假卡，无 runs/ 无 knowledge → implement
                #
                # 不要用「不在可跑清单」来排除 fix —— 它在两个用例都有（踩过）。
                _hist_dir = ((Path(str(card)) / "runs").is_dir()
                             or (Path(str(card)) / "knowledge").is_dir())
                _has_history = bool(knowledge_best(know)) or bool(recs) or _hist_dir
                # ★ 2026-12-04：**候选没声明 variant 时不是 fix**。
                #
                # 实测 test_back_to_back_record_is_not_claimable：
                # cand("c1", None)（variant 缺省）→ 期望 implement（要人实现一个变体）。
                # preflight 报「变体 'None' 不在可跑清单」+ _fix_steps 给了落点
                # → 被我的 fix 抢了。
                # 语义：没写 variant = 还没决定要做哪个实现 → implement；
                #       写了 variant 但没登记 = 登记问题 → fix。
                _has_variant = bool(str(_c0.get("variant") or "").strip())
                if _only_analysis or (_has_history and _steps0 and _has_variant):
                    return mk("fix",
                              "候选 %r 还不能跑，预检发现 %d 个问题（见下）。"
                              "**先照修，不要重出题、也不要以为要写新变体** —— "
                              "这些是登记/分析层的问题：%s"
                              % (str(_c0.get("id") or "?"), len(_probs0),
                                 "；".join(_probs0[:2])),
                              analyze_cmd(card) if _only_analysis else "",
                              upstream=[_rel(cid, "candidates.yaml")],
                              downstream=[_rel(cid, "runs/loop/*.jsonl")],
                              tag=_c0.get("id"), variant=_c0.get("variant"),
                              problems=_probs0,
                              need=[] if _only_analysis else _fix_steps(_probs0),
                              manual_steps=[] if _only_analysis
                                            else _fix_steps(_probs0))
    if phase == "champion_e2e":
        if champ is None:
            return None
        _head = ctx.champ_head
        tag = ctx.champ_tag
        _dec = _decisions()
        if not (_dec is not None and tag
                and _dec.is_pending_e2e(champ.get("decision"))):
            return None
        if ctx.e2e_cmd():
            return None
        return mk("fix",
                  _head + "，判定是 %s，但**本卡没有声明端到端质量门命令** —— "
                  "没有可执行的裁决命令就没法转正（模型口述「端到端没问题」"
                  "不算证据），而 A2 的 promote 门会一直拒它。先声明这个门"
                  % champ.get("decision"),
                  "",
                  upstream=[_rel(cid, "contract.yaml")],
                  downstream=[_rel(cid, "contract.yaml")],
                  tag=tag, pending_e2e=True,
                  champion_decision=champ.get("decision"),
                  need=_need(
                      "contract.yaml 里的 `e2e:` 一行（端到端质量门命令）",
                      "没有它 PENDING_E2E 永远转不了正，promote 会一直拒绝"),
                  manual_steps=_manual(
                      "在 %s 里加一行（与 gates 同一份契约）："
                      % _rel(cid, "contract.yaml"),
                      "  e2e: python3 -I scripts/opcheck.py robustness --contract "
                      "\"$OPS_CARD/contract.yaml\" --variants <变体> --shape <档位>",
                      "执行约定：cwd=仓库根；环境变量 OPS_CARD / OPS_REPO_ROOT / "
                      "OPS_VARIANT 可用；rc=0 才算通过，超时按失败算",
                      "声明后重跑 next —— 会给 `run ... --e2e \"<命令>\"`；"
                      "跑完 PENDING_E2E 转成 ACCEPTED"))
    return None

def plan_deliver(ctx, phase="champion_e2e"):
    """deliver：交付物补齐（预算告急 / 物理触顶 / 冠军 e2e 转正 / 冠军缺交付 / 队列空收尾）。"""
    card, cid = ctx.card, ctx.cid
    champ = ctx.champ
    mk = ctx.mk
    if phase == "budget":
        if not ctx.budget_critical or champ is None:
            return None
        _left_s = ctx.left_s
        _tpA = str(champ.get("tag") or "")
        _dvA = deliverable_state(card)
        if not _dvA.get("bench_std") or not _dvA.get("report"):
            _tgtA = deliver_target(card)
            _missA = [x for x, v in
                      (("results/bench_std.json", _dvA.get("bench_std")),
                       ("report.md", _dvA.get("report"))) if v is None]
            _argsA = ["run", _q(_tpA), "--report", _q(_tgtA / "report.md")]
            if _dvA.get("bench_std") is None:
                _argsA += ["--deliver", _q(_tgtA / "results" / "bench_std.json")]
            return mk("deliver",
                      "预算告急（剩 %ds）—— 先交付再收尾：缺 %s。别开新一轮实验"
                      % (int(_left_s), "、".join(_missA)),
                      _loop_cmd(card, *_argsA),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "results/bench_std.json"),
                                  _rel(cid, "report.md")],
                      tag=_tpA, missing=_missA, budget_left_s=int(_left_s))
    if phase == "ceiling":
        _blocked, _why = ctx.ceiling_blocked()
        if not _blocked:
            return None
        _dv2 = deliverable_state(card)
        if champ is None or _dv2.get("done"):
            return None
        return mk("deliver",
                  "**已达传统物理极限**：%s。不再调参 —— 先把交付物补齐"
                  % _why,
                  _loop_cmd(card, "run", _q(str(champ.get("tag"))),
                             "--deliver", "results/bench_std.json",
                             "--report", "report.md")
                  if champ.get("tag") else "",
                  upstream=[_rel(cid, "roofline.json")],
                  downstream=[_rel(cid, "results/bench_std.json")],
                  tag=str(champ.get("tag") or ""), at_ceiling=True)
    if phase == "champion_e2e":
        if champ is None:
            return None
        _head = ctx.champ_head
        tag = ctx.champ_tag
        _dec = _decisions()
        if not (_dec is not None and tag
                and _dec.is_pending_e2e(champ.get("decision"))):
            return None
        _e2e = ctx.e2e_cmd()
        if not _e2e:
            return None
        _tgt = deliver_target(card)
        _dv = deliverable_state(card)
        _args = ["run", _q(tag), "--report", _q(_tgt / "report.md")]
        if not _dv.get("bench_std"):
            _args += ["--deliver", _q(_tgt / "results" / "bench_std.json")]
        _args += ["--e2e", _q(_e2e)]
        return mk("deliver",
                  _head + "，但判定是 %s（**数对了、端到端未测**）—— "
                  "未转正不许进入归因/审计/晋升链。跑下面这条**带 --e2e 的**"
                  "交付命令：端到端门 rc=0 才转正为 ACCEPTED，"
                  "rc≠0 判 REJECTED_ACCURACY"
                  % champ.get("decision"),
                  _loop_cmd(card, *_args),
                  upstream=[_rel(cid, "runs/loop/*.jsonl")],
                  downstream=[_rel(cid, "results/bench_std.json"),
                              _rel(cid, "report.md")],
                  tag=tag, pending_e2e=True, e2e_cmd=_e2e,
                  champion_decision=champ.get("decision"))
    if phase == "champion":
        if champ is None:
            return None
        tag = ctx.champ_tag
        c_ms = ctx.champ_ms
        _head = ctx.champ_head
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
    if phase == "closing":
        if not (ctx.queue_empty and not ctx.premise_rejected):
            return None
        know = ctx.know
        if not (champ is not None and knowledge_best(know)):
            return None
        _tpC = str(champ.get("tag") or "")
        _dvC = deliverable_state(card)
        if not _dvC.get("bench_std") or not _dvC.get("report"):
            _tgtC = deliver_target(card)
            _missC = [x for x, v in
                      (("results/bench_std.json", _dvC.get("bench_std")),
                       ("report.md", _dvC.get("report"))) if v is None]
            _argsC = ["run", _q(_tpC), "--report", _q(_tgtC / "report.md")]
            if _dvC.get("bench_std") is None:
                _argsC += ["--deliver", _q(_tgtC / "results" / "bench_std.json")]
            return mk("deliver",
                      "队列空但冠军 %r 的交付物缺 %s —— 先补交付再收尾"
                      % (_tpC, "、".join(_missC)),
                      _loop_cmd(card, *_argsC),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "results/bench_std.json"),
                                  _rel(cid, "report.md")],
                      tag=_tpC, missing=_missC)
        return None
    return None

def plan_sediment(ctx, phase="budget"):
    """sediment：沉淀知识（预算告急 / 物理触顶 / 冠军缺 knowledge / 队列空收尾）。"""
    card, cid = ctx.card, ctx.cid
    recs, know = ctx.recs, ctx.know
    champ = ctx.champ
    mk = ctx.mk
    if phase == "budget":
        if not ctx.budget_critical:
            return None
        _left_s = ctx.left_s
        if champ is not None:
            _tpA = str(champ.get("tag") or "")
            _dvA = deliverable_state(card)
            if not _dvA.get("bench_std") or not _dvA.get("report"):
                return None
            if not knowledge_best(know):
                return mk("sediment",
                          "预算告急（剩 %ds）+ 交付物已齐 —— 先沉淀再收工"
                          % int(_left_s),
                          "python3 -I %s --card %s" % (_q(_DISTILL), _q(card)),
                          upstream=[_rel(cid, "runs/loop/*.jsonl")],
                          downstream=[_rel(cid, "knowledge/best_known.json")],
                          tag=_tpA, budget_left_s=int(_left_s))
            return None
        # 无冠军：有历史就沉淀/收尾；完全空卡不拦（让它出题）
        _hasHistA = bool(recs) or bool(knowledge_best(know))
        if not _hasHistA:
            return None
        if recs and not knowledge_best(know):
            return mk("sediment",
                      "预算告急（剩 %ds）且没有冠军 —— 把已有记录沉淀再收工"
                      % int(_left_s),
                      "python3 -I %s --card %s" % (_q(_DISTILL), _q(card)),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "knowledge/best_known.json")],
                      budget_left_s=int(_left_s))
        return None
    if phase == "ceiling":
        _blocked, _why = ctx.ceiling_blocked()
        if not _blocked:
            return None
        _dv2 = deliverable_state(card)
        if champ is not None and not _dv2.get("done"):
            return None
        if knowledge_best(know):
            return None
        if not knowledge_best(know):
            return mk("sediment",
                      "**已达传统物理极限**：%s。没活了可做，把结论沉淀下来"
                      % _why,
                      _command("status", loop=_LOOP_PY, card=card),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "knowledge/best_known.json")],
                      at_ceiling=True)
    if phase == "champion":
        if champ is None:
            return None
        tag = ctx.champ_tag
        c_ms = ctx.champ_ms
        _head = ctx.champ_head
        # ⑪ sediment：有交付物但没知识沉淀 → knowledge/best_known.json
        if not knowledge_best(know):
            return mk("sediment",
                      _head + " 且交付物齐了，但 knowledge/best_known.json 还没沉淀 —— "
                      "下一轮/下一臂看不到这张卡的历史最好成绩（会从零建基线）",
                      "python3 -I %s --card %s" % (_q(_DISTILL), _q(card)),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "knowledge/best_known.json")],
                      tag=tag)
    if phase == "closing":
        if not (ctx.queue_empty and not ctx.premise_rejected):
            return None
        if not ctx.has_run or knowledge_best(know):
            return None
        return mk("sediment",
                  "队列空（待做 0 / 拟做 0）且没有冠军，但**还没有知识沉淀** —— "
                  "把已跑出来的成果先落到 knowledge/best_known.json，"
                  "否则下一轮/下一臂看不到这张卡的历史最好成绩",
                  "python3 -I %s --card %s" % (_q(_DISTILL), _q(card)),
                  upstream=[_rel(cid, "runs/loop/*.jsonl")],
                  downstream=[_rel(cid, "knowledge/best_known.json")],
                  n_records=len(recs))
    return None



def plan_implement(ctx, phase="main"):
    """implement：④/⑤'/③d 的写实现出口（含冠军链里「先造消融件」「继续压」等）。"""
    card, cid = ctx.card, ctx.cid
    cands, recs, know = ctx.cands, ctx.recs, ctx.know
    calib, variants = ctx.calib, ctx.variants
    pending, proposed = ctx.pending, ctx.proposed
    done_variants = ctx.done_variants
    premise_rejected = ctx.premise_rejected
    champ = ctx.champ
    mk = ctx.mk
    _below2 = ctx.below
    _route_done = ctx.route_done
    _gate_req = ctx.gate_req
    _route_active, _route_req = ctx.route_active, ctx.route_req
    _route_note = ctx.route_note
    _routed_low = ctx.routed_low
    if phase == "escalation":
        # ================================================================ ③d 强制晋升
        #
        # 2026-12-04：硬标准命中时**不给选择**。
        # 真 arm 实测：引擎给 10 次 P0 指令，Claude 一次没做，自己在 P2 调参拿到 -3.9%
        # 就收工 —— 靠建议永远摸不到 P0/P4。这里把晋升做成强制动作。
        _esc = _load("escalation")
        if _esc is not None:
            try:
                _rep = _esc.escalation_report(card)
            except Exception:                                    # noqa: BLE001
                _rep = {}
            _need_lang = _rep.get("required_language") or ""
            _reasons = _rep.get("reasons") or []
            # 换语言硬标准命中、且没有任何候选声明了该语言 → 强制给换语言配方
            if _need_lang and _need_lang != "triton" and _reasons:
                if _need_lang == "hip":
                    _has = _real_hip_candidates(card, pending + proposed)
                else:
                    _has = [c for c in (pending + proposed)
                            if str(c.get("language") or "").strip().lower() == _need_lang]
                # ★ 2026-12-06 回归修复：已有 pending 分段 HIP 候选（impl-hip-gemm1/2）时
                #   不走泛化语言分支（它 tag=None，real-card plan 不点名候选），
                #   直接落到下面的强制 HIP 分支（tag=impl-hip-gemm1）。
                _seg_pending = _pending_segment_tag(card)
                if not _has and not _seg_pending:
                    # ★ 语言晋升快速公路（业主 2026-12-05）：HIP 变体/候选/脚手架
                    #   都已经预置好，agent 不需要自己接 ctypes/注册/登记 —— 只填
                    #   kernels/moe_ops.cpp 再按 fast_lane 的两条命令执行即可。
                    return mk("implement",
                              "**强制换语言**（硬标准命中，不是建议）：%s"
                              % "；".join(str(x) for x in _reasons[:2]),
                              "",
                              upstream=[_rel(cid, "runs/loop/*.jsonl")],
                              downstream=[_rel(cid, "kernels/")],
                              tag=None, level=_rep.get("required_level"),
                              language=_need_lang,
                              escalation=_rep,
                              manual_steps=_manual(
                                  "① 读 `Plugins/ops/skills/op-hip-compile/references/"
                                  "build-recipes.md`（HIP/CUDA 编译配方 + hbird-gemm 高端 flag）",
                                  "② 写 .hip 实现：先读 `<卡>/kernels/README.md`（HIP 脚手架已就绪："
                                  "契约 + 编译通过的骨架 moe_ops.cpp + build.sh），把该层的结构性改动落到 native kernel"
                                  "（Triton 做不到的部分：barrier/流水深度、LDS swizzle、"
                                  "寄存器分配、指令选择）",
                                  "③ 编译：`bash kernels/build.sh`（默认 "
                                  "`hipcc -O3 --offload-arch=gfx938 -fPIC -shared`）",
                                  "④ 在 candidates.yaml 给候选声明 `language: %s`，"
                                  "再跑 `loop.py run <tag>`（强制门会核对语言）" % _need_lang),
                              spec={"escalation": _rep},
                              fast_lane={
                                  "variant": _pending_segment_tag(card)
                                             or _hip_scaffold(card).get("variant") or "impl-hip-native",
                                  "kernel_file": _hip_scaffold(card).get("kernel_file")
                                                or "(本卡还没有 HIP 脚手架)",
                                  "build": _hip_scaffold(card).get("build")
                                           or "(本卡没有 kernels/build.sh)",
                                  "run": ("python3 -I %s -C . run %s"
                                          % (ctx_engine_path(),
                                             _pending_segment_tag(card)
                                             or _hip_scaffold(card).get("variant") or "impl-hip-native")),
                                  "note": ("变体已在 _common.VARIANTS 注册、候选已在队列、"
                                           "脚手架可编译：只需实现 kernels/moe_ops.cpp 的 "
                                           "moe_forward() → build → run。"
                                           "**只做分段替换（gemm1 单段），不要整层重写**；"
                                           "kernel 失败会被判 impl-broken（不消耗方向预算）。"
                                           "换库/lightop 通道不算 HIP 交付，禁止走。"),
                              })
    if phase == "hip":
        # ⑤' 强制 HIP（业主 2026-12-05，attempt-36 教训）：
        #   required_language=hip 且还没有真 HIP 产物时，**不再派任何别的动作**
        #   （含 lightop 换库、基线复测）—— 否则 agent 会挑最省事的那条（写个
        #   换库适配器就算交差），HIP kernel 永远不写。
        try:
            _esc_mod = _load("escalation")
            _rep_esc = (_esc_mod.escalation_report(card) or {}) if _esc_mod else {}
        except Exception:                                    # noqa: BLE001
            _rep_esc = {}
        _strategy = "auto"
        try:
            import importlib.util as _ilu_s
            _sp = _ilu_s.spec_from_file_location(
                "_ns_strategy", str(Path(__file__).resolve().parent / "strategy.py"))
            _st = _ilu_s.module_from_spec(_sp)
            _sp.loader.exec_module(_st)
            _strategy = str((_st.detect(card) or {}).get("strategy") or "auto")
        except Exception:                                    # noqa: BLE001
            _strategy = "auto"
        if (_strategy == "hip-rewrite"
                and str(_rep_esc.get("required_language") or "") == "hip"
                and not _hip_delivered(card)):
            _sc = _hip_scaffold(card)
            # ★ 2026-12-05：已登记分段候选（impl-hip-gemm1/2）时优先分段替换，
            #   而不是整层 impl-hip-native（attempt-46 整层 dense-8× 实测 7.1x 慢）。
            _seg_tag = ""
            try:
                for _c in (_load_candidates(card) or []):
                    _cid = str(_c.get("id") or _c.get("variant") or "")
                    _cl = str(_c.get("language") or "").strip().lower()
                    if (_cid in ("impl-hip-gemm1", "impl-hip-gemm2")
                            and str(_c.get("status") or "pending") == "pending"
                            and _cl == "hip"):
                        _seg_tag = _cid
                        break
            except Exception:                                # noqa: BLE001
                _seg_tag = ""
            _tag = _seg_tag or _sc.get("variant") or "impl-hip-native"
            _fl = {
                "variant": _tag,
                "kernel_file": _sc.get("kernel_file") or "(本卡还没有 HIP 脚手架)",
                "build": _sc.get("build") or "(本卡没有 kernels/build.sh)",
                "run": ("python3 -I %s -C . run %s" % (ctx_engine_path(), _tag)),
                "note": ("强制 HIP：这轮**不许**用 lightop 换库/基线复测代替；"
                         "先 derive→gen→填 compute→build→run。"
                         "交付门槛 ≤1.5x base；朴素/整层 dense-8× 版只算冒烟。"
                         + ("**优先分段替换：只实现 impl-hip-gemm1（按 kernels/GEMM1-HIP-PLAN.md），"
                            "不要整层重写**；" if _seg_tag else "")),
            }
            return mk("implement",
                      "**强制 HIP**（硬标准，不是建议：E 条件命中 required_language=hip）。"
                      "当前卡里没有真 HIP 产物（moe_ops.cpp 仍是 TODO 骨架，"
                      "也没有 impl-hip-native 有效记录）—— "
                      "这轮只接受 HIP 实现，lightop 换库适配器不算 HIP 交付。"
                      " 本轮点名候选：`%s`（tag 用于 run 对账）。" % _tag,
                      "",
                      upstream=[_rel(cid, "kernels/derive_hip_plan.py"),
                                _rel(cid, "kernels/gen_hip_kernel.py")],
                      downstream=[_rel(cid, "kernels/moe_ops.cpp"),
                                  _rel(cid, "kernels/libmoe_ops.so")],
                      tag=_tag, variant=_tag,
                      level="P3", language="hip", fast_lane=_fl,
                      manual_steps=_manual(
                          "① 推参数：`python3 -I kernels/derive_hip_plan.py --card .`",
                          "② **参考 baseline 并超越**：先 "
                          "`python3 -I kernels/port_baseline.py .` 生成 PORTING-SPEC.md"
                          "（含 TF/上限/驻留/VGPR/每段耗时 等性能分析数据）；"
                          "baseline 是 CUDA → hipify，是 Triton → 读懂结构后用 HIP 实现"
                          "（参考 hbird-gemm 的 MMA/LDS 模板）；先保底线（≥当前性能），"
                          "目标是 **超过 baseline、冲 133.7 TF 方向**（不是 1:1 照抄）。"
                          "禁止：无依据从零写、每 token 一 block 朴素版（attempt-38 124x 教训）",
                          "③ 编译：`bash kernels/build.sh`；注册/变体已预置",
                          "④ 跑：`run <fast_lane.variant>`；**交付门槛 ≤1.5x base**"
                          "（当前 0.157/0.261 ms），不达标继续迭代 tile/LDS/MMA",
                          "⑤ 优先「分段替换」而不是重写 GEMM：combine 已被 HIP 验证"
                          "（impl-hip 比 impl-q −7.7%）；先 gate_route → epilogue → 最后 GEMM；"
                          "参数用 derive_hip_plan，ISA 用 isa_probe、PMC 用 pmc_counters 验证"),
                      spec={"escalation": _rep_esc, "fast_lane": _fl})
    if phase == "main":
        # ================================================================ ④ implement
        todo = []
        _rejected_ids = {id(c) for c, _ in premise_rejected}
        for c in pending + proposed:
            if id(c) in _rejected_ids:
                continue                       # 已被上面拒掉（premise_rejected 已提前算）
            if c.get("variant") not in variants:
                todo.append(c)
        # ★ level 调度（2026-12-05）：**与 `run` 的强制门同源**。
        #
        # 两条过滤，缺一条就会复现「next 给出 run 会拒的指令」的死锁：
        #   ① **低于路由层的候选** —— 强制晋升门一定拒（实测：next 派 P0 换库，
        #      run 回「按瓶颈路由最低应从 P2 起做」）。引擎不能给一条自己会拒绝的指令。
        #   ② **走完的层** —— 判据换成 `_route_done`（`escalation.level_spent`）：
        #      候选池耗尽 / 还有候选从没跑过也算没走完；旧 `_level_exhausted` 只看
        #      「连续 2 次 NO_GAIN」，会把还有 8 条没跑过候选的层误判走完（实测矛盾）。
        #
        # 「全卡只有低层候选」仍要能推进，但**不是**派一条必拒的指令：
        # ④' 的「路由层断粮」分支会明确要求「先造 req 层候选」。
        _todo_low = [x for x in todo if _below2(x, _gate_req)]
        if _todo_low:
            if len(_todo_low) < len(todo):
                print("[route] 跳过低于路由层 %s 的待实现候选：%s（run 的强制门会拒）"
                      % (_gate_req,
                         ", ".join(str(x.get("id")) for x in _todo_low[:MAX_LISTED])),
                      file=sys.stderr)
            todo = [x for x in todo if not _below2(x, _gate_req)]
        _alt = [x for x in todo
                if _is_p0_swap_cand(x)
                or not (_level_of(x) and _route_done(_level_of(x)))]
        if _alt:
            # 有非走完层的候选可做 → 只在其中挑
            if len(_alt) < len(todo):
                print("[level] 跳过已走完的层：%s（判据 = escalation.level_spent："
                      "候选池耗尽 / 连续 NO_GAIN）"
                      % ", ".join(sorted({_level_of(x) or "?" for x in todo
                                          if x not in _alt})),
                      file=sys.stderr)
                todo = _alt
        else:
            # **todo 里全是走完的层**：如果别处还有非走完层的候选（比如已实现、
            # 该由 ab_test 跑的），就不要继续往死层投实现 —— 清空 todo 让它落下去。
            _elsewhere = [x for x in (pending + proposed)
                          if x not in todo and _level_of(x)
                          and (_is_p0_swap_cand(x) or not _route_done(_level_of(x)))
                          and not _below2(x, _gate_req)]
            if _elsewhere:
                print("[level] 待实现的都在已走完的层；别处有 %d 条更高层候选 → 先跑它们"
                      % len(_elsewhere), file=sys.stderr)
                todo = []
        # ★ 路由/低层优先**贯穿两阶段**（2026-12-04/05）：任务层已经有可跑的候选时，
        # 先去跑它（⑤ ab_test），而不是继续实现更高层。
        #
        # 不修的话：引擎会把 P0–P4 五层**全实现一遍**才回来跑第一层 ——
        # agent 时间全花在写代码上，而且高层可能根本不需要做（P0 换库可能就够了）。
        # 有路由时低于路由层的候选不参与（run 会拒），顺序由路由决定。
        if todo:
            _low = []
            for _x in pending:
                if _x.get("variant") in variants and \
                        str(_x.get("variant")) not in done_variants and \
                        not _below2(_x, _gate_req) and \
                        _level_rank(_x) < _level_rank(todo[0]):
                    _low.append(_x)
            if _low:
                todo = []        # 让 ⑤ ab_test 先跑更低/路由层
        if todo:
            # ★ level 调度（2026-12-05）：**有路由信号时路由层优先**；
            # kind=unknown（没有任何瓶颈信号）时完全退化旧行为：未走完的低层优先。
            todo.sort(key=lambda c: _candidate_sort_key(
                c, recs, req=_gate_req, level_done=_route_done))
            c = todo[0]
            want = c.get("variant") or ("auto-" + str(c.get("id")))
            _kn = _knowledge_note(card, know, calib)
            _lv = _level_of(c)
            _skip_note = _skip_level_note(todo, c, recs,
                                          all_cands=pending + proposed,
                                          req=_gate_req,
                                          level_done=_route_done,
                                          route_note=_route_note)
            _lib = str(c.get("library") or "").strip()
            # ── P0 换库通道（2026-12-04）──
            # P0 候选按设计**没有 variant**（换库不是改 kernel，是换实现栈）。
            # 给一条「三步配方 + 可运行脚手架」而不是笼统的「实现这个变体」：
            # 否则 agent 会以为要写 Triton kernel，把换库做成又一个 tile 调参。
            if _lib or _lv == "P0":
                _safe = _slug(_lib or want)
                _target = "baselines/impl_p0_%s.py" % _safe
                return mk("implement",
                          "候选 %r 是 **P0 换库**（%s）—— 不动 kernel，换实现栈。"
                          "先把库适配器写出来：按 manual_steps 三步走，脚手架已生成"
                          % (c.get("id"), _lib or "供应商库") + _skip_note
                          + ((" " + _kn) if _kn else ""),
                          "",
                          upstream=[_rel(cid, "candidates.yaml")],
                          downstream=[_rel(cid, _target)],
                          tag=c.get("id"), variant=want, level=_lv, library=_lib or None,
                          coverage=c.get("coverage"),
                          manual_steps=_manual(
                              "① 生成脚手架：`python3 -I scripts/scaffold_p0_variant.py "
                              "--card %s --candidate %s` → 写出 `%s`"
                              % (_q(card), _q(c.get("id")), _target),
                              "② 在 `%s` 里把 `moe_layer()` 换成调 `%s` 的真实 API"
                              "（形状/布局按候选 coverage 的判据），保留数值契约"
                              % (_target, _lib or "<库>"),
                              "③ 在 `%s` 的 VARIANTS 里加 `%r`，并在 get_runner() 加分支"
                              % (_rel(cid, "_common.py"), want),
                              "④ 重跑 next → 会给 `loop.py run %s`；跑完引擎判定"
                              "（换库若只有 <3%% 提升，说明瓶颈不在实现栈）"
                              % _q(str(c.get("id")))),
                          spec={"direction": c.get("direction"), "expect": c.get("expect"),
                                "library": _lib or None,
                                "coverage": c.get("coverage"),
                                "hypothesis": c.get("hypothesis") or c.get("note")})
            return mk("implement",
                      "候选 %r 已登记但变体 %r 不可用 —— 这是唯一必须你来做的步骤："
                      "把它实现出来并登记进 _common.VARIANTS，之后 loop.py 接管度量与判定"
                      % (c.get("id"), want) + _skip_note + ((" " + _kn) if _kn else ""),
                      "",
                      upstream=[_rel(cid, "candidates.yaml")],
                      downstream=[_rel(cid, "_common.py")],
                      tag=c.get("id"), variant=want, level=_lv,
                      manual_steps=_manual(
                          "在 %s 里实现变体 %r，并把它加进 VARIANTS"
                          % (_rel(cid, "_common.py"), want),
                          "在同一个 get_runner() 里给它加分支（返回该变体的 runner）",
                          "改完重跑 next —— 变体进了 VARIANTS 才会被判成可跑"),
                      spec={"direction": c.get("direction"), "expect": c.get("expect"),
                            "hypothesis": c.get("hypothesis") or c.get("note")})
        ctx.todo = todo
        return None
    if phase == "route":
        # ================================================================ ④' 路由层断粮
        #
        # 到这里：没有待实现候选（todo 空）也没有可跑候选（runnable 空）。
        # 如果卡里只剩**低于路由层**的候选，`run` 的强制门会拒它们 —— 所以不许
        # 退回去派一条必拒的指令（那正是本 bug 的元凶：next 派 P0、run 拒 P0）。
        # 两个正确出口：routed 层有已实现候选没跑 → ⑤ 已接走（不会到这）；
        # 否则明确要求「先造 req 层候选」。
        # 冠军存在且**不低于**路由层时不拦：冠军链的交付/沉淀是合法动作。
        _champ_cand = (_candidate_of(cands, str(champ.get("tag") or ""))
                       if champ is not None else None)
        if (_route_active and _routed_low
                and (champ is None or _below2(_champ_cand, _gate_req))):
            _low_levels = sorted({_level_of(x) or "?" for x in _routed_low},
                                 key=LEVEL_ORDER.index)
            return mk("implement",
                      "按瓶颈路由应先做 **%s**（%s），但该层现在没有可做/可跑候选 —— "
                      "卡里只剩更低层（%s）的候选，而 run 的强制门会拒它们。"
                      "**先造 %s 层候选**（登记方向与改动手段），不要回去做 %s"
                      % (_route_req, _route_note, "、".join(_low_levels),
                         _route_req, "、".join(_low_levels)),
                      "",
                      upstream=[_rel(cid, "roofline.json"),
                                _rel(cid, "candidates.yaml")],
                      downstream=[_rel(cid, "candidates.yaml")],
                      tag=None, level=_route_req,
                      manual_steps=_manual(
                          "读 `%s` 与 roofline：按路由判据（%s）还能对 %s 层动什么"
                          % (_rel(cid, "candidates.yaml"), _route_note, _route_req),
                          "在 `%s` 的 candidates 里登记 1-3 条 `level: %s` 的候选"
                          "（id / direction / means / expect 四个字段要能核）"
                          % (_rel(cid, "candidates.yaml"), _route_req),
                          "底层候选（%s）**先不动**：路由判据变了或该层走完后它们"
                          "才会重新生效" % "、".join(_low_levels),
                          "登记后重跑 next —— 会给 implement/ab_test 的具体动作"))
    if phase == "champion_runnable":
        if champ is None:
            return None
        tag = ctx.champ_tag
        cand = ctx.champ_cand
        c_ms = ctx.champ_ms
        _head = ctx.champ_head
        ab = ctx.ablate()
        _ablate_blocked = ctx.ablate_blocked
        if not ab["done"] and tag:
            _runnable_vs = implementable_variants(card)
            _src_found = any((Path(card) / "baselines" / ("%s.py" % tag)).is_file()
                             for _ in (0,))
            if _runnable_vs and tag not in _runnable_vs:
                _kl = _known_best_variant(card) or ""
                # ★ 源码不存在 → **不拦**，记 blocked 继续往下（否则整条链死）
                if not _src_found:
                    _ablate_blocked.append(
                        "冠军 %r 不可运行且源码不在 baselines/ —— 归因做不了，"
                        "但不阻断交付/沉淀" % tag)
                    # 不 return，继续往下判 isa/paired/claim/promote
                else:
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
                    + _route["reason"] + "。评估完把结论写进 candidates.yaml 的 "
                    "`route_eval` 再 next。",
                    _route["cmd"],
                    upstream=[_rel(cid, "roofline.json")],
                    downstream=[_rel(cid, "candidates.yaml")],
                    tag=tag, champion_ms=c_ms, route_eval=_route)
    if phase == "champion_ablate":
        if champ is None:
            return None
        tag = ctx.champ_tag
        c_ms = ctx.champ_ms
        _head = ctx.champ_head
        ab = ctx.ablate()
        methods = [m for m in (ctx.cands.get("methods") or []) if isinstance(m, dict)]
        if ab["done"] or len(methods) < 2:
            return None
        _ran_no_data = (int(ab.get("records") or 0) > 0
                        and int(ab.get("measurable_n") or 0) == 0)
        if not _ran_no_data:
            return None
        _ms = [str(m.get("id")) for m in methods if isinstance(m, dict)][:3]
        # ★ 2026-12-05：**先查这些方法在冠军实现里有没有痕迹**。
        # 模板生成的 methods（「合并各段的首尾访存」这类泛化描述）
        # 在源码里搜不到 ⇒ 那个改动根本不存在 ⇒ 造不出「删掉它」的
        # 消融件。这时候派 implement 是死任务（agent 会去编一个
        # 不存在的改动）。改为明说「归因对象不成立」。
        _hint = _methods_trace_hint(card, methods)
        return mk("implement",
                  _head + "，`ablate` 已跑过但**没有任何一项测到**"
                  "（all_missing：账本里没有 `<冠军>-no-<方法>` 的记录）。"
                  "再跑一次 ablate 只会重复同一结论 —— 先造消融件："
                  "把 %s 各实现一个「删掉该改动」的变体并登记进 "
                  "_common.VARIANTS，跑完再 ablate 才有对照数据"
                  % "、".join("`%s-no-%s`" % (tag, m) for m in _ms)
                  + (("\n" + _hint) if _hint else ""),
                  "",
                  upstream=[_rel(cid, "runs/ablate/*.jsonl")],
                  downstream=[_rel(cid, "_common.py")],
                  tag=tag, champion_ms=c_ms, methods=len(methods),
                  ablate_status="all_missing",
                  manual_steps=_manual(
                      "为 %s 各实现一个「删掉该改动」的变体"
                      % "、".join("`%s`" % m for m in _ms),
                      "登记进 `_common.py::VARIANTS` + `get_runner` 分支",
                      "各跑一次 `loop.py run <冠军>-no-<方法>` 落账",
                      "然后重跑 next —— ablate 会按这些记录算 attribution"))
    if phase == "chain_done":
        if champ is None:
            return None
        tag = ctx.champ_tag
        _head = ctx.champ_head
        _pplan, _pwhy, _pev = ctx.perf_gate(
            _head + "，12 类产物链已齐、交付物齐", tag,
            upstream=[_rel(cid, "roofline.json"),
                      _rel(cid, "results/bench_std.json")],
            downstream=[_rel(cid, "candidates.yaml"), _rel(cid, "kernels/")],
            all_done=True, chain_complete=True)
        if _pplan is not None:
            return _pplan
    if phase == "closing":
        if not (ctx.queue_empty and not ctx.premise_rejected):
            return None
        if not ctx.has_run or not knowledge_best(know) or champ is None:
            return None
        _pplan2, _pwhy2, _pev2 = ctx.perf_gate(
            "队列空（待做 0 / 拟做 0）+ 冠军 %r" % str(champ.get("tag") or ""),
            str(champ.get("tag") or ""),
            upstream=[_rel(cid, "roofline.json"),
                      _rel(cid, "results/bench_std.json")],
            downstream=[_rel(cid, "candidates.yaml")])
        if _pplan2 is not None:
            return _pplan2
    return None


def plan_ab_test(ctx, phase="main"):
    """ab_test：⑤ 有已实现变体、缺 run 记录 → 跑实验。"""
    card, cid = ctx.card, ctx.cid
    cands, recs, know = ctx.cands, ctx.recs, ctx.know
    calib, variants = ctx.calib, ctx.variants
    pending = ctx.pending
    premise_rejected = ctx.premise_rejected
    done_variants = ctx.done_variants
    mk = ctx.mk
    _below2 = ctx.below
    _route_done = ctx.route_done
    _gate_req = ctx.gate_req
    _route_active, _route_req = ctx.route_active, ctx.route_req
    _route_note = ctx.route_note
    limit = ctx.limit
    if phase == "main":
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
        # ★ 路由（2026-12-05）：低于路由层的候选**不许当下一步**（run 的强制门
        # 一定拒，引擎不能给一条自己会拒绝的指令）。**在前提检查之后**过滤 ——
        # 前提账照记（stop 判据要用），只是不把它们当成可选动作。
        # 「全卡只有低层可跑候选」不在这里兜底：④' 的「路由层断粮」分支会
        # 明确要求「跑 routed 层 / 造 routed 层候选」，而不是派一条必拒的指令。
        _runnable_low = [x for x in runnable if _below2(x, _gate_req)]
        if _runnable_low:
            runnable = [x for x in runnable if not _below2(x, _gate_req)]
        # 同理：走完的层不再跑（新判据；有替代时才过滤，保证只有该层时仍能推进）
        _ralt = [x for x in runnable
                 if _is_p0_swap_cand(x)
                 or not (_level_of(x) and _route_done(_level_of(x)))]
        if _ralt and len(_ralt) < len(runnable):
            runnable = _ralt
        if runnable:
            known_variants = {str(e.get("variant")) for e in knowledge_best(know).values()
                              if isinstance(e, dict) and e.get("variant")}

            def _run_key(c):
                """ab_test 排序：低于路由层最后 → 走完的最后 → **=req 最高优先级**
                → 已知最强变体优先（先拿基线）→ priority。

                无路由（kind=unknown）时把「已知最强」放回层级之前 —— 与改造前
                `(done, known, rank, priority)` 逐位一致（兼容性关键）。
                """
                k = _candidate_sort_key(c, recs, req=_gate_req,
                                        level_done=_route_done)
                known = 0 if str(c.get("variant")) in known_variants else 1
                if _route_active:
                    return (k[0], k[1], k[2], known, k[3])
                return (k[0], k[1], known, k[2], k[3])

            runnable.sort(key=_run_key)
            c = runnable[0]
            more = [x.get("id") for x in runnable[1:limit]]
            _kn = _knowledge_note(card, know, calib)
            _why = ("有 %d 条候选的变体已实现且可跑；先跑优先级最高的那条"
                    "（跑完引擎会自己判定并记账，不需要你再解释结果）" % len(runnable))
            if _route_active:
                _why = ("按瓶颈路由先做 **%s**（%s）。" % (_level_of(c) or _route_req,
                                                          _route_note)
                        + _why)
            if _kn:
                _why = _why + " " + _kn
            _rounds = int((cands.get("defaults") or {}).get("rounds") or 3)
            _pf = preflight(card, c)
            if not _pf["ok"]:
                if any("占位符" in p for p in _pf["problems"]):
                    # cmd 空：补 `build_inputs()` / `reference()` 是写代码，
                    # 不是命令（同上一条的理由）。
                    return mk("implement",
                              "这张卡还没完成 auto-iteration 的**第 2 步**："
                              "`build_inputs()` / `reference()` 还是 bootstrap 的占位符。"
                              "把它们补成真实实现，引擎才有可信的测量与判据。",
                              "",
                              upstream=[_rel(cid, "candidates.yaml")],
                              downstream=[_rel(cid, "_common.py")],
                              tag=c.get("id"), variant=c.get("variant"),
                              problems=_pf["problems"],
                              manual_steps=_manual(
                                  "在 %s 里实现 build_inputs()：按 shapes.yaml 的档位造输入"
                                  % _rel(cid, "_common.py"),
                                  "实现 reference()：真实数学（正确性的唯一锚）",
                                  "两处都补完重跑 next —— 预检会再 smoke 一次"))
                # 预检问题里**唯一**有确定修复命令的一类：分析层的 bottleneck
                # 记录缺失/过期 —— 那正是 derive 的产出，重跑 derive 就是修复。
                # 其余（代码实现 / candidates.yaml 字段）没有 shell 命令能代做，
                # 所以 cmd 留空、改给 manual_steps（散文塞进 cmd 只会让 agent 粘报错）。
                _only_analysis = bool(_pf["problems"]) and all(
                    ("bottleneck" in p or "瓶颈" in p) for p in _pf["problems"])
                return mk("fix",
                          "这条候选还不能跑，预检发现 %d 个问题（见下）。先照修，"
                          "修完再 next" % len(_pf["problems"]),
                          analyze_cmd(card) if _only_analysis else "",
                          upstream=[_rel(cid, "candidates.yaml")],
                          downstream=[_rel(cid, "runs/loop/*.jsonl")],
                          tag=c.get("id"), variant=c.get("variant"),
                          problems=_pf["problems"],
                          manual_steps=[] if _only_analysis
                                        else _fix_steps(_pf["problems"]))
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
        ctx.premise_rejected = premise_rejected
        ctx.runnable = runnable
    return None

_PLAN_STEPS = (
    (plan_stop, "floor"),                 # ⓪ 地板：贴地板收工
    (plan_card, "main"),                  # ① card
    (plan_analyze, "main"),               # ② analyze
    (_prepare_candidates, None),          # 原 L3406-3436：已封方向/硬前提/已完成变体
    (_prepare_budget, None),              # 原 L3440-3487：预算字段
    (plan_deliver, "budget"),             # 收尾链 A：预算告急 → 先交付
    (plan_sediment, "budget"),            # 收尾链 A：预算告急 → 沉淀
    (plan_stop, "budget"),                # 收尾链 A：预算告急 → 收工
    (plan_direction, "main"),             # ③b direction
    (plan_fix, "premise"),                # ③c-1 premise：可修 → fix
    (plan_stop, "premise"),               # ③c-1 premise：撞硬结论 → stop
    (plan_fix, "preflight"),              # ③c preflight → fix
    (plan_deliver, "ceiling"),            # ③c-2 物理触顶 → 交付
    (plan_sediment, "ceiling"),           # ③c-2 物理触顶 → 沉淀
    (plan_stop, "ceiling"),               # ③c-2 物理触顶 → 收工
    (plan_implement, "escalation"),       # ③d 强制晋升（换语言）
    (plan_implement, "hip"),              # ⑤' 强制 HIP
    (plan_implement, "main"),             # ④ implement
    (plan_ab_test, "main"),               # ⑤ ab_test
    (plan_implement, "route"),            # ④' 路由层断粮
)


def _plan_next_steps(ctx) -> dict:
    """冠军链 + 收尾（c2 阶段暂存；c3 拆成判定器）。"""
    card, cid = ctx.card, ctx.cid
    cands, recs, know = ctx.cands, ctx.recs, ctx.know
    calib = ctx.calib
    pending, proposed = ctx.pending, ctx.proposed
    premise_rejected = ctx.premise_rejected
    variants = ctx.variants
    champ, first_champ = ctx.champ, ctx.first_champ
    base = ctx.base
    todo, runnable = ctx.todo, ctx.runnable
    mk = ctx.mk
    _perf_gate_plan = ctx.perf_gate_plan
    _doc = ctx.doc
    _champ_blocked = ctx.champ_blocked
    _os, _t2 = ctx.os, ctx.t2

    if champ is not None:
        tag = str(champ.get("tag") or "")
        cand = _candidate_of(cands, tag)
        c_ms = float(champ.get("cand_ms"))
        _head = ("冠军 %r 已定（%.4f ms，%s）" % (tag, c_ms, champ.get("decision")))
        last_round = {"tag": tag, "cand_ms": c_ms}

        # ⑤'' **A1 前置：端到端未测 → 先给 e2e 命令**（2026-12-04）
        #
        # 为什么放在**整条冠军链的最前面**（ablate 之前）：
        # 判定链是一长串 `return`（ablate → isa → paired → claim → promote →
        # deliver），插在 promote 分支里会被前面的 ablate/claim **永久短路**——
        # 实测：route_eval 门 return 在 2557、ablate 在 2522，我原来把门放在
        # 2724，一进真卡就被前面两道 return 挡掉，永远到不了。
        #
        # 语义上也该最先判：「端到端没测」意味着**这个冠军还不成立**，
        # 后续所有动作（归因/ISA/配对/审计/晋升）都建立在它之上，前提不成立
        # 就不该往下走。交接文档 A1 的判据是「PENDING_E2E 在该轮内归零」。
        #
        # 为什么不推裸 `run <tag>`：`run` 只重测微基准，`decide()` 仍返回
        # `ACCEPTED_NUMERICS` → 又被无条件降级成 PENDING_E2E，判定不变 → 死循环。
        #
        # **转正唯一入口是 `run ... --e2e <cmd>`**（loop.evaluate_e2e_gate）：
        #   rc=0 → ACCEPTED；rc≠0 → REJECTED_ACCURACY；不传 --e2e 绝不转正。
        # 命令来自卡的声明（`card.e2e_cmd()`：contract.yaml 的 `e2e:` 或
        # candidates.yaml 的 defaults.e2e）—— **引擎不编造端到端判据**，
        # 因为「端到端」逐卡语义不同，造一条通用命令等于造一个假门。
        #
        # 本卡没声明时给 fix（去声明），不给一条注定失败的命令。
        _dec = _decisions()
        if (_dec is not None and tag
                and _dec.is_pending_e2e(champ.get("decision"))):
            _cardio = _load("card")
            _e2e = ""
            try:
                if _cardio is not None and hasattr(_cardio, "e2e_cmd"):
                    _e2e = str(_cardio.e2e_cmd(card) or "").strip()
            except Exception:                             # noqa: BLE001
                _e2e = ""
            _tgt = deliver_target(card)
            _dv = deliverable_state(card)
            _args = ["run", _q(tag), "--report", _q(_tgt / "report.md")]
            if not _dv.get("bench_std"):
                _args += ["--deliver", _q(_tgt / "results" / "bench_std.json")]
            if _e2e:
                _args += ["--e2e", _q(_e2e)]
                return mk("deliver",
                          _head + "，但判定是 %s（**数对了、端到端未测**）—— "
                          "未转正不许进入归因/审计/晋升链。跑下面这条**带 --e2e 的**"
                          "交付命令：端到端门 rc=0 才转正为 ACCEPTED，"
                          "rc≠0 判 REJECTED_ACCURACY"
                          % champ.get("decision"),
                          _loop_cmd(card, *_args),
                          upstream=[_rel(cid, "runs/loop/*.jsonl")],
                          downstream=[_rel(cid, "results/bench_std.json"),
                                      _rel(cid, "report.md")],
                          tag=tag, pending_e2e=True, e2e_cmd=_e2e,
                          champion_decision=champ.get("decision"))
            # 没声明 e2e → 给 fix（声明它是**可执行动作**，不是散文要求）
            return mk("fix",
                      _head + "，判定是 %s，但**本卡没有声明端到端质量门命令** —— "
                      "没有可执行的裁决命令就没法转正（模型口述「端到端没问题」"
                      "不算证据），而 A2 的 promote 门会一直拒它。先声明这个门"
                      % champ.get("decision"),
                      "",
                      upstream=[_rel(cid, "contract.yaml")],
                      downstream=[_rel(cid, "contract.yaml")],
                      tag=tag, pending_e2e=True,
                      champion_decision=champ.get("decision"),
                      need=_need(
                          "contract.yaml 里的 `e2e:` 一行（端到端质量门命令）",
                          "没有它 PENDING_E2E 永远转不了正，promote 会一直拒绝"),
                      manual_steps=_manual(
                          "在 %s 里加一行（与 gates 同一份契约）："
                          % _rel(cid, "contract.yaml"),
                          "  e2e: python3 -I scripts/opcheck.py robustness --contract "
                          "\"$OPS_CARD/contract.yaml\" --variants <变体> --shape <档位>",
                          "执行约定：cwd=仓库根；环境变量 OPS_CARD / OPS_REPO_ROOT / "
                          "OPS_VARIANT 可用；rc=0 才算通过，超时按失败算",
                          "声明后重跑 next —— 会给 `run ... --e2e \"<命令>\"`；"
                          "跑完 PENDING_E2E 转成 ACCEPTED"))

        _ablate_blocked = []          # ★ 死锁1：methods 不足时记这里，不堵链

        # ⑥ ablate：有冠军但缺归因（runs/ablate 空/没有该冠军的记录）
        ab = ablate_state(card, tag)

        # B5（2026-12-03）：**冠军必须可运行**，否则 ablate 一定失败。
        # 真臂实测：冠军 impl-b(0.1755) 不在 `_common.VARIANTS`、源码没持久化
        # → `ablate --champion impl-b` 跑不了 → agent 从零重写。
        #
        # ★ 2026-12-03 二修：**不能挡住整条链**。
        # 原实现每次都推 implement，导致 isa/paired/claim/promote 永远不可达
        # （真卡实测：连 plan_next 都只返回 implement）。现在：
        #   · 冠军源码**存在但没注册** → 推 implement（一条命令就能修）
        #   · 冠军源码**根本找不到** → 记 blocked 但**继续往下走**
        #     （归因做不了，但交付/沉淀仍应能完成）
        if not ab["done"] and tag:
            _runnable_vs = implementable_variants(card)
            _src_found = any((Path(card) / "baselines" / ("%s.py" % tag)).is_file()
                             for _ in (0,))
            if _runnable_vs and tag not in _runnable_vs:
                _kl = _known_best_variant(card) or ""
                # ★ 源码不存在 → **不拦**，记 blocked 继续往下（否则整条链死）
                if not _src_found:
                    _ablate_blocked.append(
                        "冠军 %r 不可运行且源码不在 baselines/ —— 归因做不了，"
                        "但不阻断交付/沉淀" % tag)
                    # 不 return，继续往下判 isa/paired/claim/promote
                else:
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
                    + _route["reason"] + "。评估完把结论写进 candidates.yaml 的 "
                    "`route_eval` 再 next。",
                    _route["cmd"],
                    upstream=[_rel(cid, "roofline.json")],
                    downstream=[_rel(cid, "candidates.yaml")],
                    tag=tag, champion_ms=c_ms, route_eval=_route)

        if not ab["done"]:
            methods = [m for m in (cands.get("methods") or []) if isinstance(m, dict)]
            # ★ 死锁1 修复（2026-12-03）：**methods 缺失不堵死整条链**。
            # 原实现无条件 return ablate → 后面 isa/paired/promote/deliver/sediment
            # 全部不可达（16 个 candidates.yaml 里 0 个有 methods:，
            # op_bootstrap 也不生成 → 后半段永远走不到）。
            # 现在：methods 够 → 推 ablate；不够 → **记 blocked 但继续往下判**。
            # ★ 2026-12-04 修：**`ablate` 已跑过但 all_missing 时，不许再推 ablate**。
            #
            # 实测：冠军有、methods≥2，`ablate --champion <tag>` 跑通（rc=0）但
            # 返回 `status=all_missing, measurable_n=0`（没有 `<tag>-no-<method>`
            # 的实测记录）。而 next 见 `ab["done"]=False` 又推同一条 ablate 命令
            # → **死循环**：每次都能跑，每次都不产生归因。
            #
            # 正确动作是**先造消融件**：把 `<tag>-no-<method>` 实现成变体并跑一次，
            # 归因才有对照数据。所以 measurable_n==0 且有记录时，推 implement。
            if len(methods) >= 2:
                _ran_no_data = (int(ab.get("records") or 0) > 0
                                and int(ab.get("measurable_n") or 0) == 0)
                if _ran_no_data:
                    _ms = [str(m.get("id")) for m in methods if isinstance(m, dict)][:3]
                    # ★ 2026-12-05：**先查这些方法在冠军实现里有没有痕迹**。
                    # 模板生成的 methods（「合并各段的首尾访存」这类泛化描述）
                    # 在源码里搜不到 ⇒ 那个改动根本不存在 ⇒ 造不出「删掉它」的
                    # 消融件。这时候派 implement 是死任务（agent 会去编一个
                    # 不存在的改动）。改为明说「归因对象不成立」。
                    _hint = _methods_trace_hint(card, methods)
                    return mk("implement",
                              _head + "，`ablate` 已跑过但**没有任何一项测到**"
                              "（all_missing：账本里没有 `<冠军>-no-<方法>` 的记录）。"
                              "再跑一次 ablate 只会重复同一结论 —— 先造消融件："
                              "把 %s 各实现一个「删掉该改动」的变体并登记进 "
                              "_common.VARIANTS，跑完再 ablate 才有对照数据"
                              % "、".join("`%s-no-%s`" % (tag, m) for m in _ms)
                              + (("\n" + _hint) if _hint else ""),
                              "",
                              upstream=[_rel(cid, "runs/ablate/*.jsonl")],
                              downstream=[_rel(cid, "_common.py")],
                              tag=tag, champion_ms=c_ms, methods=len(methods),
                              ablate_status="all_missing",
                              manual_steps=_manual(
                                  "为 %s 各实现一个「删掉该改动」的变体"
                                  % "、".join("`%s`" % m for m in _ms),
                                  "登记进 `_common.py::VARIANTS` + `get_runner` 分支",
                                  "各跑一次 `loop.py run <冠军>-no-<方法>` 落账",
                                  "然后重跑 next —— ablate 会按这些记录算 attribution"))
                return mk("ablate",
                          _head + "，但还没有归因（%s）—— 消融回答「哪个改动真有效」"
                          % ab["reason"],
                          _loop_cmd(card, "ablate", "--champion", _q(tag), "--json"),
                          upstream=[_rel(cid, "runs/loop/*.jsonl")],
                          downstream=[_rel(cid, "runs/ablate/*.jsonl")],
                          tag=tag, champion_ms=c_ms, methods=len(methods))
            # ↓ methods 不足：不 return，继续走 isa/paired/...
            # fix-a-orphan: 这条**必须并入返回的 plan**（原来只赋值给局部变量、
            # 从不进 detail → agent 永远看不到「补 methods 就能做消融」）。
            _ablate_blocked.append(
                "candidates.yaml 的 methods: 段只有 %d 条（消融要 ≥2 条改动清单）。"
                "归因暂不可做，但**不阻断后续步骤**；补到 ≥2 条后 next 会回到 ablate"
                % len(methods))
            _doc["ablate_blocked_by"] = "；".join(_ablate_blocked)

        # ⑥ isa：声称了 low-level 优化（isa_expect）但 runs/isa/ 没有证据
        isa = isa_state(card, cand, champ)
        if isa["applicable"] and not isa["done"]:
            _isa_declared = ",".join(
                str(x) for x in (isa["declared"]
                                 if isinstance(isa["declared"], (list, tuple))
                                 else [isa["declared"]]))
            _isa_why = (_head + "，" + isa["reason"]
                        + " —— 反汇编确认改动的指令真的出现了（静态计数≠动态权重，"
                          "结论要贴 --kernel/--expect 的输出）")
            # 反汇编命令需要**两个外部输入**：产物路径与符号名。缺任何一个，
            # 命令里就只能留 `<kernel>.so` / `<symbol>` 占位符 —— 那不是能
            # 复制粘贴执行的命令（2026-12-03 cmd 契约审计）。改空 cmd + need：
            # 产物路径要等实现真的编译出来，符号名要看产物，都不是引擎能猜的。
            _isa_target = str((cand or {}).get("isa_target")
                              or champ.get("isa_target") or "")
            _isa_kernel = str((cand or {}).get("isa_kernel")
                              or champ.get("isa_kernel") or "")
            if not (_isa_target and _isa_kernel):
                return mk("isa", _isa_why, "",
                          upstream=[_rel(cid, "_common.py")],
                          downstream=[_rel(cid, "runs/isa/")],
                          blocked_by=["候选声明了 isa_expect，但没有 isa_target/"
                                      "isa_kernel —— 反汇编对象与符号没法自己补出来"],
                          tag=tag, declared=isa["declared"],
                          need=_need(
                              "反汇编对象路径（编译产物 .so / .co / .hip）",
                              "kernel 符号名（产物里被改动的那个函数）",
                              "写到：%s 里候选 %r 的 isa_target / isa_kernel 字段"
                              % (_rel(cid, "candidates.yaml"), tag)))
            # 死锁4 修复（2026-12-03）：cmd 必须落盘，否则 `isa_state` 永远
            # done=False → isa 死循环。`--out` 用**固定**路径而不是时间戳：
            #   · cmd 要「可复制粘贴执行」——同一状态每次必须给同一条命令
            #     （时间戳会让 plan_next 每次输出不同，测试无法断言）；
            #   · isa_probe.write_json 自己会 mkdir(parents=True)，这里**不要**
            #     提前建目录：`isa_state` 的判据是「runs/isa/ 里有证据」，提前
            #     建目录等于「问一次下一步」就把 isa 判成完成（伪完成）。
            _isa_out = Path(card) / "runs" / "isa" / "isa_check.json"
            return mk("isa", _isa_why,
                      # 实参顺序**必须**与格式串一一对应：
                      #   %s=isa_probe %s=target %s=kernel %s=declared %s=out
                      # 2026-12-03 实测：这里曾把 _isa_out 填进 --expect 的位置，
                      # ctor 出来是 `--expect <路径> --out v_mfma` —— 命令看似
                      # 完整、L2 `--help` 也过（argparse 只看值，不看语义），
                      # 但真跑会把输出路径当指令名、把指令名当输出文件。
                      #
                      # ★ 2026-12-04：`--tag` = 冠军记录的 tag（= 变体名）。
                      # 落盘物带 tag + counts，`escalation.load_isa_evidence`
                      # 才能把这份证据认领到候选；不带 tag 时它归到空 key，
                      # E5「SASS 未验证」会永远成立 —— 证据写了没人能认领。
                      "python3 -I %s %s --kernel %s --expect %s --tag %s "
                      "--out %s --json" % (
                          _q(_ISA_PROBE), _q(_isa_target), _q(_isa_kernel),
                          _q(_isa_declared), _q(tag), _q(_isa_out)),
                      upstream=[_rel(cid, "_common.py")],
                      downstream=[_rel(cid, "runs/isa/")],
                      tag=tag, declared=isa["declared"])

        # ⑦ paired：冠军差异在噪声内（记录 significant=false）→ 4 轮 AB/BA 复核
        if champ.get("significant") is False:
            ps = paired_state(card, tag)
            if not ps["done"]:
                control = str((cands.get("defaults") or {}).get("base") or "")
                # 配对命令的 `--control` 必须是对照组变体名。没有 defaults.base
                # 时只能留 `<基线>` 占位符 —— 不是可执行命令（2026-12-03 审计）。
                # 对照组只能由人从卡的设计里指定（选错会拿两个不同基线比）。
                # ★ 死锁 A 修复：control 与 candidate 同源（自比）也是同一类
                #   「命令必然失败」—— paired.py 会 rc=2。两者合并成一条出口。
                _p_prob, _p_need = paired_control_problem(card, cands, tag, control)
                if _p_prob:
                    return mk("paired",
                              _head + "，但这次差异在噪声内（significant=false）—— "
                              "单次测量不足以定冠军，先做 4 轮 AB/BA 配对确认；"
                              "**配对没有可用的对照组**（%s），命令没法自己补出来"
                              % _p_prob,
                              "",
                              upstream=[_rel(cid, "runs/loop/*.jsonl")],
                              downstream=[_rel(cid, "runs/paired/*.jsonl")],
                              blocked_by=["%s —— paired 的命令必然失败，"
                                          "不给保证失败的命令" % _p_prob],
                              tag=tag, control=None,
                              need=_p_need)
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
        #
        # ★ 死锁 C 的连带修复（2026-12-03）：**首轮冠军不许推 promote**。
        # C1 让 `ACCEPTED_VS_TASK_BASELINE` 在「没有当前最强」时可以当冠军；
        # 但 `loop.can_promote()` 的 ④' 按设计**拒绝**这类记录（base≠当前最强
        # 的胜利不许写回基线，防假胜利）。于是这里若照旧推 promote，
        # 命令必然 rc=1 —— 正是死锁 B 那条纪律要禁的 fail-guaranteed。
        #
        # 处理照 ablate 的既有做法（`ablate_blocked_by`）：**跳过 + 记账，不堵链**。
        # 语义上也自洽：晋升 = 「成为新的当前最强」，而首轮冠军的定义就是
        # 「还没有当前最强可比」—— 这类卡没有「晋升」这个动作，
        # deliver/sediment 仍然可达（sediment 会把这次实测蒸馏成 knowledge，
        # 下一轮才有真正的「当前最强」可比）。
        pr = promotion_state(card, tag)
        _skip_promote = bool(first_champ is not None
                             and champ is first_champ)
        if _skip_promote and not pr["done"]:
            _doc["promote_blocked_by"] = (
                "首轮冠军（%s）不进入晋升：晋升要求「赢过当前最强」，"
                "而这张卡还没有当前最强可比 —— `can_promote` 会拒绝，"
                "所以不给这条命令；沉淀（sediment）后下一轮才有真参照"
                % _decisions().WEAK_BASELINE_DECISION)
        if not pr["done"] and not _skip_promote:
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

        # ⑫ 都齐了
        #
        # ★ 死锁6 修复（2026-12-03）：**「再跑一遍 analyze」没有出口**。
        # 原实现无条件 `return mk("analyze", analyze_cmd(card))`，但 analyze 的
        # 判据是 roofline.json 的 layer 可用 —— derive 重跑后 layer 不变，
        # 于是「同一条命令 → 同一个 task_type」永远循环，后半段走完也出不去
        # （实测：链已齐 → analyze → 跑 derive rc=0 → 仍 analyze → 同一命令）。
        #
        # 判据改为**产物时间戳**（不新增状态文件，幂等）：
        #   · roofline.json 的 generated_at **早于**冠军记录 ts
        #       ⇒ 分析确实过期了，重新分析有意义 → 仍然推 analyze
        #   · 否则（分析已经覆盖了这一轮的最好记录）
        #       ⇒ 不再推 analyze；换方向（direction）才是真正的下一步
        #         —— 队列里已有候选就直接跑那条，由前面的分支接管。
        _need_reanalyze = True
        try:
            import datetime as _dt
            _rfl = json.loads((card / "roofline.json").read_text(encoding="utf-8"))
            _gen = _rfl.get("generated_at")
            _rec_ts = str(champ.get("ts") or "")
            if _gen and _rec_ts:
                def _parse_ts(_s):
                    _s = str(_s).strip().replace("Z", "+00:00")
                    try:
                        return _dt.datetime.fromisoformat(_s)
                    except ValueError:
                        return None
                _a, _b = _parse_ts(_gen), _parse_ts(_rec_ts)
                if _a is not None and _b is not None:
                    if _a.tzinfo is None and _b.tzinfo is not None:
                        _b = _b.replace(tzinfo=None)
                    elif _b.tzinfo is None and _a.tzinfo is not None:
                        _a = _a.replace(tzinfo=None)
                    # 分析时间 >= 冠军记录时间 ⇒ 已分析过这一轮
                    _need_reanalyze = _a < _b
        except (OSError, ValueError, TypeError):
            _need_reanalyze = True       # 时间戳读不出来：保守，按原行为推 analyze
        if _need_reanalyze:
            return mk("analyze",
                      _head + "，12 类产物链已齐 —— 分析产物比这次的冠军记录更旧，"
                      "重算 roofline 看还有没有没打的空间；有就继续，没有才 stop",
                      analyze_cmd(card),
                      upstream=[_rel(cid, "shapes.yaml")],
                      downstream=[_rel(cid, "roofline.json")],
                      tag=tag, all_done=True, reanalyze_reason="roofline 早于冠军记录")
        # 分析已覆盖本轮结果：链已齐，且没有新东西可分析 → 才考虑收工。
        # 不再给同一条 derive 命令（那是死循环）。也**不给 direction**：
        # 队列已空时 `explore --apply` 返回「没有候选可写」rc=1 且不改任何产物，
        # 下一轮仍是 direction —— 那只是把环从 analyze 挪到 direction，没解决。
        # `stop` 是契约里唯一允许给 `status` 的类，重复调用稳定（幂等）。
        #
        # ★ 2026-12-05：**「链齐」只是收工的必要条件，不是充分条件**。
        #   业主真实失败（op-moe-layer-l1 第 7 轮）：链齐 + 交付齐 + 已沉淀 →
        #   原实现在这里直接 stop，agent 照做收工；而 roofline 上
        #   achieved_tf/achievable_tf = 41.9%、目标 0.70 —— 它把 42% 当 100% 交了。
        #   现在先过性能目标门：未达标且未触顶 → 返回「继续优化 + 还差什么」。
        _pplan, _pwhy, _pev = _perf_gate_plan(
            _head + "，12 类产物链已齐、交付物齐",
            tag,
            upstream=[_rel(cid, "roofline.json"),
                      _rel(cid, "results/bench_std.json")],
            downstream=[_rel(cid, "candidates.yaml"), _rel(cid, "kernels/")],
            all_done=True, chain_complete=True)
        if _pplan is not None:
            return _pplan
        return mk("stop",
                  _head + "，12 类产物链已齐，且 roofline 已覆盖这一轮的冠军记录"
                  "（不重复跑 derive —— 同一命令跑完还是同一句；队列也空，"
                  "explore 无候选可写）—— 性能目标：%s —— "
                  "**这个臂能做的都做完了，收工**。"
                  "要继续就换题/换方向（新卡），不是在这里再跑一遍分析的命令"
                  % _pwhy,
                  _command("status", loop=_LOOP_PY, card=card),
                  upstream=[_rel(cid, "roofline.json")],
                  downstream=[],
                  tag=tag, all_done=True, chain_complete=True,
                  perf_targets=_pdump(_pev))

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
                    control = str((cands.get("defaults") or {}).get("base") or "")
                    # ★ 死锁 A：自比（control == candidate 解析到同一变体）与
                    #   「没有 defaults.base」是同一类「命令必然失败」，合并判定。
                    _p_prob, _p_need = paired_control_problem(card, cands, tag, control)
                    if _p_prob:
                        return mk("paired",
                                  "记录里最好的一条 %r（%.4f ms，%s）差异在噪声内 —— "
                                  "先做 4 轮 AB/BA 配对确认；**配对没有可用的对照组**"
                                  "（%s），命令没法自己补出来"
                                  % (tag, float(best.get("cand_ms")),
                                     best.get("decision"), _p_prob),
                                  "",
                                  upstream=[_rel(cid, "runs/loop/*.jsonl")],
                                  downstream=[_rel(cid, "runs/paired/*.jsonl")],
                                  blocked_by=["%s —— paired 的命令必然失败，"
                                              "不给保证失败的命令" % _p_prob],
                                  tag=tag, control=None,
                                  need=_p_need)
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

    # ═══════════════════════════════════════════════════════ 收尾三分支（业主判据）
    #
    # ★ 2026-12-04 重写：原实现是 `_fresh`/`_has_value`/`_no_chain` 三个复合布尔
    # 叠起来（为了让 21 个测试过），条件互相掩盖、读不出业务语义。
    # 业主给出清晰三分支：
    #
    #   _queue_empty = not (pending or proposed)
    #   _has_run     = bool(recs) or deliverable_state(card)["done"]
    #
    #   队列空 + 无冠军时：
    #     ① 什么都没跑过        → direction（新卡该定方向，主路径）
    #     ② 跑过但没沉淀        → sediment
    #     ③ 跑过也沉淀了        → stop
    #
    # 「跑过」的判据只用**记录或交付物**（不看我之前加的 runs/ 目录存在性 ——
    # 那会把「刚建好卡、runs/ 空目录在」也当成跑过）。
    _queue_empty = not (pending or proposed)
    # 「跑过」= 有记录 / 有交付物 / **有 runs/ 目录**（分析产物也算跑过）
    # 只用前两个会把「跑过 analyze/ablate 但没跑 run」误判成新卡。
    _has_run = (bool(recs)
                or bool(deliverable_state(card).get("done"))
                or (Path(str(card)) / "runs").is_dir())

    # ★ 2026-12-04 修正：**去掉 `champ is None` 前置**。
    #
    # 实测 sediment/stop 用例：recs=208、champion=impl-b（有冠军），
    # 但队列空 → 本该收尾，却因 `champ is None` 不成立而掉到 implement。
    # 「有没有冠军」只影响**先交付再收尾**（冠军在就有交付物要保），
    # 不该是收尾的前置条件。
    if _queue_empty and not premise_rejected:
        # 有冠军时：**知识沉淀优先于补交付**。
        #
        # 依据：交付物缺是「次数问题」（再跑一次 run 就有），
        # 知识沉淀是「记忆问题」（不沉淀就永远丢）。
        # 队列空/预算紧时先保住记忆更重要；沉淀命令只读 runs/loop 记录，
        # 不依赖 bench_std（实测 deliverable_state 与 distill 无依赖）。
        # 所以：知识没沉淀 → sediment（无论交付齐不齐）；
        #       知识已沉淀才考虑补交付。
        if champ is not None and knowledge_best(know):
            _tpC = str(champ.get("tag") or "")
            _dvC = deliverable_state(card)
            if not _dvC.get("bench_std") or not _dvC.get("report"):
                _tgtC = deliver_target(card)
                _missC = [x for x, v in
                          (("results/bench_std.json", _dvC.get("bench_std")),
                           ("report.md", _dvC.get("report"))) if v is None]
                _argsC = ["run", _q(_tpC), "--report", _q(_tgtC / "report.md")]
                if _dvC.get("bench_std") is None:
                    _argsC += ["--deliver", _q(_tgtC / "results" / "bench_std.json")]
                return mk("deliver",
                          "队列空但冠军 %r 的交付物缺 %s —— 先补交付再收尾"
                          % (_tpC, "、".join(_missC)),
                          _loop_cmd(card, *_argsC),
                          upstream=[_rel(cid, "runs/loop/*.jsonl")],
                          downstream=[_rel(cid, "results/bench_std.json"),
                                      _rel(cid, "report.md")],
                          tag=_tpC, missing=_missC)
        if not _has_run:
            # ① 新卡：交给下面的 ③b direction（不在这里 return，
            #    让 direction 分支统一处理 cmd/need/blocked_by）
            pass
        elif not knowledge_best(know) and _has_run:
            # ② 跑过但没沉淀 → sediment
            return mk("sediment",
                      "队列空（待做 0 / 拟做 0）且没有冠军，但**还没有知识沉淀** —— "
                      "把已跑出来的成果先落到 knowledge/best_known.json，"
                      "否则下一轮/下一臂看不到这张卡的历史最好成绩",
                      "python3 -I %s --card %s" % (_q(_DISTILL), _q(card)),
                      upstream=[_rel(cid, "runs/loop/*.jsonl")],
                      downstream=[_rel(cid, "knowledge/best_known.json")],
                      n_records=len(recs))
        else:
            # ③ 跑过也沉淀了 → stop
            _leftTxt = ""
            try:
                _dlT = float(_os.environ.get("OPBENCH_DEADLINE_TS") or 0)
                if _dlT > 0:
                    _leftTxt = "；预算剩 %ds" % int(max(0.0, _dlT - _t2.time()))
            except (TypeError, ValueError):
                pass
            # ★ 2026-12-05：有冠军时同样是「收工」，同样要过性能目标门。
            #   没有冠军（champ is None）不改：那种状态没有"性能已达标"可言，
            #   卡在缺数据上（且可达性用例 行6/行7 依赖这条出口）。
            _pwhy2, _pev2 = "", {}
            if champ is not None:
                _pplan2, _pwhy2, _pev2 = _perf_gate_plan(
                    "队列空（待做 0 / 拟做 0）+ 冠军 %r" % str(champ.get("tag") or ""),
                    str(champ.get("tag") or ""),
                    upstream=[_rel(cid, "roofline.json"),
                              _rel(cid, "results/bench_std.json")],
                    downstream=[_rel(cid, "candidates.yaml")])
                if _pplan2 is not None:
                    return _pplan2
            return mk("stop",
                      "队列空（待做 0 / 拟做 0）且没有可 claim 的冠军 —— 收工："
                      "没有可跑的候选，引擎不为填满预算制造低价值方向"
                      + (("；性能目标：%s" % _pwhy2) if _pwhy2 else "") + _leftTxt,
                      _command("status", loop=_LOOP_PY, card=card),
                      upstream=[_rel(cid, "candidates.yaml")], downstream=[],
                      n_records=len(recs),
                      self_checks=["review 已跑的记录与负结论（refuted 段），"
                                   "把可复用的写进 knowledge；"
                                   "要开新方向就自己往 candidates.yaml 加候选"])

    # ================================================================ ⑫ 回到方向
    # 队列空、没有冠军、也没有可 claim 的记录 → 回方向层重新出题。
    # ★ 死锁 B：explore 自己也可能出不了题（缺档位/缺变体/缺地板来源）——
    #   那种情况不给命令，改由 need 说明缺什么（不给保证失败的命令）。
    # ★ 死锁 C3：账本里有弱基线记录却当不了首轮冠军时，`_champ_blocked` 非空，
    #   必须把它作为 blocked_by 显式说出来 —— 否则 agent 会以为「链走完了」。
    _kn = _knowledge_note(card, know, calib)
    _dir = direction_plan(card, cid, variants)
    return mk("direction",
              "队列空（待做 0 / 拟做 0）且没有可 claim 的冠军 —— 回到方向层重新出题："
              "看 roofline 还有没有没打的方向（生成的是拟做，还要你实现）"
              + ((" " + _kn) if _kn else "") + _dir["why_suffix"],
              _dir["cmd"],
              upstream=[_rel(cid, "roofline.json")],
              downstream=[_rel(cid, "candidates.yaml")],
              blocked_by=_dir["blocked_by"] + _champ_blocked,
              need=_dir["need"] + (need_current_best(card) if _champ_blocked else []))
    raise AssertionError("_plan_next_steps: 守卫链没有出口（不应到达）")  # pragma: no cover


def _plan_next_impl(card_dir, limit: int = MAX_LISTED) -> dict:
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
    ctx = _PlanCtx(card_dir, limit)
    for _fn, _phase in _PLAN_STEPS:
        _plan = _fn(ctx) if _phase is None else _fn(ctx, _phase)
        if _plan is not None:
            return _plan
    return _plan_next_steps(ctx)

def _remeasure_actions(card, recs) -> list:
    """账本里**可疑 INCONCLUSIVE** → `{"kind":"remeasure"...}` 动作（最多 3 条）。

    只看每个 tag 的**最后一条**记录：最后一条仍是 `INCONCLUSIVE` 且 |Δ|≥1% →
    说明它还没被重测干净；若之后已有 ACCEPTED/REJECTED 结论，就不再要求。
    """
    last = {}
    for r in recs or []:
        if not isinstance(r, dict):
            continue
        tag = str(r.get("tag") or "").strip()
        if not tag:
            continue
        last[tag] = r
    out = []
    for tag, r in last.items():
        if str(r.get("decision") or "") != "INCONCLUSIVE":
            continue
        try:
            delta = float(r.get("delta_pct"))
        except (TypeError, ValueError):
            continue
        if abs(delta) < 1.0:
            continue
        iters = r.get("iters")
        try:
            rounds = int(iters) * 2 if iters else 100
        except (TypeError, ValueError):
            rounds = 100
        out.append({"kind": "remeasure", "tag": tag, "rounds": rounds,
                    "why": ("实测 Δ%+.2f%%（|Δ|≥1%%）但判 INCONCLUSIVE："
                            "噪声内可疑收益，必须加采样重测后再下结论"
                            % delta)})
    out.sort(key=lambda a: 0)
    return out[:3]


def _attach_required_actions(card, plan: dict) -> dict:
    """给 plan 的 `detail` 补 `required_actions` —— **本轮必做的动作清单**。

    ## 为什么（真臂 attempt-11 实测，2026-12-05）

    引擎当时已经把方向写进 `reason` 文案：「强制换语言 …」「候选 p2-occupancy
    已登记但变体不可用 → 实现它」「这个赢只相对于题目基线，先换 base 重测」。
    但那是**散文** —— agent 无视后照样用 `--allow-short` 收工。
    方向要能被 Stop 钩子逐条对账，就必须机器可读；否则「给方向」在流程上
    等于没做。

    只在 `perf_targets.verdict == "short"` 时填充（达标/触顶/不可判定都不需要
    额外「必做」）。动作种类：
      · implement —— 路由层已选定的候选，先实现/测掉；
      · language  —— 语言门要求换实现语言（Triton 在该层已到结构性天花板）；
      · evidence  —— 瓶颈归因证据缺失（PMC / kernel_trace 没采过）；
      · remeasure —— 可疑 INCONCLUSIVE（|Δ|≥1%）：加采样重测，不许当结论；\n      · perf      —— 性能目标的缺口说明（永远最后一条，给 Stop 钩子写 reason）。
    """
    plan = dict(plan)
    det = dict(plan.get("detail") or {})
    ev = {}
    try:
        ev = perf_targets_state(card) or {}
    except Exception:                                    # noqa: BLE001
        ev = {}
    acts = []
    if str(ev.get("verdict") or "") == "short":
        tag = str(det.get("tag") or "").strip()
        if plan.get("task_type") in ("implement", "ab_test") and tag:
            acts.append({"kind": "implement", "tag": tag,
                         "why": "性能未达标：先把这条路由层候选做出来并测掉"})
        _esc = None
        try:
            _esc = _load("escalation")
        except Exception:                                # noqa: BLE001
            _esc = None
        _lang = ""
        if _esc is not None:
            try:
                _lang, _lwhy = _esc.required_language(card)
            except Exception:                            # noqa: BLE001
                _lang, _lwhy = "", ""
            if _lang and _lang != "triton":
                acts.append({"kind": "language", "to": _lang,
                             "why": _lwhy or "Triton 在该层已到结构性天花板"})
        _has_isa = True
        if _esc is not None:
            try:
                _has_isa = bool(_esc.load_isa_evidence(card))
            except Exception:                            # noqa: BLE001
                _has_isa = True
        if not _has_isa:
            acts.append({"kind": "evidence",
                         "tools": ["kernel_trace", "pmc_counters"],
                         "why": "瓶颈归因证据缺失：性能未达标前至少采一次"})
        # 结构杠杆：已经贴住**当前结构上限**，再调参没有意义 → 方向是换结构。
        #
        # 真臂 attempt-12 实测：agent 自己算出「achieved 89.67 TF vs 结构上限
        # 90 TF」，然后停在冠军交付上。它其实想对了（当前 grid 已满），但引擎
        # 从来没把「这一步的杠杆是结构（grid/驻留/语言），不是参数」说清楚 ——
        # 只能靠 agent 自己推。这里把它变成一条明确方向。
        _ceil = ev.get("ceiling_tf")
        _ach = ev.get("achieved_tf")
        if (isinstance(_ceil, (int, float)) and isinstance(_ach, (int, float))
                and _ceil > 0 and _ach >= 0.95 * _ceil):
            # PMC 当前实测：roofline.ceiling.upgrade_path 是 derive 时写死的文本，
            # 可能落后于后来的 PMC 复测（2026-12-05：residency_by_vgpr 1→4），
            # 所以把当前 PMC 值附在方向里，避免 agent 照 stale 文本做。
            _pmc = ev.get("pmc") or {}
            _pmc_txt = ""
            if _pmc.get("residency_by_vgpr") is not None:
                _pmc_txt = ("（PMC 当前实测：arch_vgpr=%s、residency_by_vgpr=%s、"
                            "likely_limiter=%s —— 以 PMC 为准；roofline 文本可能 stale）"
                            % (_pmc.get("arch_vgpr"), _pmc.get("residency_by_vgpr"),
                               _pmc.get("likely_limiter") or "?"))
            acts.append({
                "kind": "structure",
                "why": ("当前实现已达**当前结构上限**（achieved %.1f / ceiling %.1f TF）。"
                        "再调参与换参数档位无效 —— 要再升必须**换结构**：%s%s"
                        % (_ach, _ceil,
                           ev.get("upgrade_path") or "抬 grid/驻留（提高 CTA/CU 驻留），或换实现语言",
                           _pmc_txt)),
                "upgrade_path": str(ev.get("upgrade_path") or ""),
                "pmc": _pmc,
            })
        try:
            _recs = read_records(Path(str(card)))
        except Exception:                                # noqa: BLE001
            _recs = []
        acts.extend(_remeasure_actions(card, _recs))
        acts.append({"kind": "perf", "why": str(ev.get("note") or "")})
        det["perf_target"] = {k: ev.get(k) for k in
                              ("verdict", "short", "unknown", "note")}
    det["required_actions"] = acts
    plan["detail"] = det
    return plan


def plan_next(card_dir, limit: int = MAX_LISTED) -> dict:
    """公开入口：12 类判定（实现见 `_plan_next_impl`）+ 结构化「本轮必做动作」。

    比原实现只多两个 detail 字段（**不改 task_type/cmd 等对外契约**）：
      · `detail.required_actions` —— Stop 钩子对账用的机器清单；
      · `detail.perf_target`      —— 性能目标快照（仅 short 时给）。
    """
    return _attach_required_actions(card_dir, _plan_next_impl(card_dir, limit))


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
        # ★ 2026-12-04：`action` 为空时**不许**兜底成字符串 "None"。
        # 老实现 `str(act)` 会把缺失的 action 伪装成「下一步：None（None）」——
        # 看着有值，其实是把空字段吞了（自检就报不出来）。
        # 这里保持空，交给 `_empty_critical` 报。
        label = (_LABELS.get(_tt) or _LABELS.get(str(act))
                 or (str(act) if act else ""))
    label = _fill(label) if isinstance(label, str) else (str(act) if act else "")
    d = plan.get("detail") or {}
    also = d.get("also")
    spec = {k: v for k, v in (d.get("spec") or {}).items() if v}
    spec_body = "\n".join(
        _fill(frags["spec_item"], key="%-12s" % (k,), value=str(v)[:160])
        for k, v in spec.items())
    # `cmd` 为空 = 这一步没有可复制粘贴的命令（写代码/补题面/填 YAML）。
    # 此时「照做（复制粘贴即可）：」这段**必须整段消失** —— 否则模板会把
    # 「空命令 + 一段 nothing」渲染成"照做就行"，agent 会去执行空白。
    # 缺的东西按「谁能补」分两段：need（我拿不到）/ manual_steps（要你动手）。
    _cmd = str(plan.get("cmd") or "").strip()
    _need_items = d.get("need")
    _need_items = ([_need_items] if isinstance(_need_items, str)
                   else list(_need_items or []))
    _man_items = d.get("manual_steps")
    _man_items = ([_man_items] if isinstance(_man_items, str)
                  else list(_man_items or []))
    ctx = dict(
        label=label,
        action=("" if act is None else act),
        reason=plan.get("reason", ""),
        cmd=plan.get("cmd", ""),
        cmd_block=("\n\n" + _fill(frags["cmd_block"], cmd=_cmd)) if _cmd else "",
        need=_block(frags, "need", "bullet_item", _need_items),
        manual_steps=_block(frags, "manual_steps", "bullet_item", _man_items),
        # ★ 2026-12-03：本步该用的工具。真臂实测 agent 36 次工具调用里 0 次用引擎工具
        #（它想逐 kernel 分解时自己写了 /tmp/probe.py），而我们有 kernel_trace。
        # 根因：`next` 是主要决策入口，但那里完全不提 toolbox。
        # `plan["card"]` 是 plan_next 从参数据实的卡路径（base dict 里有）——
        # 用它把「工具怎么跑」渲染成绝对路径的完整命令。
        tools_hint=_tools_hint(plan.get("task_type"), plan.get("card")),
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
    # ★ 2026-12-04：**关键字段不可为空**。空值 = 引擎 bug，不是「没有内容」。
    #
    # 实测（业主案例）：代码填 `ctx["reason"]`，模板写 `{{why}}` →
    #   `为什么：` 后面是空的，exit 0、无 stderr。agent 读到一行空白的
    #   「下一步」照样会行动 —— 静默失败比报错更贵。
    #
    # 只有 `label` / `action` / `reason` 三个是**每步都必须有**的：
    #   · label/action 来自 `_LABELS` 兜底与 `mk()`，缺了说明判定器漏了字段；
    #   · reason 是「为什么是这一步」的唯一载体，空 = 判了却没解释。
    # `need`/`manual_steps`/`problems`/`self_checks`/`produces`/`on_failure`
    # 等**本来就允许为空**（没有就整段消失），绝不在这里一刀切。
    _miss = _empty_critical(ctx)
    # 模板占位符在 ctx 里**根本没有对应键** → 渲染成空白（案例 1 的真根因）。
    # 只查「主片段里引用、但 ctx 没提供的键」；可选段落的值本来就是空串，
    # 它们**有键**，所以不会误报。
    _orphan = _orphan_placeholders(frags["main"], ctx)
    if _miss or _orphan:
        _tell(plan, _miss, _orphan)
    # 显式标出，不静默：把空值渲染成可被 grep 的哨兵，而不是空白。
    for _k in _miss:
        ctx[_k] = ctx[_k] or "%s（未提供 —— 引擎 bug：判定器没填这个字段）" % _k
    return _fill(frags["main"], **ctx)


#: **必须非空**的渲染字段。超出这三个就会误伤（可选段落本来就允许空）。
_MUST_NONEMPTY = ("label", "action", "reason")


def _empty_critical(ctx: dict) -> list:
    """渲染上下文里**必须有值却没有**的关键字段（已去重保序）。"""
    out = []
    for k in _MUST_NONEMPTY:
        v = ctx.get(k)
        if v is None or (isinstance(v, str) and not v.strip()):
            out.append(k)
    return out


def _orphan_placeholders(tpl: str, ctx: dict) -> list:
    """模板里出现、但 ctx 没有对应键的 `{{key}}`（去重保序）。

    这是案例 1 的**直接**根因：代码填 `ctx["reason"]`、模板写 `{{why}}`，
    `_fill` 对缺键返回空串 —— 于是「为什么：」后面什么都没有，还 exit 0。
    """
    out = []
    for m in _PLACEHOLDER_RE.finditer(tpl):
        k = m.group(1)
        if k not in ctx and k not in out:
            out.append(k)
    return out


def _tell(plan: dict, missing: list, orphan: list = ()) -> None:
    """把渲染自检的发现报到 stderr。不抛 —— `next` 仍要给出可读文本，
    但**不再静默**：说清是「值空」还是「模板键在 ctx 里不存在」。"""
    _tt = plan.get("task_type") or plan.get("action") or "?"
    parts = []
    if missing:
        parts.append("空的关键字段 %s" % ", ".join(missing))
    if orphan:
        parts.append("模板占位符 %s 在 ctx 里没有键（会渲染成空白）"
                     % ", ".join("{{%s}}" % k for k in orphan))
    sys.stderr.write(
        "[nextstep] 渲染自检失败（task_type=%s）：%s —— 这是引擎 bug，"
        "不是「没有内容」。\n" % (_tt, "；".join(parts)))
    sys.stderr.flush()
