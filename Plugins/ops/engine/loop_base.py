#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""loop 的 base 可信性层（P3.3 的 L4 层）。

knowledge/best_known 读取、base 来源身份、降级判定、方向证伪回写、
base 写回（promote_base）。**纯搬运**，函数体未改。"""

import json
import os
import re
import subprocess
import sys
import traceback
import tempfile
import time
from pathlib import Path

# ---- P3.3：兄弟模块加载（复用 engine/_loader.py 的唯一实现）----
_ENGINE_DIR = Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    # `python3 -I` 下脚本目录不进 sys.path（同 deliverable.py / yaml_edit.py）
    sys.path.insert(0, str(_ENGINE_DIR))
from _loader import sibling as _loader_sibling  # noqa: E402


def _sibling(name):
    """加载 engine/ 下的兄弟模块；**文件不存在时返回 None**。

    与 loop.py::_engine 同一语义、同一个 sys.modules key（`_ops_engine_<name>`）；
    真正的加载实现只有 `engine/_loader.py::sibling` 一份。
    """
    if not (_ENGINE_DIR / (name + ".py")).is_file():
        return None
    return _loader_sibling(name)


_OUTPUT = _sibling("loop_output")
_LEDGER = _sibling("loop_ledger")
_GATES = _sibling("loop_gates")
_POLICY = _sibling("purpose_policy")   # P4-B：purpose 豁免的唯一判据源
_engine = _sibling  # loop.py::_engine 的同实现（按路径加载）

# ---- 跨模块名字（纯搬运：定义仍在原模块，这里只做名字引用）----
WARN = _OUTPUT.WARN
_CARD = _OUTPUT._CARD
_c = _OUTPUT._c
_write_candidates = _OUTPUT._write_candidates
artifact_dir = _OUTPUT.artifact_dir
db_dir = _OUTPUT.db_dir
load_candidates = _OUTPUT.load_candidates
_baseline_name = _LEDGER._baseline_name
BOUND_ACTIONS = _GATES.BOUND_ACTIONS
_bound_map = _GATES._bound_map
claim_gate = _GATES.claim_gate




def promote_base(card, best_tag, best_ms, rec, to_card=False, allow_worse=False):
    """把本轮最好的可接受实现晋升为下一轮基线。**必须 claim PASS**（P1）。

    `to_card=True`（`loop.py run --promote-to-card`）时**同时回写用户文件**：
      - `candidates.yaml` 的 `defaults.base`（以及 bench_args 里的 --base）；
      - `variants.yaml` 里补 `role: competitor`（没有该变体就追加一条）。
    这样「发现更快的实现 → 它成为新基线」不再只活在 `.artifacts/.../base.json`
    这个运行态里（换会话就丢）。默认关闭：改用户文件要显式开关。
    """
    if not best_tag:
        return
    # ---- P4-B：豁免 purpose 一律不晋升 ----
    #
    # `purpose=ablation/calibration` 的记录只允许跳过语言/层级门执行，
    # **不参与 claim/promote、不写 best/冠军**。这里不只靠 claim_gate 的
    # `purpose_exempt`（那是第二道），在晋升入口先硬拒一次：
    # 真臂 attempt-64 就是把 ACCEPTED 挂到 ablation 候选上让引擎自己晋升的。
    # 判据以账本记录上落盘的 purpose 为准（loop_ledger.append_record 强制写），
    # 记录缺字段时回落查候选（best_tag 可能是变体名）。
    _purpose = ""
    if _POLICY is not None:
        _purpose = _POLICY.purpose_of(rec) if isinstance(rec, dict) else ""
        if _purpose in _POLICY.EXEMPT_PURPOSES:
            print(_c("不晋升 %s：%s" % (best_tag,
                                      _POLICY.claim_block_reason(rec)), WARN))
            return
        try:
            _cand = _POLICY.candidate_by_tag(load_candidates(card), best_tag)
        except Exception:                                # noqa: BLE001
            _cand = None
        if _cand is not None and _POLICY.is_exempt_purpose(_cand):
            print(_c("不晋升 %s：%s" % (best_tag,
                                      _POLICY.claim_block_reason(_cand)), WARN))
            return
    if os.environ.get("OPS_NO_PROMOTE") == "1":
        print(_c("不晋升 %s：本轮没有 agent 改动（OPS_NO_PROMOTE=1）" % best_tag, WARN))
        return
    ok, reasons = claim_gate(rec)
    if not ok:
        print(_c("不晋升 %s：claim 未通过（%s）—— 先把这几项补齐再晋升"
                 % (best_tag, ", ".join(reasons)), WARN))
        return
    # 只晋升「不慢于当前基线」的（除非显式允许）：把更慢的实现设成基线会让
    # 下一轮拿弱参照当分母，链条越跑越松。
    _cur = None
    try:
        _p = db_dir(card) / "base.json"
        if _p.is_file():
            _cur = json.loads(_p.read_text(encoding="utf-8")).get("base")
    except Exception:                                  # noqa: BLE001
        _cur = None
    _card_base = None
    try:
        _d = load_candidates(card).get("defaults") or {}
        _card_base = _d.get("base")
    except Exception:                                  # noqa: BLE001
        _card_base = None
    if (not allow_worse) and _cur and best_tag == _cur:
        return
    pp = db_dir(card) / "base.json"
    pp.parent.mkdir(parents=True, exist_ok=True)
    pp.write_text(json.dumps({
        "base": best_tag, "ms": best_ms,
        "source_tag": best_tag,
        "evidence_kind": rec.get("evidence_kind"),
        "prev": _cur or _card_base,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, ensure_ascii=False), encoding="utf-8")
    print("基线晋升：下一轮以 %s 为参照（%s；claim PASS）" % (best_tag, pp))
    if to_card:
        _write_back_base(card, best_tag, trace=rec)



def _write_back_base(card, tag, trace=None):
    """把晋升结果写回卡片（保守：只改 base 那一行 + 补 role，不动别的）。

    为什么用文本改而不是 yaml.load/dump：卡片里有大量注释与顺序，
    dump 一次会全部丢掉（实测过）。这里只做两处**定点替换**。
    """
    import re as _re
    card = Path(card)
    cands = card / "candidates.yaml"
    changed = []
    if cands.is_file():
        s = cands.read_text(encoding="utf-8")
        s2 = _re.sub(r"(?m)^  base: .*$", "  base: %s" % tag, s, count=1)
        # bench_args 里的 --base 值
        s2 = _re.sub(r"(?m)(- '--base'\n\s*- )'[^']*'", r"\1'%s'" % tag, s2, count=1)
        if s2 != s:
            cands.write_text(s2, encoding="utf-8")
            changed.append("candidates.yaml:defaults.base")
    variants = card / "variants.yaml"
    if variants.is_file():
        v = variants.read_text(encoding="utf-8")
        if re.search(r"(?m)^- name: %s$" % _re.escape(tag), v):
            # 已有条目：只补 role（若缺）
            i = v.index("- name: %s" % tag)
            j = v.find("\n- name:", i)
            blk = v[i:j if j != -1 else len(v)]
            if "role:" not in blk:
                new_blk = blk.rstrip("\n") + "\n  role: competitor\n"
                v = v[:i] + new_blk + v[j if j != -1 else len(v):]
                variants.write_text(v, encoding="utf-8")
                changed.append("variants.yaml:role")
        else:
            v = v.rstrip("\n") + (
                "\n\n- name: %s\n  role: competitor\n"
                "  source: \"基线晋升：%s 在 claim PASS 的测量里最快\"\n"
                "  status: baseline\n  mutates_inputs: false\n"
                % (tag, tag))
            variants.write_text(v, encoding="utf-8")
            changed.append("variants.yaml:new-entry")
    if changed:
        print("基线回写卡片：%s（%s）" % (tag, ", ".join(changed)))
    else:
        print(_c("基线回写卡片：没有可改的位置（%s）" % tag, WARN))



_V2C = {}



# ---------------------------------------------------------------- base 可信性
#: `loop.py run` 的 base 来源。它决定一条记录里的 `ACCEPTED_*` 能不能当真的胜利：
#: 只有 base = 卡的当前最强（knowledge/best_known.json）时，ACCEPTED 才是
#: 「打赢了当前最强」；否则只是「打赢了题目基线」。
BASE_PROVENANCE_BEST = "best-known"

BASE_PROVENANCE_OVERRIDE = "agent-override"

BASE_PROVENANCE_PROMOTED = "promoted-base"

BASE_PROVENANCE_TASK = "task-baseline"

BASE_PROVENANCE_NONE = "no-best-known"


#: 只赢了题目基线时使用的判定名（**不是 ACCEPTED**：读的人不能误解成打赢最强）。
DECISION_VS_TASK_BASELINE = "ACCEPTED_VS_TASK_BASELINE"



class BaseContractError(ValueError):
    """base 无法按契约确定（shape 精确匹配失败等）—— fail-closed，不跑实验。"""



def _read_best_known(card):
    """读 `<卡>/knowledge/best_known.json`；读不到 / 格式不认识 → `{}`（不抛）。

    单一真源是 `engine/nextstep.py::read_knowledge`（它定义了 schema=1 与「知识
    不是证据」的边界）；这里优先复用它，只在 nextstep 缺失（单文件部署）时就地
    读 JSON，校验口径保持一致。**knowledge 只用来定 base/判「是不是最强」，绝不
    进本轮 calib** —— 这不是证据，是卡作者的历史最好成绩。
    """
    card = Path(str(card))
    try:
        ns = _engine("nextstep")
        if ns is not None and hasattr(ns, "read_knowledge"):
            know = ns.read_knowledge(card)
            if isinstance(know, dict):
                return know
    except Exception:                                    # noqa: BLE001
        pass
    p = card / "knowledge" / "best_known.json"
    try:
        if not p.is_file():
            return {}
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(d, dict) or d.get("schema") != 1:
        return {}
    if not isinstance(d.get("best"), dict):
        d["best"] = {}
    return d



def _known_bests(know):
    """knowledge → `{shape: {variant, ms, iters, impl_sha256}}`。

    **只收有 variant 且有数值 ms 的档**：`ms: null`（未测）不猜，直接不入表；
    `iters`/`impl_sha256` 原样带出用于追溯，缺失就是 None，不假装有。
    """
    out = {}
    for shape, e in ((know or {}).get("best") or {}).items():
        if not isinstance(e, dict):
            continue
        ms = e.get("ms")
        variant = e.get("variant")
        if isinstance(ms, bool) or not isinstance(ms, (int, float)):
            continue
        if not isinstance(variant, str) or not variant.strip():
            continue
        out[str(shape)] = {"variant": variant.strip(), "ms": float(ms),
                           "iters": e.get("iters"),
                           "impl_sha256": e.get("impl_sha256")}
    return out



def _target_shapes(defaults):
    """本轮 A/B 实际要测的形状档，**从卡声明的 bench_args 读**（不猜）。

    ab.py 的调用形态是 `--shapes a,b`（一档一个 run）或 `--shape a`；两者都没有
    就返回 `[]` —— 此时没法按 shape 精确匹配 knowledge，调用方按「无已知最强」处理。
    """
    ba = [str(x) for x in ((defaults or {}).get("bench_args") or [])]
    shapes, single = [], None
    for i, tok in enumerate(ba):
        if i + 1 >= len(ba):
            break
        if tok == "--shape":
            single = ba[i + 1]
        elif tok == "--shapes":
            shapes = [s.strip() for s in ba[i + 1].split(",") if s.strip()]
    return shapes or ([single] if single else [])



def _task_target_card_warning(card) -> str:
    """**跑错卡**提醒：与 `cwd/tasks/*/task.md` 里写的目标卡不一致时返回警告文案。

    真臂 attempt-14 实测：题面指向 `op-moe-layer-l1`，agent 挑中了同前缀的
    `op-moe-layer-l1-opt-nofeed`（对照卡），在它上面改候选/写实现/跑实验 ——
    跑 25 分钟也不会是本题成绩。引擎不知道「题面」，只能从 cwd 下的题面输入
    （`tasks/<task>/task.md`，由 harness 拷进来）读目标卡；读不到就**不提醒**。
    """
    import glob as _glob
    try:
        hits = []
        for p in _glob.glob(str(Path.cwd() / "tasks" / "*" / "task.md")):
            txt = Path(p).read_text(encoding="utf-8", errors="replace")
            m = re.search(r"Plugins/ops/skills/(op-[A-Za-z0-9._-]+)", txt)
            if m:
                hits.append(m.group(1))
        if not hits:
            return ""
        target = hits[0]
        if str(Path(str(card)).name) == target:
            return ""
        return ("⚠ 跑错卡：题面指定的目标卡是 `Plugins/ops/skills/%s`，"
                "你现在在 `%s` 上工作 —— 在对照卡上的实验不算本题成绩。"
                "请改用 `-C skill/Plugins/ops/skills/%s`。"
                % (target, Path(str(card)).name, target))
    except Exception:                                    # noqa: BLE001
        return ""



def _known_variant_tags(card) -> set:
    """卡的已注册变体名（`_common.py` 的 `VARIANTS` 元组 + `HIP_VARIANTS` 字典）。

    只读、拿不到返回空集 —— 调用方据此决定「能不能按已知变体放行」。
    """
    names = set()
    p = Path(str(card)) / "_common.py"
    try:
        txt = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return names
    for pat in (r"(?m)^VARIANTS\s*=\s*\(([^)]*)\)",
                r"(?m)^HIP_VARIANTS\s*=\s*\{([^}]*)\}"):
        m = re.search(pat, txt)
        if m:
            names.update(re.findall(r"[\"']([A-Za-z0-9_.\-]+)[\"']", m.group(1)))
    return names



def _synth_calibration_candidate(card, cands, tag) -> dict:
    """为「**已注册变体**但不在候选队列」的 tag 合成一个 calibration 候选。

    ## 为什么（真臂 attempt-13 实测，2026-12-05）

    persist 回写写了三件里的两件半：`baselines/<tag>.py` + `variants/<tag>.json`
    + `_common.py` 注册 —— **没写 `candidates.yaml` 条目**。于是引擎拒跑自己的冠军：
    「不在 candidates.yaml 的队列里」；agent 只能现场补 direction/expect/action_class
    才能测（实测花了约 2 分钟）。这是 D25 的第二半。

    ## 语义边界（不越权）

    `purpose=calibration` —— 与 bootstrap 的 `baseline-ref` 同口径：
    **不声称优化收益、不消耗方向预算**，记录里带 `source=engine:known-variant-certify`
    可审计。要当优化候选，仍需正式写进 `candidates.yaml`。
    """
    bound = str((cands.get("bottleneck") or {}).get("bound") or "")
    allowed = BOUND_ACTIONS.get(bound)
    if not allowed:
        allowed = set().union(*BOUND_ACTIONS.values()) if BOUND_ACTIONS else set()
    action = sorted(allowed)[0] if allowed else "improve-locality"
    # 归因门（bottleneck_problems）在「direction 不在 surfaces.yaml」时要求候选自带
    # `class` 且必须是该 bound 允许的类。calibration 候选的 direction 是 baseline
    # （不是标准攻击面）→ **必须带 class**，否则会被判「无法判断属于哪类攻击面」
    # （真臂 attempt-16 实测：run impl-hip 被这条门拒）。
    _classes = ((_bound_map().get(bound) or {}).get("classes") or []) \
        if bound else []
    cls = sorted(_classes)[0] if _classes else "residency"
    dirs = {str(x.get("id")) for x in (cands.get("directions") or [])
            if isinstance(x, dict)}
    direction = "baseline" if "baseline" in dirs else (
        sorted(dirs)[0] if dirs else "baseline")
    return {
        "id": str(tag),
        "status": "pending",
        "priority": 1,
        "direction": direction,
        "class": cls,
        "action_class": action,
        "purpose": "calibration",
        # P4-B：豁免原因**强制记录**（判据见 engine/purpose_policy.py）。
        "exempt_reason": ("engine:known-variant-certify —— 复测已注册变体/冠军，"
                          "只做校准认证，不声称收益、不参与 claim/promote/冠军"),
        "source": "engine:known-variant-certify",
        "counts_as_optimization": False,
        "expect": "certify：复测已持久化的冠军变体（不声称新收益）",
        "cost_account": {
            "saves": "不声称收益（certify 用途）",
            "adds": "无：直接跑已注册变体，不改代码",
            "fits": "不适用",
            "verdict": "neutral",
            "basis": "引擎自动登记：%s 在 _common.VARIANTS 里但不在候选队列" % tag,
        },
        "change_scope": "不改代码：直接跑 _common.VARIANTS 里已登记的 %s" % tag,
        "expected_evidence": "runs/loop 里出现 tag=%s 的同批 A/B 实测" % tag,
        "precise_target_evidence": "runs/loop/*.jsonl 里 tag=%s 的 cand_ms/base_ms" % tag,
        "_auto_synth": True,
    }



_REFUTING_DECISIONS = ("REJECTED_NO_GAIN", "REJECTED_ACCURACY")



def _bump_direction_in_text(text: str, direction: str, max_refutes: int) -> tuple:
    """在 candidates.yaml 文本里把 `direction` 的 refutes+1；达上限改 exhausted。

    返回 `(new_text, new_refutes, sealed, changed)`。支持两种写法（真实卡两种都有）：
      · 内联：`- {id: occupancy, level: P2, status: open, refutes: 0}`
      · 块式：`- id: occupancy` + 若干缩进行（含 `refutes:` / `status:`）
    **只动该方向的计数与状态**；注释、其它方向、其余段落逐字节不动。
    """
    import re as _re
    changed = False
    new_n = 0
    sealed = False
    # ① 内联写法
    pat_inline = _re.compile(
        r"(\{[^}\n]*?\bid:\s*[\"']?%s[\"']?[^}\n]*?\brefutes:\s*)(\d+)"
        % _re.escape(direction))
    m = pat_inline.search(text)
    if m:
        new_n = int(m.group(2)) + 1
        sealed = new_n >= max_refutes
        text = text[:m.start(2)] + str(new_n) + text[m.end(2):]
        if sealed:
            # 同一花括号内把 status: open → exhausted
            end = text.find("}", m.start())
            seg = text[m.start(): end if end != -1 else len(text)]
            seg2 = _re.sub(r"(\bstatus:\s*[\"']?)open", r"\1exhausted", seg, count=1)
            if seg2 != seg:
                text = text[:m.start()] + seg2 + text[(end if end != -1 else len(text)):]
                changed = True
        return text, new_n, sealed, True
    # ② 块式写法：找到 `- id: <direction>` 起始行，改其块内字段
    lines = text.splitlines(keepends=True)
    start = None
    for i, ln in enumerate(lines):
        if _re.match(r"^\s*-\s*id:\s*[\"']?%s[\"']?\s*$" % _re.escape(direction), ln):
            start = i
            break
    if start is None:
        return text, 0, False, False
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if _re.match(r"^\s*-\s", lines[j]) or (lines[j] and not lines[j][0].isspace()):
            end = j
            break
    block = lines[start:end]
    for k, ln in enumerate(block):
        m2 = _re.search(r"(\brefutes:\s*)(\d+)", ln)
        if m2:
            new_n = int(m2.group(2)) + 1
            block[k] = ln[:m2.start(2)] + str(new_n) + ln[m2.end(2):]
            changed = True
            break
    if not changed:
        return text, 0, False, False
    sealed = new_n >= max_refutes
    if sealed:
        for k, ln in enumerate(block):
            if _re.search(r"\bstatus:\s*[\"']?open", ln):
                block[k] = _re.sub(r"(\bstatus:\s*[\"']?)open", r"\1exhausted", ln, count=1)
                break
    lines[start:end] = block
    return "".join(lines), new_n, sealed, True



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



def _bump_direction_refutes(card, cands, declared, recs_by_tag, tags) -> list:
    """把本轮**确证证伪**的候选方向回写入 `<卡>/candidates.yaml`（每 tag 一次）。

    判据：该 tag 的所有 shape 记录都是 `REJECTED_NO_GAIN` / `REJECTED_ACCURACY`
    （只要有一个 ACCEPTED / INCONCLUSIVE 就不算证伪）。`direction` 必须是
    P 层方向（有 level）—— baseline/performance 这类不参与方向预算。
    返回 `[(direction, new_refutes, sealed), ...]`。
    """
    text = None
    path = Path(str(card)) / "candidates.yaml"
    if not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    bumped = {}
    # ★ `a.tags` 是**候选 id**，而 `recs_by_tag` 按**变体名**索引（ab.py 输出）。
    #   真臂 attempt-18 实测：只遍历 a.tags → 一条都匹配不到 → 回写永远为空。
    #   这里把 record 的实际变体名并进候选集（顺序：候选 id 先，变体名后）。
    _walk = [str(t) for t in (tags or ())]
    for _k in (recs_by_tag or {}).keys():
        if str(_k) not in _walk:
            _walk.append(str(_k))
    for tag in _walk:
        recs = [r for r in (recs_by_tag or {}).get(str(tag), []) if r]
        if not recs:
            continue
        # ★ P4-B（2026-12-06）：**豁免 purpose 不消耗方向证伪**。
        # 消融件 / 校准复测不探索新方向 —— 把它们测出来的 REJECTED_NO_GAIN
        # 记到方向预算上，等于让对照实验替真候选吃 refute（attempt-64 的后门
        # 之一：用 ablation 把想封的方向「试」掉）。判据只认记录上落盘的
        # purpose（loop_ledger.append_record 强制写），不在这里猜比例。
        if _POLICY is not None and any(
                _POLICY.is_exempt_purpose(r) for r in recs):
            continue
        decs = [str(r.get("decision") or "") for r in recs]
        if not decs or any(d not in _REFUTING_DECISIONS for d in decs):
            continue                     # 有非证伪结论 → 不封方向
        cid = _cid_of(str(tag)) or str(tag)
        cand = (declared or {}).get(cid) or (declared or {}).get(str(tag)) or {}
        # 变体名 → direction 的三层回退：候选字段 → variant 匹配 → `auto-<dir>` 前缀
        direction = str(cand.get("direction") or "")
        if not direction:
            for c in (declared or {}).values():
                if isinstance(c, dict) and str(c.get("variant") or "") == str(tag):
                    direction = str(c.get("direction") or "")
                    if direction:
                        cand = c
                        break
        if not direction and str(tag).startswith("auto-"):
            # `auto-<候选id>`（forge 命名）→ 先当候选 id 查；查不到再当 direction
            _id2 = str(tag)[len("auto-"):]
            _c2 = (declared or {}).get(_id2) or {}
            direction = str(_c2.get("direction") or "")
            if direction:
                cand = _c2
            else:
                direction = _id2
        if not direction:
            continue
        # level：候选自身没有时，用同 direction 的候选反查（auto-* 不在 declared 里）
        lvl = str(cand.get("level") or "").strip().upper()
        if lvl not in ("P0", "P1", "P2", "P3", "P4"):
            for c in (declared or {}).values():
                if isinstance(c, dict) and str(c.get("direction") or "") == direction:
                    lvl = str(c.get("level") or "").strip().upper()
                    break
        if lvl not in ("P0", "P1", "P2", "P3", "P4"):
            continue                     # baseline/performance 等不计方向预算
        if direction in bumped:
            continue                     # 同一方向本轮只 +1（多 shape 不重复计）
        # ★ 2026-12-05：**结构性走偏**（整层换库/dense-N×/多趟 HBM/1.5x 硬上限）
        #   不能用来封"分段替换"方向 —— attempt-52 实测：整层 dense 版 1.53x/1.57x
        #   被算成 native-kernel-segment 的 refute，直接把 gemm1 分段路线封死。
        _reasons = " ".join(str(r.get("reason") or "") for r in recs)
        _structural = any(k in _reasons for k in
                          ("整层换库", "dense-N×", "多趟 HBM", "D2H",
                           "1.5x 硬上限", "结构性走偏"))
        if _structural and direction == "native-kernel-segment":
            continue
        new_text, n, sealed, changed = _bump_direction_in_text(
            text, direction, MAX_DIRECTION_REFUTES)
        if not changed:
            continue
        # 写完立刻校验：YAML 可解析且该方向 refutes 真的变了
        try:
            import yaml as _yaml
            old_doc = _yaml.safe_load(text) or {}
            new_doc = _yaml.safe_load(new_text) or {}
            old_n = {str(x.get("id")): int(x.get("refutes") or 0)
                     for x in (old_doc.get("directions") or []) if isinstance(x, dict)}
            new_n = {str(x.get("id")): int(x.get("refutes") or 0)
                     for x in (new_doc.get("directions") or []) if isinstance(x, dict)}
            if new_n.get(direction) != old_n.get(direction, 0) + 1:
                continue
        except Exception as e:                           # noqa: BLE001
            # ★ C 类 #26（P2-C）：yaml 重解析/增量校验失败 → 原来静默跳过该
            #   方向回写（记账可能没生效）。开关开时显式告警；回写语义不变。
            _failclosed_warn(
                "loop._bump_direction_refutes",
                "方向 %r 回写校验失败（%s: %s）—— 跳过该方向回写，"
                "本次方向预算记账可能没生效"
                % (direction, type(e).__name__, e))
            continue
        text = new_text
        bumped[direction] = (n, sealed)
    if bumped:
        _write_candidates(path, text)
    return [(d, n, sealed) for d, (n, sealed) in bumped.items()]



def _backfill_calibration_classes(cands, declared, tags) -> list:
    """给**老卡上已存在的** calibration 候选补 `class`（归因门需要）。

    为什么：persist 早期版本（&lt; ad02a33）写进卡的 calibration 条目没有 `class`，
    而 direction=baseline 不在 surfaces.yaml → `bottleneck_problems` 会拒跑
    （试真臂 attempt-16：手补 class 才跑通）。这里运行时兜底，幂等、只补不改别的字段。
    """
    bound = str((cands.get("bottleneck") or {}).get("bound") or "")
    classes = ((_bound_map().get(bound) or {}).get("classes") or []) if bound else []
    cls = sorted(classes)[0] if classes else "residency"
    fixed = []
    for tag in tags:
        c = declared.get(str(tag))
        if not isinstance(c, dict) or c.get("class"):
            continue
        if str(c.get("purpose") or "") != "calibration":
            continue
        c["class"] = cls
        fixed.append(str(tag))
    return fixed



def _autosynth_known_variants(card, cands, declared, tags, refuted=()) -> list:
    """把 tags 里「已知变体但未登记」的补进 `cands`/`declared`；返回补上的列表。

    幂等：已声明或已判死的 tag 不动。
    """
    added = []
    known = _known_variant_tags(card)
    for tag in tags:
        t = str(tag)
        if t in declared or t in set(refuted or ()):
            continue
        if t not in known:
            continue
        cand = _synth_calibration_candidate(card, cands, t)
        cands.setdefault("candidates", []).append(cand)
        declared[t] = cand
        added.append(t)
    return added



def _champion_remeasure_problem(tags, declared, champion, force=False, e2e=None) -> str:
    """重测 **champion**（即使换弱 base）不产生新结论 —— 返回问题文案；空 = 放行。

    ## 为什么（定时巡检 attempt-41 实测，2026-12-05）

    attempt-41 里 agent 仍执行 `run impl-kpack --base-impl lightop-1000-128`：
    champion 对弱基线必然「大幅加速」，但比账本 champion 并不更快 ——
    这正是题面门槛 bug 的另一种活法。原 `_self_compare_problem` 允许
    `--base-impl` 显式指定，于是被用来绕开「自己跟自己比」。
    现在：tag == champion 且候选 purpose != calibration → 拒绝；
    确需认证（复测冠军）时把候选 purpose 设 calibration，或 `--force`。

    ★ FIX7（2026-12-06）：`e2e` 非空 = 本次是 `run <champion> --e2e <端到端门>`
    的**转正**动作（PENDING_E2E → ACCEPTED，rc=0 才算过），只做端到端精度/交付
    校验，不是「重测冠军声称新收益」。原实现先按重测冠军拒，导致 next 给的唯一
    转正命令被引擎自己拒 → 冠军永久无法转正（attempt-66 实测）。
    """
    if not champion:
        return ""
    same = [str(t) for t in (tags or ()) if str(t) == str(champion)]
    if not same:
        return ""
    purposes = {str((declared.get(t) or {}).get("purpose") or "")
                for t in same}
    if "calibration" in purposes or force or e2e:
        return ""
    return ("候选 %s 是当前**冠军**（champion=%s）—— 重测冠军（即使换弱 base）"
            "不产生新结论，只会把「相对弱基线」误当收益。要做就实现新候选/HIP；"
            "确需认证复测请把候选 purpose 设为 calibration（或 --force）。"
            % ("、".join(same), champion))



def _self_compare_problem(tags, base, explicit_base=None) -> str:
    """候选 == 当前 base（且没显式指定对照）时的问题文案；空 = 没问题。

    为什么（真臂 attempt-13 实测）：base 被提升成 impl-hip 后，agent 又跑
    `run impl-hip` —— 自己跟自己比，判 INCONCLUSIVE（−0.24% 在噪声内），
    既不能 claim 也不能交付，白烧一轮。这里提前拦住并给可执行出路。
    """
    if not base or explicit_base:
        return ""
    same = [str(t) for t in (tags or ()) if str(t) == str(base)]
    if not same:
        return ""
    return ("候选 %s 就是**当前基线**（base=%s）—— 自己跟自己比只会得到 "
            "INCONCLUSIVE。要么 `--base-impl <对照>` 明确对照，要么直接做"
            "下一层候选（换结构/换语言/新方向）。" % ("、".join(same), base))



def _card_variant_names(card):
    """卡的已知变体名集合（candidates.yaml 的 `variant` + `defaults.base` +
    `_common.py::VARIANTS`）。拿不到就返回空集（调用方据此不校验）。

    ## 为什么需要（2026-12-03 回归实测）

    `_read_promoted_base` 回落到 `<卡>/baselines/base.json` 后，
    卡改了变体表（删/改名）残留的 base.json 会让后续 run 用**不存在的变体**
    → `run` 阶段失败，报错离根因很远（"未知变体"而不是"base.json 脏了"）。

    所以在回落时校验：base 不在变体表里 → 当作脏状态忽略。
    """
    names = set()
    try:
        d = load_candidates(card)
        for c in (d.get("candidates") or []):
            v = c.get("variant") if isinstance(c, dict) else None
            if v:
                names.add(str(v))
        bs = (d.get("defaults") or {}).get("base")
        if bs:
            names.add(str(bs))
    except Exception:                                   # noqa: BLE001
        pass
    p = Path(str(card)) / "_common.py"
    try:
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"(?m)^VARIANTS\s*=\s*\{([^}]*)\}", txt)
            if m:
                for q in re.findall(r"[\"']([A-Za-z0-9_.\-]+)[\"']\s*:", m.group(1)):
                    names.add(q)
    except (OSError, ValueError):
        pass
    return names



def _read_promoted_base(card):
    """上一轮的晋升基线。两个位置：

    1. `artifact_dir(card)/runs/loop/base.json` —— **同 attempt 内**的上一轮
       （`artifact_dir` 按 attempt 名分目录，所以它**跨 attempt 结构上不可复用**）
    2. `<卡>/baselines/base.json` —— **跨 attempt** 的真状态，
       由 `engine/persist.py` 在 attempt 收尾写回（业主 2026-12-03 批准）。

    ## 为什么必须读 2（实测）

    persist 写 `<卡>/baselines/base.json`，但引擎**从来没有读者**
    （全仓 grep：只有 `guard.py` 的写权白名单提到它）= **死写**。
    于是 attempt-2 永远拿不到 attempt-1 晋升的 base → `carryover=0`。

    顺序：先 1（同 attempt 更新鲜），再回落 2（跨 attempt）。
    """
    known_names = _card_variant_names(card)
    for p in (artifact_dir(card) / "runs" / "loop" / "base.json",
              card / "baselines" / "base.json"):
        try:
            if not p.is_file():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not (isinstance(d, dict) and d.get("base")):
            continue
        # **校验 base 是已知变体**：卡改了变体表后残留的 base.json 会让后续 run
        # 用不存在的变体（回归实测：impl-b 已删除但 base.json 还写着它）。
        if known_names and str(d.get("base")) not in known_names:
            continue
        return d
    return None


def _base_source_identity(card, known):
    """base 源码身份：knowledge 记了 `impl_sha256` 就核对卡内实现文件。

    借鉴 hygon 的「setup 时冻结 reference/baseline/benchmark」：旧的最好成绩只有
    在**源码还是那一份**时才配当分母。这里不阻塞（knowledge 的 ms 本来就只用于
    「谁是最强」的判断，分母每轮重测），但必须**留痕**：不一致时写
    `base_source_frozen=False` 并提示 remeasure baseline —— 否则读账本的人会拿
    一个已经改过的实现的历史最好值当比较对象。
    """
    import hashlib as _hashlib
    hashes = {str(e.get("impl_sha256")) for e in (known or {}).values()
              if e.get("impl_sha256")}
    out = {"base_source_sha256": None, "base_source_frozen": None,
           "base_source_why": ""}
    if not hashes:
        return out
    cands = []
    for p in (card / "_common.py", card / "baselines" / "impl.py",
              card / "impl.py", card / "kernels.py"):
        if p.is_file():
            cands.append(p)
    if not cands:
        out["base_source_why"] = ("knowledge 记了 impl_sha256，但卡内没有可核对的"
                                  "实现文件")
        return out
    for p in cands:
        try:
            sha = _hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            continue
        if out["base_source_sha256"] is None:
            out["base_source_sha256"] = sha
        if sha in hashes:
            out.update(base_source_sha256=sha, base_source_frozen=True,
                       base_source_why="knowledge 的 impl_sha256 与 %s 一致" % p.name)
            return out
    out["base_source_frozen"] = False
    out["base_source_why"] = (
        "knowledge 记的 impl_sha256=%s 与卡内实现文件不一致（现为 %s）—— "
        "base 源码已变，旧的最好成绩不能直接当分母：start a new run and "
        "remeasure baseline（重测基线后重蒸 knowledge）"
        % (",".join(sorted(h[:12] for h in hashes)),
           str(out["base_source_sha256"])[:12]))
    return out



def _resolve_run_base(card, defaults, explicit=None, promoted=None):
    """解析本轮 base：**默认取 knowledge 的当前最强**，显式覆盖必须留痕。

    这是 2026-12-02「假胜利」的修法。真跑证据：agent 拿题面基线 lightop
    （0.589 ms）当分母，判 ACCEPTED −68%；同一实现对比当前最强 impl-a
    （0.1824 ms）其实慢 +2.4%。**base 由 agent 选，结论就能被选择性地制造。**

    规则：
      ① 不传 `--base-impl` → 引擎从 `knowledge/best_known.json` 取当前最强；
         取不到才退回卡声明的 `defaults.base`（provenance=task-baseline）。
      ② 显式 `--base-impl` 允许覆盖，但 provenance 固定 `agent-override`，
         记录里读账本的人能一眼看出这个 ACCEPTED 是跟谁比的。
      ③ **shape 精确匹配**，不拿别的形状的数顶替（hygon：Shapes are never
         silently resized）。knowledge 有可采纳最好成绩、但本轮 shape 一个都
         对不上 → 抛 `BaseContractError`（重配 bench_args 或补 knowledge，别静默降级）。

    返回 dict；字段经 `_base_record_fields()` 原样写进账本。
    """
    card = Path(str(card))
    defaults = defaults or {}
    known = _known_bests(_read_best_known(card))
    shapes = _target_shapes(defaults)
    matched = {s: known[s] for s in shapes if s in known}
    unknown_shapes = [s for s in shapes if s not in matched]
    declared = _baseline_name(defaults)
    res = {
        "base": None,
        "provenance": BASE_PROVENANCE_NONE,
        "known": matched,
        "shapes": list(shapes),
        "unknown_shapes": unknown_shapes,
        "declared": declared or None,
        "source": None,
        "reason": "",
        "injectable": False,
    }
    if known and shapes and not matched:
        raise BaseContractError(
            "knowledge 里有已知最强（%s），但本轮要测的 shape（%s）在 knowledge "
            "里没有已知最强 —— 拒绝拿别的形状的 base 静默顶替"
            "（Shapes are never silently resized）。请核对卡 bench_args 的 "
            "--shapes/--shape，或给 %s 补该 shape 的 best_known 后再跑"
            % (", ".join(sorted(known)), ", ".join(shapes), card.name))
    variants = sorted({e["variant"] for e in matched.values()})
    if explicit:
        res["base"] = str(explicit).strip()
        res["provenance"] = BASE_PROVENANCE_OVERRIDE
        res["reason"] = ("本轮 base 由 agent 显式指定（--base-impl %s），不是引擎从 "
                      "knowledge 选的最强" % res["base"])
    elif promoted and promoted.get("base"):
        res["base"] = str(promoted["base"]).strip()
        res["provenance"] = BASE_PROVENANCE_PROMOTED
        res["source"] = str(artifact_dir(card) / "runs" / "loop" / "base.json")
        res["reason"] = "本轮 base 取引擎上一轮晋升的基线（runs/loop/base.json）"
    elif len(variants) == 1:
        res["base"] = variants[0]
        res["provenance"] = BASE_PROVENANCE_BEST
        _hit = sorted(matched)[0]
        res["source"] = "knowledge/best_known.json#best.%s" % _hit
        res["reason"] = ("本轮 base 取 knowledge/best_known.json 的当前最强：%s"
                      "（%s, %.4f ms）" % (variants[0], _hit, matched[_hit]["ms"]))
    elif declared:
        res["base"] = declared
        res["provenance"] = BASE_PROVENANCE_TASK
        res["reason"] = ("knowledge 里没有可直接用于本轮各档的单一当前最强 → 退回"
                      "卡声明的题目基线 %s（判定会降级成 %s）"
                      % (declared, DECISION_VS_TASK_BASELINE))
    else:
        res["reason"] = ("既没有 knowledge 当前最强、卡也没声明 base —— 本轮 base "
                      "不明，判定只能记 %s" % DECISION_VS_TASK_BASELINE)
    if unknown_shapes:
        res["reason"] += ("；%s 在 knowledge 里没有已知最强（未测），该档不能声称"
                       "打赢了当前最强" % ", ".join(unknown_shapes))
    # 多档的最强不是同一个实现 → 一个 --base 覆盖不了所有档，退回题目基线并降级。
    if not explicit and not promoted and len(variants) > 1:
        res["base"] = declared or res["base"]
        res["provenance"] = BASE_PROVENANCE_TASK
        res["reason"] = ("本轮各 shape 的当前最强不是同一个实现（%s）—— 单一 base "
                      "无法同时对齐，退回题目基线 %s（判定降级）"
                      % (", ".join("%s=%s" % (s, matched[s]["variant"])
                                   for s in sorted(matched)), res["base"]))
    res.update(_base_source_identity(card, matched))
    return res



def _apply_base_to_defaults(defaults, res):
    """把解析出的 base 写进本轮真正传给 ab.py 的 `defaults`（含 bench_args）。

    返回 `(ok, why)`。`ok=False` 表示卡没声明 `bench_args`，引擎**无法**保证
    ab.py 真的用了这个 base —— 这种轮次不能在记录里声称「对最强」。
    """
    base = (res or {}).get("base")
    if not base:
        return True, "无 base 可注入（记录里会标 no-best-known）"
    ba = (defaults or {}).get("bench_args")
    if ba is None:
        return False, ("candidates.yaml 未声明 bench_args，引擎无法把 base=%s 注入 "
                       "ab.py 调用 —— 本轮不保证 base 是当前最强" % base)
    ba = [str(x) for x in ba]
    hit = False
    for i, tok in enumerate(ba):
        if tok == "--base" and i + 1 < len(ba):
            ba[i + 1] = str(base)
            hit = True
    if not hit:
        ba += ["--base", str(base)]
    defaults["bench_args"] = ba
    defaults["base"] = str(base)
    res["injectable"] = True
    return True, ""



def _base_record_fields(res, shape=None):
    """一条记录里必须留痕的 base 元数据（`--base-impl` 覆盖也要一眼看出来）。"""
    res = res or {}
    shape = str(shape or "")
    known = (res.get("known") or {}).get(shape) or None
    base = str(res.get("base") or "")
    is_best = bool(base) and bool(known) and base == known.get("variant")
    if res.get("provenance") == BASE_PROVENANCE_PROMOTED and base:
        # ★ 2026-12-05：engine 自己晋升的基线**可以压过 stale knowledge**。
        # 实测 attempt-22：knowledge/best_known.json 还写着 impl-a 0.1824（12-02 的），
        # 而 base.json 已晋升 impl-hip 0.16272 —— base≠knowledge.variant → 被误判
        # 「base 不是最强」→ 把 0.15712（比两者都快 -4.1%）降级成 VS_TASK_BASELINE。
        # 判据只认机器可核的 ms：晋升基线的 ms 不差于 knowledge 已知最强，就算最强。
        _kms = (known or {}).get("ms")
        _bms = res.get("ms")
        try:
            if _kms is None or (_bms is not None and float(_bms) <= float(_kms)):
                is_best = True
        except (TypeError, ValueError):
            is_best = True
    if base and not bool(res.get("injectable")):
        is_best = False            # 没注入进 ab.py 调用 = 不能证明对最强
    return {
        "base_variant": base or None,
        "base_provenance": res.get("provenance"),
        "base_is_best": bool(is_best),
        "base_known_best": dict(known) if known else None,
        "base_shapes": list(res.get("shapes") or []),
        "base_provenance_source": res.get("source"),
        "base_source_sha256": res.get("base_source_sha256"),
        "base_source_frozen": res.get("base_source_frozen"),
    }



def _downgrade_decision(decision, is_best):
    """base 不是当前最强 ⇒ `ACCEPTED_*` 一律降级，**不许叫 ACCEPTED**。

    防什么回归：2026-12-02 的假胜利 —— 打赢题目基线（lightop 0.589 ms）判
    ACCEPTED −68%，实际比当前最强 impl-a（0.1824 ms）慢 2.4%。判定名必须
    表达「只是相对题目基线赢了」，否则报告与账本都会被读成真胜利。
    """
    d = str(decision or "")
    if is_best or not d.startswith("ACCEPTED"):
        return d
    if d == DECISION_VS_TASK_BASELINE:
        return d
    return DECISION_VS_TASK_BASELINE



def _is_suspect_inconclusive(decision, delta_pct) -> bool:
    """INCONCLUSIVE 但相对变化 ≥1% → **可疑收益**，必须加采样重测。

    ## 为什么（真臂 attempt-21/24/26 实测，2026-12-05）

    `impl-fastmath` 多次被测：cand 0.1588~0.1595 vs base 0.1628~0.1645
    （−2~−3%，方向一致且不慢），但噪声门判 `INCONCLUSIVE` → 记录被当
    「没测准」放着、不进晋升、下一轮再试一次又 INCONCLUSIVE。
    真收益在噪声里被丢掉了。判据：`INCONCLUSIVE` 且 |Δ| ≥ 1% 就该**加采样**
    （rounds/重复），而不是记一笔了事。
    """
    if str(decision or "") != "INCONCLUSIVE":
        return False
    try:
        return abs(float(delta_pct)) >= 1.0
    except (TypeError, ValueError):
        return False



def _should_downgrade(decision, base_meta, cand_ms) -> bool:
    """base 不是当前最强时是否要降级判定。

    ## 铁律与例外（2026-12-05 attempt-22 实测）

    铁律（防假胜利）：打赢「题目基线/弱参照」不算赢，判定必须降级为
    `ACCEPTED_VS_TASK_BASELINE`。反例：2026-12-02 有人用 lightop 0.589ms 当
    base 判 −68%，实际比当前最强 impl-a 0.1824 慢 2.4%。

    **例外**：候选的 ms **真的打赢 knowledge 记录的最强**（`cand_ms < known.ms`）
    时，降级没有意义 —— 它就是新的最强，只是 base 选得不够好。
    实测 attempt-22：impl-kpack 0.15712 打赢 knowledge 最强 0.1824 和晋升基线
    0.16272，却因 base≠knowledge.variant 被降级，真实 −4.1% 被丢掉。

    返回 True 表示必须降级。
    """
    d = str(decision or "")
    if (base_meta or {}).get("base_is_best"):
        return False
    if not d.startswith("ACCEPTED"):
        return False
    known = (base_meta or {}).get("base_known_best") or {}
    kms = known.get("ms")
    # ── P1（2026-12-05）：例外口子收紧 ──
    #
    # 原实现是「`kms is not None and cand_ms < kms` ⇒ 不降级」，也就是
    # **knowledge 缺该 shape 的 known best 时 kms=None，例外不成立 → 降级**。
    # 这个语义本来是对的，但审计实测 66 条 ACCEPTED 里 27 条（41%）
    # `base_is_best=False`，说明降级在大面积失效。
    #
    # 收紧两点：
    #   ① 例外必须**同时**满足「known 存在」且「cand 真的打赢 known」——
    #      任何一项不成立都降级，绝不因为「比 base 快」就放行；
    #   ② known 缺失（kms is None）时**显式**降级并留痕，不再靠隐式 fallthrough，
    #      让 why 里能看出「是因为没有参照才降级」，而不是「看起来像打赢」。
    if kms is None:
        # 没有可比的最强参照 ⇒ 无法证明「打赢当前最强」⇒ 必须降级。
        return True
    try:
        if cand_ms is not None and float(cand_ms) < float(kms):
            return False
    except (TypeError, ValueError):
        pass
    return True



def _check_base_role(card, defaults, calibration=False):
    """P0-2：基线必须是可作性能对比的角色。

    `correctness_only`（含 ref-heavy / torch-native 这类未优化参考实现）
    可以用于验正确性，但「打赢未优化的参考实现」没有工程意义——
    而 loop.py 原先完全不读这个字段，换张卡就可能把参考实现当基线。
    """
    # variants.yaml 的读法与 schema（`variants:` 列表、元素是 dict）收在 card 里：
    # 这里原先自己 safe_load + `d.get("variants") or []`，于是同一份文件在
    # loop / explore / rank_impls 三处各有一套「不是 dict 怎么办」的分支。
    roles = {}
    for v in _CARD.load_variants(card):
        if isinstance(v, dict):
            tag = v.get("tag") or v.get("name") or v.get("id")
            if tag:
                roles[str(tag)] = str(v.get("role") or "")
    # 基线名可能来自 defaults.base，也可能写在 bench_args 里
    base = str(defaults.get("base") or "")
    if not base:
        ba = defaults.get("bench_args") or []
        for i, a in enumerate(ba):
            if a == "--base" and i + 1 < len(ba):
                base = str(ba[i + 1])
                break
    if base and roles.get(base) == "correctness_only":
        # 新算子还没有 competitor 时，参考实现是**唯一**可用基线；
        # 这时允许跑，但记录里必须标明"对比对象是参考实现"，不能当成
        # "打赢了现成库"。ForgeKernel 的 target 就是"比参考快 x 倍"。
        has_competitor = any(r in ("competitor", "primary", "fallback")
                             for r in roles.values())
        if not has_competitor:
            print(_c("caveat：本卡没有 competitor 变体 —— 以参考实现作基线，"
                     "结论只代表「比参考快」，不代表打赢现成库。", WARN))
            return
        if calibration:
            # 新算子第一次跑：还没有 competitor 基线，先用参考实现**校准**，
            # 只取 t_actual，不声称收益（判定写 CALIBRATION_ONLY）。
            print(_c("caveat：基线 %s 是 correctness_only 参考实现 —— "
                     "本轮只作校准（CALIBRATION_ONLY），不计收益。"
                     % base, WARN))
            return
        print(_c("拒绝跑：基线 %s 的 role=correctness_only —— 它是未优化的参考实现，"
                 "打赢它没有工程意义。换一个 role=competitor 的实现作基线。"
                 % base, WARN))
        raise SystemExit(2)



def _cid_of(variant):
    """变体名 → 候选 id 的反查。没有映射就返回 None。"""
    return _V2C.get(variant)



def _bn_signal(card):
    """从 roofline.json 读 bottleneck signal（M2.5 diagnose.py 的产出位置）。

    没有就返回 None —— 不许编一个。signal 是 diagnose.py 从 PMC 算出来的，
    人写的不算。
    """
    p = card / "roofline.json"
    if not p.is_file():
        return None
    d = _CARD.load_roofline(card)
    sig = d.get("bottleneck_signal")
    return sig if isinstance(sig, str) and sig else None



def _falsified_of(decision):
    """decision → falsified 三态的**唯一映射**（v4 螺栓 B1）。

    true   —— 这条方向被证伪，EV 衰减因子要吃它
    false  —— 方向有效
    null   —— 本轮不可信（noise / 没测出结论），**不计入证伪次数**

    为什么 noise 不能计入证伪：噪声过大时判「没提升」本身就是错的，
    把它算成证伪会让 EV 的 (1 − 0.5×已证伪次数) 因子错误衰减，
    好方向被过早判死。这是 loop.py 早先 impl-broken / direction-refuted
    两分法的延伸：实现级失败（没做成）≠ 方向级失败（做成了但没用）。
    """
    if decision in ("REJECTED_NO_GAIN", "REJECTED_ACCURACY"):
        # 显著变慢、或精度不过 —— 都是「这条路不通」的硬证据
        return True
    if decision in ("INCONCLUSIVE", "ERROR"):
        return None
    if decision in ("ACCEPTED_BITEXACT", "ACCEPTED_NUMERICS",
                    "ACCEPTED_NUMERICS_PENDING_E2E", "ACCEPTED_NO_NUMERICS"):
        return False
    return None
