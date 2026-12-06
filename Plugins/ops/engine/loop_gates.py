#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""loop 的六道门与主张判定（P3.3 的 L3 层）。

方向预算 / 瓶颈归因 / done_when / 停滞父代 / 容差 / 五元组主张 / 判定
（claim_gate、decide、judge、_significant）。**纯搬运**，函数体未改。"""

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
#: P4-B：purpose 豁免记录不可 claim 的唯一判据（实现在 engine/purpose_policy.py）
_POLICY = _sibling("purpose_policy")

# ---- 跨模块名字（纯搬运：定义仍在原模块，这里只做名字引用）----
_CARD = _OUTPUT._CARD
artifact_dir = _OUTPUT.artifact_dir
measure_mode = _OUTPUT.measure_mode
direction_table = _LEDGER.direction_table



# 两个上限是**常量不是开关**：能拿参数绕过去的规则等于没规则。
# 精度主口径的 ULP 门。默认 2：bf16 完美舍入是 1 ULP，2 留给「eps 位置不同」
# 这类合法实现差异。厂商 lightop 实测正好 2.00 ULP —— 门限贴着物理极限。
MAX_ULP = 2.0



def budget_problems(cands, tags=None):
    """方向预算的前置条件。返回问题清单，空 = 预算可计、没封。

    三条其实是同一件事：**方向预算对这个候选不可计，或它属于已封的方向**
    ⇒ 2 次上限保护不到它 ⇒ 拒绝跑。宁可拦住，也不许「规则对某个候选不生效」。
    """
    table = direction_table(cands)
    probs = []
    for c in cands.get("candidates") or []:
        if not isinstance(c, dict):
            continue
        cid = str(c.get("id") or "?")
        if tags is not None and cid not in tags:
            continue
        if str(c.get("status") or "pending") != "pending":
            continue
        if len(c.get("fails") or []) >= MAX_IMPL_FAILS:
            probs.append("候选 %s 的实现已连挂 %d 次（判死线），它该在 refuted 里"
                         % (cid, MAX_IMPL_FAILS))
            continue
        # ★ 2026-12-05：**消融件不受方向预算约束**。
        # `purpose=ablation` 的候选不探索新方向 —— 它是给已有冠军做归因的
        # 对照组（「删掉某个改动」），跑它是为了知道哪一项真有效。
        # 用方向预算拦它会导致：冠军所在方向一旦 exhausted，就永远算不出
        # attribution（实测 op-silu-mul：vec4 的 fusion.single_pass 无法归因）。
        if str(c.get("purpose") or "") == "ablation":
            continue
        d = c.get("direction")
        if not d:
            probs.append("候选 %s 没声明 direction：方向预算计不了（%d 次上限对它是空转）"
                         % (cid, MAX_DIRECTION_REFUTES))
            continue
        info = table.get(str(d))
        if info is None:
            probs.append("候选 %s 的 direction=%s 不在 directions 段里（拼错？预算同样计不了）"
                         % (cid, d))
        elif info["exhausted"]:
            probs.append("候选 %s 属于方向 %s，该方向已证伪 %d 次（%s）⇒ 回 op-constrain "
                         "重定约束，别再在这个方向上生成候选"
                         % (cid, d, info["refutes"], info["status"]))
    return probs



BOUND_TO_CLASS = None



def _bound_map():
    """读 bound-to-class.yaml（derive 的 bound → 可试的攻击面 class）。"""
    global BOUND_TO_CLASS
    if BOUND_TO_CLASS is not None:
        return BOUND_TO_CLASS
    # references/ 是**知识**，留在 auto-iteration/ 下（见 docs/architecture/ENGINE.md 模块表）；
    # engine 只读它。原先写 Path(__file__).parent 是因为实现和知识同目录，
    # 迁移后 engine 在 Plugins/ops/engine/，必须显式跨目录。
    p = Path(__file__).resolve().parents[1] / "skills" / "auto-iteration" / "references" / "bound-to-class.yaml"
    # 走 card.read_yaml：读 YAML 的容错口径（缺文件 / 坏 YAML / 无 PyYAML）
    # 只该有一份。这张表是**知识**不是卡，但从「怎么读一个 yaml 文件」的角度
    # 它与读卡没有区别，所以复用同一个入口而不是再写一个 try/except。
    try:
        d = _CARD.read_yaml(p, {})
        BOUND_TO_CLASS = d.get("bound_to_class") or {}
    except Exception:                                            # noqa: BLE001
        BOUND_TO_CLASS = {}
    return BOUND_TO_CLASS



def _class_of(direction):
    """direction(surface id) → class。

    ## 真源顺序（2026-12-04 修）
    ① **`surfaces.yaml` 的 `class` 字段** —— 权威。每条手法本来就写了 class，
       而这张表还带 level/check/transform，是完整知识。
    ② `bound-to-class.yaml` 的 `class_members` —— 历史反查表，只作兜底
       （兼容不在 surfaces 里的老 direction id）。

    为什么改成这个顺序：两份定义已经漂移过 —— `class_members` 漏了
    `epilogue-expansion` / `lds-read-form` / `mls-path` / `vmem-vector-width`
    四条，导致这 4 条手法生成的候选被归因门判「不在 surfaces.yaml 里」
    （其实在，只是反查表没收录），**P3/P4 阶梯直接断在这里**。
    现在以 surfaces.yaml 为准，`class_members` 补全并当派生视图（有测试守着一致）。
    """
    base = Path(__file__).resolve().parents[1] / "skills" / "auto-iteration" / "references"
    # ① 权威：surfaces.yaml 自带 class
    try:
        sd = _CARD.read_yaml(base / "surfaces.yaml", {})
        items = sd if isinstance(sd, list) else (sd.get("surfaces") or [])
        for it in items:
            if isinstance(it, dict) and str(it.get("id")) == str(direction):
                cls = str(it.get("class") or "").strip()
                return cls or None
    except Exception:                                            # noqa: BLE001
        pass
    # ② 兜底：class_members（历史 id）
    try:
        d = _CARD.read_yaml(base / "bound-to-class.yaml", {})
    except Exception:                                            # noqa: BLE001
        return None
    for cls, ids in (d.get("class_members") or {}).items():
        if direction in (ids or []):
            return cls
    return None



def bottleneck_problems(cands, tags=None, card=None):
    """第 3 步（定位瓶颈）的机检：没有 bottleneck 记录就不许跑候选。

    2026-11-23 实测：`grep -nE "derive|bound|bottleneck" loop.py` 零结果。
    后果是 agent 可以完全不跑 derive、不知道卡在算力还是内存，
    直接列候选改代码——正是 SKILL.md 自己批评的「凭感觉说快了」。

    两条判据：
      1. candidates.yaml 顶层必须有 bottleneck 块，且含 bound 与 derive_evidence
      2. 每个 pending 候选的 direction 必须属于 bottleneck.bound 允许的 class
    """
    probs = []
    bn = cands.get("bottleneck")
    # 真值优先级：**只静态模型推出来的 bound 不算实测**。
    #
    # 历史：这条门原写「roofline.json 优先于 candidates.yaml 的 bottleneck 块」，
    # 理由是「脚本产出 > 人写的」。实测证伪了这个理由（2026-12-05）：
    # op-flash-mla 的 roofline.json 是 derive.py 的**静态模型**输出（只算
    # 流量地板 / MMA 地板，`result.bound=memory`），而该卡 candidates.yaml 里
    # `bound: mixed` 带 derive_evidence ——「DRAM 348 MB ÷ 1724 GB/s = 202 µs，
    # 只占实耗 693 µs 的 29%（MBU 26.9%，无单元打满）；1 CTA/CU 实测慢 67~69%」
    # 这是 PMC + 同进程 ABBA 的实测。「脚本 > 人写」把实测压掉了，
    # 于是 shorten-max-chain（ledger 实测 −11.7%）这类 pipeline 类候选全被
    # 「bound=memory 只允许 residency/layout/memory-path/isa-policy」拦死。
    #
    # 新优先级：**哪份带实测证据用哪份**。判据是 roofline.json 里是否有
    # 实测时间（t_actual/t_actual_us/measured_us/achieved_tf）。静态模型没有这些，
    # 就只能是「未实测的初判」，不能覆盖手写的实测归因。
    roof = None
    p_roof = (card / "roofline.json") if card else None
    if p_roof is not None and p_roof.is_file():
        # 读 roofline.json 的口径（缺文件 / 坏 JSON ⇒ {}）只在 card 里有一份：
        # 三个调用点各自 json.loads 一遍，就会出现「这里当空、那里当异常」。
        roof = _CARD.load_roofline(card) or None
    if not isinstance(bn, dict) and not roof:
        probs.append("缺 bottleneck 记录：先做第 3 步（derive.py 出 bound + "
                     "按 surfaces 的 check 取证），再列候选")
        return probs
    _MEASURED_KEYS = ("t_actual", "t_actual_us", "measured_us", "achieved_tf")
    _roof_measured = bool(roof) and any(
        isinstance(roof.get(k), (int, float)) for k in _MEASURED_KEYS)
    _bn_measured = isinstance(bn, dict) and bool(
        str(bn.get("derive_evidence") or "").strip())
    # 归一化：bound 允许别名（atlas 的 bandwidth → memory）
    def _norm(b):
        return BOUND_ALIASES.get(str(b or "").strip(), str(b or "").strip())
    if _roof_measured or not isinstance(bn, dict):
        bound = _norm(roof.get("bound") if roof else "")
        ev = str((roof or {}).get("evidence")
                 or (roof or {}).get("derive_evidence")
                 or "roofline.json 的 bound（derive.py 产出）").strip()
    else:
        # 静态模型 vs 实测归因：**实测赢**，并在输出里说明为什么换了源，
        # 免得下一个人又把它改回「脚本优先」。
        bound = _norm(bn.get("bound"))
        ev = str(bn.get("derive_evidence") or "").strip()
        if roof and _norm(roof.get("bound")) != bound:
            ev += ("（覆盖 roofline.json 的静态 bound=%s：该文件无实测时间字段，"
                   "属未实测初判；本卡 bottleneck 块带实测证据）"
                   % _norm(roof.get("bound")))
    # ---- P0-3：remaining 符号门 + 同口径校验
    # floor.py 有三处明写「负 remaining = 判据本身错了（上限估低或流量算多）」，
    # 而 R0 的 roofline.json 里 remaining=-0.0404 照样放行进了 EV。
    # 判据自己定义了「这是错的」，消费方却不查——那就等于没定义。
    r = roof.get("remaining") if roof else None
    # **两种负值必须分开**（2026-11-25）：
    #   A. t_actual 远低于 t_floor（|r| 大）：上限估低或流量算多，判据错了 → 拒跑
    #   B. t_actual 贴着 t_floor（|r| 很小）：地板估得略紧，**这是正常的**，
    #      说明该实现已经在地板附近。当错误处理会让「已到顶」的卡永久停摆。
    #      实测 rmsnorm：lightop 197.0 vs floor 197.3，r=-0.0015。
    #      第一个当错的实现是 R0 的 -0.0404（-4%），那属于 A。
    # 阈值 2%：归约折扣本身的观测区间就有 ±5%，2% 以内的负值不构成判据错误的证据。
    if isinstance(r, (int, float)) and r < -0.02:
        probs.append("remaining=%.4f < -2%% —— floor.py 已把负值定义为「判据本身错了」"
                     "（上限估低或流量算多），不是实现突破物理。先回去查分母，别进决策。"
                     % r)
    if roof:
        m_actual = roof.get("t_actual_mode")
        m_floor = roof.get("t_floor_mode")
        if m_actual and m_floor and m_actual != m_floor:
            probs.append("t_actual 与 t_floor 口径不同（%s vs %s）—— 两个不同口径的量"
                         "相减没有意义，remaining 也不是「剩余空间」"
                         % (m_actual, m_floor))

    if not bound:
        probs.append("bottleneck 缺 bound（应为 compute/memory/mixed，来自 derive.py）")
    if roof is None and not ev:
        probs.append("bottleneck 缺 derive_evidence —— 「卡在 X」必须有 derive 输出或 "
                     "PMC 读数做证据，不许只写结论")
    allowed = set((_bound_map().get(bound) or {}).get("classes") or [])
    if bound and not allowed:
        probs.append("bound=%r 在 bound-to-class.yaml 里没有映射" % bound)
        return probs
    for c in cands.get("candidates") or []:
        if not isinstance(c, dict):
            continue
        cid = str(c.get("id") or "?")
        if tags is not None and cid not in tags:
            continue
        if str(c.get("status") or "pending") != "pending":
            continue
        # ★ 2026-12-05：**消融件不受瓶颈归因门约束**（同方向门/层门/天花板门）。
        # 它不探索新方向，是给冠军做对照的 —— 拿「这个 class 对当前瓶颈无效」
        # 去拦它没有意义（实测 hip-glm-as-ablation 的 pipeline class 被
        # bound=memory 拒）。
        if str(c.get("purpose") or "") == "ablation":
            continue
        d = c.get("direction")
        if not d:
            continue
        # ★ P0 换库豁免（2026-12-04）：它的瓶颈证据在 registry 的 coverage 里，
        # 不在 surfaces.yaml（换库没有对应的攻击面 id，这是 schema 的边界，不是
        # 候选漏写）。三条同时满足才放行：level=P0 + library + coverage 非空。
        # 缺任何一条仍按原规则挡（没有 coverage 的换库才是真没归因）。
        if (str(c.get("level") or "").upper() == "P0"
                and str(c.get("library") or "").strip()
                and isinstance(c.get("coverage"), dict) and c.get("coverage")):
            continue
        cls = _class_of(str(d))
        if cls is None:
            # surfaces.yaml 是**标准攻击面库**，但真实卡可以有更具体的子方向名
            # （如 op-flash-mla 的 bypass-tilelang-codegen）。
            # 只要该卡声明了 parent_surface 就按它归 class；没有则放行但要求显式说明。
            ps = str(c.get("parent_surface") or "")
            if ps:
                cls = _class_of(ps)
            if cls is None:
                # 无 parent_surface 且不在 surfaces 里：不拦，但要求候选自己写 class
                decl = str(c.get("class") or "")
                if decl and decl in allowed:
                    continue
                if decl:
                    probs.append(
                        "候选 %s 的 class=%r 与 bottleneck.bound=%s 不匹配（允许 %s）"
                        % (cid, decl, bound, sorted(allowed)))
                else:
                    probs.append(
                        "候选 %s 的 direction=%s 不在 surfaces.yaml 里，且没写 "
                        "parent_surface 或 class —— 无法判断它属于哪类攻击面"
                        % (cid, d))
                continue
        if cls not in allowed:
            probs.append(
                "候选 %s 的 direction=%s（class=%s）与 bottleneck.bound=%s 不匹配："
                "该 bound 只允许 %s"
                % (cid, d, cls, bound, sorted(allowed)))
    return probs



def done_when_problems(cands, tags=None):
    """`status: adopted` 的候选必须带 `done_when`（一条 shell 命令）。

    理由：adopted 是「做完了」的断言，而**模型说做完不算数**——它必须能被一个
    单独的 evaluator 跑出来（`loop.py verify --tag <id>`）。没有命令的 adopted
    等于没有参照物的自我批准，所以 `run` 拒绝受理它。

    只看 adopted；pending 候选还没有完成判定，不要求（`verify` 会另拦）。
    """
    probs = []
    for c in cands.get("candidates") or []:
        if not isinstance(c, dict):
            continue
        cid = str(c.get("id") or "?")
        if tags is not None and cid not in tags:
            continue
        if str(c.get("status") or "pending") != "adopted":
            continue
        if not str(c.get("done_when") or "").strip():
            probs.append("候选 %s 已是 adopted 但没写 done_when：完成判定没有外部裁决点"
                         "（模型说完成不算数）⇒ 补一条命令，再用 verify 重新裁决" % cid)
    return probs



def stalled_parent_problems(cands):
    """stalled 条目必须真被当过父代 —— 否则「留作父代」只是换了个名字的判死。

    这是 CompoundingKernel 那条机制能否落地的**唯一验收点**：
    如果 stalled 里的条目从来没有后验候选引用它，
    那这套改动就只是把 refuted 改了个名，等于没做。
    判据：`candidates[].parent == <stalled 的 id>`，或记录里有 `parent=<id>`。
    """
    stalled = [r for r in (cands.get("stalled") or []) if isinstance(r, dict)]
    if not stalled:
        return []
    used = set()
    for c in cands.get("candidates") or []:
        if isinstance(c, dict) and c.get("parent"):
            used.add(str(c["parent"]))
    return ["stalled 条目 %s 从未被当过 parent（父代账本名存实亡）" % r.get("id")
            for r in stalled if str(r.get("id")) not in used]



def load_tolerance_json(card):
    """读 judge 冻结容差：<card>/judge/tolerance.json 或 $JUDGE_TOLERANCE。

    返回 dict（含 max_ulp/cosine/atol/evidence_kind/sha256）；没有就返回 {}。
    **完整性**：除 sha256 字段外规范化后重算，对不上直接拒绝 ——
    说明容差在 run 期间被改过（A4）。
    """
    import hashlib
    p = Path(str(card)) / "judge" / "tolerance.json"
    if not p.is_file():
        # P2：judge 产物落在 .artifacts/<arm>/<op>_<id>/judge/
        p = artifact_dir(Path(str(card))) / "judge" / "tolerance.json"
    if not p.is_file():
        # DISPATCH-13 §2：卡注册了 competitor 但从未生成过 tolerance 时，
        # record 里 evidence_kind 会是 None ⇒ claim 永远 FAIL:evidence。
        # 这里**先自动补生成一次**（与 backends.ensure_judge 同一条命令），
        # 仍失败才回落 —— 否则每张新卡第一次跑都要人工补一步，迟早再忘。
        try:
            import subprocess as _sp
            _art = p.parent
            _art.mkdir(parents=True, exist_ok=True)
            _sp.run([sys.executable, "-I", str(Path(__file__).resolve().parent / "judge.py"),
                     "generate", "--card", str(card), "--out", str(_art)],
                    cwd=str(Path(str(card)).resolve().parents[3]),
                    capture_output=True, timeout=300)
        except Exception as _e:                              # noqa: BLE001
            print("[tolerance] 自动生成 judge 失败：%s: %s"
                  % (type(_e).__name__, _e), file=sys.stderr)
    if not p.is_file():
        env = os.environ.get("JUDGE_TOLERANCE")
        if env and Path(env).is_file():
            p = Path(env)
        else:
            return {}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(d, dict):
        return {}
    want = d.get("sha256")
    if want:
        body = {k: v for k, v in d.items() if k != "sha256"}
        blob = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        got = hashlib.sha256(blob.encode("utf-8")).hexdigest()
        if got != want:
            raise ValueError("tolerance.json 的 sha256 对不上（期望 %s，实际 %s）"
                             "—— 容差在 run 期间被改过" % (want[:16], got[:16]))
    # ★ 补判据快照（2026-12-03）：把「why 判成这个 evidence_kind」带出来。
    # 只读 variants.yaml 的 role，不改判据本身。
    # 目的：记录里固化判据（evidence_kind_source），禁止历史重判。
    try:
        import importlib.util as _ilu
        _j = _ilu.spec_from_file_location(
            "_judge_for_ek", str(Path(__file__).resolve().parent / "judge.py"))
        _jm = _ilu.module_from_spec(_j)
        sys.modules["_judge_for_ek"] = _jm
        _j.loader.exec_module(_jm)
        _kind, _src = _jm._evidence_kind_detail(Path(str(card)))
        d.setdefault("evidence_kind", _kind)
        d["evidence_kind_source"] = _src
    except Exception as e:                            # noqa: BLE001
        print("[warn] load_tolerance_json: 判据快照失败（记录将缺 evidence_kind）："
              "%s: %s" % (type(e).__name__, e), file=sys.stderr)
    return d




def load_contract_tol(card, default=2e-3):
    """读 contract.yaml 的精度容差，缺就退回 default。

    实现搬到 engine/card.py（容差的键路径只该有一处知道）；名字留在这里是因为
    `cmd_run` 与测试都直接点名它。签名与缺省值必须与旧实现完全一致。
    """
    return _CARD.load_contract_tol(card, default)



# ---------------------------------------------------------------- 主张门（薄约束的核心）

# 口径五问的字段名以既有契约为准（op-bench/SKILL.md:65 与 bench_long.py:67
# 用的都是 "state"，不是 "thermal"）。改这里前先看那两处。
CALIBER_KEYS = ("what", "alloc", "state", "shape", "device")

# 兼容旧写法：adapter 若写 thermal，等同 state
_CALIBER_ALIASES = {"thermal": "state"}



def _caliber_get(cal, key):
    """读口径字段，容忍 thermal/state 两种写法与布尔值。"""
    if key in cal:
        return cal[key]
    for alias, canon in _CALIBER_ALIASES.items():
        if canon == key and alias in cal:
            return cal[alias]
    return None



def _record_caliber(rec):
    """把记录里的口径补齐成一个 dict。

    adapter 的写法不统一（有的写 caliber.device，多数把设备信息放在
    env_fingerprint 的 env 里）。这里做一次归一，避免因为位置不同就判
    「口径不全」——那会把合规记录误杀。
    """
    cal = dict(rec.get("caliber") or {})
    env = rec.get("env") or {}
    if _caliber_get(cal, "device") in (None, "", "unstated"):
        dev = env.get("gfx") or env.get("device")
        if dev and dev != "cpu":
            cal["device"] = dev
    if _caliber_get(cal, "shape") in (None, "", "unstated"):
        sh = rec.get("shape")
        if isinstance(sh, dict) and sh:
            cal["shape"] = ",".join("%s=%s" % (k, sh[k]) for k in sorted(sh))
        elif sh:
            cal["shape"] = str(sh)
    return cal




def _least_loaded_gpu(default="7"):
    """没有显式指定卡时，选当前 HCU 占用最低的一张。

    原先写死 `7`（因为卡 0 常被别人的大任务占满）。但在共享机器上，
    「永远用 7」等于把我们的实验都塞到同一张卡上，别人一忙就整轮作废
    （2026-12-01 连续几轮巡检都撞在卡 7）。这里改成按 HCU% 选最闲的一张。

    读不到 hy-smi / 解析失败就退回 default —— 选卡只是尽量避让，
    **不替代前置检查**：真正判「能不能测」的是 ab.py 的 preflight。
    """
    try:
        out = subprocess.run(["hy-smi"], capture_output=True, text=True, timeout=10)
        rows = []
        for line in (out.stdout or "").splitlines():
            parts = line.split()
            if not parts or not parts[0].isdigit() or len(parts) < 7:
                continue
            try:
                rows.append((int(parts[0]), float(parts[6].rstrip("%"))))
            except ValueError:
                continue
        if rows:
            return str(min(rows, key=lambda r: r[1])[0])
    except Exception:                                   # noqa: BLE001
        pass
    return str(default)



def _card_tol_mode(card):
    """卡声明的容差口径（contract.tolerance.vs_fp32_ref.mode），读不到返回 None。

    为什么要它：`mode: tolerance`（题面给 rtol/atol）时，**不能用 ULP 判**。
    ULP 是「同精度比较」的判据；这里是 fp32 参考 vs bf16 输出，
    同一个 bf16 误差在 0.01 处是几百 ULP、在 3.0 处是 1 ULP ——
    固定 ULP 上限必然顾此失彼（judge 里给 fp8 开 512 ULP 的先例就是这个理由）。
    题面自己声明了 atol 时，那个才是「正确」的定义。
    """
    try:
        import yaml as _y
        c = _y.safe_load((Path(card) / "contract.yaml").read_text(encoding="utf-8")) or {}
        return str(((c.get("tolerance") or {}).get("vs_fp32_ref") or {}).get("mode") or "")
    except Exception:                                   # noqa: BLE001
        return ""



def _card_max_ulp(card, default=MAX_ULP):
    """卡自己声明的 ULP 上限（contract.tolerance.vs_fp32_ref.max_ulp），没有就用默认。"""
    try:
        import yaml as _y
        c = _y.safe_load((Path(card) / "contract.yaml").read_text(encoding="utf-8")) or {}
        v = ((c.get("tolerance") or {}).get("vs_fp32_ref") or {}).get("max_ulp")
        return float(v) if v is not None else default
    except Exception:                                   # noqa: BLE001
        return default



def claim_gate(rec):
    """这条记录能不能变成「交付结论」。返回 (claimable, [reasons])。

    **只在「主张结论」的入口调用**（report / verify / adopt / close / distill），
    run 永不拒绝。这是「薄约束」的全部含义：
        约束面 = 断言面，不是动作面。
    探索期任何实验都能跑（包括用 --no-acc 快速筛方向），
    只是它产出的记录不能升级成「快了 x%」。

    三条硬门各封一个谎言：
      caliber_incomplete  封「分母漂移」——本项目最贵的一类错
      not_significant     封「跑两次看着差不多」
      accuracy_missing    封「快了但算错了」
    """
    reasons = []
    # ★ P4-B（2026-12-06）：**豁免 purpose 的记录一律不可 claim**。
    # 豁免只发生在语言/层级两轴；消融对照/校准复测的数字不是「主张」，
    # 进了 claim 就会污染冠军链与交付（attempt-64 后门：用 purpose=ablation
    # 的 ACCEPTED 记录做 claim/promote）。判据只在 purpose_policy 里。
    if _POLICY is not None and str(
            getattr(_POLICY, "purpose_of")(rec) or "") in _POLICY.EXEMPT_PURPOSES:
        reasons.append("purpose_exempt")
    cal = _record_caliber(rec)
    missing = [k for k in CALIBER_KEYS
               if _caliber_get(cal, k) in (None, "", "unstated")]
    if missing:
        reasons.append("caliber_incomplete")
    if not rec.get("significant"):
        reasons.append("not_significant")
    if not rec.get("acc_ok"):
        reasons.append("accuracy_missing")
    # 与 cmd_claim 的第五项同源：只有独立核验（第二实现/厂商库）才能声称
    # 数值正确；self-consistent-only 或缺证据一律不过。
    # 之前 claim_gate 只查三项，导致"evidence 不过也能晋升基线"（实测 2026-11-28）。
    if str(rec.get("evidence_kind") or "") not in ("independent_reference",
                                                   "vendor_library"):
        reasons.append("evidence_unverified")
    return (not reasons), reasons



def decide(base, cand, acc_base, acc_cand, tol, primary, stress_mult,
           record_mode=None, card=None):
    """返回 (decision, why)。

    decision ∈ ACCEPTED_* / REJECTED_* / INCONCLUSIVE。

    精度门分两层，**不能混**（这是本项目踩出来的坑）：
      - 主口径（primary qscale = 生产 logit 尺度）：硬门，max_abs 必须 ≤ contract 容差。
      - 压力档（更高 qscale，故意把 softmax 拉尖）：只判**相对退化的倍数**
        `cand_rel / base_rel`。拿绝对容差去判压力档是错的 —— base 自己在 qscale=10
        就有 1.55e-2，会把正确改动一起否掉。压力档只报警，报警就必须补端到端。
    """
    if "error" in cand:
        return "ERROR", cand["error"]

    # ★ 2026-12-05 WorkBuddy：不劣化硬上限（独立于 judge 的显著性判定）。
    # attempt-46：整层 dense-8x 1.118ms(7.10x)、稀疏换库 0.610ms(2.34x)，
    # 都靠 3×MAD 才判「显著变慢」；而 1.2–1.5x 的中等劣化会落 INCONCLUSIVE，
    # 于是 arm 原样重试同一路线，把整轮预算烧完（46 的 6 条 NO_GAIN 即如此）。
    # 结论：首次测量只要 ≥1.5x base，就按结构性走偏处理，不做统计辩论。
    try:
        _bms = float(base["median_ms"])
        _cms = float(cand["ms"])
    except (KeyError, TypeError, ValueError):
        _bms = _cms = 0.0
    if _bms > 0.0 and _cms / _bms >= 1.5:
        _x = _cms / _bms
        return "REJECTED_NO_GAIN", (
            "**%.1f%% 劣化（%.2fx base）≥ 1.5x 硬上限** —— 不是噪声能解释的差距，"
            "属结构性走偏（整层换库 / dense-N× / 多趟 HBM / 一次 D2H 同步）。"
            "该方向直接封，别微调；换回分段实现（gemm1 单段 __global__ 双缓冲）再测。"
            % ((_x - 1.0) * 100.0, _x))

    warns = []
    if acc_cand:
        nf = sum(r.get("nonfinite", 0) for r in acc_cand.values())
        if nf:
            return "REJECTED_ACCURACY", "出现 nonfinite（%s）" % ", ".join(
                "qscale=%s:%d" % (q, r["nonfinite"]) for q, r in acc_cand.items() if r["nonfinite"])
        p = acc_cand.get(primary)
        if p:
            # **ULP 优先**：适配器报了 max_ulp 就按它判，而不是拿固定绝对容差。
            # bf16 只有 7 位尾数，ULP 随量级变（[0.5,1) 2^-8 / [1,2) 2^-7 /
            # [2,4) 2^-6）。同一个算子输出里 0.1 和 3.0 量级的元素精度差 32 倍，
            # 用统一 max_abs 必然顾此失彼 —— 实测四个变体（含厂商 lightop）
            # 在 max_abs=2e-3 下全 FAIL，而它们的真实误差是「正好 1 ULP」的完美舍入。
            # 每卡可覆盖 ULP 上限：fp8 e4m3 只有 3 位尾数，相对 fp32 参考的误差
            # 天然是几百个 **bf16** ULP（实测 deepgemm 与 hbird 都是 511，且两者
            # 逐位相同）—— 拿 bf16 的 2 ULP 去卡 fp8 是量错东西，不是严格。
            # 卡的 contract 里声明 max_ulp 就以它为准（仍是一个硬上限，不是"不查"）。
            _ulp_max = _card_max_ulp(card, default=MAX_ULP) if card else MAX_ULP
            _mode = _card_tol_mode(card) if card else ""
            if _mode == "tolerance":
                # 题面给的是 rtol/atol：按绝对容差判，不拿 ULP 卡。
                if p.get("max_abs", 0.0) > tol:
                    return "REJECTED_ACCURACY", (
                        "主口径 qscale=%s 对 fp32 参考 max_abs=%.2e > 题面容差 %.1e"
                        % (primary, p["max_abs"], tol))
            elif p.get("max_ulp") is not None and p["max_ulp"] > _ulp_max:
                return "REJECTED_ACCURACY", (
                    "主口径 qscale=%s 对 fp32 参考 max_ulp=%.2f > %s ULP"
                    % (primary, p["max_ulp"], _ulp_max))
            if p.get("max_ulp") is None and p.get("max_abs", 0.0) > tol:
                return "REJECTED_ACCURACY", (
                    "主口径 qscale=%s 对 fp32 参考 max_abs=%.2e > 容差 %.1e"
                    % (primary, p["max_abs"], tol))
        for q, r in acc_cand.items():
            if q == primary:
                continue
            b = (acc_base or {}).get(q)
            if b and b.get("rel"):
                k = r.get("rel", 0.0) / b["rel"]
                if k > stress_mult:
                    warns.append("qscale=%s 相对退化 %.1f×（%.2e vs base %.2e）"
                                 % (q, k, r.get("rel", 0.0), b["rel"]))

    b = {"median_ms": base["median_ms"], "mad_ms": base.get("mad_ms", 0.0)}
    c = {"median_ms": cand["ms"], "mad_ms": cand.get("mad", 0.0)}
    # 显著变慢必须走拒绝分支，不能进「接受」。
    # judge() 把 significant_regression 与 significant 分开返回就是为了这件事；
    # _significant 适配回 bool 时会把两者都算 True —— 所以这里必须先判回归。
    # judge(base_median, base_mad, cand_median, cand_mad) —— 参数顺序：
    # baseline 在前。第一版传反了，导致所有「变快」都被判成 significant_regression。
    # ---- P0-1 前置门：测量模式。**必须独立于 judge()**。
    # judge() 只判噪声（MAD），判不了偏差（bias）。实测：
    #   R0 背靠背   Δ/(3×MAD) = 79 倍  ← 符号是反的
    #   ledger 隔离 Δ/(3×MAD) = 1.01 倍 ← 符号是对的
    # 符号错的口径「显著性」高 78 倍，所以模式判断不能折进显著性。
    if measure_mode is not None and record_mode is not None:
        # 只有**明确声明了**模式才做这个门。record_mode=None 表示调用方
        # 没有测量模式信息（如单元测试直调 decide）——那种情况下
        # 按未知处理会把所有判定打成 INCONCLUSIVE，等于判据把功能关掉。
        # 真实路径（cmd_run）总会传 ab.get("measure_mode")，缺了就是 "unknown"。
        _m = str(record_mode)
        if not measure_mode.claimable(_m):
            return "INCONCLUSIVE", ("测量模式=%s 不可用于主张（可筛方向）—— "
                                    "缺 measure_mode 时结论的符号都不可信" % _m)
    _verdict, _why = judge(b["median_ms"], b["mad_ms"], c["median_ms"], c["mad_ms"])
    if _verdict == "significant_regression":
        return "REJECTED_NO_GAIN", _why
    if _verdict == "noise":
        return "INCONCLUSIVE", _why
    sig, ratio, why = _significant(b, c)
    tail = ("；caveat " + "；".join(warns) + " ⇒ 压力档有退化，端到端必须验") if warns else ""
    if not sig:
        if ratio is not None and ratio < 1.0:
            return "INCONCLUSIVE", why + "（方向对但没过噪声门，别当收益写）"
        return "REJECTED_NO_GAIN", why

    maxdiff = cand.get("maxdiff")
    if maxdiff is None:
        # ab.py 不产精度字段（如 rmsnorm 的 ab.py 只测时间）。
        # **但 acc_probe 可能已经测了** —— 有 acc 结果就先信它，别直接判「没数」。
        # 原实现一到这里就返回 ACCEPTED_NO_NUMERICS，于是 acc_probe 白测：
        # 精度通道接上了，判定却从不看它。这是「接了但没接上」的又一例。
        # 实测（2026-11-25）：acc.json 里明明有 max_ulp=1.0，记录仍写 acc_ok=False。
        if acc_cand:
            pr = acc_cand.get(primary) or next(iter(acc_cand.values()), {})
            ulp = pr.get("max_ulp")
            cos = pr.get("cosine")
            mabs = pr.get("max_abs")
            if ulp is not None:
                if ulp == 0.0:
                    return "ACCEPTED_BITEXACT", (
                        "显著加速 %.1f%%，acc_probe 报 0 ULP（逐位一致）%s"
                        % (-cand.get("delta_pct", 0.0), tail))
                return "ACCEPTED_NUMERICS", (
                    "显著加速 %.1f%%，acc_probe 实测最差 %.2f ULP（≤%d）、cosine=%.7f%s"
                    % (-cand.get("delta_pct", 0.0), ulp, int(MAX_ULP),
                       cos if cos is not None else 1.0, tail))
            # ★ 2026-12-05：**不是所有算子都该用 ULP 判**。
            #
            # bf16/fp16 输出只有 8/10 位尾数，1 ULP 相对差就是 0.4%；对这类实现
            # 报「423 ULP」既不是错也不是退化，而是量纲错了。原实现只认 `max_ulp`，
            # 于是只报 `max_abs`+`cosine` 的适配器（按 contract 的**绝对容差**判）
            # 测了也白测 —— 判定照样落回 ACCEPTED_NO_NUMERICS。
            #
            # 现在接受 `max_abs`（有 cosine 更好），由调用方的契约容差裁决。
            # 判据不放宽：没有容差信息时仍不当「一致性」用。
            if mabs is not None and tol:
                _tol = float(tol)
                _cs = cos if cos is not None else 1.0
                if float(mabs) <= _tol:
                    return "ACCEPTED_NUMERICS", (
                        "显著加速 %.1f%%，acc_probe 实测 max_abs=%.2e（≤契约容差 %.1e）、"
                        "cosine=%.7f%s"
                        % (-cand.get("delta_pct", 0.0), float(mabs), _tol, _cs, tail))
                return "REJECTED_ACCURACY", (
                    "快 %.1f%% 但 max_abs=%.2e > 契约容差 %.1e ⇒ 数值不过，不许采纳"
                    % (-cand.get("delta_pct", 0.0), float(mabs), _tol))
        # 真的一条精度数都没有 —— 保持原判：不许把「没测」读成「一致」。
        return "ACCEPTED_NO_NUMERICS", (
            "显著加速 %.1f%%，但**本卡未产出精度字段**（ab.py 不返回 maxdiff，"
            "acc_probe 也无结果）⇒ 不能声称逐位一致，必须另行过正确性门（done_when）%s"
            % (-cand.get("delta_pct", 0.0), tail))
    if maxdiff == 0.0:
        return "ACCEPTED_BITEXACT", "显著加速 %.1f%%，且输出逐位一致%s" % (-cand.get("delta_pct", 0.0), tail)
    return "ACCEPTED_NUMERICS", ("显著加速 %.1f%%，但**非逐位一致**（maxdiff=%.2e）⇒ 必须过端到端质量门%s"
                                 % (-cand.get("delta_pct", 0.0), maxdiff, tail))



def judge(base_median, base_mad, cand_median, cand_mad,
          noise_cutoff=0.05, k=3.0):
    """**唯一的显著性与噪声判定实现**。文档和代码都指向这一个函数。

    返回 (verdict, reason)。verdict ∈
        "noise"                 噪声过大，本轮不可信（不决策，重跑）
        "significant"           候选显著更快
        "significant_regression"候选显著更慢 —— **比无效更强的证伪信号**
        "insignificant"         差异在噪声内

    三条设计决定，每条都有代价：
      ① 噪声尺度用 **baseline 的 MAD**。用候选自身 MAD 会「越快越容易判显著」：
         优化后耗时降、MAD 可能也降，3×MAD 门槛跟着变小——那是自欺。
      ② `noise_cutoff`：baseline 的 MAD/median > 5% 直接判 noise。
         此时任何 delta 都不可信，判了也是在噪声上做决策。
      ③ `significant_regression` 单列出来，不许并进 significant。
         一个让算子变慢的改动，和让算子变快的改动，在 EV 衰减里必须是两种处理。
    """
    if not base_median or not cand_median:
        return "noise", "缺少数值（base=%r cand=%r）" % (base_median, cand_median)
    base_mad = base_mad or 0.0
    cand_mad = cand_mad or 0.0
    rel = base_mad / base_median
    if rel > noise_cutoff:
        return "noise", ("baseline MAD/median=%.1f%% > %.0f%%，本轮不可信（重跑而不是决策）"
                         % (rel * 100, noise_cutoff * 100))
    delta = abs(cand_median - base_median)
    thr = k * max(base_mad, cand_mad)
    if delta <= thr:
        return "insignificant", ("|Δ|=%.3g ≤ %.0f×max(MAD)=%.3g（噪声内）"
                                 % (delta, k, thr))
    if cand_median < base_median:
        return "significant", ("显著加速 %.1f%%（|Δ|=%.3g > %.0f×MAD=%.3g）"
                               % ((1 - cand_median / base_median) * 100, delta, k, thr))
    return "significant_regression", ("**显著变慢 %.1f%%**（|Δ|=%.3g > %.0f×MAD=%.3g）"
                                      "—— 该方向不仅无效且有害"
                                      % ((cand_median / base_median - 1) * 100, delta, k, thr))



def _significant(base, cand, k=3.0):
    """(significant, ratio, why) —— **委托给 judge()，不再自己算一套**。

    原先这里内联了一份 3×MAD 逻辑，与 decide() 里的那份是两份独立实现。
    两份实现意味着「文档说显著、代码说不显著」这种情况迟早发生（评审指出）。
    现在唯一实现是 judge()，本函数只是把它适配成 (bool, ratio, why) 的旧签名。
    """
    b, bmad = base["median_ms"], base.get("mad_ms", 0.0) or 0.0
    c, cmad = cand["median_ms"], cand.get("mad_ms", 0.0) or 0.0
    if not b or not c:
        return False, None, "缺少数值"
    verdict, why = judge(b, bmad, c, cmad, k=k)
    return verdict in ("significant", "significant_regression"), (c / b), why



# 天花板 → 允许的动作类。这是 op-constrain 的替代：约束来自 roofline 的 verdict，
# 不是来自一个不存在的 skill。判据：天花板决定了「哪一类改动可能有效」。
# 单一真源（与 atlas 的 ceiling.bound 词表对齐）：
#   atlas 卡里 26 张写 bandwidth、13 张写 mixed、13 张写 compute、1 张写 latency。
#   loop.py 原先只认 memory/compute/latency —— 39 张卡的词不在表里，
#   而 load_allowed_actions 对未知 bound **静默 return None（= 不拦）**，
#   等于天花板约束在多数卡上失效。这是「薄约束在最后一步漏了」的重演。
BOUND_ALIASES = {
    "bandwidth": "memory",   # atlas 的写法
    "memory": "memory",
    "compute": "compute",
    "latency": "latency",
    "mixed": "mixed",
    "launch": "launch",
}


BOUND_ACTIONS = {
    # 访存受限：只有减字节的改动有意义；调 tile/提高发射率都是白费
    "memory": {"reduce-bytes", "improve-locality", "reuse-across-iter"},
    # 混合受限：两类都可能有意义，放行全集（由 plan.py 的 EV 排序决定）
    "mixed": {"reduce-bytes", "improve-locality", "reuse-across-iter",
              "reduce-flops", "raise-issue-rate", "precision-drop",
              "pipeline-depth", "raise-concurrency"},
    # launch 受限：融合是唯一有效手段
    "launch": {"reduce-bytes", "raise-concurrency"},
    # 算力受限：只有减 FLOP 或提高发射率有意义；减字节没用（已经不是在等数据）
    "compute": {"reduce-flops", "raise-issue-rate", "precision-drop"},
    # 依赖链/并发受限：改流水线与驻留，不是改 tile 大小
    "latency": {"pipeline-depth", "raise-concurrency", "persistent-dispatch"},
}



def load_allowed_actions(card):
    """读卡片的天花板判定，映射成允许的动作类集合。

    产物来源：`<卡>/roofline.json` 里的 `bound` 字段（由 op-roofline 的
    derive.py 产出）。卡里没有这个文件时返回 None —— **不校验**，
    因为不是每张卡都做过 roofline 分析；但有就必须遵守。
    """
    p = card / "roofline.json"
    if not p.is_file():
        return None, None
    d = _CARD.load_roofline(card)
    bound = d.get("bound")
    if not bound:
        return None, "roofline.json 缺 bound 字段"
    canon = BOUND_ALIASES.get(str(bound))
    if canon is None:
        # **fail-closed**：未知 bound 不许静默放行。
        # 第一版 return None 让「不拦」和「拿不到」无法区分，
        # 39 张卡的 bandwidth/mixed 因此全部绕过了天花板约束。
        return None, "未知 bound=%r（只允许 %s）" % (bound, sorted(BOUND_ALIASES))
    allowed = BOUND_ACTIONS.get(canon)
    if allowed is None:
        return None, "bound=%r 已归一为 %r 但 BOUND_ACTIONS 里没有" % (bound, canon)
    return set(allowed), canon
