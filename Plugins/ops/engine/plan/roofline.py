# -*- coding: utf-8 -*-
"""分析层：roofline 自洽/状态、PMC 读数、analyze 命令、方向出题。

P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from plan.common import (_DERIVE_PY,
    _REPO,
    _command,
    _load,
    _need,
    _q,
    _read_json,
    _rel)
from plan.preflight import (implementable_variants)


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
