# -*- coding: utf-8 -*-
"""signals —— 采信号：把「判断需要哪些通用事实」集中取一次。

## 为什么单独一个模块

`scripts/tools/explore.py` 原来的 600 行里，前面 330 行全是**采数**（跑 derive 模型、
读 runs/loop 的已达成耗时、扫 _common.py 找已实现变体、数方向预算、
读 surfaces 白名单），后面才是「信号 → 候选」的规则。两者混在一个文件里的
后果是：想知道「这张卡为什么没出候选」，只能把整个文件读一遍。

拆开之后职责变成一句话：
  · **probe**：取事实。取不到的项显式记 None + 原因，**绝不猜一个数**。
  · **propose**：消费事实，产出候选。每条都必须能回答「看到什么 / 指向哪个
    攻击面 / 为什么 / 怎么验收」。

## 纪律

本模块不产出候选、不做判定。它唯一允许的"判断"是「这个信号有没有取到」。
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path

REPO_ROOT = next((p for p in Path(__file__).resolve().parents if (p / ".git").exists()),
                 Path(__file__).resolve().parents[1])

_ENGINE_DIR = Path(__file__).resolve().parent

# `python3 -I scripts/tools/explore.py` 时脚本目录是 scripts/，engine/ 不在 sys.path 上，
# 所以 `import _loader` 之前要先把 engine/ 放进去（按路径加载本模块时同理）。
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

from _loader import sibling as _sibling  # noqa: E402


def _engine(name):
    """按路径加载 engine/ 下的兄弟模块（key `_ops_engine_<name>`）。"""
    return _sibling(name)


card = _engine("card")
floor = _engine("floor")

SKILLS = REPO_ROOT / "Plugins/ops/skills"
SURFACES = SKILLS / "auto-iteration/references/surfaces.yaml"

# 方向白名单兜底：surfaces.yaml 读不到时用这份（与 2026-11-27 的仓库内容一致）。
# 为什么需要兜底而不是直接报错：这张表是**知识**，卡片的正确性不该依赖它是否
# 可读；但表在的时候必须以表为准（见 load_surfaces 的返回）。
SURFACES_FALLBACK = (
    "occupancy", "grid-tail", "prefetch-depth", "barrier-width", "layout-pack",
    "table-miss", "fusion-boundary", "precision-drop", "split-k", "gather-path",
    "cross-lane-fold", "slc-policy", "prefetch-depth-isa", "vmem-vector-width",
    "mls-path", "lds-read-form", "epilogue-expansion",
)


def load_surfaces():
    """可用的攻击面 id 列表。表读不到才用兜底（兜底也会被打印出来）。

    只要 id 的调用方用这个（`explore.py` 等）；需要 `level` / `class` /
    `transform` 的用 `load_surfaces_detail()`。
    """
    d = card.read_yaml(SURFACES, {})
    ss = d.get("surfaces") if isinstance(d, dict) else d
    out = [s.get("id") for s in ss or [] if isinstance(s, dict) and s.get("id")]
    return out or list(SURFACES_FALLBACK)


def load_surfaces_detail() -> list:
    """攻击面**完整条目**（id / level / class / transform / legality …）。

    ## 为什么需要（2026-12-04）

    生成侧要把 surface 变成候选，而候选必须带 `level`（P0–P4）——
    `load_surfaces()` 只返回 id，level 在这一处被丢掉了，
    于是「按层调度」在生成侧就断了（全仓候选 level 分布曾是 {None:75, P0:5}）。

    返回 list[dict]；表读不到返回 []（**不编兜底** —— 兜底没有 level，
    编一套假的 level 分布比没有更糟）。
    """
    d = card.read_yaml(SURFACES, {})
    ss = d.get("surfaces") if isinstance(d, dict) else d
    return [dict(s) for s in (ss or []) if isinstance(s, dict) and s.get("id")]


_MM_MOD = None


def _claimable_mode(mode) -> bool:
    """口径能不能 claim —— 调 `scripts/tools/measure_mode.py::claimable`（唯一真源）。

    与 `loop._claimable_mode` / `nextstep._claimable_mode` 同语义，**三处必须一起改**。
    本模块被 explore/propose 按路径加载，不能 import loop（会拖起整套引擎）。
    """
    global _MM_MOD
    m = str(mode or "")
    try:
        if _MM_MOD is None:
            import importlib.util as _ilu
            p = Path(__file__).resolve().parents[3] / "scripts" / "tools/measure_mode.py"
            if not p.is_file():
                raise FileNotFoundError(str(p))
            spec = _ilu.spec_from_file_location("_mm_for_signals", str(p))
            mod = _ilu.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _MM_MOD = mod
        return bool(_MM_MOD.claimable(m))
    except Exception:                                 # noqa: BLE001
        return m == "event_isolated"


def _rec_shape_name(rec):
    """记录属于哪个形状（`pub-2048` 这种档位名）。**与 `nextstep.rec_shape_name`
    同语义，改一处必须改两处。**

    为什么不直接 `import nextstep`：本模块被 `scripts/tools/explore.py` 按路径加载，
    而 nextstep 会拖起整套引擎依赖（含 torch）；只为读一个字段不值。仓库里
    `distill_knowledge._shape_of` / `scripts/brief.py` 也各有一份同逻辑副本。

    账本里的 `shape` 有两种历史格式，都必须认：
      · 字符串（2026-12-03 `e7757e7` 之后的写侧格式）：`'pub-2048'`；
      · dict（之前的旧记录）：`{'_name': 'pub-2048', 'shape': ...}`，优先 `_name`。
    """
    s = rec.get("shape")
    if isinstance(s, dict):
        for k in ("_name", "shape"):
            if s.get(k):
                return str(s[k])
        return ""
    return str(s or "")


def achieved_us(card_dir, shape=None):
    """从 runs/loop/*.jsonl 里取**已达到**的最小耗时（微秒）。没有就 None。

    只认 `measure_mode=event_isolated` 或未标注的记录：`back_to_back` 口径
    永远不可 claim（见 loop.py 的口径说明），拿它算达成率等于自己骗自己。

    `shape` 按档位名过滤（两种 `shape` 格式都认，见 `_rec_shape_name`）；
    旧实现只读 dict 的 `shape` 键，字符串记录一进来就 `AttributeError`。
    """
    best = None
    for d in card.load_roofline_measurements(card_dir):
        if shape and _rec_shape_name(d) not in ("", shape):
            continue
        # ★ 2026-12-04 修：口径判据调 measure_mode.claimable()（唯一真源）。
        # 原来只认 isolated/unknown，把本卡 150 条 event_batched 记录全忽略 →
        # `achieved_us` 返回的是**历史 isolated 的** 182.4µs，
        # 与 agent 刚跑出来的 batched 数不是一回事 → 达成率失真。
        # `unknown`/`None`（未标注）仍然放行：老记录没有这个字段，不该被一刀切掉。
        _mode = str(d.get("measure_mode"))
        if _mode not in ("unknown", "None", "") and not _claimable_mode(_mode):
            continue
        for k in ("cand_ms", "base_ms"):
            v = d.get(k)
            if isinstance(v, (int, float)) and v > 0:
                us = float(v) * 1000.0
                best = us if best is None else min(best, us)
    return best


def direction_budget(card_dir):
    """每个方向还剩几次预算（2 次封方向）。返回 {direction: 剩余次数}。

    注意这里数的是 `candidates[].status == refuted`，与 loop.py 的
    `direction_table` 数 `directions[].refutes` 是两个来源。这个不一致是
    **既有的**（见组件报告），本模块只做只读统计，不在这里悄悄改口径。
    """
    d = card.load_candidates(card_dir)
    refutes = {}
    for c in d.get("candidates") or []:
        if not isinstance(c, dict):
            continue
        k = c.get("direction")
        if k:
            refutes.setdefault(k, 0)
            if str(c.get("status")) == "refuted":
                refutes[k] += 1
    return {k: int(d.get("direction_budget", 2)) - v for k, v in refutes.items()}


def available_variants(card_dir):
    """这张卡现在**已实现**的变体名。三级回退，都拿不到就返回 (None, 原因)。

    为什么要三级：`_common.VARIANTS` 是最干净的，但实测 9 张卡里只有一部分导出它
    （op-flash-mla 就没有——它靠 `get_runner` 里的 `if name == "flash_mla"` 分派）。
    没有变体清单，"先量一次基线"这条候选就写不出来，而它恰恰是空白卡唯一的破局点。
    """
    card_dir = Path(card_dir)
    common = card_dir / "_common.py"
    if common.is_file():
        src = common.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^VARIANTS\s*=\s*\(([^)]*)\)", src, re.M)
        if m:
            got = [x.strip().strip("'\"") for x in m.group(1).split(",")]
            got = [x for x in got if x]
            if got:
                return got, "来自 _common.VARIANTS"
        # 启发式：从 get_runner 的分派分支里抽名字
        got = []
        for pat in (r'name\s*==\s*"([^"]+)"', r'name\s+in\s*\(([^)]*)\)'):
            for hit in re.finditer(pat, src):
                if hit.group(1):
                    got.extend(x.strip().strip("'\"") for x in hit.group(1).split(","))
        got = [g for g in dict.fromkeys(got) if g and g != "name"]
        if got:
            return got, "来自 _common.py 的 runner 分派分支（启发式）"
    ab = card_dir / "bench" / "ab.py"
    if ab.is_file():
        m = re.search(r'DEFAULT_BASE\s*=\s*"([^"]+)"',
                      ab.read_text(encoding="utf-8", errors="replace"))
        if m:
            return [m.group(1)], "只拿到 bench/ab.py 的 DEFAULT_BASE"
    return None, "找不到已实现的变体清单（_common.VARIANTS / runner 分派 / ab.py 都没有）"


@dataclass
class Signals:
    """`collect()` 的取数结果 —— **类型化对象，不是裸 dict**。

    ## 为什么改成对象（2026-12-04 业主指出）

    原来是 35 处 `sig["x"] = ...` 写入 + 40 处 `sig.get("x")` 读取的裸 dict：
      · 字段名拼错**不报错**，静默读成 None —— 今天实测到多处
        （`ceiling_us` vs `ceiling`、`geometry` 铺平 vs 嵌套），
        全都是「读不到 → 以为没有 → 流程停下」，而**每一步 exit 0**；
      · 字段集合靠约定，没有地方能列出「这个 sig 到底有哪些字段」。

    ## 与对外契约的关系

    `explore --json` 的 `signals` 字段名**是契约**（测试与 agent 都在读）。
    所以 `to_dict()` 只需输出**非 None** 的字段 —— 与旧 dict「写过才有」
    的行为一致（旧代码从不写 None 到 dict 里，除少数显式 None 分支）。

    ## 兼容

    `__getitem__` / `get` 保留：`propose.py` / `explore.py` 现在仍按
    `sig["x"]` 读，逐处改成属性访问可以后做，**不阻塞今天的目标**。
    但**新代码一律用属性**，dict 协议只作为过渡。
    """
    card: str = ""
    shape: str = None

    roof: dict = None
    floors_us: dict = None
    ceiling_us: float = None
    bound: str = None
    floor_src: str = None
    floor_basis: str = None
    floor_advice: str = None

    ctas: int = None
    cta_per_cu: float = None
    rounds: int = None
    lds_ratio: float = None
    lds_ok: bool = None
    serial_chain: object = None

    achieved_us: float = None
    achieved_from: str = None
    best_record_us: float = None
    efficiency: float = None

    peak_gbs: float = None
    achieved_gbs: float = None

    gate: object = None
    remaining: float = None
    bound_gap: float = None
    serial_ratio: float = None
    budget: object = None
    surfaces: list = field(default_factory=list)
    variants: list = field(default_factory=list)
    variants_src: str = None
    missing: list = field(default_factory=list)

    def to_dict(self) -> dict:
        """序列化 —— **只输出非 None 的字段**（与旧 dict「写过才有」一致）。

        列表字段（surfaces/variants/missing）**总是输出**，因为旧代码
        无条件给它们赋值（哪怕是空 list）。
        """
        _ALWAYS = ("card", "shape", "surfaces", "variants", "missing")
        out = {}
        for f_ in fields(self):
            k = f_.name
            v = getattr(self, k)
            if k in _ALWAYS or v is not None:
                out[k] = v
        return out

    # ---- dict 协议（过渡期兼容；新代码请用属性）
    def __getitem__(self, k):
        try:
            return getattr(self, k)
        except AttributeError:
            raise KeyError(k) from None

    def get(self, k, default=None):
        return getattr(self, k, default)

    def __contains__(self, k):
        return hasattr(self, k)


def collect(card_dir, shape):
    """把判断需要的通用事实集中取一次。取不到的项显式记 None + 原因。

    返回的 dict 就是 `explore --json` 里的 `signals`，字段名是**对外契约**
    （测试与 agent 都在读 `signals.roof` / `signals.achieved_us` / `signals.missing`）。

    地板只在这里取一次（`floor.resolve`），不再「先试 derive、失败再起子进程
    调 floor.py」—— 那个顺序现在是 engine/floor.py 里的唯一实现。
    """
    card_dir = Path(card_dir)
    sig = Signals(card=card_dir.name, shape=shape)
    fl = floor.resolve(card_dir, shape, sources=("derive", "atlas"))
    # `roof` 保留 derive 的**原始 JSON**：propose 要用几何量（ctas/rounds/lds/
    # serial_chain），Floor 只给了统一视图。
    roof = fl.detail if fl.source == "derive" else None
    sig.roof = roof
    # 输出的来源标签沿用旧名：`derive.py` = 算子模型，`floor.py` = 按访问模式算的
    # 通用地板（现在的实现在 engine/floor.py 的 atlas 分支）。改字会打断既有的
    # 对账脚本与验收基线，而这两个名字指的是**层**，不是文件名。
    sig.floor_src = "derive.py" if roof else None
    if roof is None:
        if fl.source == "atlas":
            d = fl.detail
            sig.floor_src = "floor.py"
            sig.bound = d.get("binding")
            sig.ceiling_us = d.get("t_floor_us")
            sig.achieved_us = d.get("t_actual_us")
            sig.efficiency = d.get("utilization")
            sig.gate = d.get("gate")
            sig.remaining = d.get("remaining")
            sig.floor_advice = d.get("advice")
            sig.achieved_gbs = d.get("achieved_gbs")
            sig.peak_gbs = d.get("denominator_gbs")
            sig.floor_basis = d.get("basis")
        else:
            # 一个来源都没取到：把「哪个来源、为什么」逐条摊开。
            sig.missing.extend(fl.missing)
    sig.surfaces = load_surfaces()
    sig.variants, sig.variants_src = available_variants(card_dir)
    # **不要用 runs/loop 的最小值覆盖 floor 给的 t_actual**：floor 的达成率
    # 分母是 atlas 卡的 t_actual_us，两者必须是同一次测量，否则同一句话里
    # 会出现"达成率 18%（617.4µs vs 地板 116.4µs）"这种自相矛盾的输出
    # （116.4/617.4=18.9%，116.4/629.6=18.5%）。实测 2026-11-28。
    _best_record = achieved_us(card_dir, shape)
    sig.best_record_us = _best_record
    if sig.get("achieved_us") is None:
        sig.achieved_us = _best_record
        sig.achieved_from = "runs/loop"
    else:
        sig.achieved_from = "atlas"
    sig.budget = direction_budget(card_dir)

    if roof:
        fl_us = roof.get("floors_us") or {}
        # ★ 2026-12-04 修：`grouped_gemm` **不输出 `floors_us`**（只有
        # `binding_evidence`）→ 下面的「地板 内存 0.0µs / 算力 0.0µs」是
        # 假地板（不是模型没给，是没接线）。能从它自己的数拼出来就拼；
        # 拼不出就保持空（= 算不出，而不是 0）。
        if not fl_us:
            fl_us = _floors_from_roof(roof)
        # ★ 2026-12-04 修：derive 的几何量是**平铺**在顶层（`ctas` / `waves` /
        # `resident_ctas_per_cu` …），不是嵌套在 `geometry` 里。只读嵌套会让
        # `signals` 的几何全为 None → propose 说「没有 cta/cu、rounds、lds」
        # → 一条候选都出不了（实测 attempt-9）。
        # 两种都认：新格式（平铺）优先，老格式（嵌套）兜底。
        geo = roof.get("geometry") or {}
        if not geo:
            geo = {k: roof.get(k) for k in
                   ("ctas", "launch_ctas", "cta_per_cu", "cta_per_cu_block",
                    "launch_cta_per_cu", "rounds", "waves", "lds_bytes",
                    "lds_ratio", "lds_ok", "serial_chain")
                   if roof.get(k) is not None}
        sig.floors_us = fl_us
        sig.bound = roof.get("cost_bound") or roof.get("bound")
        # ★ 2026-12-04 修：derive 的地板是 **`ceiling`（dict，TF 口径）**，
        # 不是 `ceiling_us`。与 `floor._from_derive` 同一处 schema 不一致 ——
        # 那修了，这里没修，于是 `signals.ceiling_us` 恒 None →
        # propose 判「地板 0.0µs」→ explore 出不了题。
        # 换算： µs = flops / (tf × 1e12) × 1e6（只取当前网格上限，不外推）
        _cu = roof.get("ceiling_us")
        if _cu is None:
            _ce = roof.get("ceiling")
            _tf = _ce.get("max_tf_at_current_grid") if isinstance(_ce, dict) else None
            _fp = roof.get("flops")
            if (isinstance(_tf, (int, float)) and not isinstance(_tf, bool)
                    and _tf > 0 and isinstance(_fp, (int, float)) and _fp > 0):
                _cu = _fp / (_tf * 1e12) * 1e6
        sig.ceiling_us = _cu
        sig.peak_gbs = roof.get("bandwidth_gbs")
        sig.ctas = geo.get("ctas")
        sig.cta_per_cu = geo.get("cta_per_cu")
        sig.rounds = geo.get("rounds")
        sig.lds_ratio = geo.get("lds_ratio")
        # grouped_gemm 只给 `context.launch.lds_per_cta_kb`：换算成「占每 CU
        # LDS 的比例」，规则 4（lds-read-form）才判得出来。换算不出就留 None。
        if sig.lds_ratio is None:
            sig.lds_ratio = _lds_ratio_from_roof(roof)
        sig.lds_ok = geo.get("lds_ok")
        if sig.lds_ok is None and sig.lds_ratio is not None:
            sig.lds_ok = sig.lds_ratio <= 0.80      # 与规则 4 的阈值同源
        sig.serial_chain = geo.get("serial_chain")
        mem, comp = fl_us.get("memory"), fl_us.get("compute")
        overlap, serial = fl_us.get("overlap"), fl_us.get("serial")
        sig.serial_ratio = (serial / overlap) if overlap and serial else None
        sig.bound_gap = (min(mem, comp) / max(mem, comp)) if mem and comp else None
        ach, ceil = sig.achieved_us, sig.ceiling_us
        sig.efficiency = (ceil / ach) if (ach and ceil) else None
        rem = geo.get("rounds")  # 只为保持字段存在，真正的剩余空间由 floor.py 给
        sig.gate = sig.gate if sig.gate is not None else (None if rem is None else sig.get("gate"))
    return sig


def _floors_from_roof(roof):
    """derive 产物里**没有 `floors_us`** 时，从它自己的数里拼出四条地板。

    ## 为什么需要（2026-12-04 实测）

    `explore` 对 `grouped_gemm` 模型打印「地板 内存 0.0µs / 算力 0.0µs …」——
    因为该模型的 `to_roofline_json` 只输出 `binding_evidence`
    （`compute_floor_us` / `padding_floor_us` / `grid_floor_us` /
    `occupancy_floor_us`）与 `gap_evidence.memory.bytes_model`，**没有**
    sparse_mla 风格的 `floors_us{memory,compute,overlap,serial}`。
    `_roof_block` 读 `sig.floors_us` → 空 dict → `.get(k, 0)` → 0.0。

    三条地板全都在产物里，只是没接线；这里按 derive 的口径换算，
    **不发明数字**：
      · compute = `binding_evidence.compute_floor_us`（flops / 同形状可达）
      · memory  = 必要字节 / 同口径实测带宽（与 `gap_evidence.memory` 同一算法）
      · overlap = max(memory, compute)   —— derive 的 overlap 定义
      · serial  = memory + compute       —— derive 的 serial 定义
    任一条凑不齐就返回空 dict（保持「算不出」而不是「0」）。

    这与 `op-roofline/models/grouped_gemm.py::_three_axis_gaps` 里 Δm 的
    建模口径同源（读 1870 / 写 1692 GB/s，constants.yaml 实测档）。
    """
    ev = (roof or {}).get("binding_evidence") or {}
    comp = ev.get("compute_floor_us")
    mem = None
    gmem = ((roof or {}).get("gap_evidence") or {}).get("memory") or {}
    bm = gmem.get("bytes_model") or {}
    den = (gmem.get("denominator") or {}).get("gbps") or {}
    try:
        rb, wb = bm.get("read"), bm.get("write")
        r_bw, w_bw = den.get("read"), den.get("write")
        if rb and wb and r_bw and w_bw:
            mem = rb / (float(r_bw) * 1e3) + wb / (float(w_bw) * 1e3)
    except (TypeError, ValueError):
        mem = None
    if mem is None or comp is None:
        return {}
    return {"memory": mem, "compute": comp,
            "overlap": max(mem, comp), "serial": mem + comp}


def _lds_ratio_from_roof(roof):
    """`context.launch.lds_per_cta_kb` ÷ constants.yaml 的每 CU LDS（KB）。

    grouped_gemm 把 LDS 放在上下文里（没有平铺 `lds_ratio`），而 surfaces 的
    `lds-read-form` / `occupancy` 判据要的正是这个比值。读不到常量就返回 None。
    """
    kb = (((roof or {}).get("context") or {}).get("launch") or {}).get("lds_per_cta_kb")
    if not isinstance(kb, (int, float)) or isinstance(kb, bool) or kb <= 0:
        return None
    lds = _constant("compute", "lds_per_cu", "value")
    if not isinstance(lds, (int, float)) or lds <= 0:
        return None
    # constants.yaml 的 unit 是 KB（value=64）；derive 的 lds_per_cta_kb 也是 KB，
    # 两边同单位，直接相除 —— **不要再乘 1024**（本函数第一版这么写，得到
    # lds_ratio=1024.0，规则 4 因此恒触发）。
    return float(kb) / float(lds)


_CONST_CACHE = {}


def _constant(section, key, field):
    """读 `op-roofline/constants.yaml` 的一个数；读不到返回 None（不猜）。"""
    ck = (section, key, field)
    if ck in _CONST_CACHE:
        return _CONST_CACHE[ck]
    val = None
    try:
        p = SKILLS / "op-roofline" / "constants.yaml"
        d = card.read_yaml(p, {})
        node = (d.get(section) or {}).get(key)
        if isinstance(node, dict):
            val = node.get(field)
    except Exception:                                    # noqa: BLE001
        val = None
    _CONST_CACHE[ck] = val
    return val


def pick_shape(card_dir, shape=None):
    """没给档位时挑一个：优先 decode 里工作量最大的（信号更容易暴露问题），
    其次第一个。shapes.yaml 为空返回 None。"""
    shp = card.load_shapes(card_dir)
    if shape:
        return shape
    if not shp:
        return None
    return sorted(shp, key=lambda k: (0 if k.startswith("decode") else 1, k))[0]
