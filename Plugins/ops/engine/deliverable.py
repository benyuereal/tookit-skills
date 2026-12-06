#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""交付物（results/bench_std.json）+ impl 契约。

两件事绑在一起是因为它们互相定义：交付物里的 `impl` 字段必须指向一个
**真实存在、可 import、入口签名对**的实现，而这个校验正是本模块的核心。
拆开就会重现「交付物与实现两套说法」的老问题。

`_CARD`/`load_candidates`/`REPO_ROOT` 都从 `_loader`/`card` 兄弟模块取 ——
loop.py 里这三个是模块全局，搬出来必须显式依赖（不能反向 import loop，
那会循环）。
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))       # engine/
from _loader import REPO_ROOT, sibling  # noqa: E402


def _purpose_policy():
    """P4-B：purpose 豁免的判据源（engine/purpose_policy.py）。缺失返回 None。"""
    try:
        return sibling("purpose_policy")
    except Exception:                                    # noqa: BLE001
        return None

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


def _card_mod():
    return sibling("card")


BENCH_STD_NOTE = (
    "本文件的数字来自 loop.py run 调起的 bench/ab.py（GPU event，口径见 detail.measure_mode）。"
    "**由引擎生成** —— 手写的同形状文件不满足这条链路的可复现契约。")


def _bench_std_note(mode):
    """note 必须跟随实际口径 —— 写死 event_isolated 会与字段自相矛盾
    （DISPATCH-17 实测：measure_mode=event_batched 而 note 写 isolated）。"""
    m = str(mode or "unknown")
    return BENCH_STD_NOTE + "本次 measure_mode=%s。" % m


def _shape_name_of(card, params):
    """按 params 反查卡里 `shapes.yaml` 的形状名（uuid）。

    为什么需要：ab.py 的 shape 有时只有 params 没有名字，`write_bench_std`
    原先只能退回 `"default"` —— 而 opbench 的 `uuid` 必须与题目一致，
    `default` 会让交付物被判"形状不符"（2026-11-29 实测 C 臂那两份就是）。
    """
    try:
        d = _CARD.read_yaml(card / "shapes.yaml", {})
    except Exception:                                        # noqa: BLE001
        return None
    for name, v in (d or {}).items():
        if isinstance(v, dict) and dict(v.get("params") or {}) == dict(params or {}):
            return str(name)
    return None


def _impl_rel_ok(cand, card):
    """这个相对路径能不能被 **harness** 解析？

    ## 为什么单独一个函数（2026-12-03 轮3 实测 r2）

    harness 的 `enforce_accuracy` 按 **cwd（= attempt 根）** 解析 `impl` 路径：
        p = Path(cwd) / impl_path
    而引擎自己的 `_resolve_impl_file` 按 卡根 / cwd / 仓库根 找。

    臂内两者**不一致**：`baselines/impl.py` 在卡根能找到（校验通过），
    但从 attempt 根解析不到（harness 判「impl 文件不存在」）。

    所以臂内必须按 attempt 根的语义校验。
    """
    try:
        in_arm = not (Path(REPO_ROOT) / ".git").exists()
    except OSError:
        in_arm = False
    if in_arm:
        try:
            return (Path(REPO_ROOT).parent / str(cand)).is_file()
        except (OSError, ValueError):
            return False
    return _resolve_impl_file(card, cand) is not None


def _same_file_sha_in_card(path, card):
    """卡内有没有和 `path` **内容完全相同**的 .py？有就返回那份（可导入）。

    ## 为什么（2026-12-03 轮 2 实测 rep10）

    agent 常把卡内 `baselines/impl.py` 拷成 `scripts/impl_b.py` 再改一点。
    拷贝件保留 `import kernels`，但 kernels 只在 `baselines/` —— harness 精度门
    只把 impl 所在目录加 sys.path → `ModuleNotFoundError: No module named 'kernels'`。

    内容完全相同的拷贝件 → 直接用卡内原件（兄弟依赖就在旁边，导得进）。
    """
    try:
        import hashlib as _h
        src = Path(str(path))
        if not src.is_file():
            return None
        want = _h.sha256(src.read_bytes()).hexdigest()
        card_p = Path(str(card))
        if not card_p.is_dir():
            return None
        for f in card_p.rglob("*.py"):
            try:
                if not f.is_file() or f.resolve() == src.resolve():
                    continue
                if _h.sha256(f.read_bytes()).hexdigest() == want:
                    return f
            except OSError:
                continue
    except (OSError, ValueError):
        return None
    return None


def _agent_impl_candidates(cwd=None, card=None):
    """扫 agent 自己写的实现文件，返回 [(Path, entry, nargs)]。

    ## 为什么（2026-12-03 实测 rep7）

    agent 自造变体（`impl-b`）不在卡的 `VARIANTS` 里 → `get_runner` 抛错 →
    引擎落回 `_common.py:get_runner`（工厂）→ harness 精度门 TypeError。

    但 agent **确实写了自己的实现**（跑得出 0.1775 ms）。所以要找它：
    cwd / cwd/scripts 下的 `impl*.py` / `kernels*.py`，AST 取顶层函数，
    参数个数 ≥4 的视为算子入口（x, gate_w, w1, w3, w2 是 5 个）。
    """
    import ast as _ast
    bases = []
    try:
        bases.append(Path(str(cwd or Path.cwd())).resolve())
    except (OSError, ValueError):
        pass
    for b in list(bases):
        bases.append(b / "scripts")
    card_r = None
    if card is not None:
        try:
            card_r = Path(str(card)).resolve()
        except (OSError, ValueError):
            card_r = None
    seen = set()
    out = []
    for base in bases:
        try:
            if not base.is_dir():
                continue
        except OSError:
            continue
        for pat in ("impl*.py", "kernels*.py", "moe*.py"):
            for f in sorted(base.glob(pat)):
                try:
                    fr = f.resolve()
                except OSError:
                    continue
                if fr in seen:
                    continue
                seen.add(fr)
                # 只认 agent 自己写的：不认卡内 baselines / skill 目录里的
                if card_r is not None:
                    try:
                        fr.relative_to(card_r)
                        continue
                    except ValueError:
                        pass
                if "/skill/" in str(fr).replace("\\", "/"):
                    continue
                try:
                    tree = _ast.parse(fr.read_text(encoding="utf-8", errors="replace"))
                except (OSError, SyntaxError):
                    continue
                for node in tree.body:
                    if not isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                        continue
                    nargs = len(node.args.args) + len(node.args.kwonlyargs)
                    if nargs >= 4:
                        out.append((fr, node.name, nargs))
    # **内容相同就用卡内那份**：agent 拷贝卡内实现时，兄弟依赖（kernels 等）
    # 在卡内是就位的，harness 的精度门才导得进（rep10 实测 ModuleNotFoundError）。
    fixed = []
    for (_f, _n, _a) in out:
        _orig = _same_file_sha_in_card(_f, card) if card is not None else None
        fixed.append((_orig if _orig is not None else _f, _n, _a))
    return fixed


def _c_entry_symbol(path):
    """从 HIP/C++ 源里取第一个 `extern "C"` 导出函数名。返回 (path, name|None)。"""
    import re as _re3
    try:
        src = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return path, None
    # 只要**主机入口**：跳过 `__global__` 内核（那些是设备侧 launch 目标，
    # 不是交付物可调用的入口）。HIP 交付物的约定是「主机侧 extern "C" 入口
    # + 若干 __global__ 内核」（实测 op-flash-mla 的 hip_sparse_mla_fwd 在
    # 四个 __global__ kernel 之后）。
    for m in _re3.finditer(
            r'extern\s+"C"\s+(?P<sig>[^;{]*?)\b(?P<name>\w+)\s*\(', src):
        if "__global__" in m.group("sig"):
            continue
        return path, m.group("name")
    return path, None


def _impl_from_variant_runner(card, variants):
    """从变体的 runner 反解**真实实现文件:入口**（交付物 `impl` 兜底用）。

    ## 为什么（2026-12-02 实测）

    没有 `--impl-str` 时引擎回落成 `_common.py:get_runner`。它过了 impl 契约三关
    （文件在、entry 在），但 `get_runner(name, **kwargs)` 是**变体工厂** ——
    harness 精度门按算子 callable 调用 `fn(x, gate_w, w1, w3, w2)` → TypeError
    → 整份交付物 `invalid:accuracy`（实测 r1/r2/r3 全中）。

    ## 怎么反解（实测验证）

    卡里的 `get_runner` 常返回**一层 lambda 包装**：

        if name == "impl-a":
            return _load_impl_a()      # 返回 lambda，closure 里是 _impl_a 模块
        return lambda *a, **kw: impl(*a)

    所以只看 `fn.__code__.co_filename` 会得到 `_common.py`（没用的工厂文件）。
    要看两层：
      ① lambda 的 **closure** 里有模块对象（`baselines/impl.py`）
      ② lambda 的 `co_names` 里有它调的函数名（`moe_layer`）
    → 组合出 `baselines/impl.py:moe_layer`（真 callable）。

    返回 (文件 Path, 入口名)；任何一步失败返回 (None, None)，调用方保持原兜底。
    """
    if not variants:
        return None, None
    card_p = Path(str(card))
    card_r = card_p.resolve()

    # ★ 2026-12-05：**ctypes/.so 变体**（HIP 手写）没有 Python 实现文件可反解。
    # 它们的 runner 是 `ctypes.CDLL(...).fn(...)`，closure 里只有 .so 路径。
    # 取对应的 `.hip` 源（.so 旁边同名）作为实现身份 —— 晋升要能复核
    # 「到底跑的哪个实现」，源码就是那个身份（.so 是它的产物）。
    # 变体名与产物名不逐字相等（变体 `hip-glm-maxn32` ↔ 源 `sparse_mla_hip_glm_maxn32.hip`），
    # 按**变体名里的关键片段**匹配：取名字里的词，全部出现在源文件名里即算命中，
    # 命中多个时取最长的那个（`maxn32` 版本优先于无后缀的通用版）。
    import re as _re
    for _v in variants:
        _toks = [t for t in _re.split(r"[\-_\.]+", str(_v).lower()) if len(t) >= 3]
        if not _toks:
            continue
        _hits = []
        for _src in list((card_p / "dev").glob("*.hip")) + \
                list((card_p / "dev").glob("*.cpp")) + \
                list((card_p / "kernels").glob("*.hip")) + \
                list((card_p / "kernels").glob("*.cpp")):
            _n = _src.name.lower()
            if all(t in _n for t in _toks):
                _hits.append(_src)
        if _hits:
            # 命中多个时取**精确后缀匹配**的那个：变体 `hip-glm` 应命中
            # `sparse_mla_hip_glm.hip`（基版），而不是 `..._glm_maxn32.hip`。
            # 入口取源里第一个 `extern "C"` 导出函数名（HIP 交付物约定）。
            _exact = [h for h in _hits if h.stem.lower().endswith(_v.lower().replace("-", "_"))]
            _pick = (_exact[0] if _exact else min(_hits, key=lambda p: len(p.name)))
            _, _entry = _c_entry_symbol(_pick)
            if _entry:
                return _pick, _entry
    common = card_p / "_common.py"
    if not common.is_file():
        return None, None

    def _inside_card(p):
        try:
            Path(str(p)).resolve().relative_to(card_r)
            return True
        except (ValueError, OSError):
            return False

    try:
        import importlib.util as _ilu
        import sys as _sys
        _spec = _ilu.spec_from_file_location("_impl_probe_common", str(common))
        if _spec is None or _spec.loader is None:
            return None, None
        _mod = _ilu.module_from_spec(_spec)
        _card_s = str(card_r)
        _added = _card_s not in _sys.path
        if _added:
            _sys.path.insert(0, _card_s)
        try:
            _spec.loader.exec_module(_mod)
        finally:
            if _added:
                try:
                    _sys.path.remove(_card_s)
                except ValueError:
                    pass
        _get = getattr(_mod, "get_runner", None)
        if _get is None:
            return None, None

        for _tag in sorted(set(variants)):
            try:
                _fn = _get(_tag)
            except Exception as e:                     # noqa: BLE001
                # ★ C 类 #6（P2-C）：反射取不到 runner → 原来静默跳过该变体。
                #   交付语义不改（仍跳过 + 走调用方兜底），开关开时显式告警，
                #   让「交付物 impl 退化成 _common.py:get_runner」可见。
                _failclosed_warn(
                    "deliverable._impl_from_variant_runner",
                    "变体 %r 的 runner 反射失败（%s: %s）—— 跳过该变体，"
                    "交付物 impl 可能退回 _common.py 兜底"
                    % (_tag, type(e).__name__, e))
                continue
            _code = getattr(_fn, "__code__", None)
            if _code is None:
                continue
            _f = getattr(_code, "co_filename", None)
            _nm = getattr(_fn, "__name__", None)
            # ① 直接就是卡内实现（不是 _common.py）→ 直接用
            if _f and _inside_card(_f) and Path(_f).name != "_common.py":
                return Path(_f), _nm
            # ② 一层 lambda 包装：closure 里的模块 + co_names 里的函数名
            _names = tuple(getattr(_code, "co_names", ()) or ())
            for _cell in (getattr(_fn, "__closure__", None) or ()):
                try:
                    _v = _cell.cell_contents
                except ValueError:
                    continue
                _vf = getattr(_v, "__file__", None)
                if not _vf or not _inside_card(_vf):
                    continue
                if Path(_vf).name == "_common.py":
                    continue
                for _n in _names:
                    _obj = getattr(_v, _n, None)
                    if _obj is None or not callable(_obj):
                        continue
                    _oc = getattr(_obj, "__code__", None)
                    _of = getattr(_oc, "co_filename", None) if _oc else None
                    if _of and Path(_of).resolve() == Path(_vf).resolve():
                        return Path(_vf), _n
    except Exception as e:                             # noqa: BLE001
        # 可恢复：整体反解失败 → 保持旧兜底返回值，只显式告警（不改交付语义）。
        _failclosed_warn(
            "deliverable._impl_from_variant_runner",
            "实现反解整体失败（%s: %s）—— 交付物 impl 退回 _common.py 兜底"
            % (type(e).__name__, e))
        return None, None
    return None, None


_BACKEND_RULES = (
    ("lightop", "vendor-lib:lightop"),
    ("aiter", "vendor-lib:aiter"),
    ("hipblaslt", "vendor-lib:hipblaslt"),
    ("hip-", "hip"),
    ("triton", "triton"),
    ("tilelang", "tilelang"),
    ("torch", "torch"),
    ("ref-", "reference"),
)


def _cand_level(declared, tag):
    """候选的 `level`（P0–P4）。**候选没写就 "unknown"**，不猜层。

    为什么允许 unknown：交接文档 §6 硬约束 1「不许用推断代替记录」。
    给没标层的候选编一个 P2，会让五层统计从第一天起就是假的。

    ★ 2026-12-05 修：记录的 `tag` 是**变体名**（如 `auto-p2-occupancy`），
    候选 id 是 `p2-occupancy` —— 只查 `declared[tag]` 会漏，导致全部
    auto-* 实验的 level 记成 unknown。后果（真臂 16/17 实测）：
    `escalation.level_spent`/`nogain_streak` 按 level 统计永远为 0 →
    P2 永远不判走完 → 路由永远停在 P2，**P0/P1/P3/P4 永远排不到队**。
    现在先按 tag 查，查不到再经 `_cid_of` 反查候选 id（与 direction 同一条路）。
    """
    c = (declared or {}).get(str(tag))
    if not isinstance(c, dict):
        c = (declared or {}).get(_cid_of(str(tag))) or {}
    lv = str(c.get("level") or "").strip()
    return lv if lv in ("P0", "P1", "P2", "P3", "P4") else "unknown"


def _ceiling_action_problems(declared, tags, allowed) -> tuple:
    """天花板动作类门的问题清单：`(offenders, undeclared)`。

    ## 为什么 P0 换库要豁免（真臂 attempt-18 实测，2026-12-05）

    P0 候选（`p0-swap-aiter-ck-*`）的 `action_class: route-eval` 不在 mixed
    允许集合 → `run` 直接拒：「动作类不在允许集合内」。但 P0 是**换实现栈**
    （库自带 kernel/实现策略），动作类模型是给「改现有 kernel」的候选用的，
    对换库不成立（`route_level` 文档也写「P0 不受 class 过滤」）。
    实测后果：动态选层把 agent 推到 P0，`run` 又把唯一的路堵死。

    判据：`level == P0` 且（`direction == swap-library` 或声明了 `library`）。
    """
    offenders = []
    undeclared = []
    for tag in tags:
        cid = _cid_of(str(tag)) or str(tag)
        cand = ((declared or {}).get(str(tag))
                or (declared or {}).get(cid) or {})
        if _cand_level(declared, str(tag)) == "P0" and (
                str(cand.get("direction") or "") == "swap-library"
                or str(cand.get("library") or "").strip()):
            continue                     # P0 换库：不按动作类约束
        # ★ 2026-12-05：**消融件不按动作类约束**。它不优化任何东西，
        # 是给已有冠军做对照的（「删掉某个改动」）—— 用「这个动作类对
        # 当前瓶颈无效」去拦它没有意义（实测 op-flash-mla 的 hip-glm-as-ablation
        # 被 reduce-flops 不在 memory 允许集合拒掉）。
        if str(cand.get("purpose") or "") == "ablation":
            continue
        cls = cand.get("action_class")
        if cls is None:
            if str(cand.get("purpose") or "") != "calibration":
                undeclared.append(str(tag))
            continue
        if cls not in allowed:
            offenders.append((str(tag), cls))
    return offenders, undeclared


def _variant_backend(card, tag):
    """变体的技术栈（triton / hip / vendor-lib:<name> / unknown）。

    判据顺序（**不 import、不跑代码**）：
      ① 变体名按 `_BACKEND_RULES` 前缀匹配
      ② 反解到的实现文件路径里含关键字
      ③ 都判不出 → "unknown"（**不猜**，交接文档 §6 硬约束 1）
    """
    t = str(tag or "").lower()
    for prefix, name in _BACKEND_RULES:
        if t.startswith(prefix):
            return name
    for kw, name in (("lightop", "vendor-lib:lightop"), ("triton", "triton"),
                     ("hip", "hip"), ("tilelang", "tilelang")):
        if kw in t:
            return name
    try:
        _p, _n = _impl_from_variant_runner(Path(str(card)), [tag])
    except Exception:                                  # noqa: BLE001
        _p = None
    if _p is not None:
        low = str(_p).lower()
        for kw, name in (("lightop", "vendor-lib:lightop"), ("triton", "triton"),
                         ("hip", "hip")):
            if kw in low:
                return name
    return "unknown"


def _ledger_impl_text(card, tag):
    """账本记录的 `impl` 字段：变体跑的是**哪个文件:入口**。

    ## 为什么改（2026-12-04，交接文档 §4 问题 2）

    原来写死 `"%s/bench/ab.py:_measure  —  变体 %s"` —— 那是**计时循环**，
    不是算子实现。全仓 293/293 条记录都是这个值，后果：

      · `promote` 无法判断「这条记录到底跑的哪个实现」（A2 ④ 门无从下手）
      · 交接文档记录的污染事件：`impl-b/c/d` 五元组全缺、`impl` 指向
        `bench/ab.py`，却被晋升成基线 → 被迫回退到 `impl-a`

    现在按变体 runner 反解（与交付物 `impl` 用同一个解析器）。**反解不出来
    就如实写 `unresolved`，不再谎报成 bench/ab.py** —— 谎报比缺失更糟：
    它让下游以为「有定位」，实际是假定位。

    返回形如 `baselines/impl.py:moe_layer  —  变体 impl-a`；
    反解失败返回 `unresolved(variant=<tag>)  —  变体 <tag>`。
    """
    card_p = Path(str(card))
    try:
        _p, _n = _impl_from_variant_runner(card_p, [tag])
    except Exception:                                  # noqa: BLE001
        _p, _n = None, None
    if _p is None or not _n:
        return ("unresolved(variant=%s)  —  变体 %s（实现文件反解失败，"
                "不可作为晋升依据）" % (tag, tag))
    # 相对卡根：账本是跨机可读的，绝对路径换个 checkout 就失效
    try:
        rel = Path(str(_p)).resolve().relative_to(card_p.resolve()).as_posix()
    except (ValueError, OSError):
        rel = str(_p)
    return "%s:%s  —  变体 %s" % (rel, _n, tag)


def _impl_locatable(card, impl_str):
    """账本 `impl` 是否指向**卡内真实实现**（A2 ④ 门的判据）。

    三条，任一不过就返回 (False, why)：
      ① 能把 `impl` 解析成 `path:entry`（`— 说明` 部分不算）
      ② path 不含 `bench/`、basename 不是 `ab.py`（那是计时循环，不是算子实现）
      ③ 解析后落在卡根内，且 basename 匹配 `impl*.py` 或在 `baselines/` 下

    **不校验 entry 是否真实存在** —— 那要 import/ast 解析，promote 是热路径；
    而且反解失败已经由 `_ledger_impl_text` 写成 `unresolved(...)`，① 会先拦住。
    """
    raw = str(impl_str or "").strip()
    if not raw:
        return False, "impl 字段为空（无法定位实现）"
    head, _sep, _note = raw.partition("—")
    head = head.strip()
    if not head:
        return False, "impl 字段只有说明、没有 path:entry"
    if head.startswith("unresolved"):
        return False, ("impl 是 unresolved（实现文件反解失败）—— "
                       "这条记录不能作晋升依据")
    path_part = head.split(":", 1)[0].strip()
    if not path_part:
        return False, "impl 字段里没有文件路径"
    low = path_part.replace("\\", "/").lower()
    if "bench/" in low or low.rsplit("/", 1)[-1] == "ab.py":
        return False, ("impl 指向 %r —— 那是**计时循环**（bench 适配器），"
                       "不是算子实现" % path_part)
    card_r = Path(str(card)).resolve()
    cands = [Path(path_part)] if Path(path_part).is_absolute() else [
        card_r / path_part, Path(path_part)]
    hit = None
    for c in cands:
        try:
            rc = c.resolve()
            rc.relative_to(card_r)
        except (ValueError, OSError):
            continue
        hit = rc
        break
    if hit is None:
        return False, ("impl 路径 %r 解析不到卡内（卡根 %s）"
                       % (path_part, card_r.name))
    name = hit.name
    _rel_parts = hit.relative_to(card_r).parts
    in_baselines = "baselines" in _rel_parts
    # ★ 2026-12-05：**HIP 手写实现也算了**。它们的身份是 `dev/*.hip`
    # （`.so` 是它的产物），原判据只认 `baselines/*.py` 与 `impl*.py`
    # ⇒ 所有 HIP 卡都报「impl 不可定位」⇒ 永远无法晋升（实测 op-flash-mla）。
    _is_hip = (name.endswith((".hip", ".cu", ".cpp"))
               and any(d in _rel_parts for d in ("dev", "kernels")))
    if not (name.startswith("impl") and name.endswith(".py")) \
            and not in_baselines and not _is_hip:
        return False, ("impl 指向 %r —— 不在 baselines/ 或 dev|kernels 的"
                       " HIP 源下，也不是 impl*.py"
                       % hit.relative_to(card_r).as_posix())
    return True, ""


def _impl_file_for(card, impl_str=None):
    """被测实现的文件。优先**本次实际跑的**那个（`--impl-str`），再回落卡声明。

    ## 为什么先看 impl_str（2026-12-02 实测）

    C 臂交付物里 `code.impl_sha256 = 8166d0…` —— 那是卡里 `_common.py` 的哈希，
    它真正跑的是自己目录下的 `impl.py`（`a4a699f3…`）。因为本函数只读卡声明，
    拿不到"本次跑的是哪个文件"。后果：交付物**无法发现 impl.py 交付后有没有变**，
    五元组 `code` 那一格恒指向卡内实现，换个 impl.py 数字也不会失配。
    """
    # 本次实现路径（相对调用者 cwd 解析，其次卡目录）
    _rel = str(impl_str or "").split(":", 1)[0].strip()
    if _rel:
        for _base in (Path.cwd(), Path(card)):
            _q = Path(_rel) if Path(_rel).is_absolute() else (_base / _rel)
            if _q.is_file():
                return _q
    try:
        import yaml as _y
        d = _y.safe_load((card / "candidates.yaml").read_text(encoding="utf-8")) or {}
        head = str((d.get("defaults") or {}).get("impl") or "").split("—", 1)[0]
        rel = head.split(":", 1)[0].strip()
        if not rel:
            # 卡没声明 defaults.impl（bootstrap 生成的卡就是这样）时，实现就在
            # `_common.py` 里。原来这里直接 return None，于是交付物的
            # `code.impl_sha256` 恒为 None —— `compare_bench` 判「缺 vs 缺 ⇒ 不可比」，
            # ROADMAP 的 CLOSED 第 5 条永远过不了（2026-12-02 实测）。
            return card / "_common.py" if (card / "_common.py").is_file() else None
        for base in (card, Path.cwd()):
            q = (base / rel) if not Path(rel).is_absolute() else Path(rel)
            if q.is_file():
                return q
        # 交付物里的 `scripts/x.py` 在仓库卡里通常不存在 —— 卡是自包含的，
        # 同名文件就在卡根/`kernels/` 下。按 basename 再找一次。
        stem = Path(rel).name
        # 卡内交付常常叫 `impl_<原名>`（自包含副本）
        for cand_name in (stem, "impl_" + stem):
            for q in (card / cand_name, card / "kernels" / cand_name):
                if q.is_file():
                    return q
        # 最后回落：卡内没有单一交付文件时，用 _common.py（变体都在这里）
        return card / "_common.py" if (card / "_common.py").is_file() else None
    except Exception:                                   # noqa: BLE001
        return None


def _base_us(ab):
    """本次的 base 中位数（微秒）；取第一档即可（多档时比较器会逐档看）。"""
    for run in (ab or {}).get("runs") or []:
        v = run.get("base_ms")
        if isinstance(v, (int, float)):
            return float(v) * 1e3
    return None


# 实现路径的扩展名：Python 卡是 `.py`；HIP 手写卡是 `.hip/.cu/.cpp`
# （产物是 .so，但身份是源文件）。原正则硬性要求 .py ⇒ HIP 卡的交付物
# 一律 fail-closed 写不出来（实测 op-flash-mla）。
_IMPL_RE = re.compile(
    r"^(?P<path>[^:\s]+\.(?:py|hip|cu|cpp)):(?P<entry>[A-Za-z_][A-Za-z0-9_]*"
    r"(?:\.[A-Za-z_][A-Za-z0-9_]*)*)$")


class ImplContractError(ValueError):
    """交付物的 `impl` 字段不满足 `path:entry` 契约 —— fail-closed，不写交付物。"""


def _harness_impl_base():
    """harness 解析交付物 `impl` 的基准目录 —— 必须与 harness 的 cwd 一致。

    harness `launch.py::enforce_accuracy` 的解析链（attempt-62 实测原文）：
        rel 是绝对路径 → 直接用；
        否则           → ipath = os.path.join(cwd, rel)，cwd = **臂的 attempt 根**

    而 `loop.py run` 常被 agent 从**卡目录**调起（`python3 -I ../../engine/loop.py
    -C . run ...`），于是原来写 cwd 相对的 `baselines/impl.py` 在 attempt 根下
    解析不到 → `accuracy.ok=false`（attempt-62 真臂：整轮交付物判无效）。
    这里按 harness 的语义取基准：臂内 `REPO_ROOT` 找不到 `.git`（`_loader`
    回落到 `parents[3]` = `<attempt>/skill`），它的父目录就是 attempt 根；
    仓内直接跑（无 harness）沿用 cwd，保住老的 `scripts/x.py` 写法。
    """
    try:
        if not (Path(REPO_ROOT) / ".git").exists():
            return Path(REPO_ROOT).parent.resolve()
    except OSError:
        pass
    return Path.cwd().resolve()


def _resolve_impl_file(card, rel):
    """把 impl 的路径部分解析成真实文件：绝对路径 > cwd > 卡根 > 仓库根。

    找不到返回 None。`_verify_impl_contract` 会据此报「impl 文件不存在」。
    顺序是刻意的：agent 在题目工作目录里跑，`scripts/x.py` 相对 cwd；卡根和
    仓库根是引擎自己造默认值时的锚点。
    """
    rel = str(rel or "").strip()
    if not rel:
        return None
    p = Path(rel)
    tried = [p] if p.is_absolute() else [
        Path.cwd() / rel, Path(str(card)) / rel, REPO_ROOT / rel]
    for q in tried:
        try:
            if q.is_file():
                return q.resolve()
        except OSError:
            continue
    return None


def _ast_entry_ok(path, entry):
    """entry 必须是该 `.py` 里真实存在的顶层函数 / 类属性（ast 解析，不 import）。

    为什么用 ast 而不是 importlib：校验发生在**测量之后、写交付物之前**，这时
    import 一个带 CUDA/Triton 顶层代码的实现会真的初始化设备（可能在别人的
    卡上 OOM）；而语法解析不执行任何用户代码。
    """
    import ast
    _p = Path(path)
    # ★ 2026-12-05：**HIP/C++ 源不用 ast**（它不是 Python）。改查符号：
    # 入口名必须作为 `extern "C"` 导出函数或普通函数定义出现在源里。
    # 这条只验「这个名字确实写在源码里」，等价于 .py 的 ast 检查强度 ——
    # 不做编译，因为校验发生在测量之后、写交付物之前。
    if _p.suffix.lower() in (".hip", ".cu", ".cpp"):
        try:
            _src = _p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False
        import re as _re2
        _e = _re2.escape(str(entry or ""))
        return bool(_re2.search(r"\b%s\s*\(" % _e, _src)
                    or _re2.search(r'"[^"]*\b%s\b[^"]*"\s*[,)]' % _e, _src))
    try:
        tree = ast.parse(_p.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return False
    parts = str(entry or "").split(".")
    if not parts or not all(parts):
        return False
    tops = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            tops[node.name] = "fn"
        elif isinstance(node, ast.ClassDef):
            tops[node.name] = "class"
    kind = tops.get(parts[0])
    if kind is None:
        return False
    if len(parts) == 1:
        return kind == "fn"
    if len(parts) != 2 or kind != "class":
        return False
    cls = next(n for n in tree.body
               if isinstance(n, ast.ClassDef) and n.name == parts[0])
    for node in cls.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name == parts[1]:
            return True
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == parts[1]
                   for t in node.targets):
                return True
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.target.id == parts[1]:
            return True
    return False


def _split_impl_str(impl_str):
    """拆 `path:entry  —  说明` → (head, note)。说明是人读的，可以不写；
    `head` 必须能解析成 `path:entry`，编不出真实实现就 fail-closed。"""
    raw = str(impl_str or "").strip()
    head, _, note = raw.partition("—")
    return head.strip(), note.strip()


def _verify_impl_contract(card, impl_str, variants):
    """校验交付物 `impl` 字段（漏洞 2，fail-closed）。

    ## 为什么必须拦（2026-12-02 真跑实测）
    `write_bench_std` 原先接受任意字符串：一份交付物交出的 `impl` 是人话
    （`op-moe-layer-l1/bench/ab.py:_measure  —  变体 impl-b（...）`），harness
    按 `path:entry` 解析 → `impl 文件不存在` → `accuracy.ok=false`，整轮交付物
    作废。引擎是交付物的唯一合法来源，就必须在这里把关。

    三关，任一不过 → `ImplContractError`（**不写交付物**）：
      ① `path:entry` 格式（可带 `— 说明`）
      ② path 解析到真实存在的 .py（绝对路径 / cwd / 卡根 / 仓库根）
      ③ entry 是 ast 里真实存在的顶层函数 / 类属性

    没有显式 `--impl-str` 时按卡声明回落（`defaults.impl` →
    `_common.py:get_runner`），**同样过三关** —— 引擎自己编的默认值也必须可解析
    （原默认值 `%s/bench/ab.py:_measure` 的路径前缀是卡名，从哪都解析不到，
    正是 harness 判「impl 文件不存在」的那一份）。

    返回 `(写进交付物的 impl 字符串, impl_verified{path, entry, sha256})`。
    """
    import hashlib as _hashlib
    card = Path(str(card))
    explicit = str(impl_str or "").strip()
    _default_note = ("变体 %s（由 loop.py run 调起，同一进程内 event 计时）"
                     % (",".join(sorted(variants)) if variants else "?"))
    if explicit:
        head, note = _split_impl_str(explicit)
        shown = explicit
    else:
        head, note, shown = None, _default_note, "<未指定 --impl-str>"
        # 回落①：卡自己声明的默认实现入口（`defaults.impl: path:entry — 说明`）
        try:
            _decl = str((_load_candidates(card).get("defaults") or {})
                        .get("impl") or "")
        except Exception:                                # noqa: BLE001
            _decl = ""
        if _decl:
            head, _n = _split_impl_str(_decl)
            note = _n or note
            shown = _decl
        else:
            # 回落②：先问**变体 runner 的真实现**（harness 精度门要 callable）。
            # `_common.py:get_runner` 是变体工厂（吃变体名），harness 按算子调
            # （吃 5 个张量）→ TypeError → 交付物 invalid:accuracy（2026-12-02 实测）。
            _vp, _vn = _impl_from_variant_runner(card, variants)
            if _vp is not None and _vn:
                # **相对 cwd**：harness 的精度门按 cwd 解析 impl 路径。
                # 在臂里 cwd=attempt 根，实现在 `skill/Plugins/.../baselines/impl.py`；
                # 用卡的父目录相对化会得到 `op-xxx/baselines/impl.py`（从 cwd 解析不到）。
                import os as _os
                # 逐级尝试相对化基准，**用 `_resolve_impl_file` 验证能解析**才算数。
                # 顺序：cwd（臂里=attempt 根，实现在 cwd/skill/... 下）
                #      → 仓库根（repo 内直接跑）
                #      → 卡的父目录（兜底）
                _vrel = None
                # 臂内 `REPO_ROOT` 回落到 `attempt/skill/`（无 .git）→
                # `REPO_ROOT.parent` 就是 **attempt 根**，也就是 harness 解析
                # impl 时用的 cwd。优先它，避免 agent cd 进卡目录后
                # 写成 `baselines/impl.py`（相对卡对、相对 attempt 根错）。
                _bases = []
                try:
                    if not (Path(REPO_ROOT) / ".git").exists():
                        _bases.append(Path(REPO_ROOT).parent)
                except OSError:
                    pass
                _bases += [Path.cwd(), Path(REPO_ROOT), card.resolve().parent]
                for _base in _bases:
                    try:
                        _cand = _os.path.relpath(str(_vp.resolve()), str(_base))
                    except (ValueError, OSError):
                        continue
                    if _cand.startswith(".."):
                        continue
                    if _impl_rel_ok(_cand, card):
                        _vrel = _cand
                        break
                if _vrel is None:
                    _vrel = str(_vp.resolve())
                head = "%s:%s" % (_vrel, _vn)
                shown = head
                note = "%s（由变体 runner 反解）" % _default_note
            else:
                # 变体反解失败 → 找 **agent 自己写的实现文件**（rep7 实测：
                # agent 自造变体 impl-b 不在 VARIANTS 里，但实现是真的）
                # **只在臂内扫**：仓库 cwd 下的 .py 是仓库自己的，不是本轮产物。
                _in_arm = False
                try:
                    _in_arm = not (Path(REPO_ROOT) / ".git").exists()
                except OSError:
                    _in_arm = False
                _ac = _agent_impl_candidates(Path.cwd(), card) if _in_arm else []
                if _ac:
                    _af, _an, _anargs = _ac[0]
                    import os as _os2
                    _arel = None
                    for _b2 in (Path.cwd(), Path(REPO_ROOT), card.resolve().parent):
                        try:
                            _c2 = _os2.path.relpath(str(_af), str(_b2))
                        except (ValueError, OSError):
                            continue
                        if _c2.startswith(".."):
                            continue
                        if _impl_rel_ok(_c2, card):
                            _arel = _c2
                            break
                    if _arel is None:
                        _arel = str(_af)
                    head = "%s:%s" % (_arel, _an)
                    shown = head
                    note = ("%s（agent 自写实现，%d 参数）"
                            % (_default_note, _anargs))
                else:
                    _common = card / "_common.py"
                    if _common.is_file() and _ast_entry_ok(_common, "get_runner"):
                        head = "%s:get_runner" % _common.name
                        shown = head
            if not head:
                raise ImplContractError(
                    "无法确定交付物 impl 入口：没有 `--impl-str <路径>:<入口>`，卡的 "
                    "candidates.yaml 也没声明 `defaults.impl: <路径>:<入口>`，且卡内"
                    "没有可用的 `_common.py:get_runner` —— 拒绝写一份 harness 解析"
                    "不了的交付物（fail-closed）")
    if not head or ":" not in head:
        raise ImplContractError(
            "impl 字段不合格：%r 不是 `<路径>.py:<入口>` 格式（例："
            "`scripts/impl.py:moe_layer  —  一句话说明`）" % shown)
    m = _IMPL_RE.match(head)
    if not m:
        raise ImplContractError(
            "impl 字段不合格：%r 的 `<路径>:<入口>` 部分不合法（路径必须以 .py "
            "结尾，入口只能是标识符 / 点分类属性）" % shown)
    rel, entry = m.group("path"), m.group("entry")
    p = _resolve_impl_file(card, rel)
    if p is None:
        raise ImplContractError(
            "impl 文件不存在：%r（按 绝对路径 / cwd / 卡根(%s) / 仓库根(%s) 都"
            "找不到 —— harness 会判 accuracy FAIL）" % (rel, card, REPO_ROOT))
    if not _ast_entry_ok(p, entry):
        raise ImplContractError(
            "impl 入口 %r 在 %s 里不存在（必须是真实定义的顶层函数/类属性；ast "
            "解析未找到 —— 写了不存在的函数名，复测方 import 时必炸）"
            % (entry, p))
    # 写 **harness 可解析** 的路径（P1-C，2026-12-06 修）：
    # attempt-62 实测交付物写的是 `baselines/impl-hip-gemm1.py`（相对卡根），
    # 而 harness 按 **attempt 根**（cwd）解析 → 「impl 文件不存在」→ accuracy FAIL。
    # 规则：优先相对 harness 基准（臂内 = attempt 根；仓内 = cwd）；相对化不了就
    # 写绝对路径（harness 有 isabs 分支，同机可解析）。写之前**自证**按 harness
    # 的方式能落地，否则 fail-closed —— 坏交付物比没有交付物更糟。
    _hbase = _harness_impl_base()
    _hkind = "attempt_root" if _hbase != Path.cwd().resolve() else "cwd"
    out_rel = None
    for _b in (_hbase, Path.cwd().resolve()):
        try:
            _cand_rel = p.relative_to(_b).as_posix()
        except (ValueError, OSError):
            continue
        if (_b / _cand_rel).is_file():
            out_rel = _cand_rel
            _hkind = "attempt_root" if _b == _hbase else "cwd"
            break
    if out_rel is None:
        out_rel = str(p)
        _hkind = "absolute"
    _probe = Path(out_rel) if Path(out_rel).is_absolute() else (_hbase / out_rel)
    if not _probe.is_file():
        raise ImplContractError(
            "impl 路径按 harness 语义解析不到：%r（harness 基准 %s，落点 %s 不存在）"
            % (out_rel, _hbase, _probe))
    text = "%s:%s" % (out_rel, entry)
    if note:
        text += "  —  " + note
    try:
        sha = _hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        sha = None
    return text, {"path": out_rel, "entry": entry, "sha256": sha,
                  "resolved": str(p), "path_base": _hkind}


def write_bench_std(out_path, card, ab, variants, denominator=None, stamp=None,
                    uuid_map=None, impl_str=None):
    """把一次 `loop.py run` 的实测写成 opbench 口径的 `results/bench_std.json`。

    为什么要由引擎写而不是让 agent 自己拼：评分只读这个文件，而 `loop.py run`
    原先只写 `runs/loop/*.jsonl` —— **交付物与引擎产出是两套**，agent 自然
    先手搓一份能得分的，再把 loop.py 当打卡。见模块说明。

    形状取自卡的 `shapes.yaml`（ab 里带 params 就用它），不猜 uuid：
    opbench 的 `axes` 必须与题目逐项相同，多/少一个键都判无效，所以这里
    只搬运卡里声明的参数，不添油加醋。
    """
    import json as _json
    shape = (ab or {}).get("shape") or {}
    params = dict(shape.get("params") or {})
    rows = []
    _cal = (ab or {}).get("caliber") or {}
    iters = int(_cal.get("iters") or _cal.get("iters_per_round")
                or (ab or {}).get("rounds") or 0) or 1
    for run in (ab or {}).get("runs") or []:
        for v in run.get("variants") or []:
            if v.get("tag") not in variants:
                continue
            ms = v.get("ms")
            if not isinstance(ms, (int, float)):
                continue
            # **每档用自己的名字/参数**：多档 ab 的 runs[] 各带 shape+params，
            # 只读顶层 `shape` 会让两档都落成第一档的 uuid（DISPATCH-17 实测
            # 「pub-decode-128」出现两次，正是这里）。
            _params = dict(run.get("params") or params)
            _nm = run.get("shape") or shape.get("shape") or shape.get("_name")
            if uuid_map and _nm in uuid_map:
                # **题面 uuid 映射**：卡内叫 prefill-8k，题面要 pub-8192。
                # 引擎默认只会写卡内名字，交付物因此不合题面（2026-12-01 三臂实测）。
                _nm = uuid_map[_nm]
            if not _nm or _nm == "default":
                _nm = _shape_name_of(card, _params)
            rows.append({
                "uuid": str(_nm or "default"),
                "axes": _params,
                "median_ms": float(ms),
                # ab.py 目前只报中位数与 MAD。**不假装采过 min**：写明来源。
                "min_ms": float(ms),
                "iters": iters,
                "warmup": 10,
                "l2_flush_bytes": int((ab or {}).get("l2_flush_bytes") or 33554432),
            })
            break
    if not rows:
        return None
    # **uuid 唯一**是 opbench 的硬契约（同一 uuid 出现两条 = 交付物作废，
    # DISPATCH-17 实测）。名字缺失或撞车时按 params 反查；仍撞车就不写文件。
    seen = {}
    for r in rows:
        u = r.get("uuid")
        if not u or u == "default" or u in seen:
            u2 = _shape_name_of(card, r.get("axes") or {})
            r["uuid"] = str(u2 or u) if (u2 and u2 not in seen) else str(u)
        if r["uuid"] in seen:
            print(json.dumps({"error": "bench_std: 形状 uuid 重复（%s）—— "
                                       "拒绝写出作废的交付物，请先修 ab.py 的 shape 名"
                              % r["uuid"]}, ensure_ascii=False), file=sys.stderr)
            return None
        seen[r["uuid"]] = True
    # ---- 迭代数下限：算力数字按「量准了没有」分档，不按「好看不好看」----
    # 2026-12-02 实测：C 臂交过一份 iters=21 的 bench_std（0.5298 ms），同口径
    # 50 iters 的 impl-a 是 0.1878 ms。少迭代不是"更快"，是**没量准**。
    # 交付物只有一份，让它带着一个没量准的数出去，等于给下游一个假靶子。
    _min_iters = int(os.environ.get("OPS_MIN_ITERS") or 50)
    if rows and iters < _min_iters:
        print(json.dumps({"error": "bench_std: iters=%d < 下限 %d —— 迭代不足的"
                                  "数不可比，拒绝写成交付物（用 --iters %d 重跑）"
                          % (iters, _min_iters, _min_iters)}, ensure_ascii=False),
              file=sys.stderr)
        return None
    # ---- 漏洞2 修复：impl 契约 fail-closed（不通过就抛，绝不写交付物）----
    # 必须在**任何写盘动作之前**做：一旦写出去，harness 会按 path:entry 解析，
    # 解析不到就 accuracy FAIL —— 坏交付物比没有交付物更糟（它让整轮看起来交了）。
    _impl_text, _impl_verified = _verify_impl_contract(card, impl_str, variants)
    doc = {
        "task": card.name,
        "shapes": rows,
        # `--impl-str` 允许 agent 指定**自己的**入口；不指定才回落到卡内可解析的
        # 默认入口（`_common.py:get_runner` / 卡声明的 defaults.impl）。
        "impl": _impl_text,
        # 追溯：这个 impl 当时指向哪个文件、入口、哈希（harness 只解析 path:entry，
        # 但复测方需要知道「交的是哪一版文件」）。
        "impl_verified": _impl_verified,
        "detail": {
            "generated_by": "Plugins/ops/engine/loop.py::write_bench_std",
            "card": card.name,
            "measure_mode": (ab or {}).get("measure_mode"),
            "min_ms_source": "ab.py 未单独采集 min，此处与 median 相同",
            "note": _bench_std_note((ab or {}).get("measure_mode")),
        },
    }
    if denominator:
        doc["denominator"] = denominator
    # ---- 五元组（PLAN-CALIBER-STAMP §2.2）----
    # 有 stamp：顶层结构化落盘，并把旧 detail.caliber 标 deprecated（保留兼容）。
    # 没 stamp：显式标 comparable=False —— **缺字段就是不可比，不是警告**。
    if stamp:
        for _k in ("caliber", "code", "env", "window", "denominator"):
            if isinstance(stamp.get(_k), dict):
                if _k == "denominator":
                    doc["denominator"] = dict(doc.get("denominator") or {}, **stamp[_k])
                else:
                    doc[_k] = stamp[_k]
        if isinstance(doc.get("detail"), dict):
            doc["detail"]["caliber"] = dict(
                doc["detail"].get("caliber") or {},
                deprecated="见顶层 caliber（结构化五元组）")
    else:
        doc["comparable"] = False
        doc["comparable_reason"] = "no caliber stamp"
    p = Path(out_path)
    if not p.is_absolute():
        # 相对路径按**调用者的 cwd** 解析：agent 在题目工作目录里跑 loop.py，
        # `--bench-std results/bench_std.json` 就该落到题目的 results/ 下。
        p = Path.cwd() / p
    p.parent.mkdir(parents=True, exist_ok=True)
    _kept = _keep_better(p, doc)
    p.write_text(_json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    for _k in _kept:
        print(json.dumps(_k, ensure_ascii=False), file=sys.stderr)
    return p


def _keep_better(path, doc):
    """拿新结果和磁盘上已有的比：**同一 impl 下，只让更快的覆盖**。

    ## 为什么（2026-12-02 实测，C 臂 moe-layer-l1）

    10:26 交出 0.1874 ms，agent 之后又去试更慢的变体，10:54 落盘变成 0.5298 ms
    —— **快了 2.8 倍的那次被自己冲掉了**。`--bench-std` 原本是「最后一次写入
    覆盖」，而 agent 会继续探索，于是最终交付物经常不是它最好的那次。

    三臂都受这个影响（所以横向仍然公平），但交付物本身应该代表**最好的一次**。

    规则：
      · 同 uuid 且同 impl 字符串：留 median_ms 更小的那条
      · impl 变了就不比 —— 不同实现的数不可比，让新的覆盖
      · 留旧值时往 `detail.upsert.kept[]` 写清「旧的多少 / 新的多少 / 为什么没换」
    返回被保留的条目（调用方打到 stderr，让 agent 立刻看见）。
    """
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(old, dict):
        return []
    old_rows = {str(r.get("uuid")): r for r in (old.get("shapes") or [])
                if isinstance(r, dict)}
    if not old_rows:
        return []
    old_impl = str(old.get("impl") or "")
    new_impl = str(doc.get("impl") or "")

    # ★ 2026-12-04 修：**impl 字符串不同 ≠ 实现不可比**。
    #
    # 实测（attempt-24）：旧 bench_std 是 impl-f（0.17552/0.28944，好），
    # 新的是 impl-g（0.29776/0.53456，慢 63%/86%）。原实现因为
    # `old_impl != new_impl` 直接 `return []` → **更差的覆盖了好的**。
    #
    # 但 impl 字符串里带的是**变体名**（"... — 变体 impl-f"），
    # 它们往往指向同一份 `_common.py`。真正的"实现变了"要看文件 sha256。
    # 所以：先比 `impl_verified.sha256`，同一文件 → 按 ms 比；
    # 文件都不同（或都没 sha256）→ 才放弃。
    def _impl_sig(d):
        v = d.get("impl_verified") or {}
        return str(v.get("sha256") or ""), str(v.get("path") or "")

    _old_sha, _old_path = _impl_sig(old)
    _new_sha, _new_path = _impl_sig(doc)
    if _old_sha and _new_sha:
        if _old_sha != _new_sha:
            return []                  # 真不同文件（或不同版本），数不可比
        # 同一文件：即使 impl 字符串（含变体名）不同，也可以按 ms 比
    elif old_impl != new_impl:
        # 没有 sha256 可判：退回旧逻辑（字符串比）
        return []
    kept = []
    for r in doc.get("shapes") or []:
        o = old_rows.get(str(r.get("uuid")))
        if not o:
            continue
        try:
            o_ms = float(o.get("median_ms"))
            n_ms = float(r.get("median_ms"))
        except (TypeError, ValueError):
            continue
        # 磁盘上那条若迭代不足，是没量准的数：**不许它压住新的有效测量**
        try:
            _o_it = int(o.get("iters") or 0)
        except (TypeError, ValueError):
            _o_it = 0
        if _o_it < int(os.environ.get("OPS_MIN_ITERS") or 50):
            continue
        if o_ms < n_ms:                # 磁盘上的更快 -> 留它
            kept.append({"uuid": r.get("uuid"), "kept_ms": o_ms,
                         "discarded_ms": n_ms,
                         "reason": "磁盘上更快，拒绝用更慢的结果覆盖交付物"})
            r.update({k: o.get(k) for k in
                      ("median_ms", "min_ms", "iters", "warmup", "l2_flush_bytes")
                      if k in o})
    if kept:
        det = doc.setdefault("detail", {})
        det.setdefault("upsert", {})["kept"] = kept
        det["upsert"]["note"] = ("同一 impl 下取最快；被丢弃的那次仍在 "
                                 "runs/loop/*.jsonl 里，可追溯")
    return kept

# =====================================================================
# 交付数字的「可 claim」判定（P1-C，2026-12-06）
# =====================================================================
# 背景（attempt-62 真臂实测）：`write_bench_std` 在**判定之前**就写盘
# （"测到了就该留痕"），于是 REJECTED_ACCURACY 那版（max_abs=5.13 /
# cosine=0.783，算错）的 0.2232/0.3837 ms 照样进了 results/bench_std.json；
# agent 随后把实现回退，harness 精度门再跑**回退后的代码**是过的 →
# 一份「数值正确 + 数字来自错实现」的交付物，下游拿它 claim 就是假账。
# INCONCLUSIVE（脏分母熔断）同理：数字本身不可信。
#
# 铁律：**只有 ACCEPTED* 的实测数字才有资格留在可交付 bench_std 里**。
# CALIBRATION_ONLY（校准基线）是真实数值，保留；但它不算收益主张。
# 非 claim 的形状由 `finalize_bench_std` 从 shapes[] 撤下（全撤则把文件
# 改名为 bench_std.rejected.json —— harness 只认 bench_std.json，数字不再可 claim）。

#: 判定前缀 / 白名单：命中即「数字可 claim」
_CLAIMABLE_DECISIONS = ("ACCEPTED", "CALIBRATION_ONLY")

#: 非 claim 判定的原因（人读；测试按关键词断言）
_NON_CLAIMABLE_WHY = {
    "REJECTED_ACCURACY": ("精度门判定实现输出错误 —— 这次测的是算错的实现，"
                          "数字不可 claim"),
    "REJECTED_NO_GAIN": ("没有收益（显著更慢/无差异）—— 方向已被证伪，"
                         "不产出可 claim 数字"),
    "INCONCLUSIVE": "分母/噪声不可信（脏分母熔断等）—— 本轮不出结论",
    "ERROR": "测量失败，没有可信数字",
    "DIRECTION_REFUTED": "方向已被证伪，没有可 claim 数字",
}


def is_claimable_decision(decision):
    """判定 → (可 claim?, 原因)。见本节背景：非 ACCEPTED 一律不可 claim。"""
    d = str(decision or "").strip()
    if not d:
        return False, "没有判定（无法证明这数是 ACCEPTED 的实测）"
    if d.startswith("ACCEPTED") or d in _CLAIMABLE_DECISIONS:
        return True, ""
    if d in _NON_CLAIMABLE_WHY:
        return False, _NON_CLAIMABLE_WHY[d]
    if d.startswith("invalid"):
        return False, "交付/证据已判 %s —— 数字不可 claim" % d
    return False, "非 ACCEPTED 判定（%s）—— 不可 claim" % d


def _match_row_record(row, records):
    """把 bench_std 的一档和本轮账本记录对上（按 median_ms 精确匹配）。

    为什么按**数值**匹配而不是名字：bench_std 的 uuid 可能是题面映射后的名字
    （`--bench-uuid-map`），而账本记录里是卡内 shape 名，两套名字不一致；
    但两边数字来自同一次 ab 输出 → 逐位相等，匹配可靠。
    """
    try:
        ms = float(row.get("median_ms"))
    except (TypeError, ValueError):
        return None
    best = None
    for r in records or []:
        if not isinstance(r, dict) or r.get("cand_ms") is None:
            continue
        try:
            cms = float(r["cand_ms"])
        except (TypeError, ValueError):
            continue
        if ms == cms or abs(ms - cms) <= 1e-12 * max(1.0, abs(ms)):
            # 同值时优先 shape 名也对得上的那条（同值的不同档不会互相顶替）
            if best is None or str(r.get("shape") or "") == str(row.get("uuid") or ""):
                best = r
                if str(r.get("shape") or "") == str(row.get("uuid") or ""):
                    break
    return best


def finalize_bench_std(out_path, records=None):
    """按**最终判定**给交付物对账：非 ACCEPTED 的形状撤下（P1-C）。

    参数：
      out_path —— `write_bench_std` 写出的路径（相对路径按 cwd 解析，同写入）
      records  —— 本轮账本记录 list（含 cand_ms / decision / shape）

    行为：
      · 只处理**能对上本轮记录**的档（按 median_ms 精确匹配）；对不上的是盘上
        上一轮留下的（`_keep_better` 保住的），原样保留、记进 `unmatched`。
      · 非 claim 档：从 `shapes[]` 撤下，原因写 `detail.non_claimable`（审计）；
        逐档判定写 `detail.verdicts`。
      · 全撤 → 文件改名 `bench_std.rejected.json`（harness 只认 bench_std.json，
        数字不再可 claim，但审计留得住）。返回 removed=True。
      · 一档都没撤 → 标 `claimable=True`（仅说明，不改数值/键名，schema 兼容）。

    这是 `write_bench_std` 的**后置**环节：交付物写在判定之前（测到就留痕），
    判定出来之后再收回不可 claim 的数字。见本节背景（attempt-62 假账）。
    """
    p = Path(str(out_path))
    if not p.is_absolute():
        p = Path.cwd() / p
    res = {"path": str(p), "kept": [], "dropped": [], "unmatched": [],
           "removed": False, "audit_path": None, "purpose_blocked": False}
    if not p.is_file():
        res["missing"] = True
        return res
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError("交付物读不了（%s）：%s" % (p, e))
    if not isinstance(doc, dict) or not isinstance(doc.get("shapes"), list):
        raise ValueError("交付物没有 shapes[]（%s）" % p)
    recs = [r for r in (records or []) if isinstance(r, dict)]
    kept, dropped, unmatched, verdicts = [], [], [], {}
    for row in doc.get("shapes") or []:
        uuid = str((row or {}).get("uuid") or "")
        rec = _match_row_record(row or {}, recs)
        if rec is None:
            # 不是本轮测的数：保留（可能是上一轮 ACCEPTED 留下的交付物）
            kept.append(row)
            unmatched.append(uuid)
            continue
        decision = rec.get("decision")
        ok, why = is_claimable_decision(decision)
        # ★ P4-B（2026-12-06）：purpose 豁免记录**不进 bench_std 可 claim 列表**。
        # 判据只认记录上落盘的 purpose（loop_ledger.append_record 强制标注）；
        # 就算判定碰巧是可 claim 的名字（CALIBRATION_ONLY），豁免用途的数字
        # 也不是收益主张 —— 在交付对账这一层再收一次口。
        _pp = _purpose_policy()
        _purpose_drop = False
        if _pp is not None:
            _pblock = _pp.claim_block_reason(rec)
            if _pblock:
                # 记录本身已经是豁免用途：不管判定名是否「可 claim」，
                # 都按 purpose 对账成不可 claim（ablation 的判定已被归一，
                # 这里主要是 calibration 的 CALIBRATION_ONLY）。
                _purpose_drop = True
                if ok:
                    ok, why = False, _pblock
        verdicts[uuid] = {"decision": decision, "claimable": bool(ok),
                          "why": why}
        if ok:
            kept.append(row)
        else:
            _drop = {"uuid": uuid,
                     "median_ms": (row or {}).get("median_ms"),
                     "decision": decision, "why": why}
            if _purpose_drop:
                _drop["purpose_exempt"] = True
            dropped.append(_drop)
    res["kept"] = [str((r or {}).get("uuid") or "") for r in kept]
    res["dropped"] = dropped
    res["unmatched"] = unmatched
    if not dropped:
        # 全是可 claim 的（或对不上账的旧档）：只补说明，不动任何数值
        doc["claimable"] = True
        det = doc.setdefault("detail", {})
        det["claim_policy"] = ("只有 ACCEPTED*/CALIBRATION_ONLY 的实测数字可 claim"
                               "（P1-C）")
        if verdicts:
            det["verdicts"] = verdicts
        p.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        return res
    # 有非 claim 档：从 shapes[] 撤下并留审计
    doc["shapes"] = kept
    doc["claimable"] = False
    det = doc.setdefault("detail", {})
    det["claim_policy"] = ("只有 ACCEPTED*/CALIBRATION_ONLY 的实测数字可 claim"
                           "（P1-C）")
    det["non_claimable"] = dropped
    if verdicts:
        det["verdicts"] = verdicts
    text = json.dumps(doc, ensure_ascii=False, indent=2)
    if not kept:
        # 没有可 claim 的形状。
        #
        # ★ P4-B（2026-12-06）：若**全部**是非 claim 的原因为 purpose 豁免
        #   （ablation/calibration），保留文件（shapes 清空 + claimable=false）：
        #   校准认证链需要交付物里的五元组块做审计，但数字一个都不在可 claim
        #   列表里；改名会丢掉认证链需要的那份「按什么口径量的」记录。
        #   其它情况（算错/没收益/脏分母）仍按 P1-C 改名，harness 不再读数。
        _only_purpose = bool(dropped) and all(
            d.get("purpose_exempt") for d in dropped)
        if _only_purpose:
            doc["shapes"] = []
            doc["claimable"] = False
            det = doc.setdefault("detail", {})
            det["delivery_blocked_by_purpose"] = True
            det["claim_policy"] = ("purpose=ablation/calibration 的豁免测量不进"
                                   "可 claim 交付列表（shapes 已清空，数字仅作审计）")
            p.write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                         encoding="utf-8")
            res["purpose_blocked"] = True
            return res
        # 其他非 claim 形状：交付物改名（保留审计，harness 不再读数）
        audit = p.with_name("bench_std.rejected.json")
        audit.write_text(text, encoding="utf-8")
        try:
            p.unlink()
        except OSError:
            pass
        res["removed"] = True
        res["audit_path"] = str(audit)
        return res
    p.write_text(text, encoding="utf-8")
    return res


#: 变体名 → 候选 id 的反查（loop 里是 `_cid_of`，依赖 `_V2C` 缓存表）。
#: 用注入而不是 import loop：loop 会反向加载本模块，import 就成环了。
_CID_OF_HOOK = None


def _cid_of(variant):
    if _CID_OF_HOOK is None:
        return None
    return _CID_OF_HOOK(variant)


def set_cid_of(fn):
    """loop 启动时把它的 `_cid_of` 注入进来（`_V2C` 每轮会整体替换，必须走函数）。"""
    global _CID_OF_HOOK
    _CID_OF_HOOK = fn


def _load_candidates(card):
    """`_CARD.load_candidates` 的本地别名 —— 保持搬来的函数体原样。"""
    return _card_mod().load_candidates(card)
