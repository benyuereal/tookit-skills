#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
card —— 读算子卡的**唯一入口**（格式归一化只在这里发生）。

## 为什么收口（这是修 bug，不是洁癖）

## 边界（为什么判定不在这里）
"""
from __future__ import annotations

import sys
from pathlib import Path

# 卡片里的文件名一律在这里写死一次。散落在各脚本里的字面量拼错不会报错，
# 只会静默读不到（`Path("shape.yaml")` 不存在 ⇒ 空字典 ⇒ 上层「缺数据」）。
CANDIDATES = "candidates.yaml"
CONTRACT = "contract.yaml"
SHAPES = "shapes.yaml"
VARIANTS = "variants.yaml"
ROOFLINE = "roofline.json"                    # op-roofline/derive.py 的正式产物

# 多轮编排自动生成的候选登记处。**advance 不写卡片**（写范围只到 runs/），
# 生成的变体要进六道门只能通过这份 overlay —— loop.py 读卡时合并它。
OVERLAY = Path("runs") / "advance" / "overlay.yaml"

# candidates.yaml 的五个段。缺省值必须是「空容器」而不是 None：
# 下游全是 `for c in (d.get("candidates") or [])` 和 `d["directions"]`，
# None 会在某几处变成 TypeError，且只在没有该段的卡上出现。
_SECTIONS = (("defaults", dict), ("directions", list), ("candidates", list),
             ("refuted", list), ("stalled", list))


def _as_path(card):
    """接受 str / Path，统一成 Path。调用点传参习惯不统一（有 Path 有 str）。"""
    return card if isinstance(card, Path) else Path(str(card))


def read_yaml(path, default=None):
    """
    容错读 YAML：文件不存在或解析失败都返回 default。
    """
    p = _as_path(path)
    try:
        import yaml
    except ImportError:                                  # 无 PyYAML 环境
        return {} if default is None else default
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return {} if default is None else default
    # ★ 2026-12-04 修：`yaml.YAMLError` **不是** `ValueError` 的子类
    # （ScannerError → MarkedYAMLError → YAMLError → Exception）。
    # 原来只捕 (OSError, ValueError)，于是**任何** YAML 语法错误都会穿透
    # 这个「容错读」函数直接抛出去 —— 契约写的是「解析失败返回 default」。
    #
    # 实测代价（op-mqa-logits，contract.yaml 第 31 行 `- **H=32...**` 被
    # YAML 当成 alias 起始符）：`explore` / `loop.py next` 两条主流程都
    # ScannerError 崩掉，rc≠0 —— 一张卡的一个笔记行让整条链走不动，而
    # 这条笔记本来只是给人看的散文。修法是**这里**容错（下游本来就按
    # 「没有 contract」处理），不靠在每张卡的 YAML 上加引号。
    try:
        d = yaml.safe_load(text)
    except OSError:
        return {} if default is None else default
    except yaml.YAMLError:
        # 语法坏 = 读不出内容，但**有内容**。退回仓库的容错解析器
        # （scripts/opverify.parse_yaml，卡片生成侧本来就在用它）：它按行解析，
        # 对 `- **散文**` 这类行是原样保留，能救回大部分块。
        # 仍救不回来就返回 default —— 与「文件不存在」同一语义。
        d = _tolerant_yaml(text)
        if d is None:
            return {} if default is None else default
    if d is None:
        return {} if default is None else default
    return d


def _tolerant_yaml(text):
    """
    `scripts/opverify.parse_yaml` 的按路径加载；拿不到/解析失败返回 None。
    """
    import importlib.util
    p = Path(__file__).resolve().parents[3] / "scripts" / "opverify.py"
    if not p.is_file():
        return None
    try:
        key = "_ops_opverify_tolerant"
        mod = sys.modules.get(key)
        if mod is None:
            spec = importlib.util.spec_from_file_location(key, str(p))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[key] = mod
            spec.loader.exec_module(mod)
        d = mod.parse_yaml(text)
        return d if isinstance(d, (dict, list)) else None
    except Exception:                                    # noqa: BLE001
        return None


def _purpose_policy():
    """
    `engine/purpose_policy.py` 的按路径加载（读卡层唯一的 purpose schema 判据）。
    """
    import importlib.util
    p = Path(__file__).resolve().parent / "purpose_policy.py"
    if not p.is_file():
        return None
    try:
        key = "_ops_engine_purpose_policy"
        mod = sys.modules.get(key)
        if mod is None:
            spec = importlib.util.spec_from_file_location(key, str(p))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[key] = mod
            spec.loader.exec_module(mod)
        return mod
    except Exception:                                    # noqa: BLE001
        return None


def read_json(path, default=None):
    """容错读 JSON（roofline.json / runs 记录）。与 read_yaml 同一套契约。"""
    import json
    p = _as_path(path)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {} if default is None else default


def normalize_candidates(d, path="<candidates>"):
    """
    把 candidates.yaml 的两种顶层格式归一成同一套 dict。

        `<path>` 只用于报错信息 —— 定位不到文件的报错等于没报错，
        实测过一次「必须是 dict 或 list」但不知道是哪张卡。
    """
    if isinstance(d, list):
        d = {"candidates": d}
    if not isinstance(d, dict):
        raise SystemExit(
            "candidates.yaml 必须是 dict 或 list，实际是 %s：%s"
            % (type(d).__name__, path))
    for key, ctor in _SECTIONS:
        d.setdefault(key, ctor())
        # `candidates:` 写成空（YAML null）时 setdefault 不会补 —— 下游全是
        # `for c in d["candidates"]`，None 会抛 TypeError（实测：所有候选被
        # refuted、文件里留了 `candidates:` 的卡，`loop.py verify` 直接崩）。
        if d[key] is None:
            d[key] = ctor()
    # ---- purpose 白名单 / 豁免登记（P4-B，2026-12-06）----
    #
    # 这是 **schema 校验**，不是运行判定：purpose 只允许
    # performance/ablation/calibration 三个值；非法值 fail-closed（否则
    # 「随便写个 purpose」就能绕过所有 purpose 相关豁免判据）。
    # 豁免候选的 exempt_reason 在这一层强制登记（缺就自动补，不空着）。
    #
    # 为什么放在读卡层（唯一入口）：purpose 的消费方有 loop/nextstep/claim/
    # promote/hooks 多处；只在某一处校验 = 其余入口看到的还是没登记的原因。
    _pp = _purpose_policy()
    if _pp is not None:
        try:
            d, _warns = _pp.normalize_document(d, "candidates.yaml：%s" % path)
        except _pp.PurposePolicyError as e:
            # 与「必须是 dict 或 list」同一处置：坏 schema 不许静默当空卡。
            raise SystemExit(str(e))
        # 补登提示**只登记、不打印**（P4-B/P5-B 顺序依赖修复，2026-12-06）：
        # 读卡层会被 shadow/decision/render 这些「纯函数、不许有输出」的调用链
        # 调用，直接 print(stderr) 会让「纯函数无输出」取决于测试顺序
        # （INT-1 实测：test_decision_table 单文件 3 failed、全量不触发）。
        # 真实运行路径（loop.py CLI）结束前调 flush_purpose_warnings() 统一输出。
        _warn_once = getattr(_pp, "warn_once", None)
        if _warn_once is not None:                    # 旧版 policy：没有投递 API，跳过
            _warn_once(_warns)
    return d


def flush_purpose_warnings(stream=None) -> int:
    """
    真实运行路径的 purpose 提示唯一输出口（供 loop.py CLI 调用）。
    """
    pp = _purpose_policy()
    flush = getattr(pp, "flush_warnings", None) if pp is not None else None
    if flush is None:
        return 0
    return flush(stream)


#: `load_candidates` 的缓存：{卡片绝对路径: (stamp, 归一化+overlay 后的 dict)}。
#: stamp 同时覆盖 candidates.yaml 与 overlay.yaml 的 (mtime_ns, size) ——
#: 任一文件变了就重读；没变就返回**同一个对象**（`plan_next` 一次要读 3–5 遍）。
_CANDIDATES_CACHE: dict = {}


def _yaml_stamp(p: Path):
    """(mtime_ns, size) 或 None（文件不存在 / 读不到）。"""
    try:
        st = p.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def load_candidates(card):
    """
    读卡片的候选队列（归一化后），**并合并 runs/advance/overlay.yaml**。

        每个 overlay 候选会打上 `_origin: advance-overlay`，记录里看得出来源。

        没有 candidates.yaml 时返回**空壳**而不是报错：空白卡是合法状态
        （bootstrap 刚建出来、或纯知识 skill），`status`/`queue` 要能照常跑。
    """
    card = _as_path(card)
    p = card / CANDIDATES
    ov = card / OVERLAY
    try:
        ckey = str(card.resolve())
    except OSError:                                    # 极端情况下 resolve 也会抛
        ckey = str(card)
    stamp = (_yaml_stamp(p), _yaml_stamp(ov))
    hit = _CANDIDATES_CACHE.get(ckey)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    if not p.exists():
        d = normalize_candidates({}, p)
    else:
        d = normalize_candidates(read_yaml(p, {}), p)
    _merge_overlay(d, ov)
    _CANDIDATES_CACHE[ckey] = (stamp, d)
    return d


def _merge_overlay(d, ov):
    """把 overlay 里的候选追加进 d["candidates"]，冲突即报错。"""
    if not ov.is_file():
        return d
    o = read_yaml(ov, {})
    if not isinstance(o, dict):
        return d
    have = {c.get("id") for c in d["candidates"] if isinstance(c, dict)}
    dead = {r.get("id") for r in d["refuted"] if isinstance(r, dict)}
    for c in (o.get("candidates") or []):
        if not isinstance(c, dict) or not c.get("id"):
            continue
        cid = c["id"]
        if cid in have:
            raise SystemExit(
                "overlay 冲突：候选 %r 与卡片已有候选同 id。"
                "overlay 只能新增，不能覆盖（否则登记的候选会被悄悄换掉）。" % cid)
        if cid in dead:
            raise SystemExit(
                "overlay 冲突：候选 %r 已在 refuted 里。"
                "已判死的候选不能被 overlay 复活。" % cid)
        have.add(cid)
        d["candidates"].append(dict(c, _origin="advance-overlay"))
    return d


def load_contract(card):
    """读 contract.yaml（精度容差、op 名、点击参数的唯一真源）。缺文件返回 {}。"""
    d = read_yaml(_as_path(card) / CONTRACT, {})
    return d if isinstance(d, dict) else {}


# contract.yaml 里精度容差的两条合法写法。第一种是新 schema（分口径写），
# 第二种是老卡（只有一个 max_abs）。顺序即优先级，**不许合并成 max()**：
# 新写法和老写法同时出现时，语义明确的那条（vs_fp32_ref）才是主口径。
_TOL_PATHS = (("tolerance", "vs_fp32_ref", "max_abs"), ("tolerance", "max_abs"))


def contract_tol(contract, default=2e-3):
    """
    从已读出的 contract dict 里取 max_abs 容差；没有就返回 default。
    """
    for path in _TOL_PATHS:
        node = contract
        for k in path:
            node = node.get(k) if isinstance(node, dict) else None
            if node is None:
                break
        if isinstance(node, (int, float)):
            return float(node)
    return default


def e2e_cmd(card) -> str:
    """
    卡的**端到端质量门命令**（声明式）。没声明返回 ""。

          ① `<卡>/contract.yaml` 的 `e2e:` 字段（推荐 —— 与 gates 同一份契约）
             写法：
                 e2e: python3 -I scripts/opcheck.py robustness --contract "$OPS_CARD/contract.yaml" ...
          ② `<卡>/candidates.yaml` 的 `defaults.e2e`（临时覆盖/逐轮微调）
    """
    # ① contract.yaml::e2e
    try:
        c = load_contract(card)
        v = str((c or {}).get("e2e") or "").strip()
        if v:
            return v
    except Exception:                                     # noqa: BLE001
        pass
    # ② candidates.yaml::defaults.e2e
    try:
        d = load_candidates(card) or {}
        v = str(((d.get("defaults") or {}).get("e2e")) or "").strip()
        if v:
            return v
    except Exception:                                     # noqa: BLE001
        pass
    return ""


def load_contract_tol(card, default=2e-3):
    """`load_contract` + `contract_tol` 的合并入口（卡片不存在也返回 default）。"""
    try:
        return contract_tol(load_contract(card), default)
    except Exception:                                    # noqa: BLE001
        # contract.yaml 写坏了不该让整轮跑不起来：容差有默认值，而
        # 「读不到」与「没写」在这里是同一件事（都用默认容差）。
        return default


def load_shapes(card):
    """读 shapes.yaml（档位 → params）。缺文件返回 {}。"""
    d = read_yaml(_as_path(card) / SHAPES, {})
    return d if isinstance(d, dict) else {}


def load_variants(card):
    """
    读 variants.yaml 的 `variants:` 列表。缺文件返回 []。
    """
    d = read_yaml(_as_path(card) / VARIANTS, {})
    vs = d.get("variants") if isinstance(d, dict) else d
    return [v for v in (vs or []) if isinstance(v, dict)]


def load_directions(card):
    """
    读 directions 段。裸 list 卡没有这一段 ⇒ []（不是错误）。
    """
    return [d for d in (load_candidates(card).get("directions") or [])
            if isinstance(d, dict)]


def load_roofline(card):
    """读 roofline.json（derive.py 的正式产物）。缺文件 / 坏 JSON 返回 {}。"""
    d = read_json(_as_path(card) / ROOFLINE, {})
    return d if isinstance(d, dict) else {}


def load_roofline_measurements(card):
    """
    读 runs/loop/*.jsonl 里 loop.py 落的实测记录（按文件名序）。
    """
    import json
    d = _as_path(card) / "runs" / "loop"
    out = []
    if not d.is_dir():
        return out
    for f in sorted(d.glob("*.jsonl")):
        try:
            lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def atlas_id(card):
    """
    卡片目录名 → atlas 卡 id（`op-gated-add` → `gated-add`）。
    """
    n = _as_path(card).name
    return n[3:] if n.startswith("op-") else n


