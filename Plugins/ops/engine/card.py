#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""card —— 读算子卡的**唯一入口**（格式归一化只在这里发生）。

## 为什么收口（这是修 bug，不是洁癖）

`candidates.yaml` 在仓库里同时存在两种顶层格式：

  · 老卡是 dict：`defaults / directions / candidates / refuted / stalled`
  · 新工坊是**裸 list**：文件内容就是一串候选。实测 2026-11-27，9 张卡里 4 张
    （op-gemm-bf16 / op-mqa-logits / op-fusion-rmsnorm-rope /
     op-fusion-add-rmsnorm-quant）

这个兼容原本只修在 `engine/loop.py::load_candidates()` 一处。后果不是「风格不统一」，
而是**别的读卡点直接崩**：`scripts/tools/check_expect.py` 按字母序扫到第 5 张卡
（`op-fusion-add-rmsnorm-quant`）就 `AttributeError: 'list' object has no attribute 'get'`，
整轮扫描中止 —— 它后面所有卡（含任何新卡）的 expect 质量根本没被检查过。
一个兼容补丁只修在**一个调用点**，等于只修了九分之一的读卡路径。

所以这里把「读卡」收成唯一入口：谁来读卡都调这里，归一化只发生一次。
新读卡点如果绕过本模块，`tests/` 之外没人拦得住 —— 但至少现在只有一处要改。

## 边界（为什么判定不在这里）

本模块只做 I/O 与 schema 归一化，**不做任何判定**：
「这条候选能不能跑」是 `loop.py` 六道门的事（方向预算、bottleneck 归因、
done_when 外部裁决……），读卡层一旦参与判定，就会出现「读卡层和门禁各有一份
口径」的老问题 —— 这正是本轮重构要消灭的东西。

缓存按 **(路径, mtime, size)** 失效：卡片是活文档，人/agent 在循环中途改它是
正常操作 —— 只按路径缓存会让「改了没生效」变成最难查的一类 bug，而把
mtime/size 放进 key 就能在文件真的变了时重新读（见 `load_candidates`）。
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
    """容错读 YAML：文件不存在或解析失败都返回 default。

    故意不抛：卡片缺文件是**常态**（只有参与优化循环的卡才有
    candidates.yaml；纯知识 skill 本来就没有），把「没有」当异常处理，
    调用方就得为每个可选文件写一遍 try —— 实测那样写出来的第三份实现
    会把 OSError 吞成空字典、把 ImportError 也吞成空字典，最后分不清
    「没装 PyYAML」和「文件里就是空」。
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
    """`scripts/opverify.parse_yaml` 的按路径加载；拿不到/解析失败返回 None。

    为什么复用而不是在这里再写一份：卡片生成侧（op_bootstrap / 读 shapes 的
    各脚本）用的就是它，两处解析口径必须同源（见 op-roofline/derive.py
    的 `_read_shape_params`，它也走同一个解析器）。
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
    """`engine/purpose_policy.py` 的按路径加载（读卡层唯一的 purpose schema 判据）。

    与 `_tolerant_yaml` 同一套路：本仓不是 package，`python3 -I` 下不能裸 import。
    模块缺失时返回 None（单文件部署/被拷走的场景）：**不静默跳过校验**，而是让
    调用方按「没有策略层」处理 —— 见 `normalize_candidates`。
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
    """把 candidates.yaml 的两种顶层格式归一成同一套 dict。

    这是**唯一**的兼容点。要做的事只有三件：
      ① 裸 list → `{"candidates": [...]}`（新工坊写法）
      ② 五个段补齐缺省（老卡只写 candidates 段是合法的）
      ③ 既不是 dict 也不是 list ⇒ 明确报错（不许静默当空卡：
         静默会让「文件写坏了」看起来像「这张卡没有候选」，白跑一整轮）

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
    """真实运行路径的 purpose 提示唯一输出口（供 loop.py CLI 调用）。

    纯函数/读卡路径只登记不打印（见 `purpose_policy.warn_once`）；这里是
    「arm 里仍然看得见」的那一次投递，默认写 stderr（不污染 --json 的 stdout）。
    返回写出的条数。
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
    """读卡片的候选队列（归一化后），**并合并 runs/advance/overlay.yaml**。

    overlay 是「多轮编排自动生成的候选」的登记处。它解决一个真实冲突：
      · ENGINE.md 规定 advance **不许写卡片**（写范围只到 runs/）
      · 但 loop.py 的登记门要求「候选必须在队列里」，否则拒绝跑
    没有 overlay 时，自动生成的变体无法进入六道门 —— 要么绕过门（不可接受），
    要么让 advance 去改 candidates.yaml（违反边界）。

    overlay 只是**追加**，永远不能：
      · 覆盖已存在的候选 id（重复即冲突，直接报错，不静默取其一）
      · 改 refuted 清单（已判死的不能被 overlay 复活）
      · 改 defaults / directions 的状态与计数
    所以它不能让任何一条已经生效的约束失效。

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
    """从已读出的 contract dict 里取 max_abs 容差；没有就返回 default。

    单独一个纯函数（不读文件）是刻意的：调用方已经读好 contract 时不必再读一遍，
    而「容差在哪几个键下」这件事只该有**一处**知道 —— 原先 loop.py 与
    bench 适配器各写了一份键路径，改 schema 时必漏一处。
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
    """卡的**端到端质量门命令**（声明式）。没声明返回 ""。

    ## 为什么要有这个读取器
    `ACCEPTED_NUMERICS_PENDING_E2E` 的含义是「微基准数对了、端到端没测」。
    要让它能转正，必须有一个**可执行的外部命令**来裁决端到端 —— 而不是让
    模型口述「我觉得端到端没问题」（那正是本仓反复在消灭的假结论）。

    命令由**卡声明**，引擎只负责跑和记账。两处来源，先命中先用：

      ① `<卡>/contract.yaml` 的 `e2e:` 字段（推荐 —— 与 gates 同一份契约）
         写法：
             e2e: python3 -I scripts/opcheck.py robustness --contract "$OPS_CARD/contract.yaml" ...
      ② `<卡>/candidates.yaml` 的 `defaults.e2e`（临时覆盖/逐轮微调）

    ## 执行约定（与 `done_when` 同一套，见 `loop.evaluate_e2e_gate`）
    cwd = 仓库根；环境变量 `OPS_CARD` / `OPS_REPO_ROOT` / `OPS_VARIANT` 可用；
    rc=0 才算过；超时（124）按失败算。

    ## 为什么不在这里给默认命令
    「端到端」的语义逐卡不同（MoE 层是整层前向；GEMM 是端到端模型的某一段）。
    给一个通用默认命令等于**编造一个假门**——那比没有门更糟。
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
    """读 variants.yaml 的 `variants:` 列表。缺文件返回 []。

    这里只把「列表」取出来；元素是不是 dict、有没有 role 由消费方判 ——
    读卡层对元素做 schema 校验的话，一张老卡里一个畸形元素会让整张卡读不出来。
    """
    d = read_yaml(_as_path(card) / VARIANTS, {})
    vs = d.get("variants") if isinstance(d, dict) else d
    return [v for v in (vs or []) if isinstance(v, dict)]


def load_directions(card):
    """读 directions 段。裸 list 卡没有这一段 ⇒ []（不是错误）。

    先走 load_candidates 是刻意的：overlay 不能加方向，但归一化与
    「文件写坏了要报错」这两件事必须与其它读卡路径完全一致，
    否则 `load_directions()` 会把一张写坏的卡读成「没有方向」。
    """
    return [d for d in (load_candidates(card).get("directions") or [])
            if isinstance(d, dict)]


def load_roofline(card):
    """读 roofline.json（derive.py 的正式产物）。缺文件 / 坏 JSON 返回 {}。"""
    d = read_json(_as_path(card) / ROOFLINE, {})
    return d if isinstance(d, dict) else {}


def load_roofline_measurements(card):
    """读 runs/loop/*.jsonl 里 loop.py 落的实测记录（按文件名序）。

    之所以放在 card.py 而不放回 loop.py：用它的地方（explore 的达成率、
    advance 的 judge）都只读不写，而 loop.py 的写记录路径要读模块级
    开关（MEMORY_WRITE）—— 读与写在这里是两件事，混在一个模块里
    会让「只想读一下记录」的脚本被迫连带加载记账逻辑。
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
    """卡片目录名 → atlas 卡 id（`op-gated-add` → `gated-add`）。

    atlas 卡文件名去掉 `op-` 前缀是这个仓库的约定（see op_bootstrap）。
    两处各写一遍 `name.startswith("op-")` 的话，第三处一定会漏掉前缀判断。
    """
    n = _as_path(card).name
    return n[3:] if n.startswith("op-") else n


