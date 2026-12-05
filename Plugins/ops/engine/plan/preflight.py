# -*- coding: utf-8 -*-
"""预检：可跑变体、smoke adapter、preflight（含缓存与指纹）。

P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from plan.common import (_load)
from plan.state import (_smallest_shape)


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
