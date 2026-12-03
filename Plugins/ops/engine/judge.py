#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""judge 对象层：从卡片/描述生成「可执行的判据 + 冻结容差」。

契约见 `engine/JUDGE-CONTRACT.md` 与 lead 的
`updates/handoff/HANDOFF-2026-11-28-object-layer-plan.md`。

    python3 -I Plugins/ops/engine/judge.py generate \
        --card Plugins/ops/skills/op-silu-mul --out .artifacts/arm-C/op-silu-mul_x/judge

产物（<out>/）：
    judge.py          # 可执行，唯一被允许的调用方式
    tolerance.json    # 冻结容差（含 sha256 / calibration_cmd / evidence_kind）
    CALIBRATION.md    # 人读的校准记录

**fail-closed**：生成不出 judge 或校准不出容差 → rc=2，且**不写** tolerance.json。
宁可让 run 跑不了，也不许拿未校准的容差进账本。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

MAX_ULP_DEFAULT = 2.0
COSINE_DEFAULT = 0.99999
RTOL_DEFAULT = 0.02
ATOL_DEFAULT = 0.01

VENDOR_ROLES = {"competitor", "primary", "fallback"}

_ENGINE_DIR = Path(__file__).resolve().parent
_OPS_DIR = _ENGINE_DIR.parent                       # Plugins/ops
_REPO_ROOT = _ENGINE_DIR.parents[2]
if str(_OPS_DIR) not in sys.path:                   # instrument/ 在这里
    sys.path.insert(0, str(_OPS_DIR))

from instrument import command, render  # noqa: E402


def _sha256_normalized(obj: dict) -> str:
    """除 sha256 字段外的规范化 sha256。"""
    d = {k: v for k, v in obj.items() if k != "sha256"}
    blob = json.dumps(d, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _read_yaml(path: Path) -> dict:
    """优先 PyYAML；并发 YAML 有 map/list 混用，opverify.parse_yaml 会报错
    （实测 2026-11-28：op-fused 的 variants.yaml 解析失败 → evidence_kind
    被误判成 self-consistent-only）。"""
    try:
        import yaml
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:                                        # noqa: BLE001
        try:
            import sys as _s
            _s.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
            from opverify import parse_yaml
            return parse_yaml(path.read_text(encoding="utf-8")) or {}
        except Exception:                                    # noqa: BLE001
            return {}


def _evidence_kind_detail(card: Path) -> tuple[str, str]:
    """按 variants 的角色判证据种类，**并返回判据**。

    返回 (evidence_kind, source)：
      · ("vendor_library", "vendor_role:<变体名>")  —— 有独立核验者
      · ("self-consistent-only", "no_vendor_role")  —— 只有模型自写参考

    ## 为什么返回判据（2026-12-03 impl-j 事故）
    同一份 acc 数字（max_ulp 423 / cos 0.99999446）一字未变，evidence_kind
    却在 16:25→16:28 之间从 self-consistent-only 翻成 vendor_library。
    根因：本函数是**卡级**判定（读 variants.yaml 的 role），而 variants.yaml
    在每次 attempt 的 staging 里可能不同 → 整张卡的历史记录语义会翻转，
    等于「换口径过关」。所以必须把**判据本身**写进记录，让它可复查、不可重判。
    """
    p = card / "variants.yaml"
    if not p.is_file():
        return "self-consistent-only", "no_variants_yaml"
    d = _read_yaml(p)
    for v in d.get("variants") or []:
        if isinstance(v, dict) and str(v.get("role") or "") in VENDOR_ROLES:
            return "vendor_library", "vendor_role:%s" % (v.get("name") or "?")
    return "self-consistent-only", "no_vendor_role"


def _evidence_kind(card: Path) -> str:
    """按 variants 的角色判证据种类（向后兼容：只要 kind）。"""
    return _evidence_kind_detail(card)[0]


def _smallest_shape(card: Path) -> str:
    d = _read_yaml(card / "shapes.yaml")
    best, best_n = "s0", None
    for k, v in d.items():
        params = dict((v or {}).get("params") or {})
        n = 1
        for x in params.values():
            if isinstance(x, int) and x > 0:
                n *= x
        if best_n is None or n < best_n:
            best, best_n = k, n
    return best


def _contract_tolerance(card):
    """读 contract.yaml 的 `tolerance.vs_fp32_ref`（失败返回 {}）。"""
    try:
        import yaml as _y
        c = _y.safe_load((Path(str(card)) / "contract.yaml").read_text(encoding="utf-8")) or {}
        d = ((c.get("tolerance") or {}).get("vs_fp32_ref") or {})
        return d if isinstance(d, dict) else {}
    except Exception:                                   # noqa: BLE001
        return {}


def generate(card: Path, out: Path) -> int:
    card = card.resolve()
    out = out.resolve()
    if not (card / "_common.py").is_file():
        print("✗ 卡片没有 _common.py：无法生成 judge", file=sys.stderr)
        return 2
    # ---- 先验证 reference 能跑（CPU、最小形状）。跑不了就不写任何产物。
    if Path(__file__).resolve().parent.joinpath("nextstep.py").is_file():
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_j_gen", str(card / "_common.py"))
        m = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(card))
        spec.loader.exec_module(m)
        shape = _smallest_shape(card)
        params = {}
        try:
            import sys as _s
            _s.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
            from opverify import parse_yaml
            data = parse_yaml((card / "shapes.yaml").read_text(encoding="utf-8")) or {}
            params = dict((data.get(shape) or {}).get("params") or {})
        except Exception:                                    # noqa: BLE001
            pass
        try:
            inp = m.build_inputs(params, seed=0, device="cpu")
        except TypeError:
            inp = m.build_inputs(params, seed=0)
        args = inp[:-1] if (inp and isinstance(inp[-1], dict)) else inp
        ref = m.reference(*args, params=params)
        ref = ref[0] if isinstance(ref, tuple) else ref
        if getattr(ref, "numel", lambda: 0)() == 0:
            raise RuntimeError("reference 返回空")
    except NotImplementedError:
        print("✗ reference()/build_inputs() 还是占位符 —— 第 2 步未完成，不能生成 judge",
              file=sys.stderr)
        return 2
    except Exception as e:                                   # noqa: BLE001
        print("✗ reference 跑不起来：%s: %s —— fail-closed，不写容差" % (type(e).__name__, e),
              file=sys.stderr)
        return 2

    evidence = _evidence_kind(card)
    # 证据种类 → 模板名（`self-consistent-only` 里的 `-` 不能直接进文件名）
    note = render("calibration_note_" + evidence.replace("-", "_"))
    out.mkdir(parents=True, exist_ok=True)
    judge_py = out / "judge.py"
    # 生成物源码在 `instrument/prompts/judge_runner.py`（对外契约，不在代码里拼）
    judge_py.write_text(render(
        "judge_runner.py", card=str(card), repo=str(_REPO_ROOT),
        engine=str(_ENGINE_DIR), evidence=evidence), encoding="utf-8")
    judge_py.chmod(0o755)

    # **卡自己的契约优先**：`tolerance.vs_fp32_ref.mode: tolerance` 表示这题的
    # 正确性由题面给的 rtol/atol 定义（不是通用的 bf16 ULP 口径）。
    # 不认它的话，judge 会拿 atol=1e-2 的默认值覆盖题面的 5e-2，
    # 一个 cos=0.9999945 的实现被判 REJECTED_ACCURACY（2026-12-01 端到端实测）。
    _ct = _contract_tolerance(card)
    tol = {
        "max_ulp": MAX_ULP_DEFAULT,
        "cosine": COSINE_DEFAULT,
        "rtol": float(_ct.get("rtol") or RTOL_DEFAULT)
        if str(_ct.get("mode")) == "tolerance" else RTOL_DEFAULT,
        "atol": float(_ct.get("max_abs") or ATOL_DEFAULT)
        if str(_ct.get("mode")) == "tolerance" else ATOL_DEFAULT,
        "evidence_kind": evidence,
        "calibrated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        # 校准覆盖的形状：目前只对最小形状做参考自检，明确写出来，
        # 避免下游误以为所有形状都校准过（lead 2026-11-28 遗留项 2）。
        "shapes": [shape],
        # 展示命令走 playbook（commands.yaml），改一处全对
        "calibration_cmd": command("judge_generate", judge=Path(__file__).resolve(),
                                   card=card, out=out),
    }
    tol["sha256"] = _sha256_normalized(tol)
    (out / "tolerance.json").write_text(
        json.dumps(tol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    cal = out / "CALIBRATION.md"
    cal.write_text(render(
        "calibration", card=str(card), shape=shape, evidence=evidence,
        calibrated_at=tol["calibrated_at"], calibration_cmd=tol["calibration_cmd"],
        # 结论句也按证据种类分模板（`calibration_note_<kind>.md`）
        note=note), encoding="utf-8")

    print("✓ judge 生成：%s" % out)
    print("  evidence_kind=%s  shape=%s" % (evidence, shape))
    print("  tolerance.json sha256=%s" % tol["sha256"][:16])
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="judge")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="从卡片生成 judge 与冻结容差")
    g.add_argument("--card", required=True)
    g.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.cmd == "generate":
        return generate(Path(a.card), Path(a.out))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
