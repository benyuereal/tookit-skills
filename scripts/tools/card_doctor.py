#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""card_doctor —— 一张卡「能不能产出可信数字」的机械体检。

为什么需要它
------------
2026-12-01 一天里，三张卡（gemm-fp8 / fusion-rmsnorm-rope / flash-mla）在
**同一个位置**各摔了一次：

    gemm-fp8    ab.py 声明 measure_mode=back_to_back（不可 claim）
    rope        没有 variants.yaml ⇒ evidence_kind 恒为 self-consistent-only
    flash-mla   candidates 缺 defaults.bench_args ⇒ 引擎退回别人的参数

这些都不是算子问题，是**每张卡都必须有、但没人强制**的胶水。
它们的共同点是：**不在建卡时报错，而是在跑完几小时后以「claim FAIL」的形式出现。**

本脚本把它们收成一张清单，离线可跑（不占 GPU），任何一条 FAIL 都意味着
「这张卡现在产出的数不可复核」。

用法
----
    python3 -I scripts/card_doctor.py                 # 全仓
    python3 -I scripts/card_doctor.py --card op-xxx   # 单卡
    python3 -I scripts/card_doctor.py --json
"""
import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SKILLS = REPO / "Plugins" / "ops" / "skills"
#: 题面目录（两个仓平级）。测试 monkeypatch 它，不要再从 REPO 现算。
TASKS_DIR = REPO.parent / "toolkit-opbench" / "tasks"

#: 能被 judge 当作「独立证据」的角色（judge.VENDOR_ROLES 的镜像）
VENDOR_ROLES = {"competitor", "primary", "fallback"}
#: 可 claim 的测量模式（scripts/measure_mode.py 的镜像）
CLAIMABLE_MODES = {"event_isolated", "event_batched", "end_to_end"}


def _parse_yaml(path):
    """优先 PyYAML（能处理嵌套 list）；没有就退回仓库的极简解析器。"""
    txt = path.read_text(encoding="utf-8")
    try:
        import yaml
        return yaml.safe_load(txt) or {}
    except ImportError:
        sys.path.insert(0, str(REPO / "scripts"))
        from opverify import parse_yaml
        return parse_yaml(txt) or {}


def _common_variants(card):
    """_common.py 里 VARIANTS 的字面量（不 import —— 那会拖起 torch）。"""
    p = card / "_common.py"
    if not p.is_file():
        return None
    src = p.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"^VARIANTS\s*=\s*\(([^)]*)\)", src, re.M | re.S)
    if not m:
        return None
    return tuple(s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip())


def check_card(card):
    """返回 [(检查项, ok|None(不适用), 说明)]。"""
    out = []
    name = card.name

    def add(item, ok, why=""):
        out.append((item, ok, why))

    # 1) 必备文件
    for f in ("contract.yaml", "shapes.yaml", "_common.py", "bench/ab.py"):
        add("文件 %s" % f, (card / f).is_file())

    contract = {}
    if (card / "contract.yaml").is_file():
        try:
            contract = _parse_yaml(card / "contract.yaml")
        except Exception as e:                       # noqa: BLE001
            add("contract.yaml 可解析", False, str(e)[:60])
    if contract.get("deprecated") in (True, "true", "True"):
        add("未废弃", False, "replaced_by=%s" % contract.get("replaced_by"))
        return out

    # 2) 可 claim 的测量模式
    ab = card / "bench" / "ab.py"
    if ab.is_file():
        txt = ab.read_text(encoding="utf-8", errors="replace")
        modes = {m for m in CLAIMABLE_MODES if m in txt}
        bad = re.search(r'"measure_mode"\s*:\s*"([^"]+)"', txt)
        declared_bad = bool(bad and bad.group(1) not in CLAIMABLE_MODES)
        add("ab.py 有可 claim 的测量模式",
            bool(modes) and not declared_bad,
            ("声明了不可 claim 的 %r" % bad.group(1)) if declared_bad
            else ("有 %s" % sorted(modes) if modes else "只看到 back_to_back"))

    # 3) variants.yaml 与角色（决定 evidence_kind）
    v = card / "variants.yaml"
    if v.is_file():
        try:
            vd = _parse_yaml(v)
            roles = [str(x.get("role")) for x in (vd.get("variants") or [])
                     if isinstance(x, dict)]
            add("有独立证据源（vendor 角色）",
                any(r in VENDOR_ROLES for r in roles),
                "roles=%s" % sorted(set(roles)))
            names = [str(x.get("name")) for x in (vd.get("variants") or [])
                     if isinstance(x, dict)]
            impl = _common_variants(card) or ()
            missing = [n for n in names if n not in impl]
            add("variants.yaml 的 name 都在 VARIANTS 里", not missing,
                "未实现: %s" % missing if missing else "")
        except Exception as e:                       # noqa: BLE001
            add("variants.yaml 可解析", False, str(e)[:60])
    else:
        add("有独立证据源（vendor 角色）", False,
            "缺 variants.yaml ⇒ evidence_kind 恒为 self-consistent-only")

    # 4) 候选与参数
    cand = card / "candidates.yaml"
    if cand.is_file():
        try:
            cd = _parse_yaml(cand)
            defaults = cd.get("defaults") or {}
            add("candidates 声明 bench_args", bool(defaults.get("bench_args")),
                "" if defaults.get("bench_args") else "引擎会退回别人的默认参数")
            impl = _common_variants(card) or ()
            rows = [c for c in (cd.get("candidates") or []) if isinstance(c, dict)]
            dispatchable = [c for c in rows
                            if str(c.get("status") or "") not in ("done", "implemented")
                            and str(c.get("variant") or "") and str(c.get("variant")) not in impl]
            add("有可派候选（variant 未实现）", bool(dispatchable),
                str([c.get("id") for c in dispatchable][:3]))
            novar = [c.get("id") for c in rows
                     if str(c.get("status") or "") not in ("done", "implemented")
                     and not str(c.get("variant") or "")]
            add("pending 候选都写了 variant", not novar,
                "缺 variant: %s" % novar[:3] if novar else "")
        except Exception as e:                       # noqa: BLE001
            add("candidates.yaml 可解析", False, str(e)[:60])
    else:
        add("candidates.yaml 存在", False)

    # 5) 精度门
    add("有 bench/acc_probe.py", (card / "bench" / "acc_probe.py").is_file(),
        "" if (card / "bench" / "acc_probe.py").is_file() else "精度门会被跳过")

    # 6) 数字五元组（PLAN-CALIBER-STAMP §4.1）
    # 没有 bench_std.json 时不判（None = 尚未出数）；有就必须齐全。
    bs = card / "results" / "bench_std.json"
    if bs.is_file():
        try:
            sys.path.insert(0, str(REPO / "Plugins/ops/engine"))
            from caliber import stamp_problems
            probs = stamp_problems(json.loads(bs.read_text(encoding="utf-8")))
            add("bench_std 有完整五元组", not probs, "; ".join(probs))
        except Exception as e:                       # noqa: BLE001
            add("bench_std 有完整五元组", False, "读不了: %s" % str(e)[:60])
    else:
        add("bench_std 有完整五元组", None, "尚未出数（results/bench_std.json 不存在）")

    # 7) `--shapes` 的字面量能不能对上某道题面（DISPATCH27 §3）
    # 写死本身没错（那张卡就该测那几档），错的是**被复用到别的题时没人拦**：
    # uuid 对不上一律 invalid:deliverable_schema，而这条要跑完几十分钟才暴露。
    # 这里给 WARN（ok=None），不进 FAIL——它不是「这张卡坏了」，是「这张卡绑定了题」。
    lit = _bench_shapes_literal(card)
    if lit is not None:
        keys = set()
        if (card / "shapes.yaml").is_file():
            try:
                raw = _parse_yaml(card / "shapes.yaml")
                keys = set(raw) if isinstance(raw, dict) else set()
            except Exception:                        # noqa: BLE001
                keys = set()
        tasks_dir = TASKS_DIR
        if not tasks_dir.is_dir():
            add("--shapes 与某道题面一致", None,
                "WARN: 找不到题面目录 %s，未校验" % tasks_dir)
        else:
            hit = None
            for wl in sorted(tasks_dir.glob("*/workload.jsonl")):
                try:
                    want = {json.loads(x)["uuid"] for x in
                            wl.read_text(encoding="utf-8").splitlines() if x.strip()}
                except Exception:                    # noqa: BLE001
                    continue
                if want == keys:
                    hit = wl.parent.name
                    break
            if hit:
                add("--shapes 与某道题面一致", True, "绑定 %s" % hit)
            else:
                add("--shapes 与某道题面一致", None,
                    "WARN: shapes=%s 在题面里找不到（复用到别的题会判 "
                    "invalid:deliverable_schema）" % sorted(keys)[:6])

    # 8) 候选里有没有「预期更快」的方向（ASSESS-op-moe-layer-l1 §5）
    # 一张卡可以永远只跑「预期更慢」的负对照：每次都得 REJECTED_NO_GAIN，
    # 而所有门禁全绿 —— 因为「正确拒绝」和「找不到更好的」在现有指标下无法区分。
    # 负对照是合法阶段，所以只 WARN，不 FAIL；但必须让它可见。
    exps = _candidate_expects(card)
    if exps is None:
        add("候选里有预期更快的方向", None, "candidates.yaml 不可解析，未校验")
    elif not exps:
        add("候选里有预期更快的方向", None,
            "WARN: 候选都没写 expect，无法判断有没有增长方向")
    else:
        grew = [e for e in exps if ("快" in e and "慢" not in e)]
        if grew:
            add("候选里有预期更快的方向", True, "%d 条预期更快" % len(grew))
        else:
            add("候选里有预期更快的方向", None,
                "WARN: %d 条候选无一条预期更快（全是负对照）——能拒绝，但没在试变快"
                % len(exps))
    return out


def _candidate_expects(card):
    """candidates.yaml 里所有候选的 `expect` 字段；不可解析返回 None，没有返回 []。

    卡有两种顶层格式（见 engine/card.py），这里只认 dict + `candidates` 列表。
    """
    cand = card / "candidates.yaml"
    if not cand.is_file():
        return []
    try:
        cd = _parse_yaml(cand)
    except Exception:                                # noqa: BLE001
        return None
    if not isinstance(cd, dict):
        return []
    rows = cd.get("candidates")
    if not isinstance(rows, list):
        return []
    out = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        e = r.get("expect")
        if e:
            out.append(str(e))
    return out


def _bench_shapes_literal(card):
    """candidates.yaml 的 `--shapes` 后面那串字面量；没有就 None。"""
    cand = card / "candidates.yaml"
    if not cand.is_file():
        return None
    try:
        cd = _parse_yaml(cand)
    except Exception:                                # noqa: BLE001
        return None
    # 卡有两种顶层格式（见 engine/card.py）：dict 或候选列表。老格式没有 defaults。
    if not isinstance(cd, dict):
        return None
    defaults = cd.get("defaults")
    if not isinstance(defaults, dict):
        return None
    args = defaults.get("bench_args") or []
    for i, tok in enumerate(args):
        if str(tok) == "--shapes" and i + 1 < len(args):
            return str(args[i + 1])
    return None


def report(cards, as_json=False):
    rows = {}
    for card in cards:
        rows[card.name] = check_card(card)
    if as_json:
        print(json.dumps({k: [{"item": i, "ok": o, "reason": w} for i, o, w in v]
                          for k, v in rows.items()}, ensure_ascii=False, indent=1))
        return rows

    bad_cards = 0
    for name, items in rows.items():
        fails = [x for x in items if x[1] is False]
        mark = "✓" if not fails else "✗"
        print("%s %-28s %d/%d" % (mark, name, len(items) - len(fails), len(items)))
        for item, ok, why in fails:
            print("    ✗ %-32s %s" % (item, why))
        # WARN **必须打出来**：它的全部价值就是「复用时让人看见」。
        # 只收集不显示等于没做（DISPATCH27 §3 的原话）。
        for item, ok, why in items:
            if ok is None and str(why).startswith("WARN"):
                print("    ⚠ %-32s %s" % (item, str(why)[5:].strip()))
        bad_cards += bool(fails)
    print("\n%d 张卡，%d 张有 FAIL" % (len(rows), bad_cards))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="卡片可复核性体检（不占 GPU）")
    ap.add_argument("--card", default=None, help="只看一张（op-xxx）")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    if a.card:
        cards = [SKILLS / a.card]
        if not cards[0].is_dir():
            print("✗ 没有这个卡目录: %s" % cards[0], file=sys.stderr)
            return 2
    else:
        # 只体检「算子卡」：有 contract.yaml 的才算；op-profiling / op-roofline
        # 这类技能目录不是卡，硬算会让报告全是噪声。
        cards = sorted(p for p in SKILLS.glob("op-*")
                       if p.is_dir() and (p / "contract.yaml").is_file())
        skipped = [p.name for p in SKILLS.glob("op-*")
                   if p.is_dir() and not (p / "contract.yaml").is_file()]
        if skipped:
            print("（跳过 %d 个非算子目录：%s）\n"
                  % (len(skipped), ", ".join(skipped[:6])))

    rows = report(cards, as_json=a.json)
    if a.json:
        return 0
    # 退出码：有 FAIL 就非零（便于 CI / cron 直接判）
    return 1 if any(x[1] is False for v in rows.values() for x in v) else 0


if __name__ == "__main__":
    sys.exit(main())
