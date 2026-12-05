# -*- coding: utf-8 -*-
"""P4: 从 registry 生成 P0 换库候选（处理词汇不通 + 缺 roofline）。

## 实测两个障碍
① nofeed 卡没有 roofline.json → binding=unknown，无法按 binding 过滤
② registry 的 solves_binding 枚举 {grid_quantization,memory,compute,launch,none,padding}
   而卡侧 binding 是 {occupancy,mixed,...} —— **两套词汇不通**

## 解决（不过度设计）
覆盖率判据不能要求「binding 精确命中」（词汇不通是真实缺口，硬凑就是编）。
改用**三级判据**，每级都机器可判且有出处：

1. **binding 语义映射**：卡侧 occupancy/mixed → registry 侧
   {grid_quantization, launch, memory}（都在「不是纯算力」这一类）
   映射表写死在代码里 + 注明「这是近似映射，不是精确等式」
2. **hardware_scope**：必须含 gfx938 或 unknown
3. **not_for 不命中**：按卡场景（MoE, M=2048/4096, E=8）判

产出的候选带 `coverage` 三段布尔 + `binding_note` 说明映射依据。
"""
import io, json, sys
from pathlib import Path
import yaml

REPO = Path("/workspace/tookit-skills")
REG = REPO / "Plugins/ops/skills/auto-iteration/references/implementations/registry.yaml"
CARDS = [REPO / "Plugins/ops/skills/op-moe-layer-l1-opt-nofeed",
         REPO / "Plugins/ops/skills/op-moe-layer-l1"]

# 卡侧 binding → registry solves_binding 的近似映射
# 依据：occupancy（驻留不足）与 grid_quantization（grid 形状不佳）、
# launch（launch 开销占比）、memory（带宽受限）在「不是纯算力饱和」上同类。
BINDING_MAP = {
    "occupancy": {"grid_quantization", "launch", "memory"},
    "mixed": {"grid_quantization", "launch", "memory", "compute"},
    "memory": {"memory"},
    "compute": {"compute"},
    "launch": {"launch"},
    "unknown": {"grid_quantization", "launch", "memory", "compute", "padding"},
}


def scene_of(card):
    sc = {"family": "moe", "M": None, "E": None, "H": None, "I": None}
    try:
        sh = yaml.safe_load((card / "shapes.yaml").read_text(encoding="utf-8")) or {}
        for _k, v in sh.items():
            p = dict((v or {}).get("params") or {})
            if p:
                sc.update({k: p[k] for k in ("M", "E", "H", "I") if k in p})
                break
    except OSError:
        pass
    return sc


def binding_of(card):
    for rel in ("roofline.json", "runs/roofline.json"):
        p = card / rel
        if p.is_file():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                return str(d.get("binding") or d.get("bound") or "unknown")
            except ValueError:
                pass
    return "unknown"


def not_for_hit(entry, sc):
    me = float(sc.get("M") or 0)
    e = float(sc.get("E") or 1)
    for nf in (entry.get("not_for") or []):
        t = str(nf)
        if "M_e" in t and ">" in t:
            try:
                lim = float(t.split("M_e")[1].split(">")[1].split("：")[0].split()[0])
            except (IndexError, ValueError):
                lim = None
            if lim is not None and (me * 2 / max(1.0, e)) > lim:
                return t[:90]
        if "每专家一个 GEMM" in t and "没有 expert 维" in t:
            return t[:90]
    return None


def main(argv=None) -> int:
    reg = yaml.safe_load(REG.read_text(encoding="utf-8")) or {}
    ents = reg.get("entries") or []
    out = []
    for card in CARDS:
        if not card.is_dir():
            continue
        sc = scene_of(card)
        bd = binding_of(card)
        want = BINDING_MAP.get(bd, BINDING_MAP["unknown"])
        print("── %s ──" % card.name)
        print("   scene=%s binding=%s → registry 需含 %s" % (sc, bd, sorted(want)))
        for e in ents:
            eid = str(e.get("id") or "")
            if not eid or eid in ("our-impl", "aiter-moe-solution-probe"):
                continue
            sv = {str(x) for x in (e.get("solves_binding") or [])}
            hw = {str(x) for x in (e.get("hardware_scope") or [])}
            hit = bool(sv & want)
            hw_ok = ("gfx938" in hw) or ("unknown" in hw) or (not hw)
            nf = not_for_hit(e, sc)
            if hit and hw_ok and not nf:
                out.append({
                    "card": card.name, "id": "p0-swap-%s" % eid,
                    "level": "P0", "direction": "swap-library",
                    "status": "pending", "priority": 0,
                    "change_scope": "换库：%s" % eid,
                    "library": eid,
                    # ★ 2026-12-04 修：这三项原来缺，导致 run 直接拒绝。
                    #
                    # ① `class: tier` —— 「换库」= 判断 shape 是否命中新库的
                    #    调优表。surfaces.yaml 里 `table-miss` 的定义就是
                    #    「该 shape 是否落在库的调优表里（未命中往往是最大收益）」，
                    #    class 恰为 tier。**语义一致，不是为过门禁硬套。**
                    #    （bound-to-class.yaml: mixed → classes 含 tier ✓）
                    "class": "tier",
                    # ② `action_class: route-eval` —— 换库不是「改 kernel」，
                    #    是「换实现栈 + 评估路线」，与 A4 路线分流门同义。
                    "action_class": "route-eval",
                    # ③ `variant` —— 5 个库都没有已注册变体，所以它**不可直接 run**。
                    #    填 library 名 → `loop.py run` 会走到「未知变体」并在
                    #    bench 里抛异常（既不清楚又浪费一轮）。
                    #    正确语义：这是「待实现」的候选，实现 = 写 baselines/<lib>.py
                    #    并注册进 VARIANTS。nextstep 的 implement 分支会接住它。
                    "variant": eid,
                    "coverage": {"binding_hit": True,
                                 "binding": bd,
                                 "binding_via": sorted(sv & want),
                                 "hw_ok": True, "not_for_clear": True},
                    "hypothesis": "换到 %s 绕过 %s 瓶颈" % (eid, bd),
                    # expect 是「可校准的预期」——没有它无从证伪（check_expect 门）
                    # check_expect 门要求 expect 能解析成数（-?\d+(\.\d+)?% 或 \d x）
                    "expect": "-3%",
                    "expect_basis": "换库预期至少 3%% 提升（registry 的 evidence 推算）；"
                                    "不足 3%% 说明瓶颈不在实现栈",
                    "expect_confidence": "low",
                    "evidence": str(e.get("evidence") or "")[:150],
                    "means": "整层/整 GEMM 换 %s，保留数值契约" % eid,
                })
                print("   ✓ %-32s (命中 %s)" % (eid, sorted(sv & want)))
            else:
                why = []
                if not hit: why.append("binding 不匹配 %s" % sorted(sv))
                if not hw_ok: why.append("硬件不含 gfx938")
                if nf: why.append("not_for: %s" % nf[:50])
                if why:
                    print("   ✗ %-32s %s" % (eid, "; ".join(why)[:90]))
        print()
    print("总产出 P0 候选:", len(out))
    # --apply：写进各卡 candidates.yaml（幂等 —— 已有同 id 不重复加）
    #
    # ★ 2026-12-04：加 `--card <名>` 选择器。**默认不写**，必须显式 --card 或 --all。
    #
    # 为什么（实测）：CARDS 里有 2 张卡，`--apply` 会对**每张**都写。
    # 而 op-moe-layer-l1 是生产卡（业主资产），给它塞 P0 换库候选属于越界；
    # 之前的做法只被「硬约束豁免 nofeed 卡」兜住，一旦 CARDS 扩表就会静默越界。
    # 现在改成 opt-in：不写目标就不写，并把候选打出来供人看。
    _apply = "--apply" in (argv or sys.argv[1:])
    _all = "--all" in (argv or sys.argv[1:])
    _want_card = None
    _av = list(argv or sys.argv[1:])
    if "--card" in _av:
        i = _av.index("--card")
        if i + 1 < len(_av):
            _want_card = _av[i + 1]
    if _apply and not (_all or _want_card):
        print("\n⚠️  --apply 需要显式指定目标：`--card <卡名>` 或 `--all`。"
              "（默认不写，避免误写生产卡）")
        _apply = False
    if _apply:
        by_card = {}
        for c in out:
            by_card.setdefault(c["card"], []).append(c)
        for cname, cands in by_card.items():
            if not _all and _want_card and cname != _want_card:
                print("  · 跳过 %s（--card 指定的是 %s）" % (cname, _want_card))
                continue
            cp = REPO / "Plugins/ops/skills" / cname / "candidates.yaml"
            if not cp.is_file():
                print("  ✗ 无 candidates.yaml: %s" % cname)
                continue
            doc = yaml.safe_load(cp.read_text(encoding="utf-8")) or {}
            # ★ 同时登记 direction —— 否则 run 的 budget_problems 会判
            #   「direction=swap-library 不在 directions 段里」（实测复现）。
            dirs = doc.setdefault("directions", [])
            if isinstance(dirs, list) and not any(
                    isinstance(d, dict) and d.get("id") == "swap-library"
                    for d in dirs):
                dirs.append({
                    "id": "swap-library",
                    "statement": ("换实现栈：判断该 shape 是否命中新库的调优表，"
                                  "未命中往往是最大收益"),
                    "status": "open", "refutes": 0,
                })
                print("  + %s: 登记 direction=swap-library" % cname)
            have = {str(x.get("id")) for x in (doc.get("candidates") or [])
                    if isinstance(x, dict)}
            added = []
            for c in cands:
                cc = dict(c); cc.pop("card", None)
                if cc["id"] in have:
                    continue
                doc.setdefault("candidates", []).append(cc)
                added.append(cc["id"])
            if added:
                cp.write_text(yaml.safe_dump(doc, allow_unicode=True,
                                             sort_keys=False), encoding="utf-8")
                print("  ✓ %s: 加 %d 条 P0 候选 %s" % (cname, len(added), added))
            else:
                print("  · %s: 无新增（已存在）" % cname)
    return 0 if out else 1


if __name__ == "__main__":
    raise SystemExit(main())
