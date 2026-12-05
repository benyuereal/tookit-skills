#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S5：证伪必须能追溯到机制。

纪律原文：「判死时要能追溯到机制，不许写『试过，慢』」。
为什么这条重要：**机制能迁移到下一个算子，结论不能**。
一条「layout-pack 试过，慢了 3%」对后来者毫无价值；
「layout-pack 让 LDS 从 16KB 涨到 32KB，把 3 CTA/CU 打到 2」才是可复用的知识。

本测试守两件事：
  1. 新增的 refuted 条目必须带 mechanism（或 PMC 计数器引用）
  2. mechanism 不能是空话（长度与内容都要有实质）

存量条目用 LEGACY_FREEZE 冻结——它们写于本纪律之前，`why` 里其实
有机制描述但没进独立字段。**不批量补**：补不出真实机制就是编造。
"""
import pathlib
import re
import unittest

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = pathlib.Path(__file__).resolve().parents[3]
CARDS = REPO / "Plugins/ops/skills"

# 冻结：本纪律生效前已存在的条目数（按卡）。只许减，不许增。
LEGACY_FREEZE = {
    # 2026-11-23：43 → 42。prefetch_1slice 改记为 stalled
    # （它的 why 原文写明「不是预取这个想法错，而是在这个循环结构里不划算」，
    #   属于「变慢但结构变了」，原先记 refuted 会连带封掉方向）。
    "op-flash-mla": 42,
}

# 机制必须有点实质：太短、或全是泛词，等于没写
VAGUE = re.compile(r"^(试过|慢|不行|没效果|不work|无效)[，。 ]*$", re.I)
PMC_HINT = re.compile(r"SQ_[A-Z_]+|GRBM[A-Z_]*|PMC|LDS|VGPR|CTA/CU|L2", re.I)
MIN_LEN = 20


def _cards_with_candidates():
    return sorted(p.parent for p in CARDS.glob("*/candidates.yaml"))


def _load(p):
    try:
        import yaml
    except ImportError:                        # pragma: no cover
        return None
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


#: 失败文案模板（与判据分离：改文案不用碰判断逻辑）。
#: 统一用 `_render(key, **ctx)` 出字符串，不在判据里拼消息。
REFUTE_MSG = {
    "no_mechanism": "{name}/{ref}：无 mechanism 也无 PMC 引用",
    "too_short": "{name}/{ref}：mechanism 过短（{n} 字）",
    "vague": "{name}/{ref}：mechanism 是空话 {mech!r}",
    "frozen_missing": "{name} 的 candidates.yaml 不见了",
    "frozen_shrunk": "{name}：冻结 {frozen} 条，实际只剩 {actual} 条 —— 条目被删了，冻结数要跟着降",
    "body": "新增证伪必须写机制（机制能迁移，结论不能）：\n{items}",
}


def _render(key, **ctx):
    """按模板出文案。**消息只在这里生成**，判据里只挑 key。"""
    return REFUTE_MSG[key].format(**ctx)


def _refute_problems(name, entry):
    """一条证伪记录的失败项（返回模板渲染后的字符串列表，空 = 合格）。"""
    ref = entry.get("id", "?")
    mech = str(entry.get("mechanism") or "")
    text = str(entry.get("reason") or "") + mech
    if not mech and not PMC_HINT.search(text):
        return [_render("no_mechanism", name=name, ref=ref)]
    out = []
    if mech and len(mech) < MIN_LEN:
        out.append(_render("too_short", name=name, ref=ref, n=len(mech)))
    if mech and VAGUE.match(mech.strip()):
        out.append(_render("vague", name=name, ref=ref, mech=mech))
    return out


class TestRefuteMechanism(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {}
        for card in _cards_with_candidates():
            d = _load(card / "candidates.yaml")
            if isinstance(d, list):          # 裸 list 是合法格式（见 card.normalize_candidates）
                d = {"candidates": d}
            if d is not None:
                cls.data[card.name] = d
        if not cls.data:
            raise unittest.SkipTest("没有 candidates.yaml 或 PyYAML 未安装")

    def _case_test_new_refutes_have_mechanism(self):
        findings = []
        for name, d in self.data.items():
            refs = d.get("refuted") or []
            frozen = LEGACY_FREEZE.get(name, 0)
            new_items = refs[frozen:] if len(refs) > frozen else []
            for entry in new_items:
                findings.extend(_refute_problems(name, entry))
        self.assertEqual(findings, [],
                         _render("body", items="\n".join(findings)))

    def _case_test_freeze_counts_still_match(self):
        """冻结额度必须不小于实际存量——否则说明条目被删了，冻结数要跟着降。"""
        bad = []
        for name, frozen in LEGACY_FREEZE.items():
            d = self.data.get(name)
            if d is None:
                bad.append(_render("frozen_missing", name=name))
                continue
            n = len(d.get("refuted") or [])
            if n < frozen:
                bad.append("%s: 实际 %d 条 < 冻结 %d 条（条目被删了，请降冻结数）"
                           % (name, n, frozen))
        self.assertEqual(bad, [], "\n".join(bad))

    def _case_test_at_least_three_cards_have_candidates(self):
        """S2：至少 3 个不同家族的卡有 candidates。"""
        self.assertGreaterEqual(len(self.data), 3,
                                "只有 %d 张卡有 candidates" % len(self.data))

    def test_cases_matrix(self):
        run_unittest_cases(self)


if __name__ == "__main__":
    unittest.main()
