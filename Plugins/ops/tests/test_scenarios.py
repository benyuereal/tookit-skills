#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""场景映射（scenarios.yaml）守卫 —— S1 的机检部分。

为什么需要这层：surfaces.yaml 的 11 条攻击面是**平铺**的，它回答
「有哪些方向」，没回答「我这个场景该先试哪几条」。没有场景层，
agent 会把 11 条全试一遍，或者凭直觉挑一条——而那条往往不是这个场景的杠杆。

五条断言：
  1. 场景 ≥4 个，id 唯一且 kebab-case
  2. 每个场景挂 ≥3 条 surface，且都是 surfaces.yaml 里真实存在的 id
  3. 每个场景有优先序（surfaces 是列表，顺序即优先序）
  4. 每个场景有 detect / dead_ends / bound
  5. 场景之间不要求互斥，但 boundaries 必须给冲突规则
"""
import pathlib
import re
import unittest

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = pathlib.Path(__file__).resolve().parents[3]
REF = REPO / "Plugins/ops/skills/auto-iteration/references"
SCEN = REF / "scenarios.yaml"
SURF = REF / "surfaces.yaml"

KEBAB = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def _load(p):
    try:
        import yaml
    except ImportError:                       # pragma: no cover
        return None
    return yaml.safe_load(p.read_text(encoding="utf-8"))


class TestScenarios(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _load(SCEN)
        if cls.data is None:
            raise unittest.SkipTest("PyYAML 未安装")
        cls.surfaces = {s["id"] for s in (_load(SURF) or [])}

    def _case_test_at_least_four_scenarios(self):
        sc = self.data.get("scenarios") or []
        self.assertGreaterEqual(len(sc), 4, "场景数 %d < 4" % len(sc))
        ids = [s.get("id") for s in sc]
        self.assertEqual(len(ids), len(set(ids)), "场景 id 有重复")
        bad = [i for i in ids if not KEBAB.match(str(i))]
        self.assertEqual(bad, [], "id 不是 kebab-case：%s" % bad)

    def _case_test_each_scenario_has_three_plus_real_surfaces(self):
        bad = []
        for s in self.data.get("scenarios") or []:
            ss = s.get("surfaces") or []
            if len(ss) < 3:
                bad.append("%s 只挂 %d 条 surface（要求 ≥3）" % (s.get("id"), len(ss)))
                continue
            for item in ss:
                sid = item.get("id") if isinstance(item, dict) else item
                if sid not in self.surfaces:
                    bad.append("%s 挂了不存在的 surface %r" % (s.get("id"), sid))
        self.assertEqual(bad, [], "\n".join(bad))

    def _case_test_each_surface_entry_explains_why_and_how_to_check(self):
        """优先序不能只是列表——每条要写「为什么在这个场景优先」与「怎么验」。"""
        bad = []
        for s in self.data.get("scenarios") or []:
            for item in s.get("surfaces") or []:
                if not isinstance(item, dict):
                    bad.append("%s: surface 必须是带 why/check 的 mapping" % s.get("id"))
                    continue
                if not item.get("reason"):
                    bad.append("%s/%s 缺 why（凭什么排这个位置）"
                               % (s.get("id"), item.get("id")))
                if not item.get("check"):
                    bad.append("%s/%s 缺 check（怎么验它成立）"
                               % (s.get("id"), item.get("id")))
        self.assertEqual(bad, [], "\n".join(bad))

    def _case_test_each_scenario_has_detect_and_dead_ends(self):
        bad = []
        for s in self.data.get("scenarios") or []:
            for k in ("statement", "detect", "bound", "dead_ends"):
                if not s.get(k):
                    bad.append("%s 缺 %s" % (s.get("id"), k))
            if s.get("dead_ends") and len(s["dead_ends"]) < 2:
                bad.append("%s 的 dead_ends 少于 2 条（场景级死路通常不止一条）"
                           % s.get("id"))
        self.assertEqual(bad, [], "\n".join(bad))

    def _case_test_each_scenario_has_evaluable_detect_expr(self):
        """detect_expr 必须能被求值——否则「场景驱动」还是靠模型自述。"""
        bad = []
        for s in self.data.get("scenarios") or []:
            expr = s.get("detect_expr")
            if not expr:
                bad.append("%s 缺 detect_expr" % s.get("id"))
                continue
            try:
                # 用一组代表性的假变量试求值，确认语法与名字都对
                env = dict(params={"M": 32, "ctx": 8192, "tokens_per_expert": 8,
                                    "tile_height": 128},
                           dtype="bfloat16", op_kind="moe", ai=64.0,
                           machine_balance_point=313.0, time_scales_with_M=False)
                eval(compile(expr, "<detect_expr>", "eval"), {}, env)
            except Exception as e:
                bad.append("%s 的 detect_expr 求值失败: %s: %s"
                           % (s.get("id"), type(e).__name__, e))
        self.assertEqual(bad, [], "\n".join(bad))

    def _case_test_engine_ref_points_to_a_real_engine_card(self):
        """engine_ref 必须指向真实存在的 layer: engine 卡。

        为什么守这条：engine_ref 是把 docs/architecture/ENGINE.md 的结论接进场景表的桥。
        指向一个不存在的卡，场景表就会给出一条无法追溯的「决策」——
        比没有更糟，因为读者会以为背后有实测支撑。
        """
        import yaml as _yaml
        cards_dir = REPO / "Plugins/ops/op-atlas/cards"
        engine_cards = {}
        for cp in cards_dir.glob("*.yaml"):
            cd = _yaml.safe_load(cp.read_text(encoding="utf-8")) or {}
            if cd.get("layer") == "engine":
                engine_cards[cd.get("id") or cp.stem] = cd

        bad = []
        for s in self.data.get("scenarios") or []:
            er = s.get("engine_ref")
            if not er:
                continue
            card = er.get("card")
            if card not in engine_cards:
                bad.append("%s 的 engine_ref.card=%r 不是真实的 engine 卡（现有 %s）"
                           % (s.get("id"), card, sorted(engine_cards)))
            for f in ("applies_when", "decision"):
                if not er.get(f):
                    bad.append("%s 的 engine_ref 缺 %s" % (s.get("id"), f))
        self.assertEqual(bad, [], "\n".join(bad))

    def _case_test_boundaries_document_conflicts(self):
        """场景可能同时匹配；必须有冲突规则，否则攻击面优先序会用反。"""
        bs = self.data.get("boundaries") or []
        self.assertGreaterEqual(len(bs), 2, "boundaries 至少 2 条冲突规则")
        bad = [b for b in bs if not b.get("rule") or not b.get("reason")]
        self.assertEqual(bad, [], "boundaries 每条都要有 rule 与 why")

    def test_cases_matrix(self):
        run_unittest_cases(self)


if __name__ == "__main__":
    unittest.main()
