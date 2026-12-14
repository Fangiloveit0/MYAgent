# -*- coding: utf-8 -*-
"""線E24 光紋二輪：光紋原不在 _KEYWORD_ZH 通用表——自授予/
全體/多指定/隨機/手牌授予、失去、filter_keyword、召喚 token
關鍵字、檢索限定全漏解析且洩漏為自身常駐；「使敵方從者失去
【光紋】」更被特例誤作授予（靜默反轉）。sim 進化形態
evo_light_rune 永不套用、光紋條件無 metric。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
from compile_effects_llm import (  # noqa
    compile_card_rule_based, compile_with_local_heuristic as C)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa


def _acts(r):
    return [(a["action_type"], a.get("keyword"), a.get("target"),
             a.get("target_count"), a.get("filter_keyword"))
            for b in r["branches"] for a in b["actions"]]


class TestE24Compile(unittest.TestCase):
    def test_grant_variants_no_static_leak(self):
        for text, tgt, cnt in (
                ("入場曲 獲得【光紋】", "self", None),
                ("入場曲 給予自己【光紋】", "self", None),
                ("進化時 獲得【光紋】", "self", None),
                ("入場曲 給予1個自己的從者【光紋】",
                 "chosen_my_follower", None),
                ("入場曲 給予1個敵方從者【光紋】",
                 "chosen_opp_follower", None),
                ("入場曲 給予2個自己的從者【光紋】",
                 "chosen_my_follower", 2),
                ("入場曲 給予自己的從者全體【光紋】",
                 "all_my_followers", None),
                ("入場曲 自己的從者全體獲得【光紋】",
                 "all_my_followers", None),
                ("入場曲 敵方從者全體獲得【光紋】",
                 "all_opp_followers", None),
                ("入場曲 隨機1個自己的從者獲得【光紋】",
                 "random_my_follower", None)):
            r = C(text)
            self.assertEqual(_acts(r),
                             [("gain_keyword", "light_rune", tgt,
                               cnt, None)], text)
            self.assertFalse(r["light_rune"], text)
            self.assertNotIn("light_rune", r["keywords"], text)
            self.assertFalse(r["needs_llm"], text)

    def test_hand_grant_and_innate(self):
        r = C("入場曲 手牌中的所有從者獲得【光紋】")
        self.assertEqual(_acts(r),
                         [("gain_keyword_hand", "light_rune",
                           None, None, None)])
        self.assertFalse(r["light_rune"])
        r = C("【守護】【光紋】")
        self.assertEqual(r["keywords"], ["ward", "light_rune"])
        self.assertTrue(r["light_rune"])
        self.assertFalse(r["untargetable"])

    def test_remove_not_inverted(self):
        for text, tgt in (
                ("入場曲 使1個敵方從者失去【光紋】",
                 "chosen_opp_follower"),
                ("入場曲 1個敵方從者失去【光紋】",
                 "chosen_opp_follower"),
                ("入場曲 敵方從者全體失去【光紋】",
                 "all_opp_followers")):
            r = C(text)
            self.assertEqual(_acts(r),
                             [("remove_keyword", "light_rune", tgt,
                               None, None)], text)
            self.assertFalse(r["light_rune"], text)
            self.assertFalse(r["needs_llm"], text)
        r = C("入場曲 使1個自己的從者失去【光紋】與【守護】")
        self.assertEqual(sorted(_acts(r)), sorted([
            ("remove_keyword", "light_rune",
             "chosen_my_follower", None, None),
            ("remove_keyword", "ward",
             "chosen_my_follower", None, None)]))

    def test_filter_summon_tutor(self):
        r = C("入場曲 破壞1個具有【光紋】的自己的從者")
        self.assertEqual(_acts(r),
                         [("destroy_follower", "",
                           "chosen_my_follower", None,
                           "light_rune")])
        self.assertFalse(r["light_rune"])
        r = C("入場曲 召喚1個2/2並具有【光紋】的妖精")
        self.assertEqual(_acts(r)[0][:2],
                         ("summon_follower", "light_rune"))
        self.assertFalse(r["light_rune"])
        r = C("入場曲 從牌組抽出1張具有【光紋】的從者卡")
        self.assertEqual(_acts(r)[0][0], "tutor")
        self.assertEqual(_acts(r)[0][4], "light_rune")
        self.assertFalse(r["light_rune"])

    def test_conditions(self):
        for text, metric in (
                ("入場曲 若自己的戰場上有光紋從者，抽1張牌",
                 "my_light_rune"),
                ("入場曲 若自己的戰場上有具有【光紋】的從者，抽1張牌",
                 "my_light_rune"),
                ("入場曲 若敵方戰場上有2個以上的光紋從者，抽1張牌",
                 "opp_light_rune"),
                ("入場曲 若自己的戰場上沒有光紋從者，抽1張牌",
                 "my_light_rune")):
            r = C(text)
            self.assertEqual(r["branches"][0]["condition_type"],
                             "threshold", text)
            self.assertEqual(r["branches"][0]["condition_metric"],
                             metric, text)
            self.assertFalse(r["light_rune"], text)
            self.assertFalse(r["needs_llm"], text)


class TestE24Sim(unittest.TestCase):
    def _fol(self, name, kw=None, v2=None):
        return Follower({"name": name, "type": "follower",
                         "cost": 2, "atk": 2, "hp": 3,
                         "keywords": kw or [],
                         "effects_v2": v2 or {}})

    def test_evo_form_light_rune(self):
        compiled = compile_card_rule_based({
            "name": "x", "type": "follower",
            "skill_text": "【守護】",
            "evo_skill_text": "【守護】【光紋】"})
        self.assertTrue(compiled["evo_light_rune"])
        env = SVHeadlessEnv([], [], seed=24)
        f = self._fol("x", ["ward"],
                      {"keywords": ["ward"], "branches": [],
                       "evo_keywords": compiled["evo_keywords"],
                       "evo_light_rune": True})
        self.assertFalse(f.light_rune)
        env._apply_evo_form(f)
        self.assertTrue(f.light_rune)
        g = self._fol("y", [], {"branches": [],
                                "evo_light_rune": True})
        env._apply_evo_form(g)
        self.assertTrue(g.light_rune)

    def test_metric_counts(self):
        env = SVHeadlessEnv([], [], seed=24)
        env.boards[0] = [self._fol("a", ["light_rune"]),
                         self._fol("b")]
        env.boards[1] = [self._fol("c", ["light_rune"]),
                         self._fol("d", ["light_rune"])]
        self.assertEqual(env._metric("my_light_rune", 0), 1)
        self.assertEqual(env._metric("opp_light_rune", 0), 2)
        env.boards[1][0].hp = 0
        self.assertEqual(env._metric("opp_light_rune", 0), 1)

    def test_remove_all_opp_execution(self):
        env = SVHeadlessEnv([], [], seed=24)
        env.boards[1] = [self._fol("敵光紋", ["light_rune"])]
        card = {"name": "src", "type": "spell", "cost": 1,
                "effects_v2": {"branches": [{
                    "trigger": "fanfare",
                    "condition_type": "none",
                    "actions": [{
                        "action_type": "remove_keyword",
                        "keyword": "light_rune",
                        "target": "all_opp_followers"}]}]}}
        env.execute_compiled_branches(card, "fanfare", owner=0)
        self.assertFalse(env.boards[1][0].light_rune)


if __name__ == "__main__":
    unittest.main()
