# -*- coding: utf-8 -*-
"""線E33 守護五輪。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import Follower, SVHeadlessEnv  # noqa


def _card(name, kw=None, branches=None):
    return {"name": name, "type": "follower", "cost": 2,
            "atk": 2, "hp": 3, "keywords": kw or [],
            "effects_v2": {"keywords": kw or [],
                           "branches": branches or []}}


def _acts(text):
    r = C(text, "x", "follower")
    return r, [a for b in r["branches"] for a in b["actions"]]


class TestE33(unittest.TestCase):
    def test_duration_this_turn_and_next_start(self):
        for text, dur in (
                ("入場曲 使自己的從者全體在本回合中獲得【守護】。",
                 "until_end_of_turn"),
                ("本回合中，自己的從者全體獲得【守護】。",
                 "until_end_of_turn"),
                ("入場曲 給予自己的從者全體【守護】"
                 "直到自己的下個回合開始。",
                 "until_opp_end_of_turn")):
            r, acts = _acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual([(a["action_type"], a["target"],
                               a["keyword"], a.get("duration"))
                              for a in acts],
                             [("gain_keyword", "all_my_followers",
                               "ward", dur)], text)

    def test_deck_grant_not_self_and_hand_all(self):
        r, acts = _acts("入場曲 使自己的牌庫中的從者全體獲得【守護】。")
        self.assertTrue(r["needs_llm"])
        self.assertEqual(acts, [])
        r, acts = _acts("入場曲 使自己的手牌中的從者全體獲得【守護】。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual([(a["action_type"], a["keyword"])
                          for a in acts],
                         [("gain_keyword_hand", "ward")])

    def test_ignore_ward_variants_and_quoted_grant(self):
        for text in ("可以無視【守護】進行攻擊。",
                     "攻擊時無視【守護】。",
                     "攻擊不受【守護】的影響。",
                     "此從者無視守護。"):
            r = C(text, "x", "follower")
            self.assertTrue(r["ignore_ward"], text)
            self.assertNotIn("ward", r["keywords"], text)
            self.assertFalse(r["needs_llm"], text)
        r, acts = _acts(
            "入場曲 使自己的從者全體獲得「攻擊不受【守護】影響」。")
        self.assertTrue(r["needs_llm"])
        self.assertFalse(r["ignore_ward"])
        self.assertEqual(acts, [])

    def test_kw_filter_bounce_banish_evolve(self):
        cases = (
            ("入場曲 將1個敵方守護從者返回手牌。",
             "bounce_follower", "chosen_opp_follower", "opp_follower"),
            ("入場曲 將1個具有【守護】的敵方從者返回手牌。",
             "bounce_follower", "chosen_opp_follower", "opp_follower"),
            ("入場曲 將敵方守護從者全體返回手牌。",
             "bounce_follower", "all_opp_followers", "none"),
            ("入場曲 使1個敵方守護從者消失。",
             "banish_follower", "chosen_opp_follower", "opp_follower"),
            ("入場曲 使敵方守護從者全體消失。",
             "banish_follower", "all_opp_followers", "none"),
            ("入場曲 使1個自己的守護從者進化。",
             "evolve_follower", "chosen_my_follower", "my_follower"),
            ("入場曲 使自己的守護從者全體進化。",
             "evolve_follower", "all_my_followers", "none"),
            ("入場曲 使自己的具有【守護】的從者全體進化。",
             "evolve_follower", "all_my_followers", "none"))
        for text, atype, tgt, tm in cases:
            r, acts = _acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(r["target_mode"], tm, text)
            self.assertEqual([(a["action_type"], a["target"],
                               a.get("filter_keyword"))
                              for a in acts],
                             [(atype, tgt, "ward")], text)

    def test_ward_condition_units_and_exact(self):
        for text, metric, val in (
                ("入場曲 若自己的戰場上有2名【守護】從者，"
                 "則抽1張牌。", "my_ward", 2),
                ("入場曲 若敵方守護從者有2個，則抽1張牌。",
                 "opp_ward", 2)):
            r = C(text, "x", "follower")
            b = r["branches"][0]
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual((b["condition_metric"],
                              b["condition_threshold"],
                              b["condition_op"]),
                             (metric, val, "=="), text)

    def test_sim_bounce_and_evolve_ward_only(self):
        e = SVHeadlessEnv([], [], seed=33)
        foe = [Follower(_card("w", ["ward"])),
               Follower(_card("p"))]
        e.boards = [[], foe]; e.hands = [[], []]; e.active = 0
        src = _card("s", branches=C(
            "入場曲 將敵方守護從者全體返回手牌。", "x",
            "follower")["branches"])
        e.execute_compiled_branches(src, "fanfare", owner=0)
        self.assertEqual([f.name for f in e.boards[1]], ["p"])
        self.assertEqual([c["name"] for c in e.hands[1]], ["w"])
        e2 = SVHeadlessEnv([], [], seed=33)
        mine = [Follower(_card("w", ["ward"])),
                Follower(_card("p"))]
        e2.boards = [mine, []]; e2.hands = [[], []]; e2.active = 0
        src2 = _card("s2", branches=C(
            "入場曲 使自己的守護從者全體進化。", "x",
            "follower")["branches"])
        e2.execute_compiled_branches(src2, "fanfare", owner=0)
        self.assertEqual([f.evolved for f in mine], [True, False])


if __name__ == "__main__":
    unittest.main()
