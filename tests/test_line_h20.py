# -*- coding: utf-8 -*-
"""線H20 沉默二輪稽核。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import Follower  # noqa


def _acts(text):
    r = C(text)
    return r, [a for b in r.get("branches", [])
               for a in b.get("actions", [])]


class TestH20(unittest.TestCase):
    def test_all_word_orders(self):
        cases = [
            ("入場曲：使自己的其他全體從者失去所有能力。",
             "all_other_my_followers"),
            ("入場曲：使我方其他全體從者失去所有能力。",
             "all_other_my_followers"),
            ("入場曲：使我方全體從者失去所有能力。",
             "all_my_followers"),
            ("入場曲：使自己的從者全體失去所有能力。",
             "all_my_followers"),
            ("入場曲：使全部自己的從者失去所有能力。",
             "all_my_followers"),
            ("入場曲：使敵方從者全體失去所有能力。",
             "all_opp_followers"),
            ("入場曲：使全部敵方從者失去所有能力。",
             "all_opp_followers"),
            ("入場曲：使從者全體失去所有能力。", "all_followers"),
            ("入場曲：使全部從者失去所有能力。", "all_followers"),
            ("入場曲：沉默我方全體從者。", "all_my_followers"),
        ]
        for text, tgt in cases:
            r, acts = _acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(
                [(a["action_type"], a.get("target")) for a in acts],
                [("silence", tgt)], text)

    def test_multi_chosen_and_cost_filter_order(self):
        r, acts = _acts("入場曲：使2個敵方從者失去所有能力。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(acts[0]["target"], "chosen_opp_follower")
        self.assertEqual(acts[0]["target_count"], 2)
        self.assertEqual(r.get("target_mode"), "opp_follower")
        r, acts = _acts("入場曲：沉默2個自己的從者。")
        self.assertEqual(acts[0]["target"], "chosen_my_follower")
        self.assertEqual(acts[0]["target_count"], 2)
        r, acts = _acts(
            "入場曲：使1個費用3以下的敵方從者失去所有能力。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(acts[0]["filter_cost_max"], 3)

    def test_duration_infix(self):
        r, acts = _acts(
            "入場曲：使1個敵方從者直到回合結束為止失去所有能力。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(acts[0]["duration"], "until_end_of_turn")
        self.assertEqual(r.get("target_mode"), "opp_follower")
        r, acts = _acts(
            "入場曲：使敵方全體從者直到敵方回合結束為止"
            "失去所有能力。")
        self.assertEqual(acts[0]["target"], "all_opp_followers")
        self.assertEqual(acts[0]["duration"],
                         "until_opp_end_of_turn")

    def test_ambiguous_stays_needs_llm(self):
        # 其他敵方從者單複不明、護符沉默未建模：不猜
        for text in ("入場曲：使其他敵方從者失去所有能力。",
                     "入場曲：使1個敵方護符失去所有能力。"):
            r, acts = _acts(text)
            self.assertTrue(r["needs_llm"], text)
            self.assertEqual(acts, [], text)

    def test_temp_silence_keeps_opp_end_grant(self):
        card = {"name": "x", "atk": 2, "hp": 3,
                "keywords": ["ward"],
                "effects_v2": {"branches": []}}
        f = Follower(card, summon_sick=False)
        f.silence("until_end_of_turn")
        # 沉默期間新授予「到敵方回合結束」吸血
        f.apply_keyword("drain", "until_opp_end_of_turn")
        self.assertTrue(f.drain)
        # 非持有者回合結束：暫時沉默到期，授予清單須保留
        f.remove_temp_effects(own_turn_end=False)
        self.assertFalse(f.silenced)
        self.assertTrue(f.ward)
        self.assertIn("drain", f.temp_keywords_opp_end)
        self.assertTrue(f.drain)
        # 持有者回合結束：授予到期清除，不變永久
        f.remove_temp_effects(own_turn_end=True)
        self.assertFalse(f.drain)
        self.assertTrue(f.ward)


if __name__ == "__main__":
    unittest.main()
