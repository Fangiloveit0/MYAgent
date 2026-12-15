# -*- coding: utf-8 -*-
"""線C22：compile 奪取句式二輪。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_card_rule_based  # noqa


def _compile(t):
    return compile_card_rule_based(
        {"name": "x", "type": "follower", "cost": 3,
         "skill_text": "【入場曲】" + t})


def _steals(r):
    return [a for b in r["branches"] for a in b["actions"]
            if a["action_type"] == "steal_follower"]


class TestC22(unittest.TestCase):
    def test_temporary_suffix_not_permanent(self):
        for t in ("奪取1個敵方從者的操控權，直到回合結束為止。",
                  "本回合中，奪取1個敵方從者的操控權。",
                  "抽1張卡片，奪取1個敵方從者的操控權，"
                  "直到回合結束為止。"):
            r = _compile(t)
            # AD254：暫奪已建模（duration 歸還），不再 needs_llm
            self.assertFalse(r["needs_llm"], t)
            self.assertEqual(len(_steals(r)), 1, t)
            self.assertEqual(_steals(r)[0].get("duration"),
                             "until_end_of_turn", t)
        r = _compile("奪取1個敵方從者的操控權，"
                     "直到回合結束為止給予其【疾馳】。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(len(_steals(r)), 1)

    def test_side_prefix_and_cost_prefix(self):
        for t in ("奪取敵方的1個從者的操控權。",
                  "奪取敵方1個從者的操控權。"):
            r = _compile(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertEqual(r["target_mode"], "opp_follower", t)
            self.assertEqual(_steals(r)[0]["target"],
                             "chosen_opp_follower", t)
        r = _compile("奪取費用3以下的1個敵方從者的操控權。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(_steals(r)[0].get("filter_cost_max"), 3)
        r = _compile("抽1張卡片，奪取敵方的1個從者的操控權。")
        self.assertEqual(len(_steals(r)), 1)

    def test_all_and_random_variants(self):
        for t in ("奪取敵方所有從者的操控權。",
                  "奪取所有敵方從者的操控權。",
                  "奪取全部敵方從者的操控權。",
                  "奪取敵方從者全體的操控權。",
                  "奪取敵方全體的從者的操控權。"):
            r = _compile(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertEqual(_steals(r)[0]["target"],
                             "all_opp_followers", t)
        for t in ("隨機奪取敵方的1個從者的操控權。",
                  "奪取隨機1個敵方從者的操控權。"):
            r = _compile(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertEqual(_steals(r)[0]["target"],
                             "random_opp_follower", t)
            self.assertEqual(r["target_mode"], "none", t)

    def test_multi_and_chinese_num_target_mode(self):
        r = _compile("奪取2個敵方從者的操控權。")
        self.assertEqual(_steals(r)[0]["target_count"], 2)
        self.assertEqual(r["target_mode"], "opp_follower")
        r = _compile("奪取一個敵方從者的操控權。")
        self.assertEqual(r["target_mode"], "opp_follower")


if __name__ == "__main__":
    unittest.main()
