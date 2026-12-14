# -*- coding: utf-8 -*-
"""線D27 compile破壞三輪。"""
import os, sys, types, unittest
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import _extract_actions, _target_mode_of  # noqa

def dest(seg):
    acts, nl = _extract_actions(seg)
    return ([(a["action_type"], a.get("target"), a.get("target_count"))
             for a in acts if "destroy" in a["action_type"]], nl, acts)

class TestD27(unittest.TestCase):
    def test_all_word_orders(self):
        for seg, exp in [
            ("破壞我方全體護符", ("destroy_amulet", "all_my_followers", None)),
            ("破壞自己全體從者", ("destroy_follower", "all_my_followers", None)),
            ("破壞敵方全體的從者", ("destroy_follower", "all_opp_followers", None)),
            ("破壞雙方全部護符", ("destroy_amulet", "all_followers", None)),
            ("破壞雙方從者全體", ("destroy_follower", "all_followers", None)),
            ("破壞戰場上全部護符", ("destroy_amulet", "all_followers", None)),
            ("破壞敵方的其他全部從者",
             ("destroy_follower", "all_opp_followers", None)),
        ]:
            self.assertEqual(dest(seg)[0], [exp], seg)
    def test_card_target(self):
        d, _, _ = dest("破壞1個敵方從者或護符")
        self.assertEqual(d, [("destroy_follower", "chosen_opp_card", None)])
        self.assertEqual(_target_mode_of("破壞1個敵方從者或護符"), "opp_card")
        d, _, _ = dest("破壞1張敵方戰場上的卡片")
        self.assertEqual(d, [("destroy_follower", "chosen_opp_card", None)])
        self.assertEqual(_target_mode_of("破壞1張敵方戰場上的卡片"), "opp_card")
        d, _, _ = dest("破壞指定1張自己的卡片")
        self.assertEqual(d, [("destroy_follower", "chosen_my_card", None)])
        self.assertEqual(_target_mode_of("破壞指定1張自己的卡片"), "my_card")
    def test_random_count_first_and_other(self):
        self.assertEqual(dest("破壞2個隨機敵方從者")[0],
            [("destroy_follower", "random_opp_follower", 2)])
        self.assertEqual(dest("破壞1個隨機護符")[0],
            [("destroy_amulet", "random_follower", None)])
        self.assertEqual(dest("破壞其他2個從者")[0],
            [("destroy_follower", "chosen_other_any_follower", 2)])
        self.assertEqual(dest("破壞自己的其他1個從者")[0][0][1],
                         "chosen_other_my_follower")
        self.assertEqual(dest("破壞1個自己的其他從者")[0][0][1],
                         "chosen_other_my_follower")
    def test_fronted_and_filtered(self):
        self.assertEqual(dest("將敵方全體從者破壞")[0],
            [("destroy_follower", "all_opp_followers", None)])
        self.assertEqual(dest("將1個敵方從者破壞")[0],
            [("destroy_follower", "chosen_opp_follower", None)])
        d, _, acts = dest("破壞費用為3的敵方從者")
        self.assertEqual(d, [("destroy_opp_follower",
                              "chosen_opp_follower", None)])
        self.assertEqual(acts[0].get("filter_cost"), 3)
        d, _, acts = dest("破壞費用3以下的全部從者")
        self.assertEqual(d, [("destroy_follower", "all_followers", None)])
        self.assertEqual(acts[0].get("filter_cost_max"), 3)
        d, _, acts = dest("破壞攻擊力2以下的敵方全體從者")
        self.assertEqual(acts[0].get("filter_atk_max"), 2)
    def test_parallel_and_needs_llm(self):
        self.assertEqual(dest("破壞此從者與1個敵方從者")[0],
            [("destroy_follower", "self", None),
             ("destroy_follower", "chosen_opp_follower", None)])
        for seg in ("破壞攻擊力最高的敵方從者", "破壞已進化的敵方從者",
                    "破壞1個倒數護符", "破壞全部倒數護符",
                    "破壞其他全部護符"):
            d, nl, _ = dest(seg)
            self.assertEqual(d, [], seg)
            self.assertTrue(nl, seg)
    def test_no_false_positive(self):
        self.assertEqual(dest("此從者被破壞時，抽1張卡")[0], [])
        self.assertEqual(len(dest("破壞1個敵方從者")[0]), 1)
        self.assertEqual(len(dest("破壞敵方全體從者")[0]), 1)
        self.assertEqual(len(dest("破壞全部護符")[0]), 1)

if __name__ == "__main__":
    unittest.main()
