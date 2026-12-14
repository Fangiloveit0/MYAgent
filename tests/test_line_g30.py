# -*- coding: utf-8 -*-
"""線G30 compile破壞五輪。"""
import os, sys, types, unittest
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import _extract_actions, _target_mode_of  # noqa

def dest(seg):
    acts, nl = _extract_actions(seg)
    return ([(a["action_type"], a.get("target"), a.get("target_count"))
             for a in acts if "destroy" in a["action_type"]], nl, acts)

class TestG30(unittest.TestCase):
    def test_any_chosen(self):
        self.assertEqual(dest("破壞任一從者")[0],
            [("destroy_follower", "chosen_any_follower", None)])
        self.assertEqual(dest("破壞任1個敵方從者")[0],
            [("destroy_follower", "chosen_opp_follower", None)])
        self.assertEqual(_target_mode_of("破壞任1個敵方從者"),
                         "opp_follower")
        self.assertEqual(dest("破壞任一敵方護符")[0],
            [("destroy_amulet", "chosen_opp_follower", None)])
        self.assertEqual(dest("破壞任一張敵方卡片")[0],
            [("destroy_follower", "chosen_opp_card", None)])
        self.assertEqual(_target_mode_of("破壞任一張敵方卡片"),
                         "opp_card")
    def test_random_zhang_and_fronted(self):
        self.assertEqual(dest("隨機破壞1張敵方從者")[0],
            [("destroy_follower", "random_opp_follower", None)])
        self.assertEqual(dest("隨機破壞2張敵方護符")[0],
            [("destroy_amulet", "random_opp_follower", 2)])
        self.assertEqual(dest("破壞2張隨機敵方從者")[0],
            [("destroy_follower", "random_opp_follower", 2)])
        self.assertEqual(dest("將隨機1個敵方從者破壞")[0],
            [("destroy_follower", "random_opp_follower", None)])
        self.assertEqual(dest("隨機將1個敵方從者破壞")[0],
            [("destroy_follower", "random_opp_follower", None)])
        d, nl, _ = dest("隨機破壞1張敵方卡片")
        self.assertEqual(d, []); self.assertTrue(nl)
    def test_parallel_second(self):
        self.assertEqual(dest("破壞全部敵方從者與全部敵方護符")[0],
            [("destroy_follower", "all_opp_followers", None),
             ("destroy_amulet", "all_opp_followers", None)])
        self.assertEqual(dest("破壞敵方全部從者與護符")[0],
            [("destroy_follower", "all_opp_followers", None),
             ("destroy_amulet", "all_opp_followers", None)])
        self.assertEqual(
            sorted(dest("破壞1個自己的護符與1個敵方的護符")[0]),
            sorted([("destroy_amulet", "chosen_my_follower", None),
                    ("destroy_amulet", "chosen_opp_follower", None)]))
        self.assertEqual(dest("破壞每個敵方從者")[0],
            [("destroy_follower", "all_opp_followers", None)])
        self.assertEqual(dest("破壞每個敵方護符")[0],
            [("destroy_amulet", "all_opp_followers", None)])
    def test_class_trait_keyword_amulet_cost(self):
        d, _, acts = dest("破壞1個敵方精靈從者")
        self.assertEqual(acts[0].get("filter_class_id"), 1)
        self.assertEqual(_target_mode_of("破壞1個敵方精靈從者"),
                         "opp_follower")
        d, _, acts = dest("破壞全部敵方精靈從者")
        self.assertEqual(d, [("destroy_follower",
                              "all_opp_followers", None)])
        self.assertEqual(acts[0].get("filter_class_id"), 1)
        d, _, acts = dest("破壞1個具有「機械」特徵的敵方從者")
        self.assertEqual(acts[0].get("filter_trait"), "機械")
        d, _, acts = dest("破壞具有【疾馳】的全部敵方從者")
        self.assertEqual(acts[0].get("filter_keyword"), "storm")
        d, _, acts = dest("破壞敵方全部具有【守護】的從者")
        self.assertEqual(acts[0].get("filter_keyword"), "ward")
        d, _, acts = dest("破壞1個費用3以下的敵方護符")
        self.assertEqual(d, [("destroy_amulet",
                              "chosen_opp_follower", None)])
        self.assertEqual(acts[0].get("filter_cost_max"), 3)
        d, _, acts = dest("破壞全部費用3以下的護符")
        self.assertEqual(d, [("destroy_amulet", "all_followers", None)])
        self.assertEqual(acts[0].get("filter_cost_max"), 3)
    def test_cost_variants(self):
        d, _, acts = dest("破壞費用3點以下的敵方從者")
        self.assertEqual(acts[0].get("filter_cost_max"), 3)
        d, _, acts = dest("破壞1個費用不超過3的敵方從者")
        self.assertEqual(acts[0].get("filter_cost_max"), 3)
        d, _, acts = dest("破壞費用不超過3的全部從者")
        self.assertEqual(d, [("destroy_follower", "all_followers", None)])
        self.assertEqual(acts[0].get("filter_cost_max"), 3)
    def test_needs_llm_and_no_false_positive(self):
        for seg in ("破壞最多2個敵方從者", "破壞任意數量的敵方從者",
                    "破壞手牌中的1張卡片", "破壞1個證據",
                    "破壞該從者", "破壞攻擊中的敵方從者",
                    "破壞本回合進場的敵方從者",
                    "破壞未具有【守護】的敵方從者"):
            d, nl, _ = dest(seg)
            self.assertEqual(d, [], seg)
            self.assertTrue(nl, seg)
        self.assertEqual(len(dest("破壞1個敵方從者")[0]), 1)
        self.assertEqual(len(dest("破壞敵方全體從者")[0]), 1)
        self.assertEqual(dest("此從者被破壞時，抽1張卡")[0], [])

if __name__ == "__main__":
    unittest.main()
