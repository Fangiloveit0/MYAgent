# -*- coding: utf-8 -*-
"""線G34 compile破壞七輪。"""
import os, sys, types, unittest
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import _extract_actions, _target_mode_of  # noqa

def dest(seg):
    acts, nl = _extract_actions(seg)
    return ([(a["action_type"], a.get("target"), a.get("target_count"))
             for a in acts if "destroy" in a["action_type"]], nl, acts)

class TestG34(unittest.TestCase):
    def test_side_de_chosen_random(self):
        self.assertEqual(dest("破壞1個敵方的從者")[0],
            [("destroy_follower", "chosen_opp_follower", None)])
        self.assertEqual(_target_mode_of("破壞1個敵方的從者"), "opp_follower")
        self.assertEqual(dest("破壞敵方的1個從者")[0],
            [("destroy_follower", "chosen_opp_follower", None)])
        self.assertEqual(dest("破壞1個我方的從者")[0],
            [("destroy_follower", "chosen_my_follower", None)])
        self.assertEqual(_target_mode_of("破壞1個我方的從者"), "my_follower")
        self.assertEqual(dest("破壞2個敵方的從者")[0],
            [("destroy_follower", "chosen_opp_follower", 2)])
        self.assertEqual(dest("破壞2個我方的護符")[0],
            [("destroy_amulet", "chosen_my_follower", 2)])
        self.assertEqual(dest("隨機破壞敵方的1個從者")[0],
            [("destroy_follower", "random_opp_follower", None)])
        self.assertEqual(dest("隨機破壞1個敵方的從者")[0],
            [("destroy_follower", "random_opp_follower", None)])
        self.assertEqual(dest("將1個敵方的從者破壞")[0],
            [("destroy_follower", "chosen_opp_follower", None)])
        self.assertEqual(dest("指定1個敵方的從者，將其破壞")[0],
            [("destroy_follower", "chosen_opp_follower", None)])
        self.assertEqual(dest("抽1張牌，破壞1個敵方的從者")[0],
            [("destroy_follower", "chosen_opp_follower", None)])
    def test_all_variants(self):
        self.assertEqual(dest("破壞全部的敵方從者")[0],
            [("destroy_follower", "all_opp_followers", None)])
        self.assertEqual(dest("破壞場上所有的從者")[0],
            [("destroy_follower", "all_followers", None)])
        self.assertEqual(dest("破壞戰場上所有的護符")[0],
            [("destroy_amulet", "all_followers", None)])
        self.assertEqual(dest("破壞敵方場上的全部從者")[0],
            [("destroy_follower", "all_opp_followers", None)])
        self.assertEqual(dest("將全部敵方從者破壞")[0],
            [("destroy_follower", "all_opp_followers", None)])
        self.assertEqual(dest("破壞每1個從者")[0],
            [("destroy_follower", "all_followers", None)])
        self.assertEqual(dest("破壞任2個敵方從者")[0],
            [("destroy_follower", "chosen_opp_follower", 2)])
        self.assertEqual(_target_mode_of("破壞任2個敵方從者"), "opp_follower")
    def test_class_trait_keyword(self):
        d, _, acts = dest("破壞全部中立從者")
        self.assertEqual(d, [("destroy_follower", "all_followers", None)])
        self.assertEqual(acts[0].get("filter_class_id"), 0)
        d, _, acts = dest("破壞中立從者全體")
        self.assertEqual(acts[0].get("filter_class_id"), 0)
        d, _, acts = dest("破壞2個敵方精靈從者")
        self.assertEqual(d, [("destroy_follower", "chosen_opp_follower", 2)])
        self.assertEqual(acts[0].get("filter_class_id"), 1)
        self.assertEqual(dest("隨機破壞1個敵方精靈從者")[0],
            [("destroy_follower", "random_opp_follower", None)])
        d, _, acts = dest("破壞具有「機械」特徵的全部敵方從者")
        self.assertEqual(d, [("destroy_follower", "all_opp_followers", None)])
        self.assertEqual(acts[0].get("filter_trait"), "機械")
        d, _, acts = dest("破壞1個「機械」特徵的敵方從者")
        self.assertEqual(acts[0].get("filter_trait"), "機械")
        d, _, acts = dest("破壞全部具有【守護】的從者")
        self.assertEqual(d, [("destroy_follower", "all_followers", None)])
        self.assertEqual(acts[0].get("filter_keyword"), "ward")
        self.assertEqual(dest("隨機破壞1個具有【守護】的敵方從者")[0],
            [("destroy_follower", "random_opp_follower", None)])
        self.assertEqual(dest("破壞2個具有【守護】的敵方從者")[0],
            [("destroy_follower", "chosen_opp_follower", 2)])
    def test_cost_stat_filters(self):
        d, _, acts = dest("破壞攻擊力為3的敵方從者")
        self.assertEqual(d, [("destroy_follower", "chosen_opp_follower", None)])
        self.assertEqual(acts[0].get("filter_atk_min"), 3)
        self.assertEqual(acts[0].get("filter_atk_max"), 3)
        d, _, acts = dest("破壞攻擊力3以下的1個敵方從者")
        self.assertEqual(acts[0].get("filter_atk_max"), 3)
        for seg in ("破壞生命值3以下的全部敵方從者",
                    "破壞全部生命值3以下的敵方從者",
                    "破壞敵方全部生命值3以下的從者"):
            d, _, acts = dest(seg)
            self.assertEqual(d, [("destroy_follower", "all_opp_followers", None)], seg)
            self.assertEqual(acts[0].get("filter_hp_max"), 3, seg)
        d, _, acts = dest("破壞費用為3的全部敵方從者")
        self.assertEqual(acts[0].get("filter_cost"), 3)
        d, _, acts = dest("破壞1個費用3以下的護符")
        self.assertEqual(d, [("destroy_amulet", "chosen_any_follower", None)])
        self.assertEqual(acts[0].get("filter_cost_max"), 3)
        self.assertEqual(dest("破壞2個費用3以下的敵方護符")[0],
            [("destroy_amulet", "chosen_opp_follower", 2)])
    def test_random_cost_no_dup(self):
        for seg in ("破壞費用3以下的隨機敵方從者",
                    "隨機破壞費用3以下的敵方從者",
                    "隨機破壞1個費用3以下的敵方從者"):
            d, _, acts = dest(seg)
            self.assertEqual(d, [("destroy_follower", "random_opp_follower", None)], seg)
            self.assertEqual(acts[0].get("filter_cost_max"), 3, seg)
    def test_parallel_no_dup_and_self(self):
        self.assertEqual(sorted(dest("破壞1個敵方從者與1個自己的護符")[0]),
            sorted([("destroy_opp_follower", "chosen_opp_follower", None),
                    ("destroy_amulet", "chosen_my_follower", None)]))
        self.assertEqual(sorted(dest("破壞1個敵方從者與自身")[0]),
            sorted([("destroy_opp_follower", "chosen_opp_follower", None),
                    ("destroy_follower", "self", None)]))
        # 既有句式不回歸
        self.assertEqual(dest("破壞1個敵方從者")[0],
            [("destroy_opp_follower", "chosen_opp_follower", None)])
        self.assertEqual(dest("破壞全部敵方從者")[0],
            [("destroy_follower", "all_opp_followers", None)])
        self.assertEqual(dest("隨機破壞1個敵方從者")[0],
            [("destroy_follower", "random_opp_follower", None)])

if __name__ == "__main__":
    unittest.main()
