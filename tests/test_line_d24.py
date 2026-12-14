# -*- coding: utf-8 -*-
"""線D24 compile破壞二輪。"""
import os, sys, types, unittest
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import _extract_actions, _target_mode_of  # noqa

def dest(seg):
    acts, _ = _extract_actions(seg)
    return [(a["action_type"], a.get("target"), a.get("target_count"))
            for a in acts if "destroy" in a["action_type"]]

class TestD24(unittest.TestCase):
    def test_side_before_count(self):
        self.assertEqual(dest("破壞敵方1個從者"),
            [("destroy_follower", "chosen_opp_follower", None)])
        self.assertEqual(dest("破壞我方1個從者"),
            [("destroy_follower", "chosen_my_follower", None)])
        self.assertEqual(dest("破壞敵方2個護符"),
            [("destroy_amulet", "chosen_opp_follower", 2)])
        self.assertEqual(_target_mode_of("破壞敵方1個從者"),
                         "opp_follower")
        self.assertEqual(_target_mode_of("破壞我方1個從者"),
                         "my_follower")
    def test_all_word_orders(self):
        self.assertEqual(dest("破壞敵方從者全體"),
            [("destroy_follower", "all_opp_followers", None)])
        self.assertEqual(dest("破壞自己的從者全體"),
            [("destroy_follower", "all_my_followers", None)])
        self.assertEqual(dest("破壞自己的全部從者"),
            [("destroy_follower", "all_my_followers", None)])
        self.assertEqual(dest("破壞全部我方從者"),
            [("destroy_follower", "all_my_followers", None)])
        self.assertEqual(dest("破壞場上全部從者"),
            [("destroy_follower", "all_followers", None)])
    def test_amulet_all_not_single(self):
        self.assertEqual(dest("破壞敵方護符全體"),
            [("destroy_amulet", "all_opp_followers", None)])
        self.assertEqual(dest("破壞護符全體"),
            [("destroy_amulet", "all_followers", None)])
        self.assertEqual(dest("破壞我方全部護符"),
            [("destroy_amulet", "all_my_followers", None)])
        self.assertEqual(len(dest("破壞自己的全部護符")), 1)
        self.assertEqual(dest("破壞1個我方護符"),
            [("destroy_amulet", "chosen_my_follower", None)])
    def test_random_side_first_and_no_dup(self):
        self.assertEqual(dest("隨機破壞敵方1個從者"),
            [("destroy_follower", "random_opp_follower", None)])
        self.assertEqual(dest("隨機破壞我方2個從者"),
            [("destroy_follower", "random_my_follower", 2)])
        # 原隨機多目標後段再加指定破壞=破壞兩次
        self.assertEqual(dest("隨機破壞2個敵方從者"),
            [("destroy_follower", "random_opp_follower", 2)])
    def test_choose_multi_then_destroy(self):
        self.assertEqual(dest("指定2個敵方從者，將其破壞"),
            [("destroy_follower", "chosen_opp_follower", 2)])
        self.assertEqual(dest("指定2個護符，將其破壞"),
            [("destroy_amulet", "chosen_any_follower", 2)])
    def test_other_all(self):
        self.assertEqual(dest("破壞其他全部從者"),
            [("destroy_follower", "all_other_followers", None)])
        self.assertEqual(dest("破壞其他自己的全部從者"),
            [("destroy_follower", "all_other_my_followers", None)])
        self.assertEqual(dest("破壞其他所有敵方從者"),
            [("destroy_follower", "all_opp_followers", None)])
        self.assertEqual(dest("破壞除此從者以外的全部從者"),
            [("destroy_follower", "all_other_followers", None)])
        self.assertEqual(dest("破壞1個其他敵方從者"),
            [("destroy_opp_follower", "chosen_opp_follower", None)])
    def test_no_false_positive(self):
        self.assertEqual(dest("此從者被破壞時，抽1張卡"), [])
        self.assertEqual(dest("不會被能力破壞"), [])
        self.assertEqual(len(dest("破壞1個敵方從者")), 1)

if __name__ == "__main__":
    unittest.main()
