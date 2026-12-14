# -*- coding: utf-8 -*-
"""線C26 compile傷害句式五輪。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import _extract_actions, _target_mode_of  # noqa


def dmg(text):
    acts, nl = _extract_actions(text)
    return sorted((a["action_type"], a.get("value"), a.get("target"),
                   a.get("target_count"), a.get("filter_keyword"),
                   a.get("filter_atk_max"), a.get("value_source"))
                  for a in acts), nl


class TestC26(unittest.TestCase):
    def test_other_chosen_random(self):
        for t in ("給予其他1個從者2點傷害", "給予1個其他從者2點傷害"):
            self.assertEqual(dmg(t)[0], [("dmg_follower", 2,
                             "chosen_other_any_follower",
                             None, None, None, None)], t)
        self.assertEqual(dmg("給予自己的其他1個從者2點傷害")[0],
                         [("dmg_follower", 2,
                           "chosen_other_my_follower",
                           None, None, None, None)])
        self.assertEqual(_target_mode_of("給予自己的其他1個從者2點傷害"),
                         "my_follower")
        self.assertEqual(dmg("給予1個其他的敵方從者2點傷害")[0],
                         [("dmg_follower", 2, "chosen_opp_follower",
                           None, None, None, None)])
        self.assertEqual(_target_mode_of("給予1個其他的敵方從者2點傷害"),
                         "opp_follower")
        self.assertEqual(dmg("隨機給予其他1個從者2點傷害")[0],
                         [("dmg_follower", 2,
                           "random_other_any_follower",
                           None, None, None, None)])

    def test_battlefield_all_and_keyword_after_all(self):
        self.assertEqual(dmg("給予敵方戰場上全部從者2點傷害")[0],
                         [("dmg_all_opp", 2, "all_opp_followers",
                           None, None, None, None)])
        self.assertEqual(dmg("給予自己戰場上全部從者2點傷害")[0],
                         [("dmg_follower", 2, "all_my_followers",
                           None, None, None, None)])
        self.assertEqual(dmg("給予場上全部從者2點傷害")[0],
                         [("dmg_follower", 2, "all_followers",
                           None, None, None, None)])
        self.assertEqual(
            dmg("給予自己的全體具有【守護】的從者2點傷害")[0],
            [("dmg_follower", 2, "all_my_followers",
              None, "ward", None, None)])
        self.assertEqual(
            dmg("給予敵方全體具有【守護】的從者2點傷害")[0],
            [("dmg_all_opp", 2, "all_opp_followers",
              None, "ward", None, None)])
        self.assertEqual(dmg("給予全體具有【守護】的從者2點傷害")[0],
                         [("dmg_follower", 2, "all_followers",
                           None, "ward", None, None)])

    def test_random_variants_and_chosen_word_order(self):
        for t in ("隨機對1個敵方從者造成2點傷害",
                  "給予隨機的1個敵方從者2點傷害"):
            self.assertEqual(dmg(t)[0], [("dmg_follower", 2,
                             "random_opp_follower", None,
                             None, None, None)], t)
        self.assertEqual(dmg("給予我方1個從者2點傷害")[0],
                         [("dmg_follower", 2, "chosen_my_follower",
                           None, None, None, None)])
        self.assertEqual(_target_mode_of("給予我方1個從者2點傷害"),
                         "my_follower")
        self.assertEqual(dmg("給予一個敵方從者2點傷害")[0],
                         [("dmg_follower", 2, "chosen_opp_follower",
                           None, None, None, None)])
        self.assertEqual(_target_mode_of("給予一個敵方從者2點傷害"),
                         "opp_follower")
        self.assertEqual(
            dmg("給予攻擊力為3以下的1個敵方從者2點傷害")[0],
            [("dmg_follower", 2, "chosen_opp_follower",
              None, None, 3, None)])
        self.assertEqual(
            _target_mode_of("給予攻擊力為3以下的1個敵方從者2點傷害"),
            "opp_follower")

    def test_distribute_variants(self):
        self.assertEqual(
            dmg("分配2點傷害給敵方主戰者與敵方全體從者")[0],
            [("distribute_damage", 2,
              "all_opp_followers_and_leader", None, None, None, None)])
        for t in ("分配2點傷害給敵方從者全體",
                  "對敵方從者全體分配2點傷害"):
            self.assertEqual(dmg(t)[0], [("distribute_damage", 2,
                             "all_opp_followers",
                             None, None, None, None)], t)
        self.assertEqual(
            dmg("分配等同於自己手牌張數的傷害給敵方全體從者")[0],
            [("distribute_damage", 1, "all_opp_followers",
              None, None, None, "my_hand_count")])

    def test_eq_damage_random_multi_side_prefix(self):
        self.assertEqual(
            dmg("給予敵方的1個從者等同於自己手牌張數的傷害")[0],
            [("dmg_follower", 1, "chosen_opp_follower",
              None, None, None, "my_hand_count")])
        self.assertEqual(
            dmg("給予2個敵方從者各等同於自己手牌張數的傷害")[0],
            [("dmg_follower", 1, "chosen_opp_follower",
              2, None, None, "my_hand_count")])
        self.assertEqual(
            dmg("給予隨機1個敵方從者等同於自己手牌張數的傷害")[0],
            [("dmg_follower", 1, "random_opp_follower",
              None, None, None, "my_hand_count")])


if __name__ == "__main__":
    unittest.main()
