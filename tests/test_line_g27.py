# -*- coding: utf-8 -*-
"""線G27 compile傷害句式四輪。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import _extract_actions  # noqa


def dmg(text):
    acts, nl = _extract_actions(text)
    return sorted((a["action_type"], a.get("value"), a.get("target"),
                   a.get("target_count"), a.get("filter_cost_max"),
                   a.get("filter_keyword")) for a in acts), nl


class TestG27(unittest.TestCase):
    def test_opp_other_all_not_own(self):
        for t in ("給予敵方其他全體從者2點傷害",
                  "給予其他敵方全體從者2點傷害"):
            self.assertEqual(dmg(t), ([("dmg_all_opp", 2,
                                         "all_opp_followers",
                                         None, None, None)], False), t)
        self.assertEqual(dmg("給予其他全體從者2點傷害")[0],
                         [("dmg_follower", 2, "all_other_followers",
                           None, None, None)])

    def test_self_parallel_leader(self):
        exp = [("dmg_face", 2, "opp_leader", None, None, None),
               ("dmg_follower", 2, "self", None, None, None)]
        self.assertEqual(dmg("給予自身與敵方主戰者各2點傷害")[0], exp)
        self.assertEqual(dmg("給予敵方主戰者與自身各2點傷害")[0], exp)
        self.assertEqual(dmg("給予自身與雙方主戰者各2點傷害")[0],
                         [("dmg_face", 2, "both_leaders", None, None, None),
                          ("dmg_follower", 2, "self", None, None, None)])

    def test_distribute_bare_leader_and_own_unsupported(self):
        for t in ("分配2點傷害給敵方全體從者與主戰者",
                  "給予敵方全體從者與主戰者分配2點傷害"):
            self.assertEqual(dmg(t), ([("distribute_damage", 2,
                                         "all_opp_followers_and_leader",
                                         None, None, None)], False), t)
        # AH254：自方分配已建模；裸全體仍歧義 needs_llm
        for t in ("分配2點傷害給自己的全體從者",
                  "對自己的全體從者分配2點傷害"):
            self.assertEqual(dmg(t), ([("distribute_damage", 2,
                                         "all_my_followers",
                                         None, None, None)], False), t)
        self.assertEqual(dmg("對全體從者分配2點傷害"), ([], True))
        acts, nl = dmg("對全體從者分配2點傷害，抽1張牌")
        self.assertTrue(nl)
        self.assertEqual([a[0] for a in acts], ["draw"])

    def test_repeated_damage_not_dropped(self):
        self.assertEqual(
            dmg("給予2個敵方從者各2點傷害，給予2個敵方從者各3點傷害")[0],
            [("dmg_follower", 2, "chosen_opp_follower", 2, None, None),
             ("dmg_follower", 3, "chosen_opp_follower", 2, None, None)])
        self.assertEqual(
            dmg("隨機給予2個敵方從者各2點傷害，"
                "隨機給予2個自己的從者各3點傷害")[0],
            [("dmg_follower", 2, "random_opp_follower", 2, None, None),
             ("dmg_follower", 3, "random_my_follower", 2, None, None)])
        self.assertEqual(
            dmg("給予自己的主戰者2點傷害，給予自己的主戰者3點傷害")[0],
            [("dmg_face", 2, "my_leader", None, None, None),
             ("dmg_face", 3, "my_leader", None, None, None)])
        self.assertEqual(
            dmg("給予敵方全體從者2點傷害，給予敵方全體從者3點傷害")[0],
            [("dmg_all_opp", 2, "all_opp_followers", None, None, None),
             ("dmg_all_opp", 3, "all_opp_followers", None, None, None)])

    def test_filter_before_all_and_multi(self):
        self.assertEqual(dmg("給予費用為3以下的全體從者2點傷害")[0],
                         [("dmg_follower", 2, "all_followers",
                           None, 3, None)])
        self.assertEqual(dmg("給予費用為3以下的自己的全體從者2點傷害")[0],
                         [("dmg_follower", 2, "all_my_followers",
                           None, 3, None)])
        self.assertEqual(dmg("給予具有【守護】的敵方全體從者2點傷害")[0],
                         [("dmg_all_opp", 2, "all_opp_followers",
                           None, None, "ward")])
        self.assertEqual(dmg("給予2個費用為3以下的敵方從者各2點傷害")[0],
                         [("dmg_follower", 2, "chosen_opp_follower",
                           2, 3, None)])
        self.assertEqual(dmg("給予2個敵方具有【守護】的從者各2點傷害")[0],
                         [("dmg_follower", 2, "chosen_opp_follower",
                           2, None, "ward")])
        self.assertEqual(
            dmg("隨機給予2個費用為3以下的敵方從者各2點傷害")[0],
            [("dmg_follower", 2, "random_opp_follower", 2, 3, None)])
        self.assertEqual(dmg("隨機2個具有【守護】的敵方從者各2點傷害")[0],
                         [("dmg_follower", 2, "random_opp_follower",
                           2, None, "ward")])


if __name__ == "__main__":
    unittest.main()
