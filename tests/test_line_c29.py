# -*- coding: utf-8 -*-
"""線C29 compile傷害句式六輪。"""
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
                   a.get("target_count"),
                   tuple(sorted((k, v) for k, v in a.items()
                                 if k.startswith("filter"))))
                  for a in acts), nl


class TestC29(unittest.TestCase):
    def test_both_all_and_random_other_multi(self):
        self.assertEqual(dmg("給予雙方從者全體2點傷害")[0],
                         [("dmg_follower", 2, "all_followers", None, ())])
        self.assertEqual(dmg("給予雙方其他從者全體2點傷害")[0],
                         [("dmg_follower", 2, "all_other_followers",
                           None, ())])
        for t in ("隨機給予其他2個從者各2點傷害",
                  "隨機2個其他從者各2點傷害"):
            self.assertEqual(dmg(t)[0],
                             [("dmg_follower", 2,
                               "random_other_any_follower", 2, ())], t)
        self.assertEqual(
            dmg("隨機給予其他2個自己的從者各2點傷害")[0],
            [("dmg_follower", 2, "random_other_my_follower", 2, ())])

    def test_cost_filter_before_count(self):
        self.assertEqual(
            dmg("給予費用3以下的1個敵方從者2點傷害")[0],
            [("dmg_follower", 2, "chosen_opp_follower", None,
              (("filter_cost_max", 3),))])
        self.assertEqual(
            _target_mode_of("給予費用3以下的1個敵方從者2點傷害"),
            "opp_follower")
        self.assertEqual(
            dmg("給予費用為3的1個自己的從者2點傷害")[0],
            [("dmg_follower", 2, "chosen_my_follower", None,
              (("filter_cost", 3),))])

    def test_evolved_class_trait_battlefield_chosen(self):
        self.assertEqual(
            dmg("給予1個已進化的敵方從者2點傷害")[0],
            [("dmg_follower", 2, "chosen_opp_follower", None,
              (("filter_evolved", 1),))])
        self.assertEqual(
            dmg("給予1個自己的未進化從者2點傷害")[0],
            [("dmg_follower", 2, "chosen_my_follower", None,
              (("filter_evolved", 0),))])
        self.assertEqual(
            _target_mode_of("給予1個已進化的敵方從者2點傷害"),
            "opp_follower")
        self.assertEqual(
            dmg("給予1個敵方精靈從者2點傷害")[0],
            [("dmg_follower", 2, "chosen_opp_follower", None,
              (("filter_class_id", 1),))])
        # 吸血鬼是特徵限定，不得誤作授予自身【吸血】
        self.assertEqual(
            dmg("給予1個吸血鬼從者2點傷害")[0],
            [("dmg_follower", 2, "chosen_any_follower", None,
              (("filter_trait", "吸血鬼"),))])
        self.assertEqual(
            dmg("給予敵方戰場上的1個從者2點傷害")[0],
            [("dmg_follower", 2, "chosen_opp_follower", None, ())])
        self.assertEqual(
            _target_mode_of("給予敵方戰場上的1個從者2點傷害"),
            "opp_follower")

    def test_evolved_all_and_stat_random(self):
        self.assertEqual(
            dmg("給予敵方全體已進化從者2點傷害")[0],
            [("dmg_all_opp", 2, "all_opp_followers", None,
              (("filter_evolved", 1),))])
        self.assertEqual(
            dmg("給予全體未進化從者2點傷害")[0],
            [("dmg_follower", 2, "all_followers", None,
              (("filter_evolved", 0),))])
        # 隨機不得誤歸指定；自己陣營身材過濾原無解析
        self.assertEqual(
            dmg("隨機給予攻擊力3以下的敵方從者2點傷害")[0],
            [("dmg_follower", 2, "random_opp_follower", None,
              (("filter_atk_max", 3),))])
        self.assertEqual(
            dmg("給予攻擊力3以下的自己的從者2點傷害")[0],
            [("dmg_follower", 2, "chosen_my_follower", None,
              (("filter_atk_max", 3),))])

    def test_choose_multi_and_random_leader_needs_llm(self):
        self.assertEqual(
            dmg("指定2個敵方從者，給予其各2點傷害")[0],
            [("dmg_follower", 2, "chosen_opp_follower", 2, ())])
        self.assertEqual(
            _target_mode_of("指定2個敵方從者，給予其各2點傷害"),
            "opp_follower")
        # 隨機從者或主戰者無承載 target：標 needs_llm 不靜默
        self.assertTrue(
            dmg("隨機給予1個敵方從者或敵方主戰者2點傷害")[1])


if __name__ == "__main__":
    unittest.main()
