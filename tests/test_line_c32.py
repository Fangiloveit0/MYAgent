# -*- coding: utf-8 -*-
"""線C32 compile傷害句式七輪。"""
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


class TestC32(unittest.TestCase):
    def test_cause_damage_to_word_order(self):
        # 造成N點傷害給X 原整段無解析且不標 needs_llm
        self.assertEqual(dmg("造成2點傷害給1個敵方從者"),
                         ([("dmg_follower", 2, "chosen_opp_follower",
                            None, ())], False))
        self.assertEqual(_target_mode_of("造成2點傷害給1個敵方從者"),
                         "opp_follower")
        self.assertEqual(dmg("造成2點傷害給敵方從者全體")[0],
                         [("dmg_all_opp", 2, "all_opp_followers",
                           None, ())])
        self.assertEqual(dmg("造成2點傷害給敵方主戰者")[0],
                         [("dmg_face", 2, "opp_leader", None, ())])
        self.assertEqual(dmg("造成2點傷害給隨機1個敵方從者")[0],
                         [("dmg_follower", 2, "random_opp_follower",
                           None, ())])
        self.assertEqual(_target_mode_of("造成2點傷害給1個自己的從者"),
                         "my_follower")

    def test_each_is_all_and_any_chosen(self):
        # 每個/每1個原無解析或誤作指定單體
        self.assertEqual(dmg("給予每個敵方從者2點傷害")[0],
                         [("dmg_all_opp", 2, "all_opp_followers",
                           None, ())])
        self.assertEqual(dmg("給予每1個敵方從者2點傷害")[0],
                         [("dmg_all_opp", 2, "all_opp_followers",
                           None, ())])
        self.assertEqual(dmg("給予每個自己的從者2點傷害")[0],
                         [("dmg_follower", 2, "all_my_followers",
                           None, ())])
        self.assertEqual(dmg("給予每個其他從者2點傷害")[0],
                         [("dmg_follower", 2, "all_other_followers",
                           None, ())])
        self.assertEqual(dmg("給予每個從者2點傷害")[0],
                         [("dmg_follower", 2, "all_followers", None, ())])
        # 任一/任意/任1個原無解析
        self.assertEqual(dmg("給予任一敵方從者2點傷害")[0],
                         [("dmg_follower", 2, "chosen_opp_follower",
                           None, ())])
        self.assertEqual(_target_mode_of("給予任一敵方從者2點傷害"),
                         "opp_follower")
        self.assertEqual(dmg("給予任一自己的從者2點傷害")[0],
                         [("dmg_follower", 2, "chosen_my_follower",
                           None, ())])
        self.assertEqual(dmg("給予任1個從者2點傷害")[0],
                         [("dmg_follower", 2, "chosen_any_follower",
                           None, ())])

    def test_zhang_unit_and_keyword_no_count(self):
        # 張單位原無解析
        self.assertEqual(dmg("給予1張敵方從者2點傷害")[0],
                         [("dmg_follower", 2, "chosen_opp_follower",
                           None, ())])
        self.assertEqual(_target_mode_of("給予1張敵方從者2點傷害"),
                         "opp_follower")
        self.assertEqual(dmg("給予2張敵方從者各2點傷害")[0],
                         [("dmg_follower", 2, "chosen_opp_follower",
                           2, ())])
        self.assertEqual(dmg("隨機給予2張敵方從者各2點傷害")[0],
                         [("dmg_follower", 2, "random_opp_follower",
                           2, ())])
        # 關鍵字限定無數量原無解析
        self.assertEqual(
            dmg("給予敵方具有【守護】的從者2點傷害")[0],
            [("dmg_follower", 2, "chosen_opp_follower", None,
              (("filter_keyword", "ward"),))])
        self.assertEqual(
            _target_mode_of("給予敵方具有【守護】的從者2點傷害"),
            "opp_follower")
        # 隨機+關鍵字原 chosen+random 雙計（雙倍傷害）
        self.assertEqual(
            dmg("隨機給予1個具有【守護】的敵方從者2點傷害")[0],
            [("dmg_follower", 2, "random_opp_follower", None,
              (("filter_keyword", "ward"),))])
        # 隨機+進化限定原誤歸指定
        self.assertEqual(
            dmg("隨機給予1個已進化的敵方從者2點傷害")[0],
            [("dmg_follower", 2, "random_opp_follower", None,
              (("filter_evolved", 1),))])

    def test_cost_or_lower_higher_and_distribute(self):
        # 費用N或更低/或更高原過濾遺失或整段無解析
        self.assertEqual(
            dmg("給予費用3或更低的1個敵方從者2點傷害")[0],
            [("dmg_follower", 2, "chosen_opp_follower", None,
              (("filter_cost_max", 3),))])
        self.assertEqual(
            dmg("給予1個費用3或更低的敵方從者2點傷害")[0],
            [("dmg_follower", 2, "chosen_opp_follower", None,
              (("filter_cost_max", 3),))])
        self.assertEqual(
            dmg("給予費用3或更高的1個敵方從者2點傷害")[0],
            [("dmg_follower", 2, "chosen_opp_follower", None,
              (("filter_cost_min", 3),))])
        # 分配變體原無解析
        self.assertEqual(dmg("分配3點傷害給敵方從者")[0],
                         [("distribute_damage", 3,
                           "all_opp_followers", None, ())])
        self.assertEqual(dmg("將3點傷害分配給敵方從者全體")[0],
                         [("distribute_damage", 3,
                           "all_opp_followers", None, ())])
        self.assertEqual(
            dmg("將3點傷害分配給敵方主戰者與敵方從者全體")[0],
            [("distribute_damage", 3,
              "all_opp_followers_and_leader", None, ())])
        # AH254：自方/雙方分配已建模
        self.assertEqual(dmg("分配3點傷害給自己的從者全體"),
                         ([("distribute_damage", 3,
                            "all_my_followers", None, ())], False))
        self.assertEqual(dmg("分配3點傷害給雙方從者全體"),
                         ([("distribute_damage", 3,
                            "all_followers", None, ())], False))

    def test_no_carrier_marks_needs_llm(self):
        # 無 sim 承載原靜默遺失，標 needs_llm 不臆測
        for t in ("給予1個敵方護符2點傷害",
                  "給予敵方護符全體2點傷害",
                  "給予1個敵方卡片2點傷害",
                  "給予攻擊力最高的敵方從者2點傷害",
                  "給予體力最低的敵方從者2點傷害",
                  "給予攻擊中的敵方從者2點傷害",
                  "給予本回合進場的敵方從者2點傷害",
                  "給予敵方2點傷害",
                  "給予自己2點傷害",
                  "給予敵方從者2點傷害",
                  "給予從者2點傷害",
                  "分配3點傷害給敵方主戰者"):
            self.assertEqual(dmg(t), ([], True), t)


if __name__ == "__main__":
    unittest.main()
