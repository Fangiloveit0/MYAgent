# -*- coding: utf-8 -*-
"""線C27 compile 條件五輪：對方/對手誤讀自己、我方從者、
敵方主戰者生命值、數量為、超過/不超過/不少於/至多/小於、
敵方目前PP誤讀自己、證據/連携計數、手牌類型計數、空場卡片。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
from compile_effects_llm import (  # noqa
    _segment_condition, _has_multiple_conditions,
    compile_with_local_heuristic)
from module_2_simulator import SVHeadlessEnv  # noqa


class TestC27(unittest.TestCase):
    def test_synonym_misread_fixed(self):
        cases = {
            "若對方生命值為10以下，則抽1張牌":
                ("threshold", 10, "opp_hp", "<="),
            "若對手手牌為3張以上，則抽1張牌":
                ("threshold", 3, "opp_hand", ">="),
            "若對方從者為2個以上，則抽1張牌":
                ("threshold", 2, "opp_board", ">="),
            "若對方墓地為5張以上，則抽1張牌":
                ("threshold", 5, "opp_graveyard", ">="),
            "若對方場上沒有從者，則抽1張牌":
                ("threshold", 0, "opp_board", "=="),
            "若對方處於復仇狀態，則抽1張牌":
                ("threshold", 10, "opp_hp", "<="),
            "若我方從者為3個以上，則抽1張牌":
                ("threshold", 3, "my_board", ">="),
            "若敵方主戰者生命值為10以下，則抽1張牌":
                ("threshold", 10, "opp_hp", "<="),
            "若敵方目前PP為3以下，則抽1張牌":
                ("threshold", 3, "opp_cur_pp", "<="),
        }
        for text, exp in cases.items():
            self.assertEqual(_segment_condition(text), exp, text)
        r = compile_with_local_heuristic(
            "入場曲 若對方生命值為10以下，則抽1張牌")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(r["branches"][0]["condition_metric"],
                         "opp_hp")

    def test_variants(self):
        cases = {
            "若自己的手牌數量為5張以上，則抽1張牌":
                ("threshold", 5, "my_hand", ">="),
            "若敵方從者數量為2個以下，則抽1張牌":
                ("threshold", 2, "opp_board", "<="),
            "若自己的生命值超過10，則抽1張牌":
                ("threshold", 10, "my_hp", ">"),
            "若敵方手牌不超過3張，則抽1張牌":
                ("threshold", 3, "opp_hand", "<="),
            "若自己的從者不少於3個，則抽1張牌":
                ("threshold", 3, "my_board", ">="),
            "若敵方從者至多2個，則抽1張牌":
                ("threshold", 2, "opp_board", "<="),
            "若自己的生命值小於10，則抽1張牌":
                ("threshold", 10, "my_hp", "<"),
            "若自己的PP最大值為7以下，則抽1張牌":
                ("threshold", 7, "max_pp", "<="),
            "若回合數為5，則抽1張牌":
                ("threshold", 5, "turn", "=="),
            "若目前回合為5以上，則抽1張牌":
                ("threshold", 5, "turn", ">="),
            "若自己的證據為3以上，則抽1張牌":
                ("threshold", 3, "evidence_count", ">="),
            "若自己的影子為5個以下，則抽1張牌":
                ("threshold", 5, "my_graveyard", "<="),
            "若敵方紋章未滿2個，則抽1張牌":
                ("threshold", 1, "opp_emblem_count", "<="),
            "若信仰值恰好為5，則抽1張牌":
                ("threshold", 5, "faith_count", "=="),
            "若連擊至少3，則抽1張牌":
                ("threshold", 3, "combo_count", ">="),
            "若連携數為5以上，則抽1張牌":
                ("threshold", 5, "rally_count", ">="),
            "若本回合連携為2以上，則抽1張牌":
                ("threshold", 2, "rally_this_turn", ">="),
            "若此從者尚未進化，則抽1張牌":
                ("threshold", 0, "self_evolved", "=="),
            "若手牌中有2張以上法術，則抽1張牌":
                ("threshold", 2, "my_hand_spell", ">="),
            "若敵方手牌中有2張以上法術，則抽1張牌":
                ("threshold", 2, "opp_hand_spell", ">="),
            "若自己的牌組為0張，則抽1張牌":
                ("threshold", 0, "my_deck", "=="),
            "若自己的場上沒有卡片，則抽1張牌":
                ("threshold", 0, "my_board_slots", "=="),
            "若敵方場上沒有卡片，則抽1張牌":
                ("threshold", 0, "opp_board_slots", "=="),
        }
        for text, exp in cases.items():
            self.assertEqual(_segment_condition(text), exp, text)

    def test_dual_and_sim(self):
        self.assertTrue(_has_multiple_conditions(
            "若對方生命值為10以下且自己的手牌為5張以上，則抽1張牌"))
        self.assertTrue(_has_multiple_conditions(
            "若自己的生命值超過10且敵方從者至多2個，則抽1張牌"))
        # 未猜：雙方合計、第N回合以後、裸PP（最大值/目前不明）
        for text in ("若場上從者合計為5個以上，則抽1張牌",
                     "若第5回合以後，則抽1張牌",
                     "若自己的PP為5以上，則抽1張牌"):
            self.assertEqual(_segment_condition(text)[0], "none",
                             text)
        env = SVHeadlessEnv()
        env.cur_pp = [2, 6]
        self.assertEqual(env._metric("opp_cur_pp", 0), 6)
        self.assertTrue(env._metric_known("opp_cur_pp"))


if __name__ == "__main__":
    unittest.main()
