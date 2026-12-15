# -*- coding: utf-8 -*-
"""線C30 compile 條件六輪：雙方/任一方誤讀自己、領先量遺失、
低於/高於/不低於/不高於/正好/達到/或以上、牌組/紋章/土之印/
回合/PP/進化點比較、存在語序、為空/已滿/沒有進化點、裸等值、
本回合抽牌張數、超進化點誤歸超進化狀態。"""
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


class TestC30(unittest.TestCase):
    def test_both_sides_not_misread_as_self(self):
        for text in ("若雙方生命值為10以下，則抽1張牌",
                     "若雙方手牌為3張以上，則抽1張牌",
                     "若雙方場上沒有從者，則抽1張牌",
                     "若每位玩家手牌為3張以上，則抽1張牌",
                     "若任一玩家生命值為10以下，則抽1張牌",
                     "雙方手牌為3張以上時，抽1張牌"):
            self.assertEqual(_segment_condition(text)[0],
                             "unsupported", text)
        r = compile_with_local_heuristic(
            "入場曲 若雙方手牌為3張以上，則抽1張牌")
        self.assertTrue(r["needs_llm"])
        self.assertEqual(r["branches"][0]["condition_type"],
                         "unsupported")
        # 動作的雙方不受影響
        r = compile_with_local_heuristic(
            "入場曲 若自己的生命值為10以下，雙方各抽1張牌")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(r["branches"][0]["condition_metric"],
                         "my_hp")
        r = compile_with_local_heuristic("入場曲 雙方各抽1張牌")
        self.assertFalse(r["needs_llm"])

    def test_comparators_and_extended_metrics(self):
        cases = {
            "若自己的生命值低於10，則抽1張牌":
                ("threshold", 10, "my_hp", "<"),
            "若敵方生命值高於10，則抽1張牌":
                ("threshold", 10, "opp_hp", ">"),
            "若自己的手牌不低於5張，則抽1張牌":
                ("threshold", 5, "my_hand", ">="),
            "若敵方從者不高於2個，則抽1張牌":
                ("threshold", 2, "opp_board", "<="),
            "若自己的生命值為10點以下，則抽1張牌":
                ("threshold", 10, "my_hp", "<="),
            "若自己的手牌為5張或以上，則抽1張牌":
                ("threshold", 5, "my_hand", ">="),
            "若敵方從者有2個或以上，則抽1張牌":
                ("threshold", 2, "opp_board", ">="),
            "若自己的生命值正好為10，則抽1張牌":
                ("threshold", 10, "my_hp", "=="),
            "若連擊達到3，則抽1張牌":
                ("threshold", 3, "combo_count", ">="),
            "若自己的墓地達到5張，則抽1張牌":
                ("threshold", 5, "my_graveyard", ">="),
            "若自己的牌組超過10張，則抽1張牌":
                ("threshold", 10, "my_deck", ">"),
            "若敵方牌組不超過5張，則抽1張牌":
                ("threshold", 5, "opp_deck", "<="),
            "若自己的紋章超過1個，則抽1張牌":
                ("threshold", 1, "my_emblem_count", ">"),
            "若自己的土之印超過2個，則抽1張牌":
                ("threshold", 2, "earth_sigils", ">"),
            "若敵方土之印至少2個，則抽1張牌":
                ("threshold", 2, "opp_earth_sigils", ">="),
            "若回合數超過5，則抽1張牌":
                ("threshold", 5, "turn", ">"),
            "若敵方PP最大值超過7，則抽1張牌":
                ("threshold", 7, "opp_max_pp", ">"),
            "若PP最大值超過7，則抽1張牌":
                ("threshold", 7, "max_pp", ">"),
            "若敵方目前PP超過3，則抽1張牌":
                ("threshold", 3, "opp_cur_pp", ">"),
            "若目前PP超過3，則抽1張牌":
                ("threshold", 3, "cur_pp", ">"),
            "若敵方超進化點至少1點，則抽1張牌":
                ("threshold", 1, "opp_sep", ">="),
            "若超進化點不超過1點，則抽1張牌":
                ("threshold", 1, "my_sep", "<="),
            "若敵方進化點至少1點，則抽1張牌":
                ("threshold", 1, "opp_ep", ">="),
            "若進化點超過1點，則抽1張牌":
                ("threshold", 1, "my_ep", ">"),
            "若手牌中有2張以上的法術，則抽1張牌":
                ("threshold", 2, "my_hand_spell", ">="),
            "若本回合已抽2張以上卡片，則抽1張牌":
                ("threshold", 2, "drawn_this_turn", ">="),
        }
        for text, exp in cases.items():
            self.assertEqual(_segment_condition(text), exp, text)

    def test_lead_amount_and_variants(self):
        cases = {
            "若自己的生命值比敵方高5點以上，則抽1張牌":
                ("threshold", 5, "hp_lead", ">="),
            "若自己的生命值比敵方低5點以上，則抽1張牌":
                ("threshold", -5, "hp_lead", "<="),
            "若敵方生命值比自己高5點以上，則抽1張牌":
                ("threshold", -5, "hp_lead", "<="),
            "若自己的手牌比敵方多2張以上，則抽1張牌":
                ("threshold", 2, "hand_lead", ">="),
            "若自己的從者比敵方少2個以上，則抽1張牌":
                ("threshold", -2, "board_lead", "<="),
            "若敵方的從者比自己的從者多，則抽1張牌":
                ("threshold", 0, "board_lead", "<"),
            "若自己的從者比敵方的從者多，則抽1張牌":
                ("threshold", 0, "board_lead", ">"),
            "若自己的生命值比敵方高，則抽1張牌":
                ("threshold", 0, "hp_lead", ">"),
        }
        for text, exp in cases.items():
            self.assertEqual(_segment_condition(text), exp, text)
        # 高出N（無以上）含意不明，不臆測
        self.assertEqual(_segment_condition(
            "若自己的生命值比敵方高出5，則抽1張牌")[0], "none")

    def test_existence_empty_full_equality_dual_sim(self):
        cases = {
            "若至少有3個敵方從者，則抽1張牌":
                ("threshold", 3, "opp_board", ">="),
            "若至少有3個自己的從者，則抽1張牌":
                ("threshold", 3, "my_board", ">="),
            "若沒有敵方從者，則抽1張牌":
                ("threshold", 0, "opp_board", "=="),
            "若場上有敵方從者，則抽1張牌":
                ("threshold", 1, "opp_board", ">="),
            "若場上有自己的從者，則抽1張牌":
                ("threshold", 1, "my_board", ">="),
            "若自己沒有從者，則抽1張牌":
                ("threshold", 0, "my_board", "=="),
            "若敵方沒有護符，則抽1張牌":
                ("threshold", 0, "opp_amulet_count", "=="),
            "若自己的墓地為空，則抽1張牌":
                ("threshold", 0, "my_graveyard", "=="),
            "若敵方牌組為空，則抽1張牌":
                ("threshold", 0, "opp_deck", "=="),
            "若自己的手牌已滿，則抽1張牌":
                ("threshold", 9, "my_hand", ">="),
            "若敵方場上已滿，則抽1張牌":
                ("threshold", 5, "opp_board_slots", ">="),
            "若沒有進化點，則抽1張牌":
                ("threshold", 0, "my_ep", "=="),
            "若敵方沒有超進化點，則抽1張牌":
                ("threshold", 0, "opp_sep", "=="),
            "若自己沒有超進化點，則抽1張牌":
                ("threshold", 0, "my_sep", "=="),
            "若目前PP為0，則抽1張牌":
                ("threshold", 0, "cur_pp", "=="),
            "若自己的護符為2個時，則抽1張牌":
                ("threshold", 2, "my_amulet_count", "=="),
            "若敵方墓地為5張時，則抽1張牌":
                ("threshold", 5, "opp_graveyard", "=="),
            "若證據為3時，則抽1張牌":
                ("threshold", 3, "evidence_count", "=="),
            "若連擊為3時，則抽1張牌":
                ("threshold", 3, "combo_count", "=="),
            "若信仰值為5時，則抽1張牌":
                ("threshold", 5, "faith_count", "=="),
        }
        for text, exp in cases.items():
            self.assertEqual(_segment_condition(text), exp, text)
        # 超進化狀態不受超進化點守衛影響
        self.assertEqual(_segment_condition(
            "若敵方未超進化，則抽1張牌"),
            ("threshold", 0, "opp_super_evolved_state", "=="))
        self.assertTrue(_has_multiple_conditions(
            "若自己的生命值超過10且敵方從者低於2個，則抽1張牌"))
        self.assertTrue(_has_multiple_conditions(
            "若自己的生命值比敵方高5點以上且敵方手牌為3張以上"
            "，則抽1張牌"))
        # 未猜：自己已進化歷史（耗點/效果進化含否不明）、
        # 先攻/後攻、自己回合、裸PP為0（最大值/目前不明）
        for text in ("若自己已經進化，則抽1張牌",
                     "若自己為先攻，則抽1張牌",
                     "若現在是自己的回合，則抽1張牌",
                     "若自己的PP為0，則抽1張牌"):
            self.assertEqual(_segment_condition(text)[0], "none",
                             text)
        # sim 實跑：領先量負門檻與本回合抽牌
        env = SVHeadlessEnv()
        env.hp = [10, 16]
        br = {"condition_type": "threshold",
              "condition_threshold": -5,
              "condition_metric": "hp_lead",
              "condition_op": "<="}
        self.assertTrue(env._condition_met(br, 0, {}))
        env.hp = [12, 16]
        self.assertFalse(env._condition_met(br, 0, {}))
        env.drawn_this_turn = [2, 0]
        self.assertEqual(env._metric("drawn_this_turn", 0), 2)


if __name__ == "__main__":
    unittest.main()
