# -*- coding: utf-8 -*-
"""線A27 compile 條件三輪：敵我超進化、比較、護符計數、
未滿/至少/恰好、牌組/回合/PP、手牌類型敵我、其他從者計數。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
from compile_effects_llm import (  # noqa
    _segment_condition, compile_with_local_heuristic)
from module_2_simulator import SVHeadlessEnv  # noqa


class TestA27(unittest.TestCase):
    def test_super_evolve_side(self):
        cases = {
            "若敵方已超進化，則抽1張牌":
                ("threshold", 1, "opp_super_evolved_state", ">="),
            "若敵方未超進化，則抽1張牌":
                ("threshold", 0, "opp_super_evolved_state", "=="),
            "若自己未超進化，則抽1張牌":
                ("threshold", 0, "my_super_evolved_state", "=="),
            "若敵方場上有超進化從者，則抽1張牌":
                ("threshold", 1, "opp_super_evolved_on_board", ">="),
            "若自己已超進化，則抽1張牌":
                ("super_evolved_state", 0, "", ">="),
        }
        for text, exp in cases.items():
            self.assertEqual(_segment_condition(text), exp, text)
        r = compile_with_local_heuristic(
            "入場曲 若敵方已超進化，則抽1張牌")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(r["branches"][0]["condition_metric"],
                         "opp_super_evolved_state")
        # 雙條件仍抑制，不靜默丟第二條件
        r = compile_with_local_heuristic(
            "入場曲 若敵方已超進化且手牌恰好3張，則抽1張牌")
        self.assertTrue(r["needs_llm"])
        self.assertEqual(r["branches"][0]["condition_type"],
                         "unsupported")

    def test_compare_and_amulet_count(self):
        cases = {
            "若自己的生命值比敵方高，則抽1張牌":
                ("threshold", 0, "hp_lead", ">"),
            "若自己的生命值比敵方低，則抽1張牌":
                ("threshold", 0, "hp_lead", "<"),
            "若手牌比敵方多，則抽1張牌":
                ("threshold", 0, "hand_lead", ">"),
            "若自己的從者比敵方少，則抽1張牌":
                ("threshold", 0, "board_lead", "<"),
            "若自己場上有2個以上護符，則抽1張牌":
                ("threshold", 2, "my_amulet_count", ">="),
            "若敵方場上有2個以上護符，則抽1張牌":
                ("threshold", 2, "opp_amulet_count", ">="),
            "若敵方護符2個以下，則抽1張牌":
                ("threshold", 2, "opp_amulet_count", "<="),
            "若場上有其他護符，則抽1張牌":
                ("threshold", 1, "my_other_amulet_count", ">="),
        }
        for text, exp in cases.items():
            self.assertEqual(_segment_condition(text), exp, text)

    def test_unfilled_atleast_exact(self):
        cases = {
            "若手牌恰好為3張，則抽1張牌":
                ("threshold", 3, "my_hand", "=="),
            "若敵方手牌未滿3張，則抽1張牌":
                ("threshold", 2, "opp_hand", "<="),
            "若自己的從者未滿3個，則抽1張牌":
                ("threshold", 2, "my_board", "<="),
            "若敵方從者至少3個，則抽1張牌":
                ("threshold", 3, "opp_board", ">="),
            "若墓地至少5張，則抽1張牌":
                ("threshold", 5, "my_graveyard", ">="),
            "若敵方墓地未滿5張，則抽1張牌":
                ("threshold", 4, "opp_graveyard", "<="),
            "若自己的生命值至少10，則抽1張牌":
                ("threshold", 10, "my_hp", ">="),
            "若自己的其他從者2個以上，則抽1張牌":
                ("threshold", 2, "my_other_board", ">="),
        }
        for text, exp in cases.items():
            self.assertEqual(_segment_condition(text), exp, text)

    def test_deck_turn_pp_hand_type(self):
        cases = {
            "若牌組為10張以上，則抽1張牌":
                ("threshold", 10, "my_deck", ">="),
            "若敵方牌組沒有卡片，則抽1張牌":
                ("threshold", 0, "opp_deck", "=="),
            "若回合數為7以上，則抽1張牌":
                ("threshold", 7, "turn", ">="),
            "若目前PP為3以上，則抽1張牌":
                ("threshold", 3, "cur_pp", ">="),
            "若敵方手牌中有從者，則抽1張牌":
                ("threshold", 1, "opp_hand_follower", ">="),
            "若手牌中有護符，則抽1張牌":
                ("threshold", 1, "my_hand_amulet_count", ">="),
            "若手牌中有中立卡片，則抽1張牌":
                ("threshold", 1, "my_hand_neutral_count", ">="),
        }
        for text, exp in cases.items():
            self.assertEqual(_segment_condition(text), exp, text)

    def test_sim_metrics(self):
        env = SVHeadlessEnv()
        env.has_super_evolved = [False, True]
        self.assertEqual(env._metric("opp_super_evolved_state", 0), 1)
        self.assertEqual(env._metric("my_super_evolved_state", 0), 0)
        env.hands = [[{"name": "a"}], [{"name": "b"}, {"name": "c"}]]
        self.assertEqual(env._metric("hand_lead", 0), -1)
        env.cur_pp = [3, 0]
        self.assertEqual(env._metric("cur_pp", 0), 3)
        env.hands[1] = [{"name": "f", "type": "follower"},
                        {"name": "s", "type": "spell"}]
        self.assertEqual(env._metric("opp_hand_follower", 0), 1)
        self.assertEqual(env._metric("opp_hand_spell", 0), 1)
        card = {"name": "self"}
        env.amulet_entities = [[{"card": card},
                                {"card": {"name": "other"}}], []]
        self.assertEqual(
            env._metric("my_other_amulet_count", 0, card=card), 1)


if __name__ == "__main__":
    unittest.main()
