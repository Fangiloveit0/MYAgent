# -*- coding: utf-8 -*-
"""線C25 compile 條件四輪：敵方PP最大值/墓地卡片誤讀自己、
在N以下/以上、場上有N個以上從者、手牌張數、恰好為N、
復仇狀態、進化/中立從者在場、滿場。"""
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
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


class TestC25(unittest.TestCase):
    def test_opp_misread_fixed(self):
        cases = {
            "若敵方PP最大值為7以上，則抽1張牌":
                ("threshold", 7, "opp_max_pp", ">="),
            "若敵方PP最大值為7以下，則抽1張牌":
                ("threshold", 7, "opp_max_pp", "<="),
            "若敵方PP最大值未滿7，則抽1張牌":
                ("threshold", 6, "opp_max_pp", "<="),
            "若敵方墓地卡片為10張以上，則抽1張牌":
                ("threshold", 10, "opp_graveyard", ">="),
            "若自己的PP最大值為7以上，則抽1張牌":
                ("threshold", 7, "max_pp", ">="),
        }
        for text, exp in cases.items():
            self.assertEqual(_segment_condition(text), exp, text)

    def test_variants(self):
        cases = {
            "若自己的生命值在10以下，則抽1張牌":
                ("threshold", 10, "my_hp", "<="),
            "若敵方手牌在3張以下，則抽1張牌":
                ("threshold", 3, "opp_hand", "<="),
            "若自己的從者在3個以上，則抽1張牌":
                ("threshold", 3, "my_board", ">="),
            "若自己的場上有2個以上從者，則抽1張牌":
                ("threshold", 2, "my_board", ">="),
            "若敵方場上有3個以上的從者，則抽1張牌":
                ("threshold", 3, "opp_board", ">="),
            "若自己的手牌張數為5張以上，則抽1張牌":
                ("threshold", 5, "my_hand", ">="),
            "若敵方手牌張數為5張以下，則抽1張牌":
                ("threshold", 5, "opp_hand", "<="),
            "若自己的手牌為9張，則抽1張牌":
                ("threshold", 9, "my_hand", "=="),
            "若敵方從者為0個，則抽1張牌":
                ("threshold", 0, "opp_board", "=="),
            "若自己處於復仇狀態，則抽1張牌":
                ("threshold", 10, "my_hp", "<="),
            "若敵方處於復仇狀態，則抽1張牌":
                ("threshold", 10, "opp_hp", "<="),
            "若自己的場上有進化從者，則抽1張牌":
                ("threshold", 1, "my_evolved_board_count", ">="),
            "若敵方場上有2個以上中立從者，則抽1張牌":
                ("threshold", 2, "opp_neutral_board_count", ">="),
            "若自己的場上滿場，則抽1張牌":
                ("threshold", 5, "my_board_slots", ">="),
            "若敵方場上滿場，則抽1張牌":
                ("threshold", 5, "opp_board_slots", ">="),
        }
        for text, exp in cases.items():
            self.assertEqual(_segment_condition(text), exp, text)
        r = compile_with_local_heuristic(
            "入場曲 若敵方PP最大值為7以上，則抽1張牌")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(r["branches"][0]["condition_metric"],
                         "opp_max_pp")

    def test_sim_metrics(self):
        env = SVHeadlessEnv()
        env.max_pp = [5, 8]
        self.assertEqual(env._metric("opp_max_pp", 0), 8)
        neutral = Follower({"name": "n", "type": 1, "cost": 1,
                            "atk": 1, "hp": 1, "class_id": 0})
        evolved = Follower({"name": "e", "type": 1, "cost": 2,
                            "atk": 2, "hp": 2, "class_id": 1})
        evolved.evolved = True
        env.boards = [[neutral], [evolved, neutral]]
        self.assertEqual(env._metric("my_neutral_board_count", 0), 1)
        self.assertEqual(env._metric("opp_neutral_board_count", 0), 1)
        self.assertEqual(
            env._metric("opp_evolved_board_count", 0), 1)
        env.amulet_entities = [[{"card": {"name": "a"}}] * 4, []]
        self.assertEqual(env._metric("my_board_slots", 0), 5)
        self.assertEqual(env._metric("opp_board_slots", 0), 2)
        for name in ("opp_max_pp", "opp_evolved_board_count",
                     "my_neutral_board_count",
                     "opp_neutral_board_count", "my_board_slots",
                     "opp_board_slots"):
            self.assertTrue(env._metric_known(name), name)


if __name__ == "__main__":
    unittest.main()
