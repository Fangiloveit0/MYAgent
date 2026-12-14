# -*- coding: utf-8 -*-
"""線G22 compile召喚二輪：敵方陣營/具名語序/並列/拉怪來源。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa


def acts(t, kind="summon_follower"):
    return [a for b in C(t)["branches"] for a in b["actions"]
            if a["action_type"] == kind]


class TestG22(unittest.TestCase):
    def test_enemy_side_prefix_variants(self):
        for t in ("入場曲 在敵方的戰場上召喚1個2/2的妖精。",
                  "入場曲 讓敵方在戰場上召喚1個2/2的妖精。"):
            a = acts(t)
            self.assertEqual(len(a), 1, t)
            self.assertEqual(a[0].get("side"), "opp", t)

    def test_named_word_order_and_side(self):
        for t, side in (("入場曲 召喚「妖精」1個。", None),
                        ("入場曲 將「妖精」召喚到戰場上。", None),
                        ("入場曲 召喚1張「妖精」。", None),
                        ("入場曲 將1個「妖精」召喚到敵方戰場上。", "opp"),
                        ("入場曲 召喚1個「妖精」到敵方場上。", "opp")):
            a = acts(t)
            self.assertEqual(len(a), 1, t)
            self.assertEqual(a[0]["token_name"], "妖精", t)
            self.assertEqual(a[0].get("side"), side, t)

    def test_named_and_stat_mix_not_duplicated_or_lost(self):
        for t in ("入場曲 召喚1個「妖精」與1個2/2的巨像。",
                  "入場曲 召喚1個2/2的巨像與1個「妖精」。"):
            a = acts(t)
            self.assertEqual(sorted(x["token_name"] for x in a),
                             sorted(["巨像", "妖精"]), t)

    def test_second_summon_side_and_clean_name(self):
        a = acts("入場曲 召喚1個2/2的妖精與1個3/3的巨像到敵方戰場上。")
        self.assertEqual([(x["token_name"], x.get("side")) for x in a],
                         [("妖精", None), ("巨像", "opp")])

    def test_hand_pull_jiang_form(self):
        a = acts("入場曲 將手牌中的1個從者召喚到戰場上。",
                 "summon_from_deck")
        self.assertEqual(len(a), 1)
        self.assertEqual(a[0].get("source"), "hand")

    def test_enemy_deck_pull_not_own_deck(self):
        a = acts("入場曲 從敵方牌組中隨機召喚1個從者到自己的戰場上。",
                 "summon_from_deck")
        self.assertEqual(a[0].get("side"), "opp")
        # 去向不明：抑制 + needs_llm，不誤拉自己牌組
        r = C("入場曲 從敵方牌組中隨機召喚1個從者。")
        self.assertTrue(r["needs_llm"])
        self.assertEqual(acts("入場曲 從敵方牌組中隨機召喚1個從者。",
                              "summon_from_deck"), [])

    def test_sim_enemy_deck_pull(self):
        env = SVHeadlessEnv([], [], seed=22)
        env.hands = [[], []]; env.boards = [[], []]
        env.decks = [[{"name": "我方怪", "type": "follower",
                       "cost": 1, "atk": 1, "hp": 1, "keywords": []}],
                     [{"name": "敵方怪", "type": "follower",
                       "cost": 2, "atk": 2, "hp": 2, "keywords": []}]]
        env.active = 0; env.cur_pp = [10, 10]
        env.max_pp = [10, 10]; env.turn = 5
        src = {"name": "法術", "type": "spell", "cost": 3,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "actions": [{
                       "action_type": "summon_from_deck", "value": 1,
                       "source": "deck", "side": "opp",
                       "filter_type": "follower"}]}],
                   "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual([f.name for f in env.boards[0]], ["敵方怪"])
        self.assertEqual(len(env.decks[0]), 1)
        self.assertEqual(len(env.decks[1]), 0)


if __name__ == "__main__":
    unittest.main()
