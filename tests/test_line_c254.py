# -*- coding: utf-8 -*-
"""線C254：生成從者未知身材補表＋聽取遺言法術身分。

凍劍冰晶‧伊芙 3費3/3疾馳守護、改良型‧懸絲人偶
1費3/3突進（敵回合結束自破）、鐵甲騎士 1費2/2、
聽取遺言 1費法術（召喚神域的物證+加1張入手）。
此前 _generated_card 一律落入 1費1/1 從者佔位。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa
from token_stats import lookup_token  # noqa


def _env():
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [[], []]; env.boards = [[], []]; env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]
    return env


class TestC254(unittest.TestCase):
    def test_token_stats(self):
        eve = lookup_token("凍劍冰晶‧伊芙")
        self.assertEqual((eve["cost"], eve["atk"], eve["hp"]), (3, 3, 3))
        self.assertEqual(set(eve["keywords"]), {"storm", "ward"})
        puppet = lookup_token("改良型‧懸絲人偶")
        self.assertEqual(
            (puppet["cost"], puppet["atk"], puppet["hp"]), (1, 3, 3))
        self.assertEqual(puppet["keywords"], ["rush"])
        knight = lookup_token("鐵甲騎士")
        self.assertEqual(
            (knight["cost"], knight["atk"], knight["hp"]), (1, 2, 2))

    def test_generated_followers_not_placeholder(self):
        env = _env()
        for name, cost, atk, hp in (
                ("凍劍冰晶‧伊芙", 3, 3, 3),
                ("改良型‧懸絲人偶", 1, 3, 3),
                ("鐵甲騎士", 1, 2, 2)):
            card = env._generated_card({"token_name": name, "value": 1})
            self.assertEqual(card["type"], "follower", name)
            self.assertEqual(
                (card["cost"], card["atk"], card["hp"]),
                (cost, atk, hp), name)

    def test_puppet_carries_self_destroy_branch(self):
        env = _env()
        card = env._generated_card(
            {"token_name": "改良型‧懸絲人偶", "value": 1})
        branches = card["effects_v2"]["branches"]
        self.assertEqual(len(branches), 1)
        self.assertEqual(branches[0]["trigger"], "opp_end_of_turn")

    def test_listening_is_spell_not_follower(self):
        env = _env()
        card = env._generated_card({"token_name": "聽取遺言", "value": 1})
        self.assertEqual(card["type"], "spell")
        self.assertEqual((card["cost"], card["atk"], card["hp"]), (1, 0, 0))
        self.assertTrue(card["effects_v2"]["branches"])
        # 打出：不進場，場上出現神域的物證護符、手牌多1張物證
        env.hands[0] = [card]
        self.assertTrue(env.step(0))
        self.assertEqual(env.boards[0], [])
        self.assertEqual(
            [e["card"]["name"] for e in env.amulet_entities[0]],
            ["神域的物證"])
        self.assertEqual(
            [c["name"] for c in env.hands[0]], ["神域的物證"])


if __name__ == "__main__":
    unittest.main()
