# -*- coding: utf-8 -*-
"""線AB254：抽牌/燃燒/手牌上限。

官方：手牌上限9，超過上限抽到的卡被破壞（燒牌區，
Step196 定版不進墓地/不計影子）；牌庫0時抽牌敗北。
貪婪定義含滿手破壞的抽牌，故燒牌計入 drawn_this_turn。
生成/複製溢出直接消失，不燒牌、不計抽牌。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _card(name):
    return {"id": name, "name": name, "type": "follower", "cost": 1,
            "atk": 1, "hp": 1, "keywords": [],
            "effects_v2": {"branches": []}}


def _env():
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [[], []]; env.decks = [[], []]; env.boards = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.drawn_this_turn = [0, 0]
    return env


class TestBurnCountsAsDrawn(unittest.TestCase):
    def test_full_hand_burn_counts_avarice(self):
        env = _env()
        env.hands[0] = [_card(f"手{i}") for i in range(9)]
        env.decks[0] = [_card("燒1"), _card("燒2")]
        self.assertEqual(env._draw_cards(0, 2), [])
        self.assertEqual(len(env.burned_cards[0]), 2)
        self.assertEqual(env.drawn_this_turn[0], 2)
        self.assertEqual(env.graveyard[0], 0)
        # 貪婪成立（本回合抽2，含燒牌）
        src = _card("貪婪卡")
        src["effects_v2"] = {"branches": [{
            "trigger": "fanfare", "condition_type": "avarice",
            "condition_threshold": 2,
            "actions": [{"action_type": "heal",
                         "target": "my_leader", "value": 2}]}]}
        env.hp[0] = 10
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(env.hp[0], 12)

    def test_deck_out_loses(self):
        env = _env()
        env.decks[0] = [_card("末張")]
        drawn = env._draw_cards(0, 2)
        self.assertEqual([c["name"] for c in drawn], ["末張"])
        self.assertEqual(env.hp[0], 0)
        self.assertEqual(env._deck_out, 0)

    def test_generation_overflow_vanishes_not_burn(self):
        env = _env()
        env.hands[0] = [_card(f"手{i}") for i in range(8)]
        src = _card("生成源")
        src["effects_v2"] = {"branches": [{
            "trigger": "fanfare", "condition_type": "none",
            "actions": [{"action_type": "add_to_hand",
                         "token_name": "妖精", "value": 3}]}]}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 9)
        self.assertEqual(env.burned_cards[0], [])
        self.assertEqual(env.drawn_this_turn[0], 0)


if __name__ == "__main__":
    unittest.main()
