# -*- coding: utf-8 -*-
"""線C4：抽牌/燒牌/手牌上限/牌庫耗盡。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _env(hand=0, deck=10, opp_deck=10):
    env = SVHeadlessEnv([], [], seed=4)
    env.hands = [[{"name": f"h{i}", "type": "spell", "cost": 1}
                  for i in range(hand)], []]
    env.decks = [[{"name": f"d{i}", "type": "spell", "cost": 1}
                  for i in range(deck)],
                 [{"name": f"o{i}", "type": "spell", "cost": 1}
                  for i in range(opp_deck)]]
    env.boards = [[], []]; env.active = 0; env.turn = 5
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]
    return env


def _src(actions):
    return {"name": "來源", "type": "spell", "cost": 1,
            "effects_v2": {"branches": [{
                "trigger": "fanfare", "condition_type": "none",
                "actions": actions}], "keywords": [],
                "target_mode": "none"}}


class TestDrawBurnDeckOut(unittest.TestCase):
    def test_burn_to_burn_zone_not_counted(self):
        env = _env(hand=9, deck=5)
        drawn = env._draw_cards(0, 3)
        self.assertEqual(drawn, [])
        self.assertEqual(len(env.burned_cards[0]), 3)
        self.assertEqual(len(env.decks[0]), 2)
        # 線AB254：燒3張計入本回合抽牌（貪婪）
        self.assertEqual(env.drawn_this_turn[0], 3)
        self.assertEqual(env.graveyard[0], 0)

    def test_deck_out_stops_resolution(self):
        env = _env(deck=0)
        env.execute_compiled_branches(_src([
            {"action_type": "draw", "value": 2,
             "target": "both_players"},
            {"action_type": "dmg_face", "value": 5,
             "target": "opp_leader"}]),
            trigger="fanfare", owner=0)
        self.assertEqual(env.hp, [0, 20])
        self.assertEqual(env.hands[1], [])

    def test_deck_out_mid_draw_partial(self):
        env = _env(deck=2)
        drawn = env._draw_cards(0, 5)
        self.assertEqual(len(drawn), 2)
        self.assertEqual(env.hp[0], 0)
        self.assertEqual(env._first_lethal, 0)

    def test_draw_until_hand_limit(self):
        env = _env(hand=7)
        env.execute_compiled_branches(_src([
            {"action_type": "draw_until", "value": 9}]),
            trigger="fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 9)
        self.assertEqual(env.burned_cards[0], [])


if __name__ == "__main__":
    unittest.main()
