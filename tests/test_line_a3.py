# -*- coding: utf-8 -*-
"""線A3：奧義/解放奧義計數=回合數+在手期間進化次數。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _env(turn, evo):
    env = SVHeadlessEnv([], [], seed=3)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = turn
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.evolve_count = [evo, 0]
    return env


def _sky_card():
    return {"name": "奧義卡", "type": "follower", "cost": 5,
            "atk": 5, "hp": 5, "keywords": [],
            "effects_v2": {"branches": [
                {"trigger": "fanfare",
                 "condition_type": "skybound",
                 "condition_threshold": 10,
                 "actions": [{"action_type": "dmg_face",
                              "value": 3, "target": "opp_leader"}]},
                {"trigger": "fanfare",
                 "condition_type": "skybound",
                 "condition_threshold": 15,
                 "actions": [{"action_type": "dmg_face",
                              "value": 5, "target": "opp_leader"}]}],
                "keywords": [], "target_mode": "none"}}


class TestSkybound(unittest.TestCase):
    def test_late_draw_gauge_is_turn_number(self):
        env = _env(9, 3)
        env.decks[0] = [_sky_card()]
        env._draw_cards(0, 1)
        card = env.hands[0][0]
        self.assertEqual(env._metric("skybound_count", 0, card), 9)
        env.turn = 10
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(env.hp[1], 17)  # 奧義10發動、解放15未達

    def test_evolves_in_hand_charge_super(self):
        env = _env(10, 0)
        env.decks[0] = [_sky_card()]
        env._draw_cards(0, 1)
        card = env.hands[0][0]
        env.evolve_count = [5, 0]  # 在手期間進化5次
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(env.hp[1], 12)  # 10+15兩段皆發

    def test_evolves_before_draw_not_counted(self):
        env = _env(10, 5)
        env.decks[0] = [_sky_card()]
        env._draw_cards(0, 1)
        card = env.hands[0][0]
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(env.hp[1], 17)  # 僅回合10，解放未達


if __name__ == "__main__":
    unittest.main()
