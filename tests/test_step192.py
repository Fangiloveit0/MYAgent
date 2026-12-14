# -*- coding: utf-8 -*-
"""Step192/193：燒牌進獨立燒牌區（非墓地/已破壞區）。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _card(name, cost=2):
    return {"name": name, "type": "follower", "cost": cost,
            "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": [], "keywords": [],
                           "target_mode": "none"}}


class TestBurn(unittest.TestCase):
    def test_burn_to_burned_zone(self):
        env = SVHeadlessEnv([], [], seed=192)
        env.hands = [[_card(f"手{i}") for i in range(9)], []]
        env.decks = [[_card("被燒的從者")], []]
        env.boards = [[], []]
        env._draw_cards(0, 1)
        self.assertEqual(len(env.decks[0]), 0)
        self.assertEqual(env.graveyard[0], 0)
        self.assertEqual(env.graveyard_cards[0], [])
        self.assertEqual(env.destroyed_cards[0], [])
        self.assertEqual(env.destroyed_followers[0], [])
        self.assertEqual(
            [c["name"] for c in env.burned_cards[0]],
            ["被燒的從者"])
        # 亡者召還拉不到燒牌
        src = {"name": "亡者召還", "type": "spell", "cost": 1,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "actions": [
                       {"action_type": "reanimate", "value": 2}]}],
                   "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(
            src, trigger="fanfare", owner=0)
        self.assertEqual(env.boards[0], [])


if __name__ == "__main__":
    unittest.main()
