# -*- coding: utf-8 -*-
"""線KI255：和局來源——回合上限40使拖延牌組同血判和。

官方無回合上限，牌庫抽乾判負。40張空過第37回合抽乾；
洗回>4張且同血才拖到41回合和局。提高上限至60、步數
600->1000，讓抽乾自然分勝負。
python tests/test_line_ki255.py
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
import module_2_simulator as sim
import reward_system as rs
import shared_model as sm
from module_2_simulator import SVHeadlessEnv


def _deck(n):
    return [{"id": f"c{i}", "name": "vanilla", "type": "follower",
             "cost": 1, "atk": 1, "hp": 1} for i in range(n)]


def _pass_game(n):
    env = SVHeadlessEnv(_deck(n), _deck(n), seed=1)
    steps = 0
    while not env.done and steps < 2000:
        env.step(158); steps += 1
    return env


class TestKI255(unittest.TestCase):
    def test_limits_raised_in_sync(self):
        self.assertEqual(sim.TURN_LIMIT, 60)
        self.assertEqual(rs.MAX_TURNS, 60)
        self.assertEqual(sm.MAX_MODEL_GAME_STEPS, 1000)

    def test_deck_out_decides_before_limit(self):
        env = _pass_game(40)
        self.assertEqual(env.turn, 37)
        self.assertEqual(env.winner, 1)  # 先攻先抽乾判負

    def test_shuffle_back_stall_no_longer_draws_at_41(self):
        # 洗回10張（50張牌庫）舊上限41回合同血和局；
        # 新上限下抽乾分勝負，不再和局。
        env = _pass_game(50)
        self.assertNotEqual(env.winner, -1)
        self.assertGreater(env.turn, 41)


if __name__ == "__main__":
    unittest.main()
