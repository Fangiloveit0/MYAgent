# -*- coding: utf-8 -*-
"""線G13：choose once 評估索引、策動 choose 成本彙總。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _card():
    return {"name": "X", "type": "follower", "cost": 1, "atk": 1,
            "hp": 1, "effects_v2": {"branches": [
                {"trigger": "fanfare", "condition_type": "none",
                 "actions": [{"action_type": "draw", "value": 1}]},
                {"trigger": "start_of_turn", "condition_type": "none",
                 "choose_group": 1, "once_per_turn": True,
                 "actions": [{"action_type": "heal", "value": 5}]},
                {"trigger": "start_of_turn", "condition_type": "none",
                 "choose_group": 1,
                 "actions": [{"action_type": "draw", "value": 1}]},
            ]}}

class TestG13(unittest.TestCase):
    def test_once_used_option_not_picked(self):
        env = SVHeadlessEnv([], [], seed=1)
        env.active = 0; env.cur_pp = [10, 10]; env.hp = [10, 20]
        card = _card(); f = Follower(card, 0); env.boards[0] = [f]
        env.decks[0] = [{"name": "D", "type": "follower", "cost": 1,
                         "atk": 1, "hp": 1}] * 5
        f.once_used_branches = {("start_of_turn", 0, 1)}
        env.execute_compiled_branches(
            card, trigger="start_of_turn", owner=0, self_follower=f)
        self.assertEqual(env.hp[0], 10)      # 已用選項不執行
        self.assertEqual(len(env.hands[0]), 1)  # 改選抽牌選項

    def test_engage_choose_costs_min_option(self):
        env = SVHeadlessEnv([], [], seed=2)
        card = {"name": "Y", "type": "amulet", "cost": 1,
                "effects_v2": {"branches": [
                    {"trigger": "act", "condition_type": "none",
                     "choose_group": 1, "act_cost": 1,
                     "actions": [
                         {"action_type": "gain_evidence", "value": -1},
                         {"action_type": "draw", "value": 1}]},
                    {"trigger": "act", "condition_type": "none",
                     "choose_group": 1, "act_cost": 3,
                     "actions": [
                         {"action_type": "gain_evidence", "value": -2},
                         {"action_type": "draw", "value": 2}]},
                ]}}
        cost, _rep, ev = env._engage_info(card)
        self.assertEqual((cost, ev), (1, 1))

    def test_engage_nonchoose_unchanged(self):
        env = SVHeadlessEnv([], [], seed=3)
        card = {"name": "Z", "type": "amulet", "cost": 1,
                "effects_v2": {"branches": [
                    {"trigger": "act", "condition_type": "none",
                     "act_cost": 2,
                     "actions": [
                         {"action_type": "gain_evidence", "value": -1}]},
                ]}}
        self.assertEqual(env._engage_info(card)[:1] +
                         env._engage_info(card)[2:], (2, 1))

if __name__ == "__main__":
    unittest.main()
