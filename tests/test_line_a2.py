# -*- coding: utf-8 -*-
"""多線A2：爆能×費用修正、增幅門檻不自動減費。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _env(pp):
    env = SVHeadlessEnv([], [], seed=7)
    env.hands = [[], []]
    env.decks = [[{"name": f"牌{i}", "type": "spell", "cost": 1,
                   "effects_v2": {"branches": []}}
                  for i in range(20)], []]
    env.boards = [[], []]; env.active = 0; env.turn = 7
    env.cur_pp = [pp, 10]; env.max_pp = [10, 10]
    return env


def _enh_card(reduction=0):
    c = {"name": "爆能卡", "type": "follower", "cost": 3,
         "atk": 2, "hp": 2, "keywords": [],
         "effects_v2": {"branches": [{
             "trigger": "fanfare", "condition_type": "enhance",
             "condition_threshold": 5,
             "actions": [{"action_type": "draw", "value": 1}]}],
             "keywords": [], "target_mode": "none"}}
    if reduction:
        c["cost_reduction"] = reduction
    return c


class TestEnhanceCostMod(unittest.TestCase):
    def test_reduced_no_enhance_at_pp4(self):
        # 印刷3減1=2，PP4 打出：打出前4<爆能5，不發動，付2
        env = _env(4); env.hands[0] = [_enh_card(1)]
        env.step(0)
        self.assertEqual(env.cur_pp[0], 2)
        self.assertEqual(len(env.hands[0]), 0)

    def test_reduced_enhance_pays_value_at_pp5(self):
        # PP5：爆能發動，總付5（非減費後2+差額2=4）
        env = _env(5); env.hands[0] = [_enh_card(1)]
        env.step(0)
        self.assertEqual(env.cur_pp[0], 0)
        self.assertEqual(len(env.hands[0]), 1)

    def test_increased_enhance_at_pp5(self):
        # 增費1有效4，PP5：打出前5>=5發動，總付5
        env = _env(5); env.hands[0] = [_enh_card(-1)]
        env.step(0)
        self.assertEqual(env.cur_pp[0], 0)
        self.assertEqual(len(env.hands[0]), 1)

    def test_plain_enhance_unchanged(self):
        env = _env(5); env.hands[0] = [_enh_card()]
        env.step(0)
        self.assertEqual(env.cur_pp[0], 0)
        self.assertEqual(len(env.hands[0]), 1)


class TestSpellboostNoAutoReduce(unittest.TestCase):
    def test_threshold_card_no_reduce(self):
        env = _env(10)
        c = {"name": "X卡", "type": "spell", "cost": 5,
             "spellboost_count": 3,
             "effects_v2": {"branches": [{
                 "trigger": "fanfare",
                 "condition_type": "spellboost",
                 "condition_threshold": 5,
                 "actions": [{"action_type": "heal",
                              "target": "my_leader",
                              "value": 2}]}]}}
        self.assertEqual(env._effective_cost(c), 5)

    def test_hand_spellboost_reduce_still_works(self):
        env = _env(10)
        c = {"name": "減費卡", "type": "follower", "cost": 5,
             "atk": 2, "hp": 2, "keywords": [],
             "effects_v2": {"branches": [{
                 "trigger": "hand_spellboost",
                 "actions": [{"action_type": "cost_reduce_self",
                              "value": 1}]}],
                 "keywords": [], "target_mode": "none"}}
        env.hands[0] = [c]
        env._apply_spellboost_to_hand(0, 2)
        self.assertEqual(env._effective_cost(
            env.hands[0][0]), 3)


if __name__ == "__main__":
    unittest.main()
