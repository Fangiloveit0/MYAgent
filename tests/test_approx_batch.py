# -*- coding: utf-8 -*-
"""[近似]批次：指定手牌犧牲選牌價值啟發式。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _env(hand, max_pp=5):
    env = SVHeadlessEnv([], [], seed=7)
    env.hands = [hand, []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 5
    env.cur_pp = [max_pp, 10]; env.max_pp = [max_pp, 10]
    return env


def _src(act):
    return {"name": "來源", "type": "spell", "cost": 1,
            "effects_v2": {"branches": [{
                "trigger": "fanfare", "actions": [act]}],
                "keywords": [], "target_mode": "none"}}


def _card(name, cost, atk=0, hp=0):
    return {"name": name, "type": "follower", "cost": cost,
            "atk": atk, "hp": hp}


class TestHandSacrifice(unittest.TestCase):
    def test_discard_unplayable_first(self):
        env = _env([_card("關鍵低費", 2, 3, 3),
                    _card("打不出", 9, 9, 9)])
        env.execute_compiled_branches(_src(
            {"action_type": "discard_hand", "value": 1}),
            trigger="fanfare", owner=0)
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["關鍵低費"])

    def test_discard_duplicate_protects_big_body(self):
        env = _env([_card("重複", 4, 1, 1), _card("重複", 4, 1, 1),
                    _card("大身材", 5, 8, 8)])
        env.execute_compiled_branches(_src(
            {"action_type": "discard_hand", "value": 1}),
            trigger="fanfare", owner=0)
        self.assertIn("大身材", [c["name"] for c in env.hands[0]])

    def test_shuffle_back_unplayable(self):
        env = _env([_card("關鍵", 2, 2, 2), _card("卡手", 8, 5, 5)])
        env.execute_compiled_branches(_src(
            {"action_type": "shuffle_hand_to_deck", "value": 1}),
            trigger="fanfare", owner=0)
        self.assertEqual([c["name"] for c in env.hands[0]], ["關鍵"])
        self.assertEqual([c["name"] for c in env.decks[0]], ["卡手"])

    def test_transform_sacrifices_dead_card(self):
        env = _env([_card("關鍵", 2, 3, 3), _card("死卡", 9, 1, 1)])
        env.decks[1] = [_card("敵卡", 3, 3, 3)]
        env.execute_compiled_branches(_src(
            {"action_type": "transform_hand_card", "value": 1}),
            trigger="fanfare", owner=0)
        self.assertEqual(sorted(c["name"] for c in env.hands[0]),
                         ["敵卡", "關鍵"])


if __name__ == "__main__":
    unittest.main()
