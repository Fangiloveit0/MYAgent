# -*- coding: utf-8 -*-
"""線C3：覺醒 overflow / 信仰 faith 稽核。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=3)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 5
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    return env


def _src(act, cond=None):
    b = {"trigger": "fanfare", "actions": [act]}
    if cond:
        b.update(cond)
    return {"name": "來源", "type": "spell", "cost": 1,
            "effects_v2": {"branches": [b], "keywords": [],
                           "target_mode": "none"}}


class TestFaithOverflow(unittest.TestCase):
    def test_faith_floor_zero(self):
        # Step209 Nai：信仰不足不付費、不給獎勵（維持3）
        env = _env(); env.faith_count = [3, 0]
        env.execute_compiled_branches(_src(
            {"action_type": "gain_faith", "value": -10}),
            trigger="fanfare", owner=0)
        self.assertEqual(env.faith_count[0], 3)

    def test_faith_no_cap(self):
        # 線JZ255 Nai定版：信仰值無累計上限
        env = _env(); env.faith_count = [9, 0]
        env.execute_compiled_branches(_src(
            {"action_type": "gain_faith", "value": 5}),
            trigger="fanfare", owner=0)
        self.assertEqual(env.faith_count[0], 14)

    def test_faith_condition_consumes(self):
        env = _env(); env.faith_count = [10, 0]
        env.execute_compiled_branches(_src(
            {"action_type": "gain_faith", "value": 1},
            {"condition_type": "faith",
             "condition_threshold": 10}),
            trigger="fanfare", owner=0)
        self.assertEqual(env.faith_count[0], 1)
        env = _env(); env.faith_count = [9, 0]
        env.execute_compiled_branches(_src(
            {"action_type": "gain_faith", "value": 1},
            {"condition_type": "faith",
             "condition_threshold": 10}),
            trigger="fanfare", owner=0)
        self.assertEqual(env.faith_count[0], 9)

    def test_overflow_threshold(self):
        for mp, expected in ((6, 0), (7, 1), (10, 1)):
            env = _env(); env.max_pp = [mp, 10]
            env.execute_compiled_branches(_src(
                {"action_type": "gain_faith", "value": 1},
                {"condition_type": "overflow",
                 "condition_threshold": 7}),
                trigger="fanfare", owner=0)
            self.assertEqual(env.faith_count[0], expected)


if __name__ == "__main__":
    unittest.main()
