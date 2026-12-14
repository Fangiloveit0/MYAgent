# -*- coding: utf-8 -*-
"""線B8：信仰/任務全流程稽核。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=8)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 7
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [10, 20]
    return env


def _src(actions, ctype="none", thresh=0):
    return {"name": "來源", "type": "spell", "cost": 1,
            "effects_v2": {"branches": [{
                "trigger": "fanfare", "condition_type": ctype,
                "condition_threshold": thresh,
                "actions": actions}], "keywords": [],
                "target_mode": "none"}}


class TestFaithB8(unittest.TestCase):
    def test_condition_and_action_no_double_consume(self):
        env = _env(); env.faith_count = [10, 0]
        env.execute_compiled_branches(_src([
            {"action_type": "gain_faith", "value": -10},
            {"action_type": "heal", "value": 3}],
            ctype="faith", thresh=10),
            trigger="fanfare", owner=0)
        self.assertEqual(env.faith_count[0], 0)
        self.assertEqual(env.hp[0], 13)

    def test_value_source_negative_insufficient_no_reward(self):
        env = _env(); env.faith_count = [3, 0]
        env.combo_count = [5, 0]
        env.execute_compiled_branches(_src([
            {"action_type": "gain_faith", "value": -1,
             "value_source": "combo_count"},
            {"action_type": "heal", "value": 3}]),
            trigger="fanfare", owner=0)
        self.assertEqual(env.faith_count[0], 3)
        self.assertEqual(env.hp[0], 10)

    def test_gain_faith_side_opp(self):
        env = _env()
        env.execute_compiled_branches(_src([
            {"action_type": "gain_faith", "value": 3,
             "side": "opp"}]), trigger="fanfare", owner=0)
        self.assertEqual(env.faith_count, [0, 3])

    def test_split_clamps_faith_ten(self):
        env = _env(); env.faith_count = [15, 0]
        env.execute_compiled_branches(_src([
            {"action_type": "faith_random_split"}]),
            trigger="fanfare", owner=0)
        # 回復+打臉合計 <=10（夾取後拆分總額）
        self.assertLessEqual((env.hp[0] - 10) + (20 - env.hp[1]), 10)


if __name__ == "__main__":
    unittest.main()
