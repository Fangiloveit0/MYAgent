# -*- coding: utf-8 -*-
"""線B4：沉默/變身互動稽核（攻擊權繼承待Nai確認不翻案）。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=4)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 7
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    return env


def _src(act):
    return {"name": "來源", "type": "spell", "cost": 1,
            "effects_v2": {"branches": [{
                "trigger": "fanfare", "actions": [act]}],
                "keywords": [], "target_mode": "none"}}


_TRANSFORM = {"action_type": "transform_follower",
              "token_name": "骷髏士兵", "value": 1,
              "hp_value": 1, "target": "chosen_opp_follower"}


def _f(name="守護者", kw=("ward",)):
    return Follower({"name": name, "type": "follower",
                     "cost": 3, "atk": 3, "hp": 5,
                     "keywords": list(kw)}, summon_sick=False)


class TestSilenceTransform(unittest.TestCase):
    def test_silence_then_transform_new_identity(self):
        env = _env(); x = _f(); x.silence()
        env.boards[1] = [x]
        env.execute_compiled_branches(
            _src(_TRANSFORM), trigger="fanfare", owner=0,
            chosen_opp=0)
        n = env.boards[1][0]
        self.assertEqual(n.name, "骷髏士兵")
        self.assertFalse(n.silenced)

    def test_temp_silence_transform_no_restore(self):
        env = _env(); x = _f()
        x.silence("until_end_of_turn"); env.boards[1] = [x]
        env.execute_compiled_branches(
            _src(_TRANSFORM), trigger="fanfare", owner=0,
            chosen_opp=0)
        n = env.boards[1][0]
        self.assertIsNone(n.temp_silence_state)
        n.remove_temp_effects(True)
        self.assertEqual((n.name, n.ward), ("骷髏士兵", False))

    def test_silenced_last_words_no_fire(self):
        env = _env()
        x = Follower({"name": "原", "type": "follower",
                      "cost": 3, "atk": 3, "hp": 5,
                      "keywords": [], "effects_v2": {
                          "branches": [{
                              "trigger": "last_words",
                              "actions": [{
                                  "action_type": "dmg_face",
                                  "value": 3,
                                  "target": "opp_leader"}]}],
                          "keywords": []}}, summon_sick=False)
        env.boards[1] = [x]; x.silence()
        env._damage_follower(1, x, 99)
        env._cleanup_dead_followers(1)
        self.assertEqual(env.hp[0], 20)

    def test_transform_clears_temp_buffs(self):
        env = _env(); x = _f("原", ())
        x.atk += 2; x.hp += 2; x.temp_buffs = [(2, 2)]
        env.boards[1] = [x]
        env.execute_compiled_branches(
            _src(_TRANSFORM), trigger="fanfare", owner=0,
            chosen_opp=0)
        n = env.boards[1][0]
        n.remove_temp_effects(True)
        self.assertEqual((n.atk, n.hp), (1, 1))


if __name__ == "__main__":
    unittest.main()
