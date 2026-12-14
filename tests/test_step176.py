# -*- coding: utf-8 -*-
"""Step176：同時召喚 2 張以上站場卡的卡場消失。

空位不足時依序入場填滿、其餘逐張消失（先入場保留）：
單動作召喚 3 衍生物、多動作從者+護符、多重亡者召還；
牌堆拉 2 張（徒姬 sec=2）空位不足時後者留牌堆不消失。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _env(n_board):
    env = SVHeadlessEnv([], [], seed=176)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]; env.active = 0
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.turn = 5
    for i in range(n_board):
        env.boards[0].append(Follower(
            {"name": f"既有{i}", "type": "follower", "cost": 1,
             "atk": 1, "hp": 1, "keywords": []},
            summon_sick=False))
    return env


def _run(env, actions):
    src = {"name": "法術", "type": "spell", "cost": 3,
           "effects_v2": {"branches": [{
               "trigger": "fanfare", "actions": actions}],
               "keywords": [], "target_mode": "none"}}
    env.execute_compiled_branches(src, trigger="fanfare", owner=0)


class TestMultiSummonOverflow(unittest.TestCase):
    def test_board4_summon3_one_enters_two_vanish(self):
        env = _env(4)
        _run(env, [{"action_type": "summon_follower",
                    "token_name": "騎士", "value": 1,
                    "secondary_value": 3, "hp_value": 1}])
        self.assertEqual([f.name for f in env.boards[0]],
                         [f"既有{i}" for i in range(4)] + ["騎士"])
        self.assertEqual(len(env._vanished_log), 2)
        self.assertEqual(env.rally_count[0], 1)  # 只計入場者
        self.assertEqual(env.graveyard, [0, 0])

    def test_mixed_follower_then_amulet(self):
        env = _env(4)
        _run(env, [
            {"action_type": "summon_follower",
             "token_name": "騎士", "value": 1,
             "secondary_value": 1, "hp_value": 1},
            {"action_type": "summon_follower",
             "filter_type": "amulet", "token_name": "海賊旗",
             "value": 0, "secondary_value": 1}])
        self.assertEqual(len(env.boards[0]), 5)
        self.assertEqual(env.amulet_entities[0], [])
        self.assertEqual(env._vanished_log[0]["name"], "海賊旗")

    def test_reanimate3_overflow_each_logged(self):
        env = _env(4)
        env.destroyed_followers[0].append(
            {"name": "亡者", "type": "follower", "cost": 2,
             "atk": 3, "hp": 3, "keywords": [],
             "_entered_field": True})
        _run(env, [{"action_type": "reanimate", "value": 2,
                    "secondary_value": 3}])
        self.assertEqual(len(env.boards[0]), 5)
        self.assertEqual(len(env._vanished_log), 2)

    def test_pull2_from_deck_partial_stays(self):
        env = _env(4)
        env.decks[0] = [
            {"name": "夜魔甲", "type": "follower", "cost": 1,
             "atk": 1, "hp": 1, "keywords": []},
            {"name": "夜魔乙", "type": "follower", "cost": 2,
             "atk": 2, "hp": 2, "keywords": []}]
        _run(env, [{"action_type": "summon_from_deck", "value": 0,
                    "secondary_value": 2, "source": "deck",
                    "filter_type": "follower",
                    "filter_cost_max": 2, "distinct_name": True}])
        self.assertEqual(len(env.boards[0]), 5)   # 拉入 1 張
        self.assertEqual(len(env.decks[0]), 1)    # 後者留牌堆
        self.assertEqual(env._vanished_log, [])   # 非消失

    def test_pull2_open_board_both_enter(self):
        env = _env(0)
        env.decks[0] = [
            {"name": "夜魔甲", "type": "follower", "cost": 1,
             "atk": 1, "hp": 1, "keywords": []},
            {"name": "夜魔乙", "type": "follower", "cost": 2,
             "atk": 2, "hp": 2, "keywords": []}]
        _run(env, [{"action_type": "summon_from_deck", "value": 0,
                    "secondary_value": 2, "source": "deck",
                    "filter_type": "follower",
                    "filter_cost_max": 2, "distinct_name": True}])
        self.assertEqual(sorted(f.name for f in env.boards[0]),
                         ["夜魔乙", "夜魔甲"])


if __name__ == "__main__":
    unittest.main()
