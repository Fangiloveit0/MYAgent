# -*- coding: utf-8 -*-
"""Step173：所有拉怪路徑的滿場消失/不移動區分（官方「場に出す」）。

生成卡（召喚 token/複製/亡者召還/已破壞池複本/同名召喚/
消失者召喚/召喚護符）超出上限：不進場直接消失，逐張記錄，
不進墓地、不計連携、先入場保留。牌堆/手牌拉怪超出上限：
不移動，留在原區域（非消失）。瞬念召喚滿場留牌堆。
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


def _env(full=True):
    env = SVHeadlessEnv([], [], seed=173)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]; env.active = 0
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.turn = 5
    if full:
        for i in range(5):
            env.boards[0].append(Follower(
                {"name": f"既有{i}", "type": 1, "cost": 1,
                 "atk": 1, "hp": 1, "keywords": []},
                summon_sick=False))
    return env


def _run(env, action, context=None):
    src = {"name": "來源", "type": 4, "cost": 3,
           "effects_v2": {"branches": [{
               "trigger": "fanfare", "actions": [action]}],
               "keywords": [], "target_mode": "none"}}
    env.execute_compiled_branches(
        src, trigger="fanfare", owner=0,
        context_follower=context)


class TestOverflowAllSummonPaths(unittest.TestCase):
    def assert_vanished(self, env, name, via):
        self.assertEqual(len(env.boards[0]), 5)
        self.assertEqual(
            [x.name for x in env.boards[0]],
            [f"既有{i}" for i in range(5)])  # 先入場保留
        self.assertEqual(env.graveyard, [0, 0])
        self.assertIn({"player": 0, "name": name, "via": via},
                      env._vanished_log)

    def test_summon_token_overflow(self):
        env = _env()
        _run(env, {"action_type": "summon_follower",
                   "token_name": "妖精", "value": 1,
                   "secondary_value": 2, "hp_value": 1})
        self.assertEqual(len(env._vanished_log), 2)
        self.assert_vanished(env, "妖精", "召喚")

    def test_reanimate_overflow(self):
        env = _env()
        env.destroyed_followers[0].append(
            {"name": "亡者", "type": 1, "cost": 2, "atk": 3,
             "hp": 3, "keywords": [], "_entered_field": True})
        _run(env, {"action_type": "reanimate", "value": 2,
                   "secondary_value": 1})
        self.assert_vanished(env, "亡者召還同名卡", "亡者召還")

    def test_summon_from_destroyed_overflow_each(self):
        env = _env()
        for nm in ("甲亡者", "乙亡者"):
            env.destroyed_cards[0].append(
                {"name": nm, "type": "follower", "cost": 2,
                 "atk": 2, "hp": 2, "keywords": [],
                 "_entered_field": True})
        _run(env, {"action_type": "summon_from_destroyed",
                   "value": 2, "distinct_name": True})
        self.assertEqual(len(env._vanished_log), 2)
        self.assert_vanished(env, "甲亡者", "已破壞池召喚")

    def test_summon_same_name_overflow(self):
        env = _env()
        ctx = Follower({"name": "同名者", "type": 1, "cost": 2,
                        "atk": 2, "hp": 2, "keywords": []})
        _run(env, {"action_type": "summon_same_name", "value": 2},
             context=ctx)
        self.assertEqual(len(env._vanished_log), 2)
        self.assert_vanished(env, "同名者", "同名召喚")

    def test_summon_amulet_overflow(self):
        env = _env()
        _run(env, {"action_type": "summon_follower",
                   "filter_type": "amulet", "token_name": "海賊旗",
                   "value": 0, "secondary_value": 1})
        self.assert_vanished(env, "海賊旗", "召喚護符")

    def test_pull_from_deck_stays_in_deck(self):
        env = _env()
        env.decks[0] = [{"name": "牌堆怪", "type": "follower",
                         "cost": 2, "atk": 2, "hp": 2,
                         "keywords": []}]
        _run(env, {"action_type": "summon_from_deck", "value": 1})
        self.assertEqual([c["name"] for c in env.decks[0]],
                         ["牌堆怪"])          # 不移動，非消失
        self.assertEqual(env._vanished_log, [])
        self.assertEqual(len(env.boards[0]), 5)

    def test_pull_partial_fill_then_stays(self):
        env = _env(full=False)
        for i in range(4):
            env.boards[0].append(Follower(
                {"name": f"既有{i}", "type": 1, "cost": 1,
                 "atk": 1, "hp": 1, "keywords": []},
                summon_sick=False))
        env.decks[0] = [
            {"name": "拉怪甲", "type": "follower", "cost": 2,
             "atk": 2, "hp": 2, "keywords": []},
            {"name": "拉怪乙", "type": "follower", "cost": 2,
             "atk": 2, "hp": 2, "keywords": []}]
        _run(env, {"action_type": "summon_from_deck", "value": 2})
        self.assertEqual(len(env.boards[0]), 5)   # 先入場保留
        self.assertEqual(len(env.decks[0]), 1)    # 後者留牌堆
        self.assertEqual(env._vanished_log, [])
        self.assertEqual(len(env._last_summoned), 1)


if __name__ == "__main__":
    unittest.main()
