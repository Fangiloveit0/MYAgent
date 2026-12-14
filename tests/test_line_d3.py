# -*- coding: utf-8 -*-
"""線D3：死靈術/土之秘術消耗與條件稽核。

修：倒數歸零破壞土之印護符（adjust_countdown 與回合開始
倒數兩路徑）未同步 earth_sigils，計數殘留可幽靈發動
土之秘術。比照證據同步 force 歸零。
鎖住：死靈術不足不消耗/足夠只扣影子計數、土之秘術
模式選擇只消耗一次、策動 PP 不足不消耗墓地。
"""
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
    env.hands = [[], []]
    env.decks = [[{"name": f"d{i}", "type": "spell", "cost": 1}
                  for i in range(10)],
                 [{"name": f"o{i}", "type": "spell", "cost": 1}
                  for i in range(10)]]
    env.boards = [[], []]; env.active = 0; env.turn = 5
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    return env


def _src(branches):
    return {"name": "來源", "type": "spell", "cost": 1,
            "effects_v2": {"branches": branches, "keywords": [],
                           "target_mode": "none"}}


_RITE = {"trigger": "fanfare", "condition_type": "earth_rite",
         "condition_threshold": 1,
         "actions": [{"action_type": "draw", "value": 1}]}


class TestEarthSigilCountdownSync(unittest.TestCase):
    def test_adjust_countdown_destroy_syncs_sigils(self):
        env = _env()
        env._adjust_earth_sigils(0, 2)
        env.amulet_entities[0][0]["countdown"] = 1
        env.execute_compiled_branches(_src([{
            "trigger": "fanfare", "condition_type": "none",
            "actions": [{"action_type": "adjust_countdown",
                         "value": -1,
                         "target": "all_my_followers"}]}]),
            trigger="fanfare", owner=0)
        self.assertEqual(env.amulet_entities[0], [])
        self.assertEqual(env.earth_sigils[0], 0)
        env.execute_compiled_branches(
            _src([_RITE]), trigger="fanfare", owner=0)
        self.assertEqual(env.hands[0], [])  # 無幽靈土之秘術

    def test_turn_start_countdown_syncs_sigils(self):
        env = _env()
        env._adjust_earth_sigils(0, 2)
        env.amulet_entities[0][0]["countdown"] = 1
        env.step(158)  # 結束回合 -> 對手回合
        env.step(158)  # 回到自己回合，倒數歸零
        self.assertEqual(env.amulet_entities[0], [])
        self.assertEqual(env.earth_sigils[0], 0)


class TestConsumeSemantics(unittest.TestCase):
    def test_necromancy_insufficient_no_consume(self):
        env = _env(); env.graveyard = [3, 0]
        env.execute_compiled_branches(_src([{
            "trigger": "fanfare",
            "condition_type": "necromancy",
            "condition_threshold": 4,
            "actions": [{"action_type": "draw", "value": 1}]}]),
            trigger="fanfare", owner=0)
        self.assertEqual(env.graveyard[0], 3)
        self.assertEqual(env.hands[0], [])

    def test_necromancy_act_no_pp_no_consume(self):
        env = _env(); env.graveyard = [5, 0]
        env.cur_pp = [0, 10]
        amu = {"name": "護符", "type": "amulet", "cost": 1,
               "effects_v2": {"branches": [{
                   "trigger": "act", "act_cost": 1,
                   "condition_type": "necromancy",
                   "condition_threshold": 2,
                   "actions": [{"action_type": "draw",
                                "value": 1}]}],
                   "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(
            amu, trigger="act", owner=0)
        self.assertEqual(env.graveyard[0], 5)
        self.assertEqual(env.hands[0], [])

    def test_earth_rite_choose_consumes_once(self):
        env = _env(); env.earth_sigils = [1, 0]
        env.execute_compiled_branches(_src([
            {**_RITE, "choose_group": 1},
            {"trigger": "fanfare",
             "condition_type": "earth_rite",
             "condition_threshold": 1, "choose_group": 1,
             "actions": [{"action_type": "draw", "value": 2}]}]),
            trigger="fanfare", owner=0)
        self.assertEqual(env.earth_sigils[0], 0)
        self.assertGreaterEqual(len(env.hands[0]), 1)


if __name__ == "__main__":
    unittest.main()
