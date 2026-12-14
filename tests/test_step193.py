# -*- coding: utf-8 -*-
"""Step193 大批：燒牌進已被破壞區（pending 併入）＋回復截斷不得反扣＋移除疾馳攻擊權＋chosen_any 多指定封鎖。

後攻 Bonus PP 使 cur_pp 可為 max_pp+1；此時進化回復
PP（如歌劇的助手/地害調教師進化回復 PP1）舊版
min(max_pp, cur+val) 把 PP 反扣回 max_pp。回復只應
增加至上限、已超上限時維持不變，不得減少。同類
截斷一併修：從者回復（hp>max_hp）、主戰者回復
（hp>上限）、EP/SEP 回復（>2）。
"""
import os
import sys
import types
import unittest

for _name in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
              "pytesseract", "keyboard", "win32gui", "win32ui",
              "win32con"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
_pydantic = types.ModuleType("pydantic")
_pydantic.BaseModel = object
_pydantic.Field = lambda *args, **kwargs: None
sys.modules.setdefault("pydantic", _pydantic)
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name, branches):
    return {"id": name, "name": name, "type": 4, "cost": 0,
            "atk": 0, "hp": 0, "keywords": [], "target": "none",
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches}}


def _env():
    env = SVHeadlessEnv([], [], seed=193)
    env.hands = [[], []]
    env.decks = [[], []]
    env.boards = [[], []]
    env.active = 1
    env.turn = 3
    env.max_pp = [3, 3]
    env.cur_pp = [3, 3]
    env.hp = [20, 20]
    return env


def _fire(env, actions, trigger="fanfare"):
    env.execute_compiled_branches(
        _card("來源", [{"trigger": trigger, "actions": actions}]),
        trigger=trigger, owner=1)


class TestRestoreNoDecrease(unittest.TestCase):
    def test_restore_pp_with_bonus_pp_not_reduced(self):
        env = _env()
        env.cur_pp[1] = 4  # Bonus PP：cur = max+1
        _fire(env, [{"action_type": "restore_pp", "value": 1}],
              trigger="evolve")
        self.assertEqual(env.cur_pp[1], 4)

    def test_restore_pp_normal_cap(self):
        env = _env()
        env.cur_pp[1] = 1
        _fire(env, [{"action_type": "restore_pp", "value": 5}])
        self.assertEqual(env.cur_pp[1], 3)
        env.cur_pp[1] = 1
        _fire(env, [{"action_type": "restore_pp", "value": 1}])
        self.assertEqual(env.cur_pp[1], 2)

    def test_heal_follower_above_max_not_reduced(self):
        env = _env()
        f = Follower({"id": "x", "name": "x", "type": 1,
                      "cost": 2, "atk": 2, "hp": 2,
                      "keywords": [],
                      "effects_v2": {"branches": []}},
                     summon_sick=False)
        f.hp, f.max_hp = 5, 3
        env.boards[1] = [f]
        _fire(env, [{"action_type": "heal", "value": 2,
                     "target": "all_my_followers"}])
        self.assertEqual(f.hp, 5)

    def test_heal_leader_above_max_not_reduced(self):
        env = _env()
        env.hp[1] = 22
        env.max_hp_leader[1] = 20
        healed = env._heal_leader(1, 2)
        self.assertEqual(env.hp[1], 22)
        self.assertEqual(healed, 0)

    def test_gain_ep_sep_above_cap_not_reduced(self):
        env = _env()
        env.ep[1] = 3
        env.sep[1] = 3
        _fire(env, [{"action_type": "gain_ep", "value": 1},
                    {"action_type": "gain_sep", "value": 1}])
        self.assertEqual(env.ep[1], 3)
        self.assertEqual(env.sep[1], 3)


class TestRemoveStormAndChosenAny(unittest.TestCase):
    def _follower(self, name, atk=3, hp=3, kw=None, sick=False):
        return Follower(
            {"id": name, "name": name, "type": 1, "cost": 3,
             "atk": atk, "hp": hp, "keywords": kw or [],
             "effects_v2": {"keywords": kw or [],
                            "branches": []}},
            summon_sick=sick)

    def test_remove_storm_old_follower_can_face(self):
        f = self._follower("老疾馳", kw=["storm"], sick=False)
        f.remove_keyword("storm")
        self.assertTrue(f.can_attack)
        self.assertTrue(f.can_face)

    def test_remove_storm_new_follower_cannot_face(self):
        f = self._follower("新疾馳", kw=["storm"], sick=True)
        f.remove_keyword("storm")
        self.assertFalse(f.can_face)
        self.assertFalse(f.can_attack)

    def test_chosen_any_multi_skips_ambush(self):
        env = _env()
        env.active = 0
        big = self._follower("大", atk=5, hp=5)
        amb = self._follower("潛", atk=4, hp=4, kw=["ambush"])
        env.boards[1] = [big, amb]
        env.execute_compiled_branches(
            _card("來源", [{"trigger": "fanfare", "actions": [
                {"action_type": "dmg_follower", "value": 1,
                 "target": "chosen_any_follower",
                 "target_count": 2}]}]),
            trigger="fanfare", owner=0)
        self.assertEqual(big.hp, 4)
        self.assertEqual(amb.hp, 4)  # 潛行未被指定


if __name__ == "__main__":
    unittest.main()
