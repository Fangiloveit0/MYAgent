# -*- coding: utf-8 -*-
"""線AI254：紋章上限5/同名舊留新消失/倒數遞減序守衛。

官方：領袖區最多5個不同紋章/信仰（shadowverse-wb.com
system/cardbattle/battle）；Nai定版第6個不獲得、其餘效果
照常；同名舊留倒數、新消失。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa


def _env():
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[{"name": "d"}] * 10, [{"name": "d"}] * 10]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]; env.turn = 3
    return env


def _crest(name, cd=None, branches=None):
    c = {"name": name, "type": "spell", "cost": 1,
         "effects_v2": {"is_emblem": True, "branches": branches or []}}
    if cd is not None:
        c["countdown"] = cd
    return c


class TestAI254(unittest.TestCase):
    def test_same_name_old_countdown_kept_new_vanishes(self):
        env = _env()
        old = _crest("紋章：甲", 2)
        env.emblems[0] = [old]
        env.hands[0] = [_crest("甲", 5)]
        env.step(0)
        self.assertEqual(len(env.emblems[0]), 1)
        self.assertIs(env.emblems[0][0], old)
        self.assertEqual(env.emblems[0][0]["countdown"], 2)

    def test_cap_sixth_not_gained_other_effects_continue(self):
        env = _env(); env.hp = [10, 20]
        env.emblems[0] = [_crest(f"紋章{i}") for i in range(5)]
        env.execute_compiled_branches(
            {"name": "x", "effects_v2": {"branches": [{
                "trigger": "fanfare", "actions": [
                    {"action_type": "gain_emblem",
                     "token_name": "新紋章"},
                    {"action_type": "heal", "value": 3}]}]}},
            trigger="fanfare", owner=0)
        self.assertEqual(len(env.emblems[0]), 5)
        self.assertEqual(env.hp[0], 13)

    def test_countdown1_start_trigger_before_expire(self):
        env = _env(); env.hp = [10, 20]
        env.emblems[0] = [_crest("甲", 1, [
            {"trigger": "start_of_turn",
             "actions": [{"action_type": "heal", "value": 2}]},
            {"trigger": "last_words",
             "actions": [{"action_type": "heal", "value": 3}]}])]
        env.step(158)  # 結束自己回合，對手回合不遞減
        self.assertEqual(env.emblems[0][0]["countdown"], 1)
        self.assertEqual(env.hp[0], 10)
        env.step(158)  # 回到自己回合：先回合開始、後遞減到期
        self.assertEqual(env.emblems[0], [])
        self.assertEqual(env.hp[0], 15)

    def test_gained_during_start_trigger_not_decremented(self):
        env = _env()
        env.emblems[0] = [_crest("甲", None, [
            {"trigger": "start_of_turn", "actions": [
                {"action_type": "gain_emblem", "token_name": "乙",
                 "emblem_countdown": 1}]}])]
        env.step(158); env.step(158)
        cds = {e["name"]: e.get("countdown") for e in env.emblems[0]}
        self.assertEqual(cds.get("紋章：乙"), 1)


if __name__ == "__main__":
    unittest.main()
