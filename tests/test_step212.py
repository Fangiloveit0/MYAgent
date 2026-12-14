# -*- coding: utf-8 -*-
"""Step212 Nai確認：吸血/必殺能力傷害、兔子謝幕順序。"""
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
    env = SVHeadlessEnv([], [], seed=212)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 5
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    return env


def _f(name, atk=2, hp=5, kw=(), branches=()):
    return Follower({"name": name, "type": "follower", "cost": 2,
                     "atk": atk, "hp": hp, "keywords": list(kw),
                     "effects_v2": {"branches": list(branches),
                                    "keywords": list(kw)}},
                    summon_sick=False)


class TestNai212(unittest.TestCase):
    def test_drain_bane_ability_damage(self):
        env = _env(); env.hp = [10, 20]
        src = _f("吸血必殺", atk=3, kw=["drain", "bane"])
        env.boards[0] = [src]; env.boards[1] = [_f("敵", hp=9)]
        env.execute_compiled_branches(
            {"name": "x", "effects_v2": {"branches": [{
                "trigger": "fanfare", "actions": [{
                    "action_type": "dmg_follower", "value": 1,
                    "target": "chosen_opp_follower"}]}]}},
            trigger="fanfare", owner=0, self_follower=src)
        self.assertEqual(env.boards[1], [])  # 必殺破壞
        self.assertEqual(env.hp[0], 13)  # 回復=攻擊力3

    def test_drain_ability_face(self):
        env = _env(); env.hp = [10, 20]
        src = _f("吸血", atk=4, kw=["drain"])
        env.boards[0] = [src]
        env.execute_compiled_branches(
            {"name": "x", "effects_v2": {"branches": [{
                "trigger": "fanfare", "actions": [{
                    "action_type": "dmg_face", "value": 2}]}]}},
            trigger="fanfare", owner=0, self_follower=src)
        self.assertEqual(env.hp, [14, 18])

    def test_rabbit_last_words_attacker_first(self):
        env = _env(); env.hp = [2, 2]
        lw = [{"trigger": "last_words", "actions": [{
            "action_type": "dmg_face", "value": 2}]}]
        env.boards[0] = [_f("我兔", atk=2, hp=2, branches=lw)]
        env.boards[1] = [_f("敵兔", atk=2, hp=2, branches=lw)]
        env.step(127 + 1)  # 我兔攻擊敵兔
        self.assertLessEqual(env.hp[1], 0)


    def test_opp_end_summon_can_face_next_turn(self):
        # 敵方按下結束仍屬敵方回合：opp_end 召喚在切換前，
        # 進入我方回合重置攻擊權，可打臉。
        env = _env(); env.active = 1
        env.decks = [[{"name": "x", "type": "spell", "cost": 1}],
                     [{"name": "y", "type": "spell", "cost": 1}]]
        crest = {"name": "紋章", "effects_v2": {"branches": [{
            "trigger": "opp_end_of_turn", "actions": [{
                "action_type": "summon_follower", "value": 1,
                "summon_name": "拉拉", "summon_atk": 6,
                "summon_hp": 6}]}]}}
        env.emblems = [[crest], []]
        env.step(158)
        self.assertEqual(env.active, 0)
        self.assertTrue(env.boards[0][0].can_attack)
        self.assertTrue(env.boards[0][0].can_face)


if __name__ == "__main__":
    unittest.main()
