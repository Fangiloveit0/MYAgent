# -*- coding: utf-8 -*-
"""線AY254：任選N項（choose_pick）與模式不同指定目標。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa
from compile_effects_llm import compile_with_local_heuristic as C  # noqa


def _env():
    env = SVHeadlessEnv([], [], seed=9)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[{"name": "x", "type": "spell", "cost": 1}] * 5, []]
    env.active = 0; env.turn = 5
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.hp = [10, 20]
    return env


def _fol(name, atk=2, hp=5):
    return Follower({"name": name, "type": "follower", "cost": 2,
                     "atk": atk, "hp": hp, "keywords": [],
                     "effects_v2": {"branches": []}})


class TestChoosePick(unittest.TestCase):
    def test_pick_three_of_four_modes(self):
        env = _env()
        branches = [
            {"trigger": "fanfare", "choose_group": 1, "choose_pick": 3,
             "actions": [{"action_type": "heal", "value": 2}]},
            {"trigger": "fanfare", "choose_group": 1, "choose_pick": 3,
             "actions": [{"action_type": "draw", "value": 1}]},
            {"trigger": "fanfare", "choose_group": 1, "choose_pick": 3,
             "actions": [{"action_type": "dmg_face", "value": 2}]},
            {"trigger": "fanfare", "choose_group": 1, "choose_pick": 3,
             "actions": [{"action_type": "heal", "value": 1}]}]
        card = {"name": "x", "type": "spell", "cost": 1,
                "effects_v2": {"branches": branches}}
        n = env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(n, 3)  # 任選3項執行3個模式，非選一

    def test_modes_different_targets(self):
        env = _env()
        mine, foe = _fol("mine"), _fol("foe")
        env.boards = [[mine], [foe]]
        branches = [
            {"trigger": "fanfare", "choose_group": 1, "choose_pick": 2,
             "actions": [{"action_type": "dmg_follower", "value": 3,
                          "target": "chosen_opp_follower"}]},
            {"trigger": "fanfare", "choose_group": 1, "choose_pick": 2,
             "actions": [{"action_type": "buff_follower", "value": 2,
                          "hp_value": 2,
                          "target": "chosen_my_follower"}]},
            {"trigger": "fanfare", "choose_group": 1, "choose_pick": 2,
             "actions": [{"action_type": "heal", "value": 1}]}]
        card = {"name": "x", "type": "spell", "cost": 1,
                "effects_v2": {"branches": branches}}
        n = env.execute_compiled_branches(
            card, trigger="fanfare", owner=0,
            chosen_opp=0, chosen_my=0)
        self.assertEqual(n, 2)
        # 兩模式各打各的指定目標（敵傷、己增益），不共用槽位
        self.assertLess(foe.hp, 5)
        self.assertGreater(mine.atk, 2)

    def test_compile_choose_two_and_three(self):
        for text, pick in (
                ("任選2項：回復自己的主戰者2點生命值、抽1張卡片、"
                 "給予敵方主戰者2點傷害。", 2),
                ("任選3項：回復自己的主戰者2點生命值、抽1張卡片、"
                 "給予敵方主戰者2點傷害、抽1張卡片。", 3)):
            comp = C("入場曲 " + text)
            brs = [b for b in comp["branches"] if b.get("choose_group")]
            self.assertTrue(brs, text)
            self.assertTrue(all(b.get("choose_pick") == pick for b in brs))
            self.assertFalse(any(b.get("partial") for b in brs), text)


if __name__ == "__main__":
    unittest.main()
