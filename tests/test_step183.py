# -*- coding: utf-8 -*-
"""Step183：「本回合」計數器跨敵方回合外洩稽核。

combo_count / rally_this_turn / drawn_this_turn（貪婪）/
amulet_acted_this_turn / evidence_acted_this_turn 原只在
結束回合者（p）回合結束時清 p 自己，敵方回合中發生的
抽牌/連携/策動會累積到自己下一回合：敵方回合抽 2 張
＋回合抽 1 張使貪婪在只抽 1 張的新回合誤判成立。
修：回合切換時（回合結束觸發之後、下一回合抽牌之前）
雙方一併歸零；感知層 rally_this_turn 同步。
另先攻開局第 5 張為回合抽牌，計入 drawn_this_turn
（後攻回合抽牌走 _draw_cards 本就計入）。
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

from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _card(name="卡", cost=1):
    return {"id": name, "name": name, "type": "follower",
            "cost": cost, "atk": 1, "hp": 1, "keywords": [],
            "target": "none",
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": []}}


def _env(active=1):
    env = SVHeadlessEnv([], [], seed=183)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(20)],
                 [_card(f"敵牌庫{i}") for i in range(20)]]
    env.boards = [[], []]
    env.active = active
    env.turn = 5
    env.max_pp = [5, 5]
    env.cur_pp = [5, 5]
    return env


class TestThisTurnCounters(unittest.TestCase):
    def test_opp_turn_draws_do_not_leak_into_avarice(self):
        env = _env(active=1)
        env._draw_cards(0, 2)  # 敵方回合中我方抽 2
        self.assertEqual(env.drawn_this_turn[0], 2)
        env.step(158)  # 敵方結束，我方回合開始抽 1
        self.assertEqual(env.active, 0)
        self.assertEqual(env.drawn_this_turn, [1, 0])
        self.assertFalse(env._condition_met(
            {"condition_type": "avarice",
             "condition_threshold": 2}, 0, _card()))
        env._draw_cards(0, 1)  # 本回合再抽 1 才成立
        self.assertTrue(env._condition_met(
            {"condition_type": "avarice",
             "condition_threshold": 2}, 0, _card()))

    def test_all_this_turn_counters_reset_both_sides(self):
        env = _env(active=1)
        env.combo_count = [3, 2]
        env.rally_this_turn = [2, 1]
        env.amulet_acted_this_turn = [1, 1]
        env.evidence_acted_this_turn = [1, 0]
        env.step(158)
        self.assertEqual(env.combo_count, [0, 0])
        self.assertEqual(env.rally_this_turn, [0, 0])
        self.assertEqual(env.amulet_acted_this_turn, [0, 0])
        self.assertEqual(env.evidence_acted_this_turn, [0, 0])

    def test_end_of_turn_triggers_still_see_counters(self):
        # 回合結束觸發在重置之前結算，仍讀到本回合數值
        env = _env(active=0)
        env.drawn_this_turn = [2, 0]
        card = _card("回合結束貪婪")
        card["effects_v2"]["branches"] = [{
            "trigger": "end_of_turn",
            "condition_type": "avarice",
            "condition_threshold": 2,
            "actions": [{"action_type": "heal", "value": 2,
                         "target": "my_leader",
                         "secondary_value": 0, "keyword": ""}]}]
        from module_2_simulator import Follower
        env.boards[0] = [Follower(card)]
        env.hp[0] = 10
        env.step(158)
        self.assertEqual(env.hp[0], 12)
        self.assertEqual(env.drawn_this_turn, [0, 1])

    def test_opening_first_player_turn_draw_counts(self):
        deck = [_card(f"卡{i}") for i in range(40)]
        env = SVHeadlessEnv(list(deck), list(deck), seed=183)
        self.assertEqual(len(env.hands[0]), 5)
        self.assertEqual(env.drawn_this_turn, [1, 0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
