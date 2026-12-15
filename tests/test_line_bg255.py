# -*- coding: utf-8 -*-
"""線BG255：敵方回合開始/敵方使用法術手牌監視建模。

原 compile 全抑制 unsupported、sim 無分派：手牌中敵方回合
開始/結束、敵方使用法術/卡片，及場上敵方使用法術/卡片
監視皆漏發。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
           "pytesseract", "keyboard", "win32gui", "win32ui",
           "win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import Follower, SVHeadlessEnv  # noqa


def _card(name, cost=1, ctype="follower", branches=None):
    return {"id": name, "name": name, "type": ctype, "cost": cost,
            "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"target_mode": "none",
                           "branches": branches or []}}


def _heal_branch(trigger):
    return {"trigger": trigger, "condition_type": "none",
            "actions": [{"action_type": "heal", "value": 1}]}


class TestCompile(unittest.TestCase):
    def test_triggers(self):
        cases = [
            ("手牌中，敵方回合開始時，回復自己的主戰者1點生命。",
             "hand_opp_start_of_turn"),
            ("手牌中，敵方的回合結束時，回復自己的主戰者1點生命。",
             "hand_opp_end_of_turn"),
            ("手牌中，敵方使用法術時，回復自己的主戰者1點生命。",
             "hand_opp_spell_played"),
            ("手牌中，對手使用卡片時，回復自己的主戰者1點生命。",
             "hand_opp_card_played"),
            ("敵方使用法術時，回復自己的主戰者1點生命。",
             "opp_spell_played"),
            ("敵方使用卡片時，回復自己的主戰者1點生命。",
             "opp_card_played"),
        ]
        for text, trig in cases:
            r = C(text, "測試", "follower")
            self.assertIn(trig, [b.get("trigger")
                                 for b in r["branches"]], text)


class TestSim(unittest.TestCase):
    def _env(self):
        env = SVHeadlessEnv([], [], seed=255)
        env.hands = [[], []]; env.boards = [[], []]
        env.decks = [[_card(f"牌{i}") for i in range(10)],
                     [_card(f"敵牌{i}") for i in range(10)]]
        env.active = 0; env.cur_pp = [10, 10]
        env.max_pp = [10, 10]; env.ep = [2, 2]; env.sep = [2, 2]
        env.turn = 8; env.hp = [20, 19]
        return env

    def test_hand_opp_spell_only_on_spell(self):
        env = self._env()
        env.hands[1] = [_card("監視者", 5, branches=[
            _heal_branch("hand_opp_spell_played")])]
        env.hands[0] = [_card("從者卡")]
        self.assertTrue(env.step(0))
        self.assertEqual(env.hp[1], 19)  # 從者不觸發法術監視
        env.hands[0] = [_card("法術卡", ctype="spell")]
        self.assertTrue(env.step(0))
        self.assertEqual(env.hp[1], 20)

    def test_board_opp_spell_watcher(self):
        env = self._env()
        env.boards[1] = [Follower(_card("場上監視", branches=[
            _heal_branch("opp_spell_played")]))]
        env.hands[0] = [_card("法術卡", ctype="spell")]
        self.assertTrue(env.step(0))
        self.assertEqual(env.hp[1], 20)

    def test_hand_opp_start_of_turn(self):
        env = self._env()
        env.hands[1] = [_card("監視者", 5, branches=[
            _heal_branch("hand_opp_start_of_turn")])]
        # 玩家1結束回合 -> 玩家0回合開始，監視者視角敵方開始
        env.active = 1
        self.assertTrue(env.step(158))
        self.assertEqual(env.active, 0)
        self.assertEqual(env.hp[1], 20)

    def test_hand_opp_end_of_turn(self):
        env = self._env()
        env.hands[1] = [_card("監視者", 5, branches=[
            _heal_branch("hand_opp_end_of_turn")])]
        self.assertTrue(env.step(158))  # 玩家0結束
        self.assertEqual(env.hp[1], 20)


if __name__ == "__main__":
    unittest.main()
