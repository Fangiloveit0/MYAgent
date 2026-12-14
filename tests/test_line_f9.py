# -*- coding: utf-8 -*-
"""線F9：模式選擇（choose_group）全流程稽核。

修正：(1) context_card 未傳入 clone 評估，event_filter
模式整組不執行；(2) 離場 self（謝幕曲）傳 None 使
evolved_only 判定與本體不一致，模式全跳過；
(3) 無目標模式開放與否取決於 branch 順序。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


def _env():
    env = SVHeadlessEnv([], [], seed=9)
    env.hands = [[], []]; env.boards = [[], []]; env.decks = [[], []]
    env.active = 0; env.turn = 5
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.hp = [10, 20]
    return env


class TestF9(unittest.TestCase):
    def test_choose_event_filter_context_card(self):
        env = _env()
        env.decks[0] = [{"name": "x", "type": "spell", "cost": 1}]
        card = {"name": "watcher", "type": "follower", "cost": 2,
                "atk": 2, "hp": 2, "effects_v2": {"branches": [
                    {"trigger": "ally_entered", "choose_group": 1,
                     "event_filter_trait": "妖精",
                     "actions": [{"action_type": "heal", "value": 3}]},
                    {"trigger": "ally_entered", "choose_group": 1,
                     "event_filter_trait": "妖精",
                     "actions": [{"action_type": "draw", "value": 1}]}]}}
        ctx = {"name": "妖精", "type": "follower", "cost": 1,
               "atk": 1, "hp": 1, "tribes": ["妖精"]}
        n = env.execute_compiled_branches(
            card, trigger="ally_entered", owner=0, context_card=ctx)
        self.assertEqual(n, 1)  # 只執行一個模式
        self.assertTrue(env.hp[0] == 13 or len(env.hands[0]) == 1)

    def test_choose_evolved_last_words_off_board(self):
        env = _env()
        f = Follower({"name": "dead", "type": "follower", "cost": 2,
                      "atk": 2, "hp": 2, "keywords": [],
                      "effects_v2": {"branches": []}})
        f.evolved = True
        card = {"name": "dead", "type": "follower", "cost": 2,
                "atk": 2, "hp": 2, "effects_v2": {"branches": [
                    {"trigger": "last_words", "choose_group": 1,
                     "evolved_only": True,
                     "actions": [{"action_type": "heal", "value": 5}]},
                    {"trigger": "last_words", "choose_group": 1,
                     "actions": [{"action_type": "heal", "value": 1}]}]}}
        n = env.execute_compiled_branches(
            card, trigger="last_words", owner=0, self_follower=f)
        self.assertEqual(n, 1)
        self.assertEqual(env.hp[0], 15)  # 進化形態模式

    def test_untargeted_alt_order_independent(self):
        for branches in (
                [{"trigger": "fanfare", "choose_group": 1, "actions": [
                    {"action_type": "destroy_opp_follower",
                     "target": "chosen_opp_follower"}]},
                 {"trigger": "fanfare", "choose_group": 1, "actions": [
                     {"action_type": "draw", "value": 1}]}],
                [{"trigger": "fanfare", "choose_group": 1, "actions": [
                    {"action_type": "draw", "value": 1}]},
                 {"trigger": "fanfare", "choose_group": 1, "actions": [
                     {"action_type": "destroy_opp_follower",
                      "target": "chosen_opp_follower"}]}]):
            env = _env()
            spell = {"name": "s", "type": "spell", "cost": 1,
                     "target": "opp_follower",
                     "effects_v2": {"branches": branches}}
            env.hands[0] = [spell]
            # 無敵從者時仍可選無目標模式打出
            self.assertEqual(env.get_legal_mask()[0], 1.0)

    def test_choose_only_one_and_condition_gate(self):
        env = _env()
        card = {"name": "x", "type": "spell", "cost": 1,
                "effects_v2": {"branches": [
                    {"trigger": "fanfare", "choose_group": 1,
                     "condition_type": "combo",
                     "condition_threshold": 99,
                     "actions": [{"action_type": "heal", "value": 9}]},
                    {"trigger": "fanfare", "choose_group": 1,
                     "actions": [{"action_type": "heal", "value": 2}]}]}}
        n = env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        self.assertEqual(n, 1)
        self.assertEqual(env.hp[0], 12)


if __name__ == "__main__":
    unittest.main()
