# -*- coding: utf-8 -*-
"""Step184：「每自己回合限1次」(once_per_turn) 稽核。

現行覆寫 4 筆（10812110 太古妖精‧露芙蕊、10814120
永恆冰晶‧蒂亞、10822110 越獄逃脫‧卡婕、11021120
珠寶淑女）卡文皆「每個自己的回合僅限1次」。舊版兩洞：
(1) 以 (owner, 卡名, trigger, seq, id(br)) 為鍵，兩張
同名複本共用 effects_v2 模板時互相擋下，只發動1次
（應各自1次）；(2) 敵方回合 self_buffed 亦誤觸發動，
且自己回合開始重置後同輪可再發動一次。
修：從者以實例 once_used_branches 集合判定（clone 跟隨、
持有者回合開始清空、新實例重新計算）；敵方回合不發動
亦不消耗；無 self_follower 者以卡實體 id 為鍵。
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


def _card(name="珠寶淑女"):
    return {"id": name, "name": name, "type": "follower",
            "cost": 3, "atk": 3, "hp": 3, "keywords": [],
            "target": "none",
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": [
                               {"trigger": "spell_played",
                                "once_per_turn": True,
                                "actions": [{
                                    "action_type": "dmg_face",
                                    "value": 2,
                                    "target": "opp_leader"}]}]}}


def _filler(i):
    return {"id": f"d{i}", "name": f"牌庫{i}", "type": "follower",
            "cost": 1, "atk": 1, "hp": 1, "keywords": [],
            "target": "none",
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": []}}


def _env(active=0):
    env = SVHeadlessEnv([], [], seed=184)
    env.hands = [[], []]
    env.decks = [[_filler(i) for i in range(20)],
                 [_filler(i) for i in range(20)]]
    env.boards = [[], []]
    env.active = active
    env.turn = 5
    env.max_pp = [5, 5]
    env.cur_pp = [5, 5]
    env.hp = [20, 20]
    return env


def _fire(env, f, owner=0):
    env.execute_compiled_branches(
        f.card_data, "spell_played", owner=owner, self_follower=f)


class TestOncePerTurn(unittest.TestCase):
    def test_two_copies_each_trigger_once(self):
        env = _env()
        card = _card()  # 兩複本共用同一模板 dict（實機路徑）
        a = Follower(card, summon_sick=False)
        b = Follower(card, summon_sick=False)
        env.boards[0] = [a, b]
        _fire(env, a)
        _fire(env, b)
        self.assertEqual(env.hp[1], 16)  # 各自1次，共4傷
        _fire(env, a)
        _fire(env, b)
        self.assertEqual(env.hp[1], 16)  # 同回合第二次皆擋下

    def test_opp_turn_does_not_trigger_or_consume(self):
        env = _env(active=1)
        f = Follower(_card(), summon_sick=False)
        env.boards[0] = [f]
        _fire(env, f)  # 敵方回合：不發動
        self.assertEqual(env.hp[1], 20)
        env.step(158)  # 敵方結束，我方回合開始
        self.assertEqual(env.active, 0)
        _fire(env, f)
        self.assertEqual(env.hp[1], 18)  # 自己回合正常1次
        _fire(env, f)
        self.assertEqual(env.hp[1], 18)

    def test_resets_at_owner_next_turn(self):
        env = _env()
        f = Follower(_card(), summon_sick=False)
        env.boards[0] = [f]
        _fire(env, f)
        self.assertEqual(env.hp[1], 18)
        env.step(158)  # 我方結束，敵方回合
        _fire(env, f)
        self.assertEqual(env.hp[1], 18)  # 敵回合不發動
        env.step(158)  # 敵方結束，我方新回合
        _fire(env, f)
        self.assertEqual(env.hp[1], 16)  # 重置後再發動1次

    def test_clone_keeps_used_state(self):
        env = _env()
        f = Follower(_card(), summon_sick=False)
        env.boards[0] = [f]
        _fire(env, f)
        self.assertEqual(env.hp[1], 18)
        clone = env.clone()
        cf = clone.boards[0][0]
        clone.execute_compiled_branches(
            cf.card_data, "spell_played", owner=0, self_follower=cf)
        self.assertEqual(clone.hp[1], 18)  # clone 不重置已用狀態

    def test_new_instance_can_trigger_again(self):
        env = _env()
        card = _card()
        f = Follower(card, summon_sick=False)
        env.boards[0] = [f]
        _fire(env, f)
        self.assertEqual(env.hp[1], 18)
        g = Follower(card, summon_sick=False)  # 複製/重打的新實例
        env.boards[0].append(g)
        _fire(env, g)
        self.assertEqual(env.hp[1], 16)


if __name__ == "__main__":
    unittest.main(verbosity=2)
