# -*- coding: utf-8 -*-
"""線AQ254：亡者召還費用層/已破壞池/墓地互動稽核。

官方定義（Cygames 職業說明/GameWith 亡者召還機制）：
召還本場已被破壞、原始費用<=N 的最高費用層己方從者複本，
同層隨機（依被破壞張數加權），複本獲得「死者」特徵；
放逐/捨棄不入池，墓地數不消耗。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
           "pytesseract", "keyboard", "win32gui", "win32ui",
           "win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import Follower, SVHeadlessEnv  # noqa


def _card(name="卡", cost=2, atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower",
            "cost": cost, "atk": atk, "hp": hp, "keywords": [],
            "target": "none",
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _env():
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(20)],
                 [_card(f"敵牌庫{i}") for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


def _reanimate(env, n, times=1):
    card = _card("亡召法術", cost=1, atk=0, hp=0, branches=[{
        "trigger": "fanfare", "condition_type": "none",
        "actions": [{"action_type": "reanimate", "value": n,
                     "secondary_value": times, "keyword": "",
                     "target": ""}]}])
    card["type"] = "spell"
    env.execute_compiled_branches(card, trigger="fanfare", owner=0)


class TestReanimateAQ254(unittest.TestCase):
    def test_reanimated_gains_departed_trait_keeps_own(self):
        env = _env()
        env.destroyed_followers[0] = [
            _card("士兵騎士", cost=2, tribes=[2],
                  _entered_field=True)]
        _reanimate(env, 2)
        f = env.boards[0][0]
        self.assertIn(6, f.card_data["tribes"])   # 死者
        self.assertIn(2, f.card_data["tribes"])   # 原特徵保留
        self.assertTrue(env._trait_ok(f.card_data, "死者"))
        # 池中原紀錄不被污染
        self.assertEqual(env.destroyed_followers[0][0]["tribes"], [2])

    def test_departed_enter_watcher_fires(self):
        # 卡戎型：自己死者從者進場時回復（event_filter_trait）
        env = _env()
        env.hp = [10, 20]
        watcher = _card("監視者", cost=5, atk=4, hp=4, branches=[{
            "trigger": "ally_follower_entered", "condition_type": "none",
            "event_filter_trait": "死者",
            "actions": [{"action_type": "heal", "value": 3,
                         "secondary_value": 0, "keyword": "",
                         "target": ""}]}])
        env.boards[0] = [Follower(watcher)]
        env.destroyed_followers[0] = [
            _card("普通騎士", cost=2, _entered_field=True)]
        _reanimate(env, 2)
        self.assertEqual(env.hp[0], 13)

    def test_base_cost_tier_ignores_discount(self):
        # 印刷5費減費打出後被破壞：亡者召還_2 不得拉它
        env = _env()
        env.destroyed_followers[0] = [
            _card("五費", cost=5, cost_reduction=3,
                  _entered_field=True),
            _card("二費", cost=2, _entered_field=True)]
        _reanimate(env, 2)
        self.assertEqual([f.name for f in env.boards[0]], ["二費"])

    def test_graveyard_not_consumed_and_repeatable(self):
        env = _env()
        env.graveyard[0] = 3
        env.destroyed_followers[0] = [
            _card("二費", cost=2, _entered_field=True)]
        _reanimate(env, 2, times=2)
        self.assertEqual([f.name for f in env.boards[0]],
                         ["二費", "二費"])
        self.assertEqual(env.graveyard[0], 3)
        self.assertEqual(len(env.destroyed_followers[0]), 1)

    def test_reanimated_fanfare_not_triggered(self):
        env = _env()
        dead = _card("入場曲者", cost=2, _entered_field=True,
                     branches=[{
                         "trigger": "fanfare",
                         "condition_type": "none",
                         "actions": [{
                             "action_type": "dmg_face", "value": 3,
                             "secondary_value": 0, "keyword": "",
                             "target": "opp_leader"}]}])
        env.destroyed_followers[0] = [dead]
        hp0 = env.hp[1]
        _reanimate(env, 2)
        self.assertEqual(env.hp[1], hp0)
        self.assertEqual(len(env.boards[0]), 1)


if __name__ == "__main__":
    unittest.main()
