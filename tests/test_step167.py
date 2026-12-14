# -*- coding: utf-8 -*-
"""Step167：copy/summon_from_destroyed 已破壞池稽核。

卡文皆「本次對戰中自己已被破壞的從者/護符卡」（10803110
雅卡、10871130 吉爾克、10663210 天書、10664110 坎蒂瑪、
10903210 監獄）。舊 _graveyard_pool 誤用 graveyard_cards
墓地身分池：捨棄、融合素材、燒牌、已使用法術皆在其中，
可被複製/召喚，與「已被破壞」不符（Step136 只修亡者召還
reanimate 的 destroyed_followers，本路徑未跟上，且護符
無已破壞池）。修：新增 destroyed_cards（從者+護符），
只由真破壞漏斗登記，_graveyard_pool 改讀此池。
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


def _card(name="卡", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 2,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _env():
    env = SVHeadlessEnv([], [], seed=167)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(20)],
                 [_card(f"敵牌庫{i}") for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


def _copy_card():
    return _card("複製卡", branches=[{"trigger": "fanfare", "actions": [
        {"action_type": "copy_from_destroyed", "value": 1,
         "filter_type": "follower"}]}])


def _summon_amulet_card():
    return _card("召喚卡", branches=[{"trigger": "fanfare", "actions": [
        {"action_type": "summon_from_destroyed", "value": 1,
         "filter_type": "amulet", "filter_cost_max": 2,
         "filter_last_words": True}]}])


class TestStep167DestroyedPool(unittest.TestCase):
    def test_discarded_follower_not_copied(self):
        env = _env()
        env.hands[0] = [_card("被捨棄者")]
        env._discard_card_at(0, 0)
        self.assertEqual(
            [c["name"] for c in env.graveyard_cards[0]], ["被捨棄者"])
        self.assertEqual(env.destroyed_cards[0], [])
        env.execute_compiled_branches(_copy_card(), "fanfare", owner=0)
        self.assertEqual(env.hands[0], [])

    def test_burned_and_played_spell_not_in_pool(self):
        env = _env()
        # 燒牌/已用法術只進墓地身分，不入已破壞池
        env.graveyard_cards[0] = [
            _card("燒掉的從者"), _card("用過的法術", type="spell")]
        env.graveyard[0] = 2
        env.execute_compiled_branches(_copy_card(), "fanfare", owner=0)
        self.assertEqual(env.hands[0], [])

    def test_destroyed_follower_copied(self):
        env = _env()
        f = Follower(_card("戰死者", atk=3, hp=3), summon_sick=False)
        env.boards[0] = [f]
        env._damage_follower(0, f, 99)
        env._cleanup_dead_followers(0)
        self.assertEqual(
            [c["name"] for c in env.destroyed_cards[0]], ["戰死者"])
        env.execute_compiled_branches(_copy_card(), "fanfare", owner=0)
        self.assertEqual([c["name"] for c in env.hands[0]], ["戰死者"])
        # 複製不移除紀錄，可再複製
        env.execute_compiled_branches(_copy_card(), "fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 2)
        self.assertEqual(len(env.destroyed_cards[0]), 1)

    def test_destroyed_amulet_summoned_discarded_not(self):
        env = _env()
        lw = [{"trigger": "last_words", "actions": [
            {"action_type": "draw", "value": 1}]}]
        # 被捨棄的謝幕曲護符：不入池
        env.hands[0] = [_card("被捨棄護符", type="amulet", cost=1,
                               atk=0, hp=0, branches=lw)]
        env._discard_card_at(0, 0)
        env.execute_compiled_branches(
            _summon_amulet_card(), "fanfare", owner=0)
        self.assertEqual(env.amulet_entities[0], [])
        # 真被破壞的護符：入池並可召喚
        dead = _card("被破壞護符", type="amulet", cost=2,
                     atk=0, hp=0, branches=lw)
        ent = {"card": dead, "countdown": None}
        env.amulet_entities[0] = [ent]
        env.amulet_count[0] = 1
        self.assertTrue(env._destroy_amulet_entity(0, ent))
        self.assertEqual(
            [c["name"] for c in env.destroyed_cards[0]], ["被破壞護符"])
        env.execute_compiled_branches(
            _summon_amulet_card(), "fanfare", owner=0)
        self.assertEqual(len(env.amulet_entities[0]), 1)
        self.assertEqual(
            env.amulet_entities[0][0]["card"]["name"], "被破壞護符")

    def test_countdown_expiry_amulet_in_pool(self):
        env = _env()
        lw = [{"trigger": "last_words", "actions": [
            {"action_type": "draw", "value": 1}]}]
        ent = {"card": _card("倒數護符", type="amulet", cost=1,
                             atk=0, hp=0, branches=lw),
               "countdown": 1}
        env.amulet_entities[0] = [ent]
        env.amulet_count[0] = 1
        env.execute_compiled_branches(
            _card("x", branches=[{"trigger": "fanfare", "actions": [
                {"action_type": "adjust_countdown", "value": -1}]}]),
            "fanfare", owner=0)
        self.assertEqual(env.amulet_entities[0], [])
        self.assertEqual(
            [c["name"] for c in env.destroyed_cards[0]], ["倒數護符"])

    def test_clone_carries_pool_independently(self):
        env = _env()
        env.destroyed_cards[0] = [_card("戰死者")]
        clone = env.clone()
        clone.destroyed_cards[0].append(_card("另一名"))
        self.assertEqual(len(env.destroyed_cards[0]), 1)
        self.assertEqual(len(clone.destroyed_cards[0]), 2)


if __name__ == "__main__":
    unittest.main()
