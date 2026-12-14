# -*- coding: utf-8 -*-
"""Step111 A 組測試草稿（未執行，僅供協調員寫入 tests/test_step111_a*.py 時參考）。

覆蓋 REPORT_A.md 的 F1（效果抽牌牌庫空判負、手牌滿燒牌進墓地）
與 F3（紋章倒數改在回合開始觸發後才扣）。預期皆以官方規則為準：
- shadowverse.gg 術語表 Deck：「If you must draw a card when your deck
  is empty, you lose the match.」
- 官方中文規則頁手牌段：「從第 10 張開始，最後所抽取的卡片將會
  被棄置於墓場。」https://shadowverse-wb.com/cht/system/cardbattle/battle/
- 紋章順序：STEP103_REPORT.md:91（11064110 倒數 1 應發動、11012310
  倒數 2 應發動 2 次）。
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
                           "is_earth_sigil": False, "branches": []}}


def _env():
    env = SVHeadlessEnv([], [], seed=111)
    env.hands = [[], []]
    env.decks = [[_card("牌庫%d" % i) for i in range(10)],
                 [_card("敵牌庫%d" % i) for i in range(10)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


def _emblem(countdown, value=1):
    """回合開始時打臉 value 點、倒數 countdown 的測試用紋章。"""
    return {
        "id": "emblem", "name": "紋章：測試", "type": "amulet",
        "cost": 0, "atk": 0, "hp": 0, "keywords": [],
        "effects_v2": {
            "target_mode": "none", "keywords": [], "is_emblem": True,
            "branches": [{
                "trigger": "start_of_turn",
                "condition_type": "none", "condition_threshold": 0,
                "actions": [{"action_type": "dmg_face", "value": value,
                             "secondary_value": 0, "keyword": "",
                             "target": ""}]}]},
        "countdown": countdown}


class TestStep111AEffectDrawDeckOut(unittest.TestCase):
    def test_effect_draw_empty_deck_loses(self):
        env = _env()
        env.decks[0] = []
        drawn = env._draw_cards(0, 1)
        self.assertEqual(drawn, [])
        self.assertEqual(env.hp[0], 0)

    def test_effect_draw_partial_then_loses(self):
        env = _env()
        env.decks[0] = [_card("最後一張")]
        drawn = env._draw_cards(0, 2)
        self.assertEqual(len(drawn), 1)
        self.assertEqual(env.hp[0], 0)

    def test_zero_draw_does_not_kill(self):
        env = _env()
        env.decks[0] = []
        env._draw_cards(0, 0)
        self.assertEqual(env.hp[0], 20)


class TestStep111AHandFullBurn(unittest.TestCase):
    def test_hand_full_effect_draw_burns_to_destroyed_zone(self):
        env = _env()
        env.hands[0] = [_card("手牌%d" % i) for i in range(9)]
        env.decks[0] = [_card("燒掉的牌")]
        drawn = env._draw_cards(0, 1)
        self.assertEqual(drawn, [])
        self.assertEqual(len(env.hands[0]), 9)
        self.assertEqual(len(env.decks[0]), 0)
        # Step196：燒牌進燒牌區，不計墓地/影子
        self.assertEqual(env.graveyard[0], 0)
        self.assertEqual(env.burned_cards[0][0]["name"], "燒掉的牌")

    def test_hand_full_turn_start_draw_burns_to_burned_zone(self):
        env = _env()
        env.hands[1] = [_card("手牌%d" % i) for i in range(9)]
        env.decks[1] = [_card("燒掉的牌")]
        env.step(158)  # 先攻結束回合，後攻回合開始抽牌
        self.assertEqual(env.active, 1)
        self.assertEqual(len(env.hands[1]), 9)
        self.assertEqual(len(env.decks[1]), 0)
        self.assertEqual(env.graveyard[1], 0)
        self.assertEqual(len(env.burned_cards[1]), 1)

    def test_hand_full_turn_start_draw_empty_deck_loses(self):
        env = _env()
        env.hands[1] = [_card("手牌%d" % i) for i in range(9)]
        env.decks[1] = []
        env.step(158)
        self.assertEqual(env.hp[1], 0)
        self.assertTrue(env.done)


class TestStep111AEmblemCountdownOrder(unittest.TestCase):
    def test_emblem_countdown_1_fires_once(self):
        # 對照 11064110：倒數 1 紋章在持有者下回合開始應發動 1 次再過期。
        env = _env()
        env.emblems[0].append(_emblem(1))
        env.step(158)  # 後攻回合
        env.step(158)  # 先攻第 8 回合開始
        self.assertEqual(env.active, 0)
        self.assertEqual(env.hp[1], 19)
        self.assertEqual(env.emblems[0], [])

    def test_emblem_countdown_2_fires_twice(self):
        # 對照 11012310：倒數 2 紋章應在兩個持有者回合開始各發動 1 次。
        env = _env()
        env.emblems[0].append(_emblem(2))
        env.step(158)
        env.step(158)  # 先攻第 8 回合開始：第 1 次發動
        self.assertEqual(env.hp[1], 19)
        self.assertEqual(len(env.emblems[0]), 1)
        self.assertEqual(env.emblems[0][0]["countdown"], 1)
        env.step(158)
        env.step(158)  # 先攻第 9 回合開始：第 2 次發動後過期
        self.assertEqual(env.hp[1], 18)
        self.assertEqual(env.emblems[0], [])


class TestStep111ARegressionPins(unittest.TestCase):
    def test_countdown_amulet_still_expires(self):
        # 回歸釘選（A11）：倒數 1 護符於持有者下回合開始歸零、
        # 謝幕曲抽 1 張（同 tests/test_step72b.py 既有測試）。
        env = _env()
        amulet = _card("倒數符", cost=1)
        amulet["type"] = "amulet"
        amulet["countdown"] = 1
        amulet["effects_v2"]["branches"] = [{
            "trigger": "last_words", "condition_type": "none",
            "condition_threshold": 0,
            "actions": [{"action_type": "draw", "value": 1,
                         "secondary_value": 0, "keyword": "",
                         "target": ""}]}]
        env.hands[0] = [amulet]
        env.step(0)  # 打出護符
        self.assertEqual(env.amulet_count[0], 1)
        self.assertEqual(env.amulet_entities[0][0]["countdown"], 1)
        env.step(158)  # 後攻回合：護符不歸零
        self.assertEqual(env.amulet_count[0], 1)
        env.step(158)  # 先攻第 8 回合開始：倒數歸零、謝幕曲抽牌
        self.assertEqual(env.amulet_count[0], 0)
        self.assertEqual(env.amulet_entities[0], [])
        self.assertEqual(env.graveyard[0], 0)  # Step194 護符不計墓地
        self.assertEqual(len(env.hands[0]), 2)  # 回合抽牌 1 + 謝幕曲抽牌 1

    def test_extra_pp_windows(self):
        # 回歸釘選（A08）：後攻第 5 回合前／第 6 回合後各可用 1 次。
        env = _env()
        env.active = 1
        env.turn = 5
        self.assertEqual(env.get_legal_mask()[157], 1.0)
        env.step(157)
        self.assertTrue(env.extra_pp_used[0])
        self.assertEqual(env.get_legal_mask()[157], 0.0)
        env.turn = 6
        self.assertEqual(env.get_legal_mask()[157], 1.0)
        env.step(157)
        self.assertTrue(env.extra_pp_used[1])
        self.assertEqual(env.get_legal_mask()[157], 0.0)


if __name__ == "__main__":
    unittest.main()
