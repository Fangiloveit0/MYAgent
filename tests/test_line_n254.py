# -*- coding: utf-8 -*-
"""線N254：生成/召喚具名護符策動分支與 target_mode 遺失修正。

原 summon amulet 只認 AMULET_SUMMON_MAP 4 張、_generated_card
護符只認神域的物證；魔女的鍊金釜/海蝕三叉戟/理想鄉‧尼坎赫亞
等策動護符生成後 branches=[]、target_mode=none，legal_mask
永遠不給策動槽（160-164），指定型護符還可無目標打出。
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


def _env():
    e = SVHeadlessEnv([], [], seed=1)
    e.active = 0
    e.cur_pp = [10, 0]
    e.max_pp = [10, 0]
    e.turn = 5
    e.hands = [[], []]
    e.decks = [[{"id": "d", "name": "抽牌", "type": "follower",
                 "cost": 1, "atk": 1, "hp": 1,
                 "effects_v2": {"target_mode": "none",
                                "branches": []}}] * 10, []]
    return e


def _summon(e, name):
    src = {"id": "s", "name": "來源", "type": "spell", "cost": 0,
           "effects_v2": {"target_mode": "none", "branches": [
               {"trigger": "fanfare", "condition_type": "none",
                "actions": [{"action_type": "summon_follower",
                             "filter_type": "amulet",
                             "token_name": name, "value": 0}]}]}}
    e.execute_compiled_branches(src, trigger="fanfare", owner=0)


class TestSummonedAmuletEngage(unittest.TestCase):
    def test_summoned_act_amulet_engage_legal(self):
        for name in ("魔女的鍊金釜", "海蝕三叉戟", "理想鄉‧尼坎赫亞"):
            e = _env()
            _summon(e, name)
            self.assertEqual(len(e.amulet_entities[0]), 1, name)
            branches = e.amulet_entities[0][0]["card"][
                "effects_v2"]["branches"]
            self.assertIn("act", [b["trigger"] for b in branches], name)
            # 召喚不觸發入場曲：fanfare 分支不保留
            self.assertNotIn(
                "fanfare", [b["trigger"] for b in branches], name)
            self.assertEqual(e.get_legal_mask()[160], 1.0, name)

    def test_summoned_map_amulet_unchanged(self):
        e = _env()
        _summon(e, "戰慄的海賊旗")
        ent = e.amulet_entities[0][0]
        self.assertEqual(ent["countdown"], 7)
        self.assertEqual(
            [b["trigger"] for b in ent["card"]["effects_v2"]["branches"]],
            ["spell_played", "last_words"])
        self.assertEqual(e.get_legal_mask()[160], 0.0)

    def test_summoned_shrine_still_act(self):
        e = _env()
        _summon(e, "神域的物證")
        self.assertEqual(e.evidence_count[0], 1)
        self.assertEqual(e.get_legal_mask()[160], 1.0)


class TestGeneratedAmuletIdentity(unittest.TestCase):
    def test_generated_act_amulet_keeps_branches(self):
        e = _env()
        g = e._generated_card(
            {"token_name": "魔女的鍊金釜", "filter_type": "amulet"})
        self.assertEqual((g["type"], g["atk"], g["hp"]),
                         ("amulet", 0, 0))
        self.assertIn(
            "act",
            [b["trigger"] for b in g["effects_v2"]["branches"]])
        e.hands[0] = [g]
        self.assertTrue(e.step(0))
        self.assertEqual(e.get_legal_mask()[160], 1.0)

    def test_generated_targeted_amulet_target_mode(self):
        e = _env()
        g = e._generated_card(
            {"token_name": "海蝕三叉戟", "filter_type": "amulet"})
        self.assertEqual(g["effects_v2"]["target_mode"], "opp_follower")
        e.hands[0] = [g]
        # 無敵從者只有無指定槽（護符無目標仍可打出，
        # 入場曲指定效果落空；原 target_mode 遺失時同樣
        # 只有此槽，差別在有目標時指定槽是否開放）
        self.assertEqual(e.get_legal_mask()[:13].sum(), 1.0)
        self.assertEqual(e.get_legal_mask()[0], 1.0)
        e.boards[1] = [Follower(
            {"id": "x", "name": "敵", "type": "follower",
             "cost": 2, "atk": 2, "hp": 2,
             "effects_v2": {"target_mode": "none", "branches": []}})]
        # 有敵從者時指定槽開放（t=2 敵方首格）
        self.assertEqual(e.get_legal_mask()[2], 1.0)

    def test_generated_unknown_amulet_placeholder(self):
        e = _env()
        g = e._generated_card(
            {"token_name": "不存在的護符", "filter_type": "amulet"})
        self.assertEqual(g["effects_v2"]["branches"], [])


if __name__ == "__main__":
    unittest.main()
