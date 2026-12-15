# -*- coding: utf-8 -*-
"""線CB255：tribes[20]=Anathema/アナテマ/弒滅者 登錄。

證據：BS255 官方 CardList API 實測 10711310/10712310
縮小憂慮/10713310 擴大惡意 tribes [20]；Shadowverse Wiki
Anathema 清單含 Cognitive Shift/Minimized Anxiety/
Magnified Malice。cht 卡名アナテマ一致譯弒滅者。
Luminous cht 標籤查無原文，不登錄臆測候選。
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


class TestAnathemaTribe20(unittest.TestCase):
    def test_spell_without_trait_in_name_matches_by_tribe(self):
        # 縮小憂慮/擴大惡意卡名不含弒滅者，靠 tribes[20]
        for name in ("縮小憂慮", "擴大惡意"):
            card = {"name": name, "tribes": [20]}
            self.assertTrue(SVHeadlessEnv._trait_ok(card, "弒滅者"))
            self.assertTrue(SVHeadlessEnv._trait_ok(card, "アナテマ"))
            self.assertTrue(SVHeadlessEnv._trait_ok(card, "Anathema"))

    def test_non_anathema_not_matched(self):
        card = {"name": "縮小憂慮", "tribes": [21]}
        self.assertFalse(SVHeadlessEnv._trait_ok(card, "弒滅者"))
        card = {"name": "普通法術", "tribes": [0]}  # BH255 明示[]權威
        self.assertFalse(SVHeadlessEnv._trait_ok(card, "Anathema"))

    def test_name_fallback_still_works(self):
        card = {"name": "統音的弒滅者‧吉露塔利亞", "tribes": [0]}
        self.assertTrue(SVHeadlessEnv._trait_ok(card, "弒滅者"))

    def test_luminous_cht_not_guessed(self):
        # cht 標籤未查證：光輝/聖騎士不得靠 tribe 3 命中
        card = {"name": "無名騎士", "tribes": [3]}
        self.assertFalse(SVHeadlessEnv._trait_ok(card, "光輝"))
        self.assertFalse(SVHeadlessEnv._trait_ok(card, "聖騎士"))

    def test_existing_traits_unchanged(self):
        self.assertTrue(SVHeadlessEnv._trait_ok(
            {"name": "x", "tribes": [13]}, "式神"))
        self.assertTrue(SVHeadlessEnv._trait_ok(
            {"name": "x", "tribes": [21]}, "證據"))


if __name__ == "__main__":
    unittest.main()
