# -*- coding: utf-8 -*-
"""CI255：Luminous（tribes=3）cht 特徵標籤查證。

官方 CardList API（/web/CardList/cardList，帶 Lang: cht
header）實測 2026-12-15：tribe_names {"3": "魯米那斯"}，
10122110 統率的魯米那斯騎士/10122130 勇猛的魯米那斯槍士/
10121130 救援的魯米那斯治療師‧琍菈菈/10122120 卓越的
魯米那斯法師皆 tribes [3]。同回應 tribe_names 全表與
_TRAIT_TRIBES 既有登錄逐一吻合（士兵2/雷維翁4/妖精5/
死者6/土之印8/馬納歷亞11/巨像12/式神13/創造物14/
人偶15/海洋17/財寶18/獵境者19/弒滅者20/證據21）。
英/日名 Luminous/ルミナス由 BS255 登錄，本線只補 cht。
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


def _card(name, tribes):
    return {"name": name, "tribes": tribes}


class TestLuminousChtLabel(unittest.TestCase):
    def test_cht_label_hits_by_tribe(self):
        # 名稱不含魯米那斯也靠 tribes [3] 命中
        self.assertTrue(SVHeadlessEnv._trait_ok(
            _card("某騎士", [3]), "魯米那斯"))
        for name in ("統率的魯米那斯騎士", "勇猛的魯米那斯槍士",
                     "救援的魯米那斯治療師‧琍菈菈",
                     "卓越的魯米那斯法師"):
            self.assertTrue(SVHeadlessEnv._trait_ok(
                _card(name, [3]), "魯米那斯"))

    def test_non_tribe3_not_hit(self):
        self.assertFalse(SVHeadlessEnv._trait_ok(
            _card("某騎士", [2]), "魯米那斯"))
        self.assertFalse(SVHeadlessEnv._trait_ok(
            _card("某騎士", []), "魯米那斯"))

    def test_name_fallback_unchanged(self):
        self.assertTrue(SVHeadlessEnv._trait_ok(
            _card("統率的魯米那斯騎士", [0]), "魯米那斯"))

    def test_guessed_candidates_not_registered(self):
        # 光輝/聖騎士/盧米納斯非官方標籤，不靠 tribe 3 命中
        for guess in ("光輝", "聖騎士", "盧米納斯"):
            self.assertFalse(SVHeadlessEnv._trait_ok(
                _card("某騎士", [3]), guess))

    def test_existing_traits_unchanged(self):
        self.assertTrue(SVHeadlessEnv._trait_ok(
            _card("某卡", [2]), "士兵"))
        self.assertTrue(SVHeadlessEnv._trait_ok(
            _card("某卡", [13]), "式神"))
        self.assertFalse(SVHeadlessEnv._trait_ok(
            _card("某卡", [3]), "士兵"))


if __name__ == "__main__":
    unittest.main()
