# -*- coding: utf-8 -*-
"""線KV255：弱勢牌組偏科分析——synthetic 卡名正規化。

Nai 主流專用截圖：Midrange Abyss 76% 居首、Amulet Havencraft
25-31% 墊底、Spellboost Runecraft CR953。逐張核對兩弱套
override：全有覆寫、無 needs_llm（陽光耳飾 [近似] 為手牌指定
啟發式定版），關鍵機制（倒數/策動/謝幕曲/魔力增幅計數與
減費）分支齊全。真 bug 在稽核 synthetic 模式：牌表日文名與
override 名差「・/＆/&」精確比對漏配，Spellboost 17/40 張
變空效果（Abyss 23/40、Amulet 0/40），synthetic 統計失真。
修 load_synthetic_decks 卡名正規化比對。
"""
import os
import sys
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)

import invariant_audit as ia  # noqa: E402


class TestKv255(unittest.TestCase):
    def test_weak_decks_no_empty_effects(self):
        decks = dict(ia.load_synthetic_decks())
        for name in ("10_spellboost_runecraft",
                     "14_amulet_havencraft",
                     "06_midrange_abysscraft"):
            empty = [c["name"] for c in decks[name]
                     if not c["effects_v2"].get("branches")]
            self.assertEqual(empty, [], name)

    def test_dotless_names_matched(self):
        decks = dict(ia.load_synthetic_decks())
        by_name = {}
        for c in decks["10_spellboost_runecraft"]:
            by_name.setdefault(c["name"], c)
        # 牌表無「・」名須配到 override 真效果
        for name in ("歩む《愚者》リンクル", "明越花アラ",
                     "恩愛の大地テトラ&ラティカ"):
            self.assertTrue(
                by_name[name]["effects_v2"].get("branches"), name)


if __name__ == "__main__":
    unittest.main()
