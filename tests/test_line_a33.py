# -*- coding: utf-8 -*-
"""線A33：compile 抽牌句式四輪稽核。

將手牌補至/抽至N張、抽至手牌有N張、補滿手牌/手牌補滿/
抽到手牌上限原無解析；將牌組最上方的N張加入手牌原無
動作、從牌組最上方將N張加入手牌原誤作 generated 生成
佔位卡；抽2張不同的法術卡原 filter_trait=不同的（distinct
遺失）、檢索形不同的/守護從者卡原匹配截斷全遺失；裸
關鍵字守護/疾馳從者卡原誤作特徵 filter_trait。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa


def _acts(text):
    r = C(text)
    return r, [a for b in r["branches"] for a in b["actions"]]


def _sig(text):
    _, a = _acts(text)
    return [(x["action_type"], x.get("value"), x.get("target"))
            for x in a]


class TestA33(unittest.TestCase):
    def test_draw_until_fill_variants(self):
        self.assertEqual(_sig("入場曲 將手牌補至5張。"),
                         [("draw_until", 5, None)])
        self.assertEqual(_sig("入場曲 將手牌抽至5張。"),
                         [("draw_until", 5, None)])
        self.assertEqual(_sig("入場曲 抽至手牌有5張為止。"),
                         [("draw_until", 5, None)])
        self.assertEqual(_sig("入場曲 使敵方將手牌補至5張。"),
                         [("draw_until", 5, "opp_leader")])
        self.assertEqual(_sig("入場曲 雙方將手牌補至5張。"),
                         [("draw_until", 5, "both_players")])
        self.assertEqual(_sig("入場曲 補滿手牌。"),
                         [("draw_until", 9, None)])
        self.assertEqual(_sig("入場曲 手牌補滿。"),
                         [("draw_until", 9, None)])
        self.assertEqual(_sig("入場曲 抽到手牌上限。"),
                         [("draw_until", 9, None)])
        # 與一般抽並列不互斥
        self.assertEqual(_sig("入場曲 將手牌補至5張，抽1張卡片。"),
                         [("draw_until", 5, None), ("draw", 1, None)])

    def test_top_of_deck_to_hand_is_draw(self):
        self.assertEqual(
            _sig("入場曲 將牌組最上方的2張卡片加入手牌。"),
            [("draw", 2, None)])
        self.assertEqual(
            _sig("入場曲 從牌組最上方將1張卡片加入手牌。"),
            [("draw", 1, None)])
        self.assertEqual(
            _sig("入場曲 公開牌組最上方的1張卡片並加入手牌。"),
            [("draw", 1, None)])
        r, a = _acts("入場曲 將敵方牌組最上方的1張卡片加入手牌。")
        self.assertTrue(r["needs_llm"])  # 敵方來源無欄位承載
        self.assertEqual([x["action_type"] for x in a], ["draw"])

    def test_distinct_not_trait(self):
        for text in ("入場曲 抽2張不同的法術卡。",
                     "入場曲 抽2張不同的從者卡。",
                     "入場曲 檢索2張不同的法術卡。"):
            r, a = _acts(text)
            self.assertEqual(len(a), 1, text)
            self.assertTrue(a[0].get("distinct_name"), text)
            self.assertFalse(a[0].get("filter_trait"), text)
        r, a = _acts("入場曲 檢索2張不同的法術卡。")
        self.assertEqual(a[0].get("filter_type"), "spell")

    def test_bare_keyword_not_trait(self):
        for text, kw in (("入場曲 抽1張守護從者卡。", "ward"),
                         ("入場曲 抽1張疾馳從者卡。", "storm"),
                         ("入場曲 檢索1張守護從者卡。", "ward"),
                         ("入場曲 雙方各抽1張守護從者卡。", "ward")):
            r, a = _acts(text)
            self.assertEqual(len(a), 1, text)
            self.assertEqual(a[0].get("filter_keyword"), kw, text)
            self.assertFalse(a[0].get("filter_trait"), text)
            self.assertEqual(a[0].get("filter_type"), "follower", text)
        # 特徵卡不誤判關鍵字
        r, a = _acts("入場曲 抽1張吸血鬼從者卡。")
        self.assertEqual(a[0].get("filter_trait"), "吸血鬼")
        self.assertFalse(a[0].get("filter_keyword"))


if __name__ == "__main__":
    unittest.main()
