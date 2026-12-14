# -*- coding: utf-8 -*-
"""線A30：compile 抽牌句式三輪稽核。

雙方各抽類型/職業/特徵卡原 draw+tutor 雙計；職業卡
（精靈卡）原 draw 跳過、tutor 不認→無動作；特徵卡
（吸血鬼卡）原丟特徵只剩一般抽；從敵方牌組抽原靜默
歸自己；抽後費用修正/若為…則/重複N次原靜默遺失；
抽卡直到/抽滿手牌/抽牌N張語序/數量張卡片原無解析。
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


class TestA30(unittest.TestCase):
    def test_both_players_filtered_not_double(self):
        r, a = _acts("入場曲 雙方各抽1張法術卡。")
        self.assertEqual(
            [(x["action_type"], x.get("target"),
              x.get("filter_type")) for x in a],
            [("tutor", "both_players", "spell")])
        self.assertEqual(_sig("入場曲 雙方各抽1張卡片。"),
                         [("draw", 1, "both_players")])

    def test_class_and_trait_draw(self):
        r, a = _acts("入場曲 抽1張精靈卡。")
        self.assertEqual(
            [(x["action_type"], x.get("filter_class_id"),
              x.get("counts_as_draw")) for x in a],
            [("tutor", 1, True)])
        r, a = _acts("入場曲 抽1張吸血鬼從者卡。")
        self.assertEqual(
            [(x["action_type"], x.get("filter_type"),
              x.get("filter_trait")) for x in a],
            [("tutor", "follower", "吸血鬼")])
        # 裸抽不誤判特徵
        self.assertEqual(_sig("入場曲 抽取1張卡片。"),
                         [("draw", 1, None)])

    def test_opp_deck_source_flagged(self):
        r, a = _acts("入場曲 從敵方牌組抽1張卡片。")
        self.assertTrue(r["needs_llm"])
        r, a = _acts("入場曲 從自己的牌組抽1張卡片。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(_sig("入場曲 從自己的牌組抽1張卡片。"),
                         [("draw", 1, None)])

    def test_drawn_modifier_conditional_repeat_flagged(self):
        for text in ("入場曲 抽1張卡片並使其費用-1。",
                     "入場曲 抽2張卡片並使其中1張費用-1。",
                     "入場曲 抽1張卡片，若為法術卡則使其費用-2。",
                     "入場曲 抽1張卡片，若為從者卡則抽1張卡片。",
                     "入場曲 重複2次：抽1張卡片。",
                     "入場曲 抽1張卡片。重複此效果2次。"):
            r, a = _acts(text)
            self.assertTrue(r["needs_llm"], text)
            self.assertTrue(a, text)

    def test_draw_until_and_word_order_variants(self):
        self.assertEqual(_sig("入場曲 抽卡直到手牌有5張。"),
                         [("draw_until", 5, None)])
        self.assertEqual(_sig("入場曲 抽牌直到自己的手牌有5張。"),
                         [("draw_until", 5, None)])
        self.assertEqual(_sig("入場曲 使敵方抽直到其手牌有5張。"),
                         [("draw_until", 5, "opp_leader")])
        self.assertEqual(_sig("入場曲 抽滿手牌。"),
                         [("draw_until", 9, None)])
        self.assertEqual(_sig("入場曲 使敵方抽滿手牌。"),
                         [("draw_until", 9, "opp_leader")])
        self.assertEqual(_sig("入場曲 雙方抽滿手牌。"),
                         [("draw_until", 9, "both_players")])
        self.assertEqual(_sig("入場曲 抽牌2張。"),
                         [("draw", 2, None)])
        self.assertEqual(_sig("入場曲 抽取卡片2張。"),
                         [("draw", 2, None)])
        self.assertEqual(_sig("入場曲 敵方抽牌2張。"),
                         [("draw", 2, "opp_leader")])
        r, a = _acts("入場曲 抽等同於自己場上從者數量張卡片。")
        self.assertEqual(
            [(x["action_type"], x.get("value_source")) for x in a],
            [("draw", "my_board_count")])


if __name__ == "__main__":
    unittest.main()
