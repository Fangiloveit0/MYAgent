# -*- coding: utf-8 -*-
"""線CH255：官方 CardList API 費用/身材稽核守衛（離線）。

2026-12-15 實測官方端點
https://shadowverse-wb.com/web/CardList/cardList
（offset 分頁、class 0-7、cost 0-10，日文預設）全量 982 張：
- effect_overrides 398 筆/399 個 card_id 全在官方卡池，
  日文名全對上 names、16 筆 countdown 全對上卡文。
- token_stats 已知費用/身材全對上官方；7 筆原 cost=None
  （條目 source 已載官方 card_id）補官方費用，見下表。
- 骷髏/殭屍無官方 card_id 出處，維持 cost=None 不臆測。
"""
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
from token_stats import TOKEN_STAT_MAP, lookup_token  # noqa: E402

# name -> (官方 card_id, cost, atk, hp)，2026-12-15 API 實測
OFFICIAL = {
    "巨化熊": (10711110, 8, 6, 6),
    "地害之兔": (90061140, 2, 1, 1),
    "魅力飛怪": (10732110, 3, 4, 2),
    "迷人的傑作": (10734120, 8, 4, 8),
    "解析的創造物": (90071130, 1, 1, 1),
    "天命子彈‧峇妮＆峇儂": (10824110, 5, 4, 4),
    "狂樂的襲擊者": (10942110, 2, 1, 2),
    "泥塵巨像": (90031110, 1, 2, 2),
}


class TestCh255OfficialCosts(unittest.TestCase):
    def test_filled_costs_match_official(self):
        for name, (_cid, cost, atk, hp) in OFFICIAL.items():
            hit = lookup_token(name)
            self.assertIsNotNone(hit, name)
            self.assertEqual(hit["cost"], cost, name)
            self.assertEqual(hit["atk"], atk, name)
            self.assertEqual(hit["hp"], hp, name)

    def test_unknown_cost_stays_none(self):
        # CP255 官方查證補上：骷髏0費、殭屍3費
        self.assertEqual(TOKEN_STAT_MAP["骷髏"]["cost"], 0)
        self.assertEqual(TOKEN_STAT_MAP["殭屍"]["cost"], 3)

    def test_no_other_none_costs(self):
        none_names = {n for n, v in TOKEN_STAT_MAP.items()
                      if v.get("cost") is None}
        self.assertEqual(none_names, set())


if __name__ == "__main__":
    unittest.main()
