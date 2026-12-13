# -*- coding: utf-8 -*-
"""Step104-2：cost 值域 0-10 -> 0-18（data_validation 純函式）。

背景：官方實測全池 cost 最大值為 18（10134310 飛越次元，
魔力增幅時消費-1；官方 cht/ja 982 張中僅此 1 張超過 10），
舊 0-10 假設把合法卡誤報為 out_of_range（驗證報告 89 錯誤
之 1 項）。本檔只 import data_validation（標準庫），不碰重模組。
"""
import os
import sys
import unittest

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

import data_validation as dv  # noqa: E402


def _card(cid, **over):
    card = {
        "id": str(cid), "name": "卡%s" % cid, "name_ja": "カード%s" % cid,
        "cost": 2, "atk": 2, "hp": 2, "type": "follower",
        "class_id": 1, "skill_text": "入場曲：抽一張牌。",
        "card_set_id": 10008, "is_token": False,
        "deck_enabled_num": 3, "card_image_hash": "hash%s" % cid,
        "is_include_rotation": True,
        "related_card_ids": [], "specific_effect_card_ids": [],
    }
    card.update(over)
    return card


def _codes(issues):
    return [i["code"] for i in issues]


class TestCostRangeStep104_2(unittest.TestCase):
    def test_cost_18_passes(self):
        """官方最大值 18（飛越次元）不再報 out_of_range。"""
        card = _card("10134310", name="飛越次元", cost=18,
                     type="spell", atk=0, hp=0, class_id=3,
                     card_set_id=10001, is_include_rotation=False,
                     skill_text="【魔力增幅時】使這張卡片的消費-1。")
        result = dv.validate_card_pool([card])
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["status"], "pass")
        self.assertNotIn("out_of_range", _codes(result["errors"]))

    def test_cost_19_still_errors(self):
        """超過官方最大值 18 仍報 out_of_range，訊息寫明 0-18。"""
        result = dv.validate_card_pool([_card("6101", cost=19)])
        self.assertFalse(result["ok"])
        self.assertIn("out_of_range", _codes(result["errors"]))
        err = [i for i in result["errors"]
               if i["code"] == "out_of_range"][0]
        self.assertEqual(err["field"], "cost")
        self.assertIn("0-18", err["message"])
        self.assertIn("19", err["message"])

    def test_cost_0_passes(self):
        """下限 0 仍為合法值。"""
        result = dv.validate_card_pool([_card("6102", cost=0)])
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["status"], "pass")
        self.assertNotIn("out_of_range", _codes(result["errors"]))

    def test_cost_10_still_passes(self):
        """舊上限 10 仍在值域內（非邊界收縮）。"""
        result = dv.validate_card_pool([_card("6103", cost=10)])
        self.assertTrue(result["ok"], result["errors"])
        self.assertNotIn("out_of_range", _codes(result["errors"]))

    def test_cost_11_now_passes(self):
        """11-18 區間隨上限放寬一併合法（舊測試曾以 11 為超值域例）。"""
        result = dv.validate_card_pool([_card("6104", cost=11)])
        self.assertTrue(result["ok"], result["errors"])
        self.assertNotIn("out_of_range", _codes(result["errors"]))


if __name__ == "__main__":
    unittest.main()
