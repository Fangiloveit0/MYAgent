# -*- coding: utf-8 -*-
"""Step104-1：specific_effect +2 特殊效果實體豁免懸空連結錯誤。

覆蓋 data_validation 的 +2 豁免規則（修法 (a)，只動驗證層）：
- 本體卡號 +2 的 specific_effect 連結不計錯誤（多個真實案例：
  紋章 10622310、結晶 10662110／10962120 等）；
- 非 +2 的 specific_effect 懸空連結仍報錯；
- related_card_ids 的 +2 連結仍報錯（豁免只限 specific_effect）；
- 非數字 id 不豁免；
- +2 豁免不影響其他檢查（缺欄位仍報錯、乾淨卡池仍通過、
  報告列出豁免數）。
只 import data_validation（標準庫），不碰重模組、不跑 repo 程式碼。
"""
import os
import sys
import unittest

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

import data_validation as dv  # noqa: E402


def _card(cid, **over):
    card = {
        "id": str(cid), "name": f"卡{cid}", "name_ja": f"カード{cid}",
        "cost": 2, "atk": 2, "hp": 2, "type": "follower",
        "class_id": 1, "skill_text": "入場曲：抽一張牌。",
        "card_set_id": 10008, "is_token": False,
        "deck_enabled_num": 3, "card_image_hash": f"hash{cid}",
        "is_include_rotation": True,
        "related_card_ids": [], "specific_effect_card_ids": [],
    }
    card.update(over)
    return card


def _codes(issues):
    return [i["code"] for i in issues]


# 驗證報告 data_validation_report.txt 上的真實 +2 案例
#（來源卡 → 官方特殊效果實體，均不在卡池內）。
PLUS2_CASES = [
    ("10622310", "10622312"),  # 威武行軍 → 紋章實體
    ("10662110", "10662112"),  # 崇敬的塗抹者 → 結晶護符形態
    ("10962120", "10962122"),  # 奇蹟的月兔妖 → 結晶護符形態
    ("10712310", "10712312"),  # 縮小憂慮 → 紋章實體
    ("10841130", "10841132"),  # 掌海精靈 → 紋章實體
    ("10233310", "10233312"),
    ("11034110", "11034112"),
    ("10534110", "10534112"),
]


class TestPlus2Exemption(unittest.TestCase):
    def test_plus2_specific_effect_exempted(self):
        cards = [_card(src, specific_effect_card_ids=[ref])
                 for src, ref in PLUS2_CASES[:3]]
        result = dv.validate_card_pool(cards)
        self.assertTrue(result["ok"])
        self.assertEqual(result["counts"]["errors"], 0)
        self.assertEqual(result["references"]["dangling_count"], 0)
        self.assertEqual(result["references"]["dangling"], [])
        self.assertEqual(
            result["references"]["exempt_specific_effect_count"], 3)
        self.assertNotIn("dangling_reference",
                         _codes(result["errors"]))

    def test_each_report_plus2_case_exempted(self):
        # 報告上其餘可見的 +2 案例逐張驗證，不只抽樣。
        for src, ref in PLUS2_CASES:
            with self.subTest(source=src, ref=ref):
                result = dv.validate_card_pool(
                    [_card(src, specific_effect_card_ids=[ref])])
                self.assertTrue(result["ok"])
                self.assertEqual(
                    result["references"]["dangling_count"], 0)
                self.assertEqual(
                    result["references"]["exempt_specific_effect_count"],
                    1)

    def test_report_shows_exempt_count(self):
        cards = [_card(src, specific_effect_card_ids=[ref])
                 for src, ref in PLUS2_CASES[:3]]
        result = dv.validate_card_pool(cards)
        report = dv.format_data_validation_report(result)
        self.assertIn("specific_effect +2 特殊效果實體豁免", report)
        self.assertIn("3 處", report)


class TestNonPlus2StillErrors(unittest.TestCase):
    def test_plus1_plus3_and_unrelated_specific_still_error(self):
        # +1、+3、無關 id：皆非 +2 實體，必須仍報懸空錯誤。
        for ref in ("10622311", "10622313", "99999999"):
            with self.subTest(ref=ref):
                result = dv.validate_card_pool(
                    [_card("10622310",
                           specific_effect_card_ids=[ref])])
                self.assertFalse(result["ok"])
                self.assertEqual(
                    result["references"]["dangling_count"], 1)
                self.assertEqual(
                    result["references"]["exempt_specific_effect_count"],
                    0)
                self.assertIn("dangling_reference",
                              _codes(result["errors"]))

    def test_mixed_plus2_and_dangling_counts_only_dangling(self):
        # 同一張卡同時有 +2 豁免與非 +2 懸空：只計後者為錯誤。
        result = dv.validate_card_pool(
            [_card("10622310", specific_effect_card_ids=[
                "10622312", "10622313"])])
        self.assertFalse(result["ok"])
        self.assertEqual(result["references"]["dangling_count"], 1)
        self.assertEqual(
            result["references"]["dangling"][0]["ref_id"], "10622313")
        self.assertEqual(
            result["references"]["exempt_specific_effect_count"], 1)

    def test_plus2_in_related_card_ids_still_errors(self):
        # 豁免只限 specific_effect_card_ids：related 的 +2 仍是錯誤。
        result = dv.validate_card_pool(
            [_card("10622310", related_card_ids=["10622312"])])
        self.assertFalse(result["ok"])
        self.assertEqual(result["references"]["dangling_count"], 1)
        self.assertEqual(
            result["references"]["exempt_specific_effect_count"], 0)
        self.assertEqual(
            result["references"]["dangling"][0]["field"],
            "related_card_ids")

    def test_non_numeric_ids_not_exempt(self):
        result = dv.validate_card_pool(
            [_card("ABC", specific_effect_card_ids=["ABC2"])])
        self.assertFalse(result["ok"])
        self.assertEqual(result["references"]["dangling_count"], 1)
        self.assertEqual(
            result["references"]["exempt_specific_effect_count"], 0)


class TestExemptionDoesNotAffectOtherChecks(unittest.TestCase):
    def test_plus2_exemption_does_not_mask_missing_field(self):
        # +2 豁免只影響連結檢查：缺 cost 仍是錯誤。
        card = _card("10622310",
                     specific_effect_card_ids=["10622312"])
        del card["cost"]
        result = dv.validate_card_pool([card])
        self.assertFalse(result["ok"])
        self.assertEqual(result["references"]["dangling_count"], 0)
        self.assertNotIn("dangling_reference",
                         _codes(result["errors"]))
        self.assertIn("missing_field", _codes(result["errors"]))

    def test_plus2_link_still_counts_as_linked_token(self):
        # 豁免的 +2 連結仍留在 linked_ids：不影響衍生物孤兒判定。
        cards = [
            _card("10622310",
                  specific_effect_card_ids=["10622312"]),
            _card("9001", name="衍生物甲", is_token=True,
                  deck_enabled_num=0),
        ]
        result = dv.validate_card_pool(cards)
        self.assertEqual(result["references"]["dangling_count"], 0)
        self.assertEqual(result["references"]["orphan_token_ids"],
                         ["9001"])


class TestSpecificEffectEntityHelper(unittest.TestCase):
    def test_helper_boundaries(self):
        fn = dv._is_specific_effect_entity_id
        self.assertTrue(fn("10622310", "10622312"))
        self.assertTrue(fn(10622310, 10622312))  # int 型別亦可
        self.assertFalse(fn("10622310", "10622311"))  # +1
        self.assertFalse(fn("10622310", "10622313"))  # +3
        self.assertFalse(fn("10622310", "99999999"))
        self.assertFalse(fn("10622310", "10622310"))  # 自己
        self.assertFalse(fn(None, "10622312"))
        self.assertFalse(fn("10622310", None))
        self.assertFalse(fn("ABC", "ABC2"))
        self.assertFalse(fn("", ""))


if __name__ == "__main__":
    unittest.main()
