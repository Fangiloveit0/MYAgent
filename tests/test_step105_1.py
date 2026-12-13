# -*- coding: utf-8 -*-
"""Step105-1：specific_effect 跨卡指向已知 +2 特殊效果實體亦豁免。

修法（兩階段豁免，只動 data_validation 驗證層）：
- 第一階段先掃全池，收集所有 source+2 的 specific_effect 目標，
  建成「已知 +2 特殊效果實體 id 集合」；
- 第二階段豁免任何指向該集合內 id 的 specific_effect 參照
  （不論來源卡），以涵蓋衍生物跨卡指向本體卡 +2 實體的情形。
真實案例：90034330 天晶的深淵（token，10634120 古老天晶‧
卡邇基登斯拉進化時加入手牌的衍生物法術，效果讀取信仰值）
specific_effect_card_ids -> 10634122（= 10634120 + 2，信仰值
實體），Step104 只認 source+2 的判定誤報為懸空錯誤；新報告
data_validation_report-e9e7c6e9.txt 僅剩此 1 項錯誤，+2 豁免
87 處（88-1）。
安全條件（本檔重點覆蓋）：
- 集合只由 source+2 參照構成：跨卡參照本身不加入集合，池內
  沒有任何 source+2 確立該 id 時，跨卡參照仍報懸空錯誤；
- 目標不在集合內的懸空連結仍報錯；
- 豁免只限 specific_effect_card_ids：related_card_ids 指向
  已知 +2 實體仍報錯；
- 原本 source+2 豁免仍有效。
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


def _token(cid, **over):
    # 衍生物：不可組牌（Step104-4：deck_enabled_num 歸 0）。
    base = {"is_token": True, "deck_enabled_num": 0, "type": "spell"}
    base.update(over)
    return _card(cid, **base)


def _codes(issues):
    return [i["code"] for i in issues]


# 真實案例：10634120 古老天晶‧卡邇基登斯拉 → 10634122 信仰值實體；
# 90034330 天晶的深淵（其進化時加入手牌的衍生物）跨卡指向同一實體。
SOURCE_ID = "10634120"
ENTITY_ID = "10634122"
TOKEN_ID = "90034330"


class TestCrossCardPlus2Exemption(unittest.TestCase):
    def test_token_cross_card_plus2_exempted(self):
        # 本組修法的真實案例：來源卡的 source+2 確立實體後，
        # 衍生物跨卡指向同一實體不再報錯，兩處參照皆計入豁免。
        cards = [
            _card(SOURCE_ID,
                  specific_effect_card_ids=[ENTITY_ID]),
            _token(TOKEN_ID, original_card_id=SOURCE_ID,
                   specific_effect_card_ids=[ENTITY_ID]),
        ]
        result = dv.validate_card_pool(cards)
        self.assertTrue(result["ok"])
        self.assertEqual(result["counts"]["errors"], 0)
        self.assertEqual(result["references"]["dangling_count"], 0)
        self.assertEqual(result["references"]["dangling"], [])
        self.assertEqual(
            result["references"]["exempt_specific_effect_count"], 2)
        self.assertNotIn("dangling_reference",
                         _codes(result["errors"]))

    def test_cross_card_ref_alone_still_errors(self):
        # 安全條件：池內沒有任何 source+2 確立 10634122 時，
        # 衍生物單獨跨卡指向它仍是懸空錯誤（集合由池內 source+2
        # 參照構成，不憑空擴大、不寫死 id）。
        result = dv.validate_card_pool(
            [_token(TOKEN_ID,
                    specific_effect_card_ids=[ENTITY_ID])])
        self.assertFalse(result["ok"])
        self.assertEqual(result["references"]["dangling_count"], 1)
        self.assertEqual(
            result["references"]["dangling"][0]["ref_id"], ENTITY_ID)
        self.assertEqual(
            result["references"]["exempt_specific_effect_count"], 0)
        self.assertIn("dangling_reference", _codes(result["errors"]))

    def test_cross_card_ref_to_other_known_plus2_exempted(self):
        # 跨卡豁免不限於 90034330：任一卡跨卡指向池內已確立的
        # +2 實體皆豁免（此處以 10622310 → 10622312 紋章實體為例）。
        cards = [
            _card("10622310",
                  specific_effect_card_ids=["10622312"]),
            _token("90039999",
                   specific_effect_card_ids=["10622312"]),
        ]
        result = dv.validate_card_pool(cards)
        self.assertTrue(result["ok"])
        self.assertEqual(result["references"]["dangling_count"], 0)
        self.assertEqual(
            result["references"]["exempt_specific_effect_count"], 2)

    def test_cross_card_ref_does_not_seed_known_set(self):
        # 跨卡參照本身不加入集合：兩張卡都跨卡指向 99999912，
        # 但沒有任何一張是 99999910 的 source+2，兩處皆須報錯，
        # 懸空 id 不可自我洗白。
        cards = [
            _card("10634120",
                  specific_effect_card_ids=["99999912"]),
            _token(TOKEN_ID,
                   specific_effect_card_ids=["99999912"]),
        ]
        result = dv.validate_card_pool(cards)
        self.assertFalse(result["ok"])
        self.assertEqual(result["references"]["dangling_count"], 2)
        self.assertEqual(
            result["references"]["exempt_specific_effect_count"], 0)
        self.assertEqual(
            _codes(result["errors"]).count("dangling_reference"), 2)

    def test_report_shows_exempt_count_including_cross_card(self):
        cards = [
            _card(SOURCE_ID,
                  specific_effect_card_ids=[ENTITY_ID]),
            _token(TOKEN_ID, original_card_id=SOURCE_ID,
                   specific_effect_card_ids=[ENTITY_ID]),
        ]
        result = dv.validate_card_pool(cards)
        report = dv.format_data_validation_report(result)
        self.assertIn("specific_effect +2 特殊效果實體豁免", report)
        self.assertIn("2 處", report)


class TestNonKnownStillErrors(unittest.TestCase):
    def test_non_set_cross_card_ref_still_errors(self):
        # 已知集合已確立 10634122，但跨卡指向 10634123（+3，
        # 不在集合內）仍報懸空錯誤；豁免只計確立的那一處。
        cards = [
            _card(SOURCE_ID,
                  specific_effect_card_ids=[ENTITY_ID]),
            _token(TOKEN_ID, original_card_id=SOURCE_ID,
                   specific_effect_card_ids=["10634123"]),
        ]
        result = dv.validate_card_pool(cards)
        self.assertFalse(result["ok"])
        self.assertEqual(result["references"]["dangling_count"], 1)
        self.assertEqual(
            result["references"]["dangling"][0]["ref_id"], "10634123")
        self.assertEqual(
            result["references"]["exempt_specific_effect_count"], 1)
        self.assertIn("dangling_reference", _codes(result["errors"]))

    def test_related_pointing_to_known_plus2_still_errors(self):
        # 豁免只限 specific_effect_card_ids：related_card_ids
        # 跨卡指向已知 +2 實體仍是懸空錯誤。
        cards = [
            _card(SOURCE_ID,
                  specific_effect_card_ids=[ENTITY_ID]),
            _token(TOKEN_ID, original_card_id=SOURCE_ID,
                   related_card_ids=[ENTITY_ID]),
        ]
        result = dv.validate_card_pool(cards)
        self.assertFalse(result["ok"])
        self.assertEqual(result["references"]["dangling_count"], 1)
        self.assertEqual(
            result["references"]["dangling"][0]["field"],
            "related_card_ids")
        self.assertEqual(
            result["references"]["exempt_specific_effect_count"], 1)

    def test_mixed_cross_card_plus2_and_dangling(self):
        # 同一張衍生物同時有跨卡 +2 豁免與非集合懸空：只計後者。
        cards = [
            _card(SOURCE_ID,
                  specific_effect_card_ids=[ENTITY_ID]),
            _token(TOKEN_ID, original_card_id=SOURCE_ID,
                   specific_effect_card_ids=[ENTITY_ID, "99999999"]),
        ]
        result = dv.validate_card_pool(cards)
        self.assertFalse(result["ok"])
        self.assertEqual(result["references"]["dangling_count"], 1)
        self.assertEqual(
            result["references"]["dangling"][0]["ref_id"], "99999999")
        self.assertEqual(
            result["references"]["exempt_specific_effect_count"], 2)


class TestOriginalPlus2StillWorks(unittest.TestCase):
    def test_source_plus2_still_exempted(self):
        # Step104 行為回歸：原本 source+2 豁免不受兩階段改動影響。
        result = dv.validate_card_pool(
            [_card("10622310",
                   specific_effect_card_ids=["10622312"])])
        self.assertTrue(result["ok"])
        self.assertEqual(result["references"]["dangling_count"], 0)
        self.assertEqual(
            result["references"]["exempt_specific_effect_count"], 1)

    def test_dict_pool_cross_card_exempted(self):
        # 真實爬蟲卡池為 {id: card} dict 形狀：dict 輸入下兩階段
        # 豁免同樣生效（第一階段掃描與主迴圈皆走同一 valid 清單）。
        cards = {
            SOURCE_ID: _card(
                SOURCE_ID, specific_effect_card_ids=[ENTITY_ID]),
            TOKEN_ID: _token(
                TOKEN_ID, original_card_id=SOURCE_ID,
                specific_effect_card_ids=[ENTITY_ID]),
        }
        result = dv.validate_card_pool(cards)
        self.assertTrue(result["ok"])
        self.assertEqual(result["references"]["dangling_count"], 0)
        self.assertEqual(
            result["references"]["exempt_specific_effect_count"], 2)

    def test_cross_card_exempted_link_still_counts_as_linked(self):
        # 豁免的跨卡 +2 連結仍留在 linked_ids：不影響衍生物孤兒判定。
        cards = [
            _card(SOURCE_ID,
                  specific_effect_card_ids=[ENTITY_ID]),
            _token(TOKEN_ID, original_card_id=SOURCE_ID,
                   specific_effect_card_ids=[ENTITY_ID]),
            _token("9001", name="衍生物甲"),
        ]
        result = dv.validate_card_pool(cards)
        self.assertEqual(result["references"]["dangling_count"], 0)
        self.assertEqual(result["references"]["orphan_token_ids"],
                         ["9001"])


if __name__ == "__main__":
    unittest.main()
