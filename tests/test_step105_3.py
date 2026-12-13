# -*- coding: utf-8 -*-
"""Step105-3：related/specific 自指（指向自己）豁免警告。

判定：官方 API 原生合理資料，不是建記錄 bug。
- 建記錄處只原樣轉存：module_1_database._extract_wb_card_items
  取 meta.get("related_card_ids") 經 _normalize_id_list 直放、
  parse_raw_card 原樣保留 related/specific，兩處皆無自行加入
  自身的程式碼；compile_effects_llm 只讀取（token 連動），
  亦不改寫。故自指只能來自官方 CardList API 的 data.cards meta。
- 抽查官方原文（official_cht.json）：報告可見的 4 張自指卡
  效果皆參照自身卡名——10461210 利利耶的撩動「變身為『利利耶
  的撩動』」；10412310 綺羅星、10712310 縮小憂慮、10713310
  擴大惡意皆「使自己獲得『紋章：<自身卡名>』」。related 含自己
  屬合理，不是髒資料。
- 精確計數 73 項（非任務單所估約 74 項），三路交叉確認：
  (1) 報告總數 120 − 44（fallback 四欄）− 1（name_ja 聚合）
      − 1（暴風噴射復刻）− 1（rotation_outside_latest 聚合，
      rotation 133 張在最新彈外、無矛盾，elif 必發 1 項）
      = 73；其餘警告碼皆可由報告摘要排除（無其他逐卡警告、
      衍生物 95/95 已連結故無 orphan/dangling_original）。
  (2) 報告「有警告的卡 84 張」= 11 張 fallback 卡 + 73 張
      自指卡，每張自指卡恰 1 項、互不重疊。
  (3) 官方文本：獲自身紋章者 72 張 + 變身為自身者 1 張
      （10461210）= 73，與 (1)(2) 吻合。
  另：召喚／增加自身複本者 23 張、其他引述自身者 22 張皆不
  在自指之列（API 的 related 規則窄於「效果提及自身」），
  故不以「效果提及自身」反推豁免範圍；豁免只認「ref == cid」
  這個 API 原生自指事實本身。

修法（只動 data_validation 驗證層，比照 Step104 的 +2 豁免）：
- related/specific 的自指不再警告，僅計數
  self_reference_exempt_count，結果 dict 與報告皆列出豁免數；
- linked_ids.add 保留在豁免之前：自指仍計入連結，衍生物孤兒
  判定行為不變；
- original_card_id 指向自己仍警告（官方資料無此情形，自指
  原卡屬真實資料錯誤）。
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
    base = {"is_token": True, "deck_enabled_num": 0}
    base.update(over)
    return _card(cid, **base)


def _codes(issues):
    return [i["code"] for i in issues]


# 報告可見的 4 張自指卡（皆為 related_card_ids 指向自己）。
REPORT_SELF_REFERENCE_CASES = [
    "10461210",  # 利利耶的撩動：變身為自身
    "10412310",  # 綺羅星：獲得自身紋章
    "10712310",  # 縮小憂慮：獲得自身紋章
    "10713310",  # 擴大惡意：獲得自身紋章
]


class TestSelfReferenceExemption(unittest.TestCase):
    def test_report_self_reference_cases_exempted(self):
        cards = [_card(cid, related_card_ids=[cid])
                 for cid in REPORT_SELF_REFERENCE_CASES]
        result = dv.validate_card_pool(cards)
        self.assertTrue(result["ok"])
        self.assertEqual(result["counts"]["errors"], 0)
        self.assertEqual(result["counts"]["warnings"], 0)
        self.assertEqual(result["references"]["dangling_count"], 0)
        self.assertEqual(
            result["references"]["self_reference_exempt_count"], 4)
        self.assertNotIn("self_reference",
                         _codes(result["warnings"]))

    def test_each_report_case_exempted_individually(self):
        for cid in REPORT_SELF_REFERENCE_CASES:
            with self.subTest(card=cid):
                result = dv.validate_card_pool(
                    [_card(cid, related_card_ids=[cid])])
                self.assertTrue(result["ok"])
                self.assertEqual(
                    result["references"]["self_reference_exempt_count"],
                    1)

    def test_specific_effect_self_reference_exempted(self):
        # 豁免覆蓋兩個連結欄位（共用同一分支）；實務上自指皆出
        # 現在 related，specific 自指亦同理豁免、不警告。
        result = dv.validate_card_pool(
            [_card("10412310",
                   specific_effect_card_ids=["10412310"])])
        self.assertTrue(result["ok"])
        self.assertEqual(result["counts"]["warnings"], 0)
        self.assertEqual(
            result["references"]["self_reference_exempt_count"], 1)
        self.assertNotIn("self_reference",
                         _codes(result["warnings"]))

    def test_self_in_both_fields_counts_twice(self):
        # 同一張卡兩欄皆自指：兩處皆豁免、計 2，仍無警告。
        result = dv.validate_card_pool(
            [_card("10412310", related_card_ids=["10412310"],
                   specific_effect_card_ids=["10412310"])])
        self.assertTrue(result["ok"])
        self.assertEqual(result["counts"]["warnings"], 0)
        self.assertEqual(
            result["references"]["self_reference_exempt_count"], 2)

    def test_report_shows_exempt_count(self):
        cards = [_card(cid, related_card_ids=[cid])
                 for cid in REPORT_SELF_REFERENCE_CASES]
        result = dv.validate_card_pool(cards)
        report = dv.format_data_validation_report(result)
        self.assertIn("related/specific 自指豁免", report)
        self.assertIn("4 處", report)


class TestNonSelfLinksStillChecked(unittest.TestCase):
    def test_dangling_non_self_still_errors(self):
        # 非自指的懸空連結仍是錯誤，不受豁免影響。
        result = dv.validate_card_pool(
            [_card("10412310", related_card_ids=["99999999"])])
        self.assertFalse(result["ok"])
        self.assertEqual(result["references"]["dangling_count"], 1)
        self.assertEqual(
            result["references"]["self_reference_exempt_count"], 0)
        self.assertIn("dangling_reference",
                      _codes(result["errors"]))

    def test_mixed_self_and_dangling_counts_only_dangling(self):
        # 同一張卡同時有自指與非自指懸空：只計後者為錯誤。
        result = dv.validate_card_pool(
            [_card("10412310", related_card_ids=[
                "10412310", "99999999"])])
        self.assertFalse(result["ok"])
        self.assertEqual(result["references"]["dangling_count"], 1)
        self.assertEqual(
            result["references"]["dangling"][0]["ref_id"], "99999999")
        self.assertEqual(
            result["references"]["self_reference_exempt_count"], 1)

    def test_original_self_still_warns(self):
        # original_card_id 指向自己不在豁免之列：官方資料無此
        # 情形，自指原卡屬真實資料錯誤，仍警告。
        result = dv.validate_card_pool(
            [_card("10622310", original_card_id="10622310")])
        self.assertEqual(result["counts"]["errors"], 0)
        self.assertIn("self_reference",
                      _codes(result["warnings"]))


class TestExemptionDoesNotAffectOtherChecks(unittest.TestCase):
    def test_exemption_does_not_mask_missing_field(self):
        # 自指豁免只影響連結檢查：缺 cost 仍是錯誤。
        card = _card("10412310", related_card_ids=["10412310"])
        del card["cost"]
        result = dv.validate_card_pool([card])
        self.assertFalse(result["ok"])
        self.assertEqual(
            result["references"]["self_reference_exempt_count"], 1)
        self.assertNotIn("dangling_reference",
                         _codes(result["errors"]))
        self.assertIn("missing_field", _codes(result["errors"]))

    def test_self_link_still_counts_as_linked_token(self):
        # 豁免的自指連結仍留在 linked_ids：僅以自指連結的衍生
        # 物不被誤判為孤兒（與 Step104 +2 豁免的同款保證）。
        result = dv.validate_card_pool(
            [_token("90051140", related_card_ids=["90051140"])])
        self.assertEqual(result["counts"]["warnings"], 0)
        self.assertEqual(
            result["references"]["self_reference_exempt_count"], 1)
        self.assertEqual(result["references"]["orphan_token_ids"], [])
        self.assertEqual(result["references"]["linked_token_count"], 1)

    def test_clean_cross_links_pass_without_exemption(self):
        # 正常跨卡連結：無警告、豁免數為 0。
        cards = [_card("10412310", related_card_ids=["10712310"]),
                 _card("10712310", related_card_ids=["10412310"])]
        result = dv.validate_card_pool(cards)
        self.assertTrue(result["ok"])
        self.assertEqual(result["counts"]["warnings"], 0)
        self.assertEqual(result["references"]["dangling_count"], 0)
        self.assertEqual(
            result["references"]["self_reference_exempt_count"], 0)


if __name__ == "__main__":
    unittest.main()
