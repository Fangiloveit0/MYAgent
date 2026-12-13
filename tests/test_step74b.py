# -*- coding: utf-8 -*-
"""Step74B：爬蟲資料正確性驗證（data_validation 純函式）。

合成卡池涵蓋：正常通過、缺欄位/值域、id 重複與同名疑似重複
（不同版本只警告）、expected_ids 缺卡/多卡與未提供時明示、
卡包分布/最新6彈選取/rotation 矛盾、HTML 標籤殘留、
related/specific 懸空連結與 token 連結、報告分級與截斷明示。
只 import data_validation（標準庫），不碰重模組。
"""
import copy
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


def _normal_pool():
    """8 彈各 1 張 + 1 張已連結衍生物，rotation 只在最新 6 彈。"""
    cards = {}
    for i, set_id in enumerate(range(10001, 10009)):
        cid = str(1000 + i)
        cards[cid] = _card(
            cid, card_set_id=set_id,
            is_include_rotation=set_id >= 10003)
    cards["1007"]["related_card_ids"] = ["9001"]
    cards["9001"] = _card("9001", name="衍生物甲", is_token=True,
                           deck_enabled_num=0, card_set_id=10008)
    return cards


def _codes(issues):
    return [i["code"] for i in issues]


class TestNormalPool(unittest.TestCase):
    def test_normal_pool_passes(self):
        cards = _normal_pool()
        result = dv.validate_card_pool(
            cards, expected_ids=list(cards))
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["counts"],
                         {"errors": 0, "warnings": 0,
                          "cards_with_errors": 0,
                          "cards_with_warnings": 0})
        self.assertEqual(result["total_cards"], 9)
        self.assertEqual(result["token_count"], 1)
        self.assertEqual(result["missing"]["missing_count"], 0)
        self.assertEqual(result["missing"]["extra_count"], 0)
        self.assertEqual(result["references"]["orphan_token_count"], 0)

    def test_latest_six_selection_numeric_order(self):
        result = dv.validate_card_pool(_normal_pool())
        packs = result["packs"]
        self.assertEqual(packs["latest_set_ids"],
                         ["10008", "10007", "10006",
                          "10005", "10004", "10003"])
        self.assertEqual(packs["distinct_set_count"], 8)
        self.assertEqual(packs["latest_card_count"], 7)  # 含衍生物
        self.assertEqual(packs["older_card_count"], 2)
        self.assertEqual(packs["missing_card_set_id_count"], 0)
        self.assertFalse(packs["rotation"]["contradiction"])
        # 分布新到舊
        self.assertEqual(list(packs["distribution"])[0], "10008")

    def test_latest_packs_zero_means_all(self):
        result = dv.validate_card_pool(_normal_pool(), latest_packs=0)
        self.assertEqual(len(result["packs"]["latest_set_ids"]), 8)
        self.assertEqual(result["packs"]["older_card_count"], 0)

    def test_no_expected_ids_states_unverifiable(self):
        result = dv.validate_card_pool(_normal_pool())
        self.assertFalse(result["missing"]["expected_provided"])
        self.assertIsNone(result["missing"]["missing_count"])
        self.assertIn("無法驗證缺漏總數", result["missing"]["note"])
        report = dv.format_data_validation_report(result)
        self.assertIn("無法驗證缺漏總數", report)
        self.assertIn("結論：通過", report)

    def test_unknown_fields_not_errors_and_input_not_mutated(self):
        cards = _normal_pool()
        cards["1000"]["some_future_field"] = {"x": 1}
        snapshot = copy.deepcopy(cards)
        result = dv.validate_card_pool(cards)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(cards, snapshot)

    def test_raw_crawl_aliases_accepted(self):
        raw = [{
            "card_id": "2001", "card_name": "原始卡", "cost": 3,
            "atk": 3, "life": 4, "type": 1, "class": 2,
            "skill_disc": "守護", "card_set_id": "10008",
            "is_token": False, "deck_enabled_num": 3,
            "card_image_hash": "abc", "name_ja": "生カード",
            "is_include_rotation": True,
        }, {
            "card_id": "2002", "card_name": "原始法術", "cost": 1,
            "atk": 0, "life": 0, "type": 2, "class": 0,
            "skill_disc": "造成2點傷害", "card_set_id": "10008",
            "is_token": False, "deck_enabled_num": 3,
            "card_image_hash": "def", "name_ja": "生スペル",
            "is_include_rotation": True,
        }]
        result = dv.validate_card_pool(raw)
        self.assertEqual(result["status"], "pass", result["errors"]
                         + result["warnings"])


class TestFieldAndValueChecks(unittest.TestCase):
    def test_missing_core_fields_are_errors(self):
        card = _card("3001")
        for field in ("name", "cost", "atk", "hp", "type",
                      "class_id"):
            del card[field]
        result = dv.validate_card_pool([card])
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "error")
        for field in ("name", "cost", "atk", "hp", "type",
                      "class_id"):
            self.assertEqual(
                result["field_missing"][field]["missing_count"], 1)
        self.assertIn("3001", result["per_card_issues"])

    def test_missing_optional_fields_warn_and_count(self):
        card = _card("3002")
        for field in ("card_set_id", "is_token",
                      "deck_enabled_num", "card_image_hash",
                      "name_ja", "skill_text"):
            del card[field]
        result = dv.validate_card_pool([card])
        self.assertTrue(result["ok"])  # 只有警告
        self.assertEqual(result["status"], "warning")
        self.assertEqual(result["name_ja_missing_count"], 1)
        self.assertEqual(
            result["field_missing"]["card_set_id"]["card_ids"],
            ["3002"])
        self.assertEqual(result["packs"]["missing_card_set_id_count"],
                         1)
        self.assertIn("no_card_set_id", _codes(result["warnings"]))
        self.assertIn("missing_name_ja_aggregate",
                      _codes(result["warnings"]))

    def test_empty_skill_text_counted_not_missing(self):
        result = dv.validate_card_pool([_card("3003", skill_text="")])
        stat = result["field_missing"]["skill_text"]
        self.assertEqual(stat["missing_count"], 0)
        self.assertEqual(stat["empty_count"], 1)
        self.assertEqual(result["status"], "pass")

    def test_value_ranges(self):
        cards = [
            # Step104-2：cost 上限已放寬為 18（官方最大值），
            # 超值域例改用 19（原 11 現為合法值）。
            _card("3101", cost=19),
            _card("3102", cost=-1),
            _card("3103", class_id=8),
            _card("3104", atk=-2),
            _card("3105", hp=0),                    # 從者 hp 必須 >0
            _card("3106", cost="三"),                # 非整數
            _card("3107", type="dragon"),           # 非法 type
            _card("3108", deck_enabled_num=-1),
        ]
        result = dv.validate_card_pool(cards)
        self.assertFalse(result["ok"])
        codes = _codes(result["errors"])
        self.assertEqual(codes.count("out_of_range"), 5)
        self.assertIn("follower_hp", codes)
        self.assertIn("bad_type", codes)
        self.assertIn("bad_type_value", codes)

    def test_spell_body_and_unknown_type_only_warn(self):
        cards = [
            _card("3201", type="spell", atk=3, hp=3),
            _card("3202", type="unknown"),
            _card("3203", type=99),  # WB 未知編號 -> unknown 警告
            _card("3204", cost="4"),  # 數字字串警告但值域 OK
        ]
        result = dv.validate_card_pool(cards)
        self.assertTrue(result["ok"], result["errors"])
        codes = _codes(result["warnings"])
        self.assertEqual(codes.count("non_follower_body"), 2)
        self.assertEqual(codes.count("unknown_type"), 2)
        self.assertIn("numeric_string", codes)

    def test_fallback_name_and_alias_mismatch_warn(self):
        card = _card("3301", name="Card_3301", life=9)  # hp=2 vs 9
        result = dv.validate_card_pool([card])
        codes = _codes(result["warnings"])
        self.assertIn("fallback_name", codes)
        self.assertIn("alias_mismatch", codes)

    def test_dict_key_id_mismatch_is_error(self):
        result = dv.validate_card_pool({"9999": _card("3401")})
        self.assertIn("id_key_mismatch", _codes(result["errors"]))

    def test_empty_and_malformed_pool(self):
        self.assertEqual(dv.validate_card_pool([])["status"], "error")
        self.assertEqual(dv.validate_card_pool(None)["status"],
                         "error")
        result = dv.validate_card_pool([_card("3501"), "junk"])
        self.assertIn("card_not_dict", _codes(result["errors"]))


class TestDuplicatesAndMissing(unittest.TestCase):
    def test_duplicate_id_is_error(self):
        cards = [_card("4001"), _card("4001", name="另一張")]
        result = dv.validate_card_pool(cards)
        self.assertFalse(result["ok"])
        self.assertEqual(
            result["duplicates"]["duplicate_ids"],
            [{"id": "4001", "count": 2, "indices": [0, 1]}])
        self.assertIn("duplicate_id", _codes(result["errors"]))

    def test_same_name_different_version_only_warns(self):
        cards = [
            _card("4101", name="同名卡", card_set_id=10001,
                  is_include_rotation=False),
            _card("4102", name="同名卡", card_set_id=10008),
            # 同名但費用不同：不算疑似重複
            _card("4103", name="同名卡", cost=5, card_set_id=10008),
        ]
        result = dv.validate_card_pool(cards)
        self.assertTrue(result["ok"], result["errors"])
        suspected = result["duplicates"]["suspected_duplicates"]
        self.assertEqual(len(suspected), 1)
        self.assertEqual(suspected[0]["ids"], ["4101", "4102"])
        self.assertFalse(suspected[0]["same_card_set"])
        self.assertIn("suspected_duplicate",
                      _codes(result["warnings"]))

    def test_expected_missing_and_extra(self):
        cards = [_card("4201"), _card("4202")]
        result = dv.validate_card_pool(
            cards, expected_ids=["4201", "4203", "4204"])
        self.assertFalse(result["ok"])  # 缺卡是錯誤
        self.assertEqual(result["missing"]["missing_ids"],
                         ["4203", "4204"])
        self.assertEqual(result["missing"]["extra_ids"], ["4202"])
        self.assertIn("missing_expected_cards",
                      _codes(result["errors"]))
        self.assertIn("extra_cards", _codes(result["warnings"]))

    def test_dangling_reference_and_orphan_token(self):
        cards = [
            _card("4301", related_card_ids=["9999"],
                  specific_effect_card_ids=["4302"]),
            _card("4302", is_token=True, deck_enabled_num=0),
            _card("4303", is_token=True, deck_enabled_num=0,
                  name="孤兒衍生物"),
            _card("4304", is_token=True, deck_enabled_num=0,
                  name="有原卡衍生物", original_card_id="4301"),
        ]
        result = dv.validate_card_pool(cards)
        self.assertFalse(result["ok"])
        self.assertEqual(result["references"]["dangling_count"], 1)
        self.assertEqual(result["references"]["dangling"][0],
                         {"card_id": "4301",
                          "field": "related_card_ids",
                          "ref_id": "9999"})
        self.assertEqual(result["references"]["orphan_token_ids"],
                         ["4303"])
        self.assertEqual(result["references"]["linked_token_count"],
                         2)


class TestPacksAndText(unittest.TestCase):
    def test_rotation_contradiction(self):
        # 最新 6 彈是 10003-10008，但 rotation 只在舊彈
        # 10001/10002 -> 與 compile 相同定義的矛盾。
        cards = {}
        for i, set_id in enumerate(range(10001, 10009)):
            cid = str(5000 + i)
            cards[cid] = _card(
                cid, card_set_id=set_id,
                is_include_rotation=set_id <= 10002)
        result = dv.validate_card_pool(cards)
        self.assertTrue(result["ok"])  # 矛盾是警告，compile 會改篩
        self.assertTrue(result["packs"]["rotation"]["contradiction"])
        self.assertIn("rotation_contradiction",
                      _codes(result["warnings"]))
        report = dv.format_data_validation_report(result)
        self.assertIn("與最新彈矛盾：是", report)

    def test_rotation_partially_outside_latest_warns(self):
        cards = _normal_pool()
        cards["1000"]["is_include_rotation"] = True  # 10001 舊彈
        result = dv.validate_card_pool(cards)
        self.assertFalse(result["packs"]["rotation"]["contradiction"])
        self.assertEqual(
            result["packs"]["rotation"]["outside_latest_count"], 1)
        self.assertIn("rotation_outside_latest",
                      _codes(result["warnings"]))

    def test_non_numeric_set_id_sorted_after_numeric(self):
        cards = [_card("5101", card_set_id=10008),
                 _card("5102", card_set_id="promo"),
                 _card("5103", card_set_id=10002,
                       is_include_rotation=False)]
        result = dv.validate_card_pool(cards, latest_packs=2)
        self.assertEqual(result["packs"]["latest_set_ids"],
                         ["10008", "10002"])
        self.assertEqual(result["packs"]["non_numeric_set_ids"],
                         ["promo"])
        self.assertIn("non_numeric_card_set_id",
                      _codes(result["warnings"]))

    def test_html_tag_residue_is_error(self):
        cards = [
            _card("5201",
                  skill_text="<color=Keyword>守護</color>"),
            _card("5202", skill_text="正常文字",
                  evo_skill_text="進化時<br>抽牌"),
            _card("5203", skill_text="守護"),
        ]
        result = dv.validate_card_pool(cards)
        self.assertFalse(result["ok"])
        self.assertEqual(result["html_tag_card_count"], 2)
        self.assertEqual(
            _codes(result["errors"]).count("html_tag_residue"), 2)

    def test_name_ja_missing_stats(self):
        cards = [_card("5301"), _card("5302", name_ja=""),
                 _card("5303")]
        del cards[2]["name_ja"]
        result = dv.validate_card_pool(cards)
        self.assertEqual(result["name_ja_missing_count"], 2)
        stat = result["field_missing"]["name_ja"]
        self.assertEqual(stat["missing_count"], 2)
        self.assertEqual(stat["empty_count"], 1)


class TestReport(unittest.TestCase):
    def test_report_grading_and_sections(self):
        cards = [_card("6001", cost=99),
                 _card("6002", type="unknown")]
        report = dv.format_data_validation_report(
            dv.validate_card_pool(cards, expected_ids=["6001"]))
        self.assertIn("結論：錯誤", report)
        for section in ("【欄位完整性】", "【重複檢查】",
                        "【缺漏與連結】", "【卡包篩選】",
                        "【錯誤清單】", "【警告清單】"):
            self.assertIn(section, report)
        self.assertIn("[6001]", report)

    def test_report_truncation_is_explicit(self):
        cards = [_card(str(7000 + i), cost=99) for i in range(80)]
        result = dv.validate_card_pool(cards)
        self.assertEqual(result["counts"]["errors"], 80)
        report = dv.format_data_validation_report(result)
        self.assertIn(
            f"顯示 {dv.REPORT_ISSUE_LIMIT} / 共 80 項", report)
        self.assertIn("截斷", report)

    def test_per_card_issue_cap(self):
        card = _card("8001", cost=99, class_id=99, atk=-1, hp=-1,
                     type="bogus", deck_enabled_num=-5,
                     skill_text="<b>x</b>", evo_skill_text="<i>y</i>",
                     raw_text="<u>z</u>",
                     related_card_ids=[str(90000 + i)
                                       for i in range(15)])
        for field in ("name", "card_set_id", "is_token",
                      "card_image_hash"):
            del card[field]
        result = dv.validate_card_pool([card])
        self.assertGreater(result["per_card_issue_counts"]["8001"],
                           len(result["per_card_issues"]["8001"]))
        self.assertLessEqual(len(result["per_card_issues"]["8001"]),
                             dv.MAX_ISSUES_PER_CARD)

    def test_report_handles_malformed_result(self):
        self.assertIn("無法產生報告",
                      dv.format_data_validation_report(None))


if __name__ == "__main__":
    unittest.main()
