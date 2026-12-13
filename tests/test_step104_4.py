# -*- coding: utf-8 -*-
"""Step 104-4 測試：衍生物 deck_enabled_num 正規化為 0。

背景：官網 CardList API 回傳的衍生物（is_token=true）帶
deck_enabled_num=3，本機原樣存入 cards.json 後，驗證器
（data_validation.token_deck_enabled）對每張衍生物各報一項
警告（報告共 215 項警告中約 170 項屬此類）。

修法（module_1_database.py，建記錄時）：
- _extract_wb_card_items：is_token 者 deck_enabled_num 強制 0
- parse_raw_card：同規則（覆蓋詳情頁等其他 raw 來源）
- card_text_verify.compare_cards：衍生物不比對本機 0 與官網 3
  （否則每張衍生物改報 field_mismatch 錯誤）

覆蓋：
- extract：token -> 0、非 token 不變（3 / 限制卡 1 / 缺欄位）
- parse_raw_card：同上，另覆蓋 token 缺欄位時補 0、非 token
  缺欄位時不補鍵、is_deck_card 標記
- 端到端 extract -> parse_raw_card
- 組牌行為不變：is_deck_card / deck_copy_cap / deck_pool_cards
  與 build_meta.validate_mapped（token 入牌組報超上限 0）
- data_validation.validate_card_pool：修後 token 不再報
  token_deck_enabled；修前值（3）仍會報（規則本身未動）
- card_text_verify.compare_cards：token 本機 0 vs 官網 3 不報
  field_mismatch；非 token 本機 0 vs 官網 3 仍報

執行：python3 tests/test_step104_4.py（在 step104_4/ 目錄下）
stub 模式同 test_step5 / test_step12（本機不跑，寫好備查）。
"""
import os
import sys
import types
import unittest

for _name in ("cv2", "httpx", "imagehash"):
    if _name not in sys.modules:
        try:
            __import__(_name)
        except ImportError:
            _mod = types.ModuleType(_name)
            if _name == "imagehash":
                _mod.hex_to_hash = lambda text: int(text, 16)
                _mod.phash = lambda img, hash_size=8: 0
            sys.modules[_name] = _mod

_pydantic = types.ModuleType("pydantic")


class _BaseModel:
    def __init__(self, *args, **kwargs):
        pass


_pydantic.BaseModel = _BaseModel
_pydantic.Field = lambda default=None, **k: default
sys.modules.setdefault("pydantic", _pydantic)

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

from build_meta import validate_mapped  # noqa: E402
from card_text_verify import compare_cards  # noqa: E402
from data_validation import validate_card_pool  # noqa: E402
from module_1_database import (  # noqa: E402
    deck_copy_cap, deck_pool_cards, extract_card_items, is_deck_card,
    parse_raw_card,
)


def _common(cid, name, is_token, enabled, type_num=1, class_num=1):
    common = {
        "card_id": cid, "name": name, "atk": 2, "life": 2,
        "skill_text": "抽1張牌。", "card_set_id": 10010,
        "type": type_num, "class": class_num, "tribes": [0],
        "cost": 2, "rarity": 2, "is_token": is_token,
        "is_include_rotation": True,
        "card_image_hash": "0123456789abcdef0123456789abcdef",
        "original_card_id": None,
    }
    if enabled is not None:
        common["deck_enabled_num"] = enabled
    return common


WB_PAYLOAD = {
    "data": {
        "cards": {},
        "card_details": {
            # 衍生物：官網 deck_enabled_num=3，應正規化為 0
            "90001210": {"common": _common(
                90001210, "測試衍生物", True, 3),
                "evo": [], "style_card_list": []},
            # 衍生物：官網 deck_enabled_num=1，亦應為 0
            "90001211": {"common": _common(
                90001211, "測試衍生物二", True, 1),
                "evo": [], "style_card_list": []},
            # 一般卡：3 不變
            "10201110": {"common": _common(
                10201110, "測試從者", False, 3),
                "evo": {"skill_text": "進化時 抽1張牌。",
                        "card_image_hash":
                            "fedcba9876543210fedcba9876543210"},
                "style_card_list": []},
            # 限制卡：1 不變
            "10201111": {"common": _common(
                10201111, "測試限制卡", False, 1),
                "evo": [], "style_card_list": []},
        },
    },
}


def _official_entry(cid, name, is_token, enabled):
    return {
        "common": {
            "card_id": cid, "name": name, "cost": 2, "atk": 2,
            "life": 2, "type": 1, "class": 1,
            "card_set_id": "10010", "skill_text": "抽1張牌。",
            "is_token": is_token, "is_include_rotation": True,
            "deck_enabled_num": enabled,
        },
        "evo": {"atk": 4, "life": 4, "skill_text": ""},
    }


def _local_from_official(cid, entry, enabled):
    common, evo = entry["common"], entry["evo"]
    return {
        "id": cid, "name": common["name"],
        "cost": common["cost"], "atk": common["atk"],
        "hp": common["life"], "class_id": common["class"],
        "type": "follower", "card_set_id": common["card_set_id"],
        "is_token": common["is_token"],
        "is_include_rotation": True,
        "deck_enabled_num": enabled,
        "skill_text": common["skill_text"],
        "raw_text": common["skill_text"],
        "evo_skill_text": evo["skill_text"],
        "evo_atk": evo["atk"], "evo_life": evo["life"],
    }


class TestExtractTokenDeckEnabled(unittest.TestCase):
    def setUp(self):
        self.items = extract_card_items(WB_PAYLOAD)
        self.by_id = {i["card_id"]: i for i in self.items}

    def test_token_forced_to_zero(self):
        self.assertEqual(
            self.by_id["90001210"]["deck_enabled_num"], 0)
        self.assertEqual(
            self.by_id["90001211"]["deck_enabled_num"], 0)

    def test_non_token_unchanged(self):
        self.assertEqual(
            self.by_id["10201110"]["deck_enabled_num"], 3)
        # 限制卡 1 不被誤改為 0 或 3
        self.assertEqual(
            self.by_id["10201111"]["deck_enabled_num"], 1)

    def test_token_flag_preserved(self):
        self.assertTrue(self.by_id["90001210"]["is_token"])
        self.assertFalse(self.by_id["10201110"]["is_token"])


class TestParseRawCardTokenDeckEnabled(unittest.TestCase):
    def test_token_official_three_becomes_zero(self):
        card = parse_raw_card({
            "card_id": 90001210, "name": "測試衍生物", "type": 1,
            "class": 1, "cost": 2, "atk": 2, "life": 2,
            "is_token": True, "deck_enabled_num": 3})
        self.assertEqual(card["deck_enabled_num"], 0)
        self.assertFalse(card["is_deck_card"])

    def test_token_missing_field_gets_zero(self):
        # 詳情頁等來源缺欄位時，token 仍補 0（不留缺漏警告）
        card = parse_raw_card({
            "card_id": 90001210, "name": "測試衍生物", "type": 1,
            "class": 1, "cost": 2, "atk": 2, "life": 2,
            "is_token": True})
        self.assertEqual(card["deck_enabled_num"], 0)

    def test_non_token_unchanged(self):
        normal = parse_raw_card({
            "card_id": 10201110, "name": "測試從者", "type": 1,
            "class": 1, "cost": 2, "atk": 2, "life": 2,
            "is_token": False, "deck_enabled_num": 3})
        self.assertEqual(normal["deck_enabled_num"], 3)
        self.assertTrue(normal["is_deck_card"])
        limited = parse_raw_card({
            "card_id": 10201111, "name": "測試限制卡", "type": 1,
            "class": 1, "cost": 2, "atk": 2, "life": 2,
            "is_token": False, "deck_enabled_num": 1})
        self.assertEqual(limited["deck_enabled_num"], 1)
        disabled = parse_raw_card({
            "card_id": 10201112, "name": "測試不可組牌", "type": 1,
            "class": 1, "cost": 2, "atk": 2, "life": 2,
            "is_token": False, "deck_enabled_num": 0})
        self.assertEqual(disabled["deck_enabled_num"], 0)
        self.assertFalse(disabled["is_deck_card"])

    def test_non_token_missing_field_not_filled(self):
        # 非 token 缺欄位不補鍵（不掩蓋缺漏）
        card = parse_raw_card({
            "card_id": 10201110, "name": "測試從者", "type": 1,
            "class": 1, "cost": 2, "atk": 2, "life": 2,
            "is_token": False})
        self.assertNotIn("deck_enabled_num", card)

    def test_extract_to_parse_end_to_end(self):
        items = extract_card_items(WB_PAYLOAD)
        by_id = {i["card_id"]: i for i in items}
        card = parse_raw_card(by_id["90001210"], "abcd")
        self.assertEqual(card["deck_enabled_num"], 0)
        self.assertFalse(card["is_deck_card"])
        normal = parse_raw_card(by_id["10201110"], "abcd")
        self.assertEqual(normal["deck_enabled_num"], 3)
        self.assertTrue(normal["is_deck_card"])


class TestDeckBehaviourUnchanged(unittest.TestCase):
    def _cards(self):
        return {
            "90001210": {"id": "90001210", "name": "衍生物",
                         "class_id": 1, "is_token": True,
                         "deck_enabled_num": 0},
            "10201110": {"id": "10201110", "name": "從者",
                         "class_id": 1, "is_token": False,
                         "deck_enabled_num": 3},
            "10201111": {"id": "10201111", "name": "限制卡",
                         "class_id": 1, "is_token": False,
                         "deck_enabled_num": 1},
        }

    def test_caps(self):
        cards = self._cards()
        self.assertEqual(deck_copy_cap(cards["90001210"]), 0)
        self.assertEqual(deck_copy_cap(cards["10201110"]), 3)
        self.assertEqual(deck_copy_cap(cards["10201111"]), 1)
        self.assertFalse(is_deck_card(cards["90001210"]))
        self.assertTrue(is_deck_card(cards["10201110"]))

    def test_pool_excludes_token(self):
        pool = deck_pool_cards(self._cards())
        self.assertEqual({c["id"] for c in pool},
                         {"10201110", "10201111"})

    def test_validate_mapped_token_over_cap(self):
        cards = self._cards()
        cards["10201112"] = {"id": "10201112", "name": "從者二",
                             "class_id": 1, "is_token": False,
                             "deck_enabled_num": 3}
        for i in range(11):
            cid = f"2000{i:02d}"
            cards[cid] = {"id": cid, "name": f"填充卡{i}",
                          "class_id": 1, "is_token": False,
                          "deck_enabled_num": 3}
        # 40 張：一般卡 x3 + 限制卡 x1 + 衍生物 x1 + 從者二 x3
        # + 10 種填充卡 x3 + 1 種填充卡 x2
        deck_ids = (["10201110"] * 3 + ["10201111"] * 1
                    + ["90001210"] * 1 + ["10201112"] * 3
                    + [f"2000{i:02d}" for i in range(10)
                       for _ in range(3)]
                    + ["200010"] * 2)
        self.assertEqual(len(deck_ids), 40)
        problems, _ = validate_mapped(
            {1: [{"name": "測試構築", "deck_ids": deck_ids}]}, cards)
        self.assertTrue(any("衍生物" in p
                            and "超過同名上限 0" in p
                            for p in problems), problems)
        # 除衍生物外無其他超標（牌組其餘部分合法）
        self.assertEqual(
            [p for p in problems if "超過同名上限" in p
             and "衍生物" not in p], [])

    def test_validate_mapped_valid_deck_ok(self):
        cards = self._cards()
        cards["10201112"] = {"id": "10201112", "name": "從者二",
                             "class_id": 1, "is_token": False,
                             "deck_enabled_num": 3}
        for i in range(12):
            cid = f"2000{i:02d}"
            cards[cid] = {"id": cid, "name": f"填充卡{i}",
                          "class_id": 1, "is_token": False,
                          "deck_enabled_num": 3}
        deck_ids = (["10201110"] * 3 + ["10201111"] * 1
                    + ["10201112"] * 3
                    + [f"2000{i:02d}" for i in range(11)
                       for _ in range(3)])
        deck_ids = deck_ids[:40]
        self.assertEqual(len(deck_ids), 40)
        problems, _ = validate_mapped(
            {1: [{"name": "測試構築", "deck_ids": deck_ids}]}, cards)
        self.assertEqual(problems, [])


class TestValidationRule(unittest.TestCase):
    def _pool(self, token_enabled):
        return {
            "90001210": {
                "card_id": "90001210", "name": "測試衍生物",
                "cost": 2, "atk": 2, "hp": 2, "type": "follower",
                "class_id": 1, "card_set_id": "10010",
                "is_token": True, "deck_enabled_num": token_enabled,
                "card_image_hash":
                    "0123456789abcdef0123456789abcdef",
                "skill_text": "抽1張牌。"},
            "10201110": {
                "card_id": "10201110", "name": "測試從者",
                "cost": 2, "atk": 2, "hp": 2, "type": "follower",
                "class_id": 1, "card_set_id": "10010",
                "is_token": False, "deck_enabled_num": 3,
                "card_image_hash":
                    "0123456789abcdef0123456789abcdef",
                "skill_text": "抽1張牌。"},
        }

    def _token_warnings(self, result):
        return [w for w in result["warnings"]
                if w["code"] == "token_deck_enabled"]

    def test_fixed_value_no_warning(self):
        result = validate_card_pool(self._pool(0))
        self.assertEqual(self._token_warnings(result), [])

    def test_old_value_still_warns(self):
        # 規則本身未動：修前值 3 仍會報（防回退）
        result = validate_card_pool(self._pool(3))
        warns = self._token_warnings(result)
        self.assertEqual(len(warns), 1)
        self.assertEqual(warns[0]["card_id"], "90001210")


class TestCardTextVerifyTokenExempt(unittest.TestCase):
    def test_token_local_zero_vs_official_three_ok(self):
        entry = _official_entry("90001210", "測試衍生物", True, 3)
        local = {"90001210": _local_from_official(
            "90001210", entry, 0)}
        result = compare_cards(local, {"90001210": entry})
        mismatch = [e for e in result["errors"]
                    if e["code"] == "field_mismatch"
                    and e.get("field") == "deck_enabled_num"]
        self.assertEqual(mismatch, [], result["errors"])

    def test_non_token_local_zero_vs_official_three_errors(self):
        # 豁免只限衍生物：非 token 本機 0 vs 官網 3 仍須報錯
        entry = _official_entry("10201110", "測試從者", False, 3)
        local = {"10201110": _local_from_official(
            "10201110", entry, 0)}
        result = compare_cards(local, {"10201110": entry})
        mismatch = [e for e in result["errors"]
                    if e["code"] == "field_mismatch"
                    and e.get("field") == "deck_enabled_num"]
        self.assertEqual(len(mismatch), 1)


if __name__ == "__main__":
    unittest.main()
