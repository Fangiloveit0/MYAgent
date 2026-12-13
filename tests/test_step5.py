"""Step 5 測試：CardList API 端點定版解析 / 映射 / 分頁 / 寫入策略。

執行：python3 tests/test_step5.py（在 step5/ 目錄下）
Linux 無 cv2/imagehash 等，以 stub 替代（同 test_step4 模式）。
Fixture 結構依使用者 crawl_network_log.txt 與主代理實測回應。
"""
import json
import os
import sys
import types
import unittest

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))


def _install_stubs():
    cv2 = types.ModuleType("cv2")
    cv2.COLOR_BGR2RGB = 4
    cv2.cvtColor = lambda img, code: img
    sys.modules.setdefault("cv2", cv2)

    httpx = types.ModuleType("httpx")
    httpx.Client = object
    sys.modules.setdefault("httpx", httpx)

    imagehash = types.ModuleType("imagehash")

    class FakeHash:
        def __init__(self, bits):
            self.bits = tuple(bits)

        def __sub__(self, other):
            return sum(a != b for a, b in zip(self.bits, other.bits))

        def __str__(self):
            value = 0
            for b in self.bits:
                value = (value << 1) | int(b)
            return format(value, "016x")

    def phash(img, hash_size=8):
        small = img.convert("L").resize((hash_size, hash_size))
        pixels = list(small.getdata())
        mean = sum(pixels) / len(pixels)
        return FakeHash([p > mean for p in pixels])

    def hex_to_hash(text):
        value = int(text, 16)
        return FakeHash([(value >> (63 - i)) & 1 for i in range(64)])

    imagehash.phash = phash
    imagehash.hex_to_hash = hex_to_hash
    sys.modules.setdefault("imagehash", imagehash)


_install_stubs()

from module_1_database import (  # noqa: E402
    api_page_offsets, build_card_image_url, build_card_list_api_url,
    card_image_url, cards_to_write, clean_skill_text, extract_card_items,
    is_card_payload_url, parse_raw_card,
    should_continue_api_pagination, try_parse_card_payload,
)

HASH_SPELL = "917e0123456789abcdef0123456789ab"
HASH_FOLLOWER = "0123456789abcdef0123456789abcdef"
HASH_EVO = "fedcba9876543210fedcba9876543210"
HASH_AMULET = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

WB_PAYLOAD = {
    "data_headers": {"result_code": 1},
    "data": {
        "cards": {
            "10461210": {"related_card_ids": [10461211],
                         "specific_effect_card_ids": []},
            "10201110": {"related_card_ids": [],
                         "specific_effect_card_ids": [90000001]},
            "10503210": {"related_card_ids": [],
                         "specific_effect_card_ids": []},
        },
        "card_details": {
            # type=2 法術、class=6 主教（範例驗證）
            "10461210": {
                "common": {
                    "card_id": 10461210, "name": "測試法術",
                    "atk": 0, "life": 0,
                    "skill_text": "<color=Keyword>【策動】</color>"
                                  "抽取1張卡片。",
                    "card_set_id": 10004, "type": 2, "class": 6,
                    "tribes": [0], "cost": 0, "rarity": 1,
                    "is_token": False, "is_include_rotation": False,
                    "deck_enabled_num": 3,
                    "card_image_hash": HASH_SPELL,
                    "original_card_id": None,
                },
                "evo": [],
                "style_card_list": [],
            },
            # type=1 從者、class=1 精靈，evo 為 dict
            "10201110": {
                "common": {
                    "card_id": 10201110, "name": "測試從者",
                    "atk": 2, "life": 2,
                    "skill_text": "<color=Keyword>【守護】</color>",
                    "card_set_id": 10001, "type": 1, "class": 1,
                    "tribes": [0], "cost": 2, "rarity": 2,
                    "is_token": False, "is_include_rotation": True,
                    "deck_enabled_num": 3,
                    "card_image_hash": HASH_FOLLOWER,
                    "original_card_id": None,
                },
                "evo": {
                    "skill_text": "進化時 抽取1張卡片。",
                    "card_image_hash": HASH_EVO,
                },
                "style_card_list": [{"card_id": 10201111}],
            },
            # type=3 護符、class=0 中立
            "10503210": {
                "common": {
                    "card_id": 10503210, "name": "測試護符",
                    "atk": 0, "life": 0,
                    "skill_text": "【證據】",
                    "card_set_id": 10005, "type": 3, "class": 0,
                    "tribes": [0], "cost": 1, "rarity": 1,
                    "is_token": True, "is_include_rotation": False,
                    "deck_enabled_num": 3,
                    "card_image_hash": HASH_AMULET,
                    "original_card_id": 10503209,
                },
                "evo": [],
                "style_card_list": [],
            },
        },
    },
}


class TestApiUrlAndPagination(unittest.TestCase):
    def test_api_url_default(self):
        self.assertEqual(
            build_card_list_api_url(0),
            "https://shadowverse-wb.com/web/CardList/cardList"
            "?offset=0&class=0,1,2,3,4,5,6,7&cost=0,1,2,3,4,5,6,7,8,9,10")
        self.assertIn("offset=870&", build_card_list_api_url(870))

    def test_api_url_custom_filters(self):
        url = build_card_list_api_url(30, classes=[0, 6], costs=[0, 1])
        self.assertIn("offset=30&class=0,6&cost=0,1", url)

    def test_offsets(self):
        self.assertEqual(api_page_offsets(3), [0, 30, 60])
        self.assertEqual(api_page_offsets(30)[-1], 870)
        self.assertEqual(api_page_offsets(0), [])

    def test_pagination_termination(self):
        self.assertTrue(should_continue_api_pagination(30))
        self.assertFalse(should_continue_api_pagination(17))  # 最後一頁
        self.assertFalse(should_continue_api_pagination(0))   # 空頁停止

    def test_api_url_is_payload(self):
        self.assertTrue(is_card_payload_url(
            build_card_list_api_url(0), "application/json"))
        self.assertTrue(is_card_payload_url(
            build_card_list_api_url(30), "application/json; charset=utf-8"))


class TestWbExtract(unittest.TestCase):
    def setUp(self):
        self.items = extract_card_items(WB_PAYLOAD)
        self.by_id = {i["card_id"]: i for i in self.items}

    def test_extract_all_cards(self):
        self.assertEqual(len(self.items), 3)
        self.assertEqual(set(self.by_id),
                         {"10461210", "10201110", "10503210"})

    def test_type_mapping(self):
        # WB type 與舊 char_type 不同：1 從者 / 2 法術 / 3 護符
        self.assertEqual(self.by_id["10201110"]["type"], "follower")
        self.assertEqual(self.by_id["10461210"]["type"], "amulet")  # Step87 type2=護符
        self.assertEqual(self.by_id["10503210"]["type"], "amulet")
        # 原始值與舊 char_type 語意一併保留
        self.assertEqual(self.by_id["10461210"]["raw_type"], 2)
        self.assertEqual(self.by_id["10461210"]["char_type"], 2)
        self.assertEqual(self.by_id["10503210"]["char_type"], 2)

    def test_class_mapping(self):
        self.assertEqual(self.by_id["10461210"]["class_id"], 6)
        self.assertEqual(self.by_id["10461210"]["clan"], 6)
        self.assertEqual(self.by_id["10461210"]["raw_class"], 6)
        self.assertEqual(self.by_id["10201110"]["class_id"], 1)
        self.assertEqual(self.by_id["10503210"]["class_id"], 0)

    def test_common_fields_and_metadata(self):
        spell = self.by_id["10461210"]
        self.assertEqual((spell["name"], spell["cost"],
                          spell["atk"], spell["life"]),
                         ("測試法術", 0, 0, 0))
        self.assertEqual(spell["deck_enabled_num"], 3)
        self.assertFalse(spell["is_token"])
        self.assertFalse(spell["is_include_rotation"])
        self.assertEqual(spell["related_card_ids"], ["10461211"])
        self.assertEqual(spell["specific_effect_card_ids"], [])
        self.assertEqual(spell["source"], "api")
        amulet = self.by_id["10503210"]
        self.assertTrue(amulet["is_token"])
        self.assertEqual(amulet["original_card_id"], 10503209)

    def test_evo_dict_and_empty_list(self):
        follower = self.by_id["10201110"]
        self.assertEqual(follower["evo_skill_text"], "進化時 抽取1張卡片。")
        self.assertEqual(follower["evo_card_image_hash"], HASH_EVO)
        self.assertEqual(follower["specific_effect_card_ids"], ["90000001"])
        spell = self.by_id["10461210"]  # evo=[] 不應出錯
        self.assertEqual(spell["evo_skill_text"], "")
        self.assertEqual(spell["evo_card_image_hash"], "")

    def test_skill_text_cleaned(self):
        self.assertEqual(self.by_id["10461210"]["skill_text"],
                         "【策動】抽取1張卡片。")
        self.assertEqual(self.by_id["10201110"]["skill_disc"], "【守護】")

    def test_image_url_from_hash_cht_default(self):
        self.assertEqual(
            self.by_id["10461210"]["card_image_url"],
            "https://shadowverse-wb.com/uploads/card_image/cht/card/"
            f"{HASH_SPELL}.png")

    def test_image_lang_parameter(self):
        items = extract_card_items(WB_PAYLOAD, image_lang="en")
        self.assertIn("/card_image/eng/card/", items[0]["card_image_url"])

    def test_try_parse_wb_body(self):
        items, error = try_parse_card_payload(
            json.dumps(WB_PAYLOAD, ensure_ascii=False),
            url=build_card_list_api_url(0))
        self.assertEqual(error, "")
        self.assertEqual(len(items), 3)

    def test_malformed_details_skipped(self):
        payload = {"data": {"cards": {}, "card_details": {
            "1": {"common": {"card_id": 1, "name": "x", "type": 9,
                             "class": 0, "cost": 1}},
            "2": {"evo": []},          # 無 common 跳過
            "3": "not a dict",         # 非 dict 跳過
        }}}
        items = extract_card_items(payload)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["type"], "unknown")  # 未知 type 不臆測
        self.assertEqual(items[0]["raw_type"], 9)


class TestCleanSkillText(unittest.TestCase):
    def test_color_tag_keeps_keyword(self):
        self.assertEqual(
            clean_skill_text("<color=Keyword>【疾馳】</color>"),
            "【疾馳】")

    def test_nested_and_br_and_entity(self):
        self.assertEqual(
            clean_skill_text("<b>守護</b><br>抽取1張卡片。&amp;回復"),
            "守護\n抽取1張卡片。&回復")

    def test_empty(self):
        self.assertEqual(clean_skill_text(""), "")
        self.assertEqual(clean_skill_text(None), "")


class TestImageUrlBuilding(unittest.TestCase):
    def test_build_cht_and_eng(self):
        self.assertEqual(
            build_card_image_url(HASH_SPELL),
            "https://shadowverse-wb.com/uploads/card_image/cht/card/"
            f"{HASH_SPELL}.png")
        self.assertIn("/eng/", build_card_image_url(HASH_SPELL, lang="en"))

    def test_invalid_hash_rejected(self):
        self.assertEqual(build_card_image_url(""), "")
        self.assertEqual(build_card_image_url(None), "")
        self.assertEqual(build_card_image_url("../etc/passwd"), "")

    def test_card_image_url_hash_fallback(self):
        self.assertEqual(
            card_image_url({"card_image_hash": HASH_SPELL}),
            build_card_image_url(HASH_SPELL))
        # 自帶 URL 優先
        self.assertEqual(
            card_image_url({"card_image_url": "https://x.example/c.png",
                            "card_image_hash": HASH_SPELL}),
            "https://x.example/c.png")
        self.assertEqual(card_image_url({"card_id": 1}), "")


class TestParseRawCardWb(unittest.TestCase):
    def setUp(self):
        self.by_id = {i["card_id"]: i
                      for i in extract_card_items(WB_PAYLOAD)}

    def test_parse_spell(self):
        card = parse_raw_card(self.by_id["10461210"], "abcd")
        self.assertEqual(card["type"], "amulet")  # Step87 type2=護符
        self.assertEqual(card["class_id"], 6)
        self.assertEqual(card["cost"], 0)
        self.assertEqual(card["effects"]["draw"], 1)
        self.assertEqual(card["raw_type"], 2)
        self.assertEqual(card["raw_class"], 6)
        self.assertEqual(card["card_image_hash"], HASH_SPELL)
        self.assertEqual(card["related_card_ids"], ["10461211"])
        self.assertTrue(card["image_url"].endswith(f"{HASH_SPELL}.png"))
        self.assertNotIn("<color", card["raw_text"])

    def test_parse_follower_keywords_and_evo(self):
        card = parse_raw_card(self.by_id["10201110"])
        self.assertEqual(card["type"], "follower")
        self.assertIn("ward", card["keywords"])  # 清理後關鍵字保留
        self.assertEqual(card["evo_skill_text"], "進化時 抽取1張卡片。")
        # Step74：raw_text 只含本體文，進化文不污染本體
        # （原合併使進化關鍵字/效果誤入本體）
        self.assertNotIn("進化時", card["raw_text"])

    def test_parse_numeric_wb_type_directly(self):
        # 未經 extract、type 直接為 WB 數字編號
        spell = parse_raw_card({"card_id": 1, "type": 4, "class": 3,
                                "cost": 1})
        self.assertEqual(spell["type"], "spell")  # Step87 type4=法術
        amulet2 = parse_raw_card({"card_id": 5, "type": 2, "cost": 1})
        self.assertEqual(amulet2["type"], "amulet")
        self.assertEqual(spell["class_id"], 3)
        amulet = parse_raw_card({"card_id": 2, "type": 3, "cost": 1})
        self.assertEqual(amulet["type"], "amulet")
        unknown = parse_raw_card({"card_id": 3, "type": 9, "cost": 1})
        self.assertEqual(unknown["type"], "unknown")

    def test_parse_skill_tag_cleaning(self):
        card = parse_raw_card({
            "card_id": 4, "type": "follower", "cost": 2,
            "skill_text": "<color=Keyword>【疾馳】</color>入場曲 "
                          "抽取2張卡片。"})
        self.assertIn("storm", card["keywords"])
        self.assertEqual(card["effects"]["draw"], 2)
        self.assertNotIn("<", card["raw_text"])


class TestCardsToWrite(unittest.TestCase):
    def test_api_overwrites_dom_stub(self):
        merged = {"1": {"source": "api"}, "2": {"source": "dom_list"},
                  "3": {"source": "api"}}
        existing = {"1": {"source": "dom_list", "name": "Card_1"},
                    "2": {"source": "api", "name": "完整卡"}}
        # 1: API 覆寫 stub；2: DOM 不降級既有完整資料；3: 新卡寫入
        self.assertEqual(cards_to_write(merged, existing), ["1", "3"])

    def test_dom_detail_stub(self):
        merged = {"1": {"source": "dom_list"}}
        existing = {"1": {"source": "dom_list", "name": "Card_1"}}
        self.assertEqual(cards_to_write(merged, existing), [])
        self.assertEqual(
            cards_to_write(merged, existing, detail=True), ["1"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
