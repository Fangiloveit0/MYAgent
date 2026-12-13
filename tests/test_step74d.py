"""Step74 子任務 E 測試：爬蟲欄位錯位深查（module_1_database）。

涵蓋 _extract_wb_card_items common/evo 分離與缺漏明示、
parse_raw_card 進化文不污染本體/缺漏佔位標記/type 不預設、
parse_card_detail_html 內嵌 JSON 作用域/區段/多行技能、
clean_skill_text 標籤與段落完整性。探鼠型案例：common 1/1
+ evo 3/2 + 空場條件文，本體身材必須 1/1。
執行：python3 tests/test_step74d.py（在 step74/ 目錄下）
"""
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
    imagehash.phash = lambda *a, **k: None
    imagehash.hex_to_hash = lambda text: None
    sys.modules.setdefault("imagehash", imagehash)


_install_stubs()

from module_1_database import (  # noqa: E402
    _stat_variants, clean_skill_text, extract_card_items,
    parse_card_detail_html, parse_raw_card,
)


def wb_payload(common, evo=None, key=None):
    cid = str(key or common.get("card_id") or "111")
    return {"data": {"cards": {}, "card_details": {cid: {
        "common": common, "evo": [] if evo is None else evo,
        "style_card_list": []}}}}


MOUSE_COMMON = {
    "card_id": 111, "name": "探鼠型", "atk": 1, "life": 1,
    "cost": 1, "type": 1, "class": 1,
    "skill_text": "若自己的場上沒有其他從者，則這張卡的攻擊力/生命值變為3/2。",
}
MOUSE_EVO = {
    "atk": 3, "life": 2, "cost": 9, "name": "進化探鼠",
    "type": 2, "class": 6,
    "skill_text": "【疾馳】進化時 給予敵方主戰者5點傷害。",
}


class TestExtractCommonEvoSeparation(unittest.TestCase):
    def test_mouse_body_stats_from_common_only(self):
        item = extract_card_items(wb_payload(MOUSE_COMMON, MOUSE_EVO))[0]
        self.assertEqual((item["atk"], item["life"], item["hp"]), (1, 1, 1))
        self.assertEqual((item["evo_atk"], item["evo_life"]), (3, 2))
        self.assertEqual((item["cost"], item["name"], item["type"],
                          item["class_id"]),
                         (1, "探鼠型", "follower", 1))
        self.assertNotIn("疾馳", item["skill_text"])
        self.assertIn("疾馳", item["evo_skill_text"])
        self.assertNotIn("missing_fields", item)
        card = parse_raw_card(item)
        self.assertEqual((card["atk"], card["hp"]), (1, 1))
        self.assertEqual((card["evo_atk"], card["evo_life"]), (3, 2))

    def test_missing_common_fields_marked_not_masked(self):
        item = extract_card_items(wb_payload(
            {"card_id": 222, "type": 1},
            {"atk": 7, "life": 7, "skill_text": "【疾馳】"}))[0]
        # evo 身材/技能不 fallback 補本體；佔位值必標 missing
        self.assertEqual((item["atk"], item["life"], item["cost"]), (0, 0, 0))
        for field in ("name", "cost", "atk", "hp", "class_id"):
            self.assertIn(field, item["missing_fields"])
        card = parse_raw_card(item)
        self.assertEqual((card["atk"], card["hp"]), (0, 0))
        self.assertNotIn("storm", card["keywords"])
        for field in ("name", "cost", "atk", "hp", "class_id"):
            self.assertIn(field, card["missing_fields"])

    def test_evo_partial_stats_no_fake_zero(self):
        for evo in ({"life": 5}, {"atk": None, "life": 5},
                    {"atk": "x", "life": 5}):
            item = extract_card_items(wb_payload(
                dict(MOUSE_COMMON), evo))[0]
            self.assertNotIn("evo_atk", item)
            self.assertEqual(item["evo_life"], 5)
            self.assertIn("evo_atk", item["missing_fields"])
            card = parse_raw_card(item)
            self.assertEqual(_stat_variants(card), [(1, 1)])

    def test_evo_skill_only_shape_not_missing(self):
        # 真實 API evo 可能只有 skill/hash，兩邊身材皆缺不標缺漏
        item = extract_card_items(wb_payload(
            dict(MOUSE_COMMON), {"skill_text": "進化時 抽取1張卡片。"}))[0]
        self.assertNotIn("evo_atk", item)
        self.assertNotIn("missing_fields", item)

    def test_id_mismatch_and_bool_string(self):
        item = extract_card_items(wb_payload(
            {**MOUSE_COMMON, "card_id": 999, "is_token": "false"},
            key="111"))[0]
        self.assertEqual(item["card_id"], "111")
        self.assertIn("card_id", item["field_conflicts"])
        self.assertFalse(item["is_token"])

    def test_invalid_numeric_types_marked(self):
        item = extract_card_items(wb_payload(
            {**MOUSE_COMMON, "cost": True, "atk": 1.5, "class": "x"}))[0]
        for field in ("cost", "atk", "class_id"):
            self.assertIn(field, item["missing_fields"])


class TestParseRawCardEvoPollution(unittest.TestCase):
    def test_evo_keyword_and_damage_not_in_body(self):
        card = parse_raw_card({
            "card_id": 1, "name": "鼠", "cost": 1, "atk": 1, "life": 1,
            "type": 1, "class": 1,
            "skill_text": "【守護】",
            "evo_skill_text": "【疾馳】進化時 給予敵方主戰者5點傷害。"
                              "給予1個敵方從者3點傷害。"})
        self.assertEqual(card["keywords"], ["ward"])
        self.assertEqual(card["effects"]["dmg_face"], 0)
        self.assertEqual(card["effects"]["dmg_follower"], 0)
        self.assertEqual(card["target"], "none")
        self.assertEqual(card["raw_text"], "【守護】")
        self.assertIn("疾馳", card["evo_skill_text"])

    def test_evo_only_text_body_empty(self):
        card = parse_raw_card({
            "card_id": 1, "cost": 1, "type": 1,
            "evo_skill_text": "【疾馳】抽取2張卡片。"})
        self.assertEqual(card["raw_text"], "")
        self.assertEqual(card["keywords"], [])
        self.assertEqual(card["effects"]["draw"], 0)
        self.assertIn("疾馳", card["evo_skill_text"])

    def test_same_body_evo_text_both_kept_once(self):
        card = parse_raw_card({
            "card_id": 1, "cost": 1, "type": 1,
            "skill_text": "【守護】", "evo_skill_text": "【守護】"})
        self.assertEqual(card["raw_text"], "【守護】")
        self.assertEqual(card["skill_text"], "【守護】")
        self.assertEqual(card["evo_skill_text"], "【守護】")

    def test_legacy_combined_raw_text_strips_evo(self):
        card = parse_raw_card({
            "card_id": 1, "cost": 1, "type": 1,
            "raw_text": "【守護】 【疾馳】",
            "evo_skill_text": "【疾馳】"})
        self.assertEqual(card["raw_text"], "【守護】")
        self.assertEqual(card["keywords"], ["ward"])

    def test_alias_dedupe_and_newline_join(self):
        card = parse_raw_card({
            "card_id": 1, "cost": 1, "type": 1,
            "skill_disc": "【守護】",
            "skill_text": "【守護】入場曲 抽取1張卡片。"})
        self.assertEqual(card["raw_text"], "【守護】入場曲 抽取1張卡片。")
        card = parse_raw_card({
            "card_id": 1, "cost": 1, "type": 1,
            "skill_disc": "若場上沒有其他從者",
            "skill_text": "則變為3/2。"})
        self.assertEqual(card["raw_text"], "若場上沒有其他從者\n則變為3/2。")


class TestParseRawCardMissing(unittest.TestCase):
    def test_empty_raw_all_missing_unknown_type(self):
        card = parse_raw_card({"card_id": 9})
        self.assertEqual(card["type"], "unknown")  # 不預設 follower
        self.assertEqual(card["name"], "Card_9")
        self.assertEqual(card["cost"], 1)  # 相容佔位，但必標 missing
        for field in ("name", "cost", "atk", "hp", "type", "class_id"):
            self.assertIn(field, card["missing_fields"])

    def test_garbage_type_not_follower(self):
        for raw in ({"char_type": 9}, {"type": "bogus"},
                    {"type": 1.5}, {"type": True}):
            card = parse_raw_card({"card_id": 1, "cost": 1, **raw})
            self.assertEqual(card["type"], "unknown", raw)
            self.assertIn("type", card["missing_fields"], raw)

    def test_unknown_wb_code_not_missing(self):
        card = parse_raw_card({"card_id": 1, "cost": 1, "type": 9})
        self.assertEqual(card["type"], "unknown")
        self.assertNotIn("type", card.get("missing_fields", []))

    def test_hp_alias_priority_and_conflict(self):
        card = parse_raw_card({"card_id": 1, "cost": 1, "type": 1,
                               "life": None, "hp": 5})
        self.assertEqual(card["hp"], 5)
        card = parse_raw_card({"card_id": 1, "cost": 1, "type": 1,
                               "life": 0, "hp": 5})
        self.assertEqual(card["hp"], 0)  # life 優先
        self.assertIn("hp", card["field_conflicts"])

    def test_empty_alias_does_not_mask_valid(self):
        card = parse_raw_card({"card_id": 1, "cost": 1, "type": 1,
                               "clan": "", "class_id": 6})
        self.assertEqual(card["class_id"], 6)

    def test_spell_stats_not_missing(self):
        card = parse_raw_card({"card_id": 1, "name": "法術", "cost": 3,
                               "type": 2, "class": 3,
                               "skill_text": "抽取1張卡片。"})
        self.assertNotIn("missing_fields", card)

    def test_detail_missing_propagates(self):
        card = parse_raw_card({"card_id": 1, "name": "x",
                               "missing_fields": ["atk", "cost", "skill"]})
        for field in ("atk", "cost", "skill"):
            self.assertIn(field, card["missing_fields"])


class TestDetailHtmlScope(unittest.TestCase):
    def test_embedded_evo_first_uses_common(self):
        html = ('<html><body><script>var x={"evo":{"name":"進化版",'
                '"atk":3,"life":2,"skill_disc":"【疾馳】"},'
                '"common":{"name":"本體鼠","atk":1,"life":1,"cost":1,'
                '"skill_disc":"【守護】"}};</script></body></html>')
        raw = parse_card_detail_html(html, "111")
        self.assertEqual((raw["card_name"], raw["atk"], raw["life"]),
                         ("本體鼠", 1, 1))
        self.assertEqual((raw["evo_atk"], raw["evo_life"]), (3, 2))
        self.assertEqual(raw["skill_disc"], "【守護】")
        self.assertEqual(raw["evo_skill_disc"], "【疾馳】")

    def test_embedded_related_first_uses_matching_id(self):
        html = ('<script>var r=[{"card_id":999,"name":"關聯卡","cost":9,'
                '"atk":9,"life":9},{"card_id":111,"name":"本體","cost":1,'
                '"atk":1,"life":1}];</script>')
        raw = parse_card_detail_html(html, "111")
        self.assertEqual((raw["card_name"], raw["cost"], raw["atk"]),
                         ("本體", 1, 1))

    def test_embedded_wb_skill_text_keys(self):
        html = ('<script>var x={"card_id":111,"name":"鼠","cost":1,'
                '"atk":1,"life":1,"type":1,"class":1,'
                '"skill_text":"【守護】","evo_skill_text":"【疾馳】"};'
                '</script>')
        raw = parse_card_detail_html(html, "111")
        self.assertEqual(raw["skill_text"], "【守護】")
        self.assertEqual(raw["evo_skill_text"], "【疾馳】")
        self.assertEqual(raw["missing_fields"], [])

    def test_unscoped_ambiguous_not_first_hit(self):
        # 非 JSON 的 JS 物件含進化結構：拒絕全域首命中
        html = ('<script>var x={"evo":{"atk":3,"life":2},'
                '"common":{"atk":1,"life":1},};</script>'
                "<html><body><h1>鼠</h1></body></html>")
        raw = parse_card_detail_html(html, "111")
        self.assertNotIn("atk", raw)
        self.assertIn("atk", raw["missing_fields"])
        self.assertIn("atk", raw["ambiguous_fields"])

    def test_related_section_labels_ignored(self):
        html = """<html><body><h1>本體</h1>
        <div>費用：1</div><div>攻擊力：1</div><div>生命值：1</div>
        <div>類型：從者</div><div>職業：精靈</div>
        <div>技能：【守護】</div>
        <div>相關卡</div><div>攻擊力：9</div><div>生命值：9</div>
        </body></html>"""
        raw = parse_card_detail_html(html, "111")
        self.assertEqual((raw["atk"], raw["life"]), (1, 1))
        self.assertEqual(raw["missing_fields"], [])

    def test_evo_section_labels_go_to_evo(self):
        html = """<html><body><h1>鼠</h1>
        <div>費用：1</div><div>類型：從者</div><div>職業：精靈</div>
        <div>進化後</div><div>攻擊力：3</div><div>生命值：2</div>
        <div>技能：【疾馳】</div></body></html>"""
        raw = parse_card_detail_html(html, "111")
        self.assertNotIn("atk", raw)
        self.assertEqual((raw["evo_atk"], raw["evo_life"]), (3, 2))
        self.assertEqual(raw["evo_skill_disc"], "【疾馳】")
        self.assertIn("atk", raw["missing_fields"])
        self.assertIn("skill", raw["missing_fields"])

    def test_evo_suffixed_label(self):
        raw = parse_card_detail_html(
            "<html><body><h1>x</h1><div>攻擊力（進化後）：3</div>"
            "</body></html>", "1")
        self.assertNotIn("atk", raw)
        self.assertEqual(raw["evo_atk"], 3)

    def test_spell_type_not_guessed_from_skill(self):
        html = """<html><body><h1>魔彈</h1>
        <div>費用：3</div><div>職業：巫師</div>
        <div>技能：給予1個敵方從者3點傷害。</div></body></html>"""
        raw = parse_card_detail_html(html, "5")
        self.assertNotIn("type", raw)
        self.assertIn("type", raw["missing_fields"])

    def test_multiline_skill_not_truncated(self):
        html = """<html><body><h1>多行卡</h1>
        <div>費用：2</div><div>攻擊力：2</div><div>生命值：2</div>
        <div>類型：從者</div><div>職業：皇家</div>
        <div>技能：入場曲 抽取1張卡片。</div>
        <div>謝幕曲 給予敵方主戰者2點傷害。</div>
        <div>相關卡</div><div>別的卡</div></body></html>"""
        raw = parse_card_detail_html(html, "6")
        self.assertEqual(raw["skill_disc"],
                         "入場曲 抽取1張卡片。\n謝幕曲 給予敵方主戰者2點傷害。")

    def test_buff_pair_not_stats(self):
        html = """<html><body><h1>增益卡</h1>
        <div>費用：2</div><div>類型：從者</div><div>職業：皇家</div>
        <div>技能：攻擊時獲得2/2。</div></body></html>"""
        raw = parse_card_detail_html(html, "7")
        self.assertNotIn("atk", raw)
        self.assertIn("atk", raw["missing_fields"])

    def test_pair_not_mixed_with_known_side(self):
        html = """<html><body><h1>混搭</h1>
        <div>費用：1</div><div>攻擊力：1</div><div>類型：從者</div>
        <div>職業：精靈</div><div>技能：【守護】</div>
        <div>攻防 3/2</div></body></html>"""
        raw = parse_card_detail_html(html, "8")
        self.assertEqual(raw["atk"], 1)
        self.assertNotIn("life", raw)  # 3/2 與已知攻 1 不一致不混搭

    def test_label_prefix_not_value(self):
        raw = parse_card_detail_html(
            "<html><body><h1>x</h1><div>技能說明</div><div>守護</div>"
            "</body></html>", "1")
        self.assertNotIn("skill_disc", raw)
        self.assertIn("skill", raw["missing_fields"])


class TestCleanSkillText(unittest.TestCase):
    def test_color_tag_keeps_keyword_brackets(self):
        self.assertEqual(
            clean_skill_text("<color=Keyword>【疾馳】</color>"), "【疾馳】")

    def test_escaped_tag_cleaned_not_residue(self):
        self.assertEqual(
            clean_skill_text("&lt;color=Keyword&gt;【疾馳】&lt;/color&gt;"),
            "【疾馳】")

    def test_comparison_and_unknown_tag_kept(self):
        self.assertEqual(clean_skill_text("攻擊力&lt;3的從者"),
                         "攻擊力<3的從者")
        self.assertEqual(clean_skill_text("PP<cost>減少"), "PP<cost>減少")
        self.assertEqual(clean_skill_text("給予<敵方>傷害"), "給予<敵方>傷害")

    def test_paragraph_boundaries_and_whitespace(self):
        self.assertEqual(clean_skill_text("守護<br>抽牌"), "守護\n抽牌")
        self.assertEqual(clean_skill_text("守護\r\n抽牌"), "守護\n抽牌")
        self.assertEqual(clean_skill_text("守護　抽牌"), "守護 抽牌")
        self.assertEqual(clean_skill_text("守護&nbsp;抽牌"), "守護 抽牌")


if __name__ == "__main__":
    unittest.main(verbosity=2)
