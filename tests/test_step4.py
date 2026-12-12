"""Step 4 測試：爬蟲診斷 log / 攔截放寬 / DOM fallback / 詳情解析。

執行：python3 tests/test_step4.py（在 step4/ 目錄下）
Linux 無 cv2/imagehash 等，以 stub 替代（同 test_step3 模式）。
"""
import json
import os
import sys
import tempfile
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
    build_card_detail_url, build_card_list_url, format_network_log_entry,
    is_card_payload_url, parse_card_detail_html, parse_card_list_dom,
    parse_raw_card, pending_card_ids, try_parse_card_payload,
    write_network_log,
)

LIST_HTML = """
<html><body>
<div class="card-list">
  <a href="/cht/deck/cardslist/card/?card_id=10461210" title="測試從者甲">
    <img src="https://shadowverse-wb.com/uploads/card_image/eng/card/0123456789abcdef0123456789abcdef.png" alt="測試從者甲">
  </a>
  <a href="/cht/deck/cardslist/card/?card_id=10461211">
    <img data-src="/uploads/card_image/cht/card/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.png" alt="">
    <span>測試法術乙</span>
  </a>
  <a href="/cht/deck/cardslist/card/?card_id=10461210">重複連結應去重</a>
  <a href="/cht/deck/">非卡片連結</a>
</div>
</body></html>
"""

DETAIL_HTML_ZH = """
<html><head><title>烈焰魔彈 | Shadowverse: Worlds Beyond</title></head>
<body>
<h1>烈焰魔彈</h1>
<img src="https://shadowverse-wb.com/uploads/card_image/eng/card/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.png">
<dl>
  <dt>費用</dt><dd>3</dd>
  <dt>類型</dt><dd>法術</dd>
  <dt>職業</dt><dd>巫師</dd>
  <dt>技能</dt><dd>給予1個敵方從者3點傷害。</dd>
</dl>
</body></html>
"""

DETAIL_HTML_FOLLOWER = """
<html><body>
<h1>迅捷劍士</h1>
<div>費用：1</div>
<div>攻擊力：1</div>
<div>生命值：1</div>
<div>類型：從者</div>
<div>職業：皇家</div>
<div>技能：疾馳</div>
</body></html>
"""

DETAIL_HTML_EMBEDDED_JSON = """
<html><body>
<script>window.__DATA__ = {"card_id": 10461210, "card_name": "內嵌卡",
"cost": 5, "atk": 4, "life": 6, "char_type": 1, "clan": 4,
"skill_disc": "守護 入場曲 抽取1張卡片。"};</script>
</body></html>
"""


class TestUrlBuilding(unittest.TestCase):
    def test_list_url_default(self):
        self.assertEqual(
            build_card_list_url(1),
            "https://shadowverse-wb.com/cht/deck/cardslist/"
            "?page=1&class=0,1,2,3,4,5,6,7&cost=0,1,2,3,4,5,6,7,8,9,10")

    def test_list_url_page_and_lang(self):
        url = build_card_list_url(30, lang="en")
        self.assertIn("/en/deck/cardslist/?page=30&", url)

    def test_list_url_custom_filters(self):
        url = build_card_list_url(2, classes=[0, 2], costs=[1, 2, 3])
        self.assertIn("page=2&class=0,2&cost=1,2,3", url)

    def test_detail_url(self):
        self.assertEqual(
            build_card_detail_url(10461210),
            "https://shadowverse-wb.com/cht/deck/cardslist/card/"
            "?card_id=10461210")
        self.assertIn("/en/", build_card_detail_url("1", lang="en"))


class TestPayloadUrlFilter(unittest.TestCase):
    def test_json_card_url(self):
        self.assertTrue(is_card_payload_url(
            "https://shadowverse-wb.com/api/cards?page=1",
            "application/json"))

    def test_cardslist_html_fragment_now_tried(self):
        # Step 4 放寬：cardslist 的 HTML fragment 不再漏接
        self.assertTrue(is_card_payload_url(
            "https://shadowverse-wb.com/cht/deck/cardslist/?page=2",
            "text/html; charset=utf-8"))
        self.assertTrue(is_card_payload_url(
            "https://shadowverse-wb.com/cht/deck/cardslist/card/"
            "?card_id=1", "text/html"))

    def test_text_plain_card_url(self):
        self.assertTrue(is_card_payload_url(
            "https://shadowverse-wb.com/api/card/list", "text/plain"))

    def test_static_and_unrelated_rejected(self):
        self.assertFalse(is_card_payload_url(
            "https://shadowverse-wb.com/uploads/card_image/eng/card/x.png",
            "image/png"))
        self.assertFalse(is_card_payload_url(
            "https://shadowverse-wb.com/assets/app.js",
            "application/javascript"))
        self.assertFalse(is_card_payload_url(
            "https://shadowverse-wb.com/api/decks", "application/json"))
        # 與 Step 3 既有期望相容：非 cardslist 的 html 不誤判
        self.assertFalse(is_card_payload_url(
            "https://shadowverse-wb.com/api/cards", "text/html"))


class TestTryParsePayload(unittest.TestCase):
    def test_json_payload(self):
        body = json.dumps({"data": {"cards": [{"card_id": 1},
                                               {"card_id": 2}]}})
        items, error = try_parse_card_payload(body)
        self.assertEqual(error, "")
        self.assertEqual(len(items), 2)

    def test_html_fragment_payload(self):
        items, error = try_parse_card_payload(
            LIST_HTML, url="https://shadowverse-wb.com/cht/deck/cardslist/")
        self.assertEqual(error, "")
        self.assertEqual([i["card_id"] for i in items],
                         ["10461210", "10461211"])

    def test_embedded_card_id_only(self):
        items, error = try_parse_card_payload(
            "var x = 'card/?card_id=999';")
        self.assertEqual(error, "")
        self.assertEqual(items, [{"card_id": "999"}])

    def test_failure_reason_recorded(self):
        items, error = try_parse_card_payload("<html>no cards here</html>")
        self.assertEqual(items, [])
        self.assertIn("JSON 解析失敗", error)
        items, error = try_parse_card_payload('{"foo": 1}')
        self.assertEqual(items, [])
        self.assertIn("抽不到卡片清單", error)
        items, error = try_parse_card_payload("")
        self.assertEqual((items, error), ([], "empty body"))


class TestDomListParsing(unittest.TestCase):
    def test_parse_list(self):
        cards = parse_card_list_dom(LIST_HTML)
        self.assertEqual(len(cards), 2)  # 去重 + 非卡片連結排除
        first, second = cards
        self.assertEqual(first["card_id"], "10461210")
        self.assertEqual(first["name"], "測試從者甲")
        self.assertTrue(first["card_image_url"].endswith(
            "0123456789abcdef0123456789abcdef.png"))
        self.assertEqual(
            first["detail_url"],
            "https://shadowverse-wb.com/cht/deck/cardslist/card/"
            "?card_id=10461210")
        # data-src 相對路徑補全、名稱取連結文字
        self.assertTrue(second["card_image_url"].startswith(
            "https://shadowverse-wb.com/uploads/card_image/"))
        self.assertEqual(second["name"], "測試法術乙")

    def test_empty_html(self):
        self.assertEqual(parse_card_list_dom(""), [])
        self.assertEqual(parse_card_list_dom("<html></html>"), [])


class TestDetailParsing(unittest.TestCase):
    def test_zh_spell_detail(self):
        raw = parse_card_detail_html(DETAIL_HTML_ZH, 10461220)
        self.assertEqual(raw["card_name"], "烈焰魔彈")
        self.assertEqual(raw["cost"], 3)
        self.assertEqual(raw["type"], "spell")
        self.assertEqual(raw["clan"], 3)
        self.assertIn("3點傷害", raw["skill_disc"])
        self.assertIn("atk", raw["missing_fields"])  # 法術無攻防
        self.assertIn("hp", raw["missing_fields"])
        card = parse_raw_card(raw)
        self.assertEqual(card["name"], "烈焰魔彈")
        self.assertEqual(card["effects"]["dmg_follower"], 3)
        self.assertEqual(card["target"], "opp_follower")

    def test_zh_follower_detail(self):
        raw = parse_card_detail_html(DETAIL_HTML_FOLLOWER, "1")
        self.assertEqual(raw["missing_fields"], [])
        card = parse_raw_card(raw)
        self.assertEqual((card["cost"], card["atk"], card["hp"]), (1, 1, 1))
        self.assertEqual(card["class_id"], 2)
        self.assertIn("storm", card["keywords"])

    def test_embedded_json_detail(self):
        raw = parse_card_detail_html(DETAIL_HTML_EMBEDDED_JSON, 10461210)
        self.assertEqual(raw["card_name"], "內嵌卡")
        self.assertEqual((raw["cost"], raw["atk"], raw["life"]), (5, 4, 6))
        self.assertEqual(raw["missing_fields"], [])
        card = parse_raw_card(raw)
        self.assertEqual(card["class_id"], 4)
        self.assertEqual(card["effects"]["draw"], 1)

    def test_unknown_structure_missing_all(self):
        raw = parse_card_detail_html("<html><body>???</body></html>", "7")
        self.assertEqual(raw["card_id"], "7")
        for field in ("name", "cost", "type", "class_id", "skill"):
            self.assertIn(field, raw["missing_fields"])
        raw = parse_card_detail_html("", "7")
        self.assertIn("name", raw["missing_fields"])


class TestNetworkLog(unittest.TestCase):
    def test_format_entry(self):
        line = format_network_log_entry({
            "status": 200,
            "content_type": "application/json; charset=utf-8",
            "note": "解析出 30 張卡片（新增 30 張）",
            "url": "https://shadowverse-wb.com/api/cards?page=1",
        })
        parts = line.split("\t")
        self.assertEqual(parts[0], "200")
        self.assertEqual(parts[1], "application/json")
        self.assertIn("30 張", parts[2])
        self.assertTrue(parts[3].endswith("page=1"))

    def test_format_entry_sanitizes(self):
        line = format_network_log_entry(
            {"status": 404, "content_type": "", "note": "a\tb\nc",
             "url": "https://x.example/"})
        self.assertEqual(len(line.split("\t")), 4)
        self.assertNotIn("\n", line)

    def test_write_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "crawl_network_log.txt")
            entries = [
                {"status": 200, "content_type": "text/html",
                 "note": "候選封包解析失敗: JSON 解析失敗",
                 "url": "https://shadowverse-wb.com/cht/deck/cardslist/"},
                {"status": 200, "content_type": "image/png", "note": "-",
                 "url": "https://shadowverse-wb.com/uploads/x.png"},
            ]
            written = write_network_log(entries, path=path,
                                        summary="封包解析 0 張、DOM 列表 30 張")
            self.assertEqual(written, path)
            with open(path, encoding="utf-8") as f:
                text = f.read()
            self.assertIn("共 2 筆 response", text)
            self.assertIn("DOM 列表 30 張", text)
            self.assertIn("解析失敗", text)
            data_lines = [ln for ln in text.splitlines()
                          if ln and not ln.startswith("#")]
            self.assertEqual(len(data_lines), 2)


class TestPendingResume(unittest.TestCase):
    def test_non_detail_skips_existing(self):
        existing = {"1": {"name": "a"}, "2": {"name": "b"}}
        self.assertEqual(pending_card_ids(["1", "2", "3"], existing),
                         ["3"])

    def test_detail_retries_stubs_only(self):
        existing = {
            "1": {"name": "完整卡", "source": "detail"},
            "2": {"name": "列表卡", "source": "dom_list"},
            "3": {"name": "Card_3", "source": "payload"},
        }
        self.assertEqual(
            pending_card_ids(["1", "2", "3", "4"], existing, detail=True),
            ["2", "3", "4"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
