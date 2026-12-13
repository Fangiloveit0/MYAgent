# -*- coding: utf-8 -*-
"""Step85：逐頁以頁面自身回應抓取（offset>0 直接請求回日文）。"""
import json
import os
import re
import sys
import types
import unittest

for _name in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
              "pytesseract", "keyboard", "win32gui", "win32ui",
              "win32con"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
_pydantic = types.ModuleType("pydantic")
_pydantic.BaseModel = object
_pydantic.Field = lambda *args, **kwargs: None
sys.modules.setdefault("pydantic", _pydantic)
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

import card_text_verify as ctv  # noqa: E402
from module_1_database import (  # noqa: E402
    card_list_page_url, card_list_response_offset,
    fetch_card_list_page)

CHT_TEXT = "【入場曲】抽1張牌，對敵方主戰者造成2點傷害，獲得疾馳。"
JA_TEXT = "【ファンファーレ】カードを1枚引く。相手リーダーに2ダメージ。"
LIST_URL = ("https://shadowverse-wb.com/cht/deck/cardslist/"
            "?page=1&class=0,1,2,3,4,5,6,7&cost=0,1,2,3,4,5,6,7,8,9,10")


def _payload(start, count, lang):
    details = {}
    for i in range(start, start + count):
        cid = str(10000000 + i)
        details[cid] = {
            "common": {
                "card_id": cid,
                "name": (f"測試精靈{i}" if lang == "cht"
                          else f"テストエルフ{i}"),
                "cost": 2, "atk": 2, "life": 2, "type": 1,
                "class": 1, "card_set_id": "10010",
                "skill_text": CHT_TEXT if lang == "cht" else JA_TEXT,
                "is_token": False, "is_include_rotation": True,
                "deck_enabled_num": 3,
            },
            "evo": {"atk": 4, "life": 4, "skill_text": ""},
        }
    return {"data": {"card_details": details}}


class _Response:
    def __init__(self, payload, offset):
        self.url = ("https://shadowverse-wb.com/web/CardList/"
                    f"cardList?offset={offset}&class=0,1,2,3,4,5,6,7"
                    "&cost=0,1,2,3,4,5,6,7,8,9,10")
        self._body = json.dumps(payload, ensure_ascii=False)
        self.headers = {"content-type": "application/json"}
        self.status = 200

    def text(self):
        return self._body


class _Expect:
    def __init__(self, page):
        self.page = page
        self.value = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.value = self.page.current_response
        return False


class _Page:
    """模擬實機：頁面自身回應語言正確、直接請求回日文。

    own_langs: 每次 goto 頁面自身回應語言佇列（用完沿用最後）；
    own_offset_mode: "match" 回應 offset 對應 page 參數，
    "zero" 永遠 offset=0（page 參數被前端忽略的情境）。
    fetch_lang / direct_lang: 頁內 fetch / 直接請求語言。
    """

    def __init__(self, own_langs=("cht",), own_counts=None,
                 own_offset_mode="match", fetch_lang="cht",
                 direct_lang="ja"):
        self.own_langs = list(own_langs)
        self.own_counts = own_counts or {}
        self.own_offset_mode = own_offset_mode
        self.fetch_lang = fetch_lang
        self.direct_lang = direct_lang
        self.handlers = []
        self.visited = []
        self.requests = []
        self.fetches = []
        self.current_response = None
        self.request = types.SimpleNamespace(get=self._get)

    def on(self, event, handler):
        if event == "response":
            self.handlers.append(handler)

    def remove_listener(self, event, handler):
        if handler in self.handlers:
            self.handlers.remove(handler)

    def expect_response(self, predicate, timeout=None):
        return _Expect(self)

    def goto(self, url, wait_until=None, timeout=None):
        self.visited.append(url)
        match = re.search(r"[?&]page=(\d+)", url)
        page_no = int(match.group(1)) if match else 1
        offset = (page_no - 1) * 30
        lang = self.own_langs.pop(0) if len(self.own_langs) > 1 \
            else self.own_langs[0]
        count = self.own_counts.get(offset, 30)
        resp_offset = offset if self.own_offset_mode == "match" else 0
        self.current_response = _Response(
            _payload(offset, count, lang), resp_offset)
        for handler in list(self.handlers):
            handler(self.current_response)

    def evaluate(self, script, url):
        self.fetches.append(url)
        offset = card_list_response_offset(url) or 0
        payload = _payload(offset, 30, self.fetch_lang)
        return {"status": 200, "url": url,
                "text": json.dumps(payload, ensure_ascii=False)}

    def _get(self, url, headers=None, timeout=None):
        self.requests.append((url, headers))
        offset = card_list_response_offset(url) or 0
        return _Response(_payload(offset, 30, self.direct_lang),
                         offset)

    def wait_for_load_state(self, state, timeout=None):
        pass

    def wait_for_timeout(self, ms):
        pass

    def content(self):
        return ""


class _Browser:
    def __init__(self, page):
        self.page = page
        self.closed = False

    def new_context(self, **kwargs):
        page = self.page
        return types.SimpleNamespace(new_page=lambda: page)

    def close(self):
        self.closed = True


class _Playwright:
    def __init__(self, browser):
        self.chromium = types.SimpleNamespace(
            launch=lambda headless=True: browser)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Stub:
    def __init__(self, browser):
        self.browser = browser
        self.saved = {}

    def __enter__(self):
        for key in ("playwright", "playwright.sync_api"):
            self.saved[key] = sys.modules.get(key)
        pkg = types.ModuleType("playwright")
        sub = types.ModuleType("playwright.sync_api")
        browser = self.browser
        sub.sync_playwright = lambda: _Playwright(browser)
        sys.modules["playwright"] = pkg
        sys.modules["playwright.sync_api"] = sub
        return self

    def __exit__(self, *exc):
        for key, value in self.saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
        return False


class TestPageUrlPure(unittest.TestCase):
    def test_offset_to_page_preserves_filters(self):
        self.assertIn("page=1", card_list_page_url(LIST_URL, 0))
        url = card_list_page_url(LIST_URL, 30)
        self.assertIn("page=2", url)
        self.assertIn("class=0,1,2,3,4,5,6,7", url)
        self.assertIn("page=3", card_list_page_url(LIST_URL, 60))

    def test_no_page_param_appended(self):
        url = card_list_page_url(
            "https://shadowverse-wb.com/cht/deck/cardslist/", 30)
        self.assertTrue(url.endswith("?page=2"))

    def test_response_offset_parse(self):
        self.assertEqual(card_list_response_offset(
            "https://x/web/CardList/cardList?offset=30&class=0"), 30)
        self.assertIsNone(card_list_response_offset(
            "https://x/web/CardList/cardList"))
        self.assertIsNone(card_list_response_offset(""))


class TestFetchCardListPage(unittest.TestCase):
    def test_page_own_chinese_direct_never_called(self):
        # 實機情境重現：直接請求會回日文，頁面自身中文。
        page = _Page(own_langs=("cht",), direct_lang="ja")
        result = fetch_card_list_page(
            page, 30, "cht", LIST_URL, log=lambda *a: None)
        self.assertTrue(result["ok"])
        self.assertEqual(result["source"], "page_own")
        self.assertEqual(len(result["items"]), 30)
        self.assertTrue(all("測試" in i["name"]
                            for i in result["items"]))
        self.assertEqual(page.requests, [])
        self.assertEqual(page.fetches, [])
        self.assertIn("page=2", page.visited[0])

    def test_offset_mismatch_falls_back_to_in_page_fetch(self):
        page = _Page(own_offset_mode="zero", fetch_lang="cht",
                     direct_lang="ja")
        logs = []
        result = fetch_card_list_page(
            page, 30, "cht", LIST_URL, log=logs.append)
        self.assertTrue(result["ok"])
        self.assertEqual(result["source"], "in_page_fetch")
        self.assertEqual(page.requests, [])
        self.assertTrue(any("offset" in line and "不符" in line
                            for line in logs))

    def test_page_own_japanese_reload_then_chinese(self):
        page = _Page(own_langs=("ja", "cht"))
        result = fetch_card_list_page(
            page, 30, "cht", LIST_URL, log=lambda *a: None)
        self.assertTrue(result["ok"])
        self.assertEqual(result["source"], "page_own")
        self.assertEqual(len(page.visited), 2)

    def test_all_strategies_japanese_fails_closed(self):
        page = _Page(own_langs=("ja",), fetch_lang="ja",
                     direct_lang="ja")
        result = fetch_card_list_page(
            page, 30, "cht", LIST_URL, log=lambda *a: None)
        self.assertFalse(result["ok"])
        self.assertEqual(result["items"], [])
        self.assertIsNone(result["payload"])
        self.assertIn("語言錯誤", result["error"])

    def test_empty_page_is_ok_zero_items(self):
        page = _Page(own_counts={30: 0})
        result = fetch_card_list_page(
            page, 30, "cht", LIST_URL, log=lambda *a: None)
        self.assertTrue(result["ok"])
        self.assertEqual(result["items"], [])


class TestVerifyIntegration(unittest.TestCase):
    def test_fetch_official_offset30_page_own(self):
        # establish 開 page=1（30 張滿頁）→ offset=30 開
        # page=2 頁面自身回 1 張中文 → 完整 31 張，
        # 直接請求（實機會回日文）完全不被呼叫。
        page = _Page(own_langs=("cht",), own_counts={30: 1},
                     direct_lang="ja")
        browser = _Browser(page)
        logs = []
        with _Stub(browser):
            official, complete = ctv.fetch_official(
                "cht", max_pages=3, page_delay=0, log=logs.append)
        self.assertTrue(complete)
        cards = ctv._official_cards(official)
        self.assertEqual(len(cards), 31)
        self.assertTrue(all(
            "測試" in entry["common"]["name"]
            for entry in cards.values()))
        self.assertEqual(page.requests, [])
        self.assertTrue(any("offset=30" in line
                            and "page_own" in line
                            for line in logs))


if __name__ == "__main__":
    unittest.main()
