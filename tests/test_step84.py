# -*- coding: utf-8 -*-
"""Step84：crawl/verify 語言 context 建立與逐頁驗證。"""
import json
import os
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
    assess_card_items_language, assess_language_texts,
    establish_language_context, new_language_context)

CHT_TEXT = "【入場曲】抽1張牌，對敵方主戰者造成2點傷害，獲得疾馳。"
JA_TEXT = "【ファンファーレ】カードを1枚引く。相手リーダーに2ダメージ。"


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
    def __init__(self, payload):
        self.url = "https://shadowverse-wb.com/web/CardList/cardList"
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
    def __init__(self, goto_payloads, request_payloads=()):
        self.goto_payloads = list(goto_payloads)
        self.request_payloads = list(request_payloads)
        self.current_response = None
        self.visited = []
        self.requests = []
        self.request = types.SimpleNamespace(get=self._get)

    def expect_response(self, predicate, timeout=None):
        return _Expect(self)

    def goto(self, url, wait_until=None, timeout=None):
        self.visited.append(url)
        payload = self.goto_payloads.pop(0)
        self.current_response = _Response(payload)

    def _get(self, url, headers=None, timeout=None):
        self.requests.append((url, headers))
        return _Response(self.request_payloads.pop(0))

    def wait_for_load_state(self, state, timeout=None):
        pass

    def wait_for_timeout(self, ms):
        pass


class _Browser:
    def __init__(self, page, reject_headers=False):
        self.page = page
        self.reject_headers = reject_headers
        self.context_kwargs = None
        self.closed = False

    def new_context(self, **kwargs):
        if self.reject_headers and "extra_http_headers" in kwargs:
            raise TypeError("stub does not support headers")
        self.context_kwargs = kwargs
        page = self.page
        return types.SimpleNamespace(new_page=lambda: page)

    def close(self):
        self.closed = True


class _Playwright:
    def __init__(self, browser):
        self.browser = browser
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


class TestLanguageAssessment(unittest.TestCase):
    def test_cht_japanese_fails_chinese_passes(self):
        self.assertFalse(
            assess_language_texts([JA_TEXT] * 5, "cht")["ok"])
        self.assertTrue(
            assess_language_texts([CHT_TEXT] * 5, "cht")["ok"])

    def test_ja_chinese_fails(self):
        self.assertFalse(
            assess_language_texts([CHT_TEXT] * 5, "ja")["ok"])
        self.assertTrue(
            assess_language_texts([JA_TEXT] * 5, "ja")["ok"])

    def test_small_sample_unverified_not_failed(self):
        result = assess_language_texts(["妖精"], "cht")
        self.assertTrue(result["ok"])
        self.assertFalse(result["verified"])

    def test_items_nested_common(self):
        raw = ctv.extract_official_raw(_payload(0, 3, "ja"))
        self.assertFalse(assess_card_items_language(raw, "cht")["ok"])


class TestContextEstablishment(unittest.TestCase):
    def test_new_context_sets_global_accept_language(self):
        browser = _Browser(_Page([]))
        new_language_context(browser, "cht")
        self.assertEqual(browser.context_kwargs["locale"], "zh-TW")
        self.assertIn(
            "zh-TW",
            browser.context_kwargs["extra_http_headers"]
            ["Accept-Language"])

    def test_new_context_fallback_without_headers_support(self):
        browser = _Browser(_Page([]), reject_headers=True)
        new_language_context(browser, "ja")
        self.assertEqual(browser.context_kwargs, {"locale": "ja-JP"})

    def test_establish_reloads_until_chinese(self):
        page = _Page([_payload(0, 30, "ja"),
                      _payload(0, 30, "cht")])
        logs = []
        result = establish_language_context(
            page, "https://example.invalid/cht/", "cht",
            log=logs.append)
        self.assertTrue(result["ok"])
        self.assertEqual(len(page.visited), 2)
        self.assertTrue(any("重載" in line for line in logs))


class TestFetchOfficialLanguageGate(unittest.TestCase):
    def test_wrong_language_page_reestablished_and_retried(self):
        # Step85：offset=30 每 attempt 先開 ?page=2 攔截
        # 頁面自身回應（fake 回應 URL 無 offset 參數，判
        # 不符退回直接請求），故 goto 需多備兩頁。
        page = _Page(
            goto_payloads=[_payload(0, 30, "cht"),
                           _payload(30, 30, "cht"),
                           _payload(30, 30, "cht")],
            request_payloads=[_payload(30, 30, "ja"),
                              _payload(30, 1, "cht")])
        browser = _Browser(page)
        with _Stub(browser):
            official, complete = ctv.fetch_official(
                "cht", max_pages=3, page_delay=0,
                log=lambda *a: None)
        self.assertTrue(complete)
        cards = ctv._official_cards(official)
        self.assertEqual(len(cards), 31)
        self.assertTrue(all(
            "測試" in entry["common"]["name"]
            for entry in cards.values()))
        self.assertEqual(len(page.requests), 2)

    def test_establish_always_japanese_aborts_without_direct(self):
        page = _Page(goto_payloads=[_payload(0, 30, "ja"),
                                    _payload(0, 30, "ja")])
        browser = _Browser(page)
        with _Stub(browser):
            with self.assertRaises(RuntimeError) as ctx:
                ctv.fetch_official(
                    "cht", max_pages=3, page_delay=0,
                    log=lambda *a: None)
        self.assertIn("語言 context 建立失敗", str(ctx.exception))
        self.assertEqual(page.requests, [])

    def test_crawl_and_build_meta_wiring(self):
        root = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2")
        for name in ("module_1_database.py", "build_meta.py",
                     "card_text_verify.py"):
            with open(os.path.join(root, name),
                      encoding="utf-8") as f:
                src = f.read()
            self.assertIn("establish_language_context", src, name)
            self.assertIn("new_language_context", src, name)
            # Step85：逐頁抓取統一走 fetch_card_list_page
            # （內部逐頁驗語言），呼叫端不再各自直接請求。
            self.assertIn("fetch_card_list_page", src, name)


if __name__ == "__main__":
    unittest.main()
