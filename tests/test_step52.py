"""Step52：牌組連結瀏覽器渲染抓取（Playwright stub，不打網路）。"""
import hashlib
import json
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

import deck_import as di

NAI_HASH = (
    "1.2.cEZs.cEZs.eXnk.eXnk.eXnu.eXnu.evi-.evi-.evi-.ewCE.ewCE.ewCE."
    "ewCO.ewCO.ewCO.fDkE.fIck.fIck.fIck.fIcu.fIcu.fh1O.f-LA.f-LA.f-LA."
    "g2is.g2is.g2is.g2yU.g2yU.g2yU.g3C6.g3C6.g3C6.g3FE.g3FE.g3FE."
    "g3Rk.g3Rk.g3Rk")
NAI_URL = f"https://shadowverse-wb.com/cht/deck/detail/?hash={NAI_HASH}"
CARD_IDS = [str(10020000 + i) for i in range(40)]


def _hash_of(cid):
    return hashlib.md5(cid.encode()).hexdigest()


def _cards(n=40):
    return {str(10020000 + i): {
        "card_id": 10020000 + i, "is_token": False, "class_id": 2,
        "name": f"測試卡{i}", "card_image_hash": _hash_of(str(10020000 + i)),
    } for i in range(n)}


class _FakeManager:
    def __init__(self, cards=None):
        self.db = types.SimpleNamespace(cards=cards or _cards())
        self.active_deck_name = ""
        self.imported = None

    def import_deck_text(self, text, name=None):
        ids = [ln.strip() for ln in text.splitlines() if ln.strip()]
        self.imported = ids
        self.active_deck_name = name or "shared_deck"
        return {"ok": len(ids) == 40, "name": self.active_deck_name,
                "count": len(ids), "error": None}


# ---------------------------------------------------------------------------
# Playwright stub
# ---------------------------------------------------------------------------

class _FakeResponse:
    def __init__(self, url, body, content_type="application/json"):
        self.url = url
        self._body = body
        self.headers = {"content-type": content_type}
        self.status = 200

    def text(self):
        return self._body


class _FakePage:
    def __init__(self, responses, html):
        self._responses = responses
        self._html = html
        self._handler = None
        self.visited = []

    def on(self, event, handler):
        if event == "response":
            self._handler = handler

    def goto(self, url, wait_until=None, timeout=None):
        self.visited.append(url)
        for resp in self._responses:
            if self._handler:
                self._handler(resp)

    def wait_for_timeout(self, ms):
        pass

    def evaluate(self, script):
        pass

    def content(self):
        return self._html


class _FakeBrowser:
    def __init__(self, page):
        self._page = page
        self.closed = False

    def new_context(self, locale=None):
        page = self._page
        return types.SimpleNamespace(new_page=lambda: page)

    def close(self):
        self.closed = True


class _FakePlaywright:
    def __init__(self, page=None, launch_error=None):
        self._page = page
        self._launch_error = launch_error
        self.browser = None

        def launch(headless=True):
            if launch_error:
                raise launch_error
            self.browser = _FakeBrowser(page)
            return self.browser

        self.chromium = types.SimpleNamespace(launch=launch)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _PlaywrightStub:
    """安裝/還原 sys.modules 中的 playwright stub。"""

    def __init__(self, fake=None, missing=False):
        self.fake = fake
        self.missing = missing
        self._saved = {}

    def __enter__(self):
        for key in ("playwright", "playwright.sync_api"):
            self._saved[key] = sys.modules.get(key, _MISSING)
        if self.missing:
            sys.modules["playwright"] = None
            sys.modules["playwright.sync_api"] = None
        else:
            pkg = types.ModuleType("playwright")
            sub = types.ModuleType("playwright.sync_api")
            sub.sync_playwright = lambda: self.fake
            pkg.sync_api = sub
            sys.modules["playwright"] = pkg
            sys.modules["playwright.sync_api"] = sub
        return self

    def __exit__(self, *exc):
        for key, value in self._saved.items():
            if value is _MISSING:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
        return False


class _Missing:
    pass


_MISSING = _Missing()


class TestPayloadExtraction(unittest.TestCase):
    def test_json_dict_count_expand(self):
        body = json.dumps({"data": {"deck": {"cards": [
            {"card_id": 10020000 + i, "count": 3} for i in range(10)
        ] + [{"card_id": 10020010 + i, "num": 2} for i in range(5)]}}})
        ids = di.extract_deck_ids_from_payload(body, cards=_cards())
        self.assertEqual(len(ids), 40)

    def test_json_id_count_map(self):
        body = json.dumps({str(10020000 + i): 2 for i in range(20)})
        ids = di.extract_deck_ids_from_payload(body, cards=_cards())
        self.assertEqual(len(ids), 40)

    def test_plain_id_list_and_pool_filter(self):
        body = json.dumps(CARD_IDS + ["99999999"])
        cards = _cards()
        cards["99999999"] = {"is_token": True}
        ids = di.extract_deck_ids_from_payload(body, cards=cards)
        self.assertEqual(ids, CARD_IDS)

    def test_deck_enabled_num_not_count(self):
        # deck_enabled_num 是構築上限，不得當張數展開
        body = json.dumps([{"card_id": 10020000 + i,
                            "deck_enabled_num": 3} for i in range(40)])
        ids = di.extract_deck_ids_from_payload(body, cards=_cards())
        self.assertEqual(len(ids), 40)
        self.assertEqual(len(set(ids)), 40)


class TestDomExtraction(unittest.TestCase):
    def test_image_hash_occurrences(self):
        html = "".join(
            f'<img src="https://shadowverse-wb.com/uploads/'
            f'card_image/cht/card/{_hash_of(cid)}.png">'
            for cid in CARD_IDS)
        ids = di.extract_deck_ids_from_dom(html, cards=_cards())
        self.assertEqual(ids, CARD_IDS)

    def test_image_hash_badge_expand(self):
        html = "".join(
            f'<div><img src="/uploads/card_image/cht/card/'
            f'{_hash_of(str(10020000 + i))}.png"><span>×2</span></div>'
            for i in range(20))
        ids = di.extract_deck_ids_from_dom(html, cards=_cards())
        self.assertEqual(len(ids), 40)

    def test_name_badge_expand(self):
        html = "".join(f"<div>測試卡{i} ×2</div>" for i in range(20))
        ids = di.extract_deck_ids_from_dom(
            html, cards=_cards(), class_id=2)
        self.assertEqual(len(ids), 40)

    def test_ambiguous_name_not_guessed(self):
        cards = _cards()
        cards["10020001"]["name"] = cards["10020000"]["name"]
        html = "".join(f"<div>測試卡{i} ×2</div>" for i in range(20))
        ids = di.extract_deck_ids_from_dom(html, cards=cards,
                                           class_id=2)
        self.assertNotEqual(len(ids), 40)


class TestPlaywrightFetch(unittest.TestCase):
    def test_network_interception_imports(self):
        body = json.dumps({"data": {"cards": [
            {"card_id": int(cid), "count": 1} for cid in CARD_IDS]}})
        page = _FakePage(
            [_FakeResponse(
                "https://shadowverse-wb.com/web/Deck/detail?hash=x",
                body)],
            "<html>js</html>")
        fake = _FakePlaywright(page)
        mgr = _FakeManager()
        with _PlaywrightStub(fake):
            r = di.resolve_import_input(
                NAI_URL, manager=mgr,
                fetcher=lambda u: "<html>js rendered</html>")
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["source"], "network")
        self.assertEqual(mgr.imported, CARD_IDS)
        self.assertEqual(page.visited, [NAI_URL])
        self.assertTrue(fake.browser.closed)

    def test_dom_fallback_imports(self):
        html = "".join(
            f'<img src="/uploads/card_image/cht/card/'
            f'{_hash_of(cid)}.png">' for cid in CARD_IDS)
        page = _FakePage([], html)
        mgr = _FakeManager()
        with _PlaywrightStub(_FakePlaywright(page)):
            r = di.resolve_import_input(
                NAI_URL, manager=mgr, fetcher=lambda u: "<html></html>")
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["source"], "dom")
        self.assertEqual(mgr.imported, CARD_IDS)

    def test_render_not_40_no_import(self):
        page = _FakePage([], "<html>empty</html>")
        mgr = _FakeManager()
        with _PlaywrightStub(_FakePlaywright(page)):
            r = di.resolve_import_input(
                NAI_URL, manager=mgr, fetcher=lambda u: "<html></html>")
        self.assertFalse(r["ok"])
        self.assertIsNone(mgr.imported)
        self.assertIn("不等於 40", r["error"])
        self.assertIn("瀏覽器渲染", r["error"])

    def test_playwright_missing_friendly(self):
        with _PlaywrightStub(missing=True):
            r = di.fetch_deck_ids_via_playwright(NAI_URL, cards=_cards())
        self.assertFalse(r["ok"])
        self.assertIn("未安裝 playwright", r["error"])
        self.assertIn("playwright install chromium", r["error"])

    def test_chromium_launch_failure_friendly(self):
        fake = _FakePlaywright(
            _FakePage([], ""), launch_error=RuntimeError("no browser"))
        with _PlaywrightStub(fake):
            r = di.fetch_deck_ids_via_playwright(NAI_URL, cards=_cards())
        self.assertFalse(r["ok"])
        self.assertIn("無法啟動 Chromium", r["error"])

    def test_env_disable_render(self):
        old = os.environ.get("SV_AI_NO_BROWSER_RENDER")
        os.environ["SV_AI_NO_BROWSER_RENDER"] = "1"
        try:
            r = di.fetch_deck_ids_via_playwright(NAI_URL)
        finally:
            if old is None:
                os.environ.pop("SV_AI_NO_BROWSER_RENDER", None)
            else:
                os.environ["SV_AI_NO_BROWSER_RENDER"] = old
        self.assertFalse(r["ok"])
        self.assertIn("停用", r["error"])

    def test_static_success_skips_render(self):
        mgr = _FakeManager()
        page = "".join(f'{{"card_id": {cid}}}' for cid in CARD_IDS)
        calls = []

        def renderer(url, cards=None, class_id=None):
            calls.append(url)
            return {"ok": False, "deck_ids": [], "scanned_count": 0,
                    "error": "should not be called"}

        r = di.resolve_import_input(NAI_URL, manager=mgr,
                                    fetcher=lambda u: page,
                                    renderer=renderer)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["source"], "static")
        self.assertEqual(calls, [])

    def test_render_ids_only_mode(self):
        mgr = _FakeManager()

        def renderer(url, cards=None, class_id=None):
            return {"ok": True, "deck_ids": CARD_IDS, "source": "dom",
                    "scanned_count": 40, "error": None}

        r = di.resolve_import_input(
            NAI_URL, manager=mgr, fetcher=lambda u: "<html></html>",
            import_active=False, renderer=renderer)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["deck_ids"], CARD_IDS)
        self.assertIsNone(mgr.imported)

    def test_payload_url_filter(self):
        self.assertTrue(di._is_deck_payload_url(
            "https://shadowverse-wb.com/web/Deck/detail?hash=x",
            "application/json"))
        self.assertTrue(di._is_deck_payload_url(
            "https://shadowverse-wb.com/web/CardList/cardList?offset=0",
            "application/json"))
        self.assertFalse(di._is_deck_payload_url(
            "https://example.com/web/Deck/detail", "application/json"))
        self.assertFalse(di._is_deck_payload_url(
            "https://shadowverse-wb.com/cht/deck/detail/?hash=x",
            "text/html"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
