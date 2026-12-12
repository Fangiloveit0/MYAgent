"""Step51：/cht/deck/detail/?hash= 牌組連結匯入（Nai 實機連結）。"""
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


class _FakeManager:
    def __init__(self, n=40):
        self.db = types.SimpleNamespace(cards={
            str(10020000+i): {"card_id": 10020000+i, "is_token": False}
            for i in range(n)})
        self.active_deck_name = ""

    def import_deck_text(self, text, name=None):
        ids = [ln.strip() for ln in text.splitlines() if ln.strip()]
        self.active_deck_name = name or "shared_deck"
        return {"ok": len(ids) == 40, "name": self.active_deck_name,
                "count": len(ids), "error": None}

    def import_from_text(self, text):
        return False


def _manager(n=40):
    return _FakeManager(n)


class TestDetailUrl(unittest.TestCase):
    def test_nai_detail_url_parses(self):
        r = di.parse_share_url(NAI_URL)
        self.assertTrue(r["ok"], r)
        self.assertTrue(r["is_detail"])
        self.assertEqual(r["class_id"], 2)
        self.assertEqual(r["token_count"], 40)

    def test_other_lang_detail(self):
        for lang in ("en", "ja", "cht"):
            r = di.parse_share_url(NAI_URL.replace("/cht/", f"/{lang}/"))
            self.assertTrue(r["ok"], (lang, r))

    def test_classify_detail_as_share_url(self):
        self.assertEqual(di.classify_qr_content(NAI_URL)["kind"],
                         "share_url")

    def test_detail_import_scans_40(self):
        mgr = _manager()
        page = "".join(f'{{"card_id": {10020000 + i}}}'
                       for i in range(40))
        r = di.resolve_import_input(NAI_URL, manager=mgr,
                                    fetcher=lambda u: page)
        self.assertTrue(r["ok"], r)
        self.assertEqual(len(r["deck_ids"]), 40)

    def test_scan_patterns(self):
        html = ('card_id=10020001 data-card-id="10020002" '
                '"cardId":"10020003"')
        self.assertEqual(di.scan_page_card_ids(html),
                         ["10020001", "10020002", "10020003"])

    def test_api_candidate_fallback(self):
        mgr = _manager()
        page = "".join(f'{{"card_id": {10020000 + i}}}'
                       for i in range(40))

        def fetch(url):
            return page if "/web/Deck/detail" in url else "<html></html>"

        r = di.resolve_import_input(NAI_URL, manager=mgr, fetcher=fetch)
        self.assertTrue(r["ok"], r)

    def test_no_40_no_import(self):
        mgr = _manager()
        r = di.resolve_import_input(NAI_URL, manager=mgr,
                                    fetcher=lambda u: "<html>js</html>")
        self.assertFalse(r["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
