"""Step46 測試：牌組代碼 / 分享連結 / QR 匯入（deck_import + UI）。

覆蓋：parse_deck_hash 格式/class/token 數驗證、parse_share_url、
classify_qr_content、decode_qr_image（opencv stub / pyzbar 備援 /
兩者缺席友善提示）、resolve_import_input 誠實行為（4 碼不打
未查證 API、hash/分享連結掃描備援恰好 40 張才匯入、失敗引導
Deck Portal）、control_panel 後端與匯入分頁 handler（Qt stub）。
執行：python3 tests/test_step46.py（在 step46/ 目錄下）
"""
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

import deck_import as di  # noqa: E402

TOKENS = [f"A{i:03d}" for i in range(40)]
HASH = "1.2." + ".".join(TOKENS)
SHARE_URL = f"https://shadowverse-wb.com/web/Deck/share?hash={HASH}"
CARD_IDS = [str(10000000 + i) for i in range(40)]


def _html(ids):
    return "".join(f'{{"card_id": "{cid}"}}' for cid in ids)


class FakeManager:
    def __init__(self, cards=None):
        self.db = types.SimpleNamespace(cards=cards or {})
        self.active_deck_name = ""
        self.imported = None
        self.import_from_text_calls = []

    def import_deck_text(self, text, name=None):
        ids = [ln.strip() for ln in text.splitlines() if ln.strip()]
        self.imported = ids
        self.active_deck_name = name or "shared_deck"
        return {"ok": len(ids) == 40, "name": self.active_deck_name,
                "count": len(ids), "error": None}

    def import_from_text(self, text):
        self.import_from_text_calls.append(text)
        return False


class ParseDeckHashTest(unittest.TestCase):
    def test_valid_hash(self):
        r = di.parse_deck_hash(HASH)
        self.assertTrue(r["ok"], r["error"])
        self.assertEqual(r["format"], "1")
        self.assertEqual(r["class_id"], 2)
        self.assertEqual(r["class_name_zh"], "皇家")
        self.assertEqual(r["token_count"], 40)
        self.assertEqual(r["card_count"], 40)
        self.assertEqual(r["tokens"], TOKENS)

    def test_concatenated_tokens(self):
        r = di.parse_deck_hash("1.7." + "".join(TOKENS))
        self.assertTrue(r["ok"], r["error"])
        self.assertEqual(r["class_name_zh"], "超越者")
        self.assertEqual(r["tokens"], TOKENS)

    def test_class_name_accepted(self):
        r = di.parse_deck_hash("2.swordcraft." + ".".join(TOKENS))
        self.assertTrue(r["ok"], r["error"])
        self.assertEqual(r["class_id"], 2)

    def test_invalid_class(self):
        for cls in ("0", "8", "99", "unknowncraft"):
            r = di.parse_deck_hash(f"1.{cls}." + ".".join(TOKENS))
            self.assertFalse(r["ok"], cls)
            self.assertIn("class", r["error"])

    def test_token_count_must_be_40(self):
        for n in (39, 41, 1):
            toks = [f"B{i:03d}" for i in range(n)]
            r = di.parse_deck_hash("1.2." + ".".join(toks))
            self.assertFalse(r["ok"], n)
            self.assertIn("token", r["error"])
            self.assertEqual(r["token_count"], n)

    def test_token_length_and_charset(self):
        toks = list(TOKENS)
        toks[5] = "ABC"
        r = di.parse_deck_hash("1.2." + ".".join(toks))
        self.assertFalse(r["ok"])
        self.assertIn("第 6 個", r["error"])
        toks[5] = "AB!D"
        r = di.parse_deck_hash("1.2." + ".".join(toks))
        self.assertFalse(r["ok"])

    def test_empty_and_garbage(self):
        for bad in ("", "  ", None, "abc", "1.2", "1.2." + " ".join(TOKENS)):
            self.assertFalse(di.parse_deck_hash(bad)["ok"], bad)


class ParseShareUrlTest(unittest.TestCase):
    def test_valid_share_url(self):
        r = di.parse_share_url(SHARE_URL)
        self.assertTrue(r["ok"], r["error"])
        self.assertEqual(r["hash"], HASH)
        self.assertEqual(r["format"], "1")
        self.assertEqual(r["class_id"], 2)
        self.assertEqual(r["token_count"], 40)

    def test_build_and_parse_roundtrip(self):
        self.assertEqual(di.parse_share_url(
            di.build_share_url(HASH))["hash"], HASH)

    def test_url_encoded_hash(self):
        encoded = HASH.replace(".", "%2E")
        r = di.parse_share_url(
            f"https://shadowverse-wb.com/web/Deck/share?hash={encoded}")
        self.assertTrue(r["ok"], r["error"])

    def test_bare_domain_and_embedded_text(self):
        r = di.parse_share_url(SHARE_URL[len("https://"):])
        self.assertTrue(r["ok"], r["error"])
        r = di.parse_share_url(f"我的牌組 {SHARE_URL} 請參考")
        self.assertTrue(r["ok"], r["error"])

    def test_wrong_host_path_or_missing_hash(self):
        for bad in (
                f"https://example.com/web/Deck/share?hash={HASH}",
                "https://shadowverse-wb.com/cht/deck/cardslist/",
                "https://shadowverse-wb.com/web/Deck/share",
                "https://shadowverse-wb.com/web/Deck/share?hash=1.2.ABCD",
                ""):
            r = di.parse_share_url(bad)
            self.assertFalse(r["ok"], bad)
            self.assertTrue(r["error"], bad)


class ClassifyTest(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(di.classify_qr_content(SHARE_URL)["kind"],
                         "share_url")
        self.assertEqual(di.classify_qr_content(HASH)["kind"], "deck_hash")
        self.assertEqual(di.classify_qr_content("AB12")["kind"], "deck_code")
        self.assertEqual(di.classify_qr_content(
            "https://shadowverse-wb.com/cht/deck/xyz")["kind"], "url")
        self.assertEqual(di.classify_qr_content("hello world")["kind"],
                         "unknown")
        self.assertEqual(di.classify_qr_content("")["kind"], "empty")
        self.assertEqual(di.classify_qr_content("ABCDE")["kind"], "unknown")

    def test_invalid_hash_like_reports_error(self):
        r = di.classify_qr_content("1.9.ABCD.EFGH")
        self.assertEqual(r["kind"], "deck_hash")
        self.assertTrue(r["error"])

    def test_deck_code_guidance(self):
        r = di.parse_deck_code("aB12")
        self.assertTrue(r["ok"])
        self.assertEqual(r["code"], "aB12")  # 不擅自改大小寫
        self.assertIn("Deck Portal", r["guidance"])
        self.assertFalse(di.parse_deck_code("ABC")["ok"])
        self.assertFalse(di.parse_deck_code("AB-1")["ok"])


class DecodeQrTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "qr.png")
        with open(self.path, "wb") as f:
            f.write(b"fake-png")
        self._saved = {k: sys.modules.get(k)
                       for k in ("cv2", "pyzbar", "pyzbar.pyzbar")}

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        self.tmp.cleanup()

    def _install_fake_cv2(self, texts):
        cv2 = types.ModuleType("cv2")
        cv2.IMREAD_COLOR = 1
        cv2.COLOR_BGR2GRAY = 6
        cv2.imread = lambda p: object()
        cv2.cvtColor = lambda img, code: img

        class Detector:
            def detectAndDecodeMulti(self, img):
                return True, tuple(texts), None, None

            def detectAndDecode(self, img):
                return (texts[0] if texts else ""), None, None

        cv2.QRCodeDetector = Detector
        sys.modules["cv2"] = cv2

    def test_opencv_decode(self):
        self._install_fake_cv2([SHARE_URL])
        r = di.decode_qr_image(self.path)
        self.assertTrue(r["ok"], r["error"])
        self.assertEqual(r["content"], SHARE_URL)
        self.assertEqual(r["decoder"], "opencv")

    def test_opencv_no_qr_found(self):
        self._install_fake_cv2([])
        sys.modules["pyzbar"] = None  # 強制 pyzbar 缺席
        sys.modules["pyzbar.pyzbar"] = None
        r = di.decode_qr_image(self.path)
        self.assertFalse(r["ok"])
        self.assertIn("未在圖片中辨識到 QR", r["error"])

    def test_both_missing_friendly_hint(self):
        sys.modules["cv2"] = None
        sys.modules["pyzbar"] = None
        sys.modules["pyzbar.pyzbar"] = None
        r = di.decode_qr_image(self.path)
        self.assertFalse(r["ok"])
        self.assertIn("pip install -r requirements.txt", r["error"])

    def test_pyzbar_fallback(self):
        try:
            from PIL import Image
        except Exception:
            self.skipTest("Pillow 未安裝")
        sys.modules["cv2"] = None  # opencv 缺席走 pyzbar
        Image.new("RGB", (10, 10), "white").save(self.path)
        pkg = types.ModuleType("pyzbar")
        sub = types.ModuleType("pyzbar.pyzbar")
        sub.decode = lambda img: [
            types.SimpleNamespace(data=b"AB12")]
        pkg.pyzbar = sub
        sys.modules["pyzbar"] = pkg
        sys.modules["pyzbar.pyzbar"] = sub
        r = di.decode_qr_image(self.path)
        self.assertTrue(r["ok"], r["error"])
        self.assertEqual(r["content"], "AB12")
        self.assertEqual(r["decoder"], "pyzbar")

    def test_missing_file(self):
        r = di.decode_qr_image(os.path.join(self.tmp.name, "nope.png"))
        self.assertFalse(r["ok"])
        self.assertIn("不存在", r["error"])


class ResolveImportTest(unittest.TestCase):
    def test_deck_code_never_fetches_and_guides(self):
        calls = []
        r = di.resolve_import_input(
            "AB12", manager=FakeManager(),
            fetcher=lambda url: calls.append(url) or "")
        self.assertFalse(r["ok"])
        self.assertEqual(calls, [])  # 不打未查證 API
        self.assertIn("未查證", r["error"])
        self.assertIn("Deck Portal", r["guidance"])

    def test_share_url_scan_imports_exactly_40(self):
        cards = {cid: {"is_token": False} for cid in CARD_IDS}
        mgr = FakeManager(cards)
        fetched = []
        r = di.resolve_import_input(
            SHARE_URL, manager=mgr, name="我的皇家",
            fetcher=lambda url: fetched.append(url) or _html(CARD_IDS))
        self.assertTrue(r["ok"], r["error"])
        self.assertEqual(fetched, [SHARE_URL])
        self.assertEqual(mgr.imported, CARD_IDS)
        self.assertEqual(r["count"], 40)
        self.assertEqual(r["format"], "1")
        self.assertEqual(r["class_name_zh"], "皇家")
        self.assertEqual(r["token_count"], 40)

    def test_hash_builds_share_url_and_scans(self):
        cards = {cid: {} for cid in CARD_IDS}
        mgr = FakeManager(cards)
        fetched = []
        r = di.resolve_import_input(
            HASH, manager=mgr,
            fetcher=lambda url: fetched.append(url) or _html(CARD_IDS))
        self.assertTrue(r["ok"], r["error"])
        self.assertIn("/web/Deck/share?hash=", fetched[0])

    def test_scan_not_40_refuses_import(self):
        cards = {cid: {} for cid in CARD_IDS}
        mgr = FakeManager(cards)
        r = di.resolve_import_input(
            SHARE_URL, manager=mgr,
            fetcher=lambda url: _html(CARD_IDS[:39]))
        self.assertFalse(r["ok"])
        self.assertIsNone(mgr.imported)  # 不匯入錯牌
        self.assertEqual(r["scanned_count"], 39)
        self.assertIn("不等於 40", r["error"])
        self.assertIn("Deck Portal", r["guidance"])
        # 解析結果仍顯示（format/class/40 張）
        self.assertEqual((r["format"], r["class_id"], r["token_count"]),
                         ("1", 2, 40))

    def test_scan_filters_unknown_and_token_cards(self):
        cards = {cid: {} for cid in CARD_IDS}
        cards["99999999"] = {"is_token": True}
        mgr = FakeManager(cards)
        html = _html(CARD_IDS + ["99999999", "88888888"])
        r = di.resolve_import_input(
            SHARE_URL, manager=mgr, fetcher=lambda url: html)
        self.assertTrue(r["ok"], r["error"])

    def test_fetch_failure_is_explicit(self):
        def boom(url):
            raise OSError("network down")
        r = di.resolve_import_input(SHARE_URL, manager=FakeManager(),
                                    fetcher=boom)
        self.assertFalse(r["ok"])
        self.assertIn("掃描備援失敗", r["error"])
        self.assertIn("Deck Portal", r["guidance"])

    def test_invalid_hash_and_unknown(self):
        r = di.resolve_import_input("1.2.ABCD", manager=FakeManager(),
                                    fetcher=lambda url: "")
        self.assertFalse(r["ok"])
        self.assertIn("格式錯誤", r["error"])
        r = di.resolve_import_input("hello world")
        self.assertFalse(r["ok"])
        self.assertIn("無法辨識", r["error"])

    def test_other_official_url_uses_existing_fallback(self):
        mgr = FakeManager()
        url = "https://shadowverse-wb.com/cht/deck/xyz"
        r = di.resolve_import_input(url, manager=mgr)
        self.assertFalse(r["ok"])
        self.assertEqual(mgr.import_from_text_calls, [url])
        self.assertIn("備援", r["error"])

    def test_foreign_url_not_fetched(self):
        mgr = FakeManager()
        r = di.resolve_import_input("https://example.com/deck/xyz",
                                    manager=mgr)
        self.assertFalse(r["ok"])
        self.assertEqual(mgr.import_from_text_calls, [])


# ---------------------------------------------------------------------------
# control_panel 後端 + UI（Qt stub，寫法同 test_step43a）
# ---------------------------------------------------------------------------

class _FakeSignal:
    def __init__(self):
        self.handlers = []

    def connect(self, fn):
        self.handlers.append(fn)


class _FakeWidget:
    def __init__(self, *args, **kwargs):
        self._text = args[0] if args and isinstance(args[0], str) else ""
        self._plain = ""
        self.clicked = _FakeSignal()
        self.timeout = _FakeSignal()
        self.tabs_added = []
        self.items = {}
        self.enabled = True

    def setText(self, text):
        self._text = str(text)

    def text(self):
        return self._text

    def setPlainText(self, text):
        self._plain = str(text)

    def toPlainText(self):
        return self._plain

    def append(self, text):
        self._plain = (self._plain + "\n" + str(text)).strip("\n")

    def addTab(self, widget, label):
        self.tabs_added.append((widget, label))
        return len(self.tabs_added) - 1

    def setItem(self, row, col, item):
        self.items[(row, col)] = item

    def setEnabled(self, enabled):
        self.enabled = bool(enabled)

    def __getattr__(self, name):
        return lambda *a, **k: None


class _FakeFileDialog:
    next_path = ""

    @staticmethod
    def getOpenFileName(*args, **kwargs):
        return _FakeFileDialog.next_path, ""


def _install_qt_stubs():
    if "control_panel" in sys.modules:
        return sys.modules["control_panel"]
    widgets = types.ModuleType("PyQt6.QtWidgets")
    for name in ("QWidget", "QTabWidget", "QVBoxLayout", "QHBoxLayout",
                 "QLabel", "QLineEdit", "QTextEdit", "QPushButton",
                 "QTableWidget", "QFrame", "QHeaderView", "QProgressBar"):
        setattr(widgets, name, type(name, (_FakeWidget,), {}))
    widgets.QTableWidgetItem = type(
        "QTableWidgetItem", (_FakeWidget,), {})
    widgets.QFileDialog = _FakeFileDialog
    widgets.QApplication = type("QApplication", (_FakeWidget,), {
        "instance": classmethod(lambda cls: None)})
    core = types.ModuleType("PyQt6.QtCore")
    core.QTimer = type("QTimer", (_FakeWidget,), {})
    core.Qt = types.SimpleNamespace()
    gui = types.ModuleType("PyQt6.QtGui")
    gui.QFont = type("QFont", (_FakeWidget,), {})
    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtCore, pyqt6.QtGui, pyqt6.QtWidgets = core, gui, widgets
    for name, mod in (("PyQt6", pyqt6), ("PyQt6.QtCore", core),
                      ("PyQt6.QtGui", gui),
                      ("PyQt6.QtWidgets", widgets)):
        sys.modules[name] = mod
    import control_panel
    return control_panel


cp = _install_qt_stubs()


class ControlPanelBackendTest(unittest.TestCase):
    def test_import_deck_code_entry_removed(self):
        # Step56：4 碼入口已移除；誤貼代碼仍誠實引導分享連結/QR
        self.assertFalse(hasattr(cp, "import_deck_code"))
        r = cp.import_share_link("AB12", manager=FakeManager())
        self.assertFalse(r["ok"])
        text = cp.format_deck_import_result(r)
        self.assertIn("未查證", text)
        self.assertIn("Deck Portal", text)

    def test_import_share_link_success_format(self):
        cards = {cid: {} for cid in CARD_IDS}
        r = cp.import_share_link(
            SHARE_URL, manager=FakeManager(cards), name="分享皇家",
            fetcher=lambda url: _html(CARD_IDS))
        self.assertTrue(r["ok"], r["error"])
        text = cp.format_deck_import_result(r)
        self.assertIn("format=1", text)
        self.assertIn("皇家", text)
        self.assertIn("40 張", text)
        self.assertIn("匯入成功", text)

    def test_import_qr_image_file_code_content(self):
        saved = sys.modules.get("cv2")
        cv2 = types.ModuleType("cv2")
        cv2.IMREAD_COLOR = 1
        cv2.COLOR_BGR2GRAY = 6
        cv2.imread = lambda p: object()
        cv2.cvtColor = lambda img, code: img
        cv2.QRCodeDetector = type("D", (), {
            "detectAndDecodeMulti":
                lambda self, img: (True, ("AB12",), None, None)})
        sys.modules["cv2"] = cv2
        try:
            with tempfile.NamedTemporaryFile(
                    suffix=".png", delete=False) as f:
                f.write(b"x")
                path = f.name
            r = cp.import_qr_image_file(path, manager=FakeManager())
        finally:
            if saved is None:
                sys.modules.pop("cv2", None)
            else:
                sys.modules["cv2"] = saved
            os.unlink(path)
        self.assertFalse(r["ok"])  # QR 解出 4 碼一樣誠實引導
        self.assertEqual(r["qr_contents"], ["AB12"])
        self.assertIn("Deck Portal", cp.format_deck_import_result(r))


class ControlPanelUiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.panel = cp.ControlPanel(base_dir=self.tmp.name,
                                     deck_manager=FakeManager())

    def tearDown(self):
        self.tmp.cleanup()

    def _finish_import(self):
        thread = self.panel._deck_import_thread
        if thread is not None:
            thread.join(timeout=5)
        self.panel._poll_queue()
        return self.panel.import_result_box.toPlainText()

    def test_import_tab_has_share_qr_widgets_only(self):
        # Step56：匯入分頁無 4 碼代碼輸入/按鈕/handler
        for attr in ("deck_code_edit", "deck_code_btn"):
            self.assertNotIn(attr, vars(self.panel), attr)
        self.assertFalse(hasattr(type(self.panel),
                                 "_on_import_deck_code"))
        for attr in ("share_link_edit", "share_link_btn",
                     "qr_image_btn", "qr_path_label"):
            self.assertTrue(hasattr(self.panel, attr), attr)
        self.assertEqual(self.panel.share_link_btn.text(), "以分享連結匯入")
        self.assertEqual(self.panel.qr_image_btn.text(), "選 QR 圖片匯入")

    def test_share_handler_shows_parse_and_failure(self):
        # 無 fetcher 注入點的 UI 路徑會真抓頁；以 monkeypatch
        # 後端函式驗證 handler/queue/格式化接線（不打網路）。
        # 靜態掃描只給 3 張、不到 40 張時 _attempt_share_scan
        # 會掉進 Step52 渲染備援（真 Chromium＋真抓頁，
        # _finish_import 只等 5 秒，來不來得及是競態）；
        # 注入 renderer 讓後端不碰瀏覽器/網路，渲染本身由
        # test_step52 覆蓋。
        orig = cp.import_share_link
        cp.import_share_link = lambda link, manager=None, name=None: \
            di.resolve_import_input(
                link, manager=manager, name=name,
                fetcher=lambda url: _html(CARD_IDS[:3]),
                renderer=lambda url, cards=None, class_id=None: {
                    "ok": False, "deck_ids": [], "scanned_count": 3,
                    "error": "渲染抓取未取得 40 張"})
        try:
            self.panel.share_link_edit.setText(SHARE_URL)
            self.panel._on_import_share_link()
            text = self._finish_import()
        finally:
            cp.import_share_link = orig
        self.assertIn("format=1", text)
        self.assertIn("40 張", text)
        self.assertIn("匯入未成功", text)
        self.assertIn("Deck Portal", text)

    def test_qr_handler_picks_file(self):
        orig = cp.import_qr_image_file
        cp.import_qr_image_file = lambda path, manager=None, name=None: {
            "ok": False, "kind": "deck_code", "qr_contents": ["AB12"],
            "decoder": "opencv", "error": "WB API 端點未查證",
            "guidance": di.DECK_CODE_GUIDANCE, "token_count": 0}
        # 全 discover 執行時 control_panel.QFileDialog 是
        # test_step43a 先裝的 stub（getOpenFileName 回 ""），
        # 本檔的 _FakeFileDialog.next_path 寫不到它；測試期間
        # 直接把本檔 fake 指給 control_panel，測完還原。
        orig_dialog = cp.QFileDialog
        cp.QFileDialog = _FakeFileDialog
        _FakeFileDialog.next_path = "/tmp/qr.png"
        try:
            self.panel._on_import_qr_image()
            text = self._finish_import()
        finally:
            cp.import_qr_image_file = orig
            cp.QFileDialog = orig_dialog
            _FakeFileDialog.next_path = ""
        self.assertEqual(self.panel.qr_path_label.text(), "/tmp/qr.png")
        self.assertIn("QR 解碼（opencv）：AB12", text)
        self.assertIn("Deck Portal", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
