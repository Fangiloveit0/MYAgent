"""Step56 測試：移除 4 碼牌組代碼入口，只保留分享連結/QR。

執行：python3 tests/test_step56.py（在 step56/ 目錄下）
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

    def import_deck_text(self, text, name=None):
        ids = [ln.strip() for ln in text.splitlines() if ln.strip()]
        self.imported = ids
        self.active_deck_name = name or "shared_deck"
        return {"ok": len(ids) == 40, "name": self.active_deck_name,
                "count": len(ids), "error": None}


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
        self.visible = True
        self.object_name = ""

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

    def setObjectName(self, name):
        self.object_name = name

    def show(self):
        self.visible = True

    def hide(self):
        self.visible = False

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
    widgets.QTableWidgetItem = type("QTableWidgetItem", (_FakeWidget,), {})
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


class NoDeckCodeEntryUiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.panel = cp.ControlPanel(base_dir=self.tmp.name,
                                     deck_manager=FakeManager())

    def test_import_tab_no_code_entry_share_qr_retained(self):
        for attr in ("deck_code_edit", "deck_code_btn"):
            self.assertNotIn(attr, vars(self.panel), attr)
        self.assertFalse(hasattr(type(self.panel),
                                 "_on_import_deck_code"))
        for attr in ("share_link_edit", "share_link_btn",
                     "qr_image_btn", "qr_path_label"):
            self.assertTrue(hasattr(self.panel, attr), attr)
        self.assertEqual(self.panel.share_link_btn.text(),
                         "以分享連結匯入")
        self.assertEqual(self.panel.qr_image_btn.text(),
                         "選 QR 圖片匯入")

    def test_training_tab_no_code_entry_share_qr_retained(self):
        for attr in ("training_code_edit", "training_code_btn"):
            self.assertNotIn(attr, vars(self.panel), attr)
        self.assertFalse(hasattr(type(self.panel),
                                 "_on_add_training_code"))
        for attr in ("training_share_link_edit",
                     "training_share_link_btn", "training_qr_btn",
                     "training_qr_path_label"):
            self.assertTrue(hasattr(self.panel, attr), attr)
        self.assertEqual(self.panel.training_share_link_btn.text(),
                         "以分享連結加入訓練池")
        self.assertEqual(self.panel.training_qr_btn.text(),
                         "選 QR 圖片加入訓練池")

    def test_source_has_no_code_entry_ui_strings(self):
        with open(os.path.join(SRC, "control_panel.py"),
                  encoding="utf-8") as f:
            source = f.read()
        for phrase in ("以代碼匯入", "以代碼加入訓練池",
                       "4 碼牌組代碼（或貼 deck hash）",
                       "官方代碼", "官方牌組代碼"):
            self.assertNotIn(phrase, source)
        for name in ("targeted_training.py", "module_4_brain.py"):
            with open(os.path.join(SRC, name), encoding="utf-8") as f:
                self.assertNotIn("官方代碼", f.read(), name)

    def test_import_buttons_toggle_without_code_btn(self):
        self.panel._set_deck_import_buttons_enabled(False)
        self.assertFalse(self.panel.share_link_btn.enabled)
        self.assertFalse(self.panel.qr_image_btn.enabled)
        self.panel._set_deck_import_buttons_enabled(True)
        self.assertTrue(self.panel.share_link_btn.enabled)
        self.panel._set_training_import_buttons_enabled(False)
        self.assertFalse(self.panel.training_share_link_btn.enabled)
        self.assertFalse(self.panel.training_qr_btn.enabled)


class NoDeckCodeBackendTest(unittest.TestCase):
    def test_import_deck_code_wrapper_removed(self):
        self.assertFalse(hasattr(cp, "import_deck_code"))

    def test_mis_pasted_code_guides_to_share_or_qr(self):
        # 後端 4 碼分類保留：誤貼/QR 解出代碼仍誠實引導，不匯入
        r = cp.import_share_link("AB12", manager=FakeManager())
        self.assertFalse(r["ok"])
        text = cp.format_deck_import_result(r)
        self.assertIn("Deck Portal", text)
        self.assertIn("分享連結", text)
        with tempfile.TemporaryDirectory() as base:
            r2 = cp.add_training_deck_from_official(
                "AB12", base_dir=base, manager=FakeManager())
        self.assertFalse(r2["ok"])
        self.assertIn("分享連結", r2["guidance"])
        self.assertEqual(di.classify_qr_content("AB12")["kind"],
                         "deck_code")

    def test_share_link_import_still_works(self):
        mgr = FakeManager({cid: {} for cid in CARD_IDS})
        r = cp.import_share_link(
            SHARE_URL, manager=mgr, name="分享皇家",
            fetcher=lambda url: _html(CARD_IDS))
        self.assertTrue(r["ok"], r.get("error"))
        self.assertEqual(r["count"], 40)

    def test_share_link_training_pool_still_works(self):
        mgr = FakeManager({cid: {} for cid in CARD_IDS})
        with tempfile.TemporaryDirectory() as base:
            r = cp.add_training_deck_from_official(
                SHARE_URL, name="pool_share", base_dir=base,
                manager=mgr, fetcher=lambda url: _html(CARD_IDS))
            self.assertTrue(r["ok"], r)
            self.assertEqual(r["count"], 40)
            self.assertTrue(os.path.isfile(r["path"]))
        self.assertIsNone(mgr.imported)  # 不設為使用中


if __name__ == "__main__":
    unittest.main(verbosity=2)
