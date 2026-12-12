"""Step57 測試：牌組資料庫選取 / 自動去重 / 自動命名。

覆蓋：auto_deck_name（職業_日期/衝突序號/未知職業）、
infer_deck_class（hint/多數決/並列未知）、list_selectable_decks
（使用者 json + 訓練池 txt、重複標示）、format_saved_deck_content
（選取自動顯示內容）、select_saved_deck（免重匯入設為使用中、
訓練池複製、同名不同內容不覆寫、張數不完整拒絕）、
deduplicate_saved_decks（同目錄刪重複保留使用中/最舊、跨目錄
與主流不刪、dry_run）、分享連結未命名自動命名、訓練池自動命名、
UI 選取器/資料庫選取顯示/清除重複按鈕。
執行：python3 tests/test_step57.py（在 step57/ 目錄下）
"""
import json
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
IDS = [str(10000000 + i) for i in range(40)]
IDS2 = [str(20000000 + i) for i in range(40)]
CARDS = {cid: {"name": f"皇家卡{i}", "cost": 1 + i % 8, "class_id": 2}
         for i, cid in enumerate(IDS)}
CARDS.update({cid: {"name": f"巫師卡{i}", "cost": 2, "class_id": 3}
              for i, cid in enumerate(IDS2)})


class FakeManager:
    def __init__(self, cards=None):
        self.db = types.SimpleNamespace(cards=cards or {})
        self.saved_decks = {}
        self.active_deck_name = ""
        self.active_deck_ids = []

    def save_deck(self, name, ids):
        self.saved_decks[name] = list(ids)
        self.active_deck_name = name
        self.active_deck_ids = list(ids)

    def set_active_deck(self, name):
        if name in self.saved_decks:
            self.active_deck_name = name
            self.active_deck_ids = list(self.saved_decks[name])

    def import_deck_text(self, text, name=None):
        ids = [ln.strip() for ln in text.splitlines()
               if ln.strip().isdigit()]
        if len(ids) != 40:
            return {"ok": False, "name": None, "count": len(ids),
                    "deck_ids": ids, "error": "不是 40 張"}
        deck_name = name or "shared_deck"
        self.save_deck(deck_name, ids)
        return {"ok": True, "name": deck_name, "count": 40,
                "deck_ids": ids, "error": None}


class _FakeSignal:
    def __init__(self):
        self.handlers = []

    def connect(self, fn):
        self.handlers.append(fn)

    def emit(self, *args):
        for fn in self.handlers:
            fn(*args)


class _FakeWidget:
    def __init__(self, *args, **kwargs):
        self._text = args[0] if args and isinstance(args[0], str) else ""
        self._plain = ""
        self.clicked = _FakeSignal()
        self.timeout = _FakeSignal()
        self.currentIndexChanged = _FakeSignal()
        self.itemSelectionChanged = _FakeSignal()
        self.cellClicked = _FakeSignal()
        self.tabs_added = []
        self.items = {}
        self.combo_items = []
        self._current = -1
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

    def item(self, row, col):
        return self.items.get((row, col))

    def currentRow(self):
        return getattr(self, "_row", -1)

    def clear(self):
        self.combo_items = []
        self._current = -1

    def addItem(self, label, data=None):
        self.combo_items.append((label, data))
        if self._current < 0:
            self._current = 0

    def setCurrentIndex(self, index):
        self._current = index
        self.currentIndexChanged.emit(index)

    def currentIndex(self):
        return self._current

    def currentData(self):
        if 0 <= self._current < len(self.combo_items):
            return self.combo_items[self._current][1]
        return None

    def currentText(self):
        if 0 <= self._current < len(self.combo_items):
            return self.combo_items[self._current][0]
        return ""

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
                 "QTableWidget", "QFrame", "QHeaderView", "QProgressBar",
                 "QComboBox"):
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


def _write_user_deck(base, name, ids, mtime=None):
    directory = os.path.join(base, "data", "decks")
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"name": name, "deck_ids": list(ids)}, f)
    if mtime:
        os.utime(path, (mtime, mtime))
    return path


def _write_training_deck(base, name, ids):
    directory = os.path.join(base, "data", "training_decks")
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{name}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(ids) + "\n")
    return path


def _html(ids):
    return "".join(f'{{"card_id": "{cid}"}}' for cid in ids)


class AutoNameTest(unittest.TestCase):
    def test_class_date_and_collision(self):
        self.assertEqual(
            cp.auto_deck_name("皇家", when="20261212"), "皇家_20261212")
        self.assertEqual(
            cp.auto_deck_name("皇家", ["皇家_20261212"],
                              when="20261212"), "皇家_20261212_2")
        self.assertEqual(
            cp.auto_deck_name("皇家",
                              ["皇家_20261212", "皇家_20261212_2"],
                              when="20261212"), "皇家_20261212_3")
        self.assertEqual(di.auto_deck_name("巫師", when="20261212"),
                         "巫師_20261212")

    def test_unknown_class_not_guessed(self):
        self.assertEqual(cp.auto_deck_name(None, when="20261212"),
                         "牌組_20261212")
        self.assertEqual(cp.auto_deck_name("", when="20261212"),
                         "牌組_20261212")

    def test_infer_class(self):
        hint = cp.infer_deck_class(IDS, CARDS, class_id_hint=2)
        self.assertEqual((hint["class_id"], hint["class_name_zh"]),
                         (2, "皇家"))
        majority = cp.infer_deck_class(IDS, CARDS)
        self.assertEqual(majority["class_name_zh"], "皇家")
        tie_cards = {"1": {"class_id": 2}, "2": {"class_id": 3}}
        self.assertIsNone(cp.infer_deck_class(["1", "2"], tie_cards)
                          ["class_id"])
        self.assertIsNone(cp.infer_deck_class(IDS, {})["class_id"])
        neutral = {"1": {"class_id": 0}}
        self.assertIsNone(cp.infer_deck_class(["1"], neutral)
                          ["class_id"])


class SelectableDecksTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = self.tmp.name

    def test_list_user_and_training_with_duplicate_mark(self):
        _write_user_deck(self.base, "imported_8827", IDS, mtime=1000)
        _write_user_deck(self.base, "imported_9137",
                         list(reversed(IDS)), mtime=2000)
        _write_training_deck(self.base, "訓練皇家", IDS)
        entries = cp.list_selectable_decks(self.base, cards=CARDS)
        self.assertEqual(len(entries), 3)
        by_name = {e["name"]: e for e in entries}
        self.assertEqual(by_name["imported_8827"]["class_name_zh"],
                         "皇家")
        self.assertEqual(by_name["imported_8827"]["count"], 40)
        # 同目錄重複標示（保留最舊）；跨目錄不標
        self.assertEqual(by_name["imported_9137"]["duplicate_of"],
                         "imported_8827")
        self.assertIsNone(by_name["imported_8827"]["duplicate_of"])
        self.assertIsNone(by_name["訓練皇家"]["duplicate_of"])

    def test_format_content_shows_cards(self):
        _write_user_deck(self.base, "皇家_20261212", IDS)
        entry = cp.list_selectable_decks(self.base, cards=CARDS)[0]
        text = cp.format_saved_deck_content(entry, cards=CARDS)
        self.assertIn("已選取牌組：皇家_20261212", text)
        self.assertIn("使用者牌組，皇家，40 張", text)
        self.assertIn("皇家卡0", text)

    def test_select_sets_active_without_reimport(self):
        _write_user_deck(self.base, "皇家_20261212", IDS)
        mgr = FakeManager(CARDS)
        mgr.saved_decks["皇家_20261212"] = list(IDS)
        result = cp.select_saved_deck(
            "皇家_20261212", manager=mgr, base_dir=self.base)
        self.assertTrue(result["ok"], result)
        self.assertEqual(mgr.active_deck_name, "皇家_20261212")
        self.assertEqual(mgr.active_deck_ids, IDS)
        self.assertIn("牌組內容", result["deck_content_text"])

    def test_select_training_copies_and_keeps_original(self):
        path = _write_training_deck(self.base, "訓練巫師", IDS2)
        entry = cp.list_selectable_decks(self.base, cards=CARDS)[0]
        mgr = FakeManager(CARDS)
        result = cp.select_saved_deck(entry, manager=mgr,
                                      base_dir=self.base)
        self.assertTrue(result["ok"], result)
        self.assertEqual(mgr.active_deck_ids, IDS2)
        self.assertTrue(os.path.exists(path))  # 訓練池原檔保留

    def test_select_same_name_different_content_not_overwrite(self):
        _write_training_deck(self.base, "同名", IDS2)
        entry = cp.list_selectable_decks(self.base, cards=CARDS)[0]
        mgr = FakeManager(CARDS)
        mgr.saved_decks["同名"] = list(IDS)
        result = cp.select_saved_deck(entry, manager=mgr,
                                      base_dir=self.base)
        self.assertTrue(result["ok"], result)
        self.assertEqual(mgr.saved_decks["同名"], IDS)  # 未覆寫
        self.assertNotEqual(result["name"], "同名")
        self.assertEqual(mgr.active_deck_ids, IDS2)

    def test_select_incomplete_rejected(self):
        _write_user_deck(self.base, "殘缺", IDS[:10])
        entry = cp.list_selectable_decks(self.base)[0]
        mgr = FakeManager(CARDS)
        result = cp.select_saved_deck(entry, manager=mgr,
                                      base_dir=self.base)
        self.assertFalse(result["ok"])
        self.assertIn("40", result["error"])
        self.assertEqual(mgr.active_deck_ids, [])


class DedupeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = self.tmp.name

    def test_dedupe_keeps_oldest_deletes_duplicate(self):
        keep = _write_user_deck(self.base, "imported_8827", IDS,
                                mtime=1000)
        dup = _write_user_deck(self.base, "imported_9137",
                               list(reversed(IDS)), mtime=2000)
        other = _write_user_deck(self.base, "巫師牌組", IDS2,
                                 mtime=1500)
        training = _write_training_deck(self.base, "訓練皇家", IDS)
        mgr = FakeManager(CARDS)
        mgr.saved_decks = {"imported_8827": IDS,
                           "imported_9137": IDS, "巫師牌組": IDS2}
        result = cp.deduplicate_saved_decks(base_dir=self.base,
                                            manager=mgr)
        self.assertTrue(result["ok"], result)
        self.assertEqual([r["name"] for r in result["removed"]],
                         ["imported_9137"])
        self.assertTrue(os.path.exists(keep))
        self.assertFalse(os.path.exists(dup))
        self.assertTrue(os.path.exists(other))
        self.assertTrue(os.path.exists(training))  # 跨目錄不刪
        self.assertNotIn("imported_9137", mgr.saved_decks)
        self.assertIn("已刪除 1 份", result["message"])

    def test_dedupe_keeps_active(self):
        old = _write_user_deck(self.base, "舊的", IDS, mtime=1000)
        active = _write_user_deck(self.base, "使用中", IDS, mtime=2000)
        mgr = FakeManager(CARDS)
        mgr.active_deck_name = "使用中"
        mgr.active_deck_ids = list(IDS)
        result = cp.deduplicate_saved_decks(base_dir=self.base,
                                            manager=mgr)
        self.assertEqual([r["name"] for r in result["removed"]],
                         ["舊的"])
        self.assertTrue(os.path.exists(active))
        self.assertFalse(os.path.exists(old))

    def test_dedupe_dry_run_and_no_duplicate(self):
        _write_user_deck(self.base, "a", IDS, mtime=1000)
        dup = _write_user_deck(self.base, "b", IDS, mtime=2000)
        result = cp.deduplicate_saved_decks(base_dir=self.base,
                                            dry_run=True)
        self.assertEqual(len(result["removed"]), 1)
        self.assertTrue(os.path.exists(dup))
        os.remove(dup)
        result = cp.deduplicate_saved_decks(base_dir=self.base)
        self.assertEqual(result["removed"], [])
        self.assertIn("沒有完全相同", result["message"])


class ImportAutoNameTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = self.tmp.name

    def test_share_link_unnamed_auto_named_by_class(self):
        mgr = FakeManager(CARDS)
        result = cp.import_share_link(
            SHARE_URL, manager=mgr, fetcher=lambda url: _html(IDS))
        self.assertTrue(result["ok"], result)
        self.assertRegex(result["name"], r"^皇家_\d{8}$")

    def test_share_link_named_keeps_name(self):
        mgr = FakeManager(CARDS)
        result = cp.import_share_link(
            SHARE_URL, manager=mgr, fetcher=lambda url: _html(IDS),
            name="世一")
        self.assertEqual(result["name"], "世一")

    def test_training_unnamed_auto_named_no_overwrite(self):
        mgr = FakeManager(CARDS)
        first = cp.add_training_deck_from_official(
            SHARE_URL, base_dir=self.base, manager=mgr,
            fetcher=lambda url: _html(IDS))
        self.assertTrue(first["ok"], first)
        self.assertRegex(first["name"], r"^皇家_\d{8}$")
        second = cp.add_training_deck_from_official(
            SHARE_URL, base_dir=self.base, manager=mgr,
            fetcher=lambda url: _html(IDS2))
        self.assertTrue(second["ok"], second)
        self.assertNotEqual(second["name"], first["name"])
        self.assertTrue(os.path.exists(first["path"]))
        self.assertTrue(os.path.exists(second["path"]))


class UiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = self.tmp.name
        _write_user_deck(self.base, "皇家_20261212", IDS, mtime=1000)
        _write_user_deck(self.base, "imported_9137", IDS, mtime=2000)
        self.mgr = FakeManager(CARDS)
        self.mgr.saved_decks["皇家_20261212"] = list(IDS)
        self.panel = cp.ControlPanel(
            base_dir=self.base, deck_manager=self.mgr,
            auto_check_update=False)

    def test_selector_populated_and_selection_shows_content(self):
        labels = [label for label, _ in
                  self.panel.saved_deck_selector.combo_items]
        self.assertTrue(any("皇家_20261212" in x for x in labels))
        self.assertTrue(any("重複" in x for x in labels))
        self.panel.saved_deck_selector.setCurrentIndex(0)
        text = self.panel.import_result_box.toPlainText()
        self.assertIn("已選取牌組", text)
        self.assertIn("皇家卡0", text)

    def test_activate_saved_deck_button(self):
        self.panel.saved_deck_selector.setCurrentIndex(0)
        self.panel.saved_deck_activate_btn.clicked.emit()
        self.assertEqual(self.mgr.active_deck_ids, IDS)
        self.assertIn("已設為使用中牌組",
                      self.panel.import_result_box.toPlainText())

    def test_dedupe_button(self):
        self.panel.dedupe_decks_btn.clicked.emit()
        self.assertIn("已刪除 1 份",
                      self.panel.import_result_box.toPlainText())
        entries = cp.list_selectable_decks(self.base)
        self.assertEqual(len(entries), 1)

    def test_database_selection_shows_content(self):
        # 找使用者牌組列（路徑欄對應，排序不影響）
        row = next(i for i, e in enumerate(self.panel._database_rows)
                   if e.get("name") == "皇家_20261212")
        self.panel._on_database_selected(row)
        text = self.panel.database_content_box.toPlainText()
        self.assertIn("已選取牌組：皇家_20261212", text)
        self.assertIn("皇家卡0", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
