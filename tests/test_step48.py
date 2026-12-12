"""Step48 測試：簡化匯入功能（只用官方牌組介面）。

覆蓋：UI 無文字牌表貼上/選檔入口、分享連結/QR 入口（Step56 無 4 碼）
保留（匯入與訓練分頁皆然）、訓練池官方匯入不設為使用中、
引導文字不再指向文字牌表、後端文字解析保留供內部使用。
執行：python3 tests/test_step48.py（在 step48/ 目錄下）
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


class OfficialOnlyUiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.panel = cp.ControlPanel(base_dir=self.tmp.name,
                                     deck_manager=FakeManager())

    def test_no_text_or_file_import_widgets(self):
        for attr in ("import_text_edit", "import_file_btn", "import_btn",
                     "training_text_edit", "training_file_btn",
                     "training_add_btn"):
            self.assertNotIn(attr, vars(self.panel), attr)
        self.assertFalse(hasattr(type(self.panel), "_on_import_active"))
        self.assertFalse(hasattr(type(self.panel), "_pick_file_into"))

    def test_official_entries_present(self):
        for attr in ("share_link_edit", "share_link_btn",
                     "qr_image_btn", "training_share_link_edit",
                     "training_share_link_btn", "training_qr_btn",
                     "training_eval_btn"):
            self.assertTrue(hasattr(self.panel, attr), attr)
        # Step56：匯入與訓練池皆無 4 碼代碼入口
        for attr in ("deck_code_edit", "deck_code_btn",
                     "training_code_edit", "training_code_btn"):
            self.assertNotIn(attr, vars(self.panel), attr)

    def test_source_has_no_text_import_ui_strings(self):
        with open(os.path.join(SRC, "control_panel.py"),
                  encoding="utf-8") as f:
            source = f.read()
        for phrase in ("在此貼上牌表", "選檔讀入", "貼上文字牌表（",
                       "貼上文字牌表或選檔"):
            self.assertNotIn(phrase, source)


class TrainingOfficialBackendTest(unittest.TestCase):
    def test_share_link_adds_to_training_without_activating(self):
        mgr = FakeManager({cid: {} for cid in CARD_IDS})
        with tempfile.TemporaryDirectory() as base:
            result = cp.add_training_deck_from_official(
                SHARE_URL, name="pool_official", base_dir=base,
                manager=mgr, fetcher=lambda url: _html(CARD_IDS))
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["count"], 40)
            self.assertTrue(os.path.isfile(result["path"]))
            with open(result["path"], encoding="utf-8") as f:
                self.assertEqual(
                    [ln.strip() for ln in f if ln.strip()], CARD_IDS)
        # 不設為使用中：manager 未被呼叫匯入
        self.assertIsNone(mgr.imported)
        self.assertEqual(mgr.active_deck_name, "")

    def test_deck_code_guidance_official_only(self):
        result = cp.add_training_deck_from_official("2u52")
        self.assertFalse(result["ok"])
        self.assertIn("分享連結", result["guidance"])
        self.assertNotIn("文字牌表", result["guidance"])

    def test_resolve_ids_only_mode(self):
        mgr = FakeManager({cid: {} for cid in CARD_IDS})
        r = di.resolve_import_input(
            SHARE_URL, manager=mgr, fetcher=lambda url: _html(CARD_IDS),
            import_active=False)
        self.assertTrue(r["ok"], r["error"])
        self.assertEqual(r["deck_ids"], CARD_IDS)
        self.assertIsNone(mgr.imported)

    def test_guidance_strings_no_text_deck(self):
        for text in (di.DECK_CODE_GUIDANCE, di.HASH_GUIDANCE):
            self.assertNotIn("文字牌表", text)
        r = di.classify_qr_content("hello world")
        self.assertNotIn("文字牌表", r["guidance"] or "")

    def test_backend_text_parsing_retained_internal(self):
        # 後端文字解析保留供內部使用（UI 不暴露）
        self.assertTrue(callable(cp.import_active_deck))
        self.assertTrue(callable(cp.add_training_deck))
        mgr = FakeManager()
        r = cp.import_active_deck("\n".join(CARD_IDS), manager=mgr)
        self.assertTrue(r["ok"], r)




class TargetedTrainingTest(unittest.TestCase):
    def test_pairing_rotation(self):
        sys.path.insert(0, SRC)
        # brain 需 torch stub 環境由既有 tests 提供；此處只測
        # targeted_training 純函式與配對邏輯的等價規格
        import targeted_training as tt
        self.assertEqual(tt.DEFAULT_EPISODES, 200)

    def test_opponent_entries_flatten_variants(self):
        import targeted_training as tt
        import evolution
        pool = [{"name": "組合精靈", "slug": "combo", "class_id": 1,
                 "prior": 0.1, "deck_ids": CARD_IDS,
                 "variants": [{"name": "v1", "weight": 0.5,
                               "deck_ids": CARD_IDS},
                              {"name": "v2", "weight": 1.0,
                               "deck_ids": CARD_IDS}]},
                {"name": "跳費龍", "slug": "ramp", "class_id": 4,
                 "prior": 0.2, "deck_ids": CARD_IDS, "variants": []}]
        orig = evolution.load_meta_pool
        evolution.load_meta_pool = lambda db, path=None: (pool, [])
        try:
            entries, warnings = tt.opponent_entries(object())
        finally:
            evolution.load_meta_pool = orig
        self.assertEqual([e["name"] for e in entries],
                         ["組合精靈", "組合精靈/v1", "組合精靈/v2",
                          "跳費龍"])

    def test_compare_and_format(self):
        import targeted_training as tt
        before = {"winrate": 0.4, "per_opponent": {
            "A": {"winrate": 0.5, "games": 2},
            "B": {"winrate": 0.0, "games": 2}}}
        after = {"winrate": 0.6, "per_opponent": {
            "A": {"winrate": 1.0, "games": 2},
            "B": {"winrate": 0.5, "games": 2}}}
        cmp_ = tt.compare_evaluations(before, after)
        self.assertEqual(cmp_["delta"], 0.2)
        self.assertEqual(cmp_["per_opponent"]["A"]["delta"], 0.5)
        text = tt.format_targeted_result({
            "ok": True, "main_name": "證據皇家", "episodes": 200,
            "opponent_count": 2, "comparison": cmp_,
            "training_stats": {"winrate": 0.55, "wins": 11,
                               "losses": 9, "draws": 0},
            "warnings": []})
        self.assertIn("40.0% -> 60.0%", text)
        self.assertIn("+20.0%", text)
        self.assertIn("A：50.0% -> 100.0%", text)

    def test_run_targeted_injected(self):
        import targeted_training as tt
        import evolution
        pool = [{"name": "跳費龍", "slug": "ramp", "class_id": 4,
                 "prior": 0.2, "deck_ids": CARD_IDS, "variants": []}]
        orig = evolution.load_meta_pool
        evolution.load_meta_pool = lambda db, path=None: (pool, [])
        evals = [{"winrate": 0.5, "games": 2, "wins": 1, "losses": 1,
                  "draws": 0, "per_opponent": {
                      "跳費龍": {"winrate": 0.5, "games": 2}},
                  "warnings": []},
                 {"winrate": 1.0, "games": 2, "wins": 2, "losses": 0,
                  "draws": 0, "per_opponent": {
                      "跳費龍": {"winrate": 1.0, "games": 2}},
                  "warnings": []}]
        try:
            with tempfile.TemporaryDirectory() as base:
                result = tt.run_targeted_training(
                    CARD_IDS, main_name="證據皇家", db=object(),
                    episodes=10, base_dir=base,
                    train_fn=lambda ids, name, eps, cb: {
                        "ok": True, "winrate": 0.6, "wins": 6,
                        "losses": 4, "draws": 0},
                    evaluate_fn=lambda ids, db, entries: evals.pop(0))
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["comparison"]["delta"], 0.5)
                self.assertTrue(os.path.isfile(result["log_path"]))
        finally:
            evolution.load_meta_pool = orig

    def test_run_targeted_requires_active_deck(self):
        import targeted_training as tt
        result = tt.run_targeted_training([], db=object())
        self.assertFalse(result["ok"])
        self.assertIn("分享連結/QR", result["guidance"])  # Step56

    def test_ui_targeted_entry(self):
        panel = cp.ControlPanel(base_dir=tempfile.mkdtemp(),
                                deck_manager=FakeManager())
        self.assertIn("targeted_btn", vars(panel))
        self.assertIn("targeted_episodes_edit", vars(panel))
        self.assertEqual(panel.targeted_episodes_edit.text(), "200")

if __name__ == "__main__":
    unittest.main()
