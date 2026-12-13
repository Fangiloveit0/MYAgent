"""Step43A 測試：操作 UI（control_panel.py + start_ui.bat）。

覆蓋：後端純函式 list_training_database / training_status /
add_training_deck / import_active_deck / evaluate_deck_vs_meta /
start_evolution（evolution 未就緒不 crash、就緒時參數傳遞）、
格式化函式、PyQt6 stub 下 UI 建構與各分頁 handler 不 crash、
start_ui.bat 純 ASCII。
執行：python3 tests/test_step43a.py（在 step43/ 目錄下）
"""
import hashlib
import json
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)


# ---------------------------------------------------------------------------
# PyQt6 stub（參考既有 tests stub 寫法，擴充通用 widget）
# ---------------------------------------------------------------------------

class _FakeSignal:
    def __init__(self):
        self.handlers = []

    def connect(self, fn):
        self.handlers.append(fn)

    def emit(self, *args):
        for fn in self.handlers:
            fn(*args)


class _FakeHeader:
    def __init__(self):
        self.default_section_size = None

    def setDefaultSectionSize(self, size):
        self.default_section_size = size


class _FakeWidget:
    """Qt widget 通用替身（全 discover 執行時最先被 control_panel
    綁定：test_step43a 最先 import control_panel，後面各檔的
    setdefault/重裝 stub 都改不了已綁定的類別，故此處必須一次
    備齊下游測試所需的屬性與方法，否則 __getattr__ 回傳的
    lambda 會冒充屬性值——例如 style_sheet/object_name/
    combo_items 變成 function、winrate_bar 變成 None）。

    語意對照各檔自帶的豐富版 fake（test_step44/45/49c/57/
    59/60/62/64）：setCurrentIndex 會 emit currentIndexChanged
    （test_step57 選取後顯示內容靠它）、addItem 首筆把
    combo_index 歸 0、clear 重置 combo。
    """

    def __init__(self, *args, **kwargs):
        self._text = args[0] if args and isinstance(args[0], str) else ""
        self._plain = ""
        self.clicked = _FakeSignal()
        self.timeout = _FakeSignal()
        self.itemSelectionChanged = _FakeSignal()
        self.cellClicked = _FakeSignal()
        self.currentIndexChanged = _FakeSignal()
        self.stateChanged = _FakeSignal()
        self.tabs_added = []
        self.items = {}
        self.enabled = True
        self.visible = True
        self.object_name = ""
        self.style_sheet = ""
        self.value = None
        self.sorting = None
        self.column_widths = {}
        self.combo_items = []  # [(label, data)]
        self.combo_index = 0
        self.row_count = 0
        self.min_height = None
        self.min_width = None
        self.checked = False
        self._vheader = _FakeHeader()
        self._hheader = _FakeHeader()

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

    def setRowCount(self, count):
        self.row_count = int(count)

    def setEnabled(self, enabled):
        self.enabled = bool(enabled)

    def setObjectName(self, name):
        self.object_name = name

    def setStyleSheet(self, qss):
        self.style_sheet = qss

    def show(self):
        self.visible = True

    def hide(self):
        self.visible = False

    def setValue(self, value):
        self.value = value

    def setSortingEnabled(self, enabled):
        self.sorting = bool(enabled)

    def setColumnWidth(self, col, width):
        self.column_widths[col] = width

    def setMinimumHeight(self, height):
        self.min_height = int(height)

    def setMinimumWidth(self, width):
        self.min_width = int(width)

    def verticalHeader(self):
        return self._vheader

    def horizontalHeader(self):
        return self._hheader

    def setChecked(self, checked):
        self.checked = bool(checked)

    def isChecked(self):
        return self.checked

    # QComboBox 行為
    def addItem(self, label, data=None):
        was_empty = not self.combo_items
        self.combo_items.append((str(label), data))
        if was_empty:
            self.combo_index = 0

    def addItems(self, labels):
        for label in labels:
            self.addItem(label)

    def clear(self):
        self.combo_items = []
        self.combo_index = 0

    def setCurrentIndex(self, index):
        self.combo_index = int(index)
        self.currentIndexChanged.emit(index)

    def currentIndex(self):
        return self.combo_index

    def setCurrentText(self, text):
        for i, (label, _data) in enumerate(self.combo_items):
            if label == str(text):
                self.combo_index = i
                return
        self._text = str(text)

    def currentText(self):
        if self.combo_items:
            return self.combo_items[self.combo_index][0]
        return self._text

    def currentData(self):
        if self.combo_items:
            return self.combo_items[self.combo_index][1]
        return None

    def __getattr__(self, name):
        # 其餘 Qt 方法（setLayout/addWidget/resize/start...）
        # 一律回 no-op callable，建構 UI 不 crash 即可。
        return lambda *a, **k: None


class _FakeTableItem:
    def __init__(self, text=""):
        self._text = str(text)

    def text(self):
        return self._text


class _FakeFileDialog:
    @staticmethod
    def getOpenFileName(*args, **kwargs):
        return "", ""


class _FakeApplication(_FakeWidget):
    _instance = None

    def __init__(self, argv=None):
        super().__init__()
        _FakeApplication._instance = self

    @classmethod
    def instance(cls):
        return cls._instance

    def exec(self):
        return 0


def _install_qt_stubs():
    # 只補缺口、不覆寫：共用 stub（test_step1 完整版）已存在時
    # setdefault 原樣保留，缺屬性才補；絕不以直接指派
    # sys.modules[name] = mod 取代模組——舊寫法無條件執行，
    # 會在全 discover 中段蓋掉完整 stub（QtCore 只剩 QTimer/Qt，
    # 無 QRect），後面再有人 import module_6_overlay 即失敗。
    pyqt6 = sys.modules.setdefault("PyQt6", types.ModuleType("PyQt6"))
    core = sys.modules.setdefault("PyQt6.QtCore",
                                  types.ModuleType("PyQt6.QtCore"))
    gui = sys.modules.setdefault("PyQt6.QtGui",
                                 types.ModuleType("PyQt6.QtGui"))
    widgets = sys.modules.setdefault("PyQt6.QtWidgets",
                                     types.ModuleType("PyQt6.QtWidgets"))
    # 進階元件須一次備齊：control_panel 在 import 時以 try/except
    # 探測 QProgressBar/QComboBox/QCheckBox/QScrollArea，缺席即
    # 降級為 None/QLineEdit（winrate_bar=None、workers 選項退回
    # 文字輸入），後面各檔重裝 stub 也救不回已綁定的模組。
    for name in ("QWidget", "QTabWidget", "QVBoxLayout", "QHBoxLayout",
                 "QLabel", "QLineEdit", "QTextEdit", "QPushButton",
                 "QTableWidget", "QFrame", "QHeaderView", "QProgressBar",
                 "QComboBox", "QCheckBox", "QScrollArea"):
        if not hasattr(widgets, name):
            setattr(widgets, name, type(name, (_FakeWidget,), {}))
    if not hasattr(widgets, "QTableWidgetItem"):
        widgets.QTableWidgetItem = _FakeTableItem
    if not hasattr(widgets, "QFileDialog"):
        widgets.QFileDialog = _FakeFileDialog
    if not hasattr(widgets, "QApplication"):
        widgets.QApplication = _FakeApplication
    if not hasattr(core, "QTimer"):
        core.QTimer = type("QTimer", (_FakeWidget,), {})
    if not hasattr(core, "Qt"):
        core.Qt = types.SimpleNamespace()
    if not hasattr(gui, "QFont"):
        gui.QFont = type("QFont", (_FakeWidget,), {})
    if getattr(pyqt6, "QtCore", None) is None:
        pyqt6.QtCore = core
    if getattr(pyqt6, "QtGui", None) is None:
        pyqt6.QtGui = gui
    if getattr(pyqt6, "QtWidgets", None) is None:
        pyqt6.QtWidgets = widgets


_install_qt_stubs()
import control_panel as cp  # noqa: E402


def _write(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mode = "wb" if isinstance(content, bytes) else "w"
    with open(path, mode, encoding=None if mode == "wb" else "utf-8") as f:
        f.write(content)


DECK_TEXT = "\n".join(f"卡{i} x3" for i in range(13)) + "\n卡13 x1\n"  # 40


class BackendTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()
        sys.modules.pop("evolution", None)

    def test_count_deck_text_cards(self):
        self.assertEqual(cp.count_deck_text_cards(DECK_TEXT), 40)
        self.assertEqual(cp.count_deck_text_cards(
            "# 註解\n3x 甲\n乙 ×2\n丙 1張\n丁\n"), 7)
        self.assertEqual(cp.count_deck_text_cards(""), 0)

    def test_list_training_database(self):
        _write(os.path.join(self.base, "meta_decks",
                            "01_combo_forestcraft.txt"), DECK_TEXT)
        _write(os.path.join(self.base, "meta_decks",
                            "02_clue_swordcraft.txt"), DECK_TEXT)
        _write(os.path.join(self.base, "meta_decks", "variants",
                            "combo_forestcraft", "v1.txt"), DECK_TEXT)
        _write(os.path.join(self.base, "meta_decks", "variants",
                            "combo_forestcraft", "v2.txt"), DECK_TEXT)
        _write(os.path.join(self.base, "data", "decks", "mine.json"),
               json.dumps({"name": "我的皇家",
                           "deck_ids": ["1"] * 40}))
        _write(os.path.join(self.base, "data", "decks", "broken.json"),
               "{not json")
        _write(os.path.join(self.base, "data", "training_decks",
                            "pool1.txt"), DECK_TEXT)
        db = cp.list_training_database(self.base)
        self.assertEqual(db["summary"], {
            "meta_count": 2, "variant_count": 2, "user_count": 2,
            "training_count": 1, "total": 7})
        combo = [e for e in db["meta"]
                 if e["archetype"] == "combo_forestcraft"][0]
        self.assertEqual(combo["variant_count"], 2)
        self.assertEqual(combo["count"], 40)
        mine = [e for e in db["user_decks"]
                if e["name"] == "我的皇家"][0]
        self.assertEqual(mine["count"], 40)
        broken = [e for e in db["user_decks"]
                  if e["name"] == "broken"][0]
        self.assertIsNone(broken["count"])
        self.assertTrue(broken["error"])

    def test_list_training_database_empty(self):
        db = cp.list_training_database(self.base)
        self.assertEqual(db["summary"]["total"], 0)

    def test_real_meta_decks_14_and_28_variants(self):
        db = cp.list_training_database(SRC)
        self.assertEqual(db["summary"]["meta_count"], 14)
        self.assertEqual(db["summary"]["variant_count"], 28)

    def test_training_status_missing_files(self):
        status = cp.training_status(self.base)
        self.assertFalse(status["weights"]["exists"])
        self.assertFalse(status["calibration"]["exists"])
        self.assertEqual(status["match_log"]["total"], 0)
        self.assertIsNone(status["match_log"]["winrate"])
        self.assertIsNone(status["train_eval"]["latest"])
        text = cp.format_training_status(status)
        self.assertIn("尚不存在", text)
        self.assertIn("尚無", text)

    def test_training_status_full(self):
        weights = b"fake-weights" * 100
        _write(os.path.join(self.base, "data",
                            "sv_eval_model_v2.pt"), weights)
        _write(os.path.join(self.base, "data", "calibration.json"),
               json.dumps({
                   "method": "platt", "n_samples": 500,
                   "brier_before": 0.25, "brier_after": 0.20,
                   "fitted_at": "2026-12-12T20:00:00+0800",
                   "weights_sha256": hashlib.sha256(weights).hexdigest(),
               }))
        _write(os.path.join(self.base, "data", "match_log.jsonl"),
               "\n".join([
                   json.dumps({"result": "win"}),
                   json.dumps({"result": "win"}),
                   json.dumps({"result": "lose"}),
                   json.dumps({"result": "unknown"}),
                   "{broken",
               ]))
        _write(os.path.join(self.base, "data", "train_eval.jsonl"),
               json.dumps({"time": "t1", "winrate": 0.5}) + "\n"
               + json.dumps({"time": "t2", "winrate": 0.55}) + "\n")
        status = cp.training_status(self.base)
        self.assertTrue(status["weights"]["exists"])
        self.assertEqual(status["weights"]["size_bytes"], len(weights))
        self.assertTrue(status["weights"]["mtime_str"])
        self.assertEqual(status["calibration"]["method"], "platt")
        self.assertTrue(status["calibration"]["weights_match"])
        self.assertEqual(status["match_log"]["total"], 4)
        self.assertAlmostEqual(status["match_log"]["winrate"], 2 / 3,
                               places=3)
        self.assertEqual(status["match_log"]["bad_lines"], 1)
        self.assertEqual(status["train_eval"]["records"], 2)
        self.assertEqual(status["train_eval"]["latest"]["time"], "t2")
        self.assertIn("權重綁定相符", cp.format_training_status(status))

    def test_training_status_stale_calibration_warns(self):
        _write(os.path.join(self.base, "data",
                            "sv_eval_model_v2.pt"), b"new")
        _write(os.path.join(self.base, "data", "calibration.json"),
               json.dumps({"method": "platt", "n_samples": 500,
                           "weights_sha256": "0" * 64}))
        status = cp.training_status(self.base)
        self.assertFalse(status["calibration"]["weights_match"])
        self.assertIn("校準已失效", cp.format_training_status(status))

    def test_add_training_deck_unverified(self):
        result = cp.add_training_deck(DECK_TEXT, name="測試/牌組",
                                      base_dir=self.base)
        self.assertTrue(result["ok"])
        self.assertEqual(result["name"], "測試_牌組")
        self.assertEqual(result["count"], 40)
        self.assertTrue(os.path.exists(result["path"]))
        self.assertIn("未驗證卡名", " ".join(result["warnings"]))
        again = cp.add_training_deck(DECK_TEXT, name="測試/牌組",
                                     base_dir=self.base)
        self.assertIn("覆寫", " ".join(again["warnings"]))
        db = cp.list_training_database(self.base)
        self.assertEqual(db["summary"]["training_count"], 1)

    def test_add_training_deck_empty_and_validated(self):
        self.assertFalse(cp.add_training_deck(
            "  ", base_dir=self.base)["ok"])
        fake_tracker = types.ModuleType("module_3_belief_tracker")
        fake_tracker.parse_deck_text = lambda text, cards, \
            alias_index=None: {"ok": False, "name": None, "count": 3,
                               "unknown": ["謎之卡"], "warnings": [],
                               "error": "未知卡名"}
        old = sys.modules.get("module_3_belief_tracker")
        sys.modules["module_3_belief_tracker"] = fake_tracker
        try:
            result = cp.add_training_deck(
                DECK_TEXT, name="bad", base_dir=self.base,
                cards={"1": {}})
        finally:
            if old is None:
                sys.modules.pop("module_3_belief_tracker", None)
            else:
                sys.modules["module_3_belief_tracker"] = old
        self.assertFalse(result["ok"])
        self.assertEqual(result["unknown"], ["謎之卡"])
        self.assertFalse(os.path.exists(os.path.join(
            self.base, "data", "training_decks", "bad.txt")))

    def test_import_active_deck_with_fake_manager(self):
        class FakeManager:
            def import_deck_text(self, text, name=None):
                return {"ok": True, "name": name or "auto",
                        "count": 40, "warnings": ["w"], "unknown": [],
                        "error": None}
        result = cp.import_active_deck(DECK_TEXT, name="證據皇家",
                                       manager=FakeManager())
        self.assertTrue(result["ok"])
        self.assertEqual(result["name"], "證據皇家")
        self.assertIn("已設為使用中", cp.format_import_result(result))

        class BoomManager:
            def import_deck_text(self, text, name=None):
                raise RuntimeError("boom")
        result = cp.import_active_deck(DECK_TEXT, manager=BoomManager())
        self.assertFalse(result["ok"])
        self.assertIn("boom", result["error"])
        self.assertFalse(cp.import_active_deck(
            "", manager=FakeManager())["ok"])

    def test_evolution_not_ready_does_not_crash(self):
        sys.modules["evolution"] = None  # import 必失敗，模擬未就緒
        outcome = cp.evaluate_deck_vs_meta(deck_text=DECK_TEXT,
                                           base_dir=self.base)
        self.assertFalse(outcome["ok"])
        self.assertFalse(outcome["ready"])
        self.assertIn("未就緒", cp.format_evaluation_result(outcome))
        outcome = cp.start_evolution(base_dir=self.base)
        self.assertFalse(outcome["ready"])
        self.assertIn("未就緒", outcome["message"])

    def test_evolution_ready_calls_backend(self):
        fake = types.ModuleType("evolution")
        seen = {}

        def evaluate_deck_vs_meta(deck_path=None, name=None):
            seen["eval"] = (deck_path, name)
            return {"winrate": 0.52, "games": 130}

        def run_evolution(log_callback=None, base_dir=None):
            seen["evo_base"] = base_dir
            log_callback("第 1 代完成")
            return {"generations": 1}

        fake.evaluate_deck_vs_meta = evaluate_deck_vs_meta
        fake.run_evolution = run_evolution
        sys.modules["evolution"] = fake
        outcome = cp.evaluate_deck_vs_meta(
            deck_path="/tmp/x.txt", deck_text=DECK_TEXT, name="pool1",
            base_dir=self.base)
        self.assertTrue(outcome["ok"])
        self.assertEqual(seen["eval"], ("/tmp/x.txt", "pool1"))
        self.assertIn("52.0%", cp.format_evaluation_result(outcome))
        logs = []
        outcome = cp.start_evolution(log_callback=logs.append,
                                     base_dir=self.base)
        self.assertTrue(outcome["ok"])
        self.assertEqual(logs, ["第 1 代完成"])
        self.assertEqual(seen["evo_base"], os.path.abspath(self.base))


    def test_evolution_real_signature_deck_ids_db(self):
        # 子任務 B 實際介面：evaluate_deck_vs_meta(deck_ids, db, ...)
        fake = types.ModuleType("evolution")
        seen = {}

        def evaluate_deck_vs_meta(deck_ids, db, games=52):
            seen["deck_ids"] = deck_ids
            seen["games"] = games
            return {"winrate": 0.6, "games": games, "wins": 31,
                    "losses": 21, "draws": 0, "repaired": False,
                    "per_archetype": {"combo": {
                        "name": "Combo 精靈", "winrate": 0.5,
                        "games": 4}},
                    "warnings": []}
        fake.evaluate_deck_vs_meta = evaluate_deck_vs_meta
        sys.modules["evolution"] = fake
        fake_tracker = types.ModuleType("module_3_belief_tracker")
        fake_tracker.parse_deck_text = lambda text, cards, \
            alias_index=None: {"ok": True, "deck_ids": ["1"] * 40,
                               "count": 40, "unknown": [],
                               "warnings": [], "error": None}
        old = sys.modules.get("module_3_belief_tracker")
        sys.modules["module_3_belief_tracker"] = fake_tracker
        try:
            db = types.SimpleNamespace(cards={"1": {}})
            outcome = cp.evaluate_deck_vs_meta(
                deck_text=DECK_TEXT, db=db, base_dir=self.base)
        finally:
            if old is None:
                sys.modules.pop("module_3_belief_tracker", None)
            else:
                sys.modules["module_3_belief_tracker"] = old
        self.assertTrue(outcome["ok"])
        self.assertEqual(seen["deck_ids"], ["1"] * 40)
        text = cp.format_evaluation_result(outcome)
        self.assertIn("60.0%", text)
        self.assertIn("Combo 精靈", text)


class UiConstructionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = self.tmp.name
        _write(os.path.join(self.base, "meta_decks",
                            "01_combo_forestcraft.txt"), DECK_TEXT)

        class FakeManager:
            db = types.SimpleNamespace(cards={})

            def import_deck_text(self, text, name=None):
                return {"ok": True, "name": name or "auto",
                        "count": 40, "warnings": [], "unknown": [],
                        "error": None}
        self.panel = cp.ControlPanel(base_dir=self.base,
                                     deck_manager=FakeManager())

    def tearDown(self):
        self.tmp.cleanup()
        sys.modules.pop("evolution", None)

    def test_five_tabs_traditional_chinese(self):
        labels = [label for _, label in self.panel.tabs.tabs_added]
        # Step49C 流程重整：匯入 → 針對性訓練 → 變體演進 → 資料庫 → 進度
        self.assertEqual(labels, ["1 匯入牌組", "2 針對性訓練",
                                  "3 變體演進", "4 訓練資料庫",
                                  "5 訓練進度與準確度", "6 天梯沙盒", "7 打牌助手"])
        self.assertIn("主流 1 套",
                      self.panel.database_summary_label.text())
        self.assertIn("尚不存在", self.panel.status_box.toPlainText())

    def test_import_handler_official_only(self):
        # Step48/56：UI 只保留分享連結/QR 入口（無文字/4 碼代碼）
        for attr in ("import_text_edit", "import_file_btn", "import_btn",
                     "training_text_edit", "training_file_btn",
                     "deck_code_edit", "deck_code_btn",
                     "training_code_edit", "training_code_btn"):
            self.assertNotIn(attr, vars(self.panel), attr)
        for attr in ("share_link_btn", "qr_image_btn",
                     "training_share_link_btn", "training_qr_btn"):
            self.assertTrue(hasattr(self.panel, attr), attr)

    def test_training_add_and_evaluate_not_ready(self):
        sys.modules["evolution"] = None
        # 後端文字解析保留供內部使用（UI 不暴露）
        result = cp.add_training_deck(DECK_TEXT, name="pool1",
                                      base_dir=self.base)
        self.assertTrue(result["ok"])
        self.panel._last_training_deck = {
            "name": result["name"], "path": result["path"],
            "text": DECK_TEXT}
        self.panel._on_evaluate()
        self.panel._evaluate_thread.join(timeout=5)
        self.panel._poll_queue()
        self.assertIn("未就緒",
                      self.panel.training_result_box.toPlainText())
        self.assertTrue(self.panel.training_eval_btn.enabled)

    def test_evolution_background_and_log(self):
        fake = types.ModuleType("evolution")
        fake.run_evolution = lambda log_callback=None, base_dir=None: (
            log_callback("演進中…"), {"done": True})[1]
        sys.modules["evolution"] = fake
        self.panel._on_start_evolution()
        self.panel._evolution_thread.join(timeout=5)
        self.panel._poll_queue()
        log = self.panel.evolution_log_box.toPlainText()
        self.assertIn("演進中", log)
        self.assertIn("自我演進完成", log)
        self.assertTrue(self.panel.evolution_btn.enabled)

    def test_evolution_not_ready_shows_message(self):
        sys.modules["evolution"] = None
        self.panel._on_start_evolution()
        self.panel._evolution_thread.join(timeout=5)
        self.panel._poll_queue()
        self.assertIn("未就緒",
                      self.panel.evolution_log_box.toPlainText())


class StartUiBatTest(unittest.TestCase):
    def test_pure_ascii_and_mode_ui(self):
        path = os.path.join(SRC, "start_ui.bat")
        with open(path, "rb") as f:
            raw = f.read()
        raw.decode("ascii")  # 非 ASCII 會拋錯（bat 編碼教訓）
        text = raw.decode("ascii")
        self.assertIn("chcp 65001", text)
        self.assertIn('cd /d "%~dp0"', text)
        self.assertIn("python main.py --mode ui", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
