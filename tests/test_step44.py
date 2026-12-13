"""Step44/45 測試：UI 優化（淺色主題/狀態摘要/進度條/表格/空狀態）。

沿用 test_step43a 的 PyQt6 stub 模式（缺 QProgressBar 等進階元件，
驗證降級不 crash）；另以擴充 stub 驗證進度條建立。
執行：python3 tests/test_step44.py（在 step45/ 目錄下）
"""
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)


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
        self.object_name = ""
        self.style_sheet = ""
        self.visible = True
        self.value = None
        self.sorting = None
        self.column_widths = {}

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

    def __getattr__(self, name):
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


def _install_qt_stubs(with_extras=True):
    # 只補缺口、不覆寫：共用 stub（test_step1 完整版）已存在時
    # setdefault 原樣保留，缺屬性才補；絕不以直接指派
    # sys.modules[name] = mod 取代模組——舊寫法無條件執行，
    # 會在全 discover 中段蓋掉完整 stub（QtCore 只剩 QTimer/Qt，
    # 無 QRect），後面再有人 import module_6_overlay 即失敗。
    # 名稱集合與 with_extras 分支維持原樣，不新增名稱，以免
    # 改變 control_panel 的降級探測行為。
    pyqt6 = sys.modules.setdefault("PyQt6", types.ModuleType("PyQt6"))
    core = sys.modules.setdefault("PyQt6.QtCore",
                                  types.ModuleType("PyQt6.QtCore"))
    gui = sys.modules.setdefault("PyQt6.QtGui",
                                 types.ModuleType("PyQt6.QtGui"))
    widgets = sys.modules.setdefault("PyQt6.QtWidgets",
                                     types.ModuleType("PyQt6.QtWidgets"))
    names = ["QWidget", "QTabWidget", "QVBoxLayout", "QHBoxLayout",
             "QLabel", "QLineEdit", "QTextEdit", "QPushButton",
             "QTableWidget"]
    if with_extras:
        names += ["QFrame", "QHeaderView", "QProgressBar"]
    for name in names:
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
    if with_extras:
        if not hasattr(core, "Qt"):
            core.Qt = types.SimpleNamespace()
    if with_extras:
        if not hasattr(gui, "QFont"):
            gui.QFont = type("QFont", (_FakeWidget,), {})
    if getattr(pyqt6, "QtCore", None) is None:
        pyqt6.QtCore = core
    if getattr(pyqt6, "QtGui", None) is None:
        pyqt6.QtGui = gui
    if getattr(pyqt6, "QtWidgets", None) is None:
        pyqt6.QtWidgets = widgets


_install_qt_stubs(with_extras=True)
import control_panel as cp  # noqa: E402


class ThemeAndSummaryTest(unittest.TestCase):
    def test_light_theme_qss_covers_widgets(self):
        qss = cp.LIGHT_THEME_QSS
        for token in ("QWidget", "QTabBar::tab:selected",
                      "QPushButton#primaryButton", "QTableWidget",
                      "QProgressBar::chunk", "QTextEdit#logBox",
                      "QLabel#titleLabel", "#f2f2f7", "#007aff"):
            self.assertIn(token, qss)
        self.assertEqual(cp.DARK_THEME_QSS, qss)  # 相容別名

    def test_window_and_table_constants(self):
        self.assertEqual(cp.WINDOW_SIZE, (1180, 820))
        self.assertEqual(cp.WINDOW_MIN_SIZE, (960, 640))
        self.assertEqual(len(cp.TABLE_COLUMN_WIDTHS), 5)

    def test_format_status_summary_full(self):
        status = {
            "weights": {"exists": True, "size_bytes": 5 * 1024 * 1024},
            "calibration": {"exists": True, "method": "platt",
                            "error": None, "weights_match": True},
        }
        text = cp.format_status_summary(
            status, {"meta_count": 13, "variant_count": 28,
                     "training_count": 2}, "證據連携皇家")
        self.assertIn("使用中牌組：證據連携皇家", text)
        self.assertIn("權重 5.0 MB", text)
        self.assertIn("校準 platt", text)
        self.assertIn("主流 13 套", text)
        self.assertIn("變體 28 份", text)

    def test_format_status_summary_empty_states(self):
        text = cp.format_status_summary({}, None, None)
        self.assertIn("未載入", text)
        self.assertIn("權重 尚不存在", text)
        self.assertIn("校準 未建立", text)
        stale = cp.format_status_summary(
            {"weights": {"exists": False},
             "calibration": {"exists": True, "error": None,
                             "weights_match": False}}, None, "x")
        self.assertIn("已失效", stale)


class UiConstructionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _panel(self):
        return cp.ControlPanel(base_dir=self.tmp.name)

    def test_panel_applies_theme_and_summary(self):
        panel = self._panel()
        self.assertEqual(panel.style_sheet, cp.LIGHT_THEME_QSS)
        self.assertIn("使用中牌組", panel.summary_label.text())
        self.assertIn("主流 0 套", panel.summary_label.text())
        self.assertEqual(len(panel.tabs.tabs_added), 7)  # Step80 新增打牌助手分頁

    def test_primary_buttons_and_progress_bars(self):
        panel = self._panel()
        for btn in (panel.share_link_btn, panel.qr_image_btn,
                    panel.training_share_link_btn, panel.training_qr_btn,
                    panel.training_eval_btn, panel.targeted_btn,
                    panel.variant_evolution_btn):  # Step49C 主按鈕
            self.assertEqual(btn.object_name, "primaryButton")
        self.assertIsNotNone(panel.training_progress)
        self.assertIsNotNone(panel.evolution_progress)
        self.assertFalse(panel.training_progress.visible)
        panel._set_progress(panel.training_progress, True)
        self.assertTrue(panel.training_progress.visible)
        panel._set_progress(panel.training_progress, False)
        self.assertFalse(panel.training_progress.visible)
        panel._set_progress(None, True)  # 降級不 crash

    def test_table_sorting_widths_and_empty_state(self):
        panel = self._panel()
        table = panel.database_table
        self.assertTrue(table.sorting)
        self.assertEqual(table.column_widths[0],
                         cp.TABLE_COLUMN_WIDTHS[0])
        # 空資料庫顯示空狀態提示列
        self.assertIn("尚無牌組資料", table.items[(0, 1)].text())

    def test_winrate_bar_empty_and_filled(self):
        panel = self._panel()
        self.assertIn("尚無已判定", panel.winrate_label.text())
        self.assertEqual(panel.winrate_bar.value, 0)
        data = os.path.join(self.tmp.name, "data")
        os.makedirs(data, exist_ok=True)
        with open(os.path.join(data, "match_log.jsonl"), "w",
                  encoding="utf-8") as f:
            f.write('{"result": "win"}\n{"result": "win"}\n'
                    '{"result": "lose"}\n{"result": "win"}\n')
        panel.refresh_status()
        self.assertIn("75.0%", panel.winrate_label.text())
        self.assertEqual(panel.winrate_bar.value, 75)

    def test_result_boxes_are_log_style(self):
        panel = self._panel()
        for box in (panel.import_result_box, panel.training_result_box,
                    panel.status_box, panel.evolution_log_box):
            self.assertEqual(box.object_name, "logBox")


if __name__ == "__main__":
    unittest.main(verbosity=2)
