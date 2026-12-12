"""Step45 測試：UI 淺色 iOS 風主題（圓角/膠囊分頁/字體放大/列高）。

沿用 test_step44 的 PyQt6 stub 模式；QSS 為純字串直接斷言，
另驗證面板套用淺色主題與表格列高設定（stub 記錄呼叫）。
執行：python3 tests/test_step45.py（在 step45/ 目錄下）
"""
import os
import re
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


class _FakeHeader:
    def __init__(self):
        self.default_section_size = None

    def setDefaultSectionSize(self, size):
        self.default_section_size = size

    def setStretchLastSection(self, _v):
        pass

    def setSectionResizeMode(self, *_a):
        pass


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

    def verticalHeader(self):
        return self._vheader

    def horizontalHeader(self):
        return self._hheader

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


def _install_qt_stubs():
    widgets = types.ModuleType("PyQt6.QtWidgets")
    names = ["QWidget", "QTabWidget", "QVBoxLayout", "QHBoxLayout",
             "QLabel", "QLineEdit", "QTextEdit", "QPushButton",
             "QTableWidget", "QFrame", "QHeaderView", "QProgressBar"]
    for name in names:
        setattr(widgets, name, type(name, (_FakeWidget,), {}))
    widgets.QTableWidgetItem = _FakeTableItem
    widgets.QFileDialog = _FakeFileDialog
    widgets.QApplication = _FakeApplication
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


_install_qt_stubs()
import control_panel as cp  # noqa: E402


def _rule(qss, selector):
    m = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", qss)
    return m.group(1) if m else ""


class LightThemeTest(unittest.TestCase):
    def test_light_palette_and_ios_blue(self):
        qss = cp.LIGHT_THEME_QSS
        for token in ("#f2f2f7", "#ffffff", "#007aff", "#1c1c1e",
                      "#e5e5ea"):
            self.assertIn(token, qss)
        # 深色主題舊色票不再出現
        for token in ("#1e2128", "#171a20", "#262b34"):
            self.assertNotIn(token, qss)

    def test_base_font_enlarged(self):
        self.assertEqual(cp.BASE_FONT_SIZE, 15)
        self.assertIn("font-size:15px", _rule(cp.LIGHT_THEME_QSS,
                                               "QWidget"))
        self.assertIn("font-size:24px",
                      _rule(cp.LIGHT_THEME_QSS, "QLabel#titleLabel"))
        self.assertIn("font-size:14px",
                      _rule(cp.LIGHT_THEME_QSS, "QTextEdit#logBox"))

    def test_rounded_buttons_and_inputs(self):
        for selector in ("QPushButton", "QLineEdit, QTextEdit",
                         "QTableWidget"):
            self.assertIn("border-radius:12px",
                          _rule(cp.LIGHT_THEME_QSS, selector), selector)
        self.assertIn("border-radius:16px",
                      _rule(cp.LIGHT_THEME_QSS, "QFrame#headerFrame"))
        self.assertIn("background:#007aff",
                      _rule(cp.LIGHT_THEME_QSS,
                            "QPushButton#primaryButton"))

    def test_pill_tabs(self):
        tab = _rule(cp.LIGHT_THEME_QSS, "QTabBar::tab")
        self.assertIn("border-radius:12px", tab)
        self.assertIn("border:none", tab)
        selected = _rule(cp.LIGHT_THEME_QSS, "QTabBar::tab:selected")
        self.assertIn("background:#007aff", selected)
        self.assertIn("color:#ffffff", selected)

    def test_aliases_point_to_light(self):
        self.assertIs(cp.THEME_QSS, cp.LIGHT_THEME_QSS)
        self.assertIs(cp.DARK_THEME_QSS, cp.LIGHT_THEME_QSS)

    def test_window_and_table_constants(self):
        self.assertEqual(cp.WINDOW_SIZE, (1180, 820))
        self.assertEqual(cp.WINDOW_MIN_SIZE, (960, 640))
        self.assertEqual(cp.TABLE_ROW_HEIGHT, 38)
        self.assertEqual(len(cp.TABLE_COLUMN_WIDTHS), 5)


class UiConstructionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_panel_applies_light_theme(self):
        panel = cp.ControlPanel(base_dir=self.tmp.name)
        self.assertEqual(panel.style_sheet, cp.LIGHT_THEME_QSS)
        self.assertEqual(len(panel.tabs.tabs_added), 6)  # Step59 新增天梯沙盒分頁

    def test_table_row_height_applied(self):
        panel = cp.ControlPanel(base_dir=self.tmp.name)
        header = panel.database_table.verticalHeader()
        self.assertEqual(header.default_section_size,
                         cp.TABLE_ROW_HEIGHT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
