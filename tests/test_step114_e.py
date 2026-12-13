"""Step114 E 線測試：P2 小修補批次——診斷與報告 UI 入口（P2-3/4/5/6）、
桌面捷徑補 start_ui／setup_all（P2-7）、護符／紋章 QSS（P2-8）、
format_sandbox_summary elapsed_hours 防護（P2-9）。
P2-1／P2-2 明確不做（需 IPC）。

Qt stub，寫法同 test_step108_b2；注意 Step 110 教訓：假 widget 的
__getattr__ 對底線開頭名稱必須 raise AttributeError，不可回 no-op
lambda，否則 getattr(obj, "_xxx", 預設值) 會拿到 lambda 而非預設值。
執行：python3 tests/test_step114_e.py（在 step114_E/ 目錄下）
"""
import json
import os
import re
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)


class FakeManager:
    def __init__(self, cards=None):
        self.db = types.SimpleNamespace(cards=cards or {})
        self.active_deck_name = ""


class _FakeSignal:
    def __init__(self):
        self.handlers = []

    def connect(self, fn):
        self.handlers.append(fn)

    def emit(self, *args, **kwargs):
        for fn in list(self.handlers):
            fn(*args, **kwargs)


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
        # Step 110 修正：底線開頭 raise AttributeError（getattr
        # 取預設值才正確）；公開 Qt 方法才回 no-op。
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: None


class _FakePyQtSignal:
    """pyqtSignal 最小替身：接受簽名參數、可 connect/emit。"""

    def __init__(self, *args, **kwargs):
        self.handlers = []

    def connect(self, fn):
        self.handlers.append(fn)

    def emit(self, *args, **kwargs):
        for fn in list(self.handlers):
            fn(*args, **kwargs)


def _install_qt_stubs():
    if "control_panel" in sys.modules:
        return sys.modules["control_panel"]
    # 只補缺口、不覆寫（Step 109 教訓：絕不以直接指派
    # sys.modules[name] = mod 取代共用 stub）。
    pyqt6 = sys.modules.setdefault("PyQt6", types.ModuleType("PyQt6"))
    core = sys.modules.setdefault("PyQt6.QtCore",
                                  types.ModuleType("PyQt6.QtCore"))
    gui = sys.modules.setdefault("PyQt6.QtGui",
                                 types.ModuleType("PyQt6.QtGui"))
    widgets = sys.modules.setdefault("PyQt6.QtWidgets",
                                     types.ModuleType("PyQt6.QtWidgets"))
    for name in ("QWidget", "QTabWidget", "QVBoxLayout", "QHBoxLayout",
                 "QLabel", "QLineEdit", "QTextEdit", "QPushButton",
                 "QTableWidget", "QFrame", "QHeaderView", "QProgressBar",
                 "QComboBox", "QCheckBox", "QScrollArea", "QFileDialog"):
        if not hasattr(widgets, name):
            setattr(widgets, name, type(name, (_FakeWidget,), {}))
    if not hasattr(widgets, "QTableWidgetItem"):
        widgets.QTableWidgetItem = type(
            "QTableWidgetItem", (_FakeWidget,), {})
    if not hasattr(widgets, "QApplication"):
        widgets.QApplication = type("QApplication", (_FakeWidget,), {
            "instance": classmethod(lambda cls: None)})
    elif not hasattr(widgets.QApplication, "instance"):
        widgets.QApplication.instance = classmethod(lambda cls: None)
    if not hasattr(core, "QTimer"):
        core.QTimer = type("QTimer", (_FakeWidget,), {})
    if not hasattr(core, "Qt"):
        core.Qt = types.SimpleNamespace()
    for name in ("QRect", "QRectF", "QObject"):
        if not hasattr(core, name):
            setattr(core, name, type(name, (_FakeWidget,), {}))
    if not hasattr(core, "pyqtSignal"):
        core.pyqtSignal = _FakePyQtSignal
    for name in ("QFont", "QColor", "QPainter", "QPen"):
        if not hasattr(gui, name):
            setattr(gui, name, type(name, (_FakeWidget,), {}))
    if getattr(pyqt6, "QtCore", None) is None:
        pyqt6.QtCore = core
    if getattr(pyqt6, "QtGui", None) is None:
        pyqt6.QtGui = gui
    if getattr(pyqt6, "QtWidgets", None) is None:
        pyqt6.QtWidgets = widgets
    import control_panel
    return control_panel


cp = _install_qt_stubs()

import ladder_sandbox as ls  # noqa: E402（stdlib only，可直接 import）


class _AliveThread:
    def is_alive(self):
        return True


class Step114ETest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.panel = cp.ControlPanel(base_dir=self.tmp.name,
                                     deck_manager=FakeManager(),
                                     auto_check_update=False)

    def tearDown(self):
        self.tmp.cleanup()

    def _write_data(self, name, text):
        data_dir = os.path.join(self.tmp.name, "data")
        os.makedirs(data_dir, exist_ok=True)
        path = os.path.join(data_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def _write_jsonl(self, name, records):
        data_dir = os.path.join(self.tmp.name, "data")
        os.makedirs(data_dir, exist_ok=True)
        with open(os.path.join(data_dir, name), "w",
                  encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # -- P2-6 牌效稽核報告檢視（純函式） ---------------------------
    def test_audit_reports_both_missing(self):
        text = cp.format_audit_reports_text(self.tmp.name)
        self.assertIn("尚無稽核報告", text)
        self.assertIn("needs_llm_report.txt", text)
        self.assertIn("effects_audit_report.txt", text)

    def test_audit_reports_one_missing_one_present(self):
        self._write_data("needs_llm_report.txt",
                         "needs_llm：0 張\n（測試內容）")
        text = cp.format_audit_reports_text(self.tmp.name)
        self.assertIn("needs_llm：0 張", text)
        self.assertIn("尚無報告檔：effects_audit_report.txt", text)
        self.assertNotIn("皆不存在", text)

    def test_audit_reports_both_present(self):
        self._write_data("needs_llm_report.txt", "needs_llm：0 張")
        self._write_data("effects_audit_report.txt", "覆蓋率 100%")
        text = cp.format_audit_reports_text(self.tmp.name)
        self.assertIn("未解析牌效清單", text)
        self.assertIn("needs_llm：0 張", text)
        self.assertIn("牌效稽核覆蓋報告", text)
        self.assertIn("覆蓋率 100%", text)

    def test_audit_reports_unreadable_file_shows_error(self):
        # 以目錄佔住檔名：open() 拋 IsADirectoryError（OSError 子類），
        # 應顯示讀取失敗、不拋例外、不影響另一檔。
        os.makedirs(os.path.join(self.tmp.name, "data",
                                 "needs_llm_report.txt"))
        self._write_data("effects_audit_report.txt", "覆蓋率 100%")
        text = cp.format_audit_reports_text(self.tmp.name)
        self.assertIn("讀取失敗", text)
        self.assertIn("覆蓋率 100%", text)

    # -- P2-4 實戰勝率報告（純函式） -------------------------------
    def test_match_report_text_no_records(self):
        text = cp.run_match_report_text(self.tmp.name)
        self.assertIn("尚無對局紀錄", text)

    def test_match_report_text_with_records(self):
        self._write_jsonl("match_log.jsonl",
                          [{"result": "win"}, {"result": "win"},
                           {"result": "lose"}])
        text = cp.run_match_report_text(self.tmp.name)
        self.assertIn("共 3 局", text)
        self.assertIn("勝 2 / 敗 1", text)
        self.assertIn("66.7%", text)

    # -- P2-5 主流構築檢查（純函式，讀本複製的 meta_decks） --------
    def test_check_meta_text_runs_locally(self):
        text = cp.run_check_meta_text()
        self.assertIsInstance(text, str)
        self.assertIn("主流構築更新檢查", text)
        self.assertIn("彙總", text)

    # -- P2-3 感知診斷（失敗路徑，不碰相機） -----------------------
    def test_diag_capture_import_failure_returns_text(self):
        fake = types.ModuleType("module_1_database")

        class _Boom:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("boom")

        fake.CardDatabase = _Boom
        old = sys.modules.get("module_1_database")
        sys.modules["module_1_database"] = fake
        try:
            text = cp.run_diag_capture()
        finally:
            if old is None:
                sys.modules.pop("module_1_database", None)
            else:
                sys.modules["module_1_database"] = old
        self.assertIn("[感知診斷] 執行失敗", text)
        self.assertIn("boom", text)

    # -- live 分頁「診斷與報告」UI 接線 -----------------------------
    def test_live_tab_has_diag_report_widgets(self):
        for attr in ("live_diag_btn", "live_match_report_btn",
                     "live_check_meta_btn", "live_audit_btn",
                     "live_diag_box"):
            self.assertTrue(hasattr(self.panel, attr), attr)
        self.assertEqual(self.panel.live_diag_btn.text(), "感知診斷")
        self.assertEqual(self.panel.live_match_report_btn.text(),
                         "實戰勝率報告")
        self.assertEqual(self.panel.live_check_meta_btn.text(),
                         "主流構築檢查")
        self.assertEqual(self.panel.live_audit_btn.text(), "牌效稽核報告")

    def test_diag_handler_shows_result_and_reenables(self):
        orig = cp.run_diag_capture
        cp.run_diag_capture = lambda: "[感知診斷] 測試輸出"
        try:
            self.panel._on_live_diag()
            self.assertFalse(self.panel.live_diag_btn.enabled)
            self.panel._diag_thread.join(timeout=5)
            self.panel._poll_queue()
        finally:
            cp.run_diag_capture = orig
        self.assertIn("[感知診斷] 測試輸出",
                      self.panel.live_diag_box.toPlainText())
        self.assertTrue(self.panel.live_diag_btn.enabled)

    def test_match_report_handler_shows_result_and_reenables(self):
        orig = cp.run_match_report_text
        cp.run_match_report_text = lambda base_dir=None: (
            "[MatchReport] 測試輸出")
        try:
            self.panel._on_live_match_report()
            self.assertFalse(self.panel.live_match_report_btn.enabled)
            self.panel._match_report_thread.join(timeout=5)
            self.panel._poll_queue()
        finally:
            cp.run_match_report_text = orig
        self.assertIn("[MatchReport] 測試輸出",
                      self.panel.live_diag_box.toPlainText())
        self.assertTrue(self.panel.live_match_report_btn.enabled)

    def test_check_meta_handler_shows_result_and_reenables(self):
        orig = cp.run_check_meta_text
        cp.run_check_meta_text = lambda: "[CheckMeta] 測試輸出"
        try:
            self.panel._on_live_check_meta()
            self.assertFalse(self.panel.live_check_meta_btn.enabled)
            self.panel._check_meta_thread.join(timeout=5)
            self.panel._poll_queue()
        finally:
            cp.run_check_meta_text = orig
        self.assertIn("[CheckMeta] 測試輸出",
                      self.panel.live_diag_box.toPlainText())
        self.assertTrue(self.panel.live_check_meta_btn.enabled)

    def test_diag_handler_busy_shows_progress(self):
        self.panel._diag_thread = _AliveThread()
        self.panel._on_live_diag()
        self.assertIn("進行中",
                      self.panel.live_diag_box.toPlainText())
        # 執行緒仍在跑時不另起新執行緒
        self.assertIsInstance(self.panel._diag_thread, _AliveThread)

    def test_audit_button_click_reads_files(self):
        self._write_data("needs_llm_report.txt", "needs_llm：0 張")
        self._write_data("effects_audit_report.txt", "覆蓋率 100%")
        self.panel.live_audit_btn.clicked.emit()
        text = self.panel.live_diag_box.toPlainText()
        self.assertIn("needs_llm：0 張", text)
        self.assertIn("覆蓋率 100%", text)
        os.remove(os.path.join(self.tmp.name, "data",
                               "needs_llm_report.txt"))
        os.remove(os.path.join(self.tmp.name, "data",
                               "effects_audit_report.txt"))
        self.panel.live_audit_btn.clicked.emit()
        self.assertIn("尚無稽核報告",
                      self.panel.live_diag_box.toPlainText())

    # -- P2-8 護符／紋章 QSS ----------------------------------------
    def test_qss_has_amulet_and_emblem_rules(self):
        qss = cp.LIGHT_THEME_QSS
        self.assertIn("QLabel#amuletCard", qss)
        self.assertIn("QLabel#emblemCard", qss)

    def test_qss_amulet_emblem_match_follower_style(self):
        # 與 followerCard 同結構（字級／圓角／留白），只差底色與邊框色，
        # 證明風格一致而非預設樣式。
        qss = cp.LIGHT_THEME_QSS
        rules = dict(re.findall(
            r"QLabel#(amuletCard|emblemCard|followerCard)\s*\{([^}]*)\}",
            qss))
        for name in ("amuletCard", "emblemCard", "followerCard"):
            self.assertIn(name, rules, name)
        for name in ("amuletCard", "emblemCard"):
            for token in ("font-size:13px", "border-radius:10px",
                          "padding:6px 8px"):
                self.assertIn(token, rules[name], (name, token))
        self.assertNotEqual(rules["amuletCard"], rules["followerCard"])
        self.assertNotEqual(rules["emblemCard"], rules["followerCard"])

    # -- P2-9 elapsed_hours 防護 ------------------------------------
    def _summary_result(self, elapsed):
        result = {"ok": True, "stop_reason": "完成", "rounds_run": 1,
                  "games_run": 10, "eliminated_total": 0,
                  "refilled_total": 0}
        if elapsed != "MISSING":
            result["elapsed_hours"] = elapsed
        return result

    def test_format_sandbox_summary_elapsed_none(self):
        text = ls.format_sandbox_summary(
            self._summary_result(None))
        self.assertIn("耗時 —", text)

    def test_format_sandbox_summary_elapsed_bad_string(self):
        text = ls.format_sandbox_summary(
            self._summary_result("xx"))
        self.assertIn("耗時 —", text)

    def test_format_sandbox_summary_elapsed_normal(self):
        text = ls.format_sandbox_summary(
            self._summary_result(1.5))
        self.assertIn("耗時 1.50 小時", text)
        text = ls.format_sandbox_summary(
            self._summary_result("MISSING"))
        self.assertIn("耗時 0.00 小時", text)

    # -- P2-7 桌面捷徑（讀檔檢查，不執行 bat） ----------------------
    def test_install_shortcut_bat_has_five_shortcuts(self):
        path = os.path.join(SRC, "install_shortcut.bat")
        with open(path, "rb") as f:
            raw = f.read()
        text = raw.decode("ascii")  # 檔頭要求純 ASCII
        self.assertIn("Five shortcuts", text)
        self.assertNotIn("three", text.lower())
        for line in text.splitlines():
            if line.startswith("for %%F in ("):
                loop = line
                break
        else:
            self.fail("找不到捷徑迴圈行")
        for bat in ("start_live.bat", "update.bat", "start_train.bat",
                    "start_ui.bat", "setup_all.bat"):
            self.assertIn(bat, loop, bat)
        # 新捷徑中文名（Unicode 碼點）與既有格式一致
        self.assertIn("64cd 4f5c 9762 677f", text)  # 操作面板
        self.assertIn("91cd 8a13", text)  # 重訓
        self.assertIn("Done: five shortcuts", text)

    def test_install_shortcut_bat_keeps_original_three(self):
        path = os.path.join(SRC, "install_shortcut.bat")
        with open(path, "rb") as f:
            text = f.read().decode("ascii")
        # 既有三個捷徑的碼點與描述皆保留
        self.assertIn("5373 6642 8f14 52a9", text)  # 即時輔助
        self.assertIn("66f4 65b0", text)  # 更新
        self.assertIn("8a13 7df4", text)  # 訓練


if __name__ == "__main__":
    unittest.main(verbosity=2)
