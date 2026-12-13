"""Step108 B 線測試（2/2）：沙盒即時速度 / bench 入口 /
訓練曲線——UI 接線（Qt stub，寫法同 test_step46）。

覆蓋：狀態分頁有 bench 按鈕/結果框/曲線框、沙盒分頁有
即時速度 label、refresh_status 刷新曲線、bench handler
經 _poll_queue 顯示結果並恢復按鈕、沙盒速度 label 隨
_update_sandbox_speed 更新。
執行：python3 tests/test_step108_b2.py（在 step108/ 目錄下）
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


class FakeManager:
    def __init__(self, cards=None):
        self.db = types.SimpleNamespace(cards=cards or {})
        self.active_deck_name = ""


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


class _FakePyQtSignal:
    """pyqtSignal 最小替身：接受簽名參數、可 connect/emit。"""

    def __init__(self, *args, **kwargs):
        self.handlers = []

    def connect(self, fn):
        self.handlers.append(fn)

    def emit(self, *args, **kwargs):
        for fn in self.handlers:
            fn(*args, **kwargs)


def _install_qt_stubs():
    if "control_panel" in sys.modules:
        return sys.modules["control_panel"]
    # 只補缺口、不覆寫：共用 stub（test_step1 完整版）已存在時
    # setdefault 原樣保留，缺屬性才補；絕不以直接指派
    # sys.modules[name] = mod 取代模組——舊寫法會蓋掉完整 stub，
    # 使後面載入 module_6_overlay 的測試因缺 QRect 而 ImportError。
    # 單獨執行時 test_step1 不載入，此處新建的 stub 須夠完整，
    # 才能 import control_panel（須含 QFileDialog、QComboBox、
    # QCheckBox、QScrollArea、QRectF、QColor、QPainter、QPen 等）。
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
        # 共用 stub 的 QApplication 若無 instance（如 test_step1
        # 版），只補該 classmethod，不換掉整個類別。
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
    # 父套件屬性同樣只補不覆寫（from PyQt6.QtCore import … 走
    # sys.modules，不靠它；但 import PyQt6 後取屬性時需要）。
    if getattr(pyqt6, "QtCore", None) is None:
        pyqt6.QtCore = core
    if getattr(pyqt6, "QtGui", None) is None:
        pyqt6.QtGui = gui
    if getattr(pyqt6, "QtWidgets", None) is None:
        pyqt6.QtWidgets = widgets
    import control_panel
    return control_panel


cp = _install_qt_stubs()


class _AliveThread:
    def is_alive(self):
        return True


class _DeadThread:
    def is_alive(self):
        return False


class Step108BUiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.panel = cp.ControlPanel(base_dir=self.tmp.name,
                                     deck_manager=FakeManager(),
                                     auto_check_update=False)

    def tearDown(self):
        self.tmp.cleanup()

    def _write_jsonl(self, name, records):
        data_dir = os.path.join(self.tmp.name, "data")
        os.makedirs(data_dir, exist_ok=True)
        with open(os.path.join(data_dir, name), "w",
                  encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def test_status_tab_has_bench_and_curve_widgets(self):
        for attr in ("bench_btn", "bench_result_box",
                     "training_curve_box"):
            self.assertTrue(hasattr(self.panel, attr), attr)
        self.assertEqual(self.panel.bench_btn.text(),
                         "執行效能量測（bench）")
        # 曲線框初始內容是 refresh_status() 寫入的
        # format_training_curve 空資料文字（非 _result_box 的
        # placeholder「尚無訓練曲線」，placeholder 不會出現在
        # toPlainText()；見 Step 110 B 組報告）。
        text = self.panel.training_curve_box.toPlainText()
        self.assertIn("尚無 train_eval 紀錄", text)
        self.assertIn("尚無已判定對局紀錄", text)

    def test_sandbox_tab_has_speed_label_default_idle(self):
        self.assertTrue(hasattr(self.panel, "sandbox_speed_label"))
        self.assertIn("沙盒未執行",
                      self.panel.sandbox_speed_label.text())

    def test_refresh_status_fills_curve_box(self):
        self._write_jsonl("train_eval.jsonl", [
            {"time": "2026-12-13T10:00:00+0800", "episodes": 200,
             "vs_old": {"games": 100, "winrate": 0.50},
             "vs_random": {"games": 100, "winrate": 0.90}},
            {"time": "2026-12-13T11:00:00+0800", "episodes": 400,
             "vs_old": {"games": 100, "winrate": 0.56},
             "vs_random": {"games": 100, "winrate": 0.91}},
        ])
        self._write_jsonl("match_log.jsonl",
                          [{"result": "win"}] * 11
                          + [{"result": "lose"}] * 9)
        self.panel.refresh_status()
        text = self.panel.training_curve_box.toPlainText()
        self.assertIn("50.0% → 56.0%", text)
        self.assertIn("最近 20 局對局勝率：55.0%（11 勝 / 9 敗）", text)

    def test_bench_handler_shows_result_and_reenables(self):
        canned = {
            "ok": True,
            "micro": {"clone_us": 12.5, "legal_mask_us": 3.1,
                      "encode_us": 8.0, "clone_step_us": 20.0},
            "train_stub": {"episodes": 3, "sims": 20,
                           "avg_steps": 41.0,
                           "episodes_per_sec": 0.163},
            "stub": {"n": 10, "median_ms": 120.0, "p95_ms": 180.0,
                     "sims": 20},
            "real": None,
            "recommended_sims": 16, "bench_sims": 20,
            "source": "bench-stub", "measured_ms": 180.0,
        }
        orig = cp.run_bench_for_ui
        cp.run_bench_for_ui = lambda: canned
        try:
            self.panel._on_run_bench()
            thread = self.panel._bench_thread
            self.assertIsNotNone(thread)
            thread.join(timeout=5)
            self.panel._poll_queue()
        finally:
            cp.run_bench_for_ui = orig
        text = self.panel.bench_result_box.toPlainText()
        self.assertIn("0.163 episodes/sec", text)
        self.assertIn("p95 180.0ms", text)
        self.assertIn("略過", text)
        self.assertIn("建議 16", text)
        self.assertTrue(self.panel.bench_btn.enabled)

    def test_bench_failure_is_explicit_in_ui(self):
        orig = cp.run_bench_for_ui
        cp.run_bench_for_ui = lambda: {
            "ok": False, "error": "效能量測失敗：boom"}
        try:
            self.panel._on_run_bench()
            self.panel._bench_thread.join(timeout=5)
            self.panel._poll_queue()
        finally:
            cp.run_bench_for_ui = orig
        self.assertIn("效能量測未完成",
                      self.panel.bench_result_box.toPlainText())
        self.assertTrue(self.panel.bench_btn.enabled)

    def test_sandbox_speed_label_updates_while_running(self):
        # 以可控 fake time 取代 cp.time（只換 control_panel
        # 模組屬性，不動全域 time），速率斷言才確定。
        class _FakeTime:
            def __init__(self):
                self.now = 1000.0

            def time(self):
                self.now += 5.0
                return self.now

        orig_time = cp.time
        cp.time = _FakeTime()
        try:
            self.panel._sandbox_thread = _AliveThread()
            self.panel._update_sandbox_speed({"total_games": 42})
            self.assertIn("計算中",
                          self.panel.sandbox_speed_label.text())
            self.panel._update_sandbox_speed({"total_games": 102})
            text = self.panel.sandbox_speed_label.text()
            self.assertIn("12.00 局/秒", text)
            self.assertIn("最近 5 秒新增 60 局", text)
            self.assertIn("累計 102 局", text)
        finally:
            cp.time = orig_time

    def test_sandbox_speed_label_resets_when_idle(self):
        self.panel._sandbox_thread = _AliveThread()
        self.panel._update_sandbox_speed({"total_games": 42})
        self.assertIsNotNone(self.panel._sandbox_speed_prev)
        self.panel._sandbox_thread = _DeadThread()
        self.panel._update_sandbox_speed({"total_games": 42})
        self.assertIn("沙盒未執行",
                      self.panel.sandbox_speed_label.text())
        self.assertIsNone(self.panel._sandbox_speed_prev)

    def test_sandbox_done_shows_final_average_speed(self):
        self.panel._msg_queue.put(("sandbox_done", {
            "ok": True, "stop_reason": "完成",
            "rounds_run": 2, "games_run": 3600,
            "eliminated_total": 0, "refilled_total": 0,
            "elapsed_hours": 1.0, "state": None, "champions": []}))
        self.panel._poll_queue()
        self.assertIn("1.00 局/秒",
                      self.panel.sandbox_speed_label.text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
