"""Step114 B 線測試：訓練流程 UI 入口（P0-1/2/3/6/7/8）。

覆蓋：setup_all 等價步驟（順序／致命即停／警告續跑）、
crawl／compile／build-meta 單步、校準／一般訓練／模型重置
包裝、bench 套用 sims 真寫檔、UI 接線（Qt stub，寫法同
test_step108_b2；__getattr__ 採 Step 110 修正：底線開頭
raise AttributeError）。背景執行緒的測試用可注入的假執行器
／假模組，不真的啟動 bat 或訓練。
執行：python3 tests/test_step114_b.py（在 step114_B/ 目錄下）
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
        # Step 110 修正：底線開頭 raise AttributeError，
        # 否則 getattr(self, "_...", default) 會拿到 no-op
        # lambda 而非 default（見 test_step1.py:306）。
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
        for fn in self.handlers:
            fn(*args, **kwargs)


def _install_qt_stubs():
    if "control_panel" in sys.modules:
        return sys.modules["control_panel"]
    # 只補缺口、不覆寫：共用 stub（test_step1 完整版）已存在時
    # setdefault 原樣保留，缺屬性才補；絕不以直接指派
    # sys.modules[name] = mod 取代模組。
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


def _fake_runner_factory(fail_at=None, calls=None):
    """假指令執行器：除 fail_at 指定的第 n 個指令（0-based）
    回失敗外皆成功；calls 收集 (cmd, cwd)。"""
    def run(cmd, cwd=None):
        if calls is not None:
            calls.append((list(cmd), cwd))
        if fail_at is not None and len(calls) - 1 == fail_at:
            return {"returncode": 1, "output": "boom\n"}
        return {"returncode": 0, "output": "ok\n"}
    return run


class Step114PureFunctionTest(unittest.TestCase):
    def test_run_command_ok_and_failure(self):
        ok = cp.run_command(["echo", "hi"], runner=lambda c, cwd=None: {
            "returncode": 0, "output": "hi\n"})
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["returncode"], 0)
        self.assertEqual(ok["cmd"], ["echo", "hi"])
        bad = cp.run_command(["false"], runner=lambda c, cwd=None: {
            "returncode": 3, "output": "err\n"})
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["returncode"], 3)
        self.assertIn("3", bad["error"])

    def test_run_command_truncates_long_output(self):
        long_output = "x" * 5000
        result = cp.run_command(["cmd"], runner=lambda c, cwd=None: {
            "returncode": 0, "output": long_output})
        self.assertTrue(result["ok"])
        self.assertLessEqual(len(result["output"]), 2000)
        self.assertTrue(result["output"].endswith("x"))

    def test_run_command_runner_exception_is_dict(self):
        def raising(cmd, cwd=None):
            raise OSError("no such executable")
        result = cp.run_command(["cmd"], runner=raising)
        self.assertFalse(result["ok"])
        self.assertIn("指令執行失敗", result["error"])

    def test_run_setup_all_all_ok_order_and_logs(self):
        calls = []
        logs = []
        result = cp.run_setup_all(
            runner=_fake_runner_factory(calls=calls),
            log_callback=logs.append)
        self.assertTrue(result["ok"])
        self.assertEqual(result["warnings"], [])
        self.assertEqual(len(result["steps"]), 9)
        self.assertTrue(all(s["ok"] for s in result["steps"]))
        cmds = [c[0] for c in calls]
        self.assertEqual(cmds[0][:2], ["git", "checkout"])
        self.assertEqual(cmds[1], ["git", "pull"])
        self.assertIn("--mode", cmds[2])
        self.assertIn("crawl", cmds[2])
        self.assertEqual(cmds[3][0], sys.executable)
        self.assertIn("compile_effects_llm.py", cmds[3])
        self.assertIn("build-meta", cmds[4])
        self.assertIn("--mode", cmds[5])
        self.assertIn("bench", cmds[5])
        self.assertIn("reset_model_state.py", cmds[6])
        self.assertIn("1000", cmds[7])
        self.assertIn("calibrate", cmds[8])
        self.assertIn("90", cmds[8])
        self.assertTrue(any("[2/7]" in line for line in logs))
        self.assertTrue(any("完成" in line for line in logs))

    def test_run_setup_all_fatal_step_stops(self):
        calls = []
        # 第 4 個指令（compile）失敗：致命，應即停
        result = cp.run_setup_all(
            runner=_fake_runner_factory(fail_at=3, calls=calls))
        self.assertFalse(result["ok"])
        self.assertEqual(len(calls), 4)
        self.assertIn("compile", result["error"])
        self.assertEqual(len(result["steps"]), 4)
        self.assertFalse(result["steps"][3]["ok"])
        self.assertTrue(result["steps"][3]["fatal"])
        # 訓練（第 8 個指令）絕對沒跑
        self.assertFalse(any("1000" in c[0] for c in calls))

    def test_run_setup_all_warn_step_continues(self):
        calls = []
        # 第 6 個指令（bench）失敗：只警告，應繼續跑完
        result = cp.run_setup_all(
            runner=_fake_runner_factory(fail_at=5, calls=calls))
        self.assertTrue(result["ok"])
        self.assertEqual(len(calls), 9)
        self.assertEqual(len(result["warnings"]), 1)
        self.assertIn("bench", result["warnings"][0])
        self.assertFalse(result["steps"][5]["ok"])
        self.assertFalse(result["steps"][5]["fatal"])
        self.assertTrue(result["steps"][8]["ok"])  # 校準仍跑

    def test_format_setup_all_result(self):
        ok_text = cp.format_setup_all_result({
            "ok": True,
            "steps": [{"label": "[1/7] git 更新", "ok": True},
                      {"label": "[5/7] bench", "ok": False,
                       "fatal": False, "error": "指令結束碼 1"}],
            "warnings": ["[5/7] bench 失敗（僅警告，已繼續）"],
            "error": None})
        self.assertIn("✓ [1/7] git 更新", ok_text)
        self.assertIn("△ [5/7] bench", ok_text)
        self.assertIn("有警告", ok_text)
        bad_text = cp.format_setup_all_result({
            "ok": False,
            "steps": [{"label": "[2/7] 爬蟲 crawl", "ok": False,
                       "fatal": True, "error": "指令結束碼 1"}],
            "warnings": [], "error": "[2/7] 爬蟲 crawl 失敗，已停止"})
        self.assertIn("✗ [2/7] 爬蟲 crawl（致命）", bad_text)
        self.assertIn("全流程未完成", bad_text)

    def test_run_data_refresh_step_ok_and_unknown(self):
        calls = []
        result = cp.run_data_refresh_step(
            "crawl", runner=_fake_runner_factory(calls=calls))
        self.assertTrue(result["ok"])
        self.assertEqual(result["step"], "crawl")
        self.assertEqual(result["label"], "爬蟲 crawl")
        self.assertIn("crawl", calls[0][0])
        self.assertIn("60", calls[0][0])
        for step in ("compile", "build-meta"):
            res = cp.run_data_refresh_step(
                step, runner=_fake_runner_factory())
            self.assertTrue(res["ok"], step)
            self.assertEqual(res["step"], step)
        unknown = cp.run_data_refresh_step("bogus")
        self.assertFalse(unknown["ok"])
        self.assertIn("未知步驟", unknown["error"])

    def test_format_data_refresh_result(self):
        ok_text = cp.format_data_refresh_result({
            "ok": True, "step": "crawl", "label": "爬蟲 crawl",
            "error": None, "output": "done\n"})
        self.assertIn("爬蟲 crawl完成", ok_text)
        self.assertIn("done", ok_text)
        bad_text = cp.format_data_refresh_result({
            "ok": False, "step": "compile",
            "label": "重編譯 compile", "error": "指令結束碼 1",
            "output": "traceback\n"})
        self.assertIn("重編譯 compile未完成", bad_text)
        self.assertIn("traceback", bad_text)

    def test_start_calibration_with_fake_module(self):
        seen = {}
        fake = types.ModuleType("calibration")

        def fake_run(games=None, db=None, print_fn=None, **kwargs):
            seen.update({"games": games, "db": db})
            if print_fn is not None:
                print_fn("[Calibrate] 完成：90 局")
            return {"ok": True, "reason": None, "n_samples": 250,
                    "n_games": 90,
                    "calib": {"n_pos": 130, "n_neg": 120,
                              "method": "platt",
                              "brier_before": 0.25,
                              "brier_after": 0.20},
                    "path": "data/calibration.json"}
        fake.run_calibration = fake_run
        orig = sys.modules.get("calibration")
        sys.modules["calibration"] = fake
        logs = []
        try:
            result = cp.start_calibration(
                manager=FakeManager(), games=90,
                log_callback=logs.append)
        finally:
            if orig is None:
                del sys.modules["calibration"]
            else:
                sys.modules["calibration"] = orig
        self.assertTrue(result["ok"])
        self.assertEqual(seen["games"], 90)
        self.assertIsNotNone(seen["db"])
        self.assertIn("[Calibrate] 完成：90 局", logs)
        text = cp.format_calibration_result(result)
        self.assertIn("校準完成", text)
        self.assertIn("90 局", text)
        self.assertIn("Brier 0.2500 -> 0.2000", text)

    def test_start_calibration_invalid_games(self):
        result = cp.start_calibration(manager=FakeManager(),
                                      games="abc")
        self.assertFalse(result["ok"])
        self.assertIn("正整數", result["error"])

    def test_format_calibration_result_failure(self):
        text = cp.format_calibration_result({
            "ok": False, "reason": "樣本不足"})
        self.assertIn("校準未完成", text)
        self.assertIn("樣本不足", text)
        self.assertIn("保留不動", text)

    def test_start_general_training_with_fake_module(self):
        seen = {}
        fake = types.ModuleType("module_4_brain")

        def fake_train(db, episodes=400, resume=False, workers=0,
                       progress_callback=None, **kwargs):
            seen.update({"db": db, "episodes": episodes,
                         "resume": resume, "workers": workers,
                         "progress_callback": progress_callback})
            if progress_callback is not None:
                progress_callback({"episode": 3, "episodes": 500,
                                   "loss": 0.5})
            return types.SimpleNamespace()
        fake.train_offline_v2 = fake_train
        orig = sys.modules.get("module_4_brain")
        sys.modules["module_4_brain"] = fake
        progress = []
        try:
            result = cp.start_general_training(
                manager=FakeManager(), episodes=500, workers=-1,
                progress_callback=progress.append)
        finally:
            if orig is None:
                del sys.modules["module_4_brain"]
            else:
                sys.modules["module_4_brain"] = orig
        self.assertTrue(result["ok"])
        self.assertEqual(seen["episodes"], 500)
        self.assertTrue(seen["resume"])  # start_train.bat 等價：續訓
        self.assertEqual(seen["workers"], -1)
        self.assertTrue(seen["progress_callback"] is not None)
        self.assertEqual(progress[0]["episode"], 3)
        text = cp.format_general_training_result(result)
        self.assertIn("一般訓練完成", text)
        self.assertIn("500 episodes", text)
        self.assertIn("非針對性", text)
        self.assertIn("請重跑校準", text)

    def test_start_general_training_invalid_episodes(self):
        result = cp.start_general_training(manager=FakeManager(),
                                           episodes="abc")
        self.assertFalse(result["ok"])
        self.assertIn("正整數", result["error"])

    def test_start_reset_model_with_fake_module(self):
        fake = types.ModuleType("reset_model_state")
        fake.reset_model_state = lambda base_dir=None: {
            "ok": True, "stamp": "20261213-000000",
            "backups": {}, "active_weights_removed": True}
        fake.format_reset_summary = lambda r: "RESET-SUMMARY"
        orig = sys.modules.get("reset_model_state")
        sys.modules["reset_model_state"] = fake
        try:
            result = cp.start_reset_model(base_dir="/tmp/base")
        finally:
            if orig is None:
                del sys.modules["reset_model_state"]
            else:
                sys.modules["reset_model_state"] = orig
        self.assertTrue(result["ok"])
        self.assertEqual(result["message"], "RESET-SUMMARY")

    def test_start_reset_model_failure_is_dict(self):
        fake = types.ModuleType("reset_model_state")

        def raising(base_dir=None):
            raise RuntimeError("disk full")
        fake.reset_model_state = raising
        fake.format_reset_summary = lambda r: ""
        orig = sys.modules.get("reset_model_state")
        sys.modules["reset_model_state"] = fake
        try:
            result = cp.start_reset_model(base_dir="/tmp/base")
        finally:
            if orig is None:
                del sys.modules["reset_model_state"]
            else:
                sys.modules["reset_model_state"] = orig
        self.assertFalse(result["ok"])
        self.assertIn("模型重置失敗", result["error"])
        self.assertIn("備份保留", result["error"])

    def test_apply_bench_sims_writes_real_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = os.path.join(tmp, "ismcts_config.json")
            # 先寫一份現有設定：target_ms 應保留
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump({"sims": 48, "target_ms": 600.0,
                           "source": "default"}, f)
            result = cp.apply_bench_sims(
                {"recommended_sims": 11, "bench_sims": 20,
                 "source": "bench-real", "measured_ms": 400.0},
                config_path=config_path)
            self.assertTrue(result["ok"])
            self.assertEqual(result["sims"], 11)
            self.assertEqual(result["source"], "bench-real")
            with open(config_path, encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(saved["sims"], 11)
            self.assertEqual(saved["target_ms"], 600.0)
            self.assertEqual(saved["source"], "bench-real")
            self.assertEqual(saved["measured_ms"], 400.0)
            text = cp.format_apply_bench_sims_result(result)
            self.assertIn("已套用 sims 建議：sims=11", text)
            self.assertIn("live 下次啟動自動採用", text)

    def test_apply_bench_sims_clamps_to_max(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = os.path.join(tmp, "ismcts_config.json")
            result = cp.apply_bench_sims(
                {"recommended_sims": 100, "source": "bench-real",
                 "measured_ms": 10.0},
                config_path=config_path)
            self.assertTrue(result["ok"])
            self.assertEqual(result["sims"], 64)  # MAX_SIMS
            with open(config_path, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["sims"], 64)

    def test_apply_bench_sims_no_recommendation(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = os.path.join(tmp, "ismcts_config.json")
            result = cp.apply_bench_sims({}, config_path=config_path)
            self.assertFalse(result["ok"])
            self.assertIn("尚無可套用的 sims 建議", result["error"])
            self.assertFalse(os.path.exists(config_path))
            text = cp.format_apply_bench_sims_result(result)
            self.assertIn("套用 sims 失敗", text)
            self.assertIn("設定未改動", text)

    def test_apply_bench_sims_saver_failure(self):
        def raising(payload, path=None):
            raise OSError("read-only")
        result = cp.apply_bench_sims(
            {"recommended_sims": 11, "source": "bench-real"},
            config_path="/tmp/nope/ismcts_config.json",
            saver=raising)
        self.assertFalse(result["ok"])
        self.assertIn("寫入設定失敗", result["error"])


class Step114UiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.panel = cp.ControlPanel(base_dir=self.tmp.name,
                                     deck_manager=FakeManager(),
                                     auto_check_update=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_training_tab_has_step114_widgets(self):
        for attr in ("setup_all_btn", "crawl_btn", "compile_btn",
                     "build_meta_btn", "calibrate_btn",
                     "calibrate_games_edit", "general_train_btn",
                     "general_episodes_edit", "reset_model_btn"):
            self.assertTrue(hasattr(self.panel, attr), attr)
        self.assertEqual(self.panel.setup_all_btn.text(),
                         "重訓全流程（setup_all）")
        self.assertEqual(self.panel.crawl_btn.text(), "爬蟲 crawl")
        self.assertEqual(self.panel.compile_btn.text(), "重編譯 compile")
        self.assertEqual(self.panel.build_meta_btn.text(),
                         "更新主流 build-meta")
        self.assertEqual(self.panel.calibrate_btn.text(),
                         "執行校準（calibrate）")
        self.assertEqual(self.panel.calibrate_games_edit.text(), "90")
        self.assertEqual(self.panel.general_train_btn.text(),
                         "啟動一般訓練（非針對性）")
        self.assertEqual(self.panel.general_episodes_edit.text(),
                         "500")
        self.assertEqual(self.panel.reset_model_btn.text(),
                         "重置模型（權重）")

    def test_status_tab_has_bench_apply_button(self):
        self.assertTrue(hasattr(self.panel, "bench_apply_btn"))
        self.assertEqual(self.panel.bench_apply_btn.text(),
                         "套用建議 sims")

    def test_setup_all_handler_two_step_confirm(self):
        canned = {"ok": True,
                  "steps": [{"label": "[1/7] git 更新", "ok": True,
                             "fatal": True, "error": None}],
                  "warnings": [], "error": None}
        # 第一次按：只進入待確認，不啟動執行緒
        self.panel._on_run_setup_all()
        self.assertEqual(self.panel.setup_all_btn.text(),
                         "再按一次確認重訓全流程")
        self.assertIn("待確認",
                      self.panel.training_result_box.toPlainText())
        self.assertIsNone(self.panel._setup_all_thread)
        # 第二次按：確認後背景執行，結果經 _poll_queue 顯示
        orig = cp.run_setup_all
        cp.run_setup_all = lambda log_callback=None: canned
        try:
            self.panel._on_run_setup_all()
            self.panel._setup_all_thread.join(timeout=5)
            self.panel._poll_queue()
        finally:
            cp.run_setup_all = orig
        text = self.panel.training_result_box.toPlainText()
        self.assertIn("全流程成功", text)
        self.assertTrue(self.panel.setup_all_btn.enabled)
        self.assertEqual(self.panel.setup_all_btn.text(),
                         "重訓全流程（setup_all）")

    def test_setup_all_handler_running_guard(self):
        class _AliveThread:
            def is_alive(self):
                return True
        self.panel._setup_all_thread = _AliveThread()
        self.panel._on_run_setup_all()
        self.assertIn("進行中",
                      self.panel.training_result_box.toPlainText())

    def test_data_refresh_handler(self):
        canned = {"ok": True, "step": "crawl", "label": "爬蟲 crawl",
                  "error": None, "output": "done\n"}
        orig = cp.run_data_refresh_step
        cp.run_data_refresh_step = lambda step, log_callback=None: canned
        try:
            self.panel._on_run_data_refresh("crawl")
            self.panel._data_refresh_thread.join(timeout=5)
            self.panel._poll_queue()
        finally:
            cp.run_data_refresh_step = orig
        text = self.panel.training_result_box.toPlainText()
        self.assertIn("爬蟲 crawl完成", text)
        self.assertTrue(self.panel.crawl_btn.enabled)
        self.assertTrue(self.panel.compile_btn.enabled)
        self.assertTrue(self.panel.build_meta_btn.enabled)

    def test_calibrate_handler(self):
        canned = {"ok": True, "reason": None, "n_samples": 250,
                  "n_games": 90,
                  "calib": {"n_pos": 130, "n_neg": 120,
                            "method": "platt",
                            "brier_before": 0.25,
                            "brier_after": 0.20},
                  "path": "data/calibration.json"}
        orig = cp.start_calibration
        cp.start_calibration = lambda **kw: canned
        try:
            self.panel._on_run_calibrate()
            self.panel._calibrate_thread.join(timeout=5)
            self.panel._poll_queue()
        finally:
            cp.start_calibration = orig
        text = self.panel.training_result_box.toPlainText()
        self.assertIn("校準完成", text)
        self.assertTrue(self.panel.calibrate_btn.enabled)

    def test_calibrate_handler_invalid_games(self):
        self.panel.calibrate_games_edit.setText("abc")
        self.panel._on_run_calibrate()
        self.assertIn("校準局數須為正整數",
                      self.panel.training_result_box.toPlainText())
        self.assertIsNone(self.panel._calibrate_thread)

    def test_general_training_handler(self):
        canned = {"ok": True, "episodes": 500,
                  "workers_requested": -1, "workers_applied": True}
        orig = cp.start_general_training
        cp.start_general_training = lambda **kw: canned
        try:
            self.panel._on_start_general_training()
            self.panel._general_train_thread.join(timeout=5)
            self.panel._poll_queue()
        finally:
            cp.start_general_training = orig
        text = self.panel.training_result_box.toPlainText()
        self.assertIn("一般訓練完成", text)
        self.assertIn("非針對性", text)
        self.assertTrue(self.panel.general_train_btn.enabled)

    def test_general_training_handler_invalid_episodes(self):
        self.panel.general_episodes_edit.setText("abc")
        self.panel._on_start_general_training()
        self.assertIn("episodes 須為正整數",
                      self.panel.training_result_box.toPlainText())
        self.assertIsNone(self.panel._general_train_thread)

    def test_reset_model_handler_two_step_confirm(self):
        # 第一次按：只進入待確認，文字區分沙盒重置
        self.panel._on_reset_model()
        self.assertEqual(self.panel.reset_model_btn.text(),
                         "再按一次確認重置模型（權重）")
        text = self.panel.training_result_box.toPlainText()
        self.assertIn("待確認", text)
        self.assertIn("與「重置沙盒」不同", text)
        self.assertIsNone(self.panel._reset_model_thread)
        # 第二次按：確認後背景執行
        orig = cp.start_reset_model
        cp.start_reset_model = lambda base_dir=None: {
            "ok": True, "message": "RESET-OK"}
        try:
            self.panel._on_reset_model()
            self.panel._reset_model_thread.join(timeout=5)
            self.panel._poll_queue()
        finally:
            cp.start_reset_model = orig
        self.assertIn("RESET-OK",
                      self.panel.training_result_box.toPlainText())
        self.assertTrue(self.panel.reset_model_btn.enabled)
        self.assertEqual(self.panel.reset_model_btn.text(),
                         "重置模型（權重）")

    def test_bench_done_stores_last_result_for_apply(self):
        canned = {"ok": True, "recommended_sims": 11,
                  "bench_sims": 20, "source": "bench-real",
                  "measured_ms": 400.0}
        self.panel._msg_queue.put(("bench_done", canned))
        self.panel._poll_queue()
        self.assertEqual(self.panel._last_bench_result, canned)

    def test_bench_apply_handler_two_step_confirm_writes_file(self):
        self.panel._last_bench_result = {
            "ok": True, "recommended_sims": 11, "bench_sims": 20,
            "source": "bench-real", "measured_ms": 400.0}
        # 第一次按：只進入待確認，確認文字含將寫入的值
        self.panel._on_apply_bench_sims()
        self.assertEqual(self.panel.bench_apply_btn.text(),
                         "再按一次確認套用 sims=11")
        text = self.panel.bench_result_box.toPlainText()
        self.assertIn("待確認", text)
        self.assertIn("sims=11", text)
        self.assertIsNone(self.panel._bench_apply_thread)
        # 第二次按：確認後背景寫入 tmp base_dir 下的設定檔
        self.panel._on_apply_bench_sims()
        self.panel._bench_apply_thread.join(timeout=5)
        self.panel._poll_queue()
        text = self.panel.bench_result_box.toPlainText()
        self.assertIn("已套用 sims 建議：sims=11", text)
        self.assertTrue(self.panel.bench_apply_btn.enabled)
        config_path = os.path.join(self.tmp.name, "data",
                                   "ismcts_config.json")
        with open(config_path, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["sims"], 11)

    def test_bench_apply_without_result(self):
        self.panel._last_bench_result = None
        self.panel._on_apply_bench_sims()
        self.assertIn("尚無可套用的 sims 建議",
                      self.panel.bench_result_box.toPlainText())
        self.assertIsNone(self.panel._bench_apply_thread)

    def test_general_train_progress_queue(self):
        self.panel._msg_queue.put(("general_train_progress", {
            "episode": 3, "episodes": 500, "loss": 0.123456}))
        self.panel._poll_queue()
        text = self.panel.training_result_box.toPlainText()
        self.assertIn("一般訓練進度 3/500 episodes", text)
        self.assertIn("loss 0.1235", text)

    def test_setup_all_log_queue(self):
        self.panel._msg_queue.put(
            ("setup_all_log", "[2/7] 爬蟲 crawl 執行中…"))
        self.panel._poll_queue()
        self.assertIn("[2/7] 爬蟲 crawl 執行中…",
                      self.panel.training_result_box.toPlainText())

    def test_reset_model_done_failure_queue(self):
        self.panel._msg_queue.put(
            ("reset_model_done",
             {"ok": False, "error": "disk full"}))
        self.panel._poll_queue()
        text = self.panel.training_result_box.toPlainText()
        self.assertIn("模型重置未完成", text)
        self.assertIn("disk full", text)
        self.assertTrue(self.panel.reset_model_btn.enabled)


if __name__ == "__main__":
    unittest.main(verbosity=2)
