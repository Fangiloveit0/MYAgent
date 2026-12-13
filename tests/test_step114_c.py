"""Step114 C 線測試：訓練檢核數據——loss 落檔／訓練曲線改進／
沙盒逐輪即時回報（Qt stub，寫法同 test_step108_b2）。

覆蓋：
- P1-1：replay_query.eval_points／eval_summary／
  training_progress_summary 讀新 loss 欄位；舊紀錄無 loss
  時 loss_available 仍為 False；module_4_brain
  run_train_evaluation 有 loss 參數、record 含 loss 鍵、
  train_offline_v2 傳入 loss_ema（AST 靜態檢查，不 import
  torch、不跑訓練）。
- P1-5：load_training_curve 預設取最近 50 筆、點含 loss、
  接 detect_flat_winrate；format_training_curve 顯示 loss
  趨勢與釘住警告文字（50%／其他值／無警告／舊紀錄無 loss）。
- P1-6：ladder_sandbox.run_sandbox 有 progress_callback
  參數、每輪 checkpoint 後才回報（AST 靜態檢查）；
  start_ladder_sandbox 透傳 progress_callback；
  _poll_queue 收到 sandbox_progress 即刷新（推播），
  5 秒輪詢保留為備援。

__getattr__ 採 Step 110 修正：底線開頭 raise
AttributeError（避免 QWidget.update 的 _updated 計數器
被 catch-all __getattr__ 吃掉而 TypeError）。
執行：python3 tests/test_step114_c.py（在 step114_C/ 目錄下）
"""
import ast
import json
import math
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
        # Step110 修正：底線開頭 raise AttributeError，
        # 公開 Qt 方法才回 no-op（見 test_step1.py:306）。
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
    # sys.modules[name] = mod 取代模組（Step109 教訓）。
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

import replay_query as rq  # noqa: E402


def _eval_record(episodes, winrate, loss=None, games=30):
    rec = {"time": "2026-12-13T10:00:00+0800",
           "episodes": episodes,
           "vs_old": {"games": games, "winrate": winrate},
           "vs_random": {"games": games, "winrate": 0.9},
           "regression": False}
    if loss is not None:
        rec["loss"] = loss
    return rec


def _parse_source(name):
    with open(os.path.join(SRC, name), encoding="utf-8") as f:
        return ast.parse(f.read())


def _find_func(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


class Step114CLossQueryTest(unittest.TestCase):
    """P1-1：replay_query 讀新 loss 欄位（純函式，手刻假資料）。"""

    def test_eval_points_include_loss(self):
        points = rq.eval_points([
            _eval_record(100, 0.5, loss=2.5),
            _eval_record(200, 0.6),  # 舊紀錄：無 loss 欄位
        ])
        self.assertEqual(points[0]["loss"], 2.5)
        self.assertIsNone(points[1]["loss"])

    def test_eval_points_reject_bad_loss(self):
        for bad in ("abc", True, float("nan"), float("inf")):
            points = rq.eval_points([_eval_record(100, 0.5, loss=bad)])
            self.assertIsNone(points[0]["loss"], bad)

    def test_eval_summary_loss_available_true(self):
        summary = rq.eval_summary([
            _eval_record(100, 0.5, loss=2.5),
            _eval_record(200, 0.6, loss=1.5),
        ])
        self.assertTrue(summary["loss_available"])
        self.assertEqual(summary["loss_points"], 2)
        self.assertEqual(summary["loss_first"], 2.5)
        self.assertEqual(summary["loss_latest"], 1.5)
        self.assertEqual(summary["loss_delta"], -1.0)
        self.assertIn("可驗證 loss 趨勢", summary["loss_note"])

    def test_eval_summary_loss_available_false_old_records(self):
        # 舊紀錄全無 loss 欄位：仍為 False，不回補假值。
        summary = rq.eval_summary([
            _eval_record(100, 0.5),
            _eval_record(200, 0.6),
        ])
        self.assertFalse(summary["loss_available"])
        self.assertEqual(summary["loss_points"], 0)
        self.assertIsNone(summary["loss_first"])
        self.assertIsNone(summary["loss_latest"])
        self.assertIsNone(summary["loss_delta"])
        self.assertIn("無 loss 欄位", summary["loss_note"])

    def test_eval_summary_mixed_records_counts_only_with_loss(self):
        summary = rq.eval_summary([
            _eval_record(100, 0.5, loss=2.0),
            _eval_record(200, 0.6),
            _eval_record(300, 0.55, loss=1.0),
        ])
        self.assertTrue(summary["loss_available"])
        self.assertEqual(summary["loss_points"], 2)
        self.assertEqual(summary["loss_first"], 2.0)
        self.assertEqual(summary["loss_latest"], 1.0)
        self.assertEqual(summary["loss_delta"], -1.0)

    def test_training_progress_summary_derives_loss(self):
        with_loss = rq.training_progress_summary(
            [_eval_record(100, 0.5, loss=2.0)], [])
        self.assertTrue(with_loss["loss_available"])
        self.assertIn("可驗證 loss 趨勢", with_loss["loss_note"])
        without_loss = rq.training_progress_summary(
            [_eval_record(100, 0.5)], [])
        self.assertFalse(without_loss["loss_available"])
        self.assertIn("無 loss 欄位", without_loss["loss_note"])


class Step114CLossBrainStaticTest(unittest.TestCase):
    """P1-1：module_4_brain 落檔接線（AST 靜態檢查；
    不 import torch、不跑訓練）。"""

    def test_run_train_evaluation_has_loss_param_and_record_key(self):
        tree = _parse_source("module_4_brain.py")
        func = _find_func(tree, "run_train_evaluation")
        self.assertIsNotNone(func)
        arg_names = [a.arg for a in func.args.args]
        arg_names += [a.arg for a in func.args.kwonlyargs]
        self.assertIn("loss", arg_names)
        # record dict 含 "loss" 鍵
        keys = []
        for node in ast.walk(func):
            if isinstance(node, ast.Dict):
                for key in node.keys:
                    if isinstance(key, ast.Constant):
                        keys.append(key.value)
        self.assertIn("loss", keys)

    def test_train_offline_v2_passes_loss_ema(self):
        tree = _parse_source("module_4_brain.py")
        func = _find_func(tree, "train_offline_v2")
        self.assertIsNotNone(func)
        found = False
        for node in ast.walk(func):
            if not isinstance(node, ast.Call):
                continue
            target = node.func
            if not (isinstance(target, ast.Name)
                    and target.id == "run_train_evaluation"):
                continue
            for kw in node.keywords:
                if kw.arg != "loss":
                    continue
                # loss=_diag["loss_ema"]
                value = kw.value
                self.assertIsInstance(value, ast.Subscript)
                self.assertIsInstance(value.value, ast.Name)
                self.assertEqual(value.value.id, "_diag")
                sl = value.slice
                self.assertIsInstance(sl, ast.Constant)
                self.assertEqual(sl.value, "loss_ema")
                found = True
        self.assertTrue(found, "train_offline_v2 未傳 loss=_diag['loss_ema']")


class Step114CCurveTest(unittest.TestCase):
    """P1-5：訓練曲線改進（純函式 + fake 資料檔）。"""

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

    def _write_eval(self, records):
        self._write_jsonl("train_eval.jsonl", records)

    def test_load_curve_default_recent_50(self):
        self._write_eval([_eval_record(i, 0.5 + (i % 5) * 0.01)
                          for i in range(1, 61)])
        curve = cp.load_training_curve(self.tmp.name)
        self.assertEqual(len(curve["eval_points"]), 50)
        self.assertEqual(curve["eval_total"], 60)
        # 取的是最近 50 筆（episodes 11..60）
        self.assertEqual(curve["eval_points"][0]["episodes"], 11)
        self.assertEqual(curve["eval_points"][-1]["episodes"], 60)

    def test_load_curve_recent_param_respected(self):
        self._write_eval([_eval_record(i, 0.5) for i in range(1, 11)])
        curve = cp.load_training_curve(self.tmp.name, recent=3)
        self.assertEqual(len(curve["eval_points"]), 3)

    def test_load_curve_points_include_loss_and_flat(self):
        self._write_eval([_eval_record(i, 0.5, loss=3.0 - i * 0.1)
                          for i in range(1, 6)])
        curve = cp.load_training_curve(self.tmp.name)
        self.assertEqual(curve["eval_points"][0]["loss"], 2.9)
        self.assertEqual(curve["eval_points"][-1]["loss"], 2.5)
        flat = curve["flat_winrate"]
        self.assertIsNotNone(flat)
        self.assertTrue(flat["flat"])
        self.assertTrue(flat["pinned_at_half"])
        self.assertEqual(flat["points"], 5)

    def test_load_curve_flat_false_when_varied(self):
        self._write_eval([_eval_record(100, 0.5),
                          _eval_record(200, 0.6)])
        curve = cp.load_training_curve(self.tmp.name)
        self.assertFalse(curve["flat_winrate"]["flat"])

    def test_format_curve_flat_half_warning(self):
        text = cp.format_training_curve({
            "eval_points": [
                {"vs_old": 0.5, "vs_random": 0.9, "loss": 2.0},
                {"vs_old": 0.5, "vs_random": 0.9, "loss": 1.8},
            ],
            "eval_total": 2,
            "flat_winrate": {"flat": True, "value": 0.5,
                             "points": 2, "pinned_at_half": True},
            "match_recent": {"games": 0, "wins": 0, "losses": 0,
                             "winrate": None},
        })
        self.assertIn("勝率釘住 50%", text)
        self.assertIn("疑似未學到", text)

    def test_format_curve_flat_other_value_warning(self):
        text = cp.format_training_curve({
            "eval_points": [
                {"vs_old": 0.7, "vs_random": 0.9},
                {"vs_old": 0.7, "vs_random": 0.9},
            ],
            "eval_total": 2,
            "flat_winrate": {"flat": True, "value": 0.7,
                             "points": 2, "pinned_at_half": False},
            "match_recent": {"games": 0, "wins": 0, "losses": 0,
                             "winrate": None},
        })
        self.assertIn("完全平坦", text)
        self.assertIn("釘在 70.0%", text)
        self.assertIn("疑似未學到", text)

    def test_format_curve_no_warning_when_not_flat(self):
        text = cp.format_training_curve({
            "eval_points": [
                {"vs_old": 0.5, "vs_random": 0.9},
                {"vs_old": 0.6, "vs_random": 0.9},
            ],
            "eval_total": 2,
            "flat_winrate": {"flat": False, "value": None,
                             "points": 2, "pinned_at_half": False},
            "match_recent": {"games": 0, "wins": 0, "losses": 0,
                             "winrate": None},
        })
        self.assertNotIn("警告", text)
        self.assertNotIn("疑似未學到", text)

    def test_format_curve_loss_trend_down(self):
        text = cp.format_training_curve({
            "eval_points": [
                {"vs_old": 0.5, "vs_random": 0.9, "loss": 2.0},
                {"vs_old": 0.55, "vs_random": 0.9, "loss": 1.5},
                {"vs_old": 0.6, "vs_random": 0.9, "loss": 1.0},
            ],
            "eval_total": 3,
            "flat_winrate": {"flat": False, "value": None,
                             "points": 3, "pinned_at_half": False},
            "match_recent": {"games": 0, "wins": 0, "losses": 0,
                             "winrate": None},
        })
        self.assertIn("訓練 loss 趨勢", text)
        self.assertIn("2.0000 → 1.0000", text)
        self.assertIn("下降", text)

    def test_format_curve_loss_no_data_old_records(self):
        text = cp.format_training_curve({
            "eval_points": [
                {"vs_old": 0.5, "vs_random": 0.9},
                {"vs_old": 0.6, "vs_random": 0.9},
            ],
            "eval_total": 2,
            "flat_winrate": {"flat": False, "value": None,
                             "points": 2, "pinned_at_half": False},
            "match_recent": {"games": 0, "wins": 0, "losses": 0,
                             "winrate": None},
        })
        self.assertIn("訓練 loss 趨勢：無資料", text)

    def test_format_curve_backward_compat_without_new_keys(self):
        # 舊呼叫端傳的 dict 沒有 flat_winrate／loss 鍵：不崩潰、不警告。
        text = cp.format_training_curve({
            "eval_points": [{"vs_old": 0.5, "vs_random": 0.9}],
            "eval_total": 1,
            "match_recent": {"games": 0, "wins": 0, "losses": 0,
                             "winrate": None},
        })
        self.assertIn("50.0%", text)
        self.assertNotIn("警告", text)
        self.assertIn("訓練 loss 趨勢：無資料", text)

    def test_refresh_status_curve_box_shows_loss_and_warning(self):
        self._write_eval([_eval_record(i, 0.5, loss=2.0 - i * 0.1)
                          for i in range(1, 4)])
        self.panel.refresh_status()
        text = self.panel.training_curve_box.toPlainText()
        self.assertIn("勝率釘住 50%", text)
        self.assertIn("疑似未學到", text)
        self.assertIn("訓練 loss 趨勢", text)
        self.assertIn("下降", text)


class Step114CSandboxProgressTest(unittest.TestCase):
    """P1-6：沙盒逐輪即時回報（AST 靜態檢查 + UI 接線）。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.panel = cp.ControlPanel(base_dir=self.tmp.name,
                                     deck_manager=FakeManager(),
                                     auto_check_update=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_run_sandbox_has_progress_callback_param(self):
        tree = _parse_source("ladder_sandbox.py")
        func = _find_func(tree, "run_sandbox")
        self.assertIsNotNone(func)
        arg_names = [a.arg for a in func.args.args]
        arg_names += [a.arg for a in func.args.kwonlyargs]
        self.assertIn("progress_callback", arg_names)
        # 預設為 None（可選，不動既有呼叫）
        for arg, default in zip(reversed(func.args.args),
                                reversed(func.args.defaults)):
            if arg.arg == "progress_callback":
                self.assertIsInstance(default, ast.Constant)
                self.assertIsNone(default.value)

    def test_run_sandbox_reports_after_checkpoint(self):
        tree = _parse_source("ladder_sandbox.py")
        func = _find_func(tree, "run_sandbox")
        self.assertIsNotNone(func)
        # 內層 report_round_progress 呼叫 progress_callback，
        # 且包在 try/except（回報失敗不中斷沙盒）。
        reporter = _find_func(func, "report_round_progress")
        self.assertIsNotNone(reporter)
        calls_callback = any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "progress_callback"
            for n in ast.walk(reporter))
        self.assertTrue(calls_callback)
        self.assertTrue(any(isinstance(n, ast.Try)
                            for n in ast.walk(reporter)))
        # 回報呼叫在 checkpoint 存檔（save_state）之後。
        save_lines = []
        report_lines = []
        for node in ast.walk(func):
            if isinstance(node, ast.Call):
                target = node.func
                if isinstance(target, ast.Name):
                    if target.id == "save_state":
                        save_lines.append(node.lineno)
                    elif target.id == "report_round_progress":
                        report_lines.append(node.lineno)
        self.assertTrue(save_lines)
        self.assertTrue(report_lines)
        self.assertGreater(min(report_lines), max(save_lines))

    def test_start_ladder_sandbox_passes_progress_callback(self):
        captured = {}

        def fake_parse_agents(value):
            return 10

        def fake_run_sandbox(*args, **kwargs):
            captured.update(kwargs)
            return {"ok": True}

        fake = types.ModuleType("ladder_sandbox")
        fake.parse_agents_per_class = fake_parse_agents
        fake.run_sandbox = fake_run_sandbox
        marker = object()

        def my_callback(info):
            pass

        real = sys.modules.get("ladder_sandbox", marker)
        sys.modules["ladder_sandbox"] = fake
        try:
            cp.start_ladder_sandbox(
                manager=FakeManager(), hours=1, base_dir=self.tmp.name,
                progress_callback=my_callback)
        finally:
            if real is marker:
                sys.modules.pop("ladder_sandbox", None)
            else:
                sys.modules["ladder_sandbox"] = real
        self.assertIs(captured.get("progress_callback"), my_callback)

    def test_poll_queue_sandbox_progress_refreshes(self):
        # 無沙盒狀態檔：推播應觸發 refresh_sandbox，摘要列
        # 變成「尚無天梯沙盒紀錄」，且輪詢計時被重置。
        self.panel.sandbox_summary_label.setText("舊文字")
        before = self.panel._sandbox_last_auto_refresh
        self.panel._msg_queue.put(("sandbox_progress", {
            "round": 3, "round_games": 60, "rounds_run": 3,
            "games_run": 180, "total_games": 180,
            "eliminated_total": 0, "refilled_total": 0,
            "elapsed_hours": 0.1, "stopped": False}))
        self.panel._poll_queue()
        self.assertIn("尚無天梯沙盒紀錄",
                      self.panel.sandbox_summary_label.text())
        self.assertGreater(self.panel._sandbox_last_auto_refresh,
                           before)

    def test_sandbox_progress_handler_tolerates_bad_payload(self):
        self.panel._on_sandbox_progress(None)
        self.panel._on_sandbox_progress({})
        self.panel._on_sandbox_progress({"round": "bad"})

    def test_polling_refresh_kept_as_backup(self):
        # 5 秒輪詢保留為備援：常數與函式皆在，不刪輪詢。
        self.assertEqual(cp.SANDBOX_AUTO_REFRESH_SEC, 5.0)
        self.assertTrue(callable(
            getattr(self.panel, "_maybe_auto_refresh_sandbox")))


if __name__ == "__main__":
    unittest.main()
