"""Step49C 測試：UI 流程重整（匯入 → 針對性訓練 → 變體演進）。

覆蓋：分頁順序/名稱、頂部流程指示邏輯（未匯入後兩步明示
先匯入、已匯入標示完成/目前/可進行）、workers 選擇與傳遞
（後端支援時傳入、不支援時明示降級）、episodes/sec 顯示、
變體演進母體接線（mock evolution.run_evolution_from_deck）、
無使用中牌組/函式缺席友善降級、全主流演進次要選項保留、
PyQt6 缺席仍可 import 後端。
執行：python3 tests/test_step49c.py（在 step49/ 目錄下）
"""
import os
import subprocess
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

DECK_IDS = [str(10000000 + i) for i in range(40)]


# ---------------------------------------------------------------------------
# PyQt6 stub（比照 test_step43a/44/48，另加 QComboBox）
# ---------------------------------------------------------------------------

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
        self.tabs_added = []
        self.items = {}
        self.enabled = True
        self.visible = True
        self.object_name = ""
        self.combo_items = []  # [(label, data)]
        self.combo_index = 0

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

    # QComboBox 行為
    def addItem(self, label, data=None):
        self.combo_items.append((str(label), data))

    def addItems(self, labels):
        for label in labels:
            self.addItem(label)

    def setCurrentIndex(self, index):
        self.combo_index = index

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
        return lambda *a, **k: None


class _FakeFileDialog:
    @staticmethod
    def getOpenFileName(*args, **kwargs):
        return "", ""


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


class FakeManager:
    def __init__(self, name=None, deck_ids=None):
        self.db = types.SimpleNamespace(cards={})
        self.active_deck_name = name
        self.active_deck_ids = list(deck_ids or [])


class TabOrderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_tab_labels_constant_and_panel_order(self):
        self.assertEqual(cp.TAB_LABELS, (
            "1 匯入牌組", "2 針對性訓練", "3 變體演進",
            "4 訓練資料庫", "5 訓練進度與準確度"))
        panel = cp.ControlPanel(base_dir=self.tmp.name,
                                deck_manager=FakeManager())
        labels = [label for _, label in panel.tabs.tabs_added]
        self.assertEqual(labels, list(cp.TAB_LABELS))

    def test_official_import_entries_retained(self):
        panel = cp.ControlPanel(base_dir=self.tmp.name,
                                deck_manager=FakeManager())
        for attr in ("deck_code_btn", "share_link_btn", "qr_image_btn",
                     "training_code_btn", "training_share_link_btn",
                     "training_qr_btn", "training_eval_btn",
                     "targeted_btn", "targeted_episodes_edit",
                     "targeted_workers_widget",
                     "variant_evolution_btn", "evolution_btn",
                     "evolution_parent_label", "workflow_label"):
            self.assertTrue(hasattr(panel, attr), attr)
        self.assertEqual(panel.targeted_episodes_edit.text(), "200")


class WorkflowStateTest(unittest.TestCase):
    def test_no_active_deck_blocks_later_steps(self):
        state = cp.workflow_state(None, None)
        self.assertFalse(state["has_active_deck"])
        self.assertEqual(state["current_step"], 1)
        self.assertEqual([s["state"] for s in state["steps"]],
                         ["current", "blocked", "blocked"])
        self.assertIn("1 匯入牌組（目前）", state["text"])
        self.assertIn("2 針對性訓練（先匯入牌組）", state["text"])
        self.assertIn("3 變體演進（先匯入牌組）", state["text"])

    def test_incomplete_deck_is_not_active(self):
        state = cp.workflow_state("半套牌", 39)
        self.assertFalse(state["has_active_deck"])
        self.assertEqual(state["current_step"], 1)

    def test_active_deck_marks_done_current_available(self):
        state = cp.workflow_state("證據連携皇家", 40)
        self.assertTrue(state["has_active_deck"])
        self.assertEqual(state["current_step"], 2)
        self.assertEqual([s["state"] for s in state["steps"]],
                         ["done", "current", "available"])
        self.assertIn("1 匯入牌組（完成：證據連携皇家）", state["text"])
        self.assertIn("2 針對性訓練（目前）", state["text"])
        self.assertIn("3 變體演進（可進行）", state["text"])

    def test_panel_workflow_label_and_parent_hints(self):
        with tempfile.TemporaryDirectory() as base:
            panel = cp.ControlPanel(base_dir=base,
                                    deck_manager=FakeManager())
            self.assertIn("先匯入牌組", panel.workflow_label.text())
            self.assertIn("先在「1 匯入牌組」",
                          panel.evolution_parent_label.text())
            self.assertIn("先在「1 匯入牌組」",
                          panel.targeted_active_label.text())
            panel._deck_manager = FakeManager("證據連携皇家", DECK_IDS)
            panel.refresh_workflow()
            self.assertIn("完成：證據連携皇家",
                          panel.workflow_label.text())
            self.assertIn("母體牌組：證據連携皇家（40 張）",
                          panel.evolution_parent_label.text())


class WorkersTest(unittest.TestCase):
    def setUp(self):
        self._old_tt = sys.modules.get("targeted_training")
        self.addCleanup(self._restore)

    def _restore(self):
        if self._old_tt is None:
            sys.modules.pop("targeted_training", None)
        else:
            sys.modules["targeted_training"] = self._old_tt
        sys.modules.pop("evolution", None)

    def test_parse_workers(self):
        self.assertEqual(cp.parse_workers("自動"), -1)
        self.assertEqual(cp.parse_workers(None), -1)
        self.assertEqual(cp.parse_workers(-1), -1)
        for value in (1, 2, 4, 8):
            self.assertEqual(cp.parse_workers(str(value)), value)
        for bad in (0, -2, "abc"):
            with self.assertRaises(ValueError):
                cp.parse_workers(bad)
        self.assertEqual([label for label, _ in cp.WORKER_OPTIONS],
                         ["自動", "1", "2", "4", "8"])

    def test_workers_passed_when_backend_supports(self):
        seen = {}

        def fake_run(main_ids, main_name=None, db=None, episodes=200,
                     games_per_opponent=2, base_dir=None,
                     log_callback=None, progress_callback=None,
                     workers=-1):
            seen.update(main_ids=main_ids, episodes=episodes,
                        workers=workers)
            return {"ok": True, "main_name": main_name,
                    "episodes": episodes, "opponent_count": 3,
                    "comparison": {}, "warnings": [],
                    "episodes_per_sec": 12.345}

        fake = types.ModuleType("targeted_training")
        fake.run_targeted_training = fake_run
        sys.modules["targeted_training"] = fake
        result = cp.start_targeted_training(
            manager=FakeManager("證據連携皇家", DECK_IDS),
            episodes=50, workers=4)
        self.assertTrue(result["ok"])
        self.assertEqual(seen["workers"], 4)
        self.assertEqual(seen["main_ids"], DECK_IDS)
        self.assertTrue(result["workers_applied"])
        text = cp.format_targeted_result(result)
        self.assertIn("平行 worker 數：4", text)
        self.assertIn("12.35 episodes/sec", text)

    def test_workers_degrade_explicitly_when_unsupported(self):
        def legacy_run(main_ids, main_name=None, db=None, episodes=200,
                       games_per_opponent=2, base_dir=None,
                       log_callback=None, progress_callback=None):
            return {"ok": True, "main_name": main_name,
                    "episodes": episodes, "warnings": []}

        fake = types.ModuleType("targeted_training")
        fake.run_targeted_training = legacy_run
        sys.modules["targeted_training"] = fake
        result = cp.start_targeted_training(
            manager=FakeManager("證據連携皇家", DECK_IDS), workers="自動")
        self.assertTrue(result["ok"])
        self.assertFalse(result["workers_applied"])
        self.assertEqual(result["workers_requested"], -1)
        self.assertTrue(any("平行訓練未就緒" in w
                            for w in result["warnings"]))
        self.assertIn("已降級", cp.format_targeted_result(result))

    def test_no_episodes_per_sec_not_fabricated(self):
        self.assertIsNone(cp.extract_episodes_per_sec({"ok": True}))
        self.assertEqual(cp.extract_episodes_per_sec(
            {"training_stats": {"episodes_per_sec": 3.5}}), 3.5)

    def test_ui_workers_selection_passed_to_backend(self):
        with tempfile.TemporaryDirectory() as base:
            panel = cp.ControlPanel(
                base_dir=base,
                deck_manager=FakeManager("證據連携皇家", DECK_IDS))
            widget = panel.targeted_workers_widget
            self.assertEqual(
                [label for label, _ in widget.combo_items],
                ["自動", "1", "2", "4", "8"])
            self.assertEqual(panel._selected_workers(), -1)  # 預設自動
            widget.setCurrentText("4")
            self.assertEqual(panel._selected_workers(), 4)
            seen = {}
            original = cp.start_targeted_training

            def fake_start(**kwargs):
                seen.update(kwargs)
                return {"ok": True}

            cp.start_targeted_training = fake_start
            try:
                panel._on_start_targeted()
                panel._targeted_thread.join(timeout=5)
            finally:
                cp.start_targeted_training = original
            self.assertEqual(seen["workers"], 4)
            self.assertEqual(seen["episodes"], 200)


class VariantEvolutionTest(unittest.TestCase):
    def setUp(self):
        self._old_evo = sys.modules.get("evolution")
        self.addCleanup(self._restore)

    def _restore(self):
        if self._old_evo is None:
            sys.modules.pop("evolution", None)
        else:
            sys.modules["evolution"] = self._old_evo

    def _install_fake_evolution(self, seen):
        fake = types.ModuleType("evolution")

        def run_from_deck(deck_ids, deck_name=None, generations=5,
                          population=16, log_callback=None,
                          should_stop=None):
            seen.update(deck_ids=deck_ids, deck_name=deck_name,
                        generations=generations, population=population,
                        has_log=log_callback is not None)
            if log_callback:
                log_callback("第 0 代完成")
            return {"ok": True, "original_winrate": 0.52,
                    "best_variant": {"winrate": 0.61,
                                     "saved_path": "variants/x.txt"},
                    "history": [{"generation": 0,
                                 "best_winrate": 0.55},
                                {"generation": 1,
                                 "best_winrate": 0.61}]}

        fake.run_evolution_from_deck = run_from_deck
        sys.modules["evolution"] = fake
        return fake

    def test_parent_deck_wiring_and_format(self):
        seen = {}
        self._install_fake_evolution(seen)
        logs = []
        outcome = cp.start_variant_evolution(
            manager=FakeManager("證據連携皇家", DECK_IDS),
            generations=3, population=8, log_callback=logs.append)
        self.assertTrue(outcome["ok"])
        self.assertEqual(seen["deck_ids"], DECK_IDS)
        self.assertEqual(seen["deck_name"], "證據連携皇家")
        self.assertEqual(seen["generations"], 3)
        self.assertEqual(seen["population"], 8)
        self.assertTrue(seen["has_log"])
        self.assertEqual(logs, ["第 0 代完成"])
        text = cp.format_variant_evolution_result(outcome)
        self.assertIn("母體牌組：證據連携皇家（40 張）", text)
        self.assertIn("母體原勝率：52.0%", text)
        self.assertIn("最佳變體勝率：61.0%", text)
        self.assertIn("variants/x.txt", text)
        self.assertIn("第 1 代：最佳勝率 61.0%", text)

    def test_no_active_deck_does_not_call_evolution(self):
        seen = {}
        self._install_fake_evolution(seen)
        outcome = cp.start_variant_evolution(manager=FakeManager())
        self.assertFalse(outcome["ok"])
        self.assertEqual(seen, {})
        text = cp.format_variant_evolution_result(outcome)
        self.assertIn("尚無使用中牌組", text)
        self.assertIn("1 匯入牌組", text)

    def test_missing_function_degrades_explicitly(self):
        sys.modules["evolution"] = types.ModuleType("evolution")
        outcome = cp.start_variant_evolution(
            manager=FakeManager("證據連携皇家", DECK_IDS))
        self.assertFalse(outcome["ok"])
        self.assertFalse(outcome["ready"])
        self.assertIn("未就緒", outcome["message"])
        self.assertIn("run_evolution_from_deck", outcome["message"])

    def test_ui_variant_evolution_background(self):
        seen = {}
        self._install_fake_evolution(seen)
        with tempfile.TemporaryDirectory() as base:
            panel = cp.ControlPanel(
                base_dir=base,
                deck_manager=FakeManager("證據連携皇家", DECK_IDS))
            self.assertEqual(panel.evolution_generations_edit.text(), "5")
            self.assertEqual(panel.evolution_population_edit.text(), "16")
            panel.evolution_generations_edit.setText("2")
            panel._on_start_variant_evolution()
            panel._variant_evolution_thread.join(timeout=5)
            panel._poll_queue()
            log = panel.evolution_log_box.toPlainText()
            self.assertEqual(seen["generations"], 2)
            self.assertIn("最佳變體勝率：61.0%", log)
            self.assertIn("variants/x.txt", log)
            self.assertTrue(panel.variant_evolution_btn.enabled)

    def test_ui_no_active_deck_shows_import_first(self):
        seen = {}
        self._install_fake_evolution(seen)
        with tempfile.TemporaryDirectory() as base:
            panel = cp.ControlPanel(base_dir=base,
                                    deck_manager=FakeManager())
            panel._on_start_variant_evolution()
            self.assertIsNone(panel._variant_evolution_thread)
            self.assertEqual(seen, {})
            self.assertIn("先在「1 匯入牌組」",
                          panel.evolution_log_box.toPlainText())

    def test_full_meta_evolution_kept_as_secondary(self):
        fake = types.ModuleType("evolution")
        fake.run_evolution = lambda log_callback=None: (
            log_callback("全主流演進中"), {"done": True})[1]
        sys.modules["evolution"] = fake
        with tempfile.TemporaryDirectory() as base:
            panel = cp.ControlPanel(base_dir=base,
                                    deck_manager=FakeManager())
            self.assertNotEqual(panel.evolution_btn.object_name,
                                "primaryButton")
            self.assertEqual(panel.variant_evolution_btn.object_name,
                             "primaryButton")
            panel._on_start_evolution()
            panel._evolution_thread.join(timeout=5)
            panel._poll_queue()
            self.assertIn("自我演進完成",
                          panel.evolution_log_box.toPlainText())


class NoQtImportTest(unittest.TestCase):
    def test_backend_importable_without_pyqt6(self):
        code = (
            "import sys\n"
            "sys.modules['PyQt6'] = None\n"
            "sys.modules['PyQt6.QtWidgets'] = None\n"
            "sys.modules['PyQt6.QtCore'] = None\n"
            f"sys.path.insert(0, {SRC!r})\n"
            "import control_panel as cp\n"
            "assert cp._QT_AVAILABLE is False\n"
            "assert cp.TAB_LABELS[0] == '1 匯入牌組'\n"
            "assert cp.parse_workers('自動') == -1\n"
            "assert cp.workflow_state(None)['current_step'] == 1\n"
            "print('ok')\n")
        proc = subprocess.run([sys.executable, "-c", code],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("ok", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
