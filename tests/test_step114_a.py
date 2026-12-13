"""Step114 A 線測試：停止鈕與速度顯示（P0-4 / P0-5 / P0-9 / P0-10）。

覆蓋：
- targeted_training：run_targeted_training 接受 should_stop，
  訓練前/訓練後停止（train_fn 不呼叫／後評估不跑）、train_fn
  接受時傳入、不接受時不傳；evaluate_main_vs_opponents 在
  對手邊界停止；format_targeted_result 顯示已停止。
- module_4_brain 進度 payload（以簽名與 payload 鍵間接驗證，
  不跑真實訓練）：control_panel.extract_episodes_per_sec
  找得到頂層與 targeted_stats 巢狀的 episodes_per_sec。
- control_panel：start_targeted_training 傳入 should_stop；
  UI 停止鈕存在、初始 disabled、啟動時啟用、停止 handler
  設旗標、完成後按鈕恢復；演進停止鈕同理；評估按鈕使用中
  牌組優先、無使用中牌組時退回最後訓練池匯入、兩者皆無時
  明示；針對性訓練進度行顯示 episodes/sec。
- overnight_training：run_overnight 的 train_round_fn 把
  should_stop 傳入 run_targeted_training（以簽名/原始碼
  間接驗證，不跑整夜流程）。

Qt stub 寫法同 test_step112_b；Step 110 教訓：假 widget 的
__getattr__ 對底線開頭名稱必須 raise AttributeError。
執行：python3 tests/test_step114_a.py（在 step114_A/ 目錄下）
"""
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

import targeted_training as tt  # noqa: E402


class FakeManager:
    def __init__(self, name="測試牌組", deck_ids=None, cards=None):
        self.db = types.SimpleNamespace(cards=cards or {})
        self.active_deck_name = name
        self.active_deck_ids = list(deck_ids or [])


DECK_IDS = [f"10{i:06d}" for i in range(40)]


def _fake_eval(winrate=0.5):
    def fake_eval(main_ids, db, entries):
        return {"winrate": winrate, "games": 2, "wins": 1,
                "losses": 1, "draws": 0, "per_opponent": {},
                "warnings": []}
    return fake_eval


def _fake_train(stats=None):
    def fake_train(main_ids, main_name, episodes, progress_callback,
                   **kw):
        return dict(stats or {"winrate": 0.6, "wins": 5,
                              "losses": 3, "draws": 2})
    return fake_train


def _opponent_entry():
    return {"name": "oppA", "archetype": "oppA", "slug": "a",
            "deck_ids": list(DECK_IDS), "weight": 1.0}


class TestTargetedStopBackend(unittest.TestCase):
    def _run(self, **kwargs):
        kwargs.setdefault("train_fn", _fake_train())
        kwargs.setdefault("evaluate_fn", _fake_eval())
        kwargs.setdefault("ladder", False)
        kwargs.setdefault("sandbox_feedback", False)
        with tempfile.TemporaryDirectory() as base:
            with mock.patch.object(
                    tt, "opponent_entries",
                    return_value=([_opponent_entry()], [])):
                return tt.run_targeted_training(
                    list(DECK_IDS), main_name="主方",
                    db=types.SimpleNamespace(cards={}),
                    base_dir=base, **kwargs)

    def test_stop_before_train_skips_train_fn(self):
        train_calls = []

        def train_fn(main_ids, main_name, episodes,
                     progress_callback, **kw):
            train_calls.append(1)
            return {"winrate": 0.6}

        eval_calls = []

        def eval_fn(main_ids, db, entries):
            eval_calls.append(1)
            return {"winrate": 0.5, "games": 2, "wins": 1,
                    "losses": 1, "draws": 0, "per_opponent": {},
                    "warnings": []}

        with tempfile.TemporaryDirectory() as base:
            with mock.patch.object(
                    tt, "opponent_entries",
                    return_value=([_opponent_entry()], [])):
                result = tt.run_targeted_training(
                    list(DECK_IDS), main_name="主方",
                    db=types.SimpleNamespace(cards={}),
                    base_dir=base, train_fn=train_fn,
                    evaluate_fn=eval_fn, ladder=False,
                    sandbox_feedback=False,
                    should_stop=lambda: True)
            log_path = os.path.join(
                base, "data", "targeted_training.jsonl")
            self.assertFalse(os.path.exists(log_path))
        self.assertTrue(result["stopped"])
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "使用者停止訓練")
        self.assertEqual(train_calls, [])
        self.assertEqual(len(eval_calls), 1)  # 前評估跑了，後評估沒跑
        self.assertIsNone(result["after"])

    def test_stop_after_train_skips_after_eval(self):
        calls = []

        def stop_flag():
            calls.append(1)
            return len(calls) >= 2

        train_calls = []
        eval_calls = []

        def train_fn(main_ids, main_name, episodes,
                     progress_callback, **kw):
            train_calls.append(1)
            return {"winrate": 0.6, "wins": 5, "losses": 3,
                    "draws": 2}

        def eval_fn(main_ids, db, entries):
            eval_calls.append(1)
            return {"winrate": 0.5, "games": 2, "wins": 1,
                    "losses": 1, "draws": 0, "per_opponent": {},
                    "warnings": []}

        with mock.patch.object(
                tt, "opponent_entries",
                return_value=([_opponent_entry()], [])):
            result = tt.run_targeted_training(
                list(DECK_IDS), main_name="主方",
                db=types.SimpleNamespace(cards={}),
                train_fn=train_fn, evaluate_fn=eval_fn,
                ladder=False, sandbox_feedback=False,
                should_stop=stop_flag)
        self.assertTrue(result["stopped"])
        self.assertFalse(result["ok"])
        self.assertEqual(len(train_calls), 1)
        self.assertEqual(len(eval_calls), 1)  # 只有前評估，後評估沒跑
        self.assertIsNone(result["after"])

    def test_train_fn_receives_should_stop_when_accepted(self):
        seen = {}

        def train_fn(main_ids, main_name, episodes,
                     progress_callback, should_stop=None, **kw):
            seen["should_stop"] = should_stop
            return {"winrate": 0.6, "wins": 5, "losses": 3,
                    "draws": 2}

        flag = lambda: False  # noqa: E731
        result = self._run(train_fn=train_fn, should_stop=flag)
        self.assertTrue(result["ok"])
        self.assertIs(seen["should_stop"], flag)

    def test_train_fn_without_should_stop_param_still_works(self):
        def train_fn(main_ids, main_name, episodes,
                     progress_callback, **kw):
            self.assertNotIn("should_stop", kw)
            return {"winrate": 0.6}

        result = self._run(train_fn=train_fn, should_stop=lambda: False)
        self.assertTrue(result["ok"])
        self.assertFalse(result["stopped"])

    def test_evaluate_stops_at_opponent_boundary(self):
        old = sys.modules.get("evolution")
        fake = types.ModuleType("evolution")
        fake._resolve_policy = (
            lambda db, policy=None, evaluator=None: "pol")
        fake._play_one_game = lambda *a, **k: 1
        sys.modules["evolution"] = fake
        try:
            entries = [_opponent_entry(),
                       dict(_opponent_entry(), name="oppB"),
                       dict(_opponent_entry(), name="oppC")]
            stopped = tt.evaluate_main_vs_opponents(
                list(DECK_IDS), types.SimpleNamespace(cards={}),
                entries=entries, games_per_opponent=2,
                should_stop=lambda: True)
            self.assertTrue(stopped["stopped"])
            self.assertEqual(stopped["games"], 0)
            self.assertIsNone(stopped["winrate"])
            done = tt.evaluate_main_vs_opponents(
                list(DECK_IDS), types.SimpleNamespace(cards={}),
                entries=entries, games_per_opponent=2,
                should_stop=lambda: False)
            self.assertFalse(done["stopped"])
            self.assertEqual(done["games"], 6)
            self.assertEqual(done["winrate"], 1.0)
        finally:
            if old is None:
                sys.modules.pop("evolution", None)
            else:
                sys.modules["evolution"] = old

    def test_format_stopped_result(self):
        text = tt.format_targeted_result({
            "stopped": True, "ok": False,
            "before": {"winrate": 0.5, "games": 10},
            "training_stats": {"winrate": 0.6, "wins": 5,
                               "losses": 3, "draws": 2}})
        self.assertIn("已停止", text)
        self.assertIn("50.0%", text)
        self.assertIn("60.0%", text)
        self.assertIn("訓練後評估未執行", text)
        # 無前評估資料也不 crash、不捏造勝率
        text2 = tt.format_targeted_result({"stopped": True})
        self.assertIn("已停止", text2)
        self.assertNotIn("勝率", text2)


class TestExtractEpisodesPerSec(unittest.TestCase):
    def test_top_level_and_nested_targeted_stats(self):
        import control_panel as cp
        self.assertEqual(
            cp.extract_episodes_per_sec({"episodes_per_sec": 2.5}),
            2.5)
        # P0-9：進度 payload 的 episodes_per_sec 在頂層；
        # targeted_stats 巢狀也要找得到（舊版搜尋鍵漏了它）。
        self.assertEqual(cp.extract_episodes_per_sec(
            {"targeted_stats": {"episodes_per_sec": 1.25}}), 1.25)
        self.assertEqual(cp.extract_episodes_per_sec(
            {"targeted_stats": {"winrate": 0.5},
             "episodes_per_sec": 3.5}), 3.5)

    def test_none_when_absent_not_fabricated(self):
        import control_panel as cp
        self.assertIsNone(cp.extract_episodes_per_sec({"ok": True}))
        self.assertIsNone(cp.extract_episodes_per_sec(
            {"targeted_stats": {"winrate": 0.5}}))
        self.assertIsNone(cp.extract_episodes_per_sec(None))


class TestStartTargetedWrapper(unittest.TestCase):
    def _install_fake_tt(self, func):
        old = sys.modules.get("targeted_training")
        fake = types.ModuleType("targeted_training")
        fake.run_targeted_training = func
        sys.modules["targeted_training"] = fake
        return old

    def _restore_tt(self, old):
        if old is None:
            sys.modules.pop("targeted_training", None)
        else:
            sys.modules["targeted_training"] = old

    def test_wrapper_passes_should_stop(self):
        import control_panel as cp
        seen = {}

        def fake_run(main_ids, **kwargs):
            seen.update(kwargs)
            return {"ok": True, "warnings": []}

        old = self._install_fake_tt(fake_run)
        try:
            flag = lambda: False  # noqa: E731
            result = cp.start_targeted_training(
                manager=FakeManager(deck_ids=DECK_IDS),
                episodes=10, workers=-1, base_dir="/tmp",
                should_stop=flag)
        finally:
            self._restore_tt(old)
        self.assertTrue(result["ok"])
        self.assertIs(seen.get("should_stop"), flag)

    def test_wrapper_skips_should_stop_when_backend_rejects(self):
        import control_panel as cp
        seen = {}

        def fake_run(main_ids, main_name=None, db=None,
                     episodes=200, games_per_opponent=2,
                     base_dir=None, log_callback=None,
                     progress_callback=None, workers=0,
                     opponent_league=True):
            # Step115 D：wrapper 無條件傳入的 4 個 kwarg
            #（games_per_opponent／base_dir／log_callback／
            # progress_callback）自 Step112 起即在真後端簽名內，
            # 故假後端也須接受；本測試探測的只是 should_stop——
            # 假後端仍拒收它，wrapper 誤傳即報 TypeError。
            # 刻意不用 **kwargs，免得失去「拒收」的探測力。
            seen["called"] = True
            return {"ok": True, "warnings": []}

        old = self._install_fake_tt(fake_run)
        try:
            result = cp.start_targeted_training(
                manager=FakeManager(deck_ids=DECK_IDS),
                episodes=10, workers=-1, base_dir="/tmp",
                should_stop=lambda: False)
        finally:
            self._restore_tt(old)
        self.assertTrue(result["ok"])
        self.assertNotIn("should_stop", seen)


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
        self._placeholder = ""
        self.clicked = _FakeSignal()
        self.timeout = _FakeSignal()
        self.currentIndexChanged = _FakeSignal()
        self.stateChanged = _FakeSignal()
        self.tabs_added = []
        self.items = {}
        self.enabled = True
        self.visible = True
        self.object_name = ""
        self.combo_items = []
        self.combo_index = 0
        self.row_count = 0
        self.checked = False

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

    def setPlaceholderText(self, text):
        self._placeholder = str(text)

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

    def show(self):
        self.visible = True

    def hide(self):
        self.visible = False

    def setChecked(self, checked):
        self.checked = bool(checked)

    def isChecked(self):
        return self.checked

    def addItem(self, label, data=None):
        was_empty = not self.combo_items
        self.combo_items.append((str(label), data))
        if was_empty:
            self.combo_index = 0

    def clear(self):
        self.combo_items = []
        self.combo_index = 0

    def setCurrentIndex(self, index):
        self.combo_index = int(index)
        self.currentIndexChanged.emit(index)

    def currentIndex(self):
        return self.combo_index

    def currentText(self):
        if self.combo_items:
            return self.combo_items[self.combo_index][0]
        return self._text

    def currentData(self):
        if self.combo_items:
            return self.combo_items[self.combo_index][1]
        return None

    def __getattr__(self, name):
        # Step 110：底線開頭（含 dunder）不是 Qt 公開方法，必須
        # raise AttributeError，否則 getattr(obj, "_xxx", 預設值)
        # 會拿到 lambda 而非預設值；公開 Qt 方法仍回 no-op。
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: None


class _FakePyQtSignal:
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
    # 只補缺口、不覆寫（同 test_step108_b2 / test_step112_b）：
    # 共用 stub（test_step1 完整版）已存在時 setdefault 原樣保留；
    # 單獨執行時此處新建的 stub 須夠完整才能 import control_panel。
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


class Step114AUiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.manager = FakeManager(deck_ids=DECK_IDS)
        self.panel = cp.ControlPanel(
            base_dir=self.tmp.name, deck_manager=self.manager,
            auto_check_update=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_stop_buttons_exist_and_disabled_initially(self):
        for attr in ("targeted_stop_btn",
                     "variant_evolution_stop_btn",
                     "evolution_stop_btn"):
            self.assertTrue(hasattr(self.panel, attr), attr)
            self.assertFalse(getattr(self.panel, attr).enabled, attr)
        self.assertTrue(self.panel.targeted_btn.enabled)
        self.assertTrue(self.panel.variant_evolution_btn.enabled)
        self.assertTrue(self.panel.evolution_btn.enabled)

    def test_targeted_start_passes_should_stop_and_restores(self):
        seen = {}
        orig = cp.start_targeted_training

        def fake_start(**kwargs):
            seen.update(kwargs)
            return {"ok": True}

        cp.start_targeted_training = fake_start
        try:
            self.panel._on_start_targeted()
            self.assertTrue(self.panel.targeted_stop_btn.enabled)
            self.assertFalse(self.panel.targeted_btn.enabled)
            self.panel._targeted_thread.join(timeout=5)
            # 停止鈕真的連到旗標：按下去後傳入的 should_stop 回 True
            self.panel._on_stop_targeted()
            self.assertTrue(self.panel._targeted_stop)
            self.assertFalse(self.panel.targeted_stop_btn.enabled)
            self.assertTrue(seen["should_stop"]())
            self.panel._poll_queue()
        finally:
            cp.start_targeted_training = orig
        self.assertTrue(self.panel.targeted_btn.enabled)
        self.assertFalse(self.panel.targeted_stop_btn.enabled)

    def test_targeted_stop_handler_sets_flag(self):
        self.panel._targeted_stop = False
        self.panel.targeted_stop_btn.setEnabled(True)
        self.panel._on_stop_targeted()
        self.assertTrue(self.panel._targeted_stop)
        self.assertFalse(self.panel.targeted_stop_btn.enabled)
        self.assertIn("已要求停止",
                      self.panel.training_result_box.toPlainText())

    def test_variant_evolution_start_passes_should_stop(self):
        seen = {}
        orig = cp.start_variant_evolution

        def fake_start(**kwargs):
            seen.update(kwargs)
            return {"ok": True, "ready": True,
                    "result": {"original_winrate": 0.5,
                               "best_variant": {"winrate": 0.6,
                                                "name": "變體A"}},
                    "message": "變體演進完成",
                    "parent_name": "測試牌組", "parent_count": 40}

        cp.start_variant_evolution = fake_start
        try:
            self.panel._on_start_variant_evolution()
            self.assertTrue(
                self.panel.variant_evolution_stop_btn.enabled)
            self.assertFalse(self.panel.variant_evolution_btn.enabled)
            self.panel._variant_evolution_thread.join(timeout=5)
            self.panel._on_stop_variant_evolution()
            self.assertTrue(self.panel._variant_evolution_stop)
            self.assertTrue(seen["should_stop"]())
            self.panel._poll_queue()
        finally:
            cp.start_variant_evolution = orig
        self.assertTrue(self.panel.variant_evolution_btn.enabled)
        self.assertFalse(
            self.panel.variant_evolution_stop_btn.enabled)

    def test_evolution_start_passes_should_stop(self):
        seen = {}
        orig = cp.start_evolution

        def fake_start(**kwargs):
            seen.update(kwargs)
            return {"ok": True, "ready": True,
                    "result": {"generations": 5},
                    "message": "自我演進完成"}

        cp.start_evolution = fake_start
        try:
            self.panel._on_start_evolution()
            self.assertTrue(self.panel.evolution_stop_btn.enabled)
            self.assertFalse(self.panel.evolution_btn.enabled)
            self.panel._evolution_thread.join(timeout=5)
            self.panel._on_stop_evolution()
            self.assertTrue(self.panel._evolution_stop)
            self.assertTrue(seen["should_stop"]())
            self.panel._poll_queue()
        finally:
            cp.start_evolution = orig
        self.assertTrue(self.panel.evolution_btn.enabled)
        self.assertFalse(self.panel.evolution_stop_btn.enabled)

    def test_evaluate_uses_active_deck_first(self):
        seen = {}
        orig = cp.evaluate_deck_vs_meta

        def fake_eval(**kwargs):
            seen.update(kwargs)
            return {"ok": True, "ready": True,
                    "result": {"winrate": 0.6, "games": 52,
                               "wins": 30, "losses": 20, "draws": 2},
                    "message": "評估完成"}

        cp.evaluate_deck_vs_meta = fake_eval
        try:
            # 同時有最後訓練池匯入與使用中牌組：應評估使用中牌組
            self.panel._last_training_deck = {
                "name": "訓練池牌組", "path": "/tmp/pool.txt",
                "text": "\n".join(DECK_IDS)}
            self.panel._on_evaluate()
            self.panel._evaluate_thread.join(timeout=5)
            self.panel._poll_queue()
        finally:
            cp.evaluate_deck_vs_meta = orig
        self.assertEqual(seen.get("deck_ids"), list(DECK_IDS))
        self.assertNotIn("deck_path", seen)
        self.assertIn("60.0%",
                      self.panel.training_result_box.toPlainText())

    def test_evaluate_falls_back_to_last_training_deck(self):
        seen = {}
        orig = cp.evaluate_deck_vs_meta

        def fake_eval(**kwargs):
            seen.update(kwargs)
            return {"ok": True, "ready": True,
                    "result": {"winrate": 0.5, "games": 52,
                               "wins": 26, "losses": 26, "draws": 0},
                    "message": "評估完成"}

        cp.evaluate_deck_vs_meta = fake_eval
        try:
            self.panel._deck_manager = FakeManager(deck_ids=[])
            self.panel._last_training_deck = {
                "name": "訓練池牌組", "path": "/tmp/pool.txt",
                "text": "\n".join(DECK_IDS)}
            self.panel._on_evaluate()
            self.panel._evaluate_thread.join(timeout=5)
            self.panel._poll_queue()
        finally:
            cp.evaluate_deck_vs_meta = orig
        self.assertEqual(seen.get("deck_path"), "/tmp/pool.txt")
        self.assertNotIn("deck_ids", seen)

    def test_evaluate_no_deck_shows_prompt(self):
        self.panel._deck_manager = FakeManager(deck_ids=[])
        self.panel._last_training_deck = None
        self.panel._on_evaluate()
        self.assertIn("尚無可評估的牌組",
                      self.panel.training_result_box.toPlainText())
        self.assertIsNone(self.panel._evaluate_thread)

    def test_targeted_progress_shows_episodes_per_sec(self):
        # P0-9：後端 payload 頂層有 episodes_per_sec 時顯示速度
        self.panel._msg_queue.put(("targeted_progress", {
            "episode": 10, "episodes": 200,
            "targeted_stats": {"winrate": 0.6},
            "episodes_per_sec": 3.5}))
        self.panel._poll_queue()
        self.assertIn("3.50 episodes/sec",
                      self.panel.training_result_box.toPlainText())
        # 巢狀在 targeted_stats 內也要顯示（舊版搜尋鍵漏了它）
        self.panel._msg_queue.put(("targeted_progress", {
            "episode": 5, "episodes": 200,
            "targeted_stats": {"winrate": 0.5,
                               "episodes_per_sec": 2.25}}))
        self.panel._poll_queue()
        self.assertIn("2.25 episodes/sec",
                      self.panel.training_result_box.toPlainText())
        # 無速度時不捏造：只顯示勝率、無 episodes/sec 字樣
        self.panel._msg_queue.put(("targeted_progress", {
            "episode": 1, "episodes": 200,
            "targeted_stats": {"winrate": 0.5}}))
        self.panel._poll_queue()
        text = self.panel.training_result_box.toPlainText()
        self.assertEqual(text.count("episodes/sec"), 2)


class TestOvernightPassesShouldStop(unittest.TestCase):
    def test_train_round_fn_forwards_should_stop(self):
        # 以原始碼間接驗證：run_overnight 預設 train_round_fn
        # 把 should_stop 傳入 run_targeted_training（不跑整夜流程）。
        # 只看 train_round_fn 區段（evolve_round_fn 本來就有，
        # 不能拿整段 source 當證據）。
        import inspect
        import overnight_training
        src = inspect.getsource(overnight_training.run_overnight)
        train_part = src.split("def train_round_fn")[1].split(
            "def evolve_round_fn")[0]
        self.assertIn("should_stop=should_stop", train_part)


if __name__ == "__main__":
    unittest.main()
