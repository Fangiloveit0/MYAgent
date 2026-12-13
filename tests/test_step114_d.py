"""Step114 D 線測試：回放收斂與錄製格式（P1-2／P1-3／P1-4／
P1-7／P1-8）。

覆蓋：
- P1-2 收斂等價性：同一份假回放資料，收斂後的篩選結果、
  統計文字、時間線文字、跳轉目標與收斂前一致（舊 B 線
  預期字串以字面量寫在斷言內，非取自舊實作）。
- P1-3 單局匯出：export_replay_to_path 內容與
  replay_query.export 一致；UI handler 無對局／取消時不崩潰。
- P1-4 跳至指定回合：jump_to_turn 接線、超界夾住＋提示、
  非數字回開局。
- P1-7 現場推演不再覆寫沙盒 log：推演紀錄文字保留，
  結果寫入專用框。
- P1-8 錄製格式 v2：record_game 寫 deck_ids／effects_v2／
  每步 events；舊 v1 回放讀取（無 events）維持快照差分
  推導為備援；已錄製事件合併進時間線。

注意 Step 110 教訓：假 widget 的 __getattr__ 對底線開頭名稱
必須 raise AttributeError，不可回 no-op lambda。
執行：python3 tests/test_step114_d.py（在 step114_D/ 目錄下）
"""
import copy
import json
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)


def _install_dependency_stubs():
    """Linux 無 cv2/httpx 等：stub 後模擬器才可 import（同 test_step60）。"""
    for name in ("cv2", "httpx", "imagehash", "keyboard"):
        sys.modules.setdefault(name, types.ModuleType(name))
    pil = types.ModuleType("PIL")
    pil.Image = types.ModuleType("PIL.Image")
    pil.Image.Image = type("Image", (), {})
    sys.modules.setdefault("PIL", pil)
    sys.modules.setdefault("PIL.Image", pil.Image)


_install_dependency_stubs()

import replay_query as rq  # noqa: E402
import sandbox_replay as sr  # noqa: E402


def make_cards():
    cards = {}
    for cls in range(0, 8):
        for i in range(60):
            cid = f"{cls}{i:04d}"
            cards[cid] = {"id": cid, "name": f"卡{cls}-{i}",
                          "cost": 1 + i % 5, "class_id": cls,
                          "type": 1, "atk": 2, "hp": 2,
                          "keywords": []}
    return cards


def simple_policy(env, player):
    """確定性簡單策略：能打牌/攻擊就做，否則結束回合（同 test_step60）。"""
    mask = env.get_legal_mask()
    legal = [i for i in range(len(mask)) if mask[i] > 0]
    for action in legal:
        if action < 117 or 127 <= action <= 156:
            return action
    return 158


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


def _replay_dict(**overrides):
    base = {
        "id": "replay_x", "seed": 42, "a_is_first": True,
        "player_names": ["皇家冠軍", "巫師變體"],
        "outcome": 1, "winner_name": "皇家冠軍", "turns": 3,
        "recorded_at": "2026-12-13T10:00:00",
        "meta": {"round": 3, "agent_a_name": "皇家冠軍AI",
                 "agent_b_name": "巫師變體AI",
                 "featured_reason": "冠軍對局"},
        "initial": {"turn": 1, "active": 0, "players": [
            {"hp": 20, "cur_pp": 1, "max_pp": 1, "ep": 0, "sep": 0,
             "hand": [], "hand_count": 3, "board": [],
             "deck_count": 37, "graveyard": 0},
            {"hp": 20, "cur_pp": 0, "max_pp": 1, "ep": 0, "sep": 0,
             "hand": [], "hand_count": 4, "board": [],
             "deck_count": 36, "graveyard": 0}]},
        "steps": [
            {"index": 0, "turn": 1, "actor": 0,
             "actor_name": "皇家冠軍", "action": 158,
             "label": "結束回合", "illegal": False,
             "snapshot": {"turn": 1, "active": 1, "players": [
                 {"hp": 20, "cur_pp": 0, "max_pp": 1, "ep": 0,
                  "sep": 0, "hand": [], "hand_count": 3, "board": [],
                  "deck_count": 37, "graveyard": 0},
                 {"hp": 20, "cur_pp": 1, "max_pp": 1, "ep": 0,
                  "sep": 0, "hand": [], "hand_count": 4, "board": [],
                  "deck_count": 36, "graveyard": 0}]}},
            {"index": 1, "turn": 1, "actor": 1,
             "actor_name": "巫師變體", "action": 0,
             "label": "打出：卡1-0（1費）", "illegal": True,
             "snapshot": {"turn": 1, "active": 1, "players": [
                 {"hp": 20, "cur_pp": 1, "max_pp": 1, "ep": 0,
                  "sep": 0, "hand": [], "hand_count": 3, "board": [],
                  "deck_count": 37, "graveyard": 0},
                 {"hp": 19, "cur_pp": 0, "max_pp": 1, "ep": 0,
                  "sep": 0, "hand": [], "hand_count": 4, "board": [],
                  "deck_count": 36, "graveyard": 0}]}},
        ],
        "final": {"players": [{"hp": 20}, {"hp": 19}]},
    }
    base.update(overrides)
    return base


def _three_replays():
    return [
        _replay_dict(outcome=1, turns=10, steps=[{}] * 40,
                     recorded_at="2026-12-12T09:00:00"),
        _replay_dict(id="replay_y", outcome=-1, turns=20,
                     steps=[{}] * 60,
                     recorded_at="2026-12-13T10:00:00",
                     winner_name="巫師變體",
                     meta={"round": 3,
                           "agent_a_name": "皇家冠軍AI",
                           "agent_b_name": "巫師變體AI"}),
        _replay_dict(id="replay_z", outcome=0, turns=30,
                     steps=[{}] * 80,
                     recorded_at="2026-12-13T11:00:00",
                     winner_name=None,
                     meta={"round": 3,
                           "agent_a_name": "皇家冠軍AI",
                           "agent_b_name": "巫師變體AI"}),
    ]


class TestConvergenceFilterParity(unittest.TestCase):
    """P1-2：收斂後篩選結果與收斂前一致（舊 B 線預期值字面量）。"""

    def test_outcome_filter_matches_old_behavior(self):
        replays = [_replay_dict(outcome=1),
                   _replay_dict(id="replay_y", outcome=-1,
                                winner_name="巫師變體"),
                   _replay_dict(id="replay_z", outcome=0,
                                winner_name=None)]
        self.assertEqual(
            [r["id"] for r in cp.apply_replay_filter(
                replays, {"outcome": "a_win"})], ["replay_x"])
        self.assertEqual(
            [r["id"] for r in cp.apply_replay_filter(
                replays, {"outcome": "b_win"})], ["replay_y"])
        self.assertEqual(
            [r["id"] for r in cp.apply_replay_filter(
                replays, {"outcome": "draw"})], ["replay_z"])
        self.assertEqual(
            len(cp.apply_replay_filter(replays, {})), 3)
        missing = _replay_dict()
        del missing["outcome"]
        self.assertEqual(
            len(cp.apply_replay_filter(
                [missing], {"outcome": "draw"})), 1)
        self.assertEqual(
            len(cp.apply_replay_filter(
                [missing], {"outcome": "a_win"})), 0)

    def test_agent_substring_filter_kept(self):
        # 擇 B 線語義：子字串搜尋（A 線 agent_name 為精確比對，
        # UI 輸入框輸入部分名稱時不可改為精確比對）。
        replays = [_replay_dict(),
                   _replay_dict(
                       id="replay_y",
                       player_names=["妖精快攻", "死靈中速"],
                       meta={"round": 3,
                             "agent_a_name": "妖精快攻AI",
                             "agent_b_name": "死靈中速AI"})]
        self.assertEqual(
            len(cp.apply_replay_filter(
                replays, {"agent": "妖精"})), 1)
        self.assertEqual(
            len(cp.apply_replay_filter(
                replays, {"agent": "死靈中速"})), 1)
        self.assertEqual(
            len(cp.apply_replay_filter(
                replays, {"agent": "不存在"})), 0)
        # 精確比對會漏掉的部份名稱，子字串必須命中
        self.assertEqual(
            len(cp.apply_replay_filter(
                replays, {"agent": "皇家冠軍"})), 1)

    def test_turns_and_date_filter(self):
        replays = [_replay_dict(turns=8),
                   _replay_dict(id="replay_y", turns=12),
                   _replay_dict(id="replay_z", turns=20)]
        self.assertEqual(
            len(cp.apply_replay_filter(
                replays, {"min_turns": 12})), 2)
        self.assertEqual(
            len(cp.apply_replay_filter(
                replays, {"max_turns": 12})), 2)
        self.assertEqual(
            len(cp.apply_replay_filter(
                replays, {"min_turns": 10, "max_turns": 15})), 1)
        dated = [_replay_dict(recorded_at="2026-12-13T10:00:00"),
                 _replay_dict(id="replay_y",
                              recorded_at="2026-12-12T09:00:00")]
        self.assertEqual(
            len(cp.apply_replay_filter(
                dated, {"date": "2026-12-12"})), 1)
        self.assertEqual(
            len(cp.apply_replay_filter(
                dated, {"date": "2026-12-11"})), 0)

    def test_missing_turns_real_path_matches_old_summary_path(self):
        # 真實路徑：replay_summary 缺回合數視為 0；收斂後翻譯
        # 先補 0 再交 A 線，min_turns=99 時排除、無條件時保留。
        missing = _replay_dict()
        missing["turns"] = None
        self.assertEqual(
            len(cp.apply_replay_filter(
                [missing], {"min_turns": 99})), 0)
        self.assertEqual(
            len(cp.apply_replay_filter(
                [missing], {"min_turns": 0})), 1)
        self.assertEqual(
            len(cp.apply_replay_filter([missing], {})), 1)

    def test_filter_does_not_mutate_input(self):
        missing = _replay_dict()
        missing["turns"] = None
        replays = [missing, _replay_dict(id="replay_y", turns=5)]
        kept = cp.apply_replay_filter(
            replays, {"min_turns": 3})
        self.assertEqual(len(kept), 1)
        self.assertIsNone(replays[0]["turns"])
        self.assertEqual(len(replays), 2)


class TestConvergenceStatsParity(unittest.TestCase):
    """P1-2：收斂後統計文字與收斂前一致（舊 B 線預期字串字面量）。"""

    def test_stats_text_matches_old_format(self):
        text = cp.format_replay_stats(_three_replays())
        self.assertIn("回放統計（共 3 局）：", text)
        self.assertIn("勝負：A 勝 1／B 勝 1／和局 1", text)
        self.assertIn("A 勝率 50.0%", text)
        self.assertIn("已判定 2 局", text)
        self.assertIn("平均回合數 20.0／平均步數 60.0", text)
        self.assertIn("精選對局 1 局", text)
        self.assertIn("日期範圍 2026-12-12 ~ 2026-12-13", text)

    def test_stats_empty_and_no_decided(self):
        self.assertIn("無資料", cp.format_replay_stats([]))
        text = cp.format_replay_stats([_replay_dict(outcome=0)])
        self.assertIn("A 勝率 無資料", text)
        self.assertIn("和局 1", text)

    def test_stats_aggregates_come_from_replay_query(self):
        replays = _three_replays()
        agg = rq.summarize_replays(replays)
        self.assertEqual(agg["total"], 3)
        self.assertEqual(agg["draws"], 1)
        self.assertEqual(agg["avg_turns"], 20.0)
        self.assertEqual(agg["avg_steps"], 60.0)
        text = cp.format_replay_stats(replays)
        self.assertIn(f"共 {agg['total']} 局", text)
        self.assertIn(f"平均回合數 {agg['avg_turns']:.1f}", text)
        self.assertIn(f"平均步數 {agg['avg_steps']:.1f}", text)


class TestConvergenceTimelineParity(unittest.TestCase):
    """P1-2：收斂後時間線文字與收斂前一致；已錄製事件以子行顯示。"""

    def test_timeline_text_matches_old_format(self):
        replay = _replay_dict()
        text = cp.format_replay_timeline(replay, current_index=1)
        self.assertIn("事件時間線（共 2 步）：", text)
        self.assertIn("▶ 第 2/2 步・回合 1・巫師變體："
                      "打出：卡1-0（1費）（非法，未執行）", text)
        self.assertIn("  第 1/2 步・回合 1・皇家冠軍：結束回合",
                      text)
        short = cp.format_replay_timeline(
            replay, current_index=-1, max_lines=1)
        self.assertIn("以下省略 1 步", short)
        self.assertIn("無資料",
                      cp.format_replay_timeline({"steps": []}))

    def test_recorded_events_show_as_sub_lines(self):
        replay = _replay_dict()
        step0 = copy.deepcopy(replay["steps"][0])
        step0["events"] = [
            {"kind": "crest_trigger",
             "text": "紋章：威武行軍 觸發：出牌時召喚勇烈の兵士",
             "card_name": "威武行軍"},
            {"kind": "damage_source",
             "text": "傷害來源：威武行軍", "value": -2}]
        replay["steps"][0] = step0
        timeline = rq.replay_event_timeline(replay)
        self.assertFalse(timeline["derived_only"])
        self.assertEqual(timeline["recorded_events"], 2)
        kinds = [e["kind"] for e in timeline["events"]]
        self.assertIn("crest_trigger", kinds)
        self.assertIn("damage_source", kinds)
        text = cp.format_replay_timeline(replay, current_index=0)
        self.assertIn("▶ 第 1/2 步", text)
        self.assertIn("└ 紋章：威武行軍 觸發：出牌時召喚勇烈の兵士",
                      text)
        self.assertIn("└ 傷害來源：威武行軍", text)

    def test_old_format_timeline_without_events_unchanged(self):
        # 舊格式（無 events 欄位）：維持快照差分推導為備援，
        # 不崩潰、無已錄製事件、UI 時間線無子行。
        replay = _replay_dict()
        for step in replay["steps"]:
            self.assertNotIn("events", step)
        timeline = rq.replay_event_timeline(replay)
        self.assertTrue(timeline["derived_only"])
        self.assertEqual(timeline["recorded_events"], 0)
        text = cp.format_replay_timeline(replay, current_index=-1)
        self.assertNotIn("└", text)
        self.assertIn("事件時間線（共 2 步）：", text)


class TestTurnJumpUI(unittest.TestCase):
    """P1-4：跳至指定回合 UI 入口。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.panel = cp.ControlPanel(
            base_dir=self.tmp.name, deck_manager=FakeManager(),
            auto_check_update=False)

    def _seed_one_real_replay(self):
        cards = make_cards()
        deck_a = [f"1{i % 20:04d}" for i in range(40)]
        deck_b = [f"2{i % 20:04d}" for i in range(40)]
        outcome, replay = sr.record_game(
            deck_a, deck_b, cards, simple_policy,
            a_is_first=True, seed=42,
            meta={"player_names": ["皇家冠軍", "巫師變體"],
                  "round": 3, "featured": True,
                  "featured_reason": "冠軍對局",
                  "agent_a_id": "a1", "agent_b_id": "b1",
                  "agent_a_name": "皇家冠軍AI",
                  "agent_b_name": "巫師變體AI",
                  "cr_a": 1300, "cr_b": 1100})
        replay["recorded_at"] = "2026-12-13T10:00:00"
        sr.append_replays([replay], base_dir=self.tmp.name)
        return outcome, replay

    def test_jump_to_turn_moves_to_turn_first_step(self):
        _outcome, replay = self._seed_one_real_replay()
        total = len(replay["steps"])
        self.assertGreater(total, 0)
        self.panel.refresh_sandbox_replays()
        turns = sorted({s["turn"] for s in replay["steps"]})
        self.assertGreaterEqual(len(turns), 2)
        target_turn = turns[1]
        first_index = next(
            i for i, s in enumerate(replay["steps"])
            if s["turn"] == target_turn)
        self.panel.sandbox_replay_jump_turn_input.setText(
            str(target_turn))
        self.panel._on_sandbox_replay_jump_to_turn()
        self.assertEqual(
            self.panel.sandbox_replay_position_label.text(),
            f"第 {first_index + 1}/{total} 步")
        self.assertEqual(self.panel._sandbox_replay_index, first_index)

    def test_jump_to_turn_beyond_last_clamps_with_note(self):
        _outcome, replay = self._seed_one_real_replay()
        total = len(replay["steps"])
        last_turn = max(s["turn"] for s in replay["steps"])
        self.panel.refresh_sandbox_replays()
        self.panel.sandbox_replay_jump_turn_input.setText("9999")
        self.panel._on_sandbox_replay_jump_to_turn()
        self.assertEqual(
            self.panel._sandbox_replay_index, total - 1)
        label = self.panel.sandbox_replay_position_label.text()
        self.assertIn(f"第 {total}/{total} 步", label)
        self.assertIn("超出範圍", label)
        self.assertIn(f"最後回合 {last_turn}", label)

    def test_jump_to_turn_invalid_goes_to_opening(self):
        self._seed_one_real_replay()
        self.panel.refresh_sandbox_replays()
        self.panel.sandbox_replay_jump_turn_input.setText("abc")
        self.panel._on_sandbox_replay_jump_to_turn()
        self.assertEqual(
            self.panel.sandbox_replay_position_label.text(), "開局")
        self.assertEqual(self.panel._sandbox_replay_index, -1)

    def test_jump_to_turn_first_turn_goes_to_opening(self):
        self._seed_one_real_replay()
        self.panel.refresh_sandbox_replays()
        self.panel.sandbox_replay_jump_turn_input.setText("1")
        self.panel._on_sandbox_replay_jump_to_turn()
        self.assertEqual(
            self.panel.sandbox_replay_position_label.text(), "開局")


class TestExportUI(unittest.TestCase):
    """P1-3：單局回放匯出 UI 入口。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.panel = cp.ControlPanel(
            base_dir=self.tmp.name, deck_manager=FakeManager(),
            auto_check_update=False)

    def test_export_json_matches_replay_query(self):
        replay = _replay_dict()
        path = os.path.join(self.tmp.name, "out.json")
        ok, message = cp.export_replay_to_path(replay, path, "json")
        self.assertTrue(ok)
        self.assertIn(path, message)
        with open(path, encoding="utf-8") as f:
            loaded = json.load(f)
        self.assertEqual(loaded, replay)
        self.assertEqual(
            open(path, encoding="utf-8").read(),
            rq.export_replay_json(replay))

    def test_export_text_matches_replay_query(self):
        replay = _replay_dict()
        path = os.path.join(self.tmp.name, "out.txt")
        ok, message = cp.export_replay_to_path(replay, path, "text")
        self.assertTrue(ok)
        self.assertIn("文字版", message)
        with open(path, encoding="utf-8") as f:
            content = f.read()
        self.assertEqual(content, rq.export_replay_text(replay))
        self.assertIn("皇家冠軍 vs 巫師變體", content)

    def test_export_no_replay_reports_without_crash(self):
        ok, message = cp.export_replay_to_path({}, "/tmp/x.json")
        self.assertFalse(ok)
        self.assertIn("尚無對局可匯出", message)
        # UI handler：無對局時在明細框明示、不崩潰
        self.assertIsNone(
            self.panel._on_export_sandbox_replay("json"))
        self.assertIn("尚無對局可匯出",
                      self.panel.sandbox_replay_box.toPlainText())

    def test_export_invalid_format_reports_failure(self):
        replay = _replay_dict()
        ok, message = cp.export_replay_to_path(
            replay, os.path.join(self.tmp.name, "out.yaml"), "yaml")
        self.assertFalse(ok)
        self.assertIn("匯出失敗", message)

    def test_export_handler_cancel_is_noop(self):
        # 檔案對話框在 stub 下無回傳（取消）：不寫檔、不崩潰。
        cards = make_cards()
        deck_a = [f"1{i % 20:04d}" for i in range(40)]
        deck_b = [f"2{i % 20:04d}" for i in range(40)]
        _outcome, replay = sr.record_game(
            deck_a, deck_b, cards, simple_policy,
            a_is_first=True, seed=42,
            meta={"player_names": ["皇家冠軍", "巫師變體"]})
        sr.append_replays([replay], base_dir=self.tmp.name)
        self.panel.refresh_sandbox_replays()
        before = self.panel.sandbox_replay_box.toPlainText()
        self.assertIsNone(
            self.panel._on_export_sandbox_replay("json"))
        self.assertEqual(
            self.panel.sandbox_replay_box.toPlainText(), before)


class TestShowcaseDoesNotClobberLog(unittest.TestCase):
    """P1-7：現場推演結果寫入專用框，推演紀錄不被洗掉。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.panel = cp.ControlPanel(
            base_dir=self.tmp.name, deck_manager=FakeManager(),
            auto_check_update=False)

    def test_showcase_done_writes_dedicated_box_not_log(self):
        cards = make_cards()
        deck_a = [f"1{i % 20:04d}" for i in range(40)]
        deck_b = [f"2{i % 20:04d}" for i in range(40)]
        _outcome, replay = sr.record_game(
            deck_a, deck_b, cards, simple_policy,
            a_is_first=True, seed=42,
            meta={"player_names": ["皇家冠軍", "巫師變體"]})
        replay["id"] = "replay_showcase"
        sentinel = "淘汰紀錄：XXX 填補紀錄：YYY"
        self.panel.sandbox_log_box.setPlainText(sentinel)
        result = self.panel._on_sandbox_showcase_done(
            {"ok": True, "replay": replay,
             "text": "現場推演完成：皇家冠軍勝"})
        self.assertEqual(
            self.panel.sandbox_log_box.toPlainText(), sentinel)
        self.assertIn("現場推演完成：皇家冠軍勝",
                      self.panel.sandbox_showcase_box.toPlainText())
        self.assertEqual(self.panel._sandbox_replay, replay)
        self.assertIsNotNone(result)

    def test_showcase_failure_still_reports_in_replay_box(self):
        self.panel.sandbox_log_box.setPlainText("淘汰紀錄：ZZZ")
        self.panel._on_sandbox_showcase_done(
            {"ok": False, "replay": None,
             "text": "現場推演未完成：卡池缺失"})
        self.assertEqual(
            self.panel.sandbox_log_box.toPlainText(), "淘汰紀錄：ZZZ")
        self.assertIn("現場推演未完成",
                      self.panel.sandbox_replay_box.toPlainText())


class TestRecordFormatV2(unittest.TestCase):
    """P1-8：錄製格式 v2（deck_ids／effects_v2／每步 events）。"""

    def test_record_game_writes_v2_fields(self):
        cards = make_cards()
        deck_a = [f"1{i % 20:04d}" for i in range(40)]
        deck_b = [f"2{i % 20:04d}" for i in range(40)]
        _outcome, replay = sr.record_game(
            deck_a, deck_b, cards, simple_policy,
            a_is_first=True, seed=42,
            meta={"player_names": ["皇家冠軍", "巫師變體"]})
        self.assertEqual(replay["version"], 2)
        self.assertEqual(replay["deck_ids"],
                         {"a": deck_a, "b": deck_b})
        self.assertGreater(len(replay["steps"]), 0)
        for step in replay["steps"]:
            self.assertIn("events", step)
            self.assertEqual(step["events"], [])
        # 假卡無 effects_v2、無紋章：對照表為空 dict，不補假值
        self.assertEqual(replay["effects_v2"],
                         {"amulets": {}, "emblems": {}})

    def test_save_load_round_trip_keeps_v2_fields(self):
        cards = make_cards()
        deck_a = [f"1{i % 20:04d}" for i in range(40)]
        deck_b = [f"2{i % 20:04d}" for i in range(40)]
        _outcome, replay = sr.record_game(
            deck_a, deck_b, cards, simple_policy,
            a_is_first=True, seed=42,
            meta={"player_names": ["皇家冠軍", "巫師變體"]})
        with tempfile.TemporaryDirectory() as tmp:
            sr.append_replays([replay], base_dir=tmp)
            loaded = sr.load_replays(base_dir=tmp)
        self.assertEqual(len(loaded), 1)
        back = loaded[0]
        self.assertEqual(back["version"], 2)
        self.assertEqual(back["deck_ids"],
                         {"a": deck_a, "b": deck_b})
        self.assertEqual(back["effects_v2"],
                         {"amulets": {}, "emblems": {}})
        self.assertTrue(all("events" in s
                            for s in back["steps"]))

    def test_old_v1_replay_reads_without_events(self):
        # 舊格式（v1）：無 deck_ids／effects_v2／events，
        # 讀取不得崩潰、時間線維持快照差分推導。
        replay = _replay_dict()
        replay["version"] = 1
        for key in ("deck_ids", "effects_v2"):
            replay.pop(key, None)
        for step in replay["steps"]:
            step.pop("events", None)
        timeline = rq.replay_event_timeline(replay)
        self.assertTrue(timeline["derived_only"])
        self.assertEqual(timeline["recorded_events"], 0)
        self.assertEqual(timeline["total_steps"], 2)
        text = cp.format_replay_timeline(replay, current_index=-1)
        self.assertIn("事件時間線（共 2 步）：", text)
        # 匯出亦不得崩潰
        self.assertIn("皇家冠軍",
                      rq.export_replay_json(replay))
        self.assertIn("未記錄（儲存格式無此欄位",
                      rq.export_replay_text(replay))

    def test_effects_v2_table_lookup_shape(self):
        # 讀取端：effects_v2 對照表以 card_id（護符）／名稱
        # （紋章）查效果；缺表時視為無資料，不編造。
        replay = _replay_dict()
        replay["version"] = 2
        replay["effects_v2"] = {
            "amulets": {"10701310": {"branches": []}},
            "emblems": {"紋章：威武行軍": {"branches": []}}}
        table = replay.get("effects_v2") or {}
        self.assertEqual(
            (table.get("amulets") or {}).get("10701310"),
            {"branches": []})
        self.assertEqual(
            (table.get("emblems") or {}).get("紋章：威武行軍"),
            {"branches": []})
        self.assertIsNone(
            (table.get("amulets") or {}).get("不存在的卡"))
        old = _replay_dict()
        old.pop("effects_v2", None)
        self.assertEqual((old.get("effects_v2") or {}), {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
