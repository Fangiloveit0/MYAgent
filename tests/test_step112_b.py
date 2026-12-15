"""Step112 B 線測試：回放檢核 UI——對局清單篩選（勝負／智能體／
回合數／日期）、快進／快退／跳至指定步數、事件時間線、單局摘要
與回放統計（Qt stub，寫法同 test_step108_b2）。

Step114 D 收斂：B 線內聯純函式已刪除，篩選／統計／時間線
改由 replay_query.py 為單一來源；本檔純函式測試改測收斂後
的 UI 入口（apply_replay_filter／format_replay_stats／
format_replay_timeline），等價性斷言見 tests/test_step114_d.py。

覆蓋：純函式 apply_replay_filter / format_replay_stats /
format_replay_timeline / format_replay_match_summary /
normalize_replay_outcome_filter；UI 接線（篩選列套用與清除、
快進快退夾住、跳轉、摘要與時間線框隨步驟更新）。

注意 Step 110 教訓：假 widget 的 __getattr__ 對底線開頭名稱
必須 raise AttributeError，不可回 no-op lambda，否則
getattr(obj, "_xxx", 預設值) 會拿到 lambda 而非預設值。
執行：python3 tests/test_step112_b.py（在 step112/ 目錄下）
"""
import copy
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
    # 只補缺口、不覆寫（同 test_step108_b2）：共用 stub
    #（test_step1 完整版）已存在時 setdefault 原樣保留；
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


class TestReplayFilterPure(unittest.TestCase):
    def test_outcome_filter(self):
        replays = [_replay_dict(outcome=1),
                   _replay_dict(id="replay_y", outcome=-1,
                                winner_name="巫師變體"),
                   _replay_dict(id="replay_z", outcome=0,
                                winner_name=None)]
        self.assertEqual(
            len(cp.apply_replay_filter(
                replays, {"outcome": "a_win"})), 1)
        self.assertEqual(
            len(cp.apply_replay_filter(
                replays, {"outcome": "b_win"})), 1)
        self.assertEqual(
            len(cp.apply_replay_filter(
                replays, {"outcome": "draw"})), 1)
        self.assertEqual(
            len(cp.apply_replay_filter(replays, {})), 3)
        # 勝負缺失視為和局（與 replay_summary 預設一致）
        missing = _replay_dict()
        del missing["outcome"]
        self.assertEqual(
            len(cp.apply_replay_filter(
                [missing], {"outcome": "draw"})), 1)
        self.assertEqual(
            len(cp.apply_replay_filter(
                [missing], {"outcome": "a_win"})), 0)

    def test_agent_filter_matches_agent_and_player_names(self):
        replays = [_replay_dict(),
                   _replay_dict(
                       id="replay_y",
                       player_names=["妖精快攻", "死靈中速"],
                       meta={"round": 3,
                             "agent_a_name": "妖精快攻AI",
                             "agent_b_name": "死靈中速AI",
                             "featured_reason": "冠軍對局"})]
        self.assertEqual(
            len(cp.apply_replay_filter(
                replays, {"agent": "妖精"})), 1)
        # 不分大小寫、對玩家名亦可
        self.assertEqual(
            len(cp.apply_replay_filter(
                replays, {"agent": "死靈中速"})), 1)
        self.assertEqual(
            len(cp.apply_replay_filter(
                replays, {"agent": "不存在"})), 0)

    def test_turns_range_filter(self):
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
        # 回合數缺失：真實路徑經 replay_summary 視為 0，
        # 故 min_turns=99 時排除（與收斂前 filter_replays
        # 行為一致；舊摘要層「缺失不排除」斷言測的是
        # 摘要 dict 缺鍵的不可達路徑，收斂後不再保留）。
        missing = _replay_dict()
        missing["turns"] = None
        self.assertEqual(
            len(cp.apply_replay_filter(
                [missing], {"min_turns": 99})), 0)
        self.assertEqual(
            len(cp.apply_replay_filter([missing], {})), 1)

    def test_date_filter_prefix(self):
        replays = [_replay_dict(recorded_at="2026-12-13T10:00:00"),
                   _replay_dict(id="replay_y",
                                recorded_at="2026-12-12T09:00:00")]
        self.assertEqual(
            len(cp.apply_replay_filter(
                replays, {"date": "2026-12-12"})), 1)
        self.assertEqual(
            len(cp.apply_replay_filter(
                replays, {"date": "2026-12-13"})), 1)
        self.assertEqual(
            len(cp.apply_replay_filter(
                replays, {"date": "2026-12-11"})), 0)

    def test_filter_replays_uses_backend_summaries(self):
        replays = [_replay_dict(outcome=1),
                   _replay_dict(id="replay_y", outcome=-1,
                                winner_name="巫師變體")]
        kept = cp.apply_replay_filter(replays, {"outcome": "b_win"})
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["id"], "replay_y")
        self.assertEqual(len(cp.apply_replay_filter(replays, {})), 2)

    def test_format_replay_stats_counts_and_averages(self):
        replays = [
            _replay_dict(outcome=1, turns=10,
                         steps=[{}] * 40,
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
        text = cp.format_replay_stats(replays)
        self.assertIn("共 3 局", text)
        self.assertIn("A 勝 1／B 勝 1／和局 1", text)
        self.assertIn("A 勝率 50.0%", text)
        self.assertIn("平均回合數 20.0", text)
        self.assertIn("平均步數 60.0", text)
        self.assertIn("精選對局 1 局", text)
        self.assertIn("2026-12-12 ~ 2026-12-13", text)

    def test_format_replay_stats_empty_and_no_decided(self):
        self.assertIn("無資料", cp.format_replay_stats([]))
        text = cp.format_replay_stats([_replay_dict(outcome=0)])
        self.assertIn("A 勝率 無資料", text)

    def test_timeline_format_marks_current(self):
        replay = _replay_dict()
        text = cp.format_replay_timeline(replay, current_index=1)
        self.assertIn("事件時間線（共 2 步）", text)
        self.assertIn("▶ 第 2/2 步", text)
        self.assertIn("（非法，未執行）", text)
        self.assertIn("結束回合", text)
        # 截斷註明省略步數
        short = cp.format_replay_timeline(
            replay, current_index=-1, max_lines=1)
        self.assertIn("以下省略 1 步", short)
        self.assertIn("無資料",
                      cp.format_replay_timeline({"steps": []}))

    def test_match_summary_missing_fields_show_no_data(self):
        self.assertIn("無資料", cp.format_replay_match_summary({}))
        replay = _replay_dict()
        text = cp.format_replay_match_summary(replay)
        self.assertIn("勝者：皇家冠軍", text)
        self.assertIn("回合數：3", text)
        self.assertIn("終局血量：皇家冠軍 20／巫師變體 19", text)
        self.assertIn("精選原因：冠軍對局", text)
        self.assertIn("錄製時間：2026-12-13T10:00:00", text)
        no_final = _replay_dict()
        del no_final["final"]
        self.assertIn("終局血量：無資料",
                      cp.format_replay_match_summary(no_final))

    def test_normalize_outcome_filter(self):
        self.assertEqual(
            cp.normalize_replay_outcome_filter("A 勝"), "a_win")
        self.assertEqual(
            cp.normalize_replay_outcome_filter("B 勝"), "b_win")
        self.assertEqual(
            cp.normalize_replay_outcome_filter("和局"), "draw")
        self.assertEqual(
            cp.normalize_replay_outcome_filter("a_win"), "a_win")
        self.assertIsNone(cp.normalize_replay_outcome_filter("全部"))
        self.assertIsNone(cp.normalize_replay_outcome_filter(""))
        self.assertIsNone(cp.normalize_replay_outcome_filter(None))
        self.assertIsNone(cp.normalize_replay_outcome_filter("bogus"))

    def test_amulet_and_emblem_text(self):
        self.assertEqual(
            cp.ControlPanel._amulet_text(
                {"short_name": "海賊旗", "countdown": None}),
            "海賊旗")
        self.assertEqual(
            cp.ControlPanel._amulet_text(
                {"short_name": "月影指環", "countdown": 3}),
            "月影指環（倒數 3）")
        self.assertEqual(
            cp.ControlPanel._emblem_text(
                {"short_name": "威武行軍", "countdown": 2}),
            "威武行軍（倒數 2）")
        # 線F253：sim name 含單層前綴、舊回放雙層，顯示裸名
        # （呼叫端組「紋章：」標籤，不出現雙重前綴）
        self.assertEqual(
            cp.ControlPanel._emblem_text(
                {"name": "紋章：扭轉厄運‧格莫瑞",
                 "countdown": None}),
            "扭轉厄運‧格莫瑞")
        self.assertEqual(
            cp.ControlPanel._emblem_text(
                {"short_name": "紋章：紋章：扭轉厄運‧格莫瑞",
                 "countdown": 1}),
            "扭轉厄運‧格莫瑞（倒數 1）")
        self.assertEqual(
            cp.ControlPanel._emblem_text({}), "紋章")
        self.assertEqual(
            cp.ControlPanel._amulet_text({}), "護符")


class TestReplay112BUI(unittest.TestCase):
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
                  "featured_reason": "冠軍對局（皇家冠軍 為職業第1名）",
                  "agent_a_id": "a1", "agent_b_id": "b1",
                  "agent_a_name": "皇家冠軍AI",
                  "agent_b_name": "巫師變體AI",
                  "cr_a": 1300, "cr_b": 1100})
        if outcome == 0:
            # Step115 D：seed=42 的真實對局以回合上限和局收場
            #（outcome 0；sim TURN_LIMIT=25，未分勝負即判和，
            # 見 module_2_simulator.TURN_LIMIT／record_game）。
            # 勝負篩選測試需要一勝一負的資料對，故把第一局的
            # 勝負欄位固定為 A 勝（僅供篩選覆蓋，不作對局內容
            # 斷言；第二局改寫勝負的做法相同，見 _seed_two_replays）。
            outcome = 1
            replay["outcome"] = 1
            replay["winner_name"] = replay["player_names"][0]
        replay["recorded_at"] = "2026-12-13T10:00:00"
        sr.append_replays([replay], base_dir=self.tmp.name)
        return outcome, replay

    def _seed_two_replays(self):
        outcome, replay = self._seed_one_real_replay()
        # 第二局：由第一局複製並改寫摘要欄位（步驟共用，僅供篩選
        # 覆蓋；勝負/智能體/日期改寫後與快照不一致，不作對局
        # 內容斷言）。
        second = copy.deepcopy(replay)
        second.pop("id", None)
        second["outcome"] = -1 if outcome == 1 else 1
        second["winner_name"] = (
            "巫師變體" if outcome == 1 else "皇家冠軍")
        second["meta"] = dict(replay.get("meta") or {})
        second["meta"]["agent_a_name"] = "妖精快攻AI"
        second["meta"]["agent_b_name"] = "死靈中速AI"
        second["recorded_at"] = "2026-12-12T09:00:00"
        sr.append_replays([second], base_dir=self.tmp.name)
        return outcome, replay, second

    def _set_combo_by_data(self, combo, data):
        for index, (_label, item_data) in enumerate(
                combo.combo_items):
            if item_data == data:
                combo.setCurrentIndex(index)
                return
        raise AssertionError(f"combo 無此 data：{data!r}")

    def test_filter_and_navigation_widgets_exist(self):
        for attr in ("sandbox_replay_filter_outcome",
                     "sandbox_replay_filter_agent",
                     "sandbox_replay_filter_min_turns",
                     "sandbox_replay_filter_max_turns",
                     "sandbox_replay_filter_date",
                     "sandbox_replay_filter_btn",
                     "sandbox_replay_filter_clear_btn",
                     "sandbox_replay_rewind_btn",
                     "sandbox_replay_ffwd_btn",
                     "sandbox_replay_jump_input",
                     "sandbox_replay_jump_btn",
                     "sandbox_replay_jump_turn_input",
                     "sandbox_replay_jump_turn_btn",
                     "sandbox_replay_export_json_btn",
                     "sandbox_replay_export_text_btn",
                     "sandbox_showcase_box",
                     "sandbox_replay_summary_box",
                     "sandbox_replay_timeline_box"):
            self.assertTrue(hasattr(self.panel, attr), attr)
        self.assertEqual(
            self.panel.sandbox_replay_ffwd_btn.text(), "快進 10 步")
        self.assertEqual(
            self.panel.sandbox_replay_rewind_btn.text(), "快退 10 步")
        self.assertEqual(
            self.panel.sandbox_replay_jump_btn.text(), "跳至該步")
        self.assertEqual(
            self.panel.sandbox_replay_jump_turn_btn.text(),
            "跳至該回合")
        self.assertEqual(
            self.panel.sandbox_replay_export_json_btn.text(),
            "匯出本局（JSON）")
        self.assertEqual(
            self.panel.sandbox_replay_export_text_btn.text(),
            "匯出本局（文字）")
        # 尚無回放時摘要/時間線明示無資料，不編造
        self.assertIn("無資料", self.panel.sandbox_replay_summary_box
                      .toPlainText())
        self.assertIn("無資料", self.panel.sandbox_replay_timeline_box
                      .toPlainText())

    def test_apply_outcome_filter_narrows_selector_and_clear_restores(self):
        outcome, _replay, _second = self._seed_two_replays()
        self.panel.refresh_sandbox_replays()
        self.assertEqual(len(self.panel._sandbox_replays), 2)
        # 只留第一局的勝負（第二局勝負相反）
        want = "a_win" if outcome == 1 else "b_win"
        self._set_combo_by_data(
            self.panel.sandbox_replay_filter_outcome, want)
        self.panel._on_apply_replay_filter()
        self.assertEqual(len(self.panel._sandbox_replays), 1)
        self.assertEqual(len(
            self.panel.sandbox_replay_selector.combo_items), 1)
        self.assertIn("共 1 局", self.panel.sandbox_replay_summary_box
                      .toPlainText())
        # 反向勝負只留第二局
        other = "b_win" if want == "a_win" else "a_win"
        self._set_combo_by_data(
            self.panel.sandbox_replay_filter_outcome, other)
        self.panel._on_apply_replay_filter()
        self.assertEqual(len(self.panel._sandbox_replays), 1)
        self.assertIn("妖精快攻AI", self.panel._sandbox_replays[0]
                      .get("meta", {}).get("agent_a_name", ""))
        # 清除還原全部
        self.panel._on_clear_replay_filter()
        self.assertEqual(len(self.panel._sandbox_replays), 2)
        self.assertEqual(self.panel._replay_filter, {})

    def test_filter_by_agent_turns_and_date(self):
        _outcome, replay, _second = self._seed_two_replays()
        self.panel.refresh_sandbox_replays()
        self.panel.sandbox_replay_filter_agent.setText("妖精快攻")
        self.panel._on_apply_replay_filter()
        self.assertEqual(len(self.panel._sandbox_replays), 1)
        self.assertEqual(
            self.panel._sandbox_replays[0].get("recorded_at"),
            "2026-12-12T09:00:00")
        self.panel._on_clear_replay_filter()
        self.panel.sandbox_replay_filter_date.setText("2026-12-13")
        self.panel._on_apply_replay_filter()
        self.assertEqual(len(self.panel._sandbox_replays), 1)
        self.assertEqual(
            self.panel._sandbox_replays[0].get("recorded_at"),
            "2026-12-13T10:00:00")
        self.panel._on_clear_replay_filter()
        turns = int(replay["turns"])
        self.panel.sandbox_replay_filter_min_turns.setText(
            str(turns + 1))
        self.panel._on_apply_replay_filter()
        self.assertEqual(len(self.panel._sandbox_replays), 0)
        self.assertIn("無資料", self.panel.sandbox_replay_summary_box
                      .toPlainText())
        self.panel._on_clear_replay_filter()
        self.panel.sandbox_replay_filter_max_turns.setText(str(turns))
        self.panel._on_apply_replay_filter()
        self.assertEqual(len(self.panel._sandbox_replays), 2)

    def test_invalid_filter_input_is_ignored(self):
        self._seed_two_replays()
        self.panel.refresh_sandbox_replays()
        self.panel.sandbox_replay_filter_min_turns.setText("abc")
        self.panel.sandbox_replay_filter_max_turns.setText("")
        self.panel._on_apply_replay_filter()
        self.assertEqual(len(self.panel._sandbox_replays), 2)

    def test_jump_and_fast_forward_clamp(self):
        _outcome, replay = self._seed_one_real_replay()
        total = len(replay["steps"])
        self.assertGreater(total, 0)
        self.panel.refresh_sandbox_replays()
        self.assertEqual(
            self.panel.sandbox_replay_position_label.text(), "開局")
        # 跳至第 3 步（總步數不足時夾住在結局）
        step = min(3, total)
        self.panel.sandbox_replay_jump_input.setText("3")
        self.panel._on_sandbox_replay_jump()
        self.assertEqual(
            self.panel.sandbox_replay_position_label.text(),
            f"第 {step}/{total} 步")
        self.assertIn(f"▶ 第 {step}/",
                      self.panel.sandbox_replay_timeline_box
                      .toPlainText())
        # 快進 10 步（超界夾住在結局）
        step = min(step + 10, total)
        self.panel._on_sandbox_replay_step(10)
        self.assertEqual(
            self.panel.sandbox_replay_position_label.text(),
            f"第 {step}/{total} 步")
        # 快退 10 步（退到開局前夾住在開局）
        back_index = step - 1 - 10
        self.panel._on_sandbox_replay_step(-10)
        if back_index < 0:
            self.assertEqual(
                self.panel.sandbox_replay_position_label.text(),
                "開局")
        else:
            self.assertEqual(
                self.panel.sandbox_replay_position_label.text(),
                f"第 {back_index + 1}/{total} 步")
        # 超界跳轉夾住在結局
        self.panel.sandbox_replay_jump_input.setText("9999")
        self.panel._on_sandbox_replay_jump()
        self.assertEqual(
            self.panel.sandbox_replay_position_label.text(),
            f"第 {total}/{total} 步")
        self.assertIn("對局結束",
                      self.panel.sandbox_replay_box.toPlainText())
        # 快進已在結局不越界；跳 0 回開局
        self.panel._on_sandbox_replay_step(10)
        self.assertEqual(
            self.panel.sandbox_replay_position_label.text(),
            f"第 {total}/{total} 步")
        self.panel.sandbox_replay_jump_input.setText("0")
        self.panel._on_sandbox_replay_jump()
        self.assertEqual(
            self.panel.sandbox_replay_position_label.text(), "開局")
        # 非數字跳轉視為開局
        self.panel.sandbox_replay_jump_input.setText("abc")
        self.panel._on_sandbox_replay_jump()
        self.assertEqual(
            self.panel.sandbox_replay_position_label.text(), "開局")

    def test_timeline_and_summary_boxes_update_on_step(self):
        _outcome, replay = self._seed_one_real_replay()
        total = len(replay["steps"])
        self.panel.refresh_sandbox_replays()
        summary = self.panel.sandbox_replay_summary_box.toPlainText()
        self.assertIn("回放統計（共 1 局）", summary)
        self.assertIn("勝者：", summary)
        self.assertIn("錄製時間：2026-12-13T10:00:00", summary)
        timeline = self.panel.sandbox_replay_timeline_box.toPlainText()
        self.assertIn(f"事件時間線（共 {total} 步）", timeline)
        self.panel._on_sandbox_replay_step(1)
        timeline = self.panel.sandbox_replay_timeline_box.toPlainText()
        self.assertIn("▶ 第 1/", timeline)
        summary = self.panel.sandbox_replay_summary_box.toPlainText()
        self.assertIn("回放統計（共 1 局）", summary)

    def test_board_renders_amulet_and_emblem_rows(self):
        # A 線 view model 的護符／紋章欄位要畫在戰場面板上；
        # 舊回放無此鍵時不顯示（見 _replay_dict 無護符/紋章）。
        replay = _replay_dict()
        replay["initial"]["players"][0]["amulets"] = [
            {"name": "海賊旗", "countdown": None}]
        replay["initial"]["players"][0]["emblems"] = [
            {"name": "威武行軍", "countdown": 2}]
        replay["initial"]["players"][1]["emblems"] = [
            {"name": "理想鄉", "countdown": None}]
        sr.append_replays([replay], base_dir=self.tmp.name)
        self.panel.refresh_sandbox_replays()
        texts = " ".join(self.panel._sandbox_board_texts)
        self.assertIn("護符：海賊旗", texts)
        self.assertIn("紋章：威武行軍（倒數 2）", texts)
        self.assertIn("紋章：理想鄉", texts)
        # 明細框（A 線 _snapshot_lines）同樣有護符/紋章
        detail = self.panel.sandbox_replay_box.toPlainText()
        self.assertIn("海賊旗", detail)
        self.assertIn("威武行軍", detail)

    def test_board_without_amulet_emblem_shows_no_extra_row(self):
        replay = _replay_dict()
        sr.append_replays([replay], base_dir=self.tmp.name)
        self.panel.refresh_sandbox_replays()
        texts = " ".join(self.panel._sandbox_board_texts)
        self.assertNotIn("護符：", texts)
        self.assertNotIn("紋章：", texts)


if __name__ == "__main__":
    unittest.main(verbosity=2)
