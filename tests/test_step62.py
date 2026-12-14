"""Step62 測試：回放仿遊戲畫面展示（重要訊息即可）。

覆蓋：資料保留上限（append log/jsonl 輪替、封存與演進
變體只留最新 N 份、天梯對手條目上限）、
replay_board_view view model（對手在上/我方在下、
主戰者血量/PP/EP/SEP 圓點、場上從者卡片攻防/關鍵字/
受傷/可攻擊、手牌列費用/可打出亮框/截斷、回合與動作/
變化/結局勝者、空回放）、UI 同一沙盒分頁戰場面板逐步
繪製（開局/下一步/結局、尚無回放佔位、QSS 遊戲版面）。
執行：python3 tests/test_step62.py（在 step62/ 目錄下）
"""
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)


def _install_dependency_stubs():
    for name in ("cv2", "httpx", "imagehash", "keyboard"):
        sys.modules.setdefault(name, types.ModuleType(name))
    pil = types.ModuleType("PIL")
    pil.Image = types.ModuleType("PIL.Image")
    pil.Image.Image = type("Image", (), {})
    sys.modules.setdefault("PIL", pil)
    sys.modules.setdefault("PIL.Image", pil.Image)


_install_dependency_stubs()

import sandbox_replay as sr  # noqa: E402


def _player(**over):
    base = {"hp": 20, "cur_pp": 0, "max_pp": 0, "ep": 2, "sep": 2,
            "hand": [], "hand_count": 0, "board": [],
            "deck_count": 36, "graveyard": 0, "combo": 0,
            "earth_sigils": 0, "evidence": 0, "rally": 0,
            "fusion": 0}
    base.update(over)
    return base


def make_replay():
    initial = {"turn": 1, "active": 0, "done": False, "winner": -1,
               "players": [_player(hand_count=4), _player(hand_count=4)]}
    mid = {"turn": 5, "active": 0, "done": False, "winner": -1,
           "players": [
               _player(hp=17, cur_pp=3, max_pp=5, ep=1, sep=2,
                       evidence=3, rally=5,
                       hand=[{"card_id": "a", "name": "便宜從者",
                              "cost": 2, "atk": 2, "hp": 2,
                              "type": 1},
                             {"card_id": "b",
                              "name": "費用很高的終結者卡片名稱",
                              "cost": 9, "atk": 8, "hp": 8,
                              "type": 1},
                             {"card_id": "c", "name": "火球術",
                              "cost": 1, "atk": 0, "hp": 0,
                              "type": 2}],
                       hand_count=3,
                       board=[{"card_id": "d", "name": "守護騎士",
                               "atk": 3, "hp": 2, "max_hp": 5,
                               "can_attack": True,
                               "can_face": True,
                               "keywords": ["守護", "進化"]}]),
               _player(hp=12, cur_pp=0, max_pp=4, deck_count=30,
                       graveyard=6,
                       hand=[{"card_id": "e", "name": "對手手牌",
                              "cost": 1, "atk": 1, "hp": 1,
                              "type": 1}],
                       hand_count=1,
                       board=[{"card_id": "f", "name": "敵方從者",
                               "atk": 4, "hp": 4, "max_hp": 4,
                               "can_attack": True,
                               "can_face": True, "keywords": []}])]}
    final = {"turn": 9, "active": 0, "done": True, "winner": 0,
             "players": [_player(hp=9), _player(hp=0)]}
    return {"version": 1, "seed": 7, "a_is_first": True,
            "player_names": ["皇家冠軍", "巫師變體"],
            "initial": initial,
            "steps": [
                {"index": 0, "turn": 5, "actor": 0,
                 "actor_name": "皇家冠軍",
                 "action": 0, "label": "打出：便宜從者（2費）",
                 "illegal": False, "snapshot": mid},
                {"index": 1, "turn": 9, "actor": 0,
                 "actor_name": "皇家冠軍", "action": 127,
                 "label": "攻擊：守護騎士 → 敵方主戰者",
                 "illegal": False, "snapshot": final}],
            "outcome": 1, "winner_name": "皇家冠軍", "turns": 9,
            "final": final, "meta": {"round": 3}}


class TestBoardView(unittest.TestCase):
    def test_empty_and_initial(self):
        self.assertTrue(sr.replay_board_view(None)["empty"])
        self.assertTrue(sr.replay_board_view({})["empty"])
        view = sr.replay_board_view(make_replay(), -1)
        self.assertFalse(view["empty"])
        self.assertEqual(view["position_text"], "開局")
        self.assertEqual(view["action_text"], "開局")
        self.assertFalse(view["finished"])
        self.assertIsNone(view["winner_name"])
        # 對手在上、我方在下（仿遊戲畫面）
        self.assertEqual(view["top"]["name"], "巫師變體")
        self.assertEqual(view["bottom"]["name"], "皇家冠軍")
        self.assertEqual(view["bottom"]["order_label"], "先攻")
        self.assertEqual(view["top"]["order_label"], "後攻")
        self.assertTrue(view["bottom"]["active"])
        self.assertEqual(view["bottom"]["empty_slots"], 5)

    def test_mid_step_important_info_only(self):
        view = sr.replay_board_view(make_replay(), 0)
        self.assertEqual(view["turn"], 5)
        self.assertEqual(view["position_text"], "第 1/2 步")
        self.assertIn("打出：便宜從者", view["action_text"])
        self.assertIn("血量", view["delta_text"])
        bottom, top = view["bottom"], view["top"]
        self.assertEqual((bottom["hp"], bottom["cur_pp"],
                          bottom["max_pp"]), (17, 3, 5))
        self.assertEqual(bottom["pp_pips"], "●●●○○")
        self.assertEqual(bottom["ep_pips"], "◆◇")
        self.assertEqual(bottom["sep_pips"], "◆◆")
        self.assertIn("證據 3", bottom["counters_text"])
        self.assertIn("連携 5", bottom["counters_text"])
        # 手牌列：可打出亮框只給行動中且付得起者
        self.assertTrue(bottom["hand"][0]["playable"])
        self.assertFalse(bottom["hand"][1]["playable"])  # 9 費付不起
        self.assertTrue(bottom["hand"][2]["playable"])
        self.assertEqual(bottom["hand"][2]["type_label"], "法術")
        self.assertLessEqual(
            len(bottom["hand"][1]["short_name"]), 9)
        self.assertFalse(top["hand"][0]["playable"])  # 非行動中
        # 場上從者卡片：攻防/關鍵字/受傷/可攻擊/空格
        follower = bottom["board"][0]
        self.assertEqual((follower["atk"], follower["hp"],
                          follower["max_hp"]), (3, 2, 5))
        self.assertTrue(follower["damaged"])
        self.assertTrue(follower["can_attack"])
        self.assertEqual(follower["keywords"], ["守護", "進化"])
        self.assertEqual(bottom["empty_slots"], 4)
        self.assertFalse(top["board"][0]["damaged"])

    def test_final_step_winner_and_clamp(self):
        view = sr.replay_board_view(make_replay(), 999)
        self.assertTrue(view["finished"])
        self.assertEqual(view["winner_name"], "皇家冠軍")
        self.assertEqual(view["top"]["hp"], 0)
        self.assertIn("攻擊", view["action_text"])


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
        self.itemSelectionChanged = _FakeSignal()
        self.cellClicked = _FakeSignal()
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
        self.children_widgets = []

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

    def addWidget(self, widget):
        self.children_widgets.append(widget)

    def addLayout(self, layout):
        self.children_widgets.append(layout)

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

    def addItem(self, label, data=None):
        self.combo_items.append((str(label), data))

    def clear(self):
        self.combo_items = []
        self.combo_index = 0

    def setCurrentIndex(self, index):
        self.combo_index = int(index)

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

    def isChecked(self):
        return False

    def __getattr__(self, name):
        return lambda *a, **k: None


def _install_qt_stubs():
    if "control_panel" in sys.modules:
        return sys.modules["control_panel"]
    widgets = types.ModuleType("PyQt6.QtWidgets")
    for name in ("QWidget", "QTabWidget", "QVBoxLayout", "QHBoxLayout",
                 "QLabel", "QLineEdit", "QTextEdit", "QPushButton",
                 "QTableWidget", "QFrame", "QHeaderView",
                 "QProgressBar", "QComboBox", "QCheckBox"):
        setattr(widgets, name, type(name, (_FakeWidget,), {}))
    widgets.QTableWidgetItem = type("QTableWidgetItem",
                                    (_FakeWidget,), {})
    widgets.QFileDialog = type("QFileDialog", (), {
        "getOpenFileName": staticmethod(lambda *a, **k: ("", ""))})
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


class TestBoardUI(unittest.TestCase):
    def setUp(self):
        self.cp = _install_qt_stubs()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        manager = types.SimpleNamespace(
            db=types.SimpleNamespace(cards={}),
            active_deck_name=None, active_deck_ids=[])
        self.panel = self.cp.ControlPanel(
            base_dir=self.tmp.name, deck_manager=manager,
            auto_check_update=False)

    def _board_text(self):
        return "\n".join(self.panel._sandbox_board_texts)

    def test_board_widget_placeholder_and_qss(self):
        self.assertTrue(hasattr(self.panel, "sandbox_board_widget"))
        self.assertEqual(
            self.panel.sandbox_board_widget.object_name, "gameBoard")
        self.assertIn("尚無對局展示", self._board_text())
        for selector in ("QWidget#gameBoard", "QLabel#leaderBarActive",
                         "QLabel#followerCardReady",
                         "QLabel#handCardPlayable",
                         "QLabel#emptySlot", "QLabel#boardAction"):
            self.assertIn(selector, self.cp.LIGHT_THEME_QSS)

    def test_board_renders_game_layout_step_by_step(self):
        sr.append_replays([make_replay()], base_dir=self.tmp.name)
        self.panel.refresh_sandbox_replays()
        text = self._board_text()
        self.assertIn("開局", text)
        self.assertIn("皇家冠軍（先攻）", text)
        self.assertIn("巫師變體（後攻）", text)
        self.assertIn("血量 20", text)
        # 對手列在上方（繪製順序先於我方）
        self.assertLess(text.index("巫師變體"),
                        text.index("皇家冠軍（先攻）"))
        self.panel._on_sandbox_replay_step(1)
        text = self._board_text()
        self.assertIn("回合 5", text)
        self.assertIn("打出：便宜從者", text)
        self.assertIn("PP ●●●○○ 3/5", text)
        self.assertIn("EP ◆◇", text)
        self.assertIn("守護騎士\n⚔3 ♥2/5 守護・進化", text)
        self.assertIn("2費 便宜從者\n⚔2 ♥2", text)
        self.assertIn("1費 火球術\n法術", text)
        self.assertIn("證據 3", text)
        self.assertIn("我方行動中", text)
        view = self.panel._sandbox_board_view
        self.assertEqual(view["bottom"]["hp"], 17)
        # 明細文字框仍保留逐步完整資訊
        self.assertIn("第 1/2 步",
                      self.panel.sandbox_replay_box.toPlainText())
        self.panel._on_sandbox_replay_step(10 ** 9)
        text = self._board_text()
        self.assertIn("對局結束，勝者：皇家冠軍", text)
        self.assertIn("血量 0", text)


class TestRetention(unittest.TestCase):
    """Step62 追加：訓練不無限產生歷史資料。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_append_text_capped_rotates(self):
        import io_utils
        path = os.path.join(self.tmp.name, "data", "log.txt")
        for i in range(50):
            io_utils.append_text_capped(
                path, f"line-{i:03d} " + "x" * 40 + "\n",
                max_lines=10, max_bytes=500)
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
        self.assertLessEqual(len(lines), 10)
        self.assertLessEqual(os.path.getsize(path), 500)
        self.assertIn("line-049", lines[-1])
        self.assertNotIn("line-000", "\n".join(lines))

    def test_append_capped_keeps_last_long_line(self):
        import io_utils
        path = os.path.join(self.tmp.name, "big.jsonl")
        io_utils.append_text_capped(path, "y" * 5000 + "\n",
                                    max_lines=10, max_bytes=100)
        with open(path, encoding="utf-8") as f:
            self.assertIn("y" * 100, f.read())

    def test_prune_archives_keeps_latest_three(self):
        import io_utils
        base = os.path.join(self.tmp.name, "state.json")
        for i in range(6):
            archive = f"{base}.bak-2026121{i}000000"
            with open(archive, "w", encoding="utf-8") as f:
                f.write(str(i))
            os.utime(archive, (1000 + i, 1000 + i))
        removed = io_utils.prune_archives(base)
        self.assertEqual(len(removed), 3)
        remaining = sorted(os.listdir(self.tmp.name))
        self.assertEqual(len(remaining), 3)
        self.assertIn("state.json.bak-20261215000000", remaining)

    def test_evolved_variants_pruned_to_keep(self):
        import evolution
        cards = {}
        for i in range(20):
            cid = f"1{i:04d}"
            cards[cid] = {"id": cid, "name": f"卡{i}", "cost": 1,
                          "class_id": 1, "type": 1, "atk": 1,
                          "hp": 1, "keywords": [],
                          "deck_enabled_num": 3}
        db = types.SimpleNamespace(cards=cards)
        deck = [f"1{i % 20:04d}" for i in range(40)]
        variants_dir = os.path.join(self.tmp.name, "variants")
        slug_dir = os.path.join(variants_dir, "test_slug")
        os.makedirs(slug_dir)
        for i in range(12):
            old = os.path.join(slug_dir, f"evolved_old{i}.txt")
            with open(old, "w", encoding="utf-8") as f:
                f.write("old")
            os.utime(old, (1000 + i, 1000 + i))
        manual = os.path.join(slug_dir, "manual_variant.txt")
        with open(manual, "w", encoding="utf-8") as f:
            f.write("manual")
        path = evolution.save_evolved_variant(
            deck, db, slug="test_slug", archetype_name="測試",
            generation=1, winrate=0.6, eval_games=10,
            variants_dir=variants_dir)
        evolved = [n for n in os.listdir(slug_dir)
                   if n.startswith("evolved_")]
        self.assertEqual(len(evolved),
                         evolution.EVOLVED_VARIANT_KEEP)
        self.assertTrue(os.path.exists(path))
        self.assertTrue(os.path.exists(manual))

    def test_ladder_opponents_capped(self):
        import ladder_cr
        state = ladder_cr.default_state()
        for i in range(ladder_cr.OPPONENT_LIMIT + 20):
            state["opponents"][f"舊構築{i}"] = {
                "cr": 1000.0, "games": i, "wins": 0,
                "losses": 0, "draws": 0}
        ladder_cr.record_matches(
            state, {"新對手": {"wins": 1, "losses": 0,
                               "draws": 0}})
        self.assertLessEqual(len(state["opponents"]),
                             ladder_cr.OPPONENT_LIMIT)
        self.assertIn("新對手", state["opponents"])

    def test_jsonl_writers_have_caps(self):
        import match_log
        import targeted_training
        import train_eval
        self.assertGreater(match_log.MATCH_LOG_MAX_LINES, 0)
        self.assertGreater(train_eval.TRAIN_EVAL_MAX_LINES, 0)
        self.assertGreater(
            targeted_training.TARGETED_LOG_MAX_LINES, 0)
        path = os.path.join(self.tmp.name, "train_eval.jsonl")
        for i in range(5):
            train_eval.append_train_eval({"i": i}, path=path)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(len(f.read().splitlines()), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
