"""Step60 測試：沙盒對局回放（冠軍/精選錄製、逐步播放）。

覆蓋：record_game 逐動作錄製（快照手牌/場面/血量/PP、
動作標籤明示卡名目標、與 _play_one_game 同種子結果
一致、非法動作標示）、精選評分與保存（上限/id 去重/
損壞檔/封存）、沙盒整合（冠軍對局錄製每輪前 5 局存檔、
注入 play_fn tuple 收集、只回 outcome 不捏造）、UI 同一
沙盒分頁選對局上一步/下一步/開局/結局逐步顯示。
執行：python3 tests/test_step60.py（在 step60/ 目錄下）
"""
import os
import random
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)


def _install_dependency_stubs():
    """Linux 無 cv2/httpx 等：stub 後模擬器才可 import。"""
    for name in ("cv2", "httpx", "imagehash", "keyboard"):
        sys.modules.setdefault(name, types.ModuleType(name))
    pil = types.ModuleType("PIL")
    pil.Image = types.ModuleType("PIL.Image")
    pil.Image.Image = type("Image", (), {})
    sys.modules.setdefault("PIL", pil)
    sys.modules.setdefault("PIL.Image", pil.Image)


_install_dependency_stubs()

import ladder_sandbox as ls  # noqa: E402
import sandbox_replay as sr  # noqa: E402


def make_cards():
    cards = {}
    for cls in range(0, 8):
        for i in range(60):
            cid = f"{cls}{i:04d}"
            cards[cid] = {"id": cid, "name": f"卡{cls}-{i}",
                          "cost": 1 + i % 5, "class_id": cls,
                          "type": 1, "atk": 2, "hp": 2,
                          "keywords": [],
                          # Step116：假卡明示輪替合法
                          "is_include_rotation": True}
    return cards


def make_db_and_pool():
    cards = make_cards()
    db = types.SimpleNamespace(cards=cards)

    def deck(cls, offset):
        ids = []
        for i in range(14):
            ids += [f"{cls}{(offset + i) % 60:04d}"] * 3
        return ids[:40]

    pool = []
    for cls in range(1, 8):
        pool.append({
            "name": f"主流{cls}", "slug": f"arch{cls}",
            "class_id": cls, "prior": 0.5,
            "deck_ids": deck(cls, 0),
            "variants": [{"name": "變體0", "weight": 1.0,
                          "deck_ids": deck(cls, 1)}]})
    return db, pool


def simple_policy(env, player):
    """確定性簡單策略：能打牌/攻擊就做，否則結束回合。"""
    mask = env.get_legal_mask()
    legal = [i for i in range(len(mask)) if mask[i] > 0]
    for action in legal:
        if action < 117 or 127 <= action <= 156:
            return action
    return 158


class TestRecordGame(unittest.TestCase):
    def test_record_steps_snapshots_and_outcome_equivalence(self):
        from evolution import _play_one_game
        cards = make_cards()
        deck_a = [f"1{i % 20:04d}" for i in range(40)]
        deck_b = [f"2{i % 20:04d}" for i in range(40)]
        outcome, replay = sr.record_game(
            deck_a, deck_b, cards, simple_policy,
            a_is_first=True, seed=123,
            meta={"player_names": ["皇家冠軍", "巫師變體"]})
        expected = _play_one_game(
            deck_a, deck_b, cards, simple_policy,
            a_is_first=True, seed=123)
        self.assertEqual(outcome, expected)
        self.assertTrue(replay["steps"])
        self.assertEqual(replay["initial"]["players"][0]["hp"], 20)
        # Step70：先攻換牌 4 張後抽第 1 回合牌，開局 5 張；
        # 後攻仍為換牌後的 4 張。
        self.assertEqual(
            replay["initial"]["players"][0]["hand_count"], 5)
        self.assertEqual(
            replay["initial"]["players"][1]["hand_count"], 4)
        for step in replay["steps"]:
            snap = step["snapshot"]
            self.assertEqual(len(snap["players"]), 2)
            for info in snap["players"]:
                self.assertIn("cur_pp", info)
                self.assertIn("max_pp", info)
                self.assertEqual(info["hand_count"],
                                 len(info["hand"]))
                for follower in info["board"]:
                    self.assertIn("atk", follower)
                    self.assertIn("hp", follower)
            self.assertTrue(step["label"])
        labels = [s["label"] for s in replay["steps"]]
        self.assertTrue(any("打出" in x for x in labels))
        self.assertTrue(any("結束回合" in x for x in labels))
        if outcome != 0:
            self.assertIn(replay["winner_name"],
                          ("皇家冠軍", "巫師變體"))
        # JSON 可序列化（存檔前提）
        import json
        json.dumps(replay, ensure_ascii=False)

    def test_describe_action_targets(self):
        env = types.SimpleNamespace(
            active=0, turn=3, hp=[20, 15], cur_pp=[3, 0],
            max_pp=[3, 2], ep=[2, 2], sep=[2, 2],
            combo_count=[0, 0], earth_sigils=[0, 0],
            graveyard=[0, 0], evidence_count=[0, 0],
            rally_count=[0, 0], fusion_count=[0, 0],
            hands=[[{"id": "x", "name": "火球術", "cost": 2}],
                   []],
            decks=[[], []], done=False, winner=-1,
            boards=[[types.SimpleNamespace(
                        name="我方騎士", card_id="a", atk=3, hp=3,
                        max_hp=3, can_attack=True, can_face=True)],
                    [types.SimpleNamespace(
                        name="敵方守衛", card_id="b", atk=1, hp=4,
                        max_hp=4, can_attack=False,
                        can_face=False, ward=True)]])
        # 打出手牌0 指定敵方第1格（target 2）
        self.assertIn("火球術", sr.describe_replay_action(env, 2))
        self.assertIn("敵方守衛", sr.describe_replay_action(env, 2))
        self.assertIn("敵方主戰者",
                      sr.describe_replay_action(env, 1))
        # 攻擊第1格 -> 敵主戰者 / 敵第1格
        self.assertIn("我方騎士 → 敵方主戰者",
                      sr.describe_replay_action(env, 127))
        self.assertIn("敵方守衛",
                      sr.describe_replay_action(env, 128))
        self.assertIn("進化：我方騎士",
                      sr.describe_replay_action(env, 117))
        self.assertIn("超進化：我方騎士",
                      sr.describe_replay_action(env, 122))
        snap = sr.snapshot_env(env)
        self.assertEqual(snap["players"][1]["board"][0]["keywords"],
                         ["守護"])
        self.assertEqual(snap["players"][0]["hand"][0]["name"],
                         "火球術")

    def test_illegal_action_marked_and_forced_end(self):
        cards = make_cards()
        deck = [f"1{i % 20:04d}" for i in range(40)]
        calls = {"n": 0}

        def policy(env, player):
            calls["n"] += 1
            if calls["n"] == 1:
                return 116  # 手牌第9格不存在 -> 非法
            return simple_policy(env, player)

        _outcome, replay = sr.record_game(
            deck, deck, cards, policy, a_is_first=True, seed=7)
        self.assertTrue(replay["steps"][0]["illegal"])
        self.assertIn("非法", replay["steps"][0]["label"])
        self.assertIn("強制結束回合", replay["steps"][1]["label"])

    def test_format_step_initial_delta_final(self):
        cards = make_cards()
        deck_a = [f"1{i % 20:04d}" for i in range(40)]
        deck_b = [f"2{i % 20:04d}" for i in range(40)]
        _outcome, replay = sr.record_game(
            deck_a, deck_b, cards, simple_policy,
            a_is_first=False, seed=99,
            meta={"player_names": ["甲", "乙"],
                  "featured_reason": "冠軍對局（甲 為職業第1名）"})
        initial = sr.format_replay_step(replay, -1)
        self.assertIn("開局", initial)
        self.assertIn("血量 20", initial)
        self.assertIn("PP", initial)
        self.assertIn("手牌", initial)
        self.assertIn("場面", initial)
        self.assertIn("精選原因", initial)
        mid = sr.format_replay_step(replay, 0)
        self.assertIn("第 1/", mid)
        final = sr.format_replay_step(
            replay, len(replay["steps"]) - 1)
        self.assertIn("對局結束", final)
        # 超界 index 夾住不崩
        self.assertIn("開局", sr.format_replay_step(replay, -99))
        self.assertIn("對局結束",
                      sr.format_replay_step(replay, 99999))


class TestReplayStore(unittest.TestCase):
    def _replay(self, seed, score=None):
        replay = {"seed": seed, "outcome": 1, "turns": 8,
                  "player_names": ["甲", "乙"],
                  "winner_name": "甲", "steps": [{"index": 0}],
                  "meta": {"round": 1, "agent_a_id": "a",
                           "agent_b_id": "b", "featured": True,
                           "cr_a": 1200, "cr_b": 1100},
                  "final": {"players": [{"hp": 5}, {"hp": 0}]}}
        if score is not None:
            replay["score"] = score
        return replay

    def test_append_cap_dedupe_and_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(sr.load_replays(tmp), [])
            merged = sr.append_replays(
                [self._replay(i) for i in range(5)],
                base_dir=tmp, limit=3)
            self.assertEqual(len(merged), 3)  # 上限
            self.assertEqual(len(sr.load_replays(tmp)), 3)
            # 同 id 重複加入不重複保存
            again = sr.append_replays([merged[0]], base_dir=tmp,
                                      limit=3)
            self.assertEqual(len(again), 3)
            ids = [r["id"] for r in again]
            self.assertEqual(len(set(ids)), 3)
            summary = sr.replay_summary(again[0])
            self.assertIn("勝者", summary["label"])
            # 損壞檔回 [] 不假裝
            with open(sr.replay_path(tmp), "w",
                      encoding="utf-8") as f:
                f.write("{broken")
            self.assertEqual(sr.load_replays(tmp), [])

    def test_archive_replays(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(sr.archive_replays(tmp))
            sr.append_replays([self._replay(1)], base_dir=tmp)
            backup = sr.archive_replays(tmp)
            self.assertTrue(os.path.exists(backup))
            self.assertEqual(sr.load_replays(tmp), [])

    def test_score_featured_upset_close(self):
        base = self._replay(1)
        plain = dict(base, meta={})
        self.assertGreater(sr.score_replay(base),
                           sr.score_replay(plain))
        upset = self._replay(2)
        upset["meta"] = {"featured": True, "cr_a": 900,
                         "cr_b": 1400}
        favorite = self._replay(3)
        favorite["meta"] = {"featured": True, "cr_a": 1400,
                            "cr_b": 900}
        self.assertGreater(sr.score_replay(upset),
                           sr.score_replay(favorite))


class TestSandboxIntegration(unittest.TestCase):
    def test_opt_in_play_records_champion_replays(self):  # Step61 預設不錄製，開啟才錄
        db, pool = make_db_and_pool()
        with tempfile.TemporaryDirectory() as tmp:
            result = ls.run_sandbox(
                db=db, meta_pool=pool, hours=None, max_rounds=1,
                games_per_agent=2, agents_per_class=2,
                base_dir=tmp, seed=5, record_replays=True)
            self.assertTrue(result["ok"])
            self.assertGreater(result["replays_recorded"], 0)
            self.assertLessEqual(result["replays_recorded"], 5)
            stored = sr.load_replays(tmp)
            self.assertEqual(len(stored),
                             result["replays_recorded"])
            for replay in stored:
                self.assertTrue(replay["steps"])
                self.assertIn("冠軍對局",
                              replay["meta"]["featured_reason"])
                self.assertIsNotNone(replay["meta"]["cr_a"])
                text = sr.format_replay_step(replay, 0)
                self.assertIn("血量", text)
            summary_text = ls.format_sandbox_summary(result)
            self.assertIn("對局回放", summary_text)

    def test_injected_tuple_collected_int_not_fabricated(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=2,
            rng=random.Random(1))

        def play_with_replay(agent_a, agent_b, a_is_first, seed):
            replay = {"seed": seed, "outcome": 1, "turns": 6,
                      "player_names": [agent_a["name"],
                                       agent_b["name"]],
                      "winner_name": agent_a["name"],
                      "steps": [{"index": 0, "label": "結束回合"}],
                      "meta": {}, "final": {"players": [
                          {"hp": 10}, {"hp": 0}]}}
            return 1, replay

        with tempfile.TemporaryDirectory() as tmp:
            summary = ls.run_round(
                state, db, meta_pool=pool, games_per_agent=2,
                agents_per_class=2, rng=random.Random(2),
                play_fn=play_with_replay, base_dir=tmp,
                record_replays=True)
            self.assertGreater(summary["replays_recorded"], 0)
            self.assertLessEqual(summary["replays_recorded"], 5)
            self.assertTrue(sr.load_replays(tmp))

        # 只回 outcome 的注入不捏造回放
        state2, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=2,
            rng=random.Random(1))
        summary2 = ls.run_round(
            state2, db, meta_pool=pool, games_per_agent=2,
            agents_per_class=2, rng=random.Random(2),
            play_fn=lambda a, b, f, s: 1)
        self.assertEqual(summary2["replays_recorded"], 0)
        self.assertEqual(summary2["replays"], [])

    def test_record_replays_can_disable(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=2,
            rng=random.Random(1))
        summary = ls.run_round(
            state, db, meta_pool=pool, games_per_agent=2,
            agents_per_class=2, rng=random.Random(2),
            play_fn=lambda a, b, f, s: (1, {"steps": [{}]}),
            record_replays=False)
        self.assertEqual(summary["replays_recorded"], 0)


# ------------------------------------------------------------------
# UI 逐步回放（同一沙盒分頁）
# ------------------------------------------------------------------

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
        self.tabs_added = []
        self.items = {}
        self.enabled = True
        self.visible = True
        self.object_name = ""
        self.combo_items = []
        self.combo_index = 0
        self.row_count = 0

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

    def __getattr__(self, name):
        return lambda *a, **k: None


def _install_qt_stubs():
    if "control_panel" in sys.modules:
        return sys.modules["control_panel"]
    widgets = types.ModuleType("PyQt6.QtWidgets")
    for name in ("QWidget", "QTabWidget", "QVBoxLayout", "QHBoxLayout",
                 "QLabel", "QLineEdit", "QTextEdit", "QPushButton",
                 "QTableWidget", "QFrame", "QHeaderView",
                 "QProgressBar", "QComboBox"):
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


class TestReplayUI(unittest.TestCase):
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

    def _seed_replay(self):
        cards = make_cards()
        deck_a = [f"1{i % 20:04d}" for i in range(40)]
        deck_b = [f"2{i % 20:04d}" for i in range(40)]
        _outcome, replay = sr.record_game(
            deck_a, deck_b, cards, simple_policy,
            a_is_first=True, seed=42,
            meta={"player_names": ["皇家冠軍", "巫師變體"],
                  "round": 3, "featured": True,
                  "featured_reason": "冠軍對局（皇家冠軍 為職業第1名）",
                  "agent_a_id": "a1", "agent_b_id": "b1",
                  "cr_a": 1300, "cr_b": 1100})
        sr.append_replays([replay], base_dir=self.tmp.name)
        return replay

    def test_replay_widgets_and_step_playback(self):
        for attr in ("sandbox_replay_selector",
                     "sandbox_replay_refresh_btn",
                     "sandbox_replay_prev_btn",
                     "sandbox_replay_next_btn",
                     "sandbox_replay_start_btn",
                     "sandbox_replay_end_btn",
                     "sandbox_replay_box",
                     "sandbox_replay_position_label"):
            self.assertTrue(hasattr(self.panel, attr), attr)
        # 尚無回放明示
        self.assertIn("尚無", self.panel.sandbox_replay_box
                      .toPlainText())
        replay = self._seed_replay()
        info = self.panel.refresh_sandbox_replays()
        self.assertTrue(info["exists"])
        self.assertEqual(
            len(self.panel.sandbox_replay_selector.combo_items), 1)
        self.assertIn("開局", self.panel.sandbox_replay_box
                      .toPlainText())
        self.assertEqual(
            self.panel.sandbox_replay_position_label.text(), "開局")
        # 下一步 / 上一步
        self.panel._on_sandbox_replay_step(1)
        self.assertIn("第 1/", self.panel.sandbox_replay_box
                      .toPlainText())
        self.assertIn("血量", self.panel.sandbox_replay_box
                      .toPlainText())
        self.panel._on_sandbox_replay_step(-1)
        self.assertIn("開局", self.panel.sandbox_replay_box
                      .toPlainText())
        # 跳結局 / 回開局 / 超界夾住
        self.panel._on_sandbox_replay_step(10 ** 9)
        self.assertIn("對局結束", self.panel.sandbox_replay_box
                      .toPlainText())
        self.panel._on_sandbox_replay_step(1)
        self.assertIn("對局結束", self.panel.sandbox_replay_box
                      .toPlainText())
        self.panel._on_sandbox_replay_step(-10 ** 9)
        self.assertIn("開局", self.panel.sandbox_replay_box
                      .toPlainText())
        self.assertEqual(len(replay["steps"]),
                         len(self.panel._sandbox_replay["steps"]))

    def test_load_sandbox_replays_backend_and_spec(self):
        self._seed_replay()
        info = self.cp.load_sandbox_replays(self.tmp.name)
        self.assertTrue(info["exists"])
        self.assertEqual(len(info["summaries"]), 1)
        self.assertIn("對局回放", info["text"])
        with open(os.path.join(SRC, "sv_ai_v2.spec"),
                  encoding="utf-8") as f:
            self.assertIn("sandbox_replay", f.read())


if __name__ == "__main__":
    unittest.main(verbosity=2)
