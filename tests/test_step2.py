"""Step 2 測試：記牌器面板組裝、belief 去重、seen_self_cards。

執行：python3 tests/test_step2.py（在 step2/ 目錄下）
Linux 無 PyQt6/cv2 等，以 stub 模組替代（同 test_step1.py 模式）。
"""
import os
import sys
import types
import unittest
from collections import Counter

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))


def _install_stubs():
    cv2 = types.ModuleType("cv2")
    cv2.COLOR_BGR2HSV = 40
    cv2.COLOR_BGR2RGB = 4
    cv2.RETR_EXTERNAL = 0
    cv2.CHAIN_APPROX_SIMPLE = 2
    cv2.resize = lambda img, size: np.zeros((size[1], size[0], 3), dtype=np.uint8)
    cv2.absdiff = lambda a, b: np.abs(a.astype(int) - b.astype(int)).astype(np.uint8)
    cv2.cvtColor = lambda img, code: img
    cv2.inRange = lambda img, lo, hi: np.zeros(img.shape[:2], dtype=np.uint8)
    cv2.bitwise_or = lambda a, b: np.bitwise_or(a, b)
    cv2.findContours = lambda *a, **k: ([], None)
    cv2.boundingRect = lambda c: (0, 0, 20, 20)
    cv2.getRotationMatrix2D = lambda *a, **k: np.eye(2, 3, dtype=np.float32)
    cv2.warpAffine = lambda img, m, size: img
    sys.modules.setdefault("cv2", cv2)

    httpx = types.ModuleType("httpx")
    httpx.Client = object
    httpx.get = lambda *a, **k: None
    sys.modules.setdefault("httpx", httpx)

    imagehash = types.ModuleType("imagehash")
    imagehash.phash = lambda img, hash_size=8: "0" * 16
    imagehash.hex_to_hash = lambda h: h
    sys.modules.setdefault("imagehash", imagehash)

    rapid = types.ModuleType("rapidocr_onnxruntime")

    class RapidOCR:
        def __call__(self, img):
            return None, None

    rapid.RapidOCR = RapidOCR
    sys.modules.setdefault("rapidocr_onnxruntime", rapid)

    # PyQt6 stub：足夠 import module_3/5/6 並實例化 overlay 測收合邏輯
    qt_core = types.ModuleType("PyQt6.QtCore")
    qt_core.Qt = types.SimpleNamespace(
        WindowType=types.SimpleNamespace(
            FramelessWindowHint=1, WindowStaysOnTopHint=2,
            WindowTransparentForInput=4, Tool=8),
        WidgetAttribute=types.SimpleNamespace(WA_TranslucentBackground=1),
        BrushStyle=types.SimpleNamespace(NoBrush=0),
        PenStyle=types.SimpleNamespace(DashLine=1, NoPen=0),
    )
    qt_core.QRect = lambda *a: a
    qt_gui = types.ModuleType("PyQt6.QtGui")
    qt_gui.QPainter = object
    qt_gui.QPen = lambda *a: None
    qt_gui.QColor = lambda *a: None
    qt_gui.QFont = types.SimpleNamespace(
        Weight=types.SimpleNamespace(Bold=75, Normal=50))
    qt_widgets = types.ModuleType("PyQt6.QtWidgets")

    class QApplication:
        @staticmethod
        def clipboard():
            return None

    class QWidget:
        def setWindowFlags(self, flags):
            self._flags = flags

        def setAttribute(self, attr):
            pass

        def setGeometry(self, *a):
            pass

        def update(self):
            self._updated = getattr(self, "_updated", 0) + 1

    qt_widgets.QApplication = QApplication
    qt_widgets.QWidget = QWidget
    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtCore = qt_core
    pyqt6.QtGui = qt_gui
    pyqt6.QtWidgets = qt_widgets
    for name, mod in (("PyQt6", pyqt6), ("PyQt6.QtCore", qt_core),
                      ("PyQt6.QtGui", qt_gui),
                      ("PyQt6.QtWidgets", qt_widgets)):
        sys.modules.setdefault(name, mod)

    keyboard = types.ModuleType("keyboard")
    keyboard.is_pressed = lambda key: False
    sys.modules.setdefault("keyboard", keyboard)


_install_stubs()

from module_1_database import CardDatabase  # noqa: E402
from module_3_belief_tracker import OpponentBeliefTracker  # noqa: E402
from module_5_perception import MatchLifecycleTracker, MatchPhase  # noqa: E402
from module_6_overlay import TacticalOverlay, tracker_panel_lines  # noqa: E402
from tracker_panel import build_from_managers, build_tracker_panel_data  # noqa: E402


def make_card(cid, name=None, cost=1):
    return {"id": cid, "name": name or f"card{cid}", "cost": cost,
            "atk": 2, "hp": 2, "type": "follower", "target": "none",
            "keywords": [], "effects": {}}


LOOKUP = {
    "a": make_card("a", "甲", 1),
    "b": make_card("b", "乙", 3),
    "c": make_card("c", "丙", 3),
    "d": make_card("d", "丁", 7),
}


class TestPanelSelf(unittest.TestCase):
    def test_aggregate_sort_and_probability(self):
        remaining = [LOOKUP["b"], LOOKUP["a"], LOOKUP["a"], LOOKUP["d"]]
        panel = build_tracker_panel_data(remaining_cards=remaining)
        self_sec = panel["self"]
        self.assertEqual(self_sec["total_remaining"], 4)
        self.assertEqual([r["id"] for r in self_sec["rows"]],
                         ["a", "b", "d"])  # 依費用排序
        self.assertEqual(self_sec["rows"][0]["count"], 2)
        self.assertAlmostEqual(self_sec["rows"][0]["next_draw_prob"], 0.5)
        self.assertAlmostEqual(self_sec["rows"][1]["next_draw_prob"], 0.25)
        self.assertEqual(self_sec["truncated_kinds"], 0)

    def test_truncation_noted(self):
        remaining = [make_card(str(i), cost=i) for i in range(10)]
        panel = build_tracker_panel_data(remaining_cards=remaining,
                                         max_self_rows=3)
        self.assertEqual(len(panel["self"]["rows"]), 3)
        self.assertEqual(panel["self"]["truncated_kinds"], 7)
        self.assertEqual(panel["self"]["truncated_cards"], 7)

    def test_empty_self_no_crash(self):
        panel = build_tracker_panel_data()
        self.assertEqual(panel["self"]["total_remaining"], 0)
        self.assertEqual(panel["self"]["rows"], [])


class TestPanelOpponent(unittest.TestCase):
    def test_top_archetype_and_remaining(self):
        posteriors = [
            ({"name": "構築A", "deck_ids": ["a"] * 3 + ["b"] * 3 + ["d"] * 2},
             0.8),
            ({"name": "構築B", "deck_ids": ["c"] * 3}, 0.2),
        ]
        panel = build_tracker_panel_data(
            posteriors=posteriors,
            exposed_cards=Counter({"a": 2, "d": 2}),
            card_lookup=LOOKUP)
        opp = panel["opponent"]
        self.assertEqual(opp["archetype_name"], "構築A")
        self.assertAlmostEqual(opp["confidence"], 0.8)
        rows = {r["id"]: r for r in opp["rows"]}
        self.assertEqual(rows["a"]["remaining"], 1)   # 3 - 已交2
        self.assertEqual(rows["a"]["exposed"], 2)
        self.assertEqual(rows["b"]["remaining"], 3)
        self.assertNotIn("d", rows)                   # 已全數交出不列
        self.assertEqual(opp["total_remaining"], 4)
        self.assertEqual(opp["exposed_total"], 4)

    def test_key_card_filter(self):
        posteriors = [({"name": "構築A",
                        "deck_ids": ["a"] * 3 + ["b"] * 3 + ["d"] * 2}, 1.0)]
        panel = build_tracker_panel_data(
            posteriors=posteriors, exposed_cards=Counter({"d": 1}),
            card_lookup=LOOKUP, key_card_ids=["d"])
        opp = panel["opponent"]
        self.assertEqual([r["id"] for r in opp["rows"]], ["d"])
        self.assertEqual(opp["rows"][0]["remaining"], 1)
        self.assertEqual(opp["total_remaining"], 1)

    def test_unknown_and_empty_no_crash(self):
        for posteriors in (None, [], [({"name": "x"}, 0.5)], ["garbage"]):
            panel = build_tracker_panel_data(posteriors=posteriors)
            opp = panel["opponent"]
            if posteriors and isinstance(posteriors[0], tuple):
                self.assertEqual(opp["rows"], [])  # 無 deck_ids 不崩潰
            else:
                self.assertEqual(opp["archetype_name"], "未知構築")
                self.assertIsNone(opp["confidence"])
            lines = tracker_panel_lines(panel)
            self.assertTrue(lines)


class TestBuildFromManagers(unittest.TestCase):
    def test_duck_typed_managers(self):
        class DeckMgr:
            db = types.SimpleNamespace(cards=LOOKUP)

            def get_remaining_self_deck(self, hand_ids, seen_ids):
                assert hand_ids == ["a"] and seen_ids == ["b"]
                return [LOOKUP["c"], LOOKUP["c"]]

        class Belief:
            db = types.SimpleNamespace(cards=LOOKUP)
            exposed_cards = Counter({"a": 1})

            def get_posteriors(self):
                return [({"name": "構築A", "deck_ids": ["a"] * 3}, 0.9)]

        panel = build_from_managers(DeckMgr(), Belief(),
                                    hand_ids=["a"], seen_ids=["b"])
        self.assertEqual(panel["self"]["total_remaining"], 2)
        self.assertEqual(panel["opponent"]["rows"][0]["remaining"], 2)

    def test_broken_managers_degrade(self):
        class Broken:
            def get_remaining_self_deck(self, *a):
                raise RuntimeError("boom")

            def get_posteriors(self):
                raise RuntimeError("boom")

        panel = build_from_managers(Broken(), Broken())
        self.assertEqual(panel["self"]["rows"], [])
        self.assertEqual(panel["opponent"]["archetype_name"], "未知構築")
        panel = build_from_managers(None, None)
        self.assertEqual(panel["self"]["total_remaining"], 0)


def make_belief():
    db = CardDatabase.__new__(CardDatabase)
    db.cards = dict(LOOKUP)
    db.hash_index = []
    belief = OpponentBeliefTracker.__new__(OpponentBeliefTracker)
    belief.db = db
    belief.all_archetypes = {"2": [{"name": "構築A", "prior": 1.0,
                                    "deck_ids": ["a"] * 3 + ["b"] * 3}]}
    belief.active_class_id = "2"
    belief.exposed_cards = Counter()
    belief.known_hand_tokens = []
    belief._prev_board_counter = Counter()
    return belief


class TestBeliefDedupe(unittest.TestCase):
    def test_same_follower_not_recounted_each_tick(self):
        belief = make_belief()
        for _ in range(10):  # background_tick 每 tick 重複觀測同一場面
            belief.observe_opponent_board(["a"])
        self.assertEqual(belief.exposed_cards["a"], 1)

    def test_second_copy_counts_once(self):
        belief = make_belief()
        belief.observe_opponent_board(["a"])
        newly = belief.observe_opponent_board(["a", "a"])
        self.assertEqual(newly, ["a"])
        self.assertEqual(belief.exposed_cards["a"], 2)
        belief.observe_opponent_board(["a", "a"])
        self.assertEqual(belief.exposed_cards["a"], 2)

    def test_leave_and_reenter_counts_again(self):
        # 語意:離場後再進場視為新曝光（回手再打/新的一張皆然）
        belief = make_belief()
        belief.observe_opponent_board(["a"])
        belief.observe_opponent_board([])       # 觀測到空場
        belief.observe_opponent_board(["a"])    # 再進場
        self.assertEqual(belief.exposed_cards["a"], 2)

    def test_unknown_ids_ignored_and_reset_clears(self):
        belief = make_belief()
        belief.observe_opponent_board(["zzz", None, ""])
        self.assertEqual(sum(belief.exposed_cards.values()), 0)
        belief.observe_opponent_board(["a"])
        belief.reset_for_new_match("2")
        self.assertEqual(sum(belief.exposed_cards.values()), 0)
        # reset 後差分基準清空，同一張卡在新對局重新記錄
        belief.observe_opponent_board(["a"])
        self.assertEqual(belief.exposed_cards["a"], 1)

    def test_fsm_update_uses_dedupe(self):
        belief = make_belief()
        fsm = MatchLifecycleTracker(belief)
        for _ in range(5):
            fsm.update({"my_max_pp": 3, "is_my_turn": False,
                        "my_hp": 20, "opp_hp": 20,
                        "opp_board_ids": ["a", "b"]})
        self.assertEqual(belief.exposed_cards["a"], 1)
        self.assertEqual(belief.exposed_cards["b"], 1)


class FakeBelief:
    def reset_for_new_match(self, class_id="2"):
        pass

    def record_opponent_card(self, cid):
        pass

    def observe_opponent_board(self, ids):
        return []


class TestSeenSelfCards(unittest.TestCase):
    def setUp(self):
        self.fsm = MatchLifecycleTracker(FakeBelief())

    def test_first_observation_baseline_only(self):
        newly = self.fsm.observe_hand_cards(["a", "b", "b"])
        self.assertEqual(newly, [])
        self.assertEqual(self.fsm.seen_self_cards, [])
        self.assertEqual(self.fsm.combo_count, 0)

    def test_played_cards_enter_seen_and_combo(self):
        self.fsm.observe_hand_cards(["a", "b", "b", "c"])
        newly = self.fsm.observe_hand_cards(["b", "c"])  # 打出 a 與一張 b
        self.assertEqual(sorted(newly), ["a", "b"])
        self.assertEqual(sorted(self.fsm.seen_self_cards), ["a", "b"])
        self.assertEqual(self.fsm.combo_count, 2)

    def test_draw_does_not_mark_seen(self):
        self.fsm.observe_hand_cards(["a"])
        newly = self.fsm.observe_hand_cards(["a", "b", "c"])  # 抽牌
        self.assertEqual(newly, [])
        self.assertEqual(self.fsm.seen_self_cards, [])

    def test_unknown_hand_ignored_and_cap_three(self):
        self.fsm.observe_hand_cards(["unknown_hand", "a"])
        newly = self.fsm.observe_hand_cards([])
        self.assertEqual(newly, ["a"])
        # 回手再打多次:seen 每 id 上限 3
        for _ in range(5):
            self.fsm.observe_hand_cards(["a"])
            self.fsm.observe_hand_cards([])
        self.assertEqual(self.fsm.seen_self_cards.count("a"), 3)

    def test_mulligan_not_seen(self):
        self.fsm.phase = MatchPhase.MULLIGAN
        self.fsm.observe_hand_cards(["a", "b"])
        newly = self.fsm.observe_hand_cards(["c", "d"])  # 換牌退回牌庫
        self.assertEqual(newly, [])
        self.assertEqual(self.fsm.seen_self_cards, [])

    def test_reset_clears_seen_and_baseline(self):
        self.fsm.observe_hand_cards(["a", "b"])
        self.fsm.observe_hand_cards(["b"])
        self.assertEqual(self.fsm.seen_self_cards, ["a"])
        self.fsm.reset_match("test")
        self.assertEqual(self.fsm.seen_self_cards, [])
        newly = self.fsm.observe_hand_cards(["c"])  # 新對局首次觀測為基準
        self.assertEqual(newly, [])

    def test_fsm_update_hand_ids_path(self):
        self.fsm.update({"my_max_pp": 2, "is_my_turn": True,
                         "my_hp": 20, "opp_hp": 20,
                         "hand_ids": ["a", "b"]})
        self.fsm.update({"my_max_pp": 2, "is_my_turn": True,
                         "my_hp": 20, "opp_hp": 20,
                         "hand_ids": ["b"]})
        self.assertEqual(self.fsm.seen_self_cards, ["a"])
        self.assertEqual(self.fsm.combo_count, 1)


class TestOverlayPanel(unittest.TestCase):
    def test_lines_content(self):
        panel = build_tracker_panel_data(
            remaining_cards=[LOOKUP["a"], LOOKUP["a"]],
            posteriors=[({"name": "構築A", "deck_ids": ["b"] * 3}, 0.75)],
            exposed_cards=Counter({"b": 1}),
            card_lookup=LOOKUP)
        texts = [t for t, _ in tracker_panel_lines(panel)]
        joined = "\n".join(texts)
        self.assertIn("我方牌庫剩餘 2 張", joined)
        self.assertIn("甲 ×2", joined)
        self.assertIn("100.0%", joined)   # 下一抽必為甲
        self.assertIn("構築A", joined)
        self.assertIn("75.0%", joined)
        self.assertIn("乙 ×2（已交1）", joined)

    def test_lines_empty_panel(self):
        texts = [t for t, _ in tracker_panel_lines(None)]
        self.assertIn("尚無資料", texts[1])

    def test_toggle_and_update(self):
        overlay = TacticalOverlay(1920, 1080)
        self.assertTrue(overlay.tracker_visible)
        overlay.toggle_tracker()
        self.assertFalse(overlay.tracker_visible)
        overlay.toggle_tracker()
        self.assertTrue(overlay.tracker_visible)
        overlay.update_tracker({"self": {}, "opponent": {}})
        self.assertIsNotNone(overlay.tracker_panel)


if __name__ == "__main__":
    unittest.main(verbosity=2)
