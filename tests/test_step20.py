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
from module_1_database import CardDatabase  # noqa: E402
from module_3_belief_tracker import (  # noqa: E402
    OpponentBeliefTracker, PlayerDeckManager)
from module_5_perception import (  # noqa: E402
    InMatchDebouncer, MatchLifecycleTracker, MatchPhase,
    ScreenPerception, detect_in_match)
from module_6_overlay import tracker_panel_lines  # noqa: E402
from tracker_panel import build_from_managers, build_tracker_panel_data  # noqa: E402


def card(cid, name=None, cost=1, class_id=2):
    return {"id": cid, "name": name or f"card{cid}", "cost": cost,
            "atk": 2, "hp": 2, "type": "follower", "target": "none",
            "keywords": [], "effects": {}, "class_id": class_id,
            "is_deck_card": True}


MATCH_OBS = {"my_hp": 18, "opp_hp": 20, "my_hp_ok": True,
             "opp_hp_ok": True, "my_cur_pp": 2, "my_max_pp": 3,
             "pp_ok": True, "end_turn_blue_ratio": 0.2,
             "hand_count": 5, "hand_count_ok": True}
MENU_OBS = {"my_hp": 20, "opp_hp": 20, "my_hp_ok": False,
            "opp_hp_ok": False, "my_cur_pp": 0, "my_max_pp": 0,
            "pp_ok": False, "end_turn_blue_ratio": 0.0,
            "hand_count": 0, "hand_count_ok": False}


class TestDetectInMatch(unittest.TestCase):
    def test_match_and_menu(self):
        self.assertTrue(detect_in_match(MATCH_OBS)["in_match"])
        self.assertFalse(detect_in_match(MENU_OBS)["in_match"])
        self.assertFalse(detect_in_match({})["in_match"])
        self.assertFalse(detect_in_match(None)["in_match"])

    def test_opp_turn_without_blue_button(self):
        obs = dict(MATCH_OBS, end_turn_blue_ratio=0.0)
        self.assertTrue(detect_in_match(obs)["in_match"])

    def test_core_signals_required(self):
        # 只有按鈕+手牌、血量/PP OCR 失敗（選單誤讀）不認定
        obs = dict(MENU_OBS, end_turn_blue_ratio=0.3,
                   hand_count=5, hand_count_ok=True)
        self.assertFalse(detect_in_match(obs)["in_match"])

    def test_mulligan_counts_as_match(self):
        obs = dict(MENU_OBS, is_mulligan=True)
        self.assertTrue(detect_in_match(obs)["in_match"])

    def test_debouncer(self):
        d = InMatchDebouncer(enter_ticks=2, exit_ticks=3)
        self.assertFalse(d.update(True))   # 單 tick 不進入
        self.assertTrue(d.update(True))
        self.assertTrue(d.update(False))   # 閃爍不退出
        self.assertTrue(d.update(False))
        self.assertFalse(d.update(False))  # 連續 3 次退出


class FakeBelief:
    def __init__(self):
        self.reset_calls = []
        self.observed = []

    def reset_for_new_match(self, class_id="unknown"):
        self.reset_calls.append(class_id)

    def record_opponent_card(self, cid):
        self.observed.append(cid)

    def observe_opponent_board(self, ids):
        self.observed.extend(ids)
        return list(ids)


class TestFsmGate(unittest.TestCase):
    def test_menu_does_not_pollute(self):
        belief = FakeBelief()
        fsm = MatchLifecycleTracker(belief)
        fsm.update({"in_match": True, "my_max_pp": 1,
                    "is_my_turn": True, "my_hp": 20, "opp_hp": 20,
                    "hand_ids": ["a", "b"], "opp_board_ids": ["x"]})
        self.assertEqual(belief.observed, ["x"])
        fsm.update({"in_match": False, "my_max_pp": 0,
                    "hand_ids": [], "opp_board_ids": ["y", "z"]})
        self.assertEqual(fsm.phase, MatchPhase.IDLE)
        self.assertEqual(belief.observed, ["x"])  # 選單不記錄曝光
        self.assertEqual(fsm.seen_self_cards, [])  # 手牌清空不誤記 seen

    def test_reenter_resets_match(self):
        belief = FakeBelief()
        fsm = MatchLifecycleTracker(belief)
        fsm.update({"in_match": True, "my_max_pp": 3,
                    "is_my_turn": True, "my_hp": 15, "opp_hp": 20,
                    "hand_ids": ["a", "b"]})
        fsm.update({"in_match": True, "my_max_pp": 3,
                    "is_my_turn": True, "my_hp": 15, "opp_hp": 20,
                    "hand_ids": ["b"]})
        self.assertEqual(fsm.seen_self_cards, ["a"])
        first_id = fsm.match_id
        fsm.update({"in_match": False})
        fsm.update({"in_match": True, "my_max_pp": 1,
                    "is_my_turn": True, "my_hp": 20, "opp_hp": 20,
                    "hand_ids": ["c", "d"]})
        self.assertGreater(fsm.match_id, first_id)
        self.assertEqual(fsm.seen_self_cards, [])
        self.assertEqual(belief.reset_calls[-1], "unknown")


def make_belief():
    db = CardDatabase.__new__(CardDatabase)
    db.cards = {str(i): card(str(i), class_id=i) for i in range(1, 8)}
    belief = OpponentBeliefTracker.__new__(OpponentBeliefTracker)
    belief.db = db
    belief.all_archetypes = {
        str(cls): [{"name": f"Arch{cls}", "prior": 0.65,
                    "deck_ids": [str(cls)] * 3 + ["0"] * 37},
                   {"name": f"Arch{cls}B", "prior": 0.35,
                    "deck_ids": [str(cls)] * 1 + ["0"] * 39}]
        for cls in range(1, 8)}
    db.cards["0"] = card("0", class_id=0)
    belief.active_class_id = "unknown"
    belief.exposed_cards = Counter()
    belief.known_hand_tokens = []
    belief._prev_board_counter = Counter()
    belief._lock = __import__("threading").RLock()
    return belief


class TestBeliefPrior(unittest.TestCase):
    def test_no_evidence_not_100(self):
        belief = make_belief()
        posts = belief.get_posteriors()
        self.assertEqual(len(posts), 14)
        top = max(p for _, p in posts)
        self.assertLess(top, 0.2)  # prior 聚合，非 100%
        self.assertIn("prior", belief.get_top_prediction_label())
        self.assertIn("未曝光", belief.get_top_prediction_label())

    def test_exposure_concentrates(self):
        belief = make_belief()
        for _ in range(3):
            belief.record_opponent_card("5")
        top_arch, top_p = max(belief.get_posteriors(),
                              key=lambda x: x[1])
        self.assertEqual(top_arch["name"], "Arch5")
        self.assertGreater(top_p, 0.5)

    def test_reset_defaults_unknown(self):
        belief = make_belief()
        belief.reset_for_new_match()
        self.assertEqual(belief.active_class_id, "unknown")
        belief.reset_for_new_match("99")
        self.assertEqual(belief.active_class_id, "unknown")


class TestPanel(unittest.TestCase):
    def test_waiting_panel(self):
        texts = [t for t, _ in tracker_panel_lines({"waiting": True})]
        self.assertIn("等待對局", texts)
        self.assertNotIn("Clue", " ".join(texts))

    def test_prior_label_and_cap(self):
        panel = build_tracker_panel_data(
            remaining_cards=[],
            posteriors=[({"name": "Clue Swordcraft",
                          "deck_ids": ["a"] * 3}, 1.0)],
            exposed_cards=Counter(),
            card_lookup={"a": card("a", "甲")})
        texts = "\n".join(t for t, _ in tracker_panel_lines(panel))
        self.assertIn("99.9%", texts)
        self.assertIn("prior，未曝光", texts)
        self.assertNotIn("100.0%", texts)

    def test_hand_not_observed_label(self):
        panel = build_tracker_panel_data(
            remaining_cards=[card("a", "甲")] * 40,
            hand_observed=False)
        texts = "\n".join(t for t, _ in tracker_panel_lines(panel))
        self.assertIn("手牌尚未辨識", texts)

    def test_chinese_name_preferred(self):
        ja = card("a", "チーキーデザイナー", cost=3)
        panel = build_tracker_panel_data(
            remaining_cards=[ja],
            card_lookup={"a": card("a", "淘氣的設計師", cost=3)})
        self.assertEqual(panel["self"]["rows"][0]["name"],
                         "淘氣的設計師")

    def test_remaining_deducts_hand_and_seen(self):
        db = CardDatabase.__new__(CardDatabase)
        db.cards = {"a": card("a", "甲"), "b": card("b", "乙")}
        mgr = PlayerDeckManager.__new__(PlayerDeckManager)
        mgr.db = db
        mgr.saved_decks = {"deck": ["a"] * 3 + ["b"] * 3}
        mgr.active_deck_name = "deck"
        mgr.active_deck_ids = ["a"] * 3 + ["b"] * 3
        mgr._lock = __import__("threading").RLock()
        panel = build_from_managers(mgr, None, hand_ids=["a", "b"],
                                    seen_ids=["a"])
        self.assertEqual(panel["self"]["total_remaining"], 3)
        counts = {r["id"]: r["count"] for r in panel["self"]["rows"]}
        self.assertEqual(counts, {"a": 1, "b": 2})
        self.assertTrue(panel["self"]["hand_observed"])


class FakeRing:
    def push(self, frame):
        return frame, 1.0


class TestBackgroundTickGate(unittest.TestCase):
    def make_perception(self):
        perc = ScreenPerception.__new__(ScreenPerception)
        perc.db = type("DB", (), {"cards": {}})()
        perc.deck_mgr = type("DM", (), {
            "active_deck_name": "deck"})()
        perc.belief = make_belief()
        perc.fsm = MatchLifecycleTracker(perc.belief)
        perc.ring_buffer = FakeRing()
        perc.camera = type("Cam", (), {
            "grab": lambda self: np.zeros((1080, 1920, 3),
                                          dtype=np.uint8)})()
        perc.last_known = {}
        perc.last_hand_ids = []
        perc.last_hand_cards = []
        perc.last_hp = {}
        perc._in_match_debouncer = InMatchDebouncer()
        perc.in_match = False
        perc.hand_observed = False
        perc._lock = __import__("threading").RLock()
        return perc

    def set_menu(self, perc):
        perc._ocr_text = lambda img: None
        perc._color_ratio = lambda img, rng: 0.0
        perc._read_int_safe = lambda img, key, d, lo, hi: (d, False)
        perc.hand_count_strategies = lambda frame: {
            "count": 0, "ok": False}

    def set_match(self, perc):
        perc._ocr_text = lambda img: "2/3"
        perc._color_ratio = lambda img, rng: 0.2
        perc._read_int_safe = lambda img, key, d, lo, hi: (
            (18 if key == "my_hp" else 20), True)
        perc.hand_count_strategies = lambda frame: {
            "count": 4, "ok": True}
        perc.extract_all_hand_cards = lambda frame, pp: (
            [card("a", "甲"), card("b", "乙")], [])
        perc.detect_board_boxes = lambda frame, side: []
        perc._read_orb_count = lambda frame, k, rng, key: (2, True)

    def test_menu_waiting_then_match_then_menu(self):
        perc = self.make_perception()
        self.set_menu(perc)
        for _ in range(3):
            status = perc.background_tick()
        self.assertIn("等待對局", status)
        self.assertFalse(perc.in_match_snapshot())
        self.assertEqual(perc.fsm.phase, MatchPhase.IDLE)
        self.assertEqual(sum(perc.belief.exposed_cards.values()), 0)

        self.set_match(perc)
        status = perc.background_tick()  # 去抖第 1 tick 仍等待
        self.assertIn("等待對局", status)
        status = perc.background_tick()  # 第 2 tick 進入對局
        self.assertIn("對局 #", status)
        self.assertTrue(perc.in_match_snapshot())
        self.assertTrue(perc.hand_observed_snapshot())
        self.assertEqual(perc.hand_ids_snapshot(), ["a", "b"])

        self.set_menu(perc)
        for _ in range(3):
            status = perc.background_tick()
        self.assertIn("等待對局", status)
        self.assertFalse(perc.in_match_snapshot())
        self.assertEqual(perc.hand_ids_snapshot(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
