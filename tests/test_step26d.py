"""Step 26D 測試：Gemini 審查 Step25 採納修正。

涵蓋：choose 群組第一選項無計數不遮蔽後選項、fuse 素材
不足不白消耗條件資源（simulator 小修正）、明確計數器覆寫
清 pending/同步證據 extra/ok=False 不覆寫、防呆排除保留
動作 159、偵測 bool 不偽裝數值、Alt+S unit 佔位不重複計
連携、計數器顯示各欄上限、證據信心依先後手來源。
執行：python3 tests/test_step26d.py（在 step26/ 目錄下）
stub 模式同 test_step25c。
"""
import contextlib
import os
import random
import sys
import threading
import types
import unittest
from collections import Counter

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))


def _install_stubs():
    cv2 = types.ModuleType("cv2")
    cv2.COLOR_BGR2RGB = 4
    cv2.COLOR_BGR2HSV = 40
    cv2.RETR_EXTERNAL = 0
    cv2.CHAIN_APPROX_SIMPLE = 2
    cv2.cvtColor = lambda img, code: img
    cv2.resize = lambda img, size: np.zeros(
        (size[1], size[0], 3), dtype=np.uint8)
    cv2.absdiff = lambda a, b: np.abs(
        a.astype(int) - b.astype(int)).astype(np.uint8)
    cv2.inRange = lambda img, lo, hi: np.zeros(
        img.shape[:2], dtype=np.uint8)
    cv2.bitwise_or = lambda a, b: np.bitwise_or(a, b)
    cv2.findContours = lambda *a, **k: ([], None)
    cv2.boundingRect = lambda c: (0, 0, 20, 20)
    cv2.getRotationMatrix2D = lambda *a, **k: np.eye(
        2, 3, dtype=np.float32)
    cv2.warpAffine = lambda img, m, size: img
    sys.modules.setdefault("cv2", cv2)

    httpx = types.ModuleType("httpx")
    httpx.Client = object
    httpx.get = lambda *a, **k: None
    sys.modules.setdefault("httpx", httpx)

    imagehash = types.ModuleType("imagehash")

    class FakeHash:
        def __init__(self, bits):
            self.bits = tuple(bits)

        def __sub__(self, other):
            return sum(a != b for a, b in zip(self.bits, other.bits))

        def __str__(self):
            value = 0
            for b in self.bits:
                value = (value << 1) | int(b)
            return format(value, "016x")

    imagehash.phash = lambda img, hash_size=8: FakeHash([0] * 64)
    imagehash.hex_to_hash = lambda h: FakeHash([0] * 64)
    sys.modules.setdefault("imagehash", imagehash)

    rapid = types.ModuleType("rapidocr_onnxruntime")

    class RapidOCR:
        def __call__(self, img):
            return None, None

    rapid.RapidOCR = RapidOCR
    sys.modules.setdefault("rapidocr_onnxruntime", rapid)

    qt_widgets = types.ModuleType("PyQt6.QtWidgets")

    class QApplication:
        @staticmethod
        def clipboard():
            return None

    class QWidget:
        def setWindowFlags(self, flags):
            pass

        def setAttribute(self, attr):
            pass

        def setGeometry(self, *a):
            pass

        def update(self):
            pass

    qt_widgets.QApplication = QApplication
    qt_widgets.QWidget = QWidget
    qt_core = types.ModuleType("PyQt6.QtCore")
    qt_core.Qt = types.SimpleNamespace(
        WindowType=types.SimpleNamespace(
            FramelessWindowHint=1, WindowStaysOnTopHint=2,
            WindowTransparentForInput=4, Tool=8),
        WidgetAttribute=types.SimpleNamespace(
            WA_TranslucentBackground=1),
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

    torch = types.ModuleType("torch")
    nn = types.ModuleType("torch.nn")

    class Module:
        def __call__(self, *a, **k):
            raise NotImplementedError

        def to(self, device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return []

        def load_state_dict(self, state):
            self._state = state

        def state_dict(self):
            return {}

    class _Layer:
        def __init__(self, *a, **k):
            pass

        def __call__(self, x):
            return x

    nn.Module = Module
    nn.Sequential = _Layer
    nn.Linear = _Layer
    nn.LayerNorm = _Layer
    nn.GELU = _Layer
    nn.Tanh = _Layer
    functional = types.ModuleType("torch.nn.functional")
    functional.gelu = lambda x: x
    functional.softmax = lambda x, dim=-1: x
    functional.log_softmax = lambda x, dim=-1: x
    functional.mse_loss = lambda a, b: 0.0
    nn.functional = functional
    torch.nn = nn
    torch.Tensor = np.ndarray
    torch.device = lambda name: name
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.no_grad = contextlib.nullcontext
    torch.from_numpy = lambda arr: arr
    torch.tensor = lambda arr, device=None: np.asarray(arr)
    torch.optim = types.SimpleNamespace(
        AdamW=lambda *a, **k: types.SimpleNamespace(
            zero_grad=lambda: None, step=lambda: None))
    torch.load = lambda *a, **k: {}
    torch.save = lambda *a, **k: None
    sys.modules.setdefault("torch", torch)
    sys.modules.setdefault("torch.nn", nn)
    sys.modules.setdefault("torch.nn.functional", functional)


_install_stubs()

import config  # noqa: E402
from module_1_database import CardDatabase  # noqa: E402
from module_2_simulator import SVHeadlessEnv  # noqa: E402
from module_3_belief_tracker import OpponentBeliefTracker  # noqa: E402
from module_4_brain import choose_planned_action  # noqa: E402
from module_5_perception import (  # noqa: E402
    MatchLifecycleTracker, MatchPhase, card_counter_effects,
    detect_gameover, detect_in_match, format_counter_state)


def make_belief(cards=None):
    db = CardDatabase.__new__(CardDatabase)
    db.cards = dict(cards or {})
    belief = OpponentBeliefTracker.__new__(OpponentBeliefTracker)
    belief.db = db
    belief.all_archetypes = {}
    belief.active_class_id = "unknown"
    belief.class_source = None
    belief.class_uncertain = False
    belief.class_evidence = Counter()
    belief._class_evidence_order = []
    belief.exposed_cards = Counter()
    belief.known_hand_tokens = []
    belief._prev_board_counter = Counter()
    belief._lock = threading.RLock()
    return belief


def follower(cid):
    return {"id": cid, "name": cid, "type": "follower", "cost": 1,
            "atk": 2, "hp": 2, "keywords": [], "effects": {}}


class TestChooseCounter(unittest.TestCase):
    def test_first_option_without_counter_does_not_mask(self):
        card = {"id": "c", "effects_v2": {"branches": [
            {"trigger": "fanfare", "choose_group": 1,
             "condition_type": "none",
             "actions": [{"action_type": "draw", "value": 1}]},
            {"trigger": "fanfare", "choose_group": 1,
             "condition_type": "none",
             "actions": [{"action_type": "gain_evidence",
                          "value": 1}]},
        ]}}
        got = card_counter_effects(card)
        self.assertEqual(got["gain_evidence"], 1)
        self.assertTrue(got["conditional"])  # 多選項不確定

    def test_mutually_exclusive_options_not_summed(self):
        card = {"id": "c", "effects_v2": {"branches": [
            {"trigger": "fanfare", "choose_group": 1,
             "actions": [{"action_type": "gain_evidence",
                          "value": 1}]},
            {"trigger": "fanfare", "choose_group": 1,
             "actions": [{"action_type": "fuse", "value": 2}]},
        ]}}
        got = card_counter_effects(card)
        self.assertEqual((got["gain_evidence"],
                          got["fuse_materials"]), (1, 0))


class TestExplicitCounterOverride(unittest.TestCase):
    def test_rally_override_clears_pending(self):
        fsm = MatchLifecycleTracker(make_belief())
        fsm._pending_rally[0] = 2
        fsm.update_resources({"rally_count": 10})
        self.assertEqual(fsm._pending_rally[0], 0)
        self.assertEqual(fsm.resource_state()["rally_count"], 10)

    def test_evidence_override_syncs_extra(self):
        fsm = MatchLifecycleTracker(make_belief())
        fsm.phase = MatchPhase.MY_TURN
        fsm.turn = 3
        fsm.is_first_player = True
        fsm.first_player_source = "explicit"
        fsm.refresh_evidence()
        # Step136：證據無回合基線，未觀測時為 0。
        self.assertEqual(fsm.evidence_count[0], 0)
        fsm.update_resources({"evidence_count": 5})
        self.assertEqual(fsm._evidence_extra[0], 5)
        fsm.turn = 4  # 回合推進不增加證據
        fsm.refresh_evidence(turn_hint=4)
        self.assertEqual(fsm.evidence_count[0], 5)

    def test_low_confidence_override_ignored(self):
        fsm = MatchLifecycleTracker(make_belief())
        fsm.rally_count[0] = 7
        fsm.update_resources({"rally_count": 99,
                              "rally_count_ok": False})
        self.assertEqual(fsm.rally_count[0], 7)


class TestDetectionBoolAndDisplay(unittest.TestCase):
    def test_bool_not_numeric_signal(self):
        got = detect_in_match({
            "my_hp": True, "opp_hp": True,
            "my_hp_ok": True, "opp_hp_ok": True,
            "my_cur_pp": True, "my_max_pp": True, "pp_ok": True,
            "my_deck_count": True, "my_deck_count_ok": True,
            "end_turn_blue_ratio": True,
            "hand_count": True, "hand_count_ok": True})
        self.assertFalse(got["in_match"])
        self.assertEqual(got["score"], 0)
        self.assertFalse(detect_gameover(
            {"my_hp": False, "my_hp_ok": True}))

    def test_format_clamps_per_counter(self):
        text = format_counter_state({
            "evidence_count": 45, "opp_evidence_count": 99,
            "rally_count": 99, "fusion_count": 99,
            "opp_fusion_count": 99})
        self.assertIn("證30/30", text)
        self.assertIn("連60", text)
        self.assertIn("融40/40", text)

    def test_evidence_confidence_by_source(self):
        fsm = MatchLifecycleTracker(make_belief())
        fsm.phase = MatchPhase.MY_TURN
        fsm.turn = 2
        fsm.is_first_player = True
        fsm.first_player_source = "deck_count"
        fsm.refresh_evidence(turn_hint=2)
        self.assertEqual(
            fsm.counter_state()["confidence"]["evidence"],
            "medium")


class TestPlaceholderBoardIds(unittest.TestCase):
    def test_unit_placeholder_not_double_counted(self):
        cards = {"a": follower("a")}
        fsm = MatchLifecycleTracker(make_belief(cards))
        fsm.phase = MatchPhase.MY_TURN
        fsm.observe_board_state(my_count=0, my_ids=[])
        fsm.observe_board_state(my_count=1, my_ids=["unit"])
        self.assertEqual(fsm.rally_count[0], 0)  # 待辨識
        fsm.observe_board_state(my_count=1, my_ids=["a"])
        self.assertEqual(fsm.rally_count[0], 1)  # 只計一次
        fsm.observe_board_state(my_count=1, my_ids=["a"])
        self.assertEqual(fsm.rally_count[0], 1)

    def test_first_obs_placeholder_floor(self):
        fsm = MatchLifecycleTracker(make_belief())
        fsm.observe_board_state(my_count=3,
                                my_ids=["unit"] * 3)
        self.assertEqual(fsm.rally_count[0], 3)


class TestReservedActionGuard(unittest.TestCase):
    def test_159_never_meaningful(self):
        votes = np.zeros(160)
        votes[158] = 10
        mask = np.zeros(160)
        mask[158] = mask[159] = 1
        action, info = choose_planned_action(votes, mask)
        self.assertEqual(action, 158)
        self.assertEqual(info["meaningful_actions"], [])

    def test_only_159_is_no_legal(self):
        mask = np.zeros(160)
        mask[159] = 1
        action, _ = choose_planned_action(np.zeros(160), mask)
        self.assertEqual(action, 158)


def make_env():
    e = SVHeadlessEnv.__new__(SVHeadlessEnv)
    e.turn, e.active = 3, 0
    e.hp, e.max_pp, e.cur_pp = [20, 20], [5, 5], [5, 0]
    e.ep, e.sep = [2, 2], [2, 2]
    e.extra_pp_used = [False, False]
    e.combo_count, e.earth_sigils = [0, 0], [2, 0]
    e.graveyard, e.has_super_evolved = [0, 0], [False, False]
    e.hands, e.boards = [[], []], [[], []]
    e.decks = [[follower(f"d{i}") for i in range(10)],
               [follower(f"e{i}") for i in range(10)]]
    e.done, e.winner = False, -1
    e.last_illegal_action, e.illegal_count = None, 0
    e._ensure_state()
    e.rng.seed(7)
    return e


class TestFusePrecheck(unittest.TestCase):
    def _card(self, condition, thresh=1):
        return {"id": "x", "name": "x", "type": "follower",
                "cost": 1, "atk": 2, "hp": 2, "keywords": [],
                "effects": {},
                "effects_v2": {"branches": [{
                    "trigger": "fanfare",
                    "condition_type": condition,
                    "condition_threshold": thresh,
                    "choose_group": 0,
                    "actions": [
                        {"action_type": "fuse", "value": 2},
                        {"action_type": "draw", "value": 1}]}]}}

    def test_earth_rite_not_consumed_without_fuse_fodder(self):
        e = make_env()
        e.hands[0] = [follower("f1")]  # fuse 需 2，僅 1
        done = e.execute_compiled_branches(
            self._card("earth_rite"), trigger="fanfare")
        self.assertEqual(done, 0)
        self.assertEqual(e.earth_sigils[0], 2)  # 未白消耗
        self.assertEqual(e.fusion_count[0], 0)

    def test_burial_fodder_counted_in_fuse_need(self):
        e = make_env()
        e.hands[0] = [follower("f1"), follower("f2")]
        # 葬送 1 + fuse 2 需 3 張從者，僅 2 張不執行不消耗
        done = e.execute_compiled_branches(
            self._card("burial_rite"), trigger="fanfare")
        self.assertEqual(done, 0)
        self.assertEqual(len(e.hands[0]), 2)
        self.assertEqual(e.graveyard[0], 0)

    def test_fuse_executes_when_materials_sufficient(self):
        e = make_env()
        e.hands[0] = [follower(f"f{i}") for i in range(2)]
        done = e.execute_compiled_branches(
            self._card("earth_rite"), trigger="fanfare")
        self.assertEqual(done, 1)
        self.assertEqual(e.earth_sigils[0], 1)
        self.assertEqual(e.fusion_count[0], 2)


class TestContract(unittest.TestCase):
    def test_contract_unchanged(self):
        self.assertEqual(config.ACTION_SIZE, 160)
        self.assertEqual(config.GLOBAL_DIM, 18)


if __name__ == "__main__":
    unittest.main()
