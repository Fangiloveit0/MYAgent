"""Step 25C 測試：Gemini 審查 Step24 採納修正（子任務 D）。

涵蓋：防呆 meaningful 擴大（攻擊/進化/超進化/額外PP）+
action_visits Q 證明門檻、特殊模式 latch（確認訊號觸發、
降回門檻不消失、離開對局重置、快照 raw 不繞過且傳 hp_ok）、
belief uncertain 優勢制與徽章 winner>=2、勝率 <1%/>99%
必附未校準、牌庫確認值過期/candidate 清理、核心契約不變。
執行：python3 tests/test_step25c.py（在 step25/ 目錄下）
stub 模式同 test_step24/25a。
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
from bench import _StubBelief, synthetic_db  # noqa: E402
from explain import (  # noqa: E402
    format_reason, format_win_prob, is_value_saturated,
    value_to_win_prob)
from module_1_database import CardDatabase  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from module_3_belief_tracker import (  # noqa: E402
    OpponentBeliefTracker, infer_class_from_evidence)
from module_4_brain import (  # noqa: E402
    END_TURN_MIN_Q_VISITS, TacticalBrainV2, choose_planned_action)
from module_5_perception import (  # noqa: E402
    InMatchDebouncer, MatchLifecycleTracker, MatchPhase,
    ScreenPerception, apply_snapshot_state, card_counter_effects,
    detect_gameover, detect_in_match, detect_mulligan_phase,
    evidence_baselines, format_counter_state)
from module_6_overlay import compact_status_text  # noqa: E402
from module_7_calibrator import format_diag_summary  # noqa: E402
from tracker_panel import (  # noqa: E402
    build_from_managers, build_tracker_panel_data,
    detect_special_mode)


def card(cid, name=None, cost=1, atk=2, hp=2, class_id=6, **kw):
    c = {"id": cid, "name": name or f"卡{cid}", "type": "follower",
         "cost": cost, "atk": atk, "hp": hp, "target": "none",
         "keywords": [], "effects": {}, "class_id": class_id,
         "is_deck_card": True}
    c.update(kw)
    return c


def make_belief(cards=None):
    db = CardDatabase.__new__(CardDatabase)
    db.cards = dict(cards or {})
    belief = OpponentBeliefTracker.__new__(OpponentBeliefTracker)
    belief.db = db
    belief.all_archetypes = {
        str(cls): [{"name": f"Arch{cls}", "prior": 1.0,
                    "deck_ids": ["0"] * 40}] for cls in range(1, 8)}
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


def votes_mask(vote_map, legal):
    votes = np.zeros(160)
    for a, v in vote_map.items():
        votes[a] = v
    mask = np.zeros(160)
    for a in legal:
        mask[a] = 1.0
    return votes, mask


class TestGuardMeaningful(unittest.TestCase):
    def test_attack_evolve_super_extra_pp_guarded(self):
        # 僅攻擊/進化/超進化/額外PP 合法、搜尋偏好結束回合：
        # 防呆改建議該行動（Step24 只看出牌會直接放行結束）
        for action, kind in ((130, "攻擊"), (117, "進化"),
                             (122, "超進化"), (157, "額外PP")):
            with self.subTest(action=action):
                votes, mask = votes_mask(
                    {158: 8.0, action: 1.0}, [action, 158])
                chosen, info = choose_planned_action(votes, mask)
                self.assertEqual(chosen, action)
                self.assertTrue(info["overridden"])
                self.assertIn(f"有合法{kind}", info["reason"])
                self.assertIn(f"改建議{kind}", info["reason"])
                self.assertEqual(info["meaningful_actions"],
                                 [action])

    def test_end_allowed_clear_q_and_visits(self):
        votes, mask = votes_mask({158: 8.0, 130: 1.0}, [130, 158])
        chosen, info = choose_planned_action(
            votes, mask, action_q={158: 0.6, 130: 0.1},
            action_visits={158: 8, 130: 3})
        self.assertEqual(chosen, 158)
        self.assertTrue(info["allowed_end_turn"])
        self.assertIn("明確評估結束回合最佳", info["reason"])
        self.assertIn("攻擊", info["reason"])

    def test_visits_below_minimum_blocks_q_proof(self):
        self.assertEqual(END_TURN_MIN_Q_VISITS, 3)
        votes, mask = votes_mask({158: 8.0, 130: 1.0}, [130, 158])
        for visits in ({158: 1, 130: 9}, {158: 9, 130: 2},
                       {158: 9}, {}):
            with self.subTest(visits=visits):
                chosen, info = choose_planned_action(
                    votes, mask, action_q={158: 0.6, 130: 0.1},
                    action_visits=visits)
                self.assertEqual(chosen, 130)
                self.assertTrue(info["overridden"])
                self.assertFalse(info["visits_ok"])
                self.assertIn("visits 不足", info["reason"])

    def test_no_visits_provided_keeps_step24_proof(self):
        # 未提供 action_visits（舊呼叫端）維持 Q+票數判定
        votes, mask = votes_mask({158: 8.0, 0: 1.0}, [0, 158])
        chosen, info = choose_planned_action(
            votes, mask, action_q={158: 0.6, 0: 0.1})
        self.assertEqual(chosen, 158)
        self.assertTrue(info["allowed_end_turn"])

    def test_q_proof_must_beat_best_meaningful_q(self):
        # 票數最佳出牌 Q 低、另一攻擊 Q 高：證明須勝過最高 Q
        votes, mask = votes_mask(
            {158: 10.0, 0: 5.0, 130: 1.0}, [0, 130, 158])
        chosen, info = choose_planned_action(
            votes, mask,
            action_q={158: 0.6, 0: 0.1, 130: 0.55},
            action_visits={158: 10, 0: 5, 130: 4})
        self.assertEqual(info["proof_action"], 130)
        self.assertTrue(info["overridden"])
        self.assertEqual(chosen, 0)  # 改選票數最佳 meaningful

    def test_only_end_turn_and_normal_best(self):
        votes, mask = votes_mask({158: 8.0}, [158])
        chosen, info = choose_planned_action(votes, mask)
        self.assertEqual(chosen, 158)
        self.assertTrue(info["allowed_end_turn"])
        votes, mask = votes_mask({158: 1.0, 130: 8.0}, [130, 158])
        chosen, info = choose_planned_action(votes, mask)
        self.assertEqual(chosen, 130)
        self.assertFalse(info["overridden"])


class TestBeliefAdvantage(unittest.TestCase):
    def test_uncertain_advantage_threshold(self):
        self.assertEqual(
            infer_class_from_evidence({"6": 3, "1": 1}), ("6", False))
        self.assertEqual(
            infer_class_from_evidence({"6": 2, "1": 1}), ("6", True))
        self.assertEqual(
            infer_class_from_evidence({"6": 2, "1": 2},
                                      ["6", "1"]), ("1", True))
        self.assertEqual(
            infer_class_from_evidence({"6": 4, "1": 2}), ("6", False))
        self.assertEqual(
            infer_class_from_evidence({"6": 3, "1": 2}), ("6", True))
        self.assertEqual(
            infer_class_from_evidence({"6": 1}), ("6", False))

    def test_noise_then_majority_clears_uncertain(self):
        cards = {"e1": card("e1", class_id=1),
                 "b1": card("b1", class_id=6),
                 "b2": card("b2", class_id=6),
                 "b3": card("b3", class_id=6)}
        belief = make_belief(cards)
        belief.record_opponent_card("e1")   # 雜訊精靈 1
        belief.record_opponent_card("b1")
        belief.record_opponent_card("b2")   # 2:1 仍不確定
        self.assertEqual(belief.active_class_id, "6")
        self.assertTrue(belief.class_uncertain)
        belief.record_opponent_card("b3")   # 3:1 優勢解除
        self.assertFalse(belief.class_uncertain)

    def test_badge_blocked_only_by_winner_evidence(self):
        cards = {"e1": card("e1", class_id=1),
                 "b1": card("b1", class_id=6),
                 "b2": card("b2", class_id=6)}
        # 1:1 同票（總數 2、winner 僅 1）：徽章可仲裁
        belief = make_belief(cards)
        belief.record_opponent_card("e1")
        belief.record_opponent_card("b1")
        self.assertTrue(belief.set_opp_class("1", source="icon"))
        self.assertEqual(belief.active_class_id, "1")
        self.assertTrue(belief.class_uncertain)
        # winner 主教 2 張：徽章誤判皇家被擋
        belief2 = make_belief(cards)
        belief2.record_opponent_card("b1")
        belief2.record_opponent_card("b2")
        self.assertFalse(belief2.set_opp_class("2", source="icon"))
        self.assertEqual(belief2.active_class_id, "6")
        self.assertTrue(belief2.class_uncertain)


class TestWinProbThresholds(unittest.TestCase):
    def test_extreme_always_uncalibrated(self):
        self.assertEqual(format_win_prob(0.0), "<1%（未校準）")
        self.assertEqual(format_win_prob(0.5), "<1%（未校準）")
        self.assertEqual(format_win_prob(99.5), ">99%（未校準）")
        self.assertEqual(format_win_prob(100.0), ">99%（未校準）")
        # 邊界 1.0/99.0 非極端顯示，不強制標記
        self.assertEqual(format_win_prob(1.0), "1.0%")
        self.assertEqual(format_win_prob(99.0), "99.0%")
        self.assertEqual(format_win_prob(62.0), "62.0%")
        self.assertEqual(format_win_prob(62.0, uncalibrated=True),
                         "62.0%（未校準）")
        self.assertIn("勝率<1%（未校準）",
                      format_reason(["結束回合"], 0.0))

    def test_saturation_aligned_with_display(self):
        for v in (0.979, -0.979, 0.0):
            self.assertFalse(is_value_saturated(v), v)
        for v in (0.98, -0.98, 0.99, -0.99, 0.999, -0.999):
            self.assertTrue(is_value_saturated(v), v)
        self.assertFalse(is_value_saturated("bad"))
        # value -0.99 -> 0.5% 顯示 <1% 且必附未校準（舊漏標）
        prob = value_to_win_prob(-0.99)
        self.assertEqual(format_win_prob(prob), "<1%（未校準）")
        prob = value_to_win_prob(0.99)
        self.assertEqual(format_win_prob(prob), ">99%（未校準）")


def bare_perception():
    perc = ScreenPerception.__new__(ScreenPerception)
    perc._lock = threading.RLock()
    perc.last_special_mode = detect_special_mode({})
    return perc


class TestDeckConfirmExpiry(unittest.TestCase):
    def test_failure_clears_candidate(self):
        perc = bare_perception()
        self.assertIsNone(perc._confirm_deck_count(45, True))
        self.assertIsNone(perc._confirm_deck_count(None, False))
        # 45、失敗、44 不得當連續兩 tick 確認
        self.assertIsNone(perc._confirm_deck_count(44, True))
        self.assertEqual(perc._confirm_deck_count(44, True), 44)

    def test_confirmed_value_expires(self):
        perc = bare_perception()
        self.assertIsNone(perc._confirm_deck_count(45, True))
        self.assertEqual(perc._confirm_deck_count(45, True), 45)
        # 連續失敗：齡期內回確認值，超過上限過期回 None
        self.assertEqual(perc._confirm_deck_count(None, False), 45)
        self.assertEqual(perc._confirm_deck_count(None, False), 45)
        self.assertEqual(perc._confirm_deck_count(None, False), 45)
        self.assertIsNone(perc._confirm_deck_count(None, False))
        # 過期後可重新兩 tick 確認
        self.assertIsNone(perc._confirm_deck_count(43, True))
        self.assertEqual(perc._confirm_deck_count(43, True), 43)

    def test_wild_reads_age_out_confirmed(self):
        perc = bare_perception()
        perc._confirm_deck_count(45, True)
        self.assertEqual(perc._confirm_deck_count(45, True), 45)
        self.assertEqual(perc._confirm_deck_count(30, True), 45)
        self.assertEqual(perc._confirm_deck_count(20, True), 45)
        self.assertEqual(perc._confirm_deck_count(10, True), 45)
        self.assertIsNone(perc._confirm_deck_count(5, True))


class TestSpecialLatch(unittest.TestCase):
    def test_hp_needs_two_consecutive_ticks(self):
        perc = bare_perception()
        info = perc._update_special_mode(25, True, 25, True, None)
        self.assertFalse(info["special"])   # 單 tick 誤讀不觸發
        info = perc._update_special_mode(25, True, 20, True, None)
        self.assertTrue(info["special"])
        self.assertTrue(info["latched"])

    def test_hp_flicker_and_not_ok_never_latch(self):
        perc = bare_perception()
        perc._update_special_mode(25, True, 20, True, None)
        perc._update_special_mode(20, True, 20, True, None)
        info = perc._update_special_mode(25, True, 20, True, None)
        self.assertFalse(info["special"])   # 非連續
        perc2 = bare_perception()
        for _ in range(3):
            info = perc2._update_special_mode(
                25, False, 25, False, None)
        self.assertFalse(info["special"])   # hp_ok=False 不採信

    def test_latch_survives_drop_and_reset_clears(self):
        perc = bare_perception()
        perc._update_special_mode(25, True, 25, True, 45)
        info = perc._update_special_mode(25, True, 25, True, 45)
        self.assertTrue(info["special"])
        self.assertIn("牌庫顯示45", info["note"])
        # 血量/牌庫降回門檻、確認值過期：latch 不消失，
        # note 改通用、不顯示陳舊張數
        info = perc._update_special_mode(12, True, 9, True, None)
        self.assertTrue(info["special"])
        self.assertTrue(info["latched"])
        self.assertNotIn("牌庫顯示", info["note"])
        self.assertIn("不誤扣", info["note"])
        info = perc._update_special_mode(12, False, 9, False, 34)
        self.assertTrue(info["special"])
        # 離開對局/新局重置後須重新確認
        perc._reset_special_mode_state()
        self.assertFalse(perc.special_mode_snapshot()["special"])
        info = perc._update_special_mode(25, True, 25, True, None)
        self.assertFalse(info["special"])

    def test_confirmed_deck_alone_latches(self):
        perc = bare_perception()
        # deck_confirmed 已是兩 tick 確認值，單次傳入即可觸發
        info = perc._update_special_mode(20, True, 20, True, 45)
        self.assertTrue(info["special"])
        self.assertTrue(info["latched"])


def make_tick_perception(state):
    belief = make_belief({"a": card("a")})
    perc = ScreenPerception.__new__(ScreenPerception)
    perc.db = belief.db
    perc.deck_mgr = types.SimpleNamespace(active_deck_name="deck")
    perc.belief = belief
    perc.fsm = MatchLifecycleTracker(belief)
    perc.ring_buffer = types.SimpleNamespace(
        push=lambda frame: (frame, 1.0))
    perc.camera = types.SimpleNamespace(
        grab=lambda: np.zeros((1080, 1920, 3), dtype=np.uint8))
    perc.last_known = {}
    perc.last_hand_ids = []
    perc.last_hand_cards = []
    perc.last_hp = {}
    perc._in_match_debouncer = InMatchDebouncer()
    perc.in_match = False
    perc.hand_observed = False
    perc._lock = threading.RLock()
    perc._class_icon_templates = {}
    perc.last_special_mode = detect_special_mode({})
    perc._ocr_text = lambda img: (
        state["pp"] if img.shape[1] > 100 else state["deck"])
    perc._color_ratio = lambda img, rng: state["blue"]
    perc._read_int_safe = lambda img, key, d, lo, hi: (
        state["hp"], state["hp_ok"])
    perc.hand_count_strategies = lambda frame: {
        "count": state["hand"], "ok": state["hand"] > 0}
    perc.extract_all_hand_cards = lambda frame, pp: (
        [card("a")], [])
    perc.detect_board_boxes = lambda frame, side: []
    perc._read_orb_count = lambda frame, k, rng, key: (2, True)
    return perc


class TestSpecialLatchIntegration(unittest.TestCase):
    def test_background_latch_then_menu_reset(self):
        state = {"pp": "2/2", "deck": "45", "blue": 0.2,
                 "hp": 25, "hp_ok": True, "hand": 5}
        perc = make_tick_perception(state)
        perc.background_tick()              # 第 1 tick 進入
        status = perc.background_tick()     # 確認後 latch
        self.assertIn("單人/特殊模式", status)
        self.assertTrue(perc.special_mode_snapshot()["latched"])
        self.assertTrue(
            perc.last_in_match_detail["special_mode"]["special"])
        # 中途血量/牌庫降回門檻：標籤不消失
        state.update(hp=15, deck="34", pp="5/5")
        status = perc.background_tick()
        self.assertIn("單人/特殊模式", status)
        self.assertTrue(perc.special_mode_snapshot()["special"])
        # 回選單（去抖 3 tick）後 latch 清除、不殘留
        state.update(pp="x", deck="", blue=0.0, hp=20,
                     hp_ok=False, hand=0)
        for _ in range(3):
            status = perc.background_tick()
        self.assertIn("等待對局", status)
        self.assertFalse(perc.special_mode_snapshot()["special"])
        self.assertFalse(
            perc.last_in_match_detail["special_mode"]["special"])


def make_snapshot_perception(state):
    belief = make_belief({"a": card("a")})
    perc = ScreenPerception.__new__(ScreenPerception)
    perc.db = belief.db
    perc.deck_mgr = types.SimpleNamespace(
        active_deck_name="deck",
        get_remaining_self_deck=lambda h, seen: [card("d")] * 20)
    perc.belief = belief
    perc.ring_buffer = types.SimpleNamespace(
        push=lambda frame: (frame, 1.0))
    perc.fsm = MatchLifecycleTracker(belief)
    perc.last_known = {}
    perc.last_snapshot_meta = {}
    perc.camera = types.SimpleNamespace(
        grab=lambda: np.zeros((1080, 1920, 3), dtype=np.uint8))
    perc._lock = threading.RLock()
    perc.last_special_mode = detect_special_mode({})
    perc._ocr_text = lambda img: "2/2"
    perc.extract_all_hand_cards = lambda frame, pp: (
        [card("a")], [config.ROI_MAP["my_hand_slots"][0]])
    perc.detect_board_boxes = lambda frame, side: []
    perc.identify_board_slot = lambda img: (card("a"), 2, 2)
    perc._color_ratio = lambda img, hsv: 0.0
    perc._read_orb_count = lambda frame, roi, hsv, key: (2, True)
    perc._read_int_safe = lambda img, key, d, lo, hi: (
        (state["hp"], state["hp_ok"]) if "hp" in key
        else (0, True))
    perc._extract_opp_class_icon = lambda frame: {
        "opp_class_id": "unknown"}
    perc._extract_class_icon = lambda frame, key: {
        "opp_class_id": "unknown"}
    perc._read_deck_count = lambda frame, key: (
        state["deck"], state["deck_ok"])
    return perc


class TestSnapshotNoRawBypass(unittest.TestCase):
    def test_snapshot_raw_does_not_latch(self):
        # raw 血量 25（ok）+ 牌庫 45 單次快照不得覆寫特殊模式
        state = {"hp": 25, "hp_ok": True, "deck": 45,
                 "deck_ok": True}
        perc = make_snapshot_perception(state)
        env, _ = perc.capture_full_snapshot()
        self.assertIsNotNone(env)
        meta = perc.last_snapshot_meta
        self.assertTrue(meta["special_mode_raw"]["special"])
        self.assertFalse(meta["special_mode"]["special"])
        self.assertEqual(meta["special_mode_source"],
                         "confirmed_latch")
        self.assertFalse(perc.special_mode_snapshot()["special"])

    def test_snapshot_hp_not_ok_raw_rejected(self):
        # OCR 失敗回退 last-known 血量 25 + hp_ok=False：
        # raw 診斷亦不採信血量（牌庫正常時 raw 非特殊）
        state = {"hp": 25, "hp_ok": False, "deck": 34,
                 "deck_ok": True}
        perc = make_snapshot_perception(state)
        perc.capture_full_snapshot()
        meta = perc.last_snapshot_meta
        self.assertFalse(meta["special_mode_raw"]["special"])
        self.assertFalse(meta["special_mode"]["special"])

    def test_snapshot_keeps_existing_latch(self):
        state = {"hp": 15, "hp_ok": True, "deck": 34,
                 "deck_ok": True}
        perc = make_snapshot_perception(state)
        perc._update_special_mode(25, True, 25, True, 45)
        perc._update_special_mode(25, True, 25, True, 45)
        self.assertTrue(perc.special_mode_snapshot()["special"])
        perc.capture_full_snapshot()
        meta = perc.last_snapshot_meta
        self.assertFalse(meta["special_mode_raw"]["special"])
        self.assertTrue(meta["special_mode"]["special"])
        self.assertTrue(perc.special_mode_snapshot()["special"])


class TestContract(unittest.TestCase):
    def test_core_contract_unchanged(self):
        self.assertEqual(config.ACTION_SIZE, 160)
        self.assertEqual(config.GLOBAL_DIM, 32)


if __name__ == "__main__":
    unittest.main(verbosity=2)
