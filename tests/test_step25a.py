"""Step 25A 測試：live 計數器 FSM 累積 + 對局偵測防誤判矩陣。

涵蓋：證據先後手對稱基線與 gain_evidence、連携累計/本回合
（離手從者與場上差分對帳不重複、進化不計）、融合曝光推估、
新對局重置/等待不累積/誤退出寬限保留、快照組裝寫入 env、
diag/狀態列顯示、一般對戰即時進入不標特殊模式與選單/換牌/
單人/血量誤讀/PP 閃爍矩陣、核心契約不變。
執行：python3 tests/test_step25a.py（在 step25/ 目錄下）
stub 模式同 test_step24。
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
from explain import format_reason, format_win_prob  # noqa: E402
from module_1_database import CardDatabase  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from module_3_belief_tracker import (  # noqa: E402
    OpponentBeliefTracker, infer_class_from_evidence)
from module_4_brain import TacticalBrainV2, choose_planned_action  # noqa: E402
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
    c = {"id": cid, "name": name or f"卡{cid}", "cost": cost,
         "atk": atk, "hp": hp, "type": "follower",
         "target": "none", "keywords": [], "effects": {},
         "class_id": class_id, "is_deck_card": True}
    c.update(kw)
    return c



def v2_card(cid, actions, ctype="follower", condition="none",
            trigger="fanfare", choose_group=0, **kw):
    branches = []
    if actions:
        branches.append({
            "trigger": trigger, "condition_type": condition,
            "condition_threshold": 0, "choose_group": choose_group,
            "actions": [{"action_type": a, "value": v}
                        for a, v in actions]})
    return card(cid, type=ctype,
                effects_v2={"branches": branches}, **kw)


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


def tick(fsm, my_turn=True, max_pp=1, **kw):
    obs = {"in_match": True, "my_hp": 20, "opp_hp": 20,
           "my_max_pp": max_pp, "is_my_turn": my_turn}
    obs.update(kw)
    fsm.update(obs)
    return fsm


class TestEvidence(unittest.TestCase):
    def test_baselines_pure(self):
        # 先手：我 T 時我=T、敵=T-1；敵回合敵追平
        self.assertEqual(evidence_baselines(1, True, True), (1, 0))
        self.assertEqual(evidence_baselines(3, True, True), (3, 2))
        self.assertEqual(evidence_baselines(3, False, True), (3, 3))
        # 後手：敵先行，我 T 時敵=T；敵下一回合敵=T+1
        self.assertEqual(evidence_baselines(1, True, False), (1, 1))
        self.assertEqual(evidence_baselines(3, True, False), (3, 3))
        self.assertEqual(evidence_baselines(3, False, False), (3, 4))
        # 未知先後手：敵基線保守取低值
        self.assertEqual(evidence_baselines(3, True, None), (3, 2))

    def test_first_player_sequence(self):
        fsm = MatchLifecycleTracker(make_belief())
        # Step 28B 更正：起手皆 4 張，先後手由行動順序面板
        # 明確值傳入，不由手牌張數推斷
        tick(fsm, my_turn=False, max_pp=0, is_mulligan=True,
             hand_ids=["a", "b", "c", "d"],
             is_first_player=True)
        self.assertEqual(fsm.phase, MatchPhase.MULLIGAN)
        self.assertTrue(fsm.is_first_player)
        self.assertEqual(fsm.evidence_count, [0, 0])  # 換牌不啟動
        tick(fsm, my_turn=True, max_pp=1)
        self.assertEqual(fsm.evidence_count, [1, 0])
        tick(fsm, my_turn=False, max_pp=1)
        self.assertEqual(fsm.evidence_count, [1, 1])
        tick(fsm, my_turn=True, max_pp=2)
        self.assertEqual(fsm.evidence_count, [2, 1])
        tick(fsm, my_turn=False, max_pp=2)
        self.assertEqual(fsm.evidence_count, [2, 2])
        tick(fsm, my_turn=True, max_pp=3)
        self.assertEqual(fsm.evidence_count, [3, 2])
        self.assertEqual(fsm.counter_state()["confidence"]["evidence"],
                         "high")

    def test_second_player_sequence(self):
        fsm = MatchLifecycleTracker(make_belief())
        tick(fsm, my_turn=False, max_pp=0, is_mulligan=True,
             hand_ids=["a", "b", "c", "d"],
             is_first_player=False)
        self.assertFalse(fsm.is_first_player)
        tick(fsm, my_turn=False, max_pp=0)  # 對手 T1
        self.assertEqual(fsm.evidence_count, [0, 1])
        tick(fsm, my_turn=True, max_pp=1)
        self.assertEqual(fsm.evidence_count, [1, 1])
        tick(fsm, my_turn=False, max_pp=1)
        self.assertEqual(fsm.evidence_count, [1, 2])
        tick(fsm, my_turn=True, max_pp=2)
        self.assertEqual(fsm.evidence_count, [2, 2])

    def test_unknown_first_mid_match_join(self):
        fsm = MatchLifecycleTracker(make_belief())
        tick(fsm, my_turn=True, max_pp=5)
        self.assertIsNone(fsm.is_first_player)
        # 我方基線由回合推導、對手保守低估 1，信心 medium
        self.assertEqual(fsm.evidence_count, [5, 4])
        self.assertEqual(fsm.counter_state()["confidence"]["evidence"],
                         "medium")

    def test_gain_evidence_played_and_exposed(self):
        cards = {"ev": v2_card("ev", [("gain_evidence", 2)]),
                 "oev": v2_card("oev", [("gain_evidence", 1)],
                                class_id=2)}
        fsm = MatchLifecycleTracker(make_belief(cards))
        tick(fsm, my_turn=True, max_pp=3, is_first_player=True,
             hand_ids=["ev", "x"], opp_board_ids=[])
        self.assertEqual(fsm.evidence_count, [3, 2])
        tick(fsm, my_turn=True, max_pp=3, hand_ids=["x"],
             opp_board_ids=[])
        self.assertEqual(fsm.evidence_count, [5, 2])  # 基線3+增益2
        tick(fsm, my_turn=False, max_pp=3, opp_board_ids=["oev"])
        self.assertEqual(fsm.evidence_count, [5, 4])  # 基線3+增益1
        # 重複 tick 同一曝光不重複計
        tick(fsm, my_turn=False, max_pp=3, opp_board_ids=["oev"])
        self.assertEqual(fsm.evidence_count, [5, 4])


class TestRally(unittest.TestCase):
    def setUp(self):
        self.cards = {
            "f1": card("f1"), "f2": card("f2"),
            "sp": card("sp", type="spell"),
            "am": card("am", type="amulet"),
        }
        self.fsm = MatchLifecycleTracker(make_belief(self.cards))
        tick(self.fsm, my_turn=True, max_pp=3, is_first_player=True,
             hand_ids=["f1", "f2", "sp"], my_board_ids=[],
             opp_board_ids=[])

    def test_play_follower_no_double_count(self):
        # 離手從者 + 場上進場同一 tick 只計 1
        tick(self.fsm, my_turn=True, max_pp=3,
             hand_ids=["f2", "sp"], my_board_ids=["f1"],
             opp_board_ids=[])
        state = self.fsm.resource_state()
        self.assertEqual(state["rally_count"], 1)
        self.assertEqual(state["rally_this_turn"], 1)
        # 重複 tick 不灌水
        tick(self.fsm, my_turn=True, max_pp=3,
             hand_ids=["f2", "sp"], my_board_ids=["f1"],
             opp_board_ids=[])
        self.assertEqual(self.fsm.resource_state()["rally_count"], 1)

    def test_token_summon_and_spell(self):
        # 法術離手不計；場上新增 2 衍生物（未知 id）計 2
        tick(self.fsm, my_turn=True, max_pp=3,
             hand_ids=["f1", "f2"], my_board_ids=["tok", "tok"],
             opp_board_ids=[])
        state = self.fsm.resource_state()
        self.assertEqual(state["rally_count"], 2)
        self.assertEqual(state["rally_this_turn"], 2)
        self.assertEqual(
            self.fsm.counter_state()["confidence"]["rally"], "low")

    def test_follower_dies_same_turn(self):
        # 進場後同回合死亡：場上差分 0，離手訊號補計
        tick(self.fsm, my_turn=True, max_pp=3,
             hand_ids=["f2", "sp"], my_board_ids=[],
             opp_board_ids=[], graveyard=1, graveyard_ok=True)
        self.assertEqual(self.fsm.resource_state()["rally_count"], 1)
        self.assertEqual(self.fsm._last_graveyard_delta[0], 1)

    def test_amulet_excluded_and_evolve_not_rally(self):
        tick(self.fsm, my_turn=True, max_pp=3,
             hand_ids=["f1", "f2", "sp"], my_board_ids=["am"],
             opp_board_ids=[])
        self.assertEqual(self.fsm.resource_state()["rally_count"], 0)
        self.fsm.record_super_evolve(0)
        self.assertEqual(self.fsm.resource_state()["rally_count"], 0)

    def test_this_turn_resets(self):
        tick(self.fsm, my_turn=True, max_pp=3,
             hand_ids=["f2", "sp"], my_board_ids=["f1"],
             opp_board_ids=[])
        self.assertEqual(self.fsm.rally_this_turn, [1, 0])
        tick(self.fsm, my_turn=False, max_pp=3,
             my_board_ids=["f1"], opp_board_ids=["f2"])
        # 我方本回合歸零；對手進場計入對手本回合
        self.assertEqual(self.fsm.rally_this_turn, [0, 1])
        self.assertEqual(self.fsm.rally_count, [1, 1])
        tick(self.fsm, my_turn=True, max_pp=4,
             my_board_ids=["f1"], opp_board_ids=["f2"])
        self.assertEqual(self.fsm.rally_this_turn, [0, 0])
        self.assertEqual(self.fsm.rally_count, [1, 1])

    def test_opp_replacement_counts(self):
        tick(self.fsm, my_turn=False, max_pp=3,
             opp_board_ids=["f1"])
        tick(self.fsm, my_turn=False, max_pp=3,
             opp_board_ids=["f2"])  # f1 離場 f2 進場，淨張數不變
        self.assertEqual(self.fsm.rally_count[1], 2)

    def test_first_board_obs_floor(self):
        fsm = MatchLifecycleTracker(make_belief(self.cards))
        tick(fsm, my_turn=True, max_pp=6,
             my_board_ids=["f1", "f2", "am"],
             opp_board_ids=["f1"])
        # 中盤加入：累計下限=場上從者數（護符排除），本回合不計
        self.assertEqual(fsm.rally_count, [2, 1])
        self.assertEqual(fsm.rally_this_turn, [0, 0])

    def test_pending_without_board_obs(self):
        fsm = MatchLifecycleTracker(make_belief(self.cards))
        fsm.observe_hand_cards(["f1", "sp"])
        fsm.observe_hand_cards(["sp"])
        state = fsm.resource_state()
        self.assertEqual(state["rally_count"], 1)
        self.assertEqual(state["rally_this_turn"], 1)


class TestFusion(unittest.TestCase):
    def test_card_counter_effects_pure(self):
        c = v2_card("x", [("fuse", 2), ("gain_evidence", 1)])
        self.assertEqual(card_counter_effects(c),
                         {"gain_evidence": 1, "fuse_materials": 2,
                          "conditional": False})
        # 非 fanfare 不計；條件分支標 conditional
        c2 = v2_card("y", [("fuse", 1)], trigger="evolve")
        self.assertEqual(card_counter_effects(c2)["fuse_materials"], 0)
        c3 = v2_card("z", [("fuse", 1)], condition="rally")
        self.assertTrue(card_counter_effects(c3)["conditional"])
        self.assertEqual(card_counter_effects(None)["fuse_materials"], 0)
        self.assertEqual(card_counter_effects({})["gain_evidence"], 0)

    def test_my_and_opp_fusion_exposure(self):
        cards = {"fus": v2_card("fus", [("fuse", 2)]),
                 "ofus": v2_card("ofus", [("fuse", 1)], class_id=7)}
        fsm = MatchLifecycleTracker(make_belief(cards))
        tick(fsm, my_turn=True, max_pp=4, is_first_player=True,
             hand_ids=["fus", "x"], my_board_ids=[],
             opp_board_ids=[])
        tick(fsm, my_turn=True, max_pp=4, hand_ids=["x"],
             my_board_ids=["fus"], opp_board_ids=[])
        self.assertEqual(fsm.fusion_count, [2, 0])
        tick(fsm, my_turn=False, max_pp=4, opp_board_ids=["ofus"])
        self.assertEqual(fsm.fusion_count, [2, 1])
        # 重複曝光 tick 不重複計
        tick(fsm, my_turn=False, max_pp=4, opp_board_ids=["ofus"])
        tick(fsm, my_turn=False, max_pp=4, opp_board_ids=["ofus"])
        self.assertEqual(fsm.fusion_count, [2, 1])
        self.assertEqual(fsm.counter_state()["confidence"]["fusion"],
                         "medium")


class TestLifecycleCounters(unittest.TestCase):
    def _played_fsm(self):
        cards = {"f1": card("f1"),
                 "fus": v2_card("fus", [("fuse", 1)])}
        fsm = MatchLifecycleTracker(make_belief(cards))
        tick(fsm, my_turn=True, max_pp=3, is_first_player=True,
             hand_ids=["fus", "x"], my_board_ids=[],
             opp_board_ids=[], my_hp=18)
        tick(fsm, my_turn=True, max_pp=3, hand_ids=["x"],
             my_board_ids=["fus"], opp_board_ids=[], my_hp=18)
        return fsm

    def test_menu_no_accumulate_no_reset(self):
        fsm = self._played_fsm()
        before = fsm.counter_state()
        fsm.update({"in_match": False, "hand_ids": [],
                    "opp_board_ids": ["fus", "fus"]})
        fsm.update({"in_match": False})
        self.assertEqual(fsm.phase, MatchPhase.IDLE)
        after = fsm.counter_state()
        for key in ("evidence_count", "rally_count", "fusion_count"):
            self.assertEqual(after[key], before[key])

    def test_resume_grace_preserves_counters(self):
        fsm = self._played_fsm()
        fsm.update({"in_match": False, "now": 100.0})
        tick(fsm, my_turn=True, max_pp=3, my_hp=18, now=105.0,
             hand_ids=["x"], my_board_ids=["fus"],
             opp_board_ids=[])
        self.assertEqual(fsm.fusion_count, [1, 0])
        self.assertEqual(fsm.rally_count, [1, 0])
        self.assertEqual(fsm.evidence_count, [3, 2])

    def test_new_match_resets_counters(self):
        fsm = self._played_fsm()
        fsm.update({"in_match": False, "now": 100.0})
        # 超過寬限且血量跳回 20：新對局重置
        tick(fsm, my_turn=True, max_pp=1, my_hp=20, now=200.0,
             hand_ids=["a", "b", "c", "d"], my_board_ids=[],
             opp_board_ids=[])
        self.assertEqual(fsm.fusion_count, [0, 0])
        self.assertEqual(fsm.rally_count, [0, 0])
        self.assertEqual(fsm.evidence_count, [1, 0])

    def test_gameover_freezes_counters(self):
        fsm = self._played_fsm()
        tick(fsm, my_turn=True, max_pp=3, is_gameover=True,
             hand_ids=[], opp_board_ids=["fus"])
        self.assertEqual(fsm.phase, MatchPhase.GAME_OVER)
        self.assertEqual(fsm.fusion_count, [1, 0])


class TestSnapshotAssembly(unittest.TestCase):
    def test_apply_snapshot_state_counters(self):
        env = SVHeadlessEnv()
        apply_snapshot_state(env, {
            "evidence_count": 5, "opp_evidence_count": 4,
            "rally_count": 7, "opp_rally_count": 6,
            "rally_this_turn": 2, "opp_rally_this_turn": 0,
            "fusion_count": 3, "opp_fusion_count": 1})
        self.assertEqual(env.evidence_count, [5, 4])
        self.assertEqual(env.rally_count, [7, 6])
        self.assertEqual(env.fusion_count, [3, 1])
        # rally_this_turn 為 Step23 sim 欄位：有欄位時必須寫入，
        # 舊 sim 無欄位時容錯不崩潰（合併後自動生效）
        if hasattr(env, "rally_this_turn"):
            self.assertEqual(env.rally_this_turn, [2, 0])
        # clamp 防灌水
        apply_snapshot_state(env, {"evidence_count": 999,
                                   "rally_count": -5})
        self.assertEqual(env.evidence_count[0], 30)
        self.assertEqual(env.rally_count[0], 0)

    def test_counter_state_label_and_diag(self):
        fsm = MatchLifecycleTracker(make_belief())
        tick(fsm, my_turn=True, max_pp=4, is_first_player=True)
        state = fsm.counter_state()
        self.assertIn("計數 證據 我4/敵3", state["label"])
        self.assertIn("推估", state["label"])
        self.assertEqual(format_counter_state(state), state["label"])
        # 狀態列精簡保留計數段
        text = (f"對局 #1 | Turn 4 | {state['label']} | 牌組: x | "
                "對手: 構築A (50.0%)")
        compact = compact_status_text(text)
        self.assertIn("計數", compact)
        self.assertNotIn("牌組", compact)
        # diag 摘要含計數器來源/信心
        lines = "\n".join(format_diag_summary(
            None, None, counter_state=state))
        self.assertIn("計數 證據", lines)
        self.assertIn("信心", lines)

    def test_contract_shapes_with_counters(self):
        self.assertEqual(config.ACTION_SIZE, 160)
        self.assertEqual(config.GLOBAL_DIM, 18)
        db = synthetic_db()
        env = SVHeadlessEnv()
        apply_snapshot_state(env, {"evidence_count": 6,
                                   "rally_count": 9,
                                   "fusion_count": 2})
        env.hands[0] = [card("a")]
        g, hand, my_b, opp_b = env.encode_structured_state(db)
        self.assertEqual(g.shape, (18,))
        self.assertEqual(hand.shape, (9, 16))
        self.assertEqual(my_b.shape, (5, 16))
        self.assertEqual(opp_b.shape, (5, 16))
        self.assertEqual(env.get_legal_mask().shape, (160,))


NORMAL_OBS = {"my_hp": 20, "opp_hp": 20, "my_hp_ok": True,
              "opp_hp_ok": True, "my_cur_pp": 2, "my_max_pp": 2,
              "pp_ok": True, "end_turn_blue_ratio": 0.2,
              "hand_count": 5, "hand_count_ok": True,
              "my_deck_count": 34, "my_deck_count_ok": True}
MENU_OBS = {"my_hp": 20, "opp_hp": 20, "my_hp_ok": False,
            "opp_hp_ok": False, "my_cur_pp": 0, "my_max_pp": 0,
            "pp_ok": False, "end_turn_blue_ratio": 0.0,
            "hand_count": 0, "hand_count_ok": False}


class TestDetectionMatrix(unittest.TestCase):
    def test_normal_match_immediate_not_special(self):
        detail = detect_in_match(NORMAL_OBS)
        self.assertTrue(detail["in_match"])
        self.assertTrue(detail["strong"])
        self.assertFalse(detail["special_mode"]["special"])
        d = InMatchDebouncer(enter_ticks=2, exit_ticks=3)
        self.assertTrue(d.update(detail["in_match"],
                                 strong=detail["strong"]))

    def test_normal_opening_pp1_deck36(self):
        obs = dict(NORMAL_OBS, my_cur_pp=1, my_max_pp=1,
                   hand_count=4, my_deck_count=36)
        detail = detect_in_match(obs)
        self.assertTrue(detail["in_match"] and detail["strong"])
        self.assertFalse(detail["special_mode"]["special"])

    def test_menu_never_enters(self):
        for obs in (MENU_OBS,
                    # 選單按鈕/手牌/牌庫誤讀齊全但血量失敗
                    dict(MENU_OBS, end_turn_blue_ratio=0.3,
                         hand_count=5, hand_count_ok=True,
                         my_deck_count=36, my_deck_count_ok=True),
                    # 血量單獨誤讀 20/20 僅 2 分
                    dict(MENU_OBS, my_hp_ok=True, opp_hp_ok=True)):
            detail = detect_in_match(obs)
            self.assertFalse(detail["in_match"], obs)
            d = InMatchDebouncer(enter_ticks=2, exit_ticks=3)
            for _ in range(3):
                self.assertFalse(d.update(
                    detail["in_match"], strong=detail["strong"]))

    def test_mulligan_normal_and_solo(self):
        base = {"my_hp": 20, "opp_hp": 20, "my_hp_ok": True,
                "opp_hp_ok": True, "my_max_pp": 0,
                "my_board_count": 0, "opp_board_count": 0,
                "is_my_turn": False, "hand_count": 4,
                "mulligan_btn_text": "決定"}
        self.assertTrue(detect_mulligan_phase(base))
        # Turn1 正常對局（結束回合鈕亮）不誤判換牌
        self.assertFalse(detect_mulligan_phase(
            dict(base, is_my_turn=True)))
        # 場上有從者不誤判；按鈕文字不符不誤判
        self.assertFalse(detect_mulligan_phase(
            dict(base, opp_board_count=1)))
        self.assertFalse(detect_mulligan_phase(
            dict(base, mulligan_btn_text="開始")))
        solo = dict(base, my_hp=25, opp_hp=25, hand_count=4)
        self.assertTrue(detect_mulligan_phase(solo))
        detail = detect_in_match(dict(
            NORMAL_OBS, my_cur_pp=0, my_max_pp=0, pp_ok=False,
            is_mulligan=True))
        self.assertTrue(detail["in_match"] and detail["strong"])
        self.assertFalse(detail["special_mode"]["special"])

    def test_solo_25_45_special(self):
        obs = dict(NORMAL_OBS, my_hp=25, opp_hp=25,
                   my_deck_count=45)
        detail = detect_in_match(obs)
        self.assertTrue(detail["in_match"] and detail["strong"])
        self.assertTrue(detail["special_mode"]["special"])

    def test_hp_misread_rejected(self):
        # 血量誤讀 99：hp_pair 不成立，即使其餘訊號齊全不進入
        detail = detect_in_match(dict(NORMAL_OBS, my_hp=99))
        self.assertFalse(detail["signals"]["hp_pair"])
        self.assertFalse(detail["in_match"])
        # 血量誤讀 25/25 單獨出現：不進入（特殊標示不單獨觸發）
        detail = detect_in_match(dict(
            MENU_OBS, my_hp=25, opp_hp=25,
            my_hp_ok=True, opp_hp_ok=True))
        self.assertFalse(detail["in_match"])
        # 牌庫誤讀 99 不標特殊、其餘訊號仍可進入
        detail = detect_in_match(dict(NORMAL_OBS, my_deck_count=99))
        self.assertTrue(detail["in_match"])
        self.assertFalse(detail["special_mode"]["special"])

    def test_pp_flicker_still_in_match(self):
        # PP OCR 閃爍失敗：血量+手牌+牌庫仍認定（非強訊號去抖）
        detail = detect_in_match(dict(
            NORMAL_OBS, pp_ok=False, my_cur_pp=0, my_max_pp=0))
        self.assertTrue(detail["in_match"])
        self.assertFalse(detail["strong"])
        d = InMatchDebouncer(enter_ticks=2, exit_ticks=3)
        self.assertFalse(d.update(True, strong=False))
        self.assertTrue(d.update(True, strong=False))
        # PP 誤讀 cur>max：pp 訊號不成立，手牌+牌庫路徑仍進入
        detail = detect_in_match(dict(
            NORMAL_OBS, my_cur_pp=5, my_max_pp=2))
        self.assertFalse(detail["signals"]["pp"])
        self.assertTrue(detail["in_match"])
        # 僅血量+PP（無手牌/牌庫/按鈕）：認定但非強訊號
        detail = detect_in_match(dict(
            NORMAL_OBS, hand_count=0, hand_count_ok=False,
            my_deck_count=None, my_deck_count_ok=False,
            end_turn_blue_ratio=0.0))
        self.assertTrue(detail["in_match"])
        self.assertFalse(detail["strong"])

    def test_exit_debounce_and_gameover(self):
        d = InMatchDebouncer(enter_ticks=2, exit_ticks=3)
        self.assertTrue(d.update(True, strong=True))
        # 單 tick 血量誤讀/動畫遮擋不退出，連續 3 tick 才退出
        self.assertTrue(d.update(False))
        self.assertTrue(d.update(False))
        self.assertFalse(d.update(False))
        # 血量歸零：仍在對局畫面且判定結束，不誤判選單
        obs = dict(NORMAL_OBS, opp_hp=0)
        self.assertTrue(detect_in_match(obs)["in_match"])
        self.assertTrue(detect_gameover(obs))
        self.assertFalse(detect_gameover(NORMAL_OBS))


class TestSnapshotIntegration(unittest.TestCase):
    def test_capture_snapshot_writes_counters_to_env(self):
        cards = {"fus": v2_card("fus", [("fuse", 2)]),
                 "a": card("a"), "b": card("b")}
        belief = make_belief(cards)
        perc = ScreenPerception.__new__(ScreenPerception)
        perc.db = belief.db
        perc.deck_mgr = types.SimpleNamespace(
            active_deck_name="deck",
            get_remaining_self_deck=lambda h, seen: [card("d")] * 20)
        perc.belief = belief
        from module_5_perception import ZeroDiskRingBuffer
        perc.ring_buffer = ZeroDiskRingBuffer(1080, 1920)
        perc.fsm = MatchLifecycleTracker(belief)
        perc.last_known = {"my_hp": 20, "opp_hp": 20}
        perc.last_snapshot_meta = {}
        perc.camera = types.SimpleNamespace(
            grab=lambda: np.zeros((1080, 1920, 3), dtype=np.uint8))
        perc.ocr = lambda img: (None, None)
        perc._lock = threading.RLock()
        # FSM 已累積：T4 先手證據 4/3、打過融合卡（融合2、連携1）
        tick(perc.fsm, my_turn=True, max_pp=4, is_first_player=True,
             hand_ids=["fus", "a"], my_board_ids=[], opp_board_ids=[])
        tick(perc.fsm, my_turn=True, max_pp=4, hand_ids=["a"],
             my_board_ids=["fus"], opp_board_ids=["b"])
        self.assertEqual(perc.fsm.fusion_count, [2, 0])
        # Alt+S 快照：手牌 a、我方場上 fus、對手場上 b
        perc.extract_all_hand_cards = lambda frame, pp: (
            [cards["a"]], [config.ROI_MAP["my_hand_slots"][0]])
        perc.detect_board_boxes = lambda frame, side: \
            config.board_slot_boxes(1, side)
        # 我方格高 230px、對手 205px，以高度區分 stub 回傳
        perc.identify_board_slot = lambda img: (
            (cards["fus"], 2, 2) if img.shape[0] > 215
            else (cards["b"], 2, 2))
        perc._color_ratio = lambda img, hsv: 0.0
        perc._read_orb_count = lambda frame, roi, hsv, key: (2, True)
        perc._read_int_safe = lambda img, key, d, lo, hi: (
            (20, True) if "hp" in key else (0, True))
        perc._extract_opp_class_icon = lambda frame: {
            "opp_class_id": "unknown"}
        perc._extract_class_icon = lambda frame, key: {
            "opp_class_id": "unknown"}
        perc._read_deck_count = lambda frame, key: (33, True)
        env, _boxes = perc.capture_full_snapshot()
        self.assertIsNotNone(env)
        # 計數器寫入 env 供 ISMCTS（非預設 0），連按不灌水
        self.assertEqual(env.evidence_count, [4, 3])
        self.assertEqual(env.fusion_count, [2, 0])
        self.assertEqual(env.rally_count, [1, 1])
        self.assertIn("counters", perc.last_snapshot_meta)
        self.assertEqual(
            perc.last_snapshot_meta["counters"]["fusion_count"], 2)
        env2, _ = perc.capture_full_snapshot()
        self.assertEqual(env2.fusion_count, [2, 0])
        self.assertEqual(env2.rally_count, [1, 1])

    def test_background_status_shows_counters(self):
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
        perc._ocr_text = lambda img: (
            "2/2" if img.shape[1] > 100 else "34")
        perc._color_ratio = lambda img, rng: 0.2
        perc._read_int_safe = lambda img, key, d, lo, hi: (20, True)
        perc.hand_count_strategies = lambda frame: {
            "count": 5, "ok": True}
        perc.extract_all_hand_cards = lambda frame, pp: (
            [card("a")], [])
        perc.detect_board_boxes = lambda frame, side: []
        perc._read_orb_count = lambda frame, k, rng, key: (2, True)
        status = perc.background_tick()
        self.assertIn("對局 #", status)
        self.assertIn("計數 證據", status)
        self.assertNotIn("單人/特殊模式", status)
        self.assertIn("evidence_count",
                      perc.counter_state_snapshot())


if __name__ == "__main__":
    unittest.main(verbosity=2)
