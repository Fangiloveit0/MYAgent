"""Step 24 測試：單人 BOSS 戰實機修正。

涵蓋：血量 25/牌庫 45 對局即時偵測與選單防誤判、職業圖示
ROI 校準與曝光卡職業推斷收斂、Alt+S 結束回合防呆與勝率
顯示下限/未校準、特殊模式記牌標示、核心契約不變。
執行：python3 tests/test_step24.py（在 step24/ 目錄下）
stub 模式同 test_step18/20。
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
    InMatchDebouncer, MatchLifecycleTracker, ScreenPerception,
    detect_in_match, detect_mulligan_phase, parse_deck_count_text)
from module_6_overlay import tracker_panel_lines  # noqa: E402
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


SOLO_OBS = {"my_hp": 25, "opp_hp": 25, "my_hp_ok": True,
            "opp_hp_ok": True, "my_cur_pp": 2, "my_max_pp": 2,
            "pp_ok": True, "end_turn_blue_ratio": 0.2,
            "hand_count": 5, "hand_count_ok": True,
            "my_deck_count": 45, "my_deck_count_ok": True}
MENU_OBS = {"my_hp": 20, "opp_hp": 20, "my_hp_ok": False,
            "opp_hp_ok": False, "my_cur_pp": 0, "my_max_pp": 0,
            "pp_ok": False, "end_turn_blue_ratio": 0.0,
            "hand_count": 0, "hand_count_ok": False}


class TestInMatchSolo(unittest.TestCase):
    def test_solo_hp25_deck45_immediate_strong(self):
        detail = detect_in_match(SOLO_OBS)
        self.assertTrue(detail["in_match"])
        self.assertTrue(detail["strong"])
        self.assertTrue(detail["special_mode"]["special"])
        d = InMatchDebouncer(enter_ticks=2, exit_ticks=3)
        # 強訊號第 1 tick 即時進入，不等去抖
        self.assertTrue(d.update(detail["in_match"],
                                 strong=detail["strong"]))

    def test_solo_mulligan_pp_zero_enters(self):
        # 開局換牌 PP 0/0：血量+手牌+牌庫訊號即認定
        obs = dict(SOLO_OBS, my_cur_pp=0, my_max_pp=0,
                   pp_ok=False, end_turn_blue_ratio=0.0)
        detail = detect_in_match(obs)
        self.assertTrue(detail["in_match"])
        self.assertFalse(detail["signals"]["pp"])

    def test_solo_hp25_without_deck_ocr(self):
        obs = {k: v for k, v in SOLO_OBS.items()
               if "deck" not in k}
        self.assertTrue(detect_in_match(obs)["in_match"])

    def test_menu_signals_insufficient(self):
        self.assertFalse(detect_in_match(MENU_OBS)["in_match"])
        # 選單按鈕/手牌/牌庫誤讀齊全但血量 OCR 失敗：不認定
        obs = dict(MENU_OBS, end_turn_blue_ratio=0.3,
                   hand_count=5, hand_count_ok=True,
                   my_deck_count=45, my_deck_count_ok=True)
        self.assertFalse(detect_in_match(obs)["in_match"])
        # 血量單獨誤讀 25/25：僅 2 分不認定
        obs = dict(MENU_OBS, my_hp=25, opp_hp=25,
                   my_hp_ok=True, opp_hp_ok=True)
        self.assertFalse(detect_in_match(obs)["in_match"])
        # 血量超過上限 30 視為誤讀
        obs = dict(SOLO_OBS, my_hp=99)
        self.assertFalse(detect_in_match(obs)["signals"]["hp_pair"])

    def test_weak_signal_still_debounced(self):
        d = InMatchDebouncer(enter_ticks=2, exit_ticks=3)
        self.assertFalse(d.update(True, strong=False))
        self.assertTrue(d.update(True, strong=False))

    def test_mulligan_hp25(self):
        obs = {"my_hp": 25, "opp_hp": 25, "my_hp_ok": True,
               "opp_hp_ok": True, "my_max_pp": 0,
               "my_board_count": 0, "opp_board_count": 0,
               "is_my_turn": False, "hand_count": 4,
               "mulligan_btn_text": "決定"}
        self.assertTrue(detect_mulligan_phase(obs))
        self.assertTrue(detect_mulligan_phase(
            dict(obs, my_hp=20, opp_hp=20)))
        self.assertFalse(detect_mulligan_phase(
            dict(obs, my_hp=19, opp_hp=19)))

    def test_parse_deck_count(self):
        self.assertEqual(parse_deck_count_text("45"), (45, True))
        self.assertEqual(parse_deck_count_text("x36"), (36, True))
        self.assertEqual(parse_deck_count_text("999"), (None, False))
        self.assertEqual(parse_deck_count_text(""), (None, False))
        self.assertEqual(parse_deck_count_text(None), (None, False))


def make_belief():
    db = CardDatabase.__new__(CardDatabase)
    db.cards = {str(i): card(str(i), class_id=i)
                for i in range(1, 8)}
    db.cards["0"] = card("0", class_id=0)
    db.cards["61"] = card("61", class_id=6)
    db.cards["62"] = card("62", class_id=6)
    belief = OpponentBeliefTracker.__new__(OpponentBeliefTracker)
    belief.db = db
    belief.all_archetypes = {
        str(cls): [{"name": f"Arch{cls}", "prior": 1.0,
                    "deck_ids": [str(cls)] * 3 + ["0"] * 37}]
        for cls in range(1, 8)}
    belief.all_archetypes["1"] = [
        {"name": "Combo Forestcraft", "prior": 1.0,
         "deck_ids": ["1"] * 3 + ["0"] * 37}]
    belief.all_archetypes["6"] = [
        {"name": "Rabbit Havencraft", "prior": 1.0,
         "deck_ids": ["6", "61", "62"] + ["0"] * 37}]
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


class TestClassInference(unittest.TestCase):
    def test_roi_centers_calibrated(self):
        for key, (cx, cy) in (("opp_class_icon", (1295, 95)),
                              ("my_class_icon", (330, 910))):
            x1, y1, x2, y2 = config.ROI_MAP[key]
            self.assertAlmostEqual((x1 + x2) / 2 * 1920, cx,
                                   delta=2)
            self.assertAlmostEqual((y1 + y2) / 2 * 1080, cy,
                                   delta=2)
            self.assertIn(key, config.UNCALIBRATED_ROIS)

    def test_exposed_havencraft_converges_from_forest_prior(self):
        belief = make_belief()
        # 無曝光：跨職業 prior，top 不是確定推斷
        self.assertIn("prior", belief.get_top_prediction_label())
        belief.observe_opponent_board(["6"])
        self.assertEqual(belief.active_class_id, "6")
        self.assertEqual(belief.class_source, "exposed_cards")
        self.assertFalse(belief.class_uncertain)
        top_arch, top_p = max(belief.get_posteriors(),
                              key=lambda x: x[1])
        self.assertEqual(top_arch["name"], "Rabbit Havencraft")
        self.assertGreater(top_p, 0.9)
        snap = belief.snapshot_state()
        self.assertEqual(snap["class_evidence"], {"6": 1})

    def test_neutral_card_no_inference(self):
        belief = make_belief()
        belief.record_opponent_card("0")
        self.assertEqual(belief.active_class_id, "unknown")

    def test_conflict_majority_and_latest_tie(self):
        belief = make_belief()
        belief.record_opponent_card("1")   # 精靈
        belief.record_opponent_card("6")   # 主教，同票最新勝
        self.assertEqual(belief.active_class_id, "6")
        self.assertTrue(belief.class_uncertain)
        belief.record_opponent_card("61")  # 主教多數
        self.assertEqual(belief.active_class_id, "6")
        self.assertTrue(belief.class_uncertain)  # 仍有衝突證據
        self.assertEqual(
            infer_class_from_evidence({"1": 2, "6": 2},
                                      ["6", "1", "6", "1"]),
            ("1", True))
        self.assertEqual(infer_class_from_evidence({}),
                         ("unknown", False))
        self.assertEqual(
            infer_class_from_evidence({"0": 3}), ("unknown", False))

    def test_icon_set_and_evidence_protection(self):
        belief = make_belief()
        self.assertTrue(belief.set_opp_class("6", source="icon"))
        self.assertEqual(belief.class_source, "icon")
        belief2 = make_belief()
        belief2.record_opponent_card("6")
        belief2.record_opponent_card("61")
        # 證據多數主教，徽章誤判皇家不覆蓋、標記不確定
        self.assertFalse(belief2.set_opp_class("2", source="icon"))
        self.assertEqual(belief2.active_class_id, "6")
        self.assertTrue(belief2.class_uncertain)

    def test_reset_clears_evidence(self):
        belief = make_belief()
        belief.record_opponent_card("6")
        belief.reset_for_new_match("unknown")
        self.assertEqual(belief.active_class_id, "unknown")
        self.assertEqual(dict(belief.class_evidence), {})
        self.assertIsNone(belief.class_source)

    def test_fsm_syncs_inferred_class(self):
        belief = make_belief()
        fsm = MatchLifecycleTracker(belief)
        fsm.update({"in_match": True, "my_max_pp": 2,
                    "is_my_turn": True, "my_hp": 25, "opp_hp": 25,
                    "hand_ids": ["a"], "opp_board_ids": ["6"]})
        self.assertEqual(belief.active_class_id, "6")
        self.assertEqual(fsm.opp_class_id, "6")


def make_env():
    """合成狀態：PP 2/2、手牌含 1 費、對手場上 3/3+護符。"""
    db = synthetic_db()
    one = card("one", cost=1, atk=2, hp=2, class_id=2)
    db.cards["one"] = one
    env = SVHeadlessEnv.__new__(SVHeadlessEnv)
    env.turn, env.active = 2, 0
    env.hp = [25, 25]
    env.max_pp, env.cur_pp = [2, 2], [2, 0]
    env.ep, env.sep = [2, 2], [2, 2]
    env.extra_pp_used = [False, False]
    env.combo_count = [0, 0]
    env.earth_sigils = [0, 0]
    env.graveyard = [0, 0]
    env.has_super_evolved = [False, False]
    env.hands = [[one, card("big", cost=5, atk=5, hp=5)],
                 [card("x")]]
    env.decks = [[card(f"d{i}") for i in range(45)],
                 [card(f"e{i}") for i in range(45)]]
    env.boards = [[], [
        Follower(card("opp33", cost=3, atk=3, hp=3),
                 summon_sick=False),
        Follower(card("amu", cost=2, atk=0, hp=3, type="amulet"),
                 summon_sick=False)]]
    env.done, env.winner = False, -1
    env.last_illegal_action, env.illegal_count = None, 0
    return db, env


class TestPlanGuard(unittest.TestCase):
    def test_legal_mask_one_cost_playable(self):
        _db, env = make_env()
        mask = env.get_legal_mask()
        self.assertEqual(mask[0], 1.0)    # 1 費牌可打
        self.assertEqual(mask[158], 1.0)  # 結束回合亦合法

    def test_unknown_target_mode_not_blocked(self):
        _db, env = make_env()
        env.hands[0][0] = card("one", cost=1,
                               target="chosen_any_follower")
        self.assertEqual(env.get_legal_mask()[0], 1.0)

    def test_amulet_blocked_on_full_board(self):
        _db, env = make_env()
        env.boards[0] = [Follower(card(f"m{i}"),
                                  summon_sick=False)
                         for i in range(5)]
        env.hands[0][0] = card("amu2", cost=1, type="amulet")
        self.assertEqual(env.get_legal_mask()[0], 0.0)

    def test_first_step_not_end_turn_when_playable(self):
        db, env = make_env()

        def end_turn_biased(states):
            logits = np.zeros((len(states), 160), dtype=np.float32)
            logits[:, 158] = 10.0  # policy 強烈偏好結束回合
            return logits, np.full(len(states), -1.0,
                                   dtype=np.float32)

        brain = object.__new__(TacticalBrainV2)
        brain.db, brain.model, brain.device = db, None, None
        brain.sims, brain.target_ms = 16, 100000.0
        random.seed(1)
        actions, _wp = brain.plan_turn_safe(
            env, _StubBelief(db), num_trees=4,
            evaluator=end_turn_biased, sims=16)
        self.assertTrue(actions)
        self.assertNotEqual(actions[0]["action"], 158)
        self.assertEqual(actions[0]["action"], 0)
        self.assertTrue(actions[0]["guard"]["overridden"])
        self.assertIn("有合法出牌", actions[0]["reason"])

    def test_end_turn_allowed_with_clear_q_evidence(self):
        votes = np.zeros(160)
        votes[158] = 8.0
        votes[0] = 1.0
        mask = np.zeros(160)
        mask[0] = mask[158] = 1.0
        action, info = choose_planned_action(
            votes, mask, action_q={158: 0.6, 0: 0.1})
        self.assertEqual(action, 158)
        self.assertTrue(info["allowed_end_turn"])
        self.assertIn("明確評估結束回合最佳", info["reason"])
        # Q 差不足：改建議出牌
        action, info = choose_planned_action(
            votes, mask, action_q={158: 0.15, 0: 0.1})
        self.assertEqual(action, 0)
        self.assertTrue(info["overridden"])
        # 無出牌動作：結束回合正常
        mask2 = np.zeros(160)
        mask2[158] = 1.0
        action, _ = choose_planned_action(votes, mask2)
        self.assertEqual(action, 158)

    def test_win_prob_display_floor_and_uncalibrated(self):
        # Step 25C: <1%/>99% 必附未校準（不依賴旗標）
        self.assertEqual(format_win_prob(0.0), "<1%（未校準）")
        self.assertEqual(format_win_prob(0.0, uncalibrated=True),
                         "<1%（未校準）")
        self.assertEqual(format_win_prob(100.0), ">99%（未校準）")
        self.assertEqual(format_win_prob(62.0), "62.0%")
        reason = format_reason(["結束回合"], 0.0, uncalibrated=True)
        self.assertIn("勝率<1%（未校準）", reason)
        self.assertNotIn("0.0%", reason)

    def test_contract_shapes_and_ood_clamp(self):
        self.assertEqual(config.ACTION_SIZE, 160)
        self.assertEqual(config.GLOBAL_DIM, 32)
        db, env = make_env()
        g, hand, my_b, opp_b, _ids = env.encode_structured_state(db)
        self.assertEqual(g.shape, (32,))
        self.assertEqual(hand.shape, (9, 24))
        self.assertEqual(my_b.shape, (5, 24))
        self.assertEqual(opp_b.shape, (5, 24))
        # 血量 25 / 牌庫 45 比值夾至 1.0，不超分布
        self.assertEqual(float(g[1]), 1.0)
        self.assertEqual(float(g[9]), 1.0)


class TestSpecialModePanel(unittest.TestCase):
    def test_detect_special_mode(self):
        info = detect_special_mode(
            {"my_hp": 25, "opp_hp": 25, "my_deck_count": 45})
        self.assertTrue(info["special"])
        self.assertIn("牌庫顯示45，記牌以40張牌組計", info["note"])
        self.assertFalse(detect_special_mode(
            {"my_hp": 20, "opp_hp": 18,
             "my_deck_count": 36})["special"])
        # OCR 低信心/超上限不採信
        self.assertFalse(detect_special_mode(
            {"my_deck_count": 45,
             "my_deck_count_ok": False})["special"])
        self.assertFalse(detect_special_mode(
            {"my_hp": 99})["special"])
        self.assertTrue(detect_special_mode(
            {"opp_hp": 25})["special"])

    def test_panel_labels_mode_without_misdeduct(self):
        remaining = [card("a", "甲")] * 36  # 40 扣手牌 4
        panel = build_tracker_panel_data(
            remaining_cards=remaining, observed_deck_count=45,
            my_hp=25, opp_hp=25, opp_class_id="6",
            class_source="exposed_cards")
        self.assertEqual(panel["self"]["total_remaining"], 36)
        self.assertTrue(panel["self"]["special_mode"])
        texts = "\n".join(t for t, _ in tracker_panel_lines(panel))
        self.assertIn("牌庫顯示45，記牌以40張牌組計", texts)
        self.assertIn("不誤扣", texts)
        self.assertIn("對手職業：主教（曝光卡推斷）", texts)

    def test_build_from_managers_passes_mode_and_class(self):
        belief = make_belief()
        belief.record_opponent_card("6")
        panel = build_from_managers(
            None, belief, hand_ids=[],
            special_mode=detect_special_mode(
                {"my_deck_count": 45}))
        self.assertTrue(panel["self"]["special_mode"])
        self.assertEqual(panel["opponent"]["opp_class_name"],
                         "主教")


class FakeRing:
    def push(self, frame):
        return frame, 1.0


class TestBackgroundSoloTick(unittest.TestCase):
    def test_solo_tick_enters_immediately_and_labels_mode(self):
        perc = ScreenPerception.__new__(ScreenPerception)
        perc.db = types.SimpleNamespace(cards={})
        perc.deck_mgr = types.SimpleNamespace(
            active_deck_name="deck")
        perc.belief = make_belief()
        perc.fsm = MatchLifecycleTracker(perc.belief)
        perc.ring_buffer = FakeRing()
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
        # PP OCR 2/2、牌庫 OCR 45（同一 _ocr_text 依 ROI 區分
        # 不易，以裁切寬度粗分：PP ROI 較寬）
        perc._ocr_text = lambda img: (
            "2/2" if img.shape[1] > 100 else "45")
        perc._color_ratio = lambda img, rng: 0.2
        perc._read_int_safe = lambda img, key, d, lo, hi: (25, True)
        perc.hand_count_strategies = lambda frame: {
            "count": 5, "ok": True}
        perc.extract_all_hand_cards = lambda frame, pp: (
            [card("a", "甲", cost=1)], [])
        perc.detect_board_boxes = lambda frame, side: []
        perc._read_orb_count = lambda frame, k, rng, key: (2, True)
        status = perc.background_tick()  # 第 1 tick 即進入
        self.assertIn("對局 #", status)
        self.assertTrue(perc.in_match_snapshot())
        # 牌庫確認需兩 tick；第二 tick 後標示特殊模式
        status = perc.background_tick()
        self.assertIn("單人/特殊模式", status)
        self.assertTrue(perc.special_mode_snapshot()["special"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
