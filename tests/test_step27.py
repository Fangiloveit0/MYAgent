"""Step 27 測試：換牌（mulligan）實機校準。

涵蓋：ROI 幾何（CHANGE/KEEP 8 格、決定鈕、行動順序面板）、
多訊號計分偵測（標題/提示/決定鈕藍色/行動順序，非換牌不
顯示）、先攻/後攻解析、8 格卡名橫幅 OCR 辨識與空位偵測、
證據連携皇家建議原則（低費/3費保留、後攻留一張5費、9費與
重複換掉、先後手差異；Step 28B 更正先攻/後攻起手皆
4 張、後攻補償 Bonus PP，張數 != 4/未辨識的部分建議
容錯詳見 test_step28b）、overlay
卡位標記與面板位置、diag 格式化、background tick 整合
（進入換牌/靜止重用/離開去抖清除）。
執行：python3 tests/test_step27.py（在 step27/ 目錄下）
stub 模式同 test_step25a（cv2.resize 改為真放大供橫幅 OCR
假物件以顏色辨識格位）。
"""
import contextlib
import os
import sys
import threading
import types
import unittest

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

    def _resize(img, size, interpolation=None):
        # 最近鄰放大（保留平均顏色供假 OCR 辨識格位）
        h, w = img.shape[:2]
        ys = (np.arange(size[1]) * h // size[1]).clip(0, h - 1)
        xs = (np.arange(size[0]) * w // size[0]).clip(0, w - 1)
        return img[ys][:, xs]

    cv2.resize = _resize
    cv2.INTER_CUBIC = 2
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
    cv2.imwrite = lambda path, img: True
    cv2.rectangle = lambda *a, **k: None
    cv2.putText = lambda *a, **k: None
    cv2.FONT_HERSHEY_SIMPLEX = 0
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

    # PIL 為真套件（同其他 step 測試不 stub）


_install_stubs()

import config  # noqa: E402
from module_1_database import match_card_name  # noqa: E402
from module_5_perception import (  # noqa: E402
    MatchLifecycleTracker, MatchPhase, ScreenPerception,
    ZeroDiskRingBuffer, detect_mulligan_screen)
from module_6_overlay import (  # noqa: E402
    compact_status_text, mulligan_mark_label, mulligan_panel_lines,
    mulligan_panel_rect)
from module_7_calibrator import format_mulligan_diag  # noqa: E402
from mulligan import (  # noqa: E402
    advise_mulligan, build_mulligan_marks, classify_slot_occupancy,
    expected_mulligan_count, parse_turn_order,
    score_mulligan_signals)


def _card(cid, name, cost, **kw):
    card = {"id": cid, "name": name, "class_id": 2, "cost": cost,
            "atk": cost, "hp": cost, "type": "follower",
            "target": "none", "keywords": [], "effects": {}}
    card.update(kw)
    return card


# 證據連携皇家代表卡（截圖：淘氣的設計師3費、表裡偵探9費、
# 天命子彈5費）+ 低費曲線與填充卡組 40 張牌組
NAMED = {
    # 設計師為證據引擎（effects_v2 gain_evidence，Step 27
    # 引擎判定含證據）；其餘為一般卡
    "designer": _card(
        "designer", "淘氣的設計師", 3,
        effects_v2={"branches": [{
            "trigger": "fanfare",
            "actions": [{"action_type": "gain_evidence",
                         "value": 1}]}]}),
    "detective": _card("detective", "表裡偵探", 9),
    "bullet": _card("bullet", "天命子彈", 5),
    "low1": _card("low1", "理想鄉的使者", 1),
    "low2": _card("low2", "新聞販賣員", 2),
    "mid4": _card("mid4", "音帥的副官", 4),
    "high6": _card("high6", "炎將的副官", 6),
    "high7": _card("high7", "劍王的副官", 7),
}


def _deck():
    deck = []
    for cid in ("designer", "detective", "bullet"):
        deck.extend([NAMED[cid]] * 3)
    costs = [1] * 6 + [2] * 9 + [3] * 6 + [4] * 6 + [5] * 3 + [7] * 1
    for i, cost in enumerate(costs):
        deck.append(_card(f"filler{i}", f"填充卡{i}", cost))
    assert len(deck) == 40
    return deck


class _FakeDB:
    def __init__(self):
        self.cards = {c["id"]: c for c in _deck()}
        self.cards.update(NAMED)

    def match_card_name(self, text, min_score=0.55, ocr_cost=None):
        return match_card_name(text, self.cards,
                               min_score=min_score,
                               ocr_cost=ocr_cost)

    def identify_crop_detailed(self, img):
        return None

    def rank_crop_candidates(self, img, top_n=3):
        return []


class _FakeBelief:
    active_class_id = "unknown"

    def reset_for_new_match(self, class_id="unknown"):
        self.active_class_id = class_id

    def get_top_prediction_label(self):
        return "未知構築"

    def observe_opponent_board(self, ids):
        return []

    def record_opponent_card(self, cid):
        pass

    def set_opp_class(self, class_id, source=None):
        self.active_class_id = class_id


# 格位顏色編碼：每張命名卡一種底色，棋盤格紋提供影像變化；
# 假 OCR 依橫幅平均顏色回傳卡名，依裁切形狀回傳畫面文字。
CARD_COLORS = {
    "designer": (200, 60, 60),
    "detective": (60, 60, 220),
    "bullet": (60, 200, 60),
    "low1": (220, 200, 60),
    "low2": (200, 60, 200),
    "mid4": (60, 200, 200),
    "high6": (160, 120, 40),
    "high7": (120, 40, 160),
}


def _paint_slot(frame, zone, idx, cid):
    box = config.mulligan_slot_boxes()[zone][idx]
    x1, y1 = int(box[0] * 1920), int(box[1] * 1080)
    x2, y2 = int(box[2] * 1920), int(box[3] * 1080)
    color = np.array(CARD_COLORS[cid], dtype=np.uint8)
    yy, xx = np.mgrid[y1:y2, x1:x2]
    checker = ((xx // 12 + yy // 12) % 2)[..., None]
    frame[y1:y2, x1:x2] = np.where(
        checker == 0, color, (color // 3)).astype(np.uint8)


def _mulligan_frame(placements):
    """placements: {(zone, idx): cid}；其餘格位均勻暗色空位。"""
    frame = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    for (zone, idx), cid in placements.items():
        _paint_slot(frame, zone, idx, cid)
    return frame


def _fake_ocr(img):
    """依裁切形狀/顏色回傳 RapidOCR 格式結果。"""
    if img is None or getattr(img, "size", 0) == 0:
        return None, None
    h, w = img.shape[:2]
    text = None
    if (h, w) == (85, 1100):        # CHANGE 標題帶
        text = "CHANGE"
    elif (h, w) == (110, 1150):     # 中央橫帶（KEEP+提示）
        text = "KEEP 請將您想交換的卡片移至上方框內"
    elif (h, w) == (220, 200):      # 決定鈕
        text = "決定"
    elif (h, w) == (140, 300):      # 行動順序面板
        text = "您的行動順序 後攻"
    elif h >= 150 and w >= 400:     # 卡名橫幅放大圖
        mean = img.reshape(-1, img.shape[2]).mean(axis=0)
        best, best_dist = None, 1e9
        for cid, color in CARD_COLORS.items():
            # 棋盤格紋使平均色約為底色 * (1+1/3)/2 = 2/3
            expected = np.array(color, dtype=float) * 2 / 3
            dist = float(np.abs(mean - expected).sum())
            if dist < best_dist:
                best, best_dist = cid, dist
        if best_dist < 60:
            text = NAMED[best]["name"]
    if text is None:
        return None, None
    return [([[0, 0], [w, 0], [w, h], [0, h]], text, 0.99)], None


def _perception():
    p = object.__new__(ScreenPerception)
    p.db = _FakeDB()
    p.deck_mgr = types.SimpleNamespace(
        active_deck_ids=[c["id"] for c in _deck()],
        active_deck_name="證據連携皇家")
    p.belief = _FakeBelief()
    p.fsm = MatchLifecycleTracker(p.belief)
    p.ocr = _fake_ocr
    p._lock = threading.RLock()
    p.camera = None
    p.ring_buffer = ZeroDiskRingBuffer(1080, 1920)
    p.in_match = False
    p.hand_observed = False
    p.last_hand_ids = []
    p.last_hand_cards = []
    p.last_hp = {"my_hp": 20, "opp_hp": 20,
                 "my_hp_ok": False, "opp_hp_ok": False}
    p.last_known = {"my_hp": 20, "opp_hp": 20}
    p.last_hand_count_strategies = {}
    p.recognition_stats = {"high": 0, "medium": 0,
                           "low": 0, "unknown": 0}
    p._stats_match_id = 0
    p.last_mulligan_detail = {}
    p.last_mulligan_slots = []
    p.last_mulligan_advice = None
    p.last_mulligan_withheld = None
    p._mulligan_miss_streak = 0
    p._mulligan_slot_pattern = None
    p._mulligan_order_votes = {True: 0, False: 0}
    p._mulligan_static_ticks = 0
    p._in_match_debouncer = None
    # 決定鈕/結束回合鈕藍色（ROI 重疊，兩者皆亮藍）
    p._color_ratio = lambda img, hsv: (
        0.5 if img is not None and img.size
        and img.shape[1] >= 200 else 0.0)
    return p


SCREENSHOT = {("keep", 0): "designer",
              ("change", 0): "designer",
              ("change", 1): "detective",
              ("change", 2): "bullet"}


class TestGeometry(unittest.TestCase):
    def test_slot_boxes_px(self):
        boxes = config.mulligan_slot_boxes()
        self.assertEqual(len(boxes["change"]), 4)
        self.assertEqual(len(boxes["keep"]), 4)
        for zone, y_px in (("change", (180, 480)),
                           ("keep", (580, 970))):
            for box, x_px in zip(boxes[zone],
                                 config.MULLIGAN_SLOT_X_PX):
                self.assertAlmostEqual(box[0] * 1920, x_px[0])
                self.assertAlmostEqual(box[2] * 1920, x_px[1])
                self.assertAlmostEqual(box[1] * 1080, y_px[0])
                self.assertAlmostEqual(box[3] * 1080, y_px[1])

    def test_rois_calibrated(self):
        btn = config.ROI_MAP["mulligan_btn"]
        self.assertAlmostEqual(btn[0] * 1920, 1650)
        self.assertAlmostEqual(btn[1] * 1080, 430)
        self.assertAlmostEqual(btn[2] * 1920, 1850)
        self.assertAlmostEqual(btn[3] * 1080, 650)
        order = config.ROI_MAP["mulligan_order_panel"]
        self.assertAlmostEqual(order[0] * 1920, 1590)
        self.assertAlmostEqual(order[3] * 1080, 960)
        config.validate_roi_map()


class TestSignalScoring(unittest.TestCase):
    def _obs(self, **kw):
        obs = {"change_title_text": "CHANGE",
               "keep_title_text": "KEEP",
               "prompt_text": "請將您想交換的卡片移至上方框內",
               "decide_text": "決定",
               "decide_blue_ratio": 0.5,
               "order_text": "您的行動順序 後攻"}
        obs.update(kw)
        return obs

    def test_full_signals(self):
        detail = score_mulligan_signals(self._obs())
        self.assertTrue(detail["is_mulligan"])
        self.assertEqual(detail["score"], detail["max_score"])
        self.assertTrue(detail["is_second"])

    def test_partial_signals_reach_threshold(self):
        # 標題雙命中 + 藍色 = 5（提示/決定文字/面板漏讀）
        detail = score_mulligan_signals(self._obs(
            prompt_text=None, decide_text=None, order_text=None))
        self.assertTrue(detail["is_mulligan"])
        # 提示 + 決定文字 + 藍色 = 5（標題漏讀）
        detail = score_mulligan_signals(self._obs(
            change_title_text=None, keep_title_text=None,
            order_text=None))
        self.assertTrue(detail["is_mulligan"])

    def test_normal_match_not_mulligan(self):
        # 一般對局：結束回合鈕藍色+文字，其餘皆無
        detail = score_mulligan_signals({
            "decide_text": "結束回合", "decide_blue_ratio": 0.5})
        self.assertFalse(detail["is_mulligan"])
        self.assertEqual(detail["score"], 0.0)

    def test_menu_blue_only_not_mulligan(self):
        detail = score_mulligan_signals({"decide_blue_ratio": 0.6})
        self.assertFalse(detail["is_mulligan"])
        self.assertEqual(detail["score"], 1.0)

    def test_single_title_not_enough(self):
        detail = score_mulligan_signals(
            {"change_title_text": "CHANGE"})
        self.assertFalse(detail["is_mulligan"])

    def test_parse_turn_order(self):
        self.assertTrue(parse_turn_order("您的行動順序 後攻"))
        self.assertFalse(parse_turn_order("您的行動順序 先攻"))
        self.assertTrue(parse_turn_order("後手"))
        self.assertFalse(parse_turn_order("先手"))
        self.assertIsNone(parse_turn_order("您的行動順序"))
        self.assertIsNone(parse_turn_order("先攻 後攻"))
        self.assertIsNone(parse_turn_order(None))
        # Step 28B 更正：先攻/後攻皆 4 張，未知亦 4
        self.assertEqual(expected_mulligan_count(True), 4)
        self.assertEqual(expected_mulligan_count(False), 4)
        self.assertEqual(expected_mulligan_count(None), 4)


class TestSlotOccupancy(unittest.TestCase):
    def test_classify(self):
        self.assertEqual(classify_slot_occupancy(
            {"std": 60, "edge_density": 0.2}), "occupied")
        self.assertEqual(classify_slot_occupancy(
            {"std": 3, "edge_density": 0.0}), "empty")
        self.assertEqual(classify_slot_occupancy(
            {"std": 15, "edge_density": 0.04}), "uncertain")
        self.assertEqual(classify_slot_occupancy({}), "uncertain")
        self.assertEqual(classify_slot_occupancy(None), "uncertain")

    def test_stats_uniform_vs_checker(self):
        uniform = np.full((300, 210, 3), 30, dtype=np.uint8)
        stats = ScreenPerception._slot_image_stats(uniform)
        self.assertEqual(classify_slot_occupancy(stats), "empty")
        frame = _mulligan_frame({("keep", 0): "designer"})
        box = config.mulligan_slot_boxes()["keep"][0]
        img = frame[int(box[1] * 1080):int(box[3] * 1080),
                    int(box[0] * 1920):int(box[2] * 1920)]
        stats = ScreenPerception._slot_image_stats(img)
        self.assertEqual(classify_slot_occupancy(stats), "occupied")


class TestAdvicePrinciples(unittest.TestCase):
    def setUp(self):
        self.deck = _deck()

    def _advice(self, cids, is_second=None):
        hand = [NAMED[c] for c in cids]
        return advise_mulligan(hand, self.deck, is_second=is_second)

    def test_second_keeps_one_five_when_curve_secured(self):
        # 後攻 4 張（Bonus PP 節奏）：曲線保留 2 張時留一張
        # 5 費天命子彈，換 9 費偵探
        advice = self._advice(
            ["designer", "low1", "detective", "bullet"],
            is_second=True)
        by_pos = [(c["name"], c["keep"]) for c in advice["cards"]]
        self.assertEqual(by_pos, [
            ("淘氣的設計師", True), ("理想鄉的使者", True),
            ("表裡偵探", False), ("天命子彈", True)])
        self.assertIn("Bonus PP", advice["cards"][3]["reason"])

    def test_first_player_replaces_five(self):
        advice = self._advice(
            ["low1", "low2", "designer", "bullet"], is_second=False)
        self.assertEqual(sorted(advice["keep"]), [0, 1, 2])
        self.assertIn(3, advice["replace"])

    def test_second_five_replaced_without_curve(self):
        # 曲線未足（僅設計師一張前期牌）5費換掉找低費
        advice = self._advice(
            ["designer", "bullet", "detective", "high6"],
            is_second=True)
        self.assertIn(1, advice["replace"])
        self.assertIn(0, advice["keep"])

    def test_second_only_one_five_kept(self):
        advice = self._advice(
            ["low1", "designer", "bullet", "bullet"],
            is_second=True)
        bullet_keeps = [c["keep"] for c in advice["cards"]
                        if c["name"] == "天命子彈"]
        self.assertEqual(bullet_keeps.count(True), 1)

    def test_nine_cost_and_duplicate_replaced(self):
        advice = self._advice(
            ["low1", "low2", "detective", "detective"],
            is_second=False)
        self.assertEqual(sorted(advice["replace"]), [2, 3])


class TestSlotIdentification(unittest.TestCase):
    def test_identify_screenshot_slots(self):
        p = _perception()
        slots = p.identify_mulligan_slots(
            _mulligan_frame(SCREENSHOT))
        occupied = {(s["zone"], s["index"]): s
                    for s in slots if s["occupied"]}
        self.assertEqual(set(occupied), set(SCREENSHOT))
        self.assertEqual(
            occupied[("keep", 0)]["card"]["name"], "淘氣的設計師")
        self.assertEqual(
            occupied[("change", 1)]["card"]["cost"], 9)
        self.assertEqual(
            occupied[("change", 2)]["card"]["name"], "天命子彈")
        for s in slots:
            if not s["occupied"]:
                self.assertEqual(s["occupancy"], "empty")
                self.assertIsNone(s["card"])

    def test_probe_screen(self):
        p = _perception()
        detail = p.probe_mulligan_screen(
            _mulligan_frame(SCREENSHOT), blue_ratio=0.5)
        self.assertTrue(detail["is_mulligan"])
        self.assertTrue(detail["is_second"])
        self.assertTrue(all(detail["signals"].values()))
        self.assertEqual(detect_mulligan_screen(
            {"decide_blue_ratio": 0.0})["is_mulligan"], False)

    def test_second_full_hand_advice_not_withheld(self):
        # Step 28B 更正：後攻起手亦 4 張，截圖 4 張即完整，
        # 滿 4 張後攻建議正常顯示、不扣留、非部分建議。
        p = _perception()
        detail = p.diagnose_mulligan(_mulligan_frame(SCREENSHOT))
        self.assertTrue(detail["screen"]["is_mulligan"])
        self.assertEqual(detail["occupied_count"], 4)
        self.assertEqual(detail["expected_count"], 4)
        advice = detail["advice"]
        self.assertIsNotNone(advice)
        self.assertFalse(advice["partial"])
        self.assertTrue(advice["is_second"])
        self.assertIn("後手", advice["summary"])
        self.assertEqual(len(advice["marks"]), 4)
        self.assertIsNone(detail["withheld_reason"])

    def test_full_hand_advice_with_marks(self):
        placements = {("keep", 0): "designer",
                      ("keep", 1): "low1",
                      ("change", 0): "detective",
                      ("change", 1): "bullet"}
        p = _perception()
        detail = p.diagnose_mulligan(_mulligan_frame(placements))
        advice = detail["advice"]
        self.assertIsNotNone(advice)
        self.assertFalse(advice["partial"])
        self.assertEqual(len(advice["marks"]), 4)
        marks = {(m["zone"], m["slot_index"]): m
                 for m in advice["marks"]}
        self.assertTrue(marks[("keep", 0)]["keep"])
        self.assertTrue(marks[("keep", 1)]["keep"])
        self.assertFalse(marks[("change", 0)]["keep"])
        self.assertTrue(marks[("change", 1)]["keep"])
        self.assertEqual(marks[("keep", 0)]["label"], "保留")
        self.assertEqual(marks[("change", 0)]["label"], "換掉")

    def test_unknown_occupied_partial_advice(self):
        # Step 28B 刻意變更（原 test_unknown_occupied_withheld）：
        # 有卡但卡名讀不到（顏色不在編碼表）-> 該卡標不確定、
        # 其餘已辨識卡仍給部分建議，不再完全扣留
        frame = _mulligan_frame({("keep", 0): "designer",
                                 ("keep", 1): "low1",
                                 ("keep", 2): "low2"})
        box = config.mulligan_slot_boxes()["change"][0]
        x1, y1 = int(box[0] * 1920), int(box[1] * 1080)
        x2, y2 = int(box[2] * 1920), int(box[3] * 1080)
        yy, xx = np.mgrid[y1:y2, x1:x2]
        frame[y1:y2, x1:x2] = np.where(
            ((xx // 9 + yy // 9) % 2)[..., None] == 0,
            240, 10).astype(np.uint8)
        p = _perception()
        detail = p.diagnose_mulligan(frame)
        self.assertEqual(detail["occupied_count"], 4)
        advice = detail["advice"]
        self.assertIsNotNone(advice)
        self.assertTrue(advice["partial"])
        self.assertEqual(advice["uncertain_count"], 1)
        uncertain = [m for m in advice["marks"]
                     if m["keep"] is None]
        self.assertEqual(len(uncertain), 1)
        self.assertEqual(uncertain[0]["label"], "不確定")
        self.assertIn("僅供參考", advice["summary"])

    def test_no_deck_withheld(self):
        placements = dict(SCREENSHOT)
        p = _perception()
        p.deck_mgr = types.SimpleNamespace(active_deck_ids=[])
        detail = p.diagnose_mulligan(_mulligan_frame(placements))
        self.assertIsNone(detail["advice"])
        self.assertIn("牌組", detail["withheld_reason"])


class TestFSMAndTick(unittest.TestCase):
    def test_fsm_screen_without_hp(self):
        fsm = MatchLifecycleTracker(_FakeBelief())
        fsm.update({"in_match": True, "is_mulligan": True,
                    "mulligan_screen": True, "my_hp": None,
                    "opp_hp": None, "hand_count": 4,
                    "is_first_player": False})
        self.assertEqual(fsm.phase, MatchPhase.MULLIGAN)
        self.assertFalse(fsm.is_first_player)

    def test_background_tick_mulligan_flow(self):
        placements = dict(SCREENSHOT)
        frame = _mulligan_frame(placements)
        p = _perception()
        p.camera = types.SimpleNamespace(grab=lambda: frame)
        status = p.background_tick()
        self.assertEqual(p.fsm.phase, MatchPhase.MULLIGAN)
        self.assertIn("換牌階段（後攻）", status)
        advice = p.mulligan_advice()
        self.assertIsNotNone(advice)
        self.assertEqual(len(advice["marks"]), 4)
        self.assertFalse(advice["partial"])
        self.assertFalse(p.fsm.is_first_player)
        # 靜止畫面第二 tick：重用探測/辨識，建議保留
        status = p.background_tick()
        self.assertIn("換牌階段", status)
        self.assertIsNotNone(p.mulligan_advice())
        # 離開換牌：探測轉陰性，首 tick 去抖保留、次 tick 清除
        p.probe_mulligan_screen = lambda frame, blue_ratio=None: {
            "is_mulligan": False, "score": 0.0, "signals": {},
            "is_second": None, "blue_ratio": 0.0,
            "gated": False, "texts": {}}
        dark = np.full((1080, 1920, 3), 90, dtype=np.uint8)
        p.camera = types.SimpleNamespace(grab=lambda: dark)
        p.background_tick()
        self.assertEqual(p.fsm.phase, MatchPhase.MULLIGAN)
        self.assertIsNotNone(p.mulligan_advice())
        p.background_tick()
        self.assertNotEqual(p.fsm.phase, MatchPhase.MULLIGAN)
        self.assertIsNone(p.mulligan_advice())
        self.assertIsNone(p.last_mulligan_advice)

    def test_advice_none_outside_mulligan(self):
        p = _perception()
        self.assertIsNone(p.mulligan_advice())


class TestOverlayAndDiag(unittest.TestCase):
    def test_marks_pure(self):
        advice = {"cards": [
            {"name": "淘氣的設計師", "cost": 3, "keep": True,
             "reason": "3費補足前期曲線"},
            {"name": "表裡偵探", "cost": 9, "keep": False,
             "reason": "9費過高，前期無法打出"}]}
        slots = [{"zone": "keep", "index": 0,
                  "box": config.mulligan_slot_boxes()["keep"][0]},
                 {"zone": "change", "index": 1,
                  "box": config.mulligan_slot_boxes()["change"][1]}]
        marks = build_mulligan_marks(advice, slots)
        self.assertEqual([m["label"] for m in marks],
                         ["保留", "換掉"])
        self.assertEqual(build_mulligan_marks(advice, slots[:1]), [])
        self.assertEqual(mulligan_mark_label(marks[0])[0], "保留 3費")

    def test_panel_rect_left_column(self):
        x, y, w, h = mulligan_panel_rect(1920, 1080, 7, None)
        self.assertLessEqual(x + w, 340)  # 不侵入第一格卡片
        lines = mulligan_panel_lines({
            "summary": "換牌建議（後手）：保留 2 張、換掉 2 張",
            "cards": [{"name": "淘氣的設計師", "cost": 3,
                       "keep": True, "reason": "3費補足前期曲線"}]})
        self.assertEqual(lines[0][1], "title")
        self.assertIn("保留", lines[1][0])

    def test_compact_status_keeps_mulligan(self):
        # Step 28B: 部分建議摘要（含不確定）同樣完整保留
        text = ("對局 #1 | 換牌階段（後攻） | 部分換牌建議"
                "（後手，不確定）：保留 1 張、換掉 3 張；"
                "缺1張未辨識，建議僅供參考")
        self.assertEqual(compact_status_text(text), text)

    def test_format_diag(self):
        p = _perception()
        detail = p.diagnose_mulligan(_mulligan_frame(SCREENSHOT))
        text = "\n".join(format_mulligan_diag(detail))
        self.assertIn("換牌（mulligan）偵測", text)
        self.assertIn("決定鈕藍色比例", text)
        self.assertIn("KEEP#0", text)
        self.assertIn("CHANGE#1", text)
        # Step 28B 更正：截圖後攻 4 張即完整，完整建議顯示
        self.assertIn("佔據格 4 張（預期 4", text)
        self.assertNotIn("部分建議", text)
        self.assertIn("mulligan_*.png", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
