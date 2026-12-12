"""Step 28B 測試（更正版）：換牌張數容錯，先攻/後攻皆 4 張。

WB 先攻/後攻起手皆 4 張，後攻補償是 Bonus PP 不是多一張
牌；不存在第 5 格。涵蓋：預期張數恆 4、滿 4 張後攻建議
正常顯示、辨識張數 != 4（缺/多）與低信心/未辨識的部分
建議（已辨識卡給標記、不確定卡不給確定標記、摘要明示
僅供參考）、先後手只能由行動順序面板判定（手牌/牌庫
張數推斷路徑移除）、完全無辨識/無牌組仍扣留、overlay/
diag/tick 不確定顯示與靜止重試。
執行：python3 tests/test_step28b.py（在 step28/ 目錄下）
stub/假 OCR 同 test_step27。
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
    mulligan_panel_rect, MULLIGAN_UNCERTAIN_COLOR)
from module_7_calibrator import format_mulligan_diag  # noqa: E402
from mulligan import (  # noqa: E402
    advise_mulligan, advise_mulligan_partial, build_mulligan_marks,
    classify_slot_occupancy, expected_mulligan_count,
    parse_turn_order, score_mulligan_signals)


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
    p._mulligan_probe_age = 0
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


def _order_ocr(order_text):
    """假 OCR 變體：行動順序面板回傳指定文字。"""
    def ocr(img):
        if img is not None and getattr(img, "size", 0) \
                and img.shape[:2] == (140, 300):
            h, w = img.shape[:2]
            return [([[0, 0], [w, 0], [w, h], [0, h]],
                     order_text, 0.99)], None
        return _fake_ocr(img)
    return ocr


def _paint_raw(frame, x1, y1, x2, y2):
    yy, xx = np.mgrid[y1:y2, x1:x2]
    frame[y1:y2, x1:x2] = np.where(
        ((xx // 9 + yy // 9) % 2)[..., None] == 0,
        240, 10).astype(np.uint8)


class TestBothFourCards(unittest.TestCase):
    def test_expected_always_four(self):
        self.assertEqual(expected_mulligan_count(True), 4)
        self.assertEqual(expected_mulligan_count(False), 4)
        self.assertEqual(expected_mulligan_count(None), 4)
        self.assertEqual(config.MULLIGAN_EXPECTED_COUNT, 4)
        boxes = config.mulligan_slot_boxes()
        self.assertEqual(len(boxes["keep"]), 4)
        self.assertEqual(len(boxes["change"]), 4)
        # 不存在第 5 格推定 ROI/函式
        self.assertFalse(hasattr(
            config, "mulligan_inferred_slot_boxes"))
        self.assertNotIn("mulligan_keep_slot5_inferred",
                         config.ROI_MAP)
        self.assertNotIn("mulligan_change_slot5_inferred",
                         config.ROI_MAP)
        config.validate_roi_map()

    def test_core_contract_unchanged(self):
        self.assertEqual(config.ACTION_SIZE, 160)
        self.assertEqual(config.GLOBAL_DIM, 18)
        self.assertEqual(config.MAX_HAND, 9)
        self.assertEqual(config.MAX_BOARD, 5)

    def test_second_full_hand_normal_advice(self):
        # 截圖後攻 4 張即完整：正常顯示、不扣留、非部分
        p = _perception()
        detail = p.diagnose_mulligan(_mulligan_frame(SCREENSHOT))
        self.assertEqual(detail["occupied_count"], 4)
        self.assertEqual(detail["expected_count"], 4)
        advice = detail["advice"]
        self.assertIsNotNone(advice)
        self.assertFalse(advice["partial"])
        self.assertFalse(advice["uncertain"])
        self.assertTrue(advice["is_second"])
        self.assertEqual(advice["is_second_source"],
                         "order_panel")
        self.assertEqual(len(advice["marks"]), 4)
        self.assertIsNone(detail["withheld_reason"])
        self.assertEqual(len(detail["slots"]), 8)

    def test_second_bonus_pp_reason(self):
        hand = [NAMED[c] for c in
                ("designer", "low1", "detective", "bullet")]
        advice = advise_mulligan(hand, _deck(), is_second=True)
        bullet = advice["cards"][3]
        self.assertTrue(bullet["keep"])
        self.assertIn("Bonus PP", bullet["reason"])
        self.assertNotIn("多一張", bullet["reason"])
        self.assertNotIn("多一張", advice["summary"])


class TestPartialAdvicePure(unittest.TestCase):
    def setUp(self):
        self.deck = _deck()

    def _entries(self, cids):
        return [{"card": NAMED[c], "uncertain": False}
                for c in cids]

    def test_second_missing_one(self):
        advice = advise_mulligan_partial(
            self._entries(["designer", "low1", "detective"]),
            self.deck, is_second=True)
        self.assertTrue(advice["partial"])
        self.assertEqual(advice["expected_count"], 4)
        self.assertEqual(advice["missing_count"], 1)
        self.assertIn("缺1張未辨識", advice["summary"])
        self.assertIn("建議僅供參考", advice["summary"])
        self.assertEqual(
            sorted(advice["keep"] + advice["replace"]),
            [0, 1, 2])

    def test_first_missing_one(self):
        advice = advise_mulligan_partial(
            self._entries(["low1", "low2", "detective"]),
            self.deck, is_second=False)
        self.assertTrue(advice["partial"])
        self.assertEqual(advice["missing_count"], 1)
        self.assertIn("先手", advice["summary"])

    def test_excess_count(self):
        advice = advise_mulligan_partial(
            self._entries(["low1", "low2", "designer",
                           "bullet", "detective"]),
            self.deck, is_second=True)
        self.assertTrue(advice["partial"])
        self.assertEqual(advice["excess_count"], 1)
        self.assertIn("多1張（可能誤辨）", advice["summary"])
        self.assertIn("僅供參考", advice["summary"])

    def test_uncertain_entry_no_definite_mark(self):
        entries = self._entries(["low1", "low2", "designer"])
        entries.append({
            "card": NAMED["bullet"], "uncertain": True,
            "display_name": "疑似天命子彈", "display_cost": 5,
            "uncertain_reason": "低信心辨識，不給確定標記"})
        advice = advise_mulligan_partial(
            entries, self.deck, is_second=True)
        self.assertTrue(advice["partial"])
        self.assertEqual(advice["uncertain_count"], 1)
        self.assertNotIn(3, advice["keep"] + advice["replace"])
        self.assertIsNone(advice["cards"][3]["keep"])
        self.assertIn("1張低信心/未辨識", advice["summary"])

    def test_no_definite_or_no_deck_none(self):
        self.assertIsNone(advise_mulligan_partial(
            [{"card": None, "uncertain": True}],
            self.deck, is_second=True))
        self.assertIsNone(advise_mulligan_partial(
            self._entries(["low1"]), [], is_second=False))
        self.assertIsNone(advise_mulligan_partial(
            [], self.deck, is_second=False))

    def test_side_unknown_not_inferred_from_count(self):
        # 張數 4 或 5 皆不可推斷先後手：未知以先攻估計註明
        for cids in (["low1", "low2", "designer", "detective"],
                     ["low1", "low2", "designer", "bullet",
                      "detective"]):
            advice = advise_mulligan_partial(
                self._entries(cids), self.deck, is_second=None)
            # Step29：未知回 None，不冒充確定先手
            self.assertIsNone(advice["is_second"])
            self.assertTrue(advice["side_assumed"])
            self.assertIn("先後手未知，以先攻規則估計",
                          advice["summary"])

    def test_strict_advice_four_only(self):
        hand = [NAMED[c] for c in
                ("low1", "low2", "designer", "bullet")]
        advice = advise_mulligan(hand, self.deck,
                                 is_second=False)
        self.assertFalse(advice["partial"])
        self.assertEqual(advice["expected_count"], 4)
        # 5 張嚴格版回 None（容錯走 partial）
        self.assertIsNone(advise_mulligan(
            hand + [NAMED["detective"]], self.deck,
            is_second=True))
        self.assertIsNone(advise_mulligan(hand[:3], self.deck))
        # 先後手未知不由張數推斷：以先攻估計並標不確定
        unknown = advise_mulligan(hand, self.deck)
        # Step29：未知回 None，不冒充確定先手
        self.assertIsNone(unknown["is_second"])
        self.assertTrue(unknown["uncertain"])
        self.assertIn("先後手未知", unknown["summary"])


class TestPartialPerception(unittest.TestCase):
    def test_second_missing_one_partial(self):
        placements = {("keep", 0): "designer",
                      ("keep", 1): "low1",
                      ("change", 0): "detective"}
        p = _perception()  # 行動順序假 OCR 為後攻
        detail = p.diagnose_mulligan(_mulligan_frame(placements))
        self.assertEqual(detail["expected_count"], 4)
        advice = detail["advice"]
        self.assertTrue(advice["partial"])
        self.assertEqual(advice["missing_count"], 1)
        self.assertIn("缺1張未辨識", advice["summary"])
        self.assertEqual(len(advice["marks"]), 3)

    def test_excess_five_occupied_partial(self):
        placements = dict(SCREENSHOT)
        placements[("keep", 1)] = "low1"
        p = _perception()
        detail = p.diagnose_mulligan(_mulligan_frame(placements))
        self.assertEqual(detail["occupied_count"], 5)
        advice = detail["advice"]
        self.assertTrue(advice["partial"])
        self.assertEqual(advice["excess_count"], 1)
        self.assertEqual(len(advice["marks"]), 5)

    def test_first_player_full_and_missing(self):
        placements = {("keep", 0): "designer",
                      ("keep", 1): "low1",
                      ("keep", 2): "low2",
                      ("change", 0): "detective"}
        p = _perception()
        p.ocr = _order_ocr("您的行動順序 先攻")
        detail = p.diagnose_mulligan(_mulligan_frame(placements))
        self.assertFalse(detail["advice"]["partial"])
        self.assertFalse(detail["advice"]["is_second"])
        del placements[("keep", 2)]
        p2 = _perception()
        p2.ocr = _order_ocr("您的行動順序 先攻")
        detail2 = p2.diagnose_mulligan(
            _mulligan_frame(placements))
        self.assertTrue(detail2["advice"]["partial"])
        self.assertEqual(detail2["advice"]["missing_count"], 1)
        self.assertIn("先手", detail2["advice"]["summary"])

    def test_side_unknown_four_partial(self):
        placements = {("keep", 0): "designer",
                      ("keep", 1): "low1",
                      ("keep", 2): "low2",
                      ("change", 0): "detective"}
        p = _perception()
        p.ocr = _order_ocr("您的行動順序")
        detail = p.diagnose_mulligan(_mulligan_frame(placements))
        advice = detail["advice"]
        self.assertTrue(advice["partial"])
        self.assertIn("先後手未知", advice["summary"])
        self.assertEqual(advice["is_second_source"], "unknown")

    def test_low_confidence_uncertain_mark(self):
        p = _perception()
        orig = p.identify_hand_slot
        seen = {"designer": 0}

        def fake(slot_img, hand_count=None):
            result = orig(slot_img, hand_count)
            card = result.get("card") or {}
            if card.get("name") == "淘氣的設計師":
                seen["designer"] += 1
                if seen["designer"] == 1:
                    result = dict(result, confidence="low")
            return result

        p.identify_hand_slot = fake
        detail = p.diagnose_mulligan(_mulligan_frame(SCREENSHOT))
        advice = detail["advice"]
        self.assertTrue(advice["partial"])
        self.assertEqual(advice["uncertain_count"], 1)
        uncertain = [m for m in advice["marks"]
                     if m["keep"] is None]
        self.assertEqual(len(uncertain), 1)
        self.assertEqual(uncertain[0]["label"], "不確定")
        self.assertEqual(uncertain[0]["name"],
                         "疑似淘氣的設計師")
        definite = [m for m in advice["marks"]
                    if m["keep"] is not None]
        self.assertEqual(len(definite), 3)

    def test_no_identified_withheld(self):
        frame = _mulligan_frame({})
        _paint_raw(frame, 340, 580, 550, 970)
        p = _perception()
        detail = p.diagnose_mulligan(frame)
        self.assertEqual(detail["occupied_count"], 1)
        self.assertIsNone(detail["advice"])
        self.assertIn("無已辨識卡", detail["withheld_reason"])

    def test_no_cards_withheld(self):
        p = _perception()
        detail = p.diagnose_mulligan(_mulligan_frame({}))
        self.assertEqual(detail["occupied_count"], 0)
        self.assertIsNone(detail["advice"])
        self.assertIn("未辨識到任何", detail["withheld_reason"])

    def test_no_deck_withheld(self):
        p = _perception()
        p.deck_mgr = types.SimpleNamespace(active_deck_ids=[])
        detail = p.diagnose_mulligan(_mulligan_frame(SCREENSHOT))
        self.assertIsNone(detail["advice"])
        self.assertIn("牌組", detail["withheld_reason"])


class TestNoCountInference(unittest.TestCase):
    def test_fsm_mulligan_hand_count_not_inferred(self):
        for hand_count in (4, 5):
            fsm = MatchLifecycleTracker(_FakeBelief())
            fsm.update({"in_match": True, "is_mulligan": True,
                        "mulligan_screen": True, "my_hp": None,
                        "opp_hp": None,
                        "hand_count": hand_count,
                        "hand_ids": ["a"] * hand_count,
                        "is_my_turn": False, "my_max_pp": 0})
            self.assertEqual(fsm.phase, MatchPhase.MULLIGAN)
            self.assertIsNone(fsm.is_first_player)
            self.assertNotEqual(fsm.first_player_source,
                                "mulligan_hand")

    def test_fsm_deck_count_not_inferred(self):
        fsm = MatchLifecycleTracker(_FakeBelief())
        fsm.update({"in_match": True, "my_hp": 20,
                    "opp_hp": 20, "my_max_pp": 1,
                    "is_my_turn": True,
                    "my_deck_count": 36, "opp_deck_count": 35,
                    "my_deck_count_ok": True,
                    "opp_deck_count_ok": True})
        self.assertIsNone(fsm.is_first_player)

    def test_fsm_explicit_panel_value_still_sets(self):
        fsm = MatchLifecycleTracker(_FakeBelief())
        fsm.update({"in_match": True, "is_mulligan": True,
                    "mulligan_screen": True, "my_hp": None,
                    "opp_hp": None, "hand_count": 4,
                    "is_first_player": False})
        self.assertFalse(fsm.is_first_player)


class TestOverlayDiagTick(unittest.TestCase):
    def test_panel_lines_partial_and_uncertain(self):
        placements = {("keep", 0): "designer",
                      ("keep", 1): "low1",
                      ("change", 0): "detective"}
        p = _perception()
        detail = p.diagnose_mulligan(_mulligan_frame(placements))
        lines = mulligan_panel_lines(detail["advice"])
        self.assertEqual(lines[0][1], "title")
        self.assertEqual(lines[1][1], "uncertain")
        self.assertIn("部分建議（不確定）", lines[1][0])
        self.assertIn("缺1張未辨識", lines[1][0])
        self.assertIn("僅供參考", lines[1][0])
        lines2 = mulligan_panel_lines({
            "summary": "部分換牌建議", "partial": True,
            "missing_count": 0, "uncertain_count": 1,
            "cards": [{"name": "未辨識", "cost": None,
                       "keep": None,
                       "reason": "有卡未辨識，不給確定標記"}]})
        self.assertTrue(any(
            text.startswith("[不確定] ?費")
            and style == "uncertain"
            for text, style in lines2))
        self.assertEqual(MULLIGAN_UNCERTAIN_COLOR, "#ffab00")
        self.assertEqual(mulligan_mark_label(
            {"label": "不確定", "keep": None, "cost": None,
             "reason": "低信心"})[0], "不確定 ?費")

    def test_format_diag_partial_and_full(self):
        placements = {("keep", 0): "designer",
                      ("keep", 1): "low1",
                      ("change", 0): "detective"}
        p = _perception()
        detail = p.diagnose_mulligan(_mulligan_frame(placements))
        text = "\n".join(format_mulligan_diag(detail))
        self.assertIn("佔據格 3 張（預期 4", text)
        self.assertIn("部分建議，不確定，僅供參考", text)
        self.assertIn("不確定原因: 缺1張未辨識", text)
        self.assertIn("mulligan_*.png", text)
        self.assertNotIn("slot5", text)
        p2 = _perception()
        text2 = "\n".join(format_mulligan_diag(
            p2.diagnose_mulligan(_mulligan_frame(SCREENSHOT))))
        self.assertIn("佔據格 4 張（預期 4", text2)
        self.assertNotIn("部分建議", text2)

    def test_background_tick_second_full(self):
        frame = _mulligan_frame(SCREENSHOT)
        p = _perception()
        p.camera = types.SimpleNamespace(grab=lambda: frame)
        status = p.background_tick()
        self.assertEqual(p.fsm.phase, MatchPhase.MULLIGAN)
        self.assertIn("換牌階段（後攻）", status)
        self.assertNotIn("部分", status)
        advice = p.mulligan_advice()
        self.assertFalse(advice["partial"])
        self.assertEqual(len(advice["marks"]), 4)
        self.assertFalse(p.fsm.is_first_player)

    def test_background_tick_partial_status(self):
        placements = {("keep", 0): "designer",
                      ("keep", 1): "low1",
                      ("change", 0): "detective"}
        frame = _mulligan_frame(placements)
        p = _perception()
        p.camera = types.SimpleNamespace(grab=lambda: frame)
        status = p.background_tick()
        self.assertIn("換牌階段（後攻）", status)
        self.assertIn("部分換牌建議", status)
        self.assertIn("缺1張未辨識", status)
        self.assertIn("建議僅供參考", status)
        self.assertEqual(compact_status_text(status), status)
        self.assertTrue(p.mulligan_advice()["partial"])

    def test_tick_unknown_side_not_locked_by_count(self):
        placements = {("keep", 0): "designer",
                      ("keep", 1): "low1",
                      ("keep", 2): "low2",
                      ("change", 0): "detective"}
        frame = _mulligan_frame(placements)
        p = _perception()
        p.ocr = _order_ocr("您的行動順序")
        p.camera = types.SimpleNamespace(grab=lambda: frame)
        p.background_tick()
        self.assertEqual(p.fsm.phase, MatchPhase.MULLIGAN)
        self.assertIsNone(p.fsm.is_first_player)
        self.assertTrue(p.mulligan_advice()["partial"])

    def test_partial_static_retry_reidentifies(self):
        placements = {("keep", 0): "designer",
                      ("keep", 1): "low1",
                      ("change", 0): "detective"}
        frame = _mulligan_frame(placements)
        p = _perception()
        p.camera = types.SimpleNamespace(grab=lambda: frame)
        p.background_tick()
        self.assertTrue(p.last_mulligan_advice["partial"])
        calls = {"n": 0}
        orig = p.identify_mulligan_slots

        def counting(f):
            calls["n"] += 1
            return orig(f)

        p.identify_mulligan_slots = counting
        p._mulligan_static_ticks = 4
        p._mulligan_tick(frame, 0.0,
                         {"is_second": True, "reused": True},
                         {})
        self.assertEqual(calls["n"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
