"""Step 1 測試：Linux 無 torch/PyQt6/dxcam/rapidocr/cv2，以 stub 模組驗證。

執行：python3 tests/test_step1.py（在 step1/ 目錄下）
涵蓋 (a) config 契約 (b) encode shape (c) legal mask
(d) FSM 純邏輯 (e) capture_full_snapshot 欄位填入與 OCR fallback。
"""
import os
import sys
import types
import unittest

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))


def _install_stubs():
    cv2 = types.ModuleType("cv2")
    cv2.COLOR_BGR2HSV = 40
    cv2.COLOR_BGR2RGB = 4
    cv2.RETR_EXTERNAL = 0
    cv2.CHAIN_APPROX_SIMPLE = 2
    cv2.FONT_HERSHEY_SIMPLEX = 0
    cv2.resize = lambda img, size: np.zeros((size[1], size[0], 3), dtype=np.uint8)
    cv2.absdiff = lambda a, b: np.abs(a.astype(int) - b.astype(int)).astype(np.uint8)
    cv2.cvtColor = lambda img, code: img
    cv2.inRange = lambda img, lo, hi: np.zeros(img.shape[:2], dtype=np.uint8)
    cv2.bitwise_or = lambda a, b: np.bitwise_or(a, b)
    cv2.findContours = lambda *a, **k: ([], None)
    cv2.boundingRect = lambda c: (0, 0, 20, 20)
    cv2.getRotationMatrix2D = lambda *a, **k: np.eye(2, 3, dtype=np.float32)
    cv2.warpAffine = lambda img, m, size: img
    cv2.rectangle = lambda *a, **k: None
    cv2.putText = lambda *a, **k: None
    cv2.imwrite = lambda *a, **k: True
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

    qt_widgets = types.ModuleType("PyQt6.QtWidgets")

    class QApplication:
        @staticmethod
        def clipboard():
            return None

    qt_widgets.QApplication = QApplication
    qt_widgets.QWidget = object
    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtWidgets = qt_widgets
    sys.modules.setdefault("PyQt6", pyqt6)
    sys.modules.setdefault("PyQt6.QtWidgets", qt_widgets)

    keyboard = types.ModuleType("keyboard")
    keyboard.is_pressed = lambda key: False
    sys.modules.setdefault("keyboard", keyboard)


_install_stubs()

import config  # noqa: E402
from module_1_database import CardDatabase  # noqa: E402
from module_2_simulator import SVHeadlessEnv  # noqa: E402
from module_3_belief_tracker import OpponentBeliefTracker  # noqa: E402
from module_5_perception import (  # noqa: E402
    MatchLifecycleTracker, MatchPhase, ScreenPerception,
    apply_snapshot_state, clamp_int, count_earth_sigils, count_lit_orbs,
    join_ocr_segments, parse_ocr_int, parse_pp_text, prepare_ocr_image,
)
from module_7_calibrator import label_position  # noqa: E402


def make_card(cid="1", **kw):
    card = {"id": cid, "name": f"card{cid}", "cost": 1, "atk": 2, "hp": 2,
            "type": "follower", "target": "none", "keywords": [],
            "effects": {}}
    card.update(kw)
    return card


class TestConfigContract(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(config.ACTION_SIZE, 160)
        self.assertEqual(config.GLOBAL_DIM, 18)
        self.assertEqual(config.ITEM_DIM, 16)
        self.assertEqual(config.MAX_HAND, 9)
        self.assertEqual(config.MAX_BOARD, 5)

    def test_new_rois_present_and_valid(self):
        for name in ("ep_orbs", "sep_orbs", "opp_ep_orbs", "opp_sep_orbs",
                     "my_graveyard", "opp_graveyard", "opp_class_icon",
                     "opp_pp"):
            self.assertIn(name, config.ROI_MAP)
        # 2026-12-12 實機校準後：HP/PP/墓地已校準，不再列為未校準；
        # EP/SEP 語意與職業分類仍待確認，保留標記。
        for name in ("opp_hp", "my_hp", "my_pp", "opp_pp",
                     "my_graveyard", "opp_graveyard"):
            self.assertNotIn(name, config.UNCALIBRATED_ROIS)
        for name in ("ep_orbs", "sep_orbs", "opp_class_icon"):
            self.assertIn(name, config.UNCALIBRATED_ROIS)
        config.validate_roi_map()  # 不應 raise

    def test_parse_pp_text(self):
        self.assertEqual(parse_pp_text("1/1"), (1, 1, True))
        self.assertEqual(parse_pp_text("0D/1"), (0, 1, True))
        self.assertEqual(parse_pp_text("10/10"), (10, 10, True))
        self.assertEqual(parse_pp_text("1"), (0, 0, False))
        self.assertEqual(parse_pp_text(None), (0, 0, False))

    def test_join_ocr_segments_and_prepare(self):
        res = [([[50, 0], [80, 0], [80, 20], [50, 20]], "/1", 0.99),
               ([[0, 0], [30, 0], [30, 20], [0, 20]], "1", 0.99)]
        self.assertEqual(join_ocr_segments(res), "1/1")
        self.assertIsNone(join_ocr_segments(None))
        small = np.zeros((50, 70, 3), dtype=np.uint8)
        self.assertEqual(prepare_ocr_image(small).shape, (150, 210, 3))
        big = np.zeros((120, 70, 3), dtype=np.uint8)
        self.assertEqual(prepare_ocr_image(big).shape, (120, 70, 3))

    def test_validate_rejects_bad_roi(self):
        with self.assertRaises(ValueError):
            config.validate_roi_map({"bad": (0.9, 0.1, 0.2, 0.5)})
        with self.assertRaises(ValueError):
            config.validate_roi_map({"bad": (-0.1, 0.1, 0.5, 0.5)})
        with self.assertRaises(ValueError):
            config.validate_roi_map({"bad": (0.1, 0.1, 1.2, 0.5)})


class TestSimulatorShapes(unittest.TestCase):
    def setUp(self):
        self.db = CardDatabase.__new__(CardDatabase)
        self.db.cards = {}
        self.db.hash_index = []

    def test_encode_shapes(self):
        deck = [make_card(str(i)) for i in range(40)]
        env = SVHeadlessEnv(list(deck), list(deck))
        g, hand, my_b, opp_b = env.encode_structured_state(self.db)
        self.assertEqual(g.shape, (18,))
        self.assertEqual(hand.shape, (9, 16))
        self.assertEqual(my_b.shape, (5, 16))
        self.assertEqual(opp_b.shape, (5, 16))

    def test_legal_mask(self):
        deck = [make_card(str(i), cost=1) for i in range(40)]
        env = SVHeadlessEnv(list(deck), list(deck))
        mask = env.get_legal_mask()
        self.assertEqual(mask.shape, (160,))
        self.assertEqual(mask[158], 1.0)   # end_turn 合法
        self.assertEqual(mask[159], 0.0)   # 保留位不合法


class TestPureHelpers(unittest.TestCase):
    def test_clamp(self):
        self.assertEqual(clamp_int(999, 0, 2), 2)
        self.assertEqual(clamp_int(-5, 0, 2), 0)
        self.assertEqual(clamp_int(None, 0, 2, fallback=1), 1)
        self.assertEqual(clamp_int("x", 0, 40, fallback=3), 3)

    def test_parse_ocr_int_fallback(self):
        self.assertEqual(parse_ocr_int("12", 0, 0, 40), (12, True))
        self.assertEqual(parse_ocr_int("9999", 0, 0, 40), (40, True))
        self.assertEqual(parse_ocr_int(None, 7, 0, 40), (7, False))
        self.assertEqual(parse_ocr_int("無數字", 7, 0, 40), (7, False))

    def test_count_lit_orbs(self):
        self.assertEqual(count_lit_orbs([0.5, 0.01]), 1)
        self.assertEqual(count_lit_orbs([0.0, 0.0]), 0)
        self.assertEqual(count_lit_orbs([0.9, 0.9]), 2)

    def test_count_earth_sigils(self):
        cards = [
            make_card("a", type="amulet",
                      effects_v2={"is_earth_sigil": True, "branches": []}),
            make_card("b"),
            make_card("c", type="amulet", is_earth_sigil=True),
            "not-a-dict",
        ]
        self.assertEqual(count_earth_sigils(cards), 2)
        self.assertEqual(count_earth_sigils([]), 0)

    def test_apply_snapshot_state_clamps(self):
        env = SVHeadlessEnv()
        apply_snapshot_state(env, {
            "ep": 99, "sep": -1, "opp_ep": 1, "combo_count": 3,
            "earth_sigils": 2, "graveyard": 500, "opp_graveyard": 4,
            "has_super_evolved": True, "opp_has_super_evolved": False,
        })
        self.assertEqual(env.ep, [2, 1])
        self.assertEqual(env.sep[0], 0)
        self.assertEqual(env.combo_count[0], 3)
        self.assertEqual(env.earth_sigils[0], 2)
        self.assertEqual(env.graveyard, [40, 4])
        self.assertEqual(env.has_super_evolved, [True, False])


class FakeBelief:
    def __init__(self):
        self.reset_with = None

    def reset_for_new_match(self, class_id="2"):
        self.reset_with = class_id

    def record_opponent_card(self, cid):
        pass

    def sample_hidden_pool(self):
        return [make_card(str(i)) for i in range(10)]


class TestFSM(unittest.TestCase):
    def setUp(self):
        self.fsm = MatchLifecycleTracker(FakeBelief())

    def test_combo_via_hand_count(self):
        self.fsm.observe_hand_count(5)
        self.assertEqual(self.fsm.combo_count, 0)
        self.assertEqual(self.fsm.observe_hand_count(3), 2)
        self.assertEqual(self.fsm.combo_count, 2)
        self.fsm.observe_hand_count(4)  # 抽牌不計 combo
        self.assertEqual(self.fsm.combo_count, 2)
        self.fsm.observe_hand_count(2, is_my_turn=False)
        self.assertEqual(self.fsm.combo_count, 2)

    def test_combo_clamp_and_record(self):
        for _ in range(20):
            self.fsm.record_card_played()
        self.assertEqual(self.fsm.combo_count, 9)

    def test_turn_switch_resets_combo(self):
        self.fsm.phase = MatchPhase.OPP_TURN
        self.fsm.combo_count = 3
        self.fsm.last_hand_count = 4
        self.fsm.update({"my_max_pp": 3, "is_my_turn": True,
                         "my_hp": 20, "opp_hp": 20})
        self.assertEqual(self.fsm.phase, MatchPhase.MY_TURN)
        self.assertEqual(self.fsm.combo_count, 0)
        self.assertIsNone(self.fsm.last_hand_count)

    def test_super_evolve_no_double_deduct(self):
        self.fsm.record_super_evolve(0)
        self.fsm.record_super_evolve(0)
        self.assertTrue(self.fsm.has_super_evolved)
        self.assertEqual(self.fsm.sep, 1)
        self.fsm.record_super_evolve(1)
        self.assertTrue(self.fsm.opp_has_super_evolved)
        self.assertEqual(self.fsm.opp_sep, 1)

    def test_reset_match_clears_resources(self):
        self.fsm.combo_count = 2
        self.fsm.has_super_evolved = True
        self.fsm.set_earth_sigils(3)
        self.fsm.reset_match("test")
        self.assertEqual(self.fsm.combo_count, 0)
        self.assertFalse(self.fsm.has_super_evolved)
        self.assertEqual(self.fsm.earth_sigils, 0)
        self.assertEqual(self.fsm.opp_class_id, "unknown")

    def test_update_resources_clamp_and_low_confidence(self):
        self.fsm.update_resources({"ep": 99, "graveyard": 5,
                                   "graveyard_ok": False})
        self.assertEqual(self.fsm.ep, 2)
        self.assertIn("graveyard", self.fsm.low_confidence_fields)
        self.fsm.update_resources({"graveyard": 6, "graveyard_ok": True})
        self.assertNotIn("graveyard", self.fsm.low_confidence_fields)


class TestBeliefUnknown(unittest.TestCase):
    def test_unknown_class_no_crash(self):
        db = CardDatabase.__new__(CardDatabase)
        db.cards = {"1": make_card("1")}
        belief = OpponentBeliefTracker.__new__(OpponentBeliefTracker)
        belief.db = db
        belief.all_archetypes = {"2": [{"name": "x", "prior": 1.0,
                                         "deck_ids": ["1"] * 40}]}
        from collections import Counter
        belief.exposed_cards = Counter()
        belief.known_hand_tokens = []
        belief.reset_for_new_match("unknown")
        self.assertEqual(belief.active_class_id, "unknown")
        self.assertEqual(belief.get_posteriors(), [])
        self.assertTrue(belief.sample_hidden_pool())  # fallback 不崩潰


class FakeCamera:
    def grab(self):
        return np.zeros((1080, 1920, 3), dtype=np.uint8)


class FakeDeckMgr:
    active_deck_name = "test"

    def get_remaining_self_deck(self, hand_ids, seen_ids):
        return [make_card(str(i)) for i in range(20)]


class TestCaptureSnapshot(unittest.TestCase):
    def _make_perception(self):
        perc = ScreenPerception.__new__(ScreenPerception)
        perc.db = CardDatabase.__new__(CardDatabase)
        perc.db.cards = {}
        perc.db.hash_index = []
        perc.db.identify_crop = lambda img: {
            "id": "sigil", "name": "土印", "type": "amulet",
            "keywords": [], "effects": {},
            "effects_v2": {"is_earth_sigil": True, "branches": []},
        }
        perc.deck_mgr = FakeDeckMgr()
        perc.belief = FakeBelief()
        from module_5_perception import ZeroDiskRingBuffer
        perc.ring_buffer = ZeroDiskRingBuffer(1080, 1920)
        perc.fsm = MatchLifecycleTracker(perc.belief)
        perc.last_known = {"my_hp": 20, "opp_hp": 20, "ep": 2, "sep": 2,
                           "opp_ep": 2, "opp_sep": 2,
                           "my_graveyard": 0, "opp_graveyard": 0}
        perc.last_snapshot_meta = {}
        perc.camera = FakeCamera()
        perc.ocr = lambda img: (None, None)
        # 手牌 3 張；先觀測 5 張建立基準，snapshot 應推估 combo=2
        perc.fsm.observe_hand_count(5)
        perc.extract_all_hand_cards = lambda frame, pp: (
            [make_card(str(i)) for i in range(3)],
            [config.ROI_MAP["my_hand_slots"][i] for i in range(3)],
        )
        perc._color_ratio = lambda img, hsv: 0.0
        orb_values = {"ep": (1, True), "sep": (2, True),
                      "opp_ep": (0, False), "opp_sep": (1, True)}
        perc._read_orb_count = lambda frame, roi, hsv, key, max_orbs=2: \
            orb_values[key]
        return perc

    def test_snapshot_fills_state(self):
        perc = self._make_perception()
        # 墓地 OCR：以 key 區分的假讀值
        orig_safe = perc._read_int_safe

        def fake_safe(img, key, default, lo, hi):
            values = {"my_hp": (18, True), "opp_hp": (15, True),
                      "my_graveyard": (6, True), "opp_graveyard": (9, True)}
            return values.get(key, orig_safe(img, key, default, lo, hi))

        perc._read_int_safe = fake_safe
        # 場上從者 OCR 回 hp>0，讓土印掃描有卡可數（5 格皆土印 -> clamp 5）
        perc._read_int = lambda img, default=0: 2
        env, boxes = perc.capture_full_snapshot()
        self.assertIsNotNone(env)
        self.assertEqual(env.hp, [18, 15])
        self.assertEqual(env.ep[0], 1)
        self.assertEqual(env.sep[0], 2)
        self.assertEqual(env.ep[1], 2)  # 低信心回退 FSM 值
        self.assertEqual(env.sep[1], 1)
        self.assertEqual(env.combo_count[0], 2)
        self.assertEqual(env.earth_sigils[0], 5)
        self.assertEqual(env.graveyard, [6, 9])
        self.assertIn("opp_ep", perc.last_snapshot_meta["low_confidence"])
        self.assertEqual(
            perc.last_snapshot_meta["opp_class"]["opp_class_id"], "unknown")

    def test_ocr_failure_falls_back_last_known(self):
        perc = self._make_perception()
        perc.last_known["my_graveyard"] = 11

        def boom(img):
            raise RuntimeError("ocr exploded")

        perc.ocr = boom
        value, ok = perc._read_int_safe(
            np.zeros((10, 10, 3), dtype=np.uint8),
            "my_graveyard", 0, 0, 40)
        self.assertEqual((value, ok), (11, False))


class TestCalibratorLabel(unittest.TestCase):
    def test_label_not_clipped(self):
        x, y = label_position(1900, 5, 1920, 1080)
        self.assertLessEqual(x + 150, 1920)
        self.assertGreaterEqual(y, 16)
        x, y = label_position(0, 500, 1920, 1080)
        self.assertEqual(x, 0)
        self.assertLess(y, 500)


if __name__ == "__main__":
    unittest.main(verbosity=2)
