"""Step 17 測試：效能與對局輔助強化。

執行：python3 tests/test_step17.py（在 step17/ 目錄下）
stub 模式同 test_step9。
"""
import contextlib
import json
import os
import random
import sys
import tempfile
import types
import unittest

import numpy as np
from PIL import Image, ImageDraw

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))


def _install_stubs():
    cv2 = types.ModuleType("cv2")
    cv2.COLOR_BGR2RGB = 4
    cv2.COLOR_BGR2HSV = 40
    cv2.cvtColor = lambda img, code: img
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

    def phash(img, hash_size=8):
        small = img.convert("L").resize((hash_size, hash_size))
        pixels = list(small.getdata())
        mean = sum(pixels) / len(pixels)
        return FakeHash([p > mean for p in pixels])

    def hex_to_hash(text):
        value = int(text, 16)
        return FakeHash([(value >> (63 - i)) & 1 for i in range(64)])

    imagehash.phash = phash
    imagehash.hex_to_hash = hex_to_hash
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


from bench import (  # noqa: E402
    bench_micro, bench_plan, make_stub_evaluator, summarize_ms,
    synthetic_db, synthetic_env,
)
from config import base_dir  # noqa: E402
from match_log import MatchLogRecorder, judge_result  # noqa: E402
from module_4_brain import evaluate_states_batch  # noqa: E402
from module_5_perception import (  # noqa: E402
    MatchPhase, ScreenPerception, detect_gameover,
    detect_mulligan_phase,
)
from module_6_overlay import mulligan_panel_lines  # noqa: E402
from mulligan import advise_mulligan, deck_curve  # noqa: E402


def _card(cid, cost, **kw):
    card = {"id": cid, "name": f"卡{cid}", "class_id": 5,
            "cost": cost, "atk": cost, "hp": cost,
            "type": "follower", "target": "none",
            "keywords": [], "effects": {}}
    card.update(kw)
    return card


def _deck(costs):
    """依費用清單組 40 張牌組（同名上限 3 以序號區分）。"""
    deck, counts = [], {}
    for cost in costs:
        counts[cost] = counts.get(cost, 0) + 1
        deck.append(_card(f"c{cost}_{counts[cost] // 3}", cost))
    return deck


class TestBench(unittest.TestCase):
    def test_synthetic_state_shapes(self):
        db = synthetic_db()
        env = synthetic_env(db)
        g, hm, mb, ob, _ids = env.encode_structured_state(db)
        self.assertEqual(g.shape, (32,))
        self.assertEqual(hm.shape, (9, 24))
        self.assertEqual(mb.shape, (5, 24))
        self.assertEqual(ob.shape, (5, 24))
        self.assertEqual(len(env.hands[0]), 6)

    def test_stub_evaluator_deterministic(self):
        ev = make_stub_evaluator()
        db = synthetic_db()
        state = synthetic_env(db).encode_structured_state(db)
        logits1, values1 = ev([state, state])
        logits2, _ = ev([state, state])
        self.assertEqual(logits1.shape, (2, 160))
        self.assertEqual(values1.shape, (2,))
        np.testing.assert_array_equal(logits1, logits2)

    def test_bench_plan_runs(self):
        result = bench_plan(iters=2)
        self.assertEqual(result["n"], 2)
        self.assertGreater(result["median_ms"], 0)
        self.assertGreaterEqual(result["avg_steps"], 1)

    def test_bench_micro_keys(self):
        result = bench_micro(iters=50)
        for key in ("clone_us", "legal_mask_us", "encode_us",
                    "clone_step_us"):
            self.assertGreater(result[key], 0)

    def test_summarize_ms(self):
        s = summarize_ms([10.0, 20.0, 30.0, 40.0])
        self.assertEqual(s["median_ms"], 25.0)
        self.assertEqual(s["min_ms"], 10.0)
        self.assertEqual(s["max_ms"], 40.0)

    def test_evaluate_buffers_reused(self):
        states = [(np.zeros(32, np.float32), np.zeros((9, 24), np.float32),
                   np.zeros((5, 24), np.float32),
                   np.zeros((5, 24), np.float32))] * 3
        seen = []

        def forward(stacked):
            seen.append(stacked)
            return (np.zeros((3, 160), np.float32),
                    np.zeros(3, np.float32))

        buffers = [None] * 4
        evaluate_states_batch(forward, states, buffers)
        evaluate_states_batch(forward, states, buffers)
        # 第二次呼叫重用同一組緩衝陣列
        self.assertIs(seen[0][0], seen[1][0])
        self.assertIs(seen[0][1], seen[1][1])


class TestFeatureCache(unittest.TestCase):
    def test_cache_returns_copy(self):
        db = synthetic_db()
        card = list(db.cards.values())[0]
        vec1 = db.card_to_feature_vector(card)
        vec1[0] = 9.9  # 呼叫端覆寫即時費用不可污染快取
        vec2 = db.card_to_feature_vector(card)
        self.assertNotEqual(vec2[0], 9.9)
        self.assertAlmostEqual(vec2[0], card["cost"] / 10.0)

    def test_cache_key_includes_cost(self):
        db = synthetic_db()
        card = dict(list(db.cards.values())[0])
        db.card_to_feature_vector(card)
        changed = dict(card, cost=card["cost"] + 3)
        vec = db.card_to_feature_vector(changed)
        self.assertAlmostEqual(vec[0], changed["cost"] / 10.0)


class TestMulliganAdvice(unittest.TestCase):
    def setUp(self):
        # 曲線：1費x6 2費x9 3費x9 4費x6 5費x6 7費x4 = 40
        self.deck = _deck([1] * 6 + [2] * 9 + [3] * 9
                          + [4] * 6 + [5] * 6 + [7] * 4)

    def test_first_player_curve(self):
        hand = [_card("a", 1), _card("b", 2),
                _card("c", 7), _card("d", 5)]
        advice = advise_mulligan(hand, self.deck)
        self.assertFalse(advice["is_second"])
        self.assertEqual(sorted(advice["keep"]), [0, 1])
        self.assertEqual(sorted(advice["replace"]), [2, 3])

    def test_second_player_keeps_engine(self):
        # Step 28B 更正：後攻亦 4 張，先後手由行動順序面板
        # 明確傳入 is_second，不由張數推斷
        engine = _card("eng", 4, effects={"draw": 2})
        hand = [_card("a", 1), _card("b", 2), engine,
                _card("c", 7)]
        advice = advise_mulligan(hand, self.deck,
                                 is_second=True)
        self.assertTrue(advice["is_second"])
        self.assertIn(2, advice["keep"])
        self.assertIn(3, advice["replace"])

    def test_duplicate_mid_cost_replaced(self):
        hand = [_card("a", 2), _card("x", 4),
                _card("x", 4), _card("b", 1)]
        advice = advise_mulligan(hand, self.deck)
        keeps = [c["keep"] for c in advice["cards"]
                 if c["name"] == "卡x"]
        self.assertEqual(keeps.count(True), 1)

    def test_unknown_hand_returns_none(self):
        hand = [_card("a", 1), {"id": "unknown_hand", "cost": 2},
                _card("b", 2), _card("c", 3)]
        self.assertIsNone(advise_mulligan(hand, self.deck))

    def test_bad_hand_size_returns_none(self):
        self.assertIsNone(advise_mulligan([_card("a", 1)] * 3,
                                          self.deck))
        self.assertIsNone(advise_mulligan([_card("a", 1)] * 4, []))

    def test_all_high_cost_keeps_lowest(self):
        hand = [_card("a", 6), _card("b", 7),
                _card("c", 8), _card("d", 9)]
        advice = advise_mulligan(hand, self.deck)
        self.assertEqual(advice["keep"], [0])

    def test_deck_curve(self):
        curve = deck_curve(self.deck)
        self.assertEqual(curve["total"], 40)
        self.assertEqual(curve["low_cost"], 15)

    def test_panel_lines(self):
        self.assertEqual(mulligan_panel_lines(None), [])
        hand = [_card("a", 1), _card("b", 7),
                _card("c", 2), _card("d", 3)]
        lines = mulligan_panel_lines(
            advise_mulligan(hand, self.deck))
        self.assertEqual(lines[0][1], "title")
        self.assertTrue(any("保留" in t for t, _ in lines))
        self.assertTrue(any("換掉" in t for t, _ in lines))


class TestPhaseDetection(unittest.TestCase):
    def _obs(self, **kw):
        obs = {"my_hp": 20, "opp_hp": 20, "my_hp_ok": True,
               "opp_hp_ok": True, "my_max_pp": 0,
               "is_my_turn": False, "hand_count": 4,
               "my_board_count": 0, "opp_board_count": 0,
               "mulligan_btn_text": "決定"}
        obs.update(kw)
        return obs

    def test_mulligan_all_signals(self):
        self.assertTrue(detect_mulligan_phase(self._obs()))
        self.assertTrue(detect_mulligan_phase(
            self._obs(hand_count=4, mulligan_btn_text="換牌確定")))
        # Step 28B 更正：起手皆 4 張，5 張非換牌起手
        self.assertFalse(detect_mulligan_phase(
            self._obs(hand_count=5)))

    def test_mulligan_rejects_turn1(self):
        # Turn 1 正常對局：回合鈕亮藍 / 無按鈕文字 -> 非換牌
        self.assertFalse(detect_mulligan_phase(
            self._obs(is_my_turn=True)))
        self.assertFalse(detect_mulligan_phase(
            self._obs(mulligan_btn_text=None)))
        self.assertFalse(detect_mulligan_phase(
            self._obs(mulligan_btn_text="結束回合")))

    def test_mulligan_rejects_uncertain(self):
        self.assertFalse(detect_mulligan_phase(
            self._obs(my_hp_ok=False)))
        self.assertFalse(detect_mulligan_phase(
            self._obs(my_hp=19)))
        self.assertFalse(detect_mulligan_phase(
            self._obs(my_board_count=1)))
        self.assertFalse(detect_mulligan_phase(
            self._obs(hand_count=6)))
        self.assertFalse(detect_mulligan_phase({}))

    def test_gameover(self):
        self.assertTrue(detect_gameover(
            {"opp_hp": 0, "opp_hp_ok": True,
             "my_hp": 12, "my_hp_ok": True}))
        self.assertFalse(detect_gameover(
            {"opp_hp": 0, "opp_hp_ok": False,
             "my_hp": 12, "my_hp_ok": True}))
        self.assertFalse(detect_gameover(
            {"opp_hp": 5, "opp_hp_ok": True,
             "my_hp": 12, "my_hp_ok": True}))


class TestMatchLog(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "match_log.jsonl")
        self.recorder = MatchLogRecorder(path=self.path)
        self.belief = {
            "active_class_id": "5",
            "exposed_cards": {"x": 2, "y": 1},
            "posteriors": [("Midrange Abysscraft", 0.8),
                           ("Other", 0.2)],
        }

    def tearDown(self):
        self.tmp.cleanup()

    def _snap(self, match_id=1, phase="MY_TURN", turn=3,
              my_hp=18, opp_hp=15):
        return {"match_id": match_id, "phase": phase, "turn": turn,
                "my_hp": my_hp, "opp_hp": opp_hp,
                "recognition": {"high": 10, "medium": 2,
                                "low": 1, "unknown": 0}}

    def _read(self):
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def test_judge_result(self):
        self.assertEqual(judge_result("GAME_OVER", 10, 0), "win")
        self.assertEqual(judge_result("GAME_OVER", 0, 10), "lose")
        self.assertEqual(judge_result("GAME_OVER", 10, 5), "unknown")
        self.assertEqual(judge_result("MY_TURN", 10, 0), "unknown")

    def test_full_match_written_once(self):
        self.recorder.observe(self._snap(), self.belief, "夜魔")
        self.recorder.record_analysis(55.0, 120.0, 3)
        self.recorder.record_analysis(60.0, 100.0, 2)
        written = self.recorder.observe(
            self._snap(phase="GAME_OVER", turn=9, opp_hp=0),
            self.belief, "夜魔")
        self.assertIsNotNone(written)
        self.assertEqual(written["result"], "win")
        self.assertEqual(written["my_deck_name"], "夜魔")
        self.assertEqual(written["opp_archetypes"][0]["name"],
                         "Midrange Abysscraft")
        self.assertEqual(written["opp_exposed_count"], 3)
        self.assertEqual(written["analysis_count"], 2)
        self.assertEqual(written["recognition"]["high"], 10)
        # 重複 observe 同一局不重複寫入
        self.recorder.observe(
            self._snap(phase="GAME_OVER", opp_hp=0), self.belief)
        self.assertEqual(len(self._read()), 1)

    def test_new_match_finishes_previous_unknown(self):
        self.recorder.observe(self._snap(match_id=1), self.belief)
        self.recorder.observe(self._snap(match_id=2), self.belief)
        records = self._read()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["result"], "unknown")
        self.recorder.finish_current()
        self.assertEqual(len(self._read()), 2)

    def test_no_match_no_record(self):
        self.assertIsNone(self.recorder.observe(
            self._snap(match_id=0), self.belief))
        self.assertIsNone(self.recorder.finish_current())
        self.assertFalse(os.path.exists(self.path))

    def test_surrender_unknown(self):
        self.recorder.observe(self._snap(), self.belief)
        written = self.recorder.observe(
            self._snap(phase="GAME_OVER", my_hp=12, opp_hp=8),
            self.belief)
        self.assertEqual(written["result"], "unknown")


class TestPerceptionSnapshots(unittest.TestCase):
    def _perception(self, phase, hand, deck_ids):
        p = object.__new__(ScreenPerception)
        p.fsm = types.SimpleNamespace(match_id=3, phase=phase, turn=1)
        p.last_hand_cards = hand
        p.last_hp = {"my_hp": 20, "opp_hp": 20}
        p.recognition_stats = {"high": 5, "medium": 1,
                               "low": 0, "unknown": 0}
        p.deck_mgr = types.SimpleNamespace(active_deck_ids=deck_ids)
        p.db = synthetic_db()
        p._lock = __import__("threading").RLock()
        return p

    def test_mulligan_advice_only_in_phase(self):
        db = synthetic_db()
        deck_ids = list(db.cards) * 3
        hand = [dict(c, id_confidence="high")
                for c in list(db.cards.values())[:4]]
        p = self._perception(MatchPhase.MULLIGAN, hand, deck_ids)
        self.assertIsNotNone(p.mulligan_advice())
        p2 = self._perception(MatchPhase.MY_TURN, hand, deck_ids)
        self.assertIsNone(p2.mulligan_advice())

    def test_mulligan_advice_low_confidence_none(self):
        db = synthetic_db()
        deck_ids = list(db.cards) * 3
        hand = [dict(c, id_confidence="low")
                for c in list(db.cards.values())[:4]]
        p = self._perception(MatchPhase.MULLIGAN, hand, deck_ids)
        self.assertIsNone(p.mulligan_advice())

    def test_match_log_snapshot(self):
        p = self._perception(MatchPhase.MY_TURN, [], [])
        snap = p.match_log_snapshot()
        self.assertEqual(snap["match_id"], 3)
        self.assertEqual(snap["phase"], "MY_TURN")
        self.assertEqual(snap["recognition"]["high"], 5)


class TestPackaging(unittest.TestCase):
    def test_base_dir_not_frozen(self):
        self.assertTrue(base_dir().endswith("sv_ai_v2"))

    def test_spec_and_bat_exist(self):
        src = os.path.join(os.path.dirname(
            os.path.abspath(__file__)), "..", "sv_ai_v2")
        for name in ("sv_ai_v2.spec", "build_exe.bat",
                     "PACKAGING.md", "requirements-build.txt"):
            self.assertTrue(os.path.exists(os.path.join(src, name)),
                            name)
        with open(os.path.join(src, "sv_ai_v2.spec"),
                  encoding="utf-8") as f:
            spec = f.read()
        self.assertIn("console=True", spec)
        self.assertIn("meta_decks", spec)
        with open(os.path.join(src, "PACKAGING.md"),
                  encoding="utf-8") as f:
            self.assertIn("未實機驗證", f.read())


if __name__ == "__main__":
    unittest.main()
