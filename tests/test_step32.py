"""Step 32 測試：勝率校準（calibration.py + 顯示層）。

涵蓋：Platt/isotonic 單調性與 PAVA、合成過度自信資料
Brier/logloss 改善、存讀與不合法檔拒絕、樣本門檻
（n/每類/局數/單一類別）拒絕且不寫檔、apply 邊界、
explain 校準標示向後相容、自我對局蒐集視角配對
（active player 符號）、run_calibration 注入 fake
evaluator/env、brain plan 顯示校準且決策不變、權重
綁定失效、main --mode calibrate 入口、核心契約不變。
執行：python3 tests/test_step32.py（在 step32/ 目錄下）
stub 模式同 test_step24（無 torch/cv2/PyQt）。
"""
import contextlib
import json
import math
import os
import random
import sys
import tempfile
import types
import unittest

import numpy as np

SRC = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2"))
sys.path.insert(0, SRC)


def _install_stubs():
    for name in ("cv2", "httpx", "imagehash"):
        if name in sys.modules:
            continue
        try:
            __import__(name)
        except ImportError:
            mod = types.ModuleType(name)
            if name == "cv2":
                mod.COLOR_BGR2RGB = 4
                mod.COLOR_BGR2HSV = 40
                mod.RETR_EXTERNAL = 0
                mod.CHAIN_APPROX_SIMPLE = 2
                mod.cvtColor = lambda img, code: img
                mod.resize = lambda img, size: np.zeros(
                    (size[1], size[0], 3), dtype=np.uint8)
                mod.absdiff = lambda a, b: np.abs(
                    a.astype(int) - b.astype(int)).astype(np.uint8)
                mod.inRange = lambda img, lo, hi: np.zeros(
                    img.shape[:2], dtype=np.uint8)
                mod.bitwise_or = lambda a, b: np.bitwise_or(a, b)
                mod.findContours = lambda *a, **k: ([], None)
                mod.boundingRect = lambda c: (0, 0, 20, 20)
                mod.getRotationMatrix2D = lambda *a, **k: np.eye(
                    2, 3, dtype=np.float32)
                mod.warpAffine = lambda img, m, size: img
            elif name == "httpx":
                mod.Client = object
                mod.get = lambda *a, **k: None
            else:
                mod.phash = lambda img, hash_size=8: None
                mod.hex_to_hash = lambda h: None
            sys.modules[name] = mod

    if "PyQt6" not in sys.modules:
        try:
            import PyQt6  # noqa: F401
        except ImportError:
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
            for name, mod in (("PyQt6", pyqt6),
                              ("PyQt6.QtCore", qt_core),
                              ("PyQt6.QtGui", qt_gui),
                              ("PyQt6.QtWidgets", qt_widgets)):
                sys.modules.setdefault(name, mod)

    if "keyboard" not in sys.modules:
        try:
            import keyboard  # noqa: F401
        except ImportError:
            keyboard = types.ModuleType("keyboard")
            keyboard.is_pressed = lambda key: False
            sys.modules["keyboard"] = keyboard

    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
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
            torch.cuda = types.SimpleNamespace(
                is_available=lambda: False)
            torch.no_grad = contextlib.nullcontext
            torch.from_numpy = lambda arr: arr
            torch.tensor = lambda arr, device=None: np.asarray(arr)
            torch.optim = types.SimpleNamespace(
                AdamW=lambda *a, **k: types.SimpleNamespace(
                    zero_grad=lambda: None, step=lambda: None))
            torch.load = lambda *a, **k: {}
            torch.save = lambda *a, **k: None
            sys.modules["torch"] = torch
            sys.modules["torch.nn"] = nn
            sys.modules["torch.nn.functional"] = functional


_install_stubs()

import calibration  # noqa: E402
import config  # noqa: E402
from calibration import (  # noqa: E402
    MIN_GAMES, MIN_PER_CLASS, MIN_SAMPLES, apply_calibration,
    brier_score, calibration_matches_weights,
    calibration_reject_reason, collect_from_game,
    collect_self_play_samples, fit_calibration, fit_isotonic,
    fit_platt, is_usable_calibration, load_calibration, log_loss,
    raw_prob, run_calibration, save_calibration, weights_sha256)
from explain import (  # noqa: E402
    annotate_action, format_reason, format_win_prob)


def overconfident_samples(games=60, per_game=20, seed=0):
    """過度自信合成資料：raw p=sigmoid(2z)，真實 p=sigmoid(0.9z)。"""
    rng = random.Random(seed)
    samples = []
    for g in range(games):
        for _ in range(per_game):
            z = rng.gauss(0, 1.2)
            v = math.tanh(z)
            p_true = 1.0 / (1.0 + math.exp(-0.9 * z))
            y = 1 if rng.random() < p_true else 0
            samples.append((v, y, g))
    return samples


class TestPlatt(unittest.TestCase):
    def test_monotonic_and_shrinkage(self):
        samples = overconfident_samples()
        params = fit_platt(samples)
        self.assertIsNotNone(params)
        # 過度自信 -> a 明顯小於恆等映射的 2
        self.assertGreater(params["a"], 0.0)
        self.assertLess(params["a"], 1.5)
        calib = {"method": "platt", "params": params,
                 "n_samples": len(samples)}
        probs = [apply_calibration(v / 20.0, calib)
                 for v in range(-20, 21)]
        self.assertTrue(all(b >= a for a, b in
                            zip(probs, probs[1:])))
        # 校準後極端值被收縮，不再貼近 0/1
        self.assertLess(apply_calibration(0.99, calib), 0.99)
        self.assertGreater(apply_calibration(-0.99, calib), 0.01)

    def test_identity_when_already_calibrated(self):
        # 真實 p 恰為 (v+1)/2 時 a 應接近 2
        rng = random.Random(1)
        samples = []
        for g in range(60):
            for _ in range(30):
                v = rng.uniform(-0.95, 0.95)
                y = 1 if rng.random() < (v + 1) / 2 else 0
                samples.append((v, y, g))
        params = fit_platt(samples)
        self.assertAlmostEqual(params["a"], 2.0, delta=0.45)
        self.assertAlmostEqual(params["b"], 0.0, delta=0.25)

    def test_anti_correlated_never_decreasing(self):
        # value 與勝負反相關（異常）：a 夾為 0 常數模型
        samples = [(0.9, 0)] * 50 + [(-0.9, 1)] * 50
        params = fit_platt(samples)
        self.assertEqual(params["a"], 0.0)
        calib = {"method": "platt", "params": params,
                 "n_samples": 1000}
        self.assertAlmostEqual(apply_calibration(-1, calib),
                               apply_calibration(1, calib))

    def test_single_class_and_empty(self):
        self.assertIsNone(fit_platt([(0.5, 1)] * 10))
        self.assertIsNone(fit_platt([]))
        self.assertIsNone(fit_isotonic([(0.5, 0)] * 10))


class TestIsotonic(unittest.TestCase):
    def test_pava_known_blocks(self):
        samples = [(-0.8, 0), (-0.4, 1), (0.0, 0),
                   (0.4, 1), (0.8, 1)]
        bps = fit_isotonic(samples)
        # 1,0 違反單調合併為 0.5 區塊（x 平均 -0.2）
        self.assertEqual(len(bps), 4)
        # Step33 S2 Laplace 平滑：(pos+1)/(count+2)
        self.assertAlmostEqual(bps[0][1], 1 / 3)
        self.assertAlmostEqual(bps[1][0], -0.2)
        self.assertAlmostEqual(bps[1][1], 0.5)
        self.assertAlmostEqual(bps[2][1], 2 / 3)
        xs = [x for x, _p in bps]
        ps = [p for _x, p in bps]
        self.assertTrue(all(b > a for a, b in zip(xs, xs[1:])))
        self.assertTrue(all(b >= a for a, b in zip(ps, ps[1:])))

    def test_monotonic_apply_and_clamp_ends(self):
        samples = overconfident_samples()
        bps = fit_isotonic(samples)
        calib = {"method": "isotonic", "breakpoints": bps,
                 "n_samples": len(samples)}
        probs = [apply_calibration(v / 20.0, calib)
                 for v in range(-20, 21)]
        self.assertTrue(all(b >= a for a, b in
                            zip(probs, probs[1:])))
        self.assertEqual(apply_calibration(-5, calib),
                         apply_calibration(-1, calib))
        self.assertEqual(apply_calibration(5, calib),
                         apply_calibration(1, calib))
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))


class TestFitCalibration(unittest.TestCase):
    def test_brier_and_logloss_improve(self):
        samples = overconfident_samples()
        calib = fit_calibration(samples)
        self.assertIsNotNone(calib)
        self.assertLess(calib["brier_after"],
                        calib["brier_before"])
        self.assertLess(calib["logloss_after"],
                        calib["logloss_before"])
        # 必要欄位齊全
        for field in ("method", "n_samples", "brier_before",
                      "brier_after", "fitted_at", "value_range"):
            self.assertIn(field, calib)
        self.assertIn(calib["method"], ("platt", "isotonic"))
        if calib["method"] == "platt":
            self.assertIn("params", calib)
        else:
            self.assertIn("breakpoints", calib)
        self.assertEqual(calib["n_samples"], len(samples))
        self.assertEqual(calib["n_games"], 60)
        self.assertLessEqual(calib["value_range"][0],
                             calib["value_range"][1])
        # CV 兩候選皆記錄可稽核
        self.assertEqual(set(calib["cv_brier"]),
                         {"platt", "isotonic"})

    def test_forced_methods(self):
        samples = overconfident_samples()
        self.assertEqual(
            fit_calibration(samples, method="platt")["method"],
            "platt")
        iso = fit_calibration(samples, method="isotonic")
        self.assertEqual(iso["method"], "isotonic")
        self.assertLess(iso["brier_after"], iso["brier_before"])

    def test_reject_insufficient_samples(self):
        samples = overconfident_samples(games=60, per_game=20)
        small = samples[:MIN_SAMPLES - 1]
        self.assertIsNone(fit_calibration(small))
        self.assertIn("樣本不足", calibration_reject_reason(small))

    def test_reject_single_class(self):
        samples = [(0.5, 1, g) for g in range(30)
                   for _ in range(10)]
        self.assertIsNone(fit_calibration(samples))
        self.assertIn("單一類別",
                      calibration_reject_reason(samples))

    def test_reject_per_class_floor(self):
        samples = ([(0.5, 1, g) for g in range(30)
                    for _ in range(1)][:MIN_PER_CLASS - 1]
                   + [(-0.5, 0, g) for g in range(30)
                      for _ in range(12)])
        self.assertGreaterEqual(len(samples), MIN_SAMPLES)
        self.assertIsNone(fit_calibration(samples))
        self.assertIn("每類", calibration_reject_reason(samples))

    def test_reject_too_few_games(self):
        # 樣本數足夠但僅 10 局：同局相關，有效樣本不足
        samples = overconfident_samples(
            games=MIN_GAMES - 10, per_game=40)
        self.assertGreaterEqual(len(samples), MIN_SAMPLES)
        self.assertIsNone(fit_calibration(samples))
        self.assertIn("局數不足",
                      calibration_reject_reason(samples))

    def test_no_game_id_still_fits(self):
        samples = [(v, y) for v, y, _g in
                   overconfident_samples()]
        calib = fit_calibration(samples)
        self.assertIsNotNone(calib)
        self.assertIsNone(calib["n_games"])

    def test_cv_folds_grouped_by_game(self):
        norm = calibration._normalize_samples(
            overconfident_samples(games=30, per_game=10))
        assignment = calibration._fold_assignment(norm)
        fold_of = {}
        for (_v, _y, g), fold in zip(norm, assignment):
            if g in fold_of:
                self.assertEqual(fold_of[g], fold)
            fold_of[g] = fold
        self.assertGreater(len(set(assignment)), 1)


class TestSaveLoadApply(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "sub",
                                 "calibration.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip(self):
        calib = fit_calibration(overconfident_samples())
        saved = save_calibration(calib, self.path)
        self.assertEqual(saved, self.path)
        loaded = load_calibration(self.path)
        self.assertEqual(loaded["method"], calib["method"])
        self.assertEqual(loaded["n_samples"],
                         calib["n_samples"])
        for v in (-1, -0.5, 0, 0.5, 1):
            self.assertAlmostEqual(
                apply_calibration(v, loaded),
                apply_calibration(v, calib))

    def test_save_invalid_writes_nothing(self):
        self.assertIsNone(save_calibration(None, self.path))
        self.assertFalse(os.path.exists(self.path))
        small = {"method": "platt",
                 "params": {"a": 1.0, "b": 0.0},
                 "n_samples": MIN_SAMPLES - 1}
        self.assertIsNone(save_calibration(small, self.path))
        self.assertFalse(os.path.exists(self.path))

    def test_load_rejects_bad_files(self):
        self.assertIsNone(load_calibration(self.path))  # 不存在
        os.makedirs(os.path.dirname(self.path))
        bad_payloads = [
            "not json",
            json.dumps({"method": "platt",
                        "params": {"a": -1.0, "b": 0.0},
                        "n_samples": 1000}),       # a<0 遞減
            json.dumps({"method": "isotonic",
                        "breakpoints": [[-0.5, 0.8], [0.5, 0.2]],
                        "n_samples": 1000}),       # 非單調
            json.dumps({"method": "platt",
                        "params": {"a": 1.0, "b": 0.0},
                        "n_samples": 10}),         # 樣本不足
            json.dumps({"method": "unknown",
                        "n_samples": 1000}),
        ]
        for payload in bad_payloads:
            with open(self.path, "w", encoding="utf-8") as f:
                f.write(payload)
            self.assertIsNone(load_calibration(self.path), payload)

    def test_apply_boundaries_and_fallback(self):
        calib = {"method": "platt",
                 "params": {"a": 0.8, "b": 0.0},
                 "n_samples": 1000}
        self.assertTrue(is_usable_calibration(calib))
        self.assertEqual(apply_calibration(5, calib),
                         apply_calibration(1, calib))
        self.assertEqual(apply_calibration(-5, calib),
                         apply_calibration(-1, calib))
        self.assertAlmostEqual(apply_calibration(0, calib), 0.5)
        # 無校準/異常輸入退回未校準映射
        self.assertEqual(apply_calibration(0.5, None), 0.75)
        self.assertEqual(apply_calibration(float("nan"), calib),
                         apply_calibration(0, calib))
        self.assertEqual(apply_calibration("x", None), 0.5)
        self.assertEqual(raw_prob(2), 1.0)
        self.assertEqual(raw_prob(-2), 0.0)
        self.assertFalse(is_usable_calibration(None))
        self.assertFalse(is_usable_calibration(
            {"method": "platt", "params": {"a": 1, "b": 0},
             "n_samples": 10}))

    def test_brier_logloss_helpers(self):
        self.assertAlmostEqual(brier_score([1, 0], [1, 0]), 0.0)
        self.assertAlmostEqual(brier_score([0.5], [1]), 0.25)
        self.assertLess(log_loss([0.9], [1]),
                        log_loss([0.1], [1]))
        self.assertTrue(math.isfinite(log_loss([0.0], [1])))

    def test_weights_binding(self):
        weights = os.path.join(self.tmp.name, "model.pt")
        with open(weights, "wb") as f:
            f.write(b"weights-v1")
        calib = {"method": "platt",
                 "params": {"a": 1.0, "b": 0.0},
                 "n_samples": 1000,
                 "weights_sha256": weights_sha256(weights)}
        self.assertTrue(calibration_matches_weights(
            calib, weights))
        with open(weights, "wb") as f:
            f.write(b"weights-v2-retrained")
        self.assertFalse(calibration_matches_weights(
            calib, weights))
        os.remove(weights)
        self.assertFalse(calibration_matches_weights(
            calib, weights))
        # 無綁定的手動校準檔不受權重檢查影響
        manual = {"method": "platt",
                  "params": {"a": 1.0, "b": 0.0},
                  "n_samples": 1000}
        self.assertTrue(calibration_matches_weights(
            manual, weights))


class FakeEnv:
    """假環境：active 逐歩交替，length 步後 winner 定局。"""

    def __init__(self, winner=1, length=20):
        self.active = 0
        self.winner_to_be = winner
        self.length = length
        self.steps = 0
        self.done = False
        self.winner = -1
        self.actions = []

    def encode_structured_state(self, db=None):
        return (self.active, self.winner_to_be)

    def get_legal_mask(self):
        mask = [0.0] * 160
        mask[0] = 1.0
        mask[158] = 1.0
        return mask

    def step(self, action):
        if action not in (0, 158):
            return False
        self.actions.append(action)
        self.steps += 1
        if self.steps >= self.length:
            self.done = True
            self.winner = self.winner_to_be
        else:
            self.active = 1 - self.active
        return True


def perspective_evaluator(states):
    """value 為 active 視角：active 將勝 +0.8、將敗 -0.8。"""
    logits, values = [], []
    for active, winner in states:
        row = [0.0] * 160
        row[0] = 10.0  # 貪婪偏好動作 0
        logits.append(row)
        values.append(0.8 if active == winner else -0.8)
    return logits, values


class TestCollection(unittest.TestCase):
    def test_perspective_pairing(self):
        # winner=1：active=1 取樣應得 (+0.8, label 1)，
        # active=0 取樣應得 (-0.8, label 0)，符號不可反
        env = FakeEnv(winner=1, length=20)
        samples = collect_from_game(
            env, perspective_evaluator, sample_every=1)
        self.assertEqual(len(samples), 20)
        for value, label in samples:
            if label == 1:
                self.assertEqual(value, 0.8)
            else:
                self.assertEqual(value, -0.8)
        self.assertEqual(sum(y for _v, y in samples), 10)

    def test_constant_value_opposite_labels(self):
        # value 恆 +0.8（active 自認優勢）：兩位玩家取樣
        # 標籤相反，證明標籤以取樣玩家而非固定玩家 0 計
        def evaluator(states):
            return ([[0.0] * 160 for _ in states],
                    [0.8] * len(states))

        env = FakeEnv(winner=0, length=10)
        samples = collect_from_game(env, evaluator,
                                    sample_every=1,
                                    policy=lambda e, p: 158)
        self.assertTrue(all(v == 0.8 for v, _y in samples))
        self.assertEqual([y for _v, y in samples],
                         [1, 0] * 5)

    def test_sample_every_and_policy_injection(self):
        calls = []

        def evaluator(states):
            calls.append(len(states))
            return perspective_evaluator(states)

        env = FakeEnv(winner=0, length=30)
        samples = collect_from_game(
            env, evaluator, sample_every=10,
            policy=lambda e, p: 158)
        self.assertEqual(len(samples), 3)  # 步 0/10/20
        # 有 policy 時僅取樣步呼叫 evaluator
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(a == 158 for a in env.actions))

    def test_greedy_policy_and_illegal_fallback(self):
        env = FakeEnv(winner=1, length=5)
        collect_from_game(env, perspective_evaluator,
                          sample_every=100)
        self.assertTrue(all(a == 0 for a in env.actions))
        # policy 回非法動作：強制 158 不死循環
        env2 = FakeEnv(winner=1, length=5)
        samples = collect_from_game(
            env2, perspective_evaluator, sample_every=1,
            policy=lambda e, p: 5)
        self.assertEqual(len(samples), 5)
        self.assertTrue(all(a == 158 for a in env2.actions))

    def test_unfinished_game_discarded(self):
        env = FakeEnv(winner=1, length=100)
        samples = collect_from_game(
            env, perspective_evaluator, sample_every=1,
            max_steps=10)
        self.assertEqual(samples, [])

    def test_self_play_game_ids_and_alternation(self):
        counter = {"n": 0}

        def factory(deck0, deck1):
            g = counter["n"]
            counter["n"] += 1
            return FakeEnv(winner=g % 2, length=20)

        samples = collect_self_play_samples(
            [["a"], ["b"]], perspective_evaluator, games=6,
            sample_every=10, seed=3, env_factory=factory)
        self.assertEqual(len(samples), 12)  # 每局 2 點
        self.assertEqual({g for _v, _y, g in samples},
                         set(range(6)))

    def test_run_calibration_injected(self):
        counter = {"n": 0}

        def factory(deck0, deck1):
            g = counter["n"]
            counter["n"] += 1
            return FakeEnv(winner=g % 2, length=100)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "calibration.json")
            lines = []
            result = run_calibration(
                games=30, sample_every=10, seed=1, path=path,
                evaluator=perspective_evaluator,
                decks=[["a"], ["b"]], env_factory=factory,
                print_fn=lines.append)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["n_samples"], 300)
            self.assertEqual(result["n_games"], 30)
            self.assertTrue(os.path.exists(path))
            loaded = load_calibration(path)
            self.assertIsNotNone(loaded)
            self.assertTrue(any("Brier" in line
                                for line in lines))
            self.assertTrue(any("校準 n=300" in line
                                for line in lines))

    def test_run_calibration_reject_keeps_existing_file(self):
        def factory(deck0, deck1):
            return FakeEnv(winner=0, length=20)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "calibration.json")
            with open(path, "w", encoding="utf-8") as f:
                f.write("sentinel")
            result = run_calibration(
                games=2, sample_every=10, path=path,
                evaluator=perspective_evaluator,
                decks=[["a"], ["b"]], env_factory=factory,
                print_fn=lambda *a: None)
            self.assertFalse(result["ok"])
            self.assertIn("樣本不足", result["reason"])
            with open(path, encoding="utf-8") as f:
                self.assertEqual(f.read(), "sentinel")


class TestDisplay(unittest.TestCase):
    def test_format_win_prob_backward_compat(self):
        self.assertEqual(format_win_prob(0.0), "<1%（未校準）")
        self.assertEqual(format_win_prob(100.0), ">99%（未校準）")
        self.assertEqual(format_win_prob(62.0), "62.0%")
        self.assertEqual(
            format_win_prob(62.0, uncalibrated=True),
            "62.0%（未校準）")

    def test_format_win_prob_calibrated(self):
        self.assertEqual(
            format_win_prob(62.0, calibrated=True,
                            calibration_n=1234),
            "62.0%（校準 n=1234）")
        # 校準後極端值不附未校準標記
        self.assertEqual(
            format_win_prob(0.4, calibrated=True,
                            calibration_n=500),
            "<1%（校準 n=500）")
        self.assertEqual(
            format_win_prob(99.6, calibrated=True,
                            calibration_n=500),
            ">99%（校準 n=500）")
        self.assertEqual(
            format_win_prob(62.0, calibrated=True),
            "62.0%（校準）")

    def test_format_reason_calibrated(self):
        reason = format_reason(["解場"], 62.0, 3.5,
                               calibrated=True,
                               calibration_n=800)
        self.assertIn("勝率62.0%（校準 n=800）(+3.5)", reason)
        self.assertNotIn("未校準", reason)

    def test_annotate_action_calibrated_fields(self):
        env = types.SimpleNamespace(
            active=0, hp=[20, 20], boards=[[], []],
            hands=[[], []])
        info = annotate_action(
            {"label": "x"}, env, 158, env, 0.4,
            calibrated=True, calibration_n=500)
        self.assertEqual(info["win_prob_display"],
                         "<1%（校準 n=500）")
        self.assertFalse(info["win_prob_uncalibrated"])
        self.assertTrue(info["win_prob_calibrated"])
        self.assertEqual(info["calibration_n"], 500)
        # 未校準路徑不變
        info2 = annotate_action({"label": "x"}, env, 158, env, 0.4)
        self.assertEqual(info2["win_prob_display"],
                         "<1%（未校準）")
        self.assertTrue(info2["win_prob_uncalibrated"])
        self.assertFalse(info2["win_prob_calibrated"])
        self.assertIsNone(info2["calibration_n"])


class TestBrainIntegration(unittest.TestCase):
    def _plan(self, calib):
        # 以受控樹結果（root value 飽和 +1）單測顯示層；
        # 搜尋整合已由既有 step 測試覆蓋
        import module_4_brain as brain_module
        from bench import _StubBelief, synthetic_db, synthetic_env
        from module_4_brain import TacticalBrainV2
        db = synthetic_db()
        env = synthetic_env(db)
        pi = np.zeros(160, dtype=np.float32)
        pi[158] = 1.0
        original = brain_module.run_parallel_determinized_trees
        brain_module.run_parallel_determinized_trees = \
            lambda *a, **k: [(pi, 1.0, {158: (10, 0.5)})] * 4
        try:
            brain = object.__new__(TacticalBrainV2)
            brain.db, brain.model, brain.device = db, None, None
            brain.sims, brain.target_ms = 16, 100000.0
            if calib is not None:
                brain.calibration = calib
            random.seed(1)
            actions, win_prob = brain.plan_turn_safe(
                env, _StubBelief(db), num_trees=4, sims=16)
        finally:
            brain_module.run_parallel_determinized_trees = original
        return brain, actions, win_prob

    def test_plan_calibrated_display_decision_unchanged(self):
        calib = {"method": "platt",
                 "params": {"a": 0.8, "b": 0.0},
                 "n_samples": 1000}
        brain_c, actions_c, wp_c = self._plan(calib)
        _brain_u, actions_u, wp_u = self._plan(None)
        self.assertTrue(actions_c and actions_u)
        # 決策不變：校準只改顯示層
        self.assertEqual(actions_c[0]["action"],
                         actions_u[0]["action"])
        # 飽和 value=1：未校準 >99% 附未校準，校準後收縮
        self.assertGreater(wp_u, 99.0)
        self.assertLess(wp_c, wp_u)
        self.assertTrue(brain_c.last_win_prob_calibrated)
        self.assertFalse(brain_c.last_win_prob_uncalibrated)
        self.assertEqual(brain_c.last_calibration_n, 1000)
        self.assertIn("校準 n=1000", actions_c[0]["reason"])
        self.assertNotIn("未校準", actions_c[0]["reason"])
        self.assertIn("未校準", actions_u[0]["reason"])

    def test_load_brain_calibration_weights_gate(self):
        from module_4_brain import load_brain_calibration
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "model.pt")
            with open(weights, "wb") as f:
                f.write(b"v1")
            calib = fit_calibration(overconfident_samples())
            calib["weights_sha256"] = weights_sha256(weights)
            path = os.path.join(tmp, "calibration.json")
            save_calibration(calib, path)
            self.assertIsNotNone(
                load_brain_calibration(path, weights))
            with open(weights, "wb") as f:
                f.write(b"v2")
            self.assertIsNone(
                load_brain_calibration(path, weights))
            self.assertIsNone(load_brain_calibration(
                os.path.join(tmp, "missing.json"), weights))


class TestMainAndContract(unittest.TestCase):
    def _read(self, *parts):
        with open(os.path.join(SRC, *parts),
                  encoding="utf-8") as f:
            return f.read()

    def test_main_calibrate_mode(self):
        main_src = self._read("main.py")
        self.assertIn('"calibrate"', main_src)
        self.assertIn('"--games"', main_src)
        self.assertIn('"--sample-every"', main_src)
        self.assertIn("run_calibration", main_src)
        # summary 傳入校準標示
        self.assertIn("last_win_prob_calibrated", main_src)
        self.assertIn("last_calibration_n", main_src)

    def test_spec_hiddenimport(self):
        self.assertIn('"calibration"', self._read("sv_ai_v2.spec"))

    def test_contract_unchanged(self):
        self.assertEqual(config.ACTION_SIZE, 160)
        self.assertEqual(config.GLOBAL_DIM, 18)
        from bench import synthetic_db, synthetic_env
        db = synthetic_db()
        g, hand, my_b, opp_b = synthetic_env(
            db).encode_structured_state(db)
        self.assertEqual(g.shape, (18,))
        self.assertEqual(hand.shape, (9, 16))
        self.assertEqual(my_b.shape, (5, 16))
        self.assertEqual(opp_b.shape, (5, 16))


if __name__ == "__main__":
    unittest.main(verbosity=2)
