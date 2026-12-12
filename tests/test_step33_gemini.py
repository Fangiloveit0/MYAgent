"""Step33 測試：本地自查 S1-S8 修正（Gemini 429 未取得）。

S1 校準標示自我對局局數、S2 isotonic Laplace 平滑、
S3 weights sha 蒐集前計算/無 digest 不存檔、S4 crawl 回 bool
與 main exit code、S5 min_samples 下限一致、S6 None game_id
CV 分 fold、S7 無權重不套校準、S8 Platt 參數驗證夾值。
執行：python3 tests/test_step33_gemini.py（step33/ 下）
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

import calibration
from calibration import (apply_calibration, fit_calibration,
                         fit_isotonic, is_usable_calibration,
                         run_calibration)
from explain import format_win_prob

SRC_DIR = SRC


class TestS1Label(unittest.TestCase):
    def test_games_label_preferred(self):
        self.assertEqual(
            format_win_prob(62.0, calibrated=True,
                            calibration_n=1200,
                            calibration_games=60),
            "62.0%（校準·自我對局60局）")
        self.assertEqual(
            format_win_prob(62.0, calibrated=True,
                            calibration_n=1200),
            "62.0%（校準 n=1200）")


class TestS2IsotonicSmoothing(unittest.TestCase):
    def test_small_tail_block_not_one(self):
        samples = [(0.0, i % 2, i // 10) for i in range(197)]
        samples += [(0.99, 1, 99)] * 3
        bps = fit_isotonic(samples)
        self.assertLess(bps[-1][1], 0.85)  # (3+1)/(3+2)=0.8
        probs = [p for _x, p in bps]
        self.assertEqual(probs, sorted(probs))


class TestS5S6S8(unittest.TestCase):
    def test_min_samples_floor(self):
        samples = [(0.1 if i % 2 else -0.1, i % 2, i // 5)
                   for i in range(100)]
        self.assertIsNone(fit_calibration(samples, min_samples=50))

    def test_none_game_id_spread_folds(self):
        norm = calibration._normalize_samples(
            [(0.0, i % 2, None) for i in range(10)]
            + [(0.0, i % 2, 1) for i in range(10)])
        assign = calibration._fold_assignment(norm)
        self.assertGreater(len(set(assign[:10])), 1)

    def test_platt_params_clamped_in_validation(self):
        base = {"method": "platt", "n_samples": 500}
        self.assertFalse(is_usable_calibration(
            {**base, "params": {"a": 1e6, "b": 0.0}}))
        self.assertFalse(is_usable_calibration(
            {**base, "params": {"a": 1.0, "b": 99.0}}))
        self.assertTrue(is_usable_calibration(
            {**base, "params": {"a": 1.0, "b": 0.0}}))


class FakeEnv:
    def __init__(self):
        self.done = False
        self.winner = None
        self.active = 0
        self.steps = 0

    def encode_structured_state(self, db=None):
        return None

    def get_legal_mask(self):
        return [0] * 158 + [1, 0]

    def step(self, action):
        self.steps += 1
        self.active = 1 - self.active
        if self.steps >= 20:
            self.done = True
            self.winner = 0
        return True


class TestS3Digest(unittest.TestCase):
    def _run(self, tmp, weights_path):
        import numpy as np
        def evaluator(states):
            return ([np.zeros(160)], [0.2])
        return run_calibration(
            games=25, sample_every=1, seed=1,
            path=os.path.join(tmp, "calibration.json"),
            evaluator=evaluator, decks=[[1], [2]],
            env_factory=lambda d0, d1: FakeEnv(),
            weights_path=weights_path,
            print_fn=lambda *a: None)

    def test_missing_weights_file_no_unbound_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(tmp, os.path.join(tmp, "nope.pt"))
            self.assertFalse(result["ok"])
            self.assertFalse(os.path.exists(
                os.path.join(tmp, "calibration.json")))

    def test_digest_bound_from_pre_collect(self):
        with tempfile.TemporaryDirectory() as tmp:
            wpath = os.path.join(tmp, "w.pt")
            with open(wpath, "wb") as f:
                f.write(b"weights-v1")
            result = self._run(tmp, wpath)
            self.assertTrue(result["ok"], result["reason"])
            self.assertEqual(
                result["calib"]["weights_sha256"],
                calibration.weights_sha256(wpath))


class TestS4S7Static(unittest.TestCase):
    def test_crawl_bool_and_main_exit(self):
        db_src = open(os.path.join(
            SRC_DIR, "module_1_database.py"),
            encoding="utf-8").read()
        main_src = open(os.path.join(SRC_DIR, "main.py"),
                        encoding="utf-8").read()
        self.assertIn("return False", db_src)
        self.assertIn("ok = db.crawl_via_playwright", main_src)
        self.assertIn("sys.exit(0 if ok else 1)", main_src)

    def test_no_weights_no_calibration(self):
        from module_4_brain import load_brain_calibration
        self.assertIsNone(load_brain_calibration(
            weights_loaded=False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
