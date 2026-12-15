"""線BW255：bench sims 推薦/target 判定守衛。

異常 p95（缺失/0/負/NaN/inf/bool/字串）原仍 write_allowed，
會以未量測推薦覆寫 ismcts_config；apply_bench_sims bool/inf
原寫入或崩潰。修後異常一律不寫、推薦維持現值。
"""
import json
import math
import os
import sys
import tempfile
import types
import unittest

SRC = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2"))
sys.path.insert(0, SRC)


def _stubs():
    for name in ("cv2", "httpx", "imagehash",
                 "rapidocr_onnxruntime"):
        sys.modules.setdefault(name, types.ModuleType(name))
    cv2 = sys.modules["cv2"]
    cv2.COLOR_BGR2RGB = getattr(cv2, "COLOR_BGR2RGB", 4)
    cv2.COLOR_BGR2HSV = getattr(cv2, "COLOR_BGR2HSV", 40)
    if not hasattr(cv2, "cvtColor"):
        cv2.cvtColor = lambda img, code: img
    ih = sys.modules["imagehash"]
    if not hasattr(ih, "phash"):
        class _Hash:
            def __init__(self, bits):
                self.bits = tuple(bits)

            def __sub__(self, other):
                return sum(a != b for a, b in
                           zip(self.bits, other.bits))

            def __str__(self):
                v = 0
                for b in self.bits:
                    v = (v << 1) | int(b)
                return format(v, "016x")

        ih.phash = lambda img, hash_size=8: _Hash([0] * 64)
        ih.hex_to_hash = lambda text: _Hash([0] * 64)
    # control_panel Qt stub（最小）
    class _W:
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, name):
            if name.startswith("_"):
                raise AttributeError(name)
            return lambda *a, **k: None

    class _Sig:
        def __init__(self, *a, **k):
            pass

        def connect(self, fn):
            pass

    pyqt6 = sys.modules.setdefault(
        "PyQt6", types.ModuleType("PyQt6"))
    for sub, attrs in (
            ("QtCore", ("QTimer", "QRect", "QRectF", "QObject")),
            ("QtGui", ("QFont", "QColor", "QPainter", "QPen")),
            ("QtWidgets", ("QWidget", "QTabWidget", "QVBoxLayout",
                           "QHBoxLayout", "QLabel", "QLineEdit",
                           "QTextEdit", "QPushButton",
                           "QTableWidget", "QFrame", "QHeaderView",
                           "QProgressBar", "QComboBox",
                           "QCheckBox", "QScrollArea",
                           "QFileDialog", "QTableWidgetItem",
                           "QApplication"))):
        mod = sys.modules.setdefault(
            f"PyQt6.{sub}", types.ModuleType(f"PyQt6.{sub}"))
        for a in attrs:
            if not hasattr(mod, a):
                setattr(mod, a, type(a, (_W,), {}))
        if getattr(pyqt6, sub, None) is None:
            setattr(pyqt6, sub, mod)
    core = sys.modules["PyQt6.QtCore"]
    if not hasattr(core, "Qt"):
        core.Qt = types.SimpleNamespace()
    if not hasattr(core, "pyqtSignal"):
        core.pyqtSignal = _Sig


_stubs()
import bench as bench_mod  # noqa: E402
from bench import bench_recommendation  # noqa: E402


class TestBenchRecommendationGuard(unittest.TestCase):
    def test_invalid_p95_not_writable(self):
        for real in ({}, {"p95_ms": 0}, {"p95_ms": -5},
                     {"p95_ms": float("nan")},
                     {"p95_ms": float("inf")},
                     {"p95_ms": True}, {"p95_ms": "abc"},
                     {"p95_ms": None}):
            rec = bench_recommendation(
                real, {"p95_ms": 100.0}, 20, 500)
            self.assertFalse(rec["write_allowed"], real)
            self.assertEqual(rec["measured_ms"], 0.0, real)
            self.assertEqual(rec["recommended_sims"], 20, real)

    def test_invalid_target_not_writable(self):
        for target in (0, -1, float("nan"), float("inf"),
                       True, "abc", None):
            rec = bench_recommendation(
                {"p95_ms": 100.0}, None, 20, target)
            self.assertFalse(rec["write_allowed"], target)
            self.assertEqual(rec["recommended_sims"], 20, target)

    def test_valid_real_still_writable(self):
        rec = bench_recommendation(
            {"p95_ms": 2000.0}, {"p95_ms": 50.0}, 20, 1000)
        self.assertTrue(rec["write_allowed"])
        self.assertEqual(rec["recommended_sims"], 9)

    def _mock_measure(self, real):
        orig = (bench_mod.bench_real_model, bench_mod.bench_plan,
                bench_mod.bench_micro, bench_mod.bench_train_stub)
        bench_mod.bench_real_model = lambda iters=5, sims=20: real
        bench_mod.bench_plan = lambda iters=10, sims=20: {
            "n": 1, "median_ms": 100.0, "p95_ms": 100.0,
            "min_ms": 100.0, "max_ms": 100.0, "avg_steps": 1.0,
            "sims": sims}
        bench_mod.bench_micro = lambda iters=2000: {
            "clone_us": 1.0, "legal_mask_us": 1.0,
            "encode_us": 1.0, "clone_step_us": 1.0, "iters": iters}
        bench_mod.bench_train_stub = lambda episodes=3, sims=32: {
            "episodes": episodes, "sims": sims, "avg_steps": 1.0,
            "episodes_per_sec": 1.0}
        return orig

    def _restore(self, orig):
        (bench_mod.bench_real_model, bench_mod.bench_plan,
         bench_mod.bench_micro,
         bench_mod.bench_train_stub) = orig

    def test_run_bench_invalid_real_keeps_existing_config(self):
        orig = self._mock_measure({
            "p95_ms": 0.0, "median_ms": 0.0, "n": 3,
            "device": "cpu", "weights_loaded": False,
            "avg_steps": 1.0, "sims": 20})
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "ismcts_config.json")
                with open(path, "w", encoding="utf-8") as f:
                    json.dump({"sims": 33, "target_ms": 600.0,
                               "source": "manual"}, f)
                result = bench_mod.run_bench(
                    iters=1, sims=20, write_config=True,
                    config_path=path)
                self.assertFalse(result["config_written"])
                with open(path, encoding="utf-8") as f:
                    self.assertEqual(json.load(f)["sims"], 33)
        finally:
            self._restore(orig)

    def test_run_bench_clamps_bench_sims(self):
        orig = self._mock_measure(None)
        try:
            result = bench_mod.run_bench(
                iters=1, sims=200, write_config=False)
            self.assertEqual(result["bench_sims"], 64)
            self.assertEqual(result["stub"]["sims"], 64)
        finally:
            self._restore(orig)


class TestApplyBenchSimsGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import control_panel
        cls.cp = control_panel

    def test_invalid_recommendation_not_written(self):
        for bad in (True, float("inf"), float("nan"), "abc",
                    None, 0, -3):
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "ismcts_config.json")
                result = self.cp.apply_bench_sims(
                    {"recommended_sims": bad,
                     "source": "bench-real", "measured_ms": 10.0},
                    config_path=path)
                self.assertFalse(result["ok"], bad)
                self.assertFalse(os.path.exists(path), bad)

    def test_invalid_measured_and_target_sanitized(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ismcts_config.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"sims": 48, "target_ms": True}, f)
            result = self.cp.apply_bench_sims(
                {"recommended_sims": 11, "source": "bench-real",
                 "measured_ms": float("inf")},
                config_path=path)
            self.assertTrue(result["ok"])
            self.assertIsNone(result["measured_ms"])
            with open(path, encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(saved["target_ms"], 500.0)
            self.assertNotIn("measured_ms", saved)
            self.assertTrue(math.isfinite(saved["target_ms"]))


if __name__ == "__main__":
    unittest.main()
