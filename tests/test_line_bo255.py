"""線BO255 Alt+S bench 準備：分位/判定/輸出守衛。"""
import os
import sys
import types
import unittest

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))
for _n in ("cv2", "httpx", "imagehash",
           "rapidocr_onnxruntime", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))

from bench import bench_micro, bench_verdict, summarize_ms  # noqa: E402


class TestBo255(unittest.TestCase):
    def test_summarize_percentiles_and_samples(self):
        r = summarize_ms([1000, 10, 20, 30, 40])
        self.assertEqual((r["n"], r["median_ms"], r["mean_ms"]),
                         (5, 30, 220))
        self.assertEqual((r["p90_ms"], r["p95_ms"],
                          r["min_ms"], r["max_ms"]),
                         (1000, 1000, 10, 1000))
        self.assertEqual(r["samples_ms"], [10, 20, 30, 40, 1000])

    def test_summarize_drops_nonfinite(self):
        r = summarize_ms([float("nan"), float("inf"), -5, True, 10])
        self.assertEqual((r["n"], r["median_ms"]), (1, 10))
        self.assertEqual(summarize_ms([])["n"], 0)

    def test_verdict_targets_and_reliability(self):
        ok = bench_verdict({"n": 20, "median_ms": 499,
                            "p95_ms": 749})
        self.assertTrue(ok["ok"] and ok["p95_reliable"])
        bad = bench_verdict({"n": 5, "median_ms": 100,
                             "p95_ms": 750})
        self.assertFalse(bad["ok"] or bad["p95_reliable"])
        self.assertIsNone(bench_verdict(None))
        self.assertIsNone(bench_verdict({"n": 0}))

    def test_micro_zero_iters_clamped(self):
        self.assertEqual(bench_micro(0)["iters"], 1)

    def test_format_bench_result_new_fields(self):
        import control_panel as cp
        text = cp.format_bench_result({
            "stub": {"median_ms": 1, "mean_ms": 2, "p90_ms": 3,
                     "p95_ms": 4, "min_ms": 0.5, "max_ms": 5,
                     "n": 10, "sims": 48},
            "real": {"device": "cuda", "weights_loaded": True,
                     "median_ms": 100, "mean_ms": 110,
                     "p90_ms": 150, "p95_ms": 200,
                     "min_ms": 80, "max_ms": 210, "n": 10},
            "verdict": {"ok": True, "p95_reliable": False},
            "bench_sims": 48, "measured_ms": 200,
            "source": "bench-real", "recommended_sims": 64})
        for frag in ("mean 110ms", "p90 150ms", "max 210ms",
                     "判定：達標", "樣本<20"):
            self.assertIn(frag, text)


if __name__ == "__main__":
    unittest.main()
