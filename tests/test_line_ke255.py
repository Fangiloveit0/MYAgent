"""線KE255：訓練表現稽核修復。

1. buffer 抽樣新近加權（recency_weights 半衰期 0.5 倍
   buffer）：最新一輪樣本佔比由均勻 1/8 提升約 21%，
   load_training_samples limit 抽樣偏重新樣本。
2. 貪婪策略啟動警告文案存在（不產生訓練樣本）。
"""
import os
import random
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2"))

import shared_model as sm  # noqa: E402


def _sample(seq=0):
    g = np.zeros(32, np.float32)
    g[0] = seq / 1000.0  # 序號編碼（target 值域 [-1,1] 不可用）
    state = (g, np.zeros((9, 24), np.float32),
             np.zeros((5, 24), np.float32),
             np.zeros((5, 24), np.float32))
    pi = np.zeros(246, np.float32)
    pi[158] = 1.0
    return (state, pi, 0.0, 158)


class RecencyWeightsTest(unittest.TestCase):
    def test_shape_and_decay(self):
        w = sm.recency_weights(32768)
        self.assertEqual(len(w), 32768)
        self.assertAlmostEqual(float(w[-1]), 1.0)
        # 半衰期 0.5*n：中點約 0.5、最舊約 0.25
        self.assertAlmostEqual(float(w[16384]), 0.5, delta=0.01)
        self.assertAlmostEqual(float(w[0]), 0.25, delta=0.01)
        self.assertTrue(bool((np.diff(w) > 0).all()))

    def test_newest_round_share(self):
        w = sm.recency_weights(32768)
        share = float(w[-4096:].sum() / w.sum())
        # 均勻為 0.125；新近加權約 0.21
        self.assertGreater(share, 0.18)
        self.assertLess(share, 0.25)

    def test_bad_inputs(self):
        self.assertEqual(len(sm.recency_weights(0)), 0)
        self.assertEqual(len(sm.recency_weights(-5)), 0)
        self.assertEqual(len(sm.recency_weights("x")), 0)
        w = sm.recency_weights(100, half_life_frac=float("nan"))
        self.assertEqual(len(w), 100)
        self.assertAlmostEqual(float(w[-1]), 1.0)


class LoadRecencyTest(unittest.TestCase):
    def test_limit_prefers_newest(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.npz")
            # target 編碼序號：0..999，最新為 999
            sm.append_training_samples(
                [_sample(i) for i in range(1000)], path=p)
            rng = random.Random(42)
            samples, info = sm.load_training_samples(
                path=p, limit=100, rng=rng)
            self.assertEqual(info["loaded"], 100)
            seqs = [float(s[0][0][0]) * 1000.0 for s in samples]
            # 均勻抽樣平均約 500；新近加權應明顯偏高
            self.assertGreater(float(np.mean(seqs)), 580.0)


class GreedyWarningTest(unittest.TestCase):
    def test_warning_text_present(self):
        src_path = os.path.join(
            os.path.dirname(__file__), "..", "sv_ai_v2",
            "control_panel.py")
        with open(src_path, encoding="utf-8") as f:
            src = f.read()
        self.assertIn("貪婪策略不產生訓練樣本", src)
        self.assertIn("模型（預設）", src)


if __name__ == "__main__":
    unittest.main()
