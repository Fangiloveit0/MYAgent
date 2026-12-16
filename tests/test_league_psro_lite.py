"""PSRO-lite league 加權（opt-in）測試：預設關行為不變。"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from league_training import LeaguePool  # noqa: E402


def _pool(weighted=False):
    pool = LeaguePool(league_size=8, current_ratio=0.0, weighted=weighted)
    for label in ("anchor", "mid", "hard"):
        assert pool.add(label, 0, {})
    return pool


class TestPsroLite(unittest.TestCase):
    def test_default_round_robin_unchanged(self):
        pool = _pool(weighted=False)
        for _ in range(9):
            pool.record_result("hard", False)
        labels = [pool.assign(ep)["label"] for ep in range(1, 7)]
        self.assertEqual(labels, ["anchor", "mid", "hard"] * 2)

    def test_weighted_prefers_hard_snapshot(self):
        pool = _pool(weighted=True)
        for _ in range(20):
            pool.record_result("anchor", True)   # 主方全勝
            pool.record_result("hard", False)    # 主方全敗
        weights = pool.meta_weights()
        self.assertGreater(weights["hard"], weights["mid"])
        self.assertGreater(weights["mid"], weights["anchor"])
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=9)
        labels = [pool.assign(ep)["label"] for ep in range(1, 301)]
        self.assertGreater(labels.count("hard"), labels.count("mid"))
        self.assertGreater(labels.count("mid"), labels.count("anchor"))
        self.assertGreater(labels.count("anchor"), 0)  # 保底不遺忘

    def test_no_records_near_uniform(self):
        pool = _pool(weighted=True)
        weights = pool.meta_weights()
        for value in weights.values():
            self.assertAlmostEqual(value, 1.0 / 3.0, places=9)

    def test_record_unknown_label_and_summary(self):
        pool = _pool(weighted=True)
        self.assertFalse(pool.record_result("nope", True))
        self.assertTrue(pool.record_result("mid", None))
        summary = pool.summary()
        self.assertTrue(summary["weighted"])
        mid = [s for s in summary["snapshots"] if s["label"] == "mid"][0]
        self.assertEqual(mid["draws"], 1)
        self.assertIn("mid", summary["meta_weights"])




class TestWave1Wiring(unittest.TestCase):
    """Step321 接線鎖定：訓練/沙盒啟用、live 不變。"""

    def _src(self, name):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", name)
        with open(path, encoding="utf-8") as fh:
            return fh.read()

    def test_training_and_sandbox_wired(self):
        brain = self._src("module_4_brain.py")
        self.assertIn("weighted=True", brain)
        self.assertIn("record_result(", brain)
        self.assertIn("gumbel_target=True", brain)
        self.assertIn("gumbel_target=True",
                      self._src("parallel_training.py"))
        az = self._src("alphazero_search.py")
        self.assertIn("gumbel_improved_policy(", az)
        self.assertNotIn("from module_4_brain import", az)

if __name__ == "__main__":
    unittest.main()
