import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2"))
from shared_model import (  # noqa: E402
    format_search_distill_monitor,
    record_search_distill_failure, search_distill_rates)


class TestWeakSearchRates(unittest.TestCase):
    def test_weak_tripled_budget_neutral(self):
        weak, strong = search_distill_rates(0.02, 0.2)
        self.assertAlmostEqual(weak, 0.06)
        self.assertAlmostEqual(strong, 0.01)
        self.assertAlmostEqual(0.2 * weak + 0.8 * strong, 0.02)

    def test_budget_neutral_across_shares(self):
        for w in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
            weak, strong = search_distill_rates(0.02, w)
            avg = w * weak + (1 - w) * strong
            self.assertLessEqual(avg, 0.02 * 1.03, w)
            self.assertGreaterEqual(weak, strong, w)
            self.assertGreaterEqual(strong, 0.005 - 1e-9, w)

    def test_weak_share_cap(self):
        weak, strong = search_distill_rates(0.02, 0.5)
        self.assertAlmostEqual(weak, 0.034)
        self.assertAlmostEqual(0.5 * weak + 0.5 * strong, 0.02)

    def test_edges(self):
        self.assertEqual(search_distill_rates(0.0, 0.2), (0.0, 0.0))
        self.assertEqual(search_distill_rates(None, 0.2), (0.0, 0.0))
        self.assertEqual(search_distill_rates(0.02, 1.0), (0.02, 0.0))
        weak, strong = search_distill_rates(0.02, 0.0)
        self.assertAlmostEqual(strong, 0.02)
        weak, strong = search_distill_rates(0.02, float("nan"))
        self.assertTrue(math.isfinite(weak + strong))


class TestMonitorFormat(unittest.TestCase):
    def test_first_block_low_weak_share_visible(self):
        # 2026-12-17 實機第一 block：弱6/強106，弱佔比低
        # 是 CR 排序假象，log 必須印出佔比與 rates 供判讀
        s = format_search_distill_monitor({
            "search_distill_applied": 112,
            "search_distill_queries": 112,
            "search_distill_changed": 21,
            "search_distill_weak_applied": 6,
            "search_distill_weak_queries": 6,
            "search_distill_strong_applied": 106,
            "search_distill_strong_queries": 106,
            "search_distill_ms": 35528.7,
            "search_distill_weak_share_est": 0.018,
            "search_distill_weak_rate": 0.06,
            "search_distill_strong_rate": 0.0193,
            "search_distill_by_slug": {
                "spellboost_runecraft": 4,
                "amulet_havencraft": 2,
                "face_dragon": 30}})
        self.assertIn("弱6/6強106/106", s)
        self.assertIn("本批弱佔比=0.018", s)
        self.assertIn("弱率=0.06", s)
        self.assertIn("face_dragon:30", s)

    def test_failure_and_empty_visible(self):
        # 2026-12-17 誤讀事件：queries-applied 差須可歸因，
        # 失敗數/例外類型/空分布必印 log
        s = format_search_distill_monitor({
            "search_distill_applied": 96,
            "search_distill_queries": 159,
            "search_distill_changed": 15,
            "search_distill_weak_applied": 69,
            "search_distill_weak_queries": 132,
            "search_distill_strong_applied": 27,
            "search_distill_strong_queries": 27,
            "search_distill_ms": 29205.5,
            "search_distill_failed": 60,
            "search_distill_failed_by_type": {
                "ValueError": 60},
            "search_distill_empty_pi": 3})
        self.assertIn("失敗60(ValueError:60)空分布3", s)

    def test_record_failure_by_type(self):
        m = {}
        record_search_distill_failure(m, ValueError("x"))
        record_search_distill_failure(m, ValueError("y"))
        record_search_distill_failure(m, KeyError("z"))
        self.assertEqual(m["search_distill_failed"], 3)
        self.assertEqual(
            m["search_distill_failed_by_type"],
            {"ValueError": 2, "KeyError": 1})

    def test_bad_metrics_no_crash(self):
        self.assertIn("標籤前4=無",
                      format_search_distill_monitor(None))
        self.assertIn("標籤前4=無",
                      format_search_distill_monitor(
                          {"search_distill_by_slug": "bad"}))


if __name__ == "__main__":
    unittest.main()
