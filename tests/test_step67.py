"""Step67：沙盒自動停止修正（錯誤重試不停止/停止原因顯示）。"""
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import ladder_sandbox as ls  # noqa: E402
from test_step59 import make_db_and_pool, strong_play  # noqa: E402


class TestSandboxRetry(unittest.TestCase):
    def test_round_exception_retries_until_success(self):
        db, pool = make_db_and_pool()
        calls = {"n": 0}
        logs = []

        def flaky(a, b, first, seed):
            calls["n"] += 1
            if calls["n"] <= 3:
                raise RuntimeError("boom")
            return strong_play(a, b, first, seed)

        with tempfile.TemporaryDirectory() as tmp:
            result = ls.run_sandbox(
                db=db, meta_pool=pool, hours=None, max_rounds=1,
                games_per_agent=2, base_dir=tmp, seed=1,
                play_fn=flaky, sleeper=lambda s: None,
                log_callback=logs.append)
        self.assertTrue(result["ok"])
        self.assertEqual(result["rounds_run"], 1)
        self.assertGreaterEqual(result["errors_recovered"], 1)
        self.assertIn("最大輪數", result["stop_reason"])
        # 失敗半輪還原：局數不重複計算（70名*2/2=70局）
        self.assertEqual(result["games_run"], 70)
        self.assertTrue(any("自動重試" in m for m in logs))
        self.assertIn("自動重試恢復", ls.format_sandbox_summary(result))

    def test_persistent_error_stops_at_deadline_not_immediately(self):
        db, pool = make_db_and_pool()
        now = {"t": 0.0}

        def always_fail(a, b, first, seed):
            raise ValueError("always")

        with tempfile.TemporaryDirectory() as tmp:
            result = ls.run_sandbox(
                db=db, meta_pool=pool, hours=0.01,  # 36 秒
                games_per_agent=2, base_dir=tmp, seed=1,
                play_fn=always_fail, clock=lambda: now["t"],
                sleeper=lambda s: now.__setitem__("t", now["t"] + s))
        self.assertIn("時長上限", result["stop_reason"])
        self.assertGreater(result["errors_recovered"], 1)

    def test_ui_thread_exception_reported(self):
        with open(os.path.join(SRC, "control_panel.py"),
                  encoding="utf-8") as f:
            src = f.read()
        self.assertIn("未預期錯誤停止", src)
        self.assertIn("沙盒已停止：", src)


if __name__ == "__main__":
    unittest.main()
