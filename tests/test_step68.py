"""Step68：沙盒又停修正（Qt clicked bool 誤傳 max_rounds）。"""
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import ladder_sandbox as ls  # noqa: E402
from test_step59 import make_db_and_pool, strong_play  # noqa: E402


class TestClickedBoolBug(unittest.TestCase):
    def test_max_rounds_false_runs_until_user_stop(self):
        # 根因：sandbox_btn.clicked 直接連 _on_start_sandbox，
        # Qt clicked(False) -> max_rounds=False ->
        # max(1, int(False)) == 1，睡眠運行只跑一輪就停。
        db, pool = make_db_and_pool()
        rounds_seen = {"n": 0}

        def log(msg):
            if "推演中" in msg:
                rounds_seen["n"] += 1

        with tempfile.TemporaryDirectory() as tmp:
            result = ls.run_sandbox(
                db=db, meta_pool=pool, hours=8, max_rounds=False,
                games_per_agent=2, base_dir=tmp, seed=1,
                play_fn=strong_play, log_callback=log,
                should_stop=lambda: rounds_seen["n"] >= 4)
        self.assertGreaterEqual(result["rounds_run"], 3)
        self.assertIn("使用者停止", result["stop_reason"])

    def test_ui_wiring_and_stop_reason_persistent(self):
        with open(os.path.join(SRC, "control_panel.py"),
                  encoding="utf-8") as f:
            src = f.read()
        self.assertIn(
            "lambda checked=False: self._on_start_sandbox"
            "(max_rounds=None)", src)
        self.assertNotIn(
            "sandbox_btn.clicked.connect(self._on_start_sandbox)",
            src)
        self.assertIn("isinstance(max_rounds, bool)", src)
        # 停止原因專用 label，且在 refresh_sandbox 後才寫入
        self.assertIn("sandbox_stop_label", src)
        done = src[src.index('elif kind == "sandbox_done":'):]
        self.assertLess(done.index("self.refresh_sandbox()"),
                        done.index("stop_label.setText"))


if __name__ == "__main__":
    unittest.main()
