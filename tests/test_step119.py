"""Step119：回放自動播放倍速 + 額外彈窗大視窗。

待本機驗證（本環境未跑 repo tests）：預期 8 項全過。
執行：python tests/test_step119.py
"""
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

import sandbox_replay as sr  # noqa: E402


def _src(name):
    with open(os.path.join(SRC, name), encoding="utf-8") as f:
        return f.read()


class TestReplaySpeed(unittest.TestCase):
    def test_speeds_fixed_set(self):
        self.assertEqual(sr.REPLAY_SPEEDS, (0.5, 1.0, 1.5, 2.0, 4.0))

    def test_normalize_fallback(self):
        self.assertEqual(sr.normalize_replay_speed(2), 2.0)
        self.assertEqual(sr.normalize_replay_speed(3), 1.0)
        self.assertEqual(sr.normalize_replay_speed("x"), 1.0)
        self.assertEqual(sr.normalize_replay_speed(None), 1.0)

    def test_autoplay_interval_scales(self):
        self.assertEqual(sr.autoplay_interval_ms(1.0), 1100)
        self.assertEqual(sr.autoplay_interval_ms(0.5), 2200)
        self.assertEqual(sr.autoplay_interval_ms(2.0), 550)
        self.assertEqual(sr.autoplay_interval_ms(4.0), 275)
        self.assertLess(sr.autoplay_interval_ms(4.0),
                        sr.autoplay_interval_ms(0.5))

    def test_animation_ms_scales_and_zero(self):
        self.assertEqual(sr.scaled_animation_ms(450, 1.0), 450)
        self.assertEqual(sr.scaled_animation_ms(450, 2.0), 225)
        self.assertEqual(sr.scaled_animation_ms(0, 4.0), 0)
        self.assertEqual(sr.scaled_animation_ms(None, 4.0), 0)


class TestReplayPopupWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cp = _src("control_panel.py")

    def test_dialog_class_and_size(self):
        self.assertIn("class ReplayPlayerDialog", self.cp)
        self.assertIn("QDialog if QDialog is not None", self.cp)
        self.assertIn("REPLAY_DIALOG_DEFAULT_SIZE = (960, 640)", self.cp)
        self.assertIn("REPLAY_DIALOG_MIN_SIZE = (640, 480)", self.cp)

    def test_dialog_controls(self):
        for token in ("上一步", "下一步", "▶ 播放", "⏸ 暫停",
                      "progress_slider", "position_label",
                      "message_box", "board_layout"):
            self.assertIn(token, self.cp)

    def test_close_stops_timer_and_syncs(self):
        self.assertIn("def closeEvent", self.cp)
        seg = self.cp[self.cp.index("def closeEvent"):]
        seg = seg[:seg.index("class ControlPanel")]
        self.assertIn("self.stop()", seg)
        self.assertIn("_sandbox_replay_index = self.index", seg)
        self.assertIn("_replay_popup = None", seg)

    def test_inline_speed_and_popup_button(self):
        self.assertIn("sandbox_replay_speed_combo", self.cp)
        self.assertIn("sandbox_replay_popup_btn", self.cp)
        self.assertIn("彈窗播放", self.cp)
        self.assertIn("autoplay_interval_ms(", self.cp)
        self.assertIn("scaled_animation_ms(", self.cp)
        # 彈窗共用戰場繪製（layout 參數），不複製一份版面
        self.assertIn("layout=self.board_layout", self.cp)


if __name__ == "__main__":
    unittest.main()
