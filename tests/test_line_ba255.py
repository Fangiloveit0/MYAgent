"""線BA255：回放彈窗 DPI/解析度尺寸夾限與標籤最小高。

實機驗證準備（純函式，不需 PyQt6）：以邏輯像素模擬
1920x1080@100/125/150/200%、1366x768、2560x1440@150%、
3840x2160@200% 的可用區，確認還原/預設尺寸不出界；
標籤最小高依行距（DPI/字型行高）而非固定 px。
執行：python3 -m unittest tests.test_line_ba255
"""
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

import control_panel as cp  # noqa: E402


def logical(phys_w, phys_h, scale):
    return (int(phys_w / scale), int(phys_h / scale))


class TestClampAvailable(unittest.TestCase):
    def test_legacy_behavior_without_available(self):
        self.assertEqual(cp.clamp_replay_dialog_size(100, 100),
                         (640, 480))
        self.assertEqual(cp.clamp_replay_dialog_size(1200, 800),
                         (1200, 800))
        self.assertEqual(cp.clamp_replay_dialog_size("x", None),
                         (960, 640))
        self.assertEqual(
            cp.clamp_replay_dialog_size(1200, 800, available=None),
            (1200, 800))
        self.assertEqual(
            cp.clamp_replay_dialog_size(1200, 800,
                                        available=("x", None)),
            (1200, 800))

    def test_dpi_matrix_default_and_restored_fit(self):
        cases = [
            logical(1920, 1080, 1.0), logical(1920, 1080, 1.25),
            logical(1920, 1080, 1.5), logical(1920, 1080, 2.0),
            logical(1366, 768, 1.0), logical(2560, 1440, 1.5),
            logical(3840, 2160, 2.0),
        ]
        for avail in cases:
            for want in (cp.REPLAY_DIALOG_DEFAULT_SIZE,
                         (1600, 1000), (640, 480)):
                w, h = cp.clamp_replay_dialog_size(
                    want[0], want[1], available=avail)
                self.assertLessEqual(w, avail[0], (want, avail))
                self.assertLessEqual(h, avail[1], (want, avail))

    def test_available_smaller_than_min_wins(self):
        # 極小可用區：不硬撐 640x480 出界，捲動區承載溢出
        self.assertEqual(
            cp.clamp_replay_dialog_size(960, 640,
                                        available=(800, 400)),
            (800, 400))
        self.assertEqual(
            cp.clamp_replay_dialog_size(100, 100,
                                        available=(500, 900)),
            (500, 480))

    def test_invalid_restored_still_clamped_to_available(self):
        self.assertEqual(
            cp.clamp_replay_dialog_size("x", None,
                                        available=(900, 540)),
            (900, 540))


class TestLabelMinHeight(unittest.TestCase):
    def test_two_line_card_scales_with_line_spacing(self):
        text = "亡命者的槍擊\n⚔4 ♥4 超進化"
        # 行距 21（約 15px 字）與 30（高 DPI/大行高字型）
        self.assertEqual(
            cp.replay_label_min_height(text, 21, "followerCard"),
            2 * 21 + 16)
        self.assertEqual(
            cp.replay_label_min_height(text, 30, "followerCard"),
            2 * 30 + 16)

    def test_padding_by_object_name(self):
        self.assertEqual(
            cp.replay_label_min_height("主戰者", 24, "leaderBar"),
            24 + 20)
        self.assertEqual(
            cp.replay_label_min_height("3費 法術\n法術", 18,
                                       "handCard"), 2 * 18 + 16)
        self.assertEqual(
            cp.replay_label_min_height("・", 18, "emptySlot"),
            18 + 16)
        self.assertEqual(
            cp.replay_label_min_height("標題", 24, "boardTitle"),
            24)

    def test_invalid_spacing_disables_floor(self):
        for bad in (0, -5, None, "x"):
            self.assertEqual(
                cp.replay_label_min_height("卡\n體質", bad,
                                           "followerCard"), 0)

    def test_wiring(self):
        src = open(os.path.join(SRC, "control_panel.py"),
                   encoding="utf-8").read()
        for key in ("_available_size", "availableGeometry",
                    "replay_label_min_height",
                    "label.fontMetrics().lineSpacing()",
                    "label.setMinimumHeight(_min_h)"):
            self.assertIn(key, src)


if __name__ == "__main__":
    unittest.main()
