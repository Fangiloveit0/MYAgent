"""Step 10 測試：手牌格位間距定版（6/9 張實測內插、橫幅右界）。

執行：python3 tests/test_step10.py（在 step10/ 目錄下）
"""
import os
import sys
import unittest

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))

from config import hand_banner_x2, hand_slot_boxes, hand_spacing  # noqa: E402

# 實測費用圓圈中心（綠色連通域，1920x1080）
ORB_6 = [471, 655, 839, 1024, 1210, 1397]
ORB_9 = [415, 543, 672, 801, 931, 1062, 1194, 1326, 1459]
CARD_OFFSET = 77  # 卡片中心 = 圓圈中心 + 77


def centers(count):
    return [(b[0] + b[2]) / 2 * 1920 for b in hand_slot_boxes(count)]


class TestHandSpacing(unittest.TestCase):
    def test_six_cards_unchanged(self):
        self.assertEqual(hand_spacing(6), 185.0)
        for got, orb in zip(centers(6), ORB_6):
            self.assertAlmostEqual(got, orb + CARD_OFFSET, delta=8)

    def test_nine_cards_match_measured(self):
        self.assertAlmostEqual(hand_spacing(9), 130.6, delta=0.1)
        for got, orb in zip(centers(9), ORB_9):
            self.assertAlmostEqual(got, orb + CARD_OFFSET, delta=8)

    def test_seven_eight_interpolated(self):
        self.assertAlmostEqual(hand_spacing(7), 166.9, delta=0.1)
        self.assertAlmostEqual(hand_spacing(8), 148.7, delta=0.1)
        spacings = [hand_spacing(n) for n in range(4, 10)]
        self.assertEqual(spacings, sorted(spacings, reverse=True))

    def test_few_cards_capped(self):
        for n in range(1, 6):
            self.assertEqual(hand_spacing(n), 200.0)
            self.assertEqual(len(hand_slot_boxes(n)), n)


class TestBannerX2(unittest.TestCase):
    def test_banner_avoids_neighbor_orb(self):
        # 鄰卡圓圈左緣在框內 spacing-4 px，右界不得超過
        for n in range(4, 10):
            self.assertLessEqual(hand_banner_x2(n) * 190,
                                 hand_spacing(n) - 4 + 0.01)

    def test_banner_values(self):
        self.assertAlmostEqual(hand_banner_x2(9), 0.666, delta=0.01)
        self.assertAlmostEqual(hand_banner_x2(6), 0.953, delta=0.01)
        self.assertEqual(hand_banner_x2(4), 0.99)


if __name__ == "__main__":
    unittest.main(verbosity=2)
