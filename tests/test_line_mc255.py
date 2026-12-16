"""線MC255：第6頁整頁捲動。

Nai截圖分區後問為何不改整個畫面一起往下滑動：原①~④
控制列固定在捲動區外、排行榜以下才捲，滑鼠停在表格/
回放框上滾輪又被內層吃掉。改單一 QScrollArea 整頁捲、
內層滾輪轉交整頁、排行榜依列數適高封頂。
"""
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.dirname(__file__))
import control_panel as cp  # noqa: E402

SRC = open(os.path.join(ROOT, "sv_ai_v2", "control_panel.py"),
           encoding="utf-8").read()


class TestLineMC255(unittest.TestCase):
    def test_table_height_fits_aggregate_caps_detail(self):
        # 彙總14套全顯示不需內捲
        h14 = cp.sandbox_table_height(
            14, cp.SANDBOX_TABLE_MAX_VISIBLE_ROWS)
        self.assertEqual(
            h14, cp.SANDBOX_TABLE_HEADER_HEIGHT
            + 14 * cp.TABLE_ROW_HEIGHT)
        # 明細350列封頂15列，頁面不無限長
        h350 = cp.sandbox_table_height(
            350, cp.SANDBOX_TABLE_MAX_VISIBLE_ROWS)
        self.assertEqual(
            h350, cp.SANDBOX_TABLE_HEADER_HEIGHT
            + cp.SANDBOX_TABLE_MAX_VISIBLE_ROWS
            * cp.TABLE_ROW_HEIGHT)
        self.assertGreater(h350, h14)
        # 空表維持最小高；壞輸入不崩
        self.assertEqual(
            cp.sandbox_table_height(0, 15),
            cp.SANDBOX_TABLE_MIN_HEIGHT)
        self.assertEqual(
            cp.sandbox_table_height(None, 15),
            cp.SANDBOX_TABLE_MIN_HEIGHT)
        self.assertEqual(
            cp.sandbox_table_height(
                3, cp.SANDBOX_USER_TABLE_MAX_VISIBLE_ROWS,
                cp.SANDBOX_USER_TABLE_MIN_HEIGHT),
            cp.SANDBOX_TABLE_HEADER_HEIGHT
            + 3 * cp.TABLE_ROW_HEIGHT)

    def test_wheel_delta_direction(self):
        # 滾輪往下（angle負）整頁往下捲（位移正）
        self.assertEqual(cp.wheel_scroll_delta(-120), 60)
        self.assertEqual(cp.wheel_scroll_delta(120), -60)
        self.assertEqual(cp.wheel_scroll_delta(0), 0)
        # 觸控板 pixelDelta 優先
        self.assertEqual(cp.wheel_scroll_delta(120, -30), 30)
        self.assertEqual(cp.wheel_scroll_delta(None, None), 0)

    def test_single_page_scroll_structure(self):
        # ①~④ header 進整頁 layout，不再固定在捲動區外
        self.assertIn("layout.addWidget(header)", SRC)
        self.assertNotIn("tab_layout.addWidget(header)", SRC)
        self.assertNotIn("固定控制列", SRC)
        # 單一捲動區：橫向關閉、縱向需要時、寬跟視窗
        for text in ("sandboxPageScroll", "setWidgetResizable(True)",
                     "ScrollBarAlwaysOff", "ScrollBarAsNeeded",
                     "_PageWheelFilter",
                     "_install_page_wheel_forward",
                     "content.findChildren(cls)",
                     "_fit_sandbox_table_height"):
            self.assertIn(text, SRC)
        # 沙盒頁不被外層再包一層（雙層捲動）
        self.assertIn('if label != "6 天梯沙盒":', SRC)

    def test_fit_table_height_applies(self):
        # Qt stub 建面板既有破損（model combo signal，
        # 與本線無關），改直接驗適高套用邏輯
        class FakeTable:
            def __init__(self):
                self.min_height = self.max_height = None
                self.fixed_height = None
            def setMinimumHeight(self, h):
                self.min_height = h
            def setMaximumHeight(self, h):
                self.max_height = h
            def setFixedHeight(self, h):
                self.fixed_height = h
        table = FakeTable()
        h = cp.ControlPanel._fit_sandbox_table_height(
            table, 14, cp.SANDBOX_TABLE_MAX_VISIBLE_ROWS,
            cp.SANDBOX_TABLE_MIN_HEIGHT)
        self.assertEqual(h, 634)
        self.assertEqual(table.max_height, 634)
        self.assertEqual(table.fixed_height, 634)
        self.assertEqual(table.min_height,
                         cp.SANDBOX_TABLE_MIN_HEIGHT)
        h = cp.ControlPanel._fit_sandbox_table_height(
            table, 350, cp.SANDBOX_TABLE_MAX_VISIBLE_ROWS,
            cp.SANDBOX_TABLE_MIN_HEIGHT)
        self.assertEqual(h, 676)


if __name__ == "__main__":
    unittest.main()
