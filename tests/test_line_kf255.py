# -*- coding: utf-8 -*-
"""線KF255：UI文字裁切全面修（Nai截圖2針對性訓練頁）。

根因：除沙盒外頁籤無捲動區，內容高於視窗（DPI縮放下更甚）
時版面把按鈕/輸入框壓到文字行高以下，藍條無字、輸入框文字
被切；說明 QLabel 多數未開 wordWrap 溢出右側。
修：每頁包 QScrollArea、QSS 控制項 min-height=行距21
（padding另加總高>=43）、頁內 QLabel 全 wordWrap。
"""
import math, os, re, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
import control_panel as cp  # noqa: E402


def _rule(selector):
    m = re.search(re.escape(selector) + r" \{([^}]*)\}",
                  cp.LIGHT_THEME_QSS)
    assert m, selector
    return m.group(1)


class TestControlMinHeights(unittest.TestCase):
    def test_controls_fit_font_padding_border(self):
        for sel in ("QPushButton", "QLineEdit", "QComboBox",
                    "QTabBar::tab"):
            rule = _rule(sel)
            font = int(re.search(r"font-size:(\d+)px", rule).group(1))
            line = math.ceil(font * 1.4)
            min_h = int(re.search(r"min-height:(\d+)px", rule).group(1))
            pad = 2 * int(re.search(
                r"padding:(\d+)px", rule).group(1))
            border_m = re.search(r"border:(\d+)px", rule)
            border = 2 * int(border_m.group(1)) if border_m else 0
            self.assertGreaterEqual(min_h, line, sel)
            self.assertGreaterEqual(
                min_h + pad + border,
                41 if sel == "QTabBar::tab"
                else cp.CONTROL_MIN_TOTAL_HEIGHT, sel)

    def test_textedit_and_progress_not_squeezed(self):
        rule = _rule("QTextEdit")
        self.assertGreaterEqual(
            int(re.search(r"min-height:(\d+)px", rule).group(1)), 60)
        rule = _rule("QProgressBar")
        h = int(re.search(r"height:(\d+)px", rule).group(1))
        font = int(re.search(r"font-size:(\d+)px", rule).group(1))
        self.assertGreaterEqual(h, math.ceil(font * 1.4))
        self.assertGreaterEqual(cp.TABLE_ROW_HEIGHT,
                                math.ceil(15 * 1.4) + 16)


class TestTabsScrollableAndWrapped(unittest.TestCase):
    def test_every_tab_wrapped_except_sandbox(self):
        src = open(os.path.join(ROOT, "sv_ai_v2", "control_panel.py"),
                   encoding="utf-8").read()
        self.assertIn("self._wrap_tab_labels(page)", src)
        self.assertIn('if label != "6 天梯沙盒":', src)
        self.assertIn("page = self._scrollable_tab(page)", src)
        self.assertIn("scroll.setWidgetResizable(True)", src)
        self.assertIn("label.setWordWrap(True)", src)

    def test_no_empty_button_text(self):
        src = open(os.path.join(ROOT, "sv_ai_v2", "control_panel.py"),
                   encoding="utf-8").read()
        self.assertNotIn('QPushButton("")', src)
        self.assertNotIn("QPushButton()", src)
        # 針對性訓練頁關鍵按鈕文字存在
        for text in ("啟動針對性訓練", "停止針對性訓練",
                     "啟動睡眠持續訓練", "重訓全流程（setup_all）",
                     "執行校準（calibrate）"):
            self.assertIn(text, src)


if __name__ == "__main__":
    unittest.main()
