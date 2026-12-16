"""線MG255：第6頁（天梯沙盒）水平溢出裁切。

Nai 2026-12-16 截圖：視窗右緣完整，但第6頁內容右側被裁
（②訓練模型 hint 截斷、③停止按鈕只露一角、⑤檢視下拉
截斷、重新整理按鈕出畫面）。根因：QScrollArea
widgetResizable 只縮到 max(viewport, 內容 minimumSizeHint)，
水平捲軸 AlwaysOff 下任一列 minimum 寬超過 viewport 就
整頁撐寬裁切。主因列：⑥回放控制 12 控件一列、①6 組
label+輸入一列、下拉 minimum 隨最長項目膨脹、hint 與
下拉同列搶寬、排行榜欄寬總和 1020。

修法：寬列拆兩列、hint 移整行折行、下拉 cap minimum
（AdjustToMinimumContentsLengthWithIcon）、輸入 minimum
封頂、AI構築欄 Stretch。本測試靜態守門（無 Qt 環境亦可
跑）：AST 數每列控件數、寬度預算估計、cap helper 行為。
Qt 實機渲染仍待 Nai 本機確認。
"""
import ast
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.dirname(__file__))
import control_panel as cp  # noqa: E402

SRC = open(os.path.join(ROOT, "sv_ai_v2", "control_panel.py"),
           encoding="utf-8").read()


def _sandbox_tab_rows():
    """AST 掃 _build_sandbox_tab：{列變數: {控件 arg 原文}}。"""
    tree = ast.parse(SRC)
    func = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and \
                node.name == "_build_sandbox_tab":
            func = node
            break
    assert func is not None
    rows = {}
    for node in ast.walk(func):
        if isinstance(node, ast.Assign) and \
                isinstance(node.value, ast.Call) and \
                getattr(node.value.func, "id", None) == \
                "QHBoxLayout":
            for target in node.targets:
                if isinstance(target, ast.Name):
                    rows[target.id] = set()
    for node in ast.walk(func):
        if isinstance(node, ast.Call) and \
                isinstance(node.func, ast.Attribute) and \
                node.func.attr == "addWidget" and \
                isinstance(node.func.value, ast.Name) and \
                node.func.value.id in rows and node.args:
            # try/except 備援（stretch/combo 退 edit）重複
            # addWidget 同控件，以 self.attr 去重計數
            arg = ast.unparse(node.args[0])
            for sub in ast.walk(node.args[0]):
                if isinstance(sub, ast.Attribute) and \
                        isinstance(sub.value, ast.Name) and \
                        sub.value.id == "self" and \
                        sub.attr.startswith("sandbox_"):
                    arg = "self." + sub.attr
                    break
            rows[node.func.value.id].add(arg)
    return rows


class TestLineMG255(unittest.TestCase):
    def test_budget_fits_min_window(self):
        # 最小視窗960-外邊距36-分頁框14-捲軸12-內容邊距32=866
        inner = cp.WINDOW_MIN_SIZE[0] - 36 - 14 - 12 - 32
        self.assertEqual(inner, 866)
        self.assertLessEqual(cp.SANDBOX_ROW_MIN_WIDTH_BUDGET,
                             inner)
        # 預設視窗 viewport 約1118，預算更須在其下
        self.assertLess(cp.SANDBOX_ROW_MIN_WIDTH_BUDGET,
                        cp.WINDOW_SIZE[0] - 36 - 14 - 12)

    def test_no_row_too_many_widgets(self):
        rows = _sandbox_tab_rows()
        # 拆列後每列控件數上限（filter 列 8 為最多）
        for name, widgets in rows.items():
            self.assertLessEqual(
                len(widgets), 8,
                f"{name} 有 {len(widgets)} 個控件，"
                "minimum 寬恐撐寬整頁")
        # 主因列已拆：回放導航/跳步播放各 6、①各 6
        self.assertEqual(len(rows["step_row"]), 6)
        self.assertEqual(len(rows["step_row2"]), 6)
        self.assertEqual(len(rows["control_row"]), 6)
        self.assertEqual(len(rows["control_row2"]), 6)

    def test_row_min_width_estimates_within_budget(self):
        # 估計基準：15px 字 CJK 約15px/字、按鈕 padding
        # 22*2、hint 14px；spacing 8、內容邊距32（header
        # 列再加12*2）。估計非實測，守門防再加寬列。
        estimates = {
            # 回到開局/上一步/下一步/跳到結局/快退/快進
            "step_row": [104, 89, 89, 104, 110, 110],
            # 跳步輸入72/跳至該步/播放104/倍速/彈窗/位置118
            "step_row2": [72, 104, 104, 90, 104, 118],
            # ①前3組 label+輸入(min72)
            "control_row": [70, 72, 84, 72, 105, 72],
            # ①後3組
            "control_row2": [112, 72, 56, 72, 56, 72],
            # 篩選 label/下拉cap/4輸入min64/2按鈕
            "filter_row": [28, 110, 64, 64, 64, 64, 104, 104],
            # 排行榜固定欄680+構築Stretch下限50+列標頭45
            "sandbox_table": [680, 50, 45],
        }
        for name, widths in estimates.items():
            margins = 56 if name.startswith("control") else 32
            total = sum(widths) + 8 * (len(widths) - 1) + margins
            self.assertLessEqual(
                total, cp.SANDBOX_ROW_MIN_WIDTH_BUDGET,
                f"{name} minimum 估計 {total} 超預算")

    def test_cap_combo_min_width_behavior(self):
        class FakePolicy:
            AdjustToMinimumContentsLengthWithIcon = "capped"

        class FakeCombo:
            SizeAdjustPolicy = FakePolicy

            def __init__(self):
                self.calls = []

            def setSizeAdjustPolicy(self, policy):
                self.calls.append(("policy", policy))

            def setMinimumContentsLength(self, n):
                self.calls.append(("min_chars", n))

            def setMinimumWidth(self, w):
                self.calls.append(("min_width", w))

        combo = FakeCombo()
        out = cp.ControlPanel._cap_combo_min_width(combo, 24)
        self.assertIs(out, combo)
        self.assertIn(("policy", "capped"), combo.calls)
        self.assertIn(("min_chars", 24), combo.calls)
        self.assertIn(("min_width", 0), combo.calls)
        self.assertIsNone(
            cp.ControlPanel._cap_combo_min_width(None))

    def test_caps_applied_and_hints_own_line(self):
        for attr in ("sandbox_workers_widget",
                     "sandbox_policy_widget",
                     "sandbox_mode_widget",
                     "sandbox_copies_widget",
                     "sandbox_model_combo",
                     "sandbox_leaderboard_view_widget",
                     "sandbox_deck_selector",
                     "sandbox_replay_selector",
                     "sandbox_replay_filter_outcome",
                     "sandbox_replay_speed_combo"):
            self.assertTrue(attr in SRC, attr)
        self.assertGreaterEqual(
            SRC.count("_cap_combo_min_width("), 10)
        self.assertGreaterEqual(
            SRC.count("_cap_edit_min_width("), 6)
        # hint 不再與下拉同列，移整行折行完整可讀
        self.assertFalse(
            "sandbox_model_row.addWidget("
            "self.sandbox_model_hint)" in SRC)
        self.assertTrue(
            "header_layout.addWidget(self.sandbox_model_hint)"
            in SRC)
        self.assertFalse(
            "copies_row.addWidget(copies_hint)" in SRC)
        self.assertTrue(
            "header_layout.addWidget(copies_hint)" in SRC)

    def test_table_stretch_and_scroll_retained(self):
        # AI構築欄 Stretch 跟 viewport，表格 min 寬不反推
        self.assertTrue(
            "QHeaderView.ResizeMode.Stretch" in SRC)
        self.assertTrue(
            "self.sandbox_table.setMinimumWidth(0)" in SRC)
        # 整頁單一捲動保留：widgetResizable+H關+V需要時
        for text in ("sandboxPageScroll",
                     "setWidgetResizable(True)",
                     "ScrollBarAlwaysOff",
                     "ScrollBarAsNeeded"):
            self.assertTrue(text in SRC, text)
        # 沙盒 builder 內不得有 >200 的固定 minimum 寬
        start = SRC.index("def _build_sandbox_tab")
        end = SRC.index("def _sandbox_replay_selector_widget")
        segment = SRC[start:end]
        import re
        for value in re.findall(
                r"setMinimumWidth\((\d+)\)", segment):
            self.assertLessEqual(int(value), 200)


if __name__ == "__main__":
    unittest.main()
