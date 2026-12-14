"""線H26：control_panel 沙盒頁邏輯稽核（靜態+單元，無顯示環境）。

修：速度/最終速度 NaN·Inf·損壞 prev 顯示 nan 或崩潰、啟動
nan/inf 時長與負局數靜默改 1、排行榜損壞欄位 int/len 崩潰、
表格損壞列崩潰/nan%、策略未知 data 原樣傳後端、自動刷新
NaN now 污染、模型下拉 signals 封鎖洩漏、未執行誤報停止。
"""
import os
import queue
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))

import control_panel as cp  # noqa: E402


class Edit:
    def __init__(self, text):
        self._text = text

    def text(self):
        return self._text


class Box:
    def __init__(self):
        self.msgs = []

    def append(self, msg):
        self.msgs.append(msg)

    def setPlainText(self, msg):
        self.msgs.append(msg)


class Btn:
    def __init__(self):
        self.enabled = None

    def setEnabled(self, value):
        self.enabled = value

    def setText(self, value):
        pass


class Label:
    def __init__(self):
        self.text_value = None

    def setText(self, value):
        self.text_value = value

    def setPlainText(self, value):
        self.text_value = value

    def setVisible(self, value):
        pass


class Item:
    def __init__(self, value):
        self.value = value

    def setBackground(self, *a):
        pass

    def setForeground(self, *a):
        pass

    def setFont(self, *a):
        pass


class Table:
    def __init__(self):
        self.rows = None
        self.items = {}

    def setRowCount(self, n):
        self.rows = n

    def setItem(self, i, j, item):
        self.items[(i, j)] = item.value

    def setUpdatesEnabled(self, value):
        pass


def make_panel():
    panel = cp.ControlPanel.__new__(cp.ControlPanel)
    panel.base_dir = "/tmp"
    panel._sandbox_thread = None
    panel._deck_manager = None
    panel._msg_queue = queue.Queue()
    return panel


class SpeedTest(unittest.TestCase):
    def test_nan_inf_and_bad_prev(self):
        for now in (float("nan"), float("inf"), "x"):
            text, prev = cp.sandbox_speed_text((60, 1000.0), 120, now)
            self.assertIn("異常", text)
            self.assertEqual(prev, (60, 1000.0))
        for prev in (("x", 1000.0), (60, 1000.0, 1), "bad",
                     (float("nan"), 1000.0), (-1, 1000.0)):
            text, new_prev = cp.sandbox_speed_text(prev, 120, 1010.0)
            self.assertIn("計算中", text)
            self.assertEqual(new_prev, (120, 1010.0))
        text, _ = cp.sandbox_speed_text(None, True, 1000.0)
        self.assertIn("異常", text)
        text, _ = cp.sandbox_speed_text(None, -5, 1000.0)
        self.assertIn("異常", text)
        text, prev = cp.sandbox_speed_text((60, 1000.0), 120, 1010.0)
        self.assertIn("6.00 局/秒", text)
        self.assertEqual(prev, (120, 1010.0))

    def test_final_speed_bad_values(self):
        for result in ([1], "x",
                       {"games_run": 10,
                        "elapsed_hours": float("nan")},
                       {"games_run": 10,
                        "elapsed_hours": float("inf")},
                       {"games_run": True, "elapsed_hours": 1},
                       {"games_run": -1, "elapsed_hours": 1}):
            self.assertIsNone(cp.format_sandbox_final_speed(result))
        self.assertIn("1.00 局/秒", cp.format_sandbox_final_speed(
            {"games_run": 3600, "elapsed_hours": 1.0}))


class StartParamsTest(unittest.TestCase):
    def _start(self, hours, games):
        panel = make_panel()
        panel.sandbox_hours_edit = Edit(hours)
        panel.sandbox_games_edit = Edit(games)
        panel.sandbox_agents_edit = Edit("10")
        panel.sandbox_log_box = Box()
        panel.sandbox_reset_btn = Btn()
        panel.sandbox_btn = Btn()
        panel.sandbox_one_round_btn = Btn()
        panel.sandbox_stop_btn = Btn()
        panel.sandbox_model_combo = None
        panel.sandbox_progress = None
        orig = cp.threading.Thread

        class FakeThread:
            def __init__(self, target=None, daemon=None, name=None):
                self.target = target

            def start(self):
                pass

            def is_alive(self):
                return False

        cp.threading.Thread = FakeThread
        try:
            panel._on_start_sandbox(max_rounds=1)
        finally:
            cp.threading.Thread = orig
        return panel.sandbox_log_box.msgs[-1]

    def test_invalid_hours_games_rejected_not_clamped(self):
        for hours, games in (("nan", "6"), ("inf", "6"),
                             ("8", "-5"), ("8", "0")):
            self.assertIn("參數錯誤", self._start(hours, games))
        self.assertIn("天梯沙盒啟動", self._start("8", "6"))


class RefreshAndTableTest(unittest.TestCase):
    def test_refresh_corrupt_state(self):
        orig = cp.load_sandbox_leaderboard
        orig_item = cp.QTableWidgetItem
        cp.QTableWidgetItem = Item
        cp.load_sandbox_leaderboard = lambda base_dir=None: {
            "exists": True, "rows": "abc",
            "state": {"round": "abc", "total_games": float("nan"),
                      "eliminated": 5},
            "agents_per_class": "x",
            "user_rows": [{"rank": 0, "winrate": "50%",
                           "cr": float("nan")}, "bad"]}
        try:
            panel = make_panel()
            panel.sandbox_summary_label = Label()
            panel.sandbox_table = Table()
            panel.sandbox_user_table = Table()
            panel.sandbox_user_empty = Label()
            panel.sandbox_agents_edit = None
            panel.sandbox_pie_chart = None
            panel.sandbox_pie_text_box = None
            panel.sandbox_speed_label = None
            panel._refresh_sandbox_model_combo = lambda: []
            panel.refresh_sandbox_replays = lambda: None
            panel.refresh_sandbox()
            self.assertIn("第 0 輪", panel.sandbox_summary_label.text_value)
            self.assertEqual(panel.sandbox_user_table.rows, 1)
            self.assertEqual(panel.sandbox_user_table.items[(0, 0)], "0")
            self.assertEqual(panel.sandbox_user_table.items[(0, 4)], "-")
        finally:
            cp.load_sandbox_leaderboard = orig
            cp.QTableWidgetItem = orig_item

    def test_fill_table_corrupt_rows(self):
        orig_item = cp.QTableWidgetItem
        cp.QTableWidgetItem = Item
        try:
            panel = make_panel()
            panel.sandbox_table = Table()
            panel._fill_sandbox_table([
                {"rank": 1, "cr": "abc", "winrate": "50%",
                 "wins": None, "losses": None, "draws": None,
                 "games": None},
                {"rank": 2, "cr": float("nan"),
                 "winrate": float("nan"), "wins": 1, "losses": 0,
                 "draws": 0, "games": 1},
                "bad"])
            self.assertEqual(panel.sandbox_table.rows, 2)
            self.assertEqual(panel.sandbox_table.items[(0, 4)], "-")
            self.assertEqual(panel.sandbox_table.items[(0, 6)], "n/a")
            self.assertEqual(panel.sandbox_table.items[(0, 7)], "0-0-0")
            self.assertEqual(panel.sandbox_table.items[(1, 6)], "n/a")
        finally:
            cp.QTableWidgetItem = orig_item


class MiscSandboxPageTest(unittest.TestCase):
    def test_policy_whitelist(self):
        class Combo:
            def __init__(self, data, text=""):
                self.data, self._text = data, text

            def currentData(self):
                return self.data

            def currentText(self):
                return self._text

        panel = make_panel()
        for data, text, expected in (
                ("garbage", "模型（預設）", "model"),
                (123, "", "model"),
                ("heuristic", "模型", "heuristic"),
                (None, "heuristic", "heuristic"),
                (None, "貪婪", "heuristic")):
            panel.sandbox_policy_widget = Combo(data, text)
            self.assertEqual(panel._selected_sandbox_policy(), expected)

    def test_auto_refresh_nan_now(self):
        class Alive:
            def is_alive(self):
                return True

        panel = make_panel()
        panel._sandbox_thread = Alive()
        panel._sandbox_last_auto_refresh = 100.0
        calls = []
        panel.refresh_sandbox = lambda **kw: calls.append(kw)
        self.assertFalse(panel._maybe_auto_refresh_sandbox(
            now=float("nan")))
        self.assertEqual(panel._sandbox_last_auto_refresh, 100.0)
        self.assertEqual(calls, [])
        self.assertTrue(panel._maybe_auto_refresh_sandbox(now=200.0))

    def test_model_combo_signals_unblocked_on_error(self):
        class BadCombo:
            def __init__(self):
                self.blocked = False

            def blockSignals(self, value):
                self.blocked = value

            def clear(self):
                raise RuntimeError("boom")

            def setEnabled(self, value):
                pass

        panel = make_panel()
        panel.sandbox_model_combo = BadCombo()
        with self.assertRaises(RuntimeError):
            panel._refresh_sandbox_model_combo()
        self.assertFalse(panel.sandbox_model_combo.blocked)

    def test_stop_when_idle(self):
        panel = make_panel()
        panel.sandbox_log_box = Box()
        panel.sandbox_stop_btn = Btn()
        panel._sandbox_stop = False
        panel._on_stop_sandbox()
        self.assertFalse(panel._sandbox_stop)
        self.assertIn("未執行", panel.sandbox_log_box.msgs[-1])


if __name__ == "__main__":
    unittest.main()
