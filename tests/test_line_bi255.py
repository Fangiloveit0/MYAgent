"""線BI255：回放控制列/快捷鍵/固定版面互動。

純函式（sandbox_replay）+ control_panel 接線來源斷言
（本環境無 PyQt6，同 test_step119 寫法）。
執行：python3 -m unittest tests.test_line_bi255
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


class TestShortcutMapping(unittest.TestCase):
    def test_keys_map_to_actions(self):
        self.assertEqual(sr.replay_shortcut_action("left"), "prev")
        self.assertEqual(sr.replay_shortcut_action("Right"), "next")
        self.assertEqual(sr.replay_shortcut_action("space"), "toggle")
        self.assertEqual(sr.replay_shortcut_action("home"), "start")
        self.assertEqual(sr.replay_shortcut_action("end"), "end")
        self.assertEqual(
            sr.replay_shortcut_action("pageup"), "rewind10")
        self.assertEqual(
            sr.replay_shortcut_action("pagedown"), "ffwd10")
        self.assertEqual(sr.replay_shortcut_action("plus"), "speed_up")
        self.assertEqual(
            sr.replay_shortcut_action("equal"), "speed_up")
        self.assertEqual(
            sr.replay_shortcut_action("minus"), "speed_down")

    def test_unknown_key_none(self):
        self.assertIsNone(sr.replay_shortcut_action("x"))
        self.assertIsNone(sr.replay_shortcut_action(""))
        self.assertIsNone(sr.replay_shortcut_action(None))

    def test_focus_blocked_not_hijacked(self):
        # 文字編輯/倍速下拉/進度滑桿聚焦時歸原生行為
        for kind in ("text", "combo", "slider"):
            self.assertIsNone(
                sr.replay_shortcut_action("left", kind), kind)
            self.assertIsNone(
                sr.replay_shortcut_action("space", kind), kind)
        self.assertEqual(
            sr.replay_shortcut_action("left", "button"), "prev")
        self.assertEqual(sr.replay_shortcut_action("left", None),
                         "prev")


class TestSpeedStep(unittest.TestCase):
    def test_step_up_down(self):
        self.assertEqual(sr.next_replay_speed(1.0, 1), 1.5)
        self.assertEqual(sr.next_replay_speed(1.0, -1), 0.5)
        self.assertEqual(sr.next_replay_speed(2.0, 1), 4.0)

    def test_clamped_not_wrap(self):
        self.assertEqual(sr.next_replay_speed(4.0, 1), 4.0)
        self.assertEqual(sr.next_replay_speed(0.5, -1), 0.5)
        self.assertEqual(sr.next_replay_speed(9.9, 1), 1.5)  # 正規化


class TestControlState(unittest.TestCase):
    def test_opening(self):
        st = sr.replay_control_state(-1, 10)
        self.assertFalse(st["prev_enabled"])
        self.assertTrue(st["next_enabled"])
        self.assertTrue(st["play_enabled"])
        self.assertEqual(st["position_text"], "開局")

    def test_middle_and_end(self):
        st = sr.replay_control_state(4, 10)
        self.assertTrue(st["prev_enabled"])
        self.assertTrue(st["next_enabled"])
        self.assertEqual(st["position_text"], "第 5/10 步")
        st = sr.replay_control_state(9, 10)
        self.assertTrue(st["prev_enabled"])
        self.assertFalse(st["next_enabled"])

    def test_empty_and_clamp(self):
        st = sr.replay_control_state(0, 0)
        self.assertFalse(st["play_enabled"])
        self.assertEqual(st["position_text"], "尚無回放")
        self.assertEqual(
            sr.replay_control_state(999, 3)["position_text"],
            "第 3/3 步")


class TestWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cp = _src("control_panel.py")

    def test_dialog_keyboard(self):
        self.assertIn("def keyPressEvent", self.cp)
        self.assertIn("replay_shortcut_action", self.cp)
        self.assertIn("Qt.Key.Key_Left", self.cp)
        self.assertIn("Qt.Key.Key_Space", self.cp)

    def test_animation_generation_cancel(self):
        # 彈窗與內嵌動畫皆以世代標記丟棄舊 singleShot 影格
        self.assertIn("gen != self._anim_gen", self.cp)
        self.assertIn('gen != self.__dict__.get("_replay_anim_gen")',
                      self.cp)

    def test_fixed_control_widths(self):
        self.assertIn("REPLAY_PLAY_BTN_MIN_WIDTH", self.cp)
        self.assertIn("REPLAY_POSITION_MIN_WIDTH", self.cp)
        self.assertGreater(sr.REPLAY_PLAY_BTN_MIN_WIDTH, 0)
        self.assertGreater(sr.REPLAY_POSITION_MIN_WIDTH, 0)

    def test_speed_restart_and_button_state(self):
        self.assertIn("replay_control_state", self.cp)
        # 播放中改倍速重啟計時（彈窗+內嵌兩處註記）
        self.assertEqual(
            self.cp.count("播放中改倍速立即以新間隔重啟計時"), 2)


if __name__ == "__main__":
    unittest.main()
