"""線AJ254：回放彈窗固定比例/無滾輪/步進不跳。"""
import os, sys, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2"); sys.path.insert(0, SRC)
import control_panel as cp

class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = open(os.path.join(SRC, "control_panel.py"),
                       encoding="utf-8").read()
        cls.dialog = cls.src[cls.src.index("class ReplayPlayerDialog"):
                             cls.src.index("class ControlPanel")]
    def test_fixed_size_aspect(self):
        w, h = cp.REPLAY_DIALOG_FIXED_SIZE
        self.assertEqual((w, h), (1260, 882))
        self.assertAlmostEqual(w / h, 10 / 7)
        self.assertIn("setFixedSize(*REPLAY_DIALOG_FIXED_SIZE)",
                      self.dialog)
        self.assertIn("setSizeGripEnabled(False)", self.dialog)
        self.assertNotIn("_restored_size())", self.dialog.split(
            "def _settings")[0])
    def test_no_board_scrollbar(self):
        self.assertNotIn("QScrollArea()", self.dialog)
        self.assertNotIn("setWidgetResizable", self.dialog)
        self.assertIn("ScrollBarAlwaysOff", self.dialog)
        self.assertIn("message_box.setFixedHeight(\n                REPLAY_MESSAGE_BOX_HEIGHT)", self.dialog)
    def test_fixed_rows_reserved(self):
        for k in ("fixed_rows=True", "REPLAY_BOARD_ROW_HEIGHTS",
                  "holder.setFixedHeight(height)",
                  "banner 列恆預留", "紋章列恆存在"):
            self.assertIn(k, self.src)
        heights = cp.REPLAY_BOARD_ROW_HEIGHTS
        board = (heights["title"] + heights["action"]
                 + heights["banner"] + 2 * heights["delta"]
                 + 2 * (heights["leader"] + heights["hand"]
                        + heights["board"] + heights["emblem"])
                 + heights["center"])
        # 戰場固定總高須放得進彈窗（扣訊息/滑桿/按鈕列）
        # 線MJ255：改真實核算（15列+14間隔+上下邊距），
        # 上限722=修復前總高，center加高由間距/邊距回收
        total = (board + cp.REPLAY_BOARD_ROW_SPACING * 14
                 + cp.REPLAY_BOARD_VERTICAL_MARGINS)
        self.assertLessEqual(total, 722)
if __name__ == "__main__":
    unittest.main()
